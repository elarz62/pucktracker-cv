"""Game videos: stitch LiveBarn files into one game master, cut per-player videos, and serve the Shift Marker.

Build the master for a game (definition in games/<id>.json):
    modal run --detach games_app.py::make_master --game-id 2026-09-26

Serve the Shift Marker web app:
    modal deploy games_app.py

Everything lives on the "pucktracker-videos" volume under /data/games/<id>/:
    game.json      the game definition (files and where the game starts and ends in each)
    master.mp4     the stitched game, 720p, starting at puck drop
    marks/<n>.json on/off marks for player <n>, in seconds of the master
    players/<n>.mp4 that player's shifts cut from the master
"""
import json
import pathlib
import subprocess

import modal

app = modal.App("pucktracker-games")
vol = modal.Volume.from_name("pucktracker-videos", create_if_missing=True)
TAGS = modal.Dict.from_name("pucktracker-tags", create_if_missing=True)
STATUS = modal.Dict.from_name("pucktracker-status", create_if_missing=True)   # team-model retrain progress   # {game id: {track: tag}}
DATA = pathlib.Path("/data")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("fastapi[standard]==0.115.12", "aiofiles==24.1.0", "pandas==2.2.3")
    .add_local_dir("games", "/root/games")
    .add_local_dir("web", "/root/web")
    .add_local_file("overlay/refs/rinks.json", "/root/rinks.json")
)


def game_dir(game_id: str) -> pathlib.Path:
    return DATA / "games" / game_id


def load_game(game_id: str) -> dict:
    p = game_dir(game_id) / "game.json"
    if p.exists():
        return json.loads(p.read_text())
    try:   # an uploaded game this container's mount hasn't seen yet
        return json.loads(b"".join(vol.read_file(f"games/{game_id}/game.json")))
    except Exception:
        return json.loads((pathlib.Path("/root/games") / f"{game_id}.json").read_text())


def game_def(game_id: str) -> dict:
    """The definition to build from: the repo copy for the original games, else the uploaded one."""
    p = pathlib.Path("/root/games") / f"{game_id}.json"
    if p.exists():
        return json.loads(p.read_text())
    vol.reload()
    return json.loads((game_dir(game_id) / "game.json").read_text())


def offsets(game: dict) -> list:
    """Where each part starts on the master timeline."""
    out, t = [], 0.0
    for p in game["parts"]:
        out.append(t)
        t += p["end"] - p["start"]
    return out


def run(cmd: list):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])


@app.function(image=image, volumes={str(DATA): vol}, cpu=8, memory=8192, timeout=3 * 60 * 60)
def make_master(game_id: str, height: int = 720, crf: int = 23) -> dict:
    """Trim each file to the game window and join them into one video that starts at puck drop."""
    game = game_def(game_id)
    d = game_dir(game_id)
    d.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for p in game["parts"]:
        cmd += ["-ss", str(p["start"]), "-to", str(p["end"]), "-i", str(DATA / "videos" / p["file"])]
    n = len(game["parts"])
    chains = "".join(f"[{i}:v]scale=-2:{height},setsar=1,fps=24[v{i}];" for i in range(n))
    joined = "".join(f"[v{i}][{i}:a]" for i in range(n))
    has_audio = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                                "-of", "csv=p=0", str(DATA / "videos" / game["parts"][0]["file"])],
                               capture_output=True, text=True).stdout.strip() != ""
    if has_audio:
        filt = chains + joined + f"concat=n={n}:v=1:a=1[v][a]"
        maps = ["-map", "[v]", "-map", "[a]", "-c:a", "aac", "-b:a", "96k"]
    else:
        filt = chains + "".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]"
        maps = ["-map", "[v]"]
    tmp = d / "master.tmp.mp4"
    cmd += ["-filter_complex", filt, *maps, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
            "-g", "48", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    run(cmd)
    tmp.rename(d / "master.mp4")
    game["offsets"] = offsets(game)
    game["duration"] = sum(p["end"] - p["start"] for p in game["parts"])
    (d / "game.json").write_text(json.dumps(game, indent=2))
    vol.commit()
    return {"master": str(d / "master.mp4"), "mb": round((d / "master.mp4").stat().st_size / 1e6), **game}


TEAM_CODE = {"white": "w", "blue": "b", "unknown": "u", "ref": "r", "stands": "s"}


@app.function(image=image, volumes={str(DATA): vol}, cpu=4, memory=16384, timeout=60 * 60)
def make_boxes(game_id: str, fps_out: int = 6, lags: list = None) -> dict:
    """Put the tracker's player boxes on the master timeline so people can click players in the video.

    lags: seconds each part's boxes trail the master video (measured by matching fresh detections on the
    master frame by frame during fast camera pans against the tracker's boxes; the Sep 26 files
    measured 0.117, 0.242 and 0.367, identical at every pan in each file).
    Writes boxes/<minute>.json ({time: [[track, x, y, w, h, team], ...]}, coordinates 0 to 1)
    and boxes/tracks.json ({track: [start, end, team]}). Track ids are "<part>:<tracker id>".
    """
    import pandas as pd

    game = load_game(game_id)
    offs = offsets(game)
    d = game_dir(game_id) / "boxes"
    d.mkdir(parents=True, exist_ok=True)
    minutes, spans, total = {}, {}, 0
    for i, p in enumerate(game["parts"]):
        src = DATA / "videos" / p["file"]
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height,r_frame_rate", "-of", "json", str(src)], capture_output=True, text=True)
        st = json.loads(probe.stdout)["streams"][0]
        W, H = st["width"], st["height"]
        num, den = st["r_frame_rate"].split("/")
        fps = float(num) / float(den)
        out = DATA / "out" / pathlib.Path(p["file"]).stem
        tr = pd.read_csv(out / "tracks.csv")
        teams = pd.read_csv(out / "teams.csv").set_index("track_id")["team"]
        tr["team"] = tr["track_id"].map(teams).map(TEAM_CODE)
        tr["team"] = tr["team"].fillna("u")
        # "Stands" is often a player the color check got wrong; keep it unless the box sits up in the seats.
        low = (tr["y2"] / H).groupby(tr["track_id"]).median()
        tr = tr[(tr["team"] != "s") | tr["track_id"].map(low).gt(0.3)]
        tr["t"] = tr["frame"] / fps
        tr = tr[(tr["t"] >= p["start"]) & (tr["t"] < p["end"])]
        lag = (lags or game.get("box_lags") or [0.0] * len(game["parts"]))[i]
        tr["mt"] = (offs[i] + tr["t"] - p["start"] + lag).round(3)
        step = max(1, round(fps / fps_out))
        for tid, g in tr.groupby("track_id"):
            spans[f"{i}:{tid}"] = [round(g["mt"].min(), 1), round(g["mt"].max(), 1), g["team"].iloc[0]]
        keep = tr[(tr["frame"] % step) == 0]
        for mt, g in keep.groupby("mt"):
            key = f"{mt:.2f}"
            rows = [[f"{i}:{r.track_id}", round(r.x1 / W, 4), round(r.y1 / H, 4), round((r.x2 - r.x1) / W, 4),
                     round((r.y2 - r.y1) / H, 4), r.team] for r in g.itertuples()]
            minutes.setdefault(int(mt // 60), {})[key] = rows
            total += len(rows)
    for m, frames in minutes.items():
        (d / f"{m}.json").write_text(json.dumps(frames, separators=(",", ":")))
    (d / "tracks.json").write_text(json.dumps(spans, separators=(",", ":")))
    vol.commit()
    return {"minutes": len(minutes), "tracks": len(spans), "boxes": total}


def player_shifts(game_id: str, number: str) -> list:
    """Marked shifts if the player has been reviewed, otherwise the tracker draft."""
    p = game_dir(game_id) / "marks" / f"{number}.json"
    if p.exists():
        rows = json.loads(p.read_text()).get("shifts", [])
        return sorted([r["on"], r["off"]] for r in rows if r.get("off") is not None)
    return []


@app.function(image=image, volumes={str(DATA): vol}, cpu=4, memory=4096, timeout=60 * 60)
def make_player_video(game_id: str, number: str, pre: float = 3.0, post: float = 2.0) -> dict:
    """Cut every shift for one player from the master and join them into one video."""
    vol.reload()
    d = game_dir(game_id)
    shifts = player_shifts(game_id, number)
    if not shifts:
        return {"error": f"No marked shifts for #{number} yet."}
    dur = load_game(game_id).get("duration", 1e9)
    # Pad each shift, then merge pads that overlap so no footage repeats.
    spans = []
    for on, off in shifts:
        a, b = max(0.0, on - pre), min(dur, off + post)
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    out = d / "players"
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for a, b in spans:
        cmd += ["-ss", f"{a:.2f}", "-to", f"{b:.2f}", "-i", str(d / "master.mp4")]
    n = len(spans)
    filt = "".join(f"[{i}:v][{i}:a]" for i in range(n)) + f"concat=n={n}:v=1:a=1[v][a]"
    tmp = out / f"{number}.tmp.mp4"
    cmd += ["-filter_complex", filt, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "23", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(tmp)]
    run(cmd)
    tmp.rename(out / f"{number}.mp4")
    vol.commit()
    return {"number": number, "shifts": len(shifts), "spans": spans,
            "seconds": round(sum(b - a for a, b in spans), 1)}


# ---------------------------------------------------------------- web app

@app.function(image=image, volumes={str(DATA): vol}, secrets=[modal.Secret.from_name("pucktracker-web"), modal.Secret.from_name("pucktracker-rink-link")],
              cpu=1, memory=1024, timeout=60 * 60, scaledown_window=15 * 60,
              max_containers=1)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    import os
    import time

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import Response, FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    key = os.environ["VIEW_KEY"]
    keys = {key, os.environ.get("RINK_KEY") or key}
    # server-to-server key for the hosted app (Replit), sent as the X-PT-Key header; set by attaching a Modal
    # secret that holds API_KEY (see docs/replit/README.md)
    api_key = os.environ.get("API_KEY")
    games_src = pathlib.Path("/root/games")

    def check(req: Request):
        if api_key and req.headers.get("x-pt-key") == api_key:
            return
        if req.cookies.get("pt") not in keys and req.query_params.get("k") not in keys:
            raise HTTPException(401, "Open the link you were given.")

    UPLOADED = {"t": 0.0, "ids": []}

    def uploaded_ids() -> list:
        """Games added from the page: games/<id>/game.json with "source": "upload" (read through the volume
        API, since this container's mount can't reload while a video streams)."""
        if time.time() - UPLOADED["t"] > 10:
            ids = []
            try:
                for e in vol.listdir("games"):
                    gid = e.path.split("/")[-1]
                    if gid in local_ids:
                        continue
                    try:
                        g = json.loads(b"".join(vol.read_file(f"games/{gid}/game.json")))
                        if g.get("source") == "upload":
                            ids.append(gid)
                    except Exception:
                        pass
            except Exception:
                pass
            UPLOADED.update(t=time.time(), ids=sorted(ids))
        return UPLOADED["ids"]

    local_ids = sorted(p.stem for p in games_src.glob("*.json") if not p.stem.endswith(".drafts"))

    def game_ids() -> list:
        return local_ids + uploaded_ids()

    def read_status(game_id: str):
        try:
            return json.loads(b"".join(vol.read_file(f"games/{game_id}/status.json")))
        except Exception:
            return None

    def extras(game_id: str) -> dict:
        p = games_src / f"{game_id}.drafts.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def reload():
        # Picks up files written by the player-video job; skipped while a video is streaming.
        try:
            vol.reload()
        except Exception:
            pass

    def rink_read(game_id: str, name: str):
        """Fresh copy of a rink-view file. Read through the volume API, not this container's mount, which
        can't reload while a video streams and would serve the dots from before a rebuild."""
        try:
            return b"".join(vol.read_file(f"games/{game_id}/rink/{name}"))
        except Exception:
            p = game_dir(game_id) / "rink" / name
            return p.read_bytes() if p.exists() else None

    def marks_dir(game_id: str) -> pathlib.Path:
        d = game_dir(game_id) / "marks"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @api.get("/")
    def index(req: Request):
        if req.query_params.get("k") in keys:
            r = RedirectResponse("/", 303)
            r.set_cookie("pt", req.query_params["k"], max_age=365 * 86400, httponly=True, secure=True, samesite="lax")
            return r
        check(req)
        return HTMLResponse((pathlib.Path("/root/web") / "marker.html").read_text())

    @api.get("/api/games")
    def games(req: Request):
        check(req)
        out = []
        for g in game_ids():
            game = load_game(g)
            st = read_status(g) if g not in local_ids else None
            out.append({"id": g, "title": game.get("title", g), "ready": st is None or st.get("state") == "done",
                        "status": st})
        return out

    @api.get("/api/games/{game_id}/status")
    def game_status(game_id: str, req: Request):
        check(req)
        return JSONResponse(read_status(game_id) or {"state": "done"}, headers={"Cache-Control": "no-store"})

    # ------------------------------------------------ adding a game: chunked upload, then processing
    def all_rinks():
        """Rinks set up by hand (repo) plus those set up from the page (volume rinks/rinks.json)."""
        r = json.loads(pathlib.Path("/root/rinks.json").read_text())
        try:
            r.update(json.loads(b"".join(vol.read_file("rinks/rinks.json"))))
        except Exception:
            pass
        return r
    UP = DATA / "uploads"
    import re
    import uuid

    @api.get("/api/rinks")
    def rinks(req: Request):
        check(req)
        return {k: v["name"] for k, v in all_rinks().items()}

    @api.post("/api/upload/start")
    async def upload_start(req: Request):
        """Body {"name", "size"}. Returns an upload id; send the file with PUT /api/upload/<id>?offset=N."""
        check(req)
        b = await req.json()
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", pathlib.Path(str(b.get("name", "video.mp4"))).name)
        if not name.lower().endswith((".mp4", ".mov", ".m4v")):
            raise HTTPException(400, "Videos must be .mp4 or .mov files.")
        size = int(b.get("size") or 0)
        if size <= 0 or size > 8 << 30:
            raise HTTPException(400, "File size not allowed.")
        UP.mkdir(parents=True, exist_ok=True)
        uid = uuid.uuid4().hex
        (UP / f"{uid}.json").write_text(json.dumps({"name": name, "size": size}))
        (UP / f"{uid}.part").write_bytes(b"")
        return {"id": uid, "received": 0}

    def up_info(uid: str):
        if not re.fullmatch(r"[0-9a-f]{32}", uid) or not (UP / f"{uid}.json").exists():
            raise HTTPException(404, "Upload not found. Start it again.")
        return json.loads((UP / f"{uid}.json").read_text())

    @api.get("/api/upload/{uid}")
    def upload_state(uid: str, req: Request):
        check(req)
        up_info(uid)
        return {"received": (UP / f"{uid}.part").stat().st_size}

    @api.put("/api/upload/{uid}")
    async def upload_chunk(uid: str, req: Request):
        check(req)
        info = up_info(uid)
        off = int(req.query_params.get("offset", "-1"))
        data = await req.body()
        part = UP / f"{uid}.part"
        have = part.stat().st_size
        if off + len(data) <= have:          # a retry of a chunk that already arrived
            return {"received": have}
        if off != have or have + len(data) > info["size"]:
            raise HTTPException(409, f"Expected offset {have}")
        with open(part, "ab") as f:
            f.write(data)
        return {"received": have + len(data)}

    @api.post("/api/upload/{uid}/finish")
    def upload_finish(uid: str, req: Request):
        check(req)
        info = up_info(uid)
        part = UP / f"{uid}.part"
        if part.stat().st_size != info["size"]:
            raise HTTPException(409, "The upload is not complete.")
        vids = DATA / "videos"
        name, n = info["name"], 2
        while (vids / name).exists():        # never replace a video an existing game uses
            name = f"{pathlib.Path(info['name']).stem}_{n}{pathlib.Path(info['name']).suffix}"
            n += 1
        part.rename(vids / name)
        (UP / f"{uid}.json").unlink()
        vol.commit()
        return {"file": name}

    @api.post("/api/games/new")
    async def new_game(req: Request):
        """Body {"date", "opponent", "jersey", "rink", "parts": [{"file", "start", "end"}]}: save the game and
        start processing it."""
        check(req)
        b = await req.json()
        date = str(b.get("date", ""))
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            raise HTTPException(400, "Pick the game date.")
        jersey = b.get("jersey")
        if jersey not in ("white", "blue"):
            raise HTTPException(400, "Pick our jersey color.")
        parts = b.get("parts") or []
        if not 1 <= len(parts) <= 3:
            raise HTTPException(400, "Add one to three videos.")
        reload()
        clean = []
        for p in parts:
            f = pathlib.Path(str(p.get("file", ""))).name
            if not (DATA / "videos" / f).exists():
                try:
                    vol.read_file(f"videos/{f}").__next__()
                except Exception:
                    raise HTTPException(400, f"Video {f} has not finished uploading.")
            a, z = float(p.get("start", 0)), float(p.get("end", 0))
            if not 0 <= a < z:
                raise HTTPException(400, f"Start must be before end in {f}.")
            clean.append({"file": f, "start": round(a, 2), "end": round(z, 2)})
        gid, n = date, 2
        taken = set(game_ids())
        while gid in taken:
            gid = f"{date}-{n}"
            n += 1
        RINKS = all_rinks()
        rink = b.get("rink") if b.get("rink") in RINKS else None
        opp = str(b.get("opponent") or "").strip()[:60]
        import datetime
        label = datetime.date.fromisoformat(date).strftime("%b %-d")
        game = {"id": gid, "title": f"{label} vs {opp}" if opp else f"{label} game", "opponent": opp,
                "rink": RINKS[rink]["name"] if rink else (str(b.get("rink_name") or "").strip()[:80] or "Unknown rink"),
                "rink_key": rink, "refs": RINKS[rink]["refs"] if rink else None, "team_color": jersey,
                "parts": clean, "source": "upload", "added": time.time()}
        d = game_dir(gid)
        d.mkdir(parents=True, exist_ok=True)
        (d / "game.json").write_text(json.dumps(game, indent=2))
        (d / "status.json").write_text(json.dumps({"state": "queued", "step": "Waiting to start", "t": time.time()}))
        vol.commit()
        UPLOADED["t"] = 0
        modal.Function.from_name("pucktracker-ingest", "process").spawn(gid)
        return {"id": gid, "title": game["title"]}

    @api.get("/api/games/{game_id}")
    def game(game_id: str, req: Request):
        check(req)
        if game_id not in game_ids():
            raise HTTPException(404)
        reload()
        g, x = load_game(game_id), extras(game_id)
        d = marks_dir(game_id)
        # First open: carry over marks made in the per-file Shift Marker.
        for n, rows in x.get("seed_marks", {}).items():
            p = d / f"{n}.json"
            if not p.exists():
                p.write_text(json.dumps({"shifts": rows, "updated": time.time()}))
                vol.commit()
        marks = {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")}
        players = {}
        pd = game_dir(game_id) / "players"
        if pd.exists():
            players = {p.stem: p.stat().st_mtime for p in pd.glob("*.mp4") if not p.stem.endswith(".tmp")}
        return {"id": game_id, "title": g.get("title"), "team_color": g.get("team_color"),
                "duration": g.get("duration") or x.get("duration"), "parts": g["parts"],
                "offsets": g.get("offsets") or offsets(g), "drafts": x.get("drafts", {}), "ref": x.get("ref", {}),
                "ref_note": x.get("ref_note", {}), "roster": g.get("roster") or x.get("roster") or sorted(x.get("drafts", {}), key=int),
                "marks": marks, "player_videos": players, "tags": read_tags(game_id), "known": x.get("known", {}), "refs": read_refs(game_id),
                "has_boxes": (game_dir(game_id) / "boxes" / "tracks.json").exists(),
                # Changes whenever boxes are rebuilt, so browsers don't keep showing a cached old copy.
                "boxes_v": int((game_dir(game_id) / "boxes" / "tracks.json").stat().st_mtime) if (game_dir(game_id) / "boxes" / "tracks.json").exists() else 0}

    def read_refs(game_id: str) -> list:
        """Tracks with a referee's black-and-white stripes (reid_app.find_refs). At 10+ flips per row
        no parent-tagged player was caught in the Sep 26 game; far-away refs score lower and stay boxed."""
        p = game_dir(game_id) / "refs.json"
        if not p.exists():
            return []
        return [k for k, (flips, dark, _) in json.loads(p.read_text()).items() if flips >= 10 and 0.25 <= dark <= 0.75]

    def read_tags(game_id: str) -> dict:
        # The Dict is the source of truth: the volume copy in this container can be stale while a video
        # streams (reload is skipped), and writing a stale copy back would undo other jobs' changes.
        t = TAGS.get(game_id)
        if t is None:
            p = game_dir(game_id) / "tags.json"
            t = json.loads(p.read_text()) if p.exists() else {}
            TAGS[game_id] = t
        return t

    @api.get("/api/games/{game_id}/tracks")
    def tracks(game_id: str, req: Request):
        check(req)
        p = game_dir(game_id) / "boxes" / "tracks.json"
        if game_id not in game_ids() or not p.exists():
            raise HTTPException(404)
        return FileResponse(p, media_type="application/json", headers={"Cache-Control": "private, max-age=86400"})

    @api.get("/api/games/{game_id}/boxes/{minute}")
    def boxes(game_id: str, minute: int, req: Request):
        check(req)
        p = game_dir(game_id) / "boxes" / f"{minute}.json"
        if game_id not in game_ids() or not p.exists():
            raise HTTPException(404)
        return FileResponse(p, media_type="application/json", headers={"Cache-Control": "private, max-age=86400"})

    @api.put("/api/games/{game_id}/tags")
    async def save_tag(game_id: str, req: Request):
        """Body {"track": "<part>:<id>", "number": "21"}; number null removes the tag."""
        check(req)
        body = await req.json()
        track, number = str(body.get("track", "")), body.get("number")
        # A number tags a player; "x" marks the box as not a player (a referee, a coach, a misread);
        # "?" means one of ours but not sure who, which clears the tracker's guess without naming anyone.
        if game_id not in game_ids() or not track or (number is not None and number not in ("x", "?") and not str(number).isdigit()):
            raise HTTPException(400)
        tags = read_tags(game_id)
        if number is None:
            tags.pop(track, None)
        else:
            tags[track] = str(number)
        TAGS[game_id] = tags
        (game_dir(game_id) / "tags.json").write_text(json.dumps(tags))   # copy for batch jobs
        vol.commit()
        return {"ok": True, "count": len(tags)}

    @api.put("/api/games/{game_id}/marks/{number}")
    async def save_marks(game_id: str, number: str, req: Request):
        check(req)
        if game_id not in game_ids() or not number.isdigit() or len(number) > 2:
            raise HTTPException(400)
        body = await req.json()
        rows = [{"on": float(r["on"]), "off": None if r.get("off") is None else float(r["off"]),
                 "src": "mine" if r.get("src") == "mine" else "auto"} for r in body.get("shifts", [])]
        (marks_dir(game_id) / f"{number}.json").write_text(json.dumps({"shifts": rows, "updated": time.time()}))
        vol.commit()
        return {"ok": True}

    @api.post("/api/games/{game_id}/players/{number}/video")
    def build_player(game_id: str, number: str, req: Request):
        check(req)
        if game_id not in game_ids() or not number.isdigit():
            raise HTTPException(400)
        call = make_player_video.spawn(game_id, number)
        return {"call": call.object_id}

    @api.get("/api/calls/{call_id}")
    def call_status(call_id: str, req: Request):
        check(req)
        fc = modal.FunctionCall.from_id(call_id)
        try:
            return {"done": True, "result": fc.get(timeout=0)}
        except TimeoutError:
            return {"done": False}
        except Exception as e:
            return {"done": True, "result": {"error": str(e)[:300]}}

    def send_video(path: pathlib.Path, req: Request, name: str):
        if not path.exists():
            raise HTTPException(404)
        size = path.stat().st_size
        rng = req.headers.get("range")
        headers = {"Accept-Ranges": "bytes", "Content-Type": "video/mp4", "Cache-Control": "private, max-age=3600",
                   "Content-Disposition": f'inline; filename="{name}"'}
        if not rng or not rng.startswith("bytes="):
            return FileResponse(path, media_type="video/mp4", headers=headers)
        a, _, b = rng[6:].split(",")[0].partition("-")
        start = int(a) if a else max(0, size - int(b))
        end = min(int(b), size - 1) if (a and b) else size - 1
        if start >= size:
            raise HTTPException(416)

        def chunks():
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    buf = f.read(min(1 << 20, left))
                    if not buf:
                        break
                    left -= len(buf)
                    yield buf

        headers.update({"Content-Range": f"bytes {start}-{end}/{size}", "Content-Length": str(end - start + 1)})
        return StreamingResponse(chunks(), status_code=206, headers=headers)

    # ------------------------------------------------ player sorting (hand labels for the team model)
    import threading
    SORT_LOCK = threading.Lock()
    SORT_LABELS = {}

    def vread(path: str):
        try:
            return b"".join(vol.read_file(path))
        except Exception:
            p = DATA / path
            return p.read_bytes() if p.exists() else None

    def sort_labels(game_id: str) -> dict:
        if game_id not in SORT_LABELS:
            SORT_LABELS[game_id] = json.loads(vread(f"games/{game_id}/sort/labels.json") or b"{}")
        return SORT_LABELS[game_id]

    def jersey_of(game_id: str) -> str:
        g = load_game(game_id)
        return "blue" if str(g.get("team_color", "white")).startswith("b") else "white"

    @api.get("/rink/sort")
    def sort_alias(req: Request):
        return RedirectResponse("/sort", 303)

    @api.get("/sort")
    def sort_page(req: Request):
        if req.query_params.get("k") in keys:
            r = RedirectResponse("/sort", 303)
            r.set_cookie("pt", req.query_params["k"], max_age=365 * 86400, httponly=True, secure=True, samesite="lax")
            return r
        check(req)
        return HTMLResponse((pathlib.Path("/root/web") / "sort.html").read_text())

    @api.get("/api/games/{game_id}/sort/pool")
    def sort_pool(game_id: str, req: Request):
        check(req)
        if game_id not in game_ids():
            raise HTTPException(404)
        pool = json.loads(vread(f"games/{game_id}/sort/pool.json") or b"[]")
        with SORT_LOCK:
            labels = dict(sort_labels(game_id))
        last = json.loads(vread(f"models/team_{jersey_of(game_id)}_last.json") or b"{}")
        return JSONResponse({"jersey": jersey_of(game_id), "pool": [{"track": p["track"]} for p in pool],
                             "labels": labels, "last_retrain": last.get("done")}, headers={"Cache-Control": "no-store"})

    @api.get("/api/games/{game_id}/sort/img/{name}")
    def sort_img(game_id: str, name: str, req: Request):
        check(req)
        if game_id not in game_ids() or not name.replace("_", "").replace(".jpg", "").isdigit():
            raise HTTPException(404)
        data = vread(f"games/{game_id}/sort/{name}")
        if data is None:
            raise HTTPException(404)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @api.post("/api/games/{game_id}/sort/label")
    async def sort_label(game_id: str, req: Request):
        """Body {"track": "0:123", "label": "ours|them|ref|other|skip|goalie"}; label null clears it."""
        check(req)
        body = await req.json()
        track, label = str(body.get("track", "")), body.get("label")
        if game_id not in game_ids() or ":" not in track or label not in (None, "ours", "them", "ref", "other", "skip", "goalie"):
            raise HTTPException(400)
        with SORT_LOCK:
            labels = sort_labels(game_id)
            if label is None:
                labels.pop(track, None)
            else:
                labels[track] = label
            d = game_dir(game_id) / "sort"
            d.mkdir(parents=True, exist_ok=True)
            (d / "labels.json").write_text(json.dumps(labels))
            vol.commit()
            n = len(labels)
        return {"ok": True, "count": n}

    @api.get("/api/games/{game_id}/training")
    def training(game_id: str, req: Request):
        """What the team model for this game's jersey knows: retrain progress, this game's sorted players,
        when the model was last trained and whether this rink view uses it."""
        check(req)
        if game_id not in game_ids():
            raise HTTPException(404)
        j = jersey_of(game_id)
        st = STATUS.get(f"train_{j}") or None
        last = json.loads(vread(f"models/team_{j}_last.json") or b"{}")
        with SORT_LOCK:
            labels = dict(sort_labels(game_id))
        counts = {c: sum(v == c for v in labels.values()) for c in ("ours", "them", "ref", "other", "skip", "goalie")}
        pool = json.loads(vread(f"games/{game_id}/sort/pool.json") or b"[]")
        pred = rink_read(game_id, "team_pred.json")
        used = None
        if pred:
            try:
                used = json.loads(pred).get("jersey")
            except Exception:
                pass
        rep = (last.get("report") or {}).get("train_labels", {})
        return JSONResponse({"jersey": j, "status": st, "last_trained": last.get("done"), "trained_games": list(rep) or last.get("games"),
                             "train_labels": rep.get(game_id), "sorted": counts, "pool": len(pool), "uses_model": used},
                            headers={"Cache-Control": "no-store"})

    @api.post("/api/games/{game_id}/sort/retrain")
    def sort_retrain(game_id: str, req: Request):
        """Retrain this jersey's team model on every game in that jersey, then rebuild their rink views."""
        check(req)
        if game_id not in game_ids():
            raise HTTPException(404)
        j = jersey_of(game_id)
        def has_crops(g):
            try:
                return any(e.path.endswith("team_crops_0.npz") for e in vol.listdir(f"games/{g}"))
            except Exception:
                return False
        games = [g for g in game_ids() if jersey_of(g) == j and has_crops(g)] or [game_id]
        cur = STATUS.get(f"train_{j}") or {}
        if cur.get("state") == "running" and time.time() - cur.get("t", 0) < 15 * 60:
            return {"ok": True, "jersey": j, "games": cur.get("games", games), "already": True}
        STATUS[f"train_{j}"] = {"state": "running", "step": "Starting a GPU", "pct": 1, "started": time.time(), "t": time.time(), "games": games}
        modal.Function.from_name("pucktracker-teammodel", "retrain").spawn(j, games)
        return {"ok": True, "jersey": j, "games": games}

    # ------------------------------------------------ camera setup for a new rink (camera_app.py)
    def cam_read(game_id: str, name: str):
        try:
            return b"".join(vol.read_file(f"games/{game_id}/camera/{name}"))
        except Exception:
            return None

    @api.get("/api/games/{game_id}/camera")
    def camera_status(game_id: str, req: Request):
        check(req)
        if game_id not in game_ids():
            raise HTTPException(404)
        st = json.loads(cam_read(game_id, "status.json") or b"{}")
        st["frames"] = json.loads(cam_read(game_id, "frames.json") or b"[]")
        st["sheet"] = cam_read(game_id, "sheet.jpg") is not None
        try:   # set up from the page (so it can be re-measured), not one of the hand-calibrated rinks
            reg = json.loads(b"".join(vol.read_file("rinks/rinks.json")))
            g_ = json.loads(b"".join(vol.read_file(f"games/{game_id}/game.json")))
            st["page_rink"] = any(v.get("from_game") == game_id or v.get("refs") == g_.get("refs") for v in reg.values())
        except Exception:
            st["page_rink"] = False
        return JSONResponse(st, headers={"Cache-Control": "no-store"})

    @api.get("/api/games/{game_id}/camera/img/{name}.jpg")
    def camera_img(game_id: str, name: str, req: Request):
        check(req)
        if game_id not in game_ids() or not (name.isdigit() or name == "sheet"):
            raise HTTPException(404)
        data = cam_read(game_id, "sheet.jpg" if name == "sheet" else f"frames/{name}.jpg")
        if data is None:
            raise HTTPException(404)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"})

    @api.post("/api/games/{game_id}/camera/check")
    async def camera_check(game_id: str, req: Request):
        """Body {"frame": "00001", "points": {"center_far": [x, y], ...}} in full-size video pixels."""
        check(req)
        b = await req.json()
        if game_id not in game_ids() or not str(b.get("frame", "")).isdigit():
            raise HTTPException(400)
        return modal.Function.from_name("pucktracker-camera", "check").remote(game_id, b["frame"], b.get("points") or {})

    @api.post("/api/games/{game_id}/camera/setup")
    async def camera_setup(game_id: str, req: Request):
        check(req)
        b = await req.json()
        if game_id not in game_ids() or not str(b.get("frame", "")).isdigit():
            raise HTTPException(400)
        st = json.loads(cam_read(game_id, "status.json") or b"{}")
        if st.get("state") == "running" and time.time() - st.get("t", 0) < 2 * 3600:
            raise HTTPException(409, "The camera setup is already running.")
        modal.Function.from_name("pucktracker-camera", "setup").spawn(game_id, b["frame"], b.get("points") or {})
        return {"ok": True}

    def cam_busy(game_id):
        st = json.loads(cam_read(game_id, "status.json") or b"{}")
        if st.get("state") == "running" and time.time() - st.get("t", 0) < 2 * 3600:
            raise HTTPException(409, "The camera setup is already running.")

    @api.post("/api/games/{game_id}/camera/retune")
    def camera_retune(game_id: str, req: Request):
        """Re-measure the ends, near boards and benches from this game's dots, then rebuild (no new camera fit)."""
        check(req)
        if game_id not in game_ids():
            raise HTTPException(404)
        cam_busy(game_id)
        modal.Function.from_name("pucktracker-camera", "retune_game").spawn(game_id)
        return {"ok": True}

    @api.post("/api/games/{game_id}/camera/frames")
    def camera_frames(game_id: str, req: Request):
        """Stills for a camera setup redo on a game that never had one."""
        check(req)
        if game_id not in game_ids():
            raise HTTPException(404)
        cam_busy(game_id)
        modal.Function.from_name("pucktracker-camera", "frames").spawn(game_id)
        return {"ok": True}

    @api.get("/rink")
    def rink_page(req: Request):
        if req.query_params.get("k") in keys:
            r = RedirectResponse("/rink", 303)
            r.set_cookie("pt", req.query_params["k"], max_age=365 * 86400, httponly=True, secure=True, samesite="lax")
            return r
        check(req)
        return HTMLResponse((pathlib.Path("/root/web") / "rink.html").read_text())

    @api.post("/api/games/{game_id}/rink/teamfix")
    async def rink_teamfix(game_id: str, req: Request):
        """Body {"dot": 12, "team": "b"}: recolor a dot. Saved per dot (applied on the page now) and per
        underlying track (applied by the next rink build)."""
        check(req)
        body = await req.json()
        dot, team = str(int(body.get("dot"))), body.get("team")
        if game_id not in game_ids() or team not in ("w", "b", "r", "x", "ng"):
            raise HTTPException(400)
        rd = game_dir(game_id) / "rink"
        rj = lambda n: json.loads(rink_read(game_id, n) or b"{}")
        t = body.get("t")
        t = float(t) if isinstance(t, (int, float)) else None

        def log_fix(tracks):
            """One file per click (never overwritten by another click), with the video time, so the next build
            can cut a track the tracker handed from one person to another where its fixes change color."""
            import time as time_, uuid
            if rink_read(game_id, "team_fix_base.json") is None:   # fixes from before the log, kept as they were
                (rd / "team_fix_base.json").write_bytes(rink_read(game_id, "team_fix.json") or b"{}")
            (rd / "fixlog").mkdir(parents=True, exist_ok=True)
            (rd / "fixlog" / f"{time_.time_ns()}_{uuid.uuid4().hex[:6]}.json").write_text(json.dumps(
                {"tracks": tracks, "team": team, "t": t, "dot": int(dot), "built": body.get("built"), "at": time_.time()}))

        def alive(tracks):
            """Only the dot's tracks that are on screen at the click (a dot links several tracks over time)."""
            sp = rj("track_spans.json")
            if t is None or not sp:
                return tracks
            on = [k for k in tracks if k in sp and sp[k][0] - 1.0 <= t <= sp[k][1] + 1.0]
            return on or tracks
        # dot numbers change with every rebuild: a click from a page showing an older build would land on
        # a different kid, so refuse it and let the page reload the current dots
        built = rj("meta.json").get("built")
        if body.get("built") is None or built is None:
            return JSONResponse({"ok": False, "stale": True}, status_code=409)
        if abs(float(body["built"]) - float(built)) > 1e-3:
            # the page shows the build before this one: save the fix to that build's tracks, then let it reload
            prev = rj("dots_prev.json")
            if prev.get("built") is None or abs(float(body["built"]) - float(prev["built"])) > 1e-3 or team == "ng":
                return JSONResponse({"ok": False, "stale": True}, status_code=409)
            trackfix = rj("team_fix.json")
            tracks = prev["dots"].get(dot, [])
            log_fix(tracks)
            for k in tracks:
                trackfix[k] = team
            (rd / "team_fix.json").write_text(json.dumps(trackfix))
            vol.commit()
            return JSONResponse({"ok": True, "saved_to_previous_build": True, "rebuilt": True}, status_code=200)
        dotfix, trackfix, dots = rj("dot_fix.json"), rj("team_fix.json"), rj("dots.json")
        if dotfix.get("_built") != built:
            dotfix = {"_built": built}
        if team == "ng":   # "Not a goalie": stop treating this dot's tracks as a crease goalie
            dotfix["ng:" + dot] = 1
            gf = set(json.loads(rink_read(game_id, "goalie_fix.json") or b"[]")) | set(dots.get(dot, []))
            (rd / "goalie_fix.json").write_text(json.dumps(sorted(gf)))
        else:
            dotfix[dot] = team
            tracks = alive(dots.get(dot, []))
            log_fix(tracks)
            for k in tracks:
                trackfix[k] = team
            (rd / "team_fix.json").write_text(json.dumps(trackfix))
        (rd / "dot_fix.json").write_text(json.dumps(dotfix))
        vol.commit()
        return {"ok": True, "fixed": len(dotfix) - 1}

    @api.post("/api/games/{game_id}/rink/relearn")
    def rink_relearn(game_id: str, req: Request):
        """Retrain the team-color model with every fix so far and rebuild the dots (about 2 minutes)."""
        check(req)
        if game_id not in game_ids():
            raise HTTPException(404)
        modal.Function.from_name("pucktracker-rink", "build").spawn(game_id, only_produce=True)
        return {"ok": True}

    @api.get("/api/games/{game_id}/rink/dotfix")
    def rink_dotfix(game_id: str, req: Request):
        check(req)
        fx = json.loads(rink_read(game_id, "dot_fix.json") or b"{}")
        built = json.loads(rink_read(game_id, "meta.json") or b"{}").get("built")
        fx = {k: v for k, v in fx.items() if k != "_built"} if fx.get("_built") == built else {}   # older build's dot numbers
        return JSONResponse(fx, headers={"Cache-Control": "no-store"})

    @api.get("/api/games/{game_id}/rink/{name}")
    def rink_data(game_id: str, name: str, req: Request):
        check(req)
        if game_id not in game_ids() or not (name in ("meta", "learn") or name.isdigit()):
            raise HTTPException(404)
        data = rink_read(game_id, f"{name}.json")
        if data is None:
            raise HTTPException(404, "Rink view not built for this game yet.")
        # minute files are fetched with ?b=<build time>, so they can be cached; meta and learn change on rebuild
        cache = "private, max-age=3600" if name.isdigit() else "no-store"
        # a minute of dots is about 0.5 MB of JSON and about a tenth of that zipped: matters on a phone connection
        if "gzip" in req.headers.get("accept-encoding", "") and len(data) > 2000:
            import gzip
            return Response(gzip.compress(data, 5), media_type="application/json",
                            headers={"Cache-Control": cache, "Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
        return Response(data, media_type="application/json", headers={"Cache-Control": cache})

    @api.get("/coach")
    def coach_page(req: Request):
        if req.query_params.get("k") in keys:
            r = RedirectResponse("/coach", 303)
            r.set_cookie("pt", req.query_params["k"], max_age=365 * 86400, httponly=True, secure=True, samesite="lax")
            return r
        check(req)
        return HTMLResponse((pathlib.Path("/root/web") / "coach.html").read_text())

    def rink_built(game_id: str) -> bool:
        try:
            return any(e.path.endswith("meta.json") for e in vol.listdir(f"games/{game_id}/rink"))
        except Exception:
            return False

    def coach_read(game_id: str, name: str):
        try:
            return b"".join(vol.read_file(f"games/{game_id}/coach/{name}"))
        except Exception:
            return None

    @api.get("/api/coach/games")
    def coach_games(req: Request):
        """Games that have coaching moments, or a rink view to look for them in (Update sets a new game up)."""
        check(req)
        out = []
        for gid in game_ids():
            if coach_read(gid, "moments.json") is not None or rink_built(gid):
                out.append({"id": gid, "title": (load_game(gid) or {}).get("title", gid)})
        return out

    @api.get("/api/games/{game_id}/coach")
    def coach_moments(game_id: str, req: Request):
        check(req)
        m = coach_read(game_id, "moments.json")
        if m is None:
            if not rink_built(game_id):
                raise HTTPException(404, "No coaching moments for this game yet.")
            m = json.dumps({"game": game_id, "moments": [], "new_game": True})
        d = json.loads(m)
        d["grades"] = json.loads(coach_read(game_id, "grades.json") or b"{}")
        d["events"] = json.loads(coach_read(game_id, "events.json") or b"{}")   # goals, faceoffs, line changes
        return JSONResponse(d, headers={"Cache-Control": "no-store"})

    @api.get("/api/games/{game_id}/coach/img/{n}.png")
    def coach_img(game_id: str, n: str, req: Request):
        check(req)
        if not n.isdigit():
            raise HTTPException(400)
        b = coach_read(game_id, f"{n}.png")
        if b is None:
            raise HTTPException(404)
        return Response(b, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})

    @api.post("/api/games/{game_id}/coach/update")
    def coach_update(game_id: str, req: Request):
        """Relearn colors, rebuild dots and rerun the finders (coach/coach_app.py); graded moments are kept."""
        check(req)
        if game_id not in game_ids() or (coach_read(game_id, "config.json") is None and not rink_built(game_id)):
            raise HTTPException(404, "This game has no rink view yet, so there are no dots to look at.")
        s = json.loads(coach_read(game_id, "update.json") or b"{}")
        if s.get("state") == "running" and time.time() - s.get("at", 0) < 15 * 60:
            return {"ok": True, "already": True}
        d = game_dir(game_id) / "coach"
        d.mkdir(parents=True, exist_ok=True)
        (d / "update.json").write_text(json.dumps({"state": "running", "step": "Starting", "at": time.time()}))
        vol.commit()
        modal.Function.from_name("pucktracker-coach", "update").spawn(game_id)
        return {"ok": True}

    @api.get("/api/games/{game_id}/coach/update")
    def coach_update_status(game_id: str, req: Request):
        check(req)
        return JSONResponse(json.loads(coach_read(game_id, "update.json") or b"{}"), headers={"Cache-Control": "no-store"})

    @api.post("/api/games/{game_id}/coach/grade")
    async def coach_grade(game_id: str, req: Request):
        """Body {"id": 3, "grade": "useful"|"not_useful"|"wrong", "note": "..."}: Eric's call on one moment."""
        check(req)
        body = await req.json()
        mid, grade = str(int(body.get("id"))), body.get("grade")
        if game_id not in game_ids() or grade not in ("useful", "not_useful", "wrong", None):
            raise HTTPException(400)
        g = json.loads(coach_read(game_id, "grades.json") or b"{}")
        if grade is None:
            g.pop(mid, None)
        else:
            g[mid] = {"grade": grade, "note": str(body.get("note") or "")[:2000], "at": time.time()}
        d = game_dir(game_id) / "coach"
        d.mkdir(parents=True, exist_ok=True)
        (d / "grades.json").write_text(json.dumps(g))
        vol.commit()
        return {"ok": True, "graded": len(g)}

    @api.get("/video/{game_id}/master.mp4")
    def master(game_id: str, req: Request):
        check(req)
        if not (game_dir(game_id) / "master.mp4").exists():   # a new game built since this container started
            for _ in range(3):
                reload()
                if (game_dir(game_id) / "master.mp4").exists():
                    break
                time.sleep(1)
        return send_video(game_dir(game_id) / "master.mp4", req, f"{game_id}-game.mp4")

    @api.get("/video/{game_id}/players/{number}.mp4")
    def player_video(game_id: str, number: str, req: Request):
        check(req)
        if not number.isdigit():
            raise HTTPException(400)
        reload()
        return send_video(game_dir(game_id) / "players" / f"{number}.mp4", req, f"{game_id}-{number}.mp4")

    return api


@app.function(image=image, volumes={str(DATA): vol}, timeout=600)
def set_tags(game_id: str, tags: dict) -> dict:
    """Replace a game's tags everywhere (used after re-tracking moves tags to new track ids)."""
    TAGS[game_id] = tags
    (game_dir(game_id) / "tags.json").write_text(json.dumps(tags))
    vol.commit()
    return {"count": len(tags)}
