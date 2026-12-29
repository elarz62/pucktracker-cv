"""Process a game added from the rink page: track players, build the game video and boxes, sort teams with
the current model, and build the rink view.

The page saves games/<id>/game.json (videos with start and end, jersey, rink) and spawns process(<id>).
Progress goes to games/<id>/status.json for the page to show. Run by hand with
    modal run ingest_app.py::process --game-id 2026-12-06
Needs the other apps deployed: pucktracker-games, pucktracker-retrack, pucktracker-teammodel, pucktracker-rink.
"""
import json
import pathlib
import subprocess
import time

import modal

app = modal.App("pucktracker-ingest")
vol = modal.Volume.from_name("pucktracker-videos")
DATA = pathlib.Path("/data")
image = modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg").add_local_file("overlay/refs/rinks.json", "/root/rinks.json")

STEPS = [
    ("track", "Finding players in each video (the longest step, about 30 to 45 minutes for a full game)"),
    ("untangle", "Re-checking crossings: splitting tracks that jump from one team to the other"),
    ("master", "Building the game video"),
    ("boxes", "Placing player boxes on the video"),
    ("teams", "Sorting players into teams with the current model"),
    ("rink", "Mapping players onto the rink"),
    ("sort", "Picking players for the sort page"),
]


def all_rinks() -> dict:
    """Rinks set up by hand (repo) plus rinks set up from the page (volume, rinks/rinks.json)."""
    r = json.loads(pathlib.Path("/root/rinks.json").read_text())
    p = DATA / "rinks" / "rinks.json"
    if p.exists():
        r.update(json.loads(p.read_text()))
    return r


def fn(app_name, name):
    return modal.Function.from_name(app_name, name)


@app.function(image=image, volumes={str(DATA): vol}, timeout=8 * 3600)
def process(game_id: str, pad: float = 15.0) -> dict:
    d = DATA / "games" / game_id
    vol.reload()
    game = json.loads((d / "game.json").read_text())
    status = {"state": "running", "steps": [{"key": k, "label": l, "state": "todo"} for k, l in STEPS],
              "started": time.time(), "notes": []}

    def save():
        status["t"] = time.time()
        cur = next((s for s in status["steps"] if s["state"] == "running"), None)
        status["step"] = cur["label"] if cur else ""
        (d / "status.json").write_text(json.dumps(status))
        vol.commit()

    def mark(key, state, note=None):
        for s in status["steps"]:
            if s["key"] == key:
                s["state"] = state
                if note:
                    s["note"] = note
        save()

    try:
        # The tracker counts frames from the first video frame, which LiveBarn files start a fraction of a
        # second after the audio; the joined game video carries that offset forward file by file. The lags
        # measured by hand on Sep 26 and Sep 19 match these sums to within a frame.
        lags, acc = [], 0.0
        for p in game["parts"]:
            out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_time",
                                  "-of", "csv=p=0", str(DATA / "videos" / p["file"])], capture_output=True, text=True).stdout
            try:
                acc += max(0.0, float(out.strip()))
            except ValueError:
                pass
            lags.append(round(acc, 3))
        game["box_lags"] = lags
        (d / "game.json").write_text(json.dumps(game, indent=2))
        save()

        master = fn("pucktracker-games", "make_master").spawn(game_id)
        mark("track", "running")
        jobs = [(p["file"], max(0.0, p["start"] - pad), p["end"] + pad, "hockey_bytetrack_hold.yaml", "out") for p in game["parts"]]
        list(fn("pucktracker-retrack", "retrack").starmap(jobs))
        mark("track", "done")

        # The tracker sometimes hands a box from one kid to another at a crossing; when the kids are on
        # different teams the team model sees the track change team. Cut those tracks before anything else
        # reads them. Needs this jersey's team model; without one the tracks stay as they are.
        mark("untangle", "running")
        jersey = "blue" if str(game.get("team_color", "white")).startswith("b") else "white"
        try:
            cs = list(fn("pucktracker-teammodel", "teamcut").starmap([(game_id, i, jersey, True) for i in range(len(game["parts"]))]))
            mark("untangle", "done", f"Split {sum(c['cut_tracks'] for c in cs)} tracks that changed team.")
        except Exception as e:
            mark("untangle", "skipped", f"Skipped: {str(e)[-120:]}")

        mark("master", "running")
        master.get()
        mark("master", "done")

        mark("boxes", "running")
        fn("pucktracker-games", "make_boxes").remote(game_id)
        mark("boxes", "done")

        mark("teams", "running")
        list(fn("pucktracker-teammodel", "crops").starmap([(game_id, i) for i in range(len(game["parts"]))]))
        jersey = "blue" if str(game.get("team_color", "white")).startswith("b") else "white"
        fn("pucktracker-teammodel", "torso").remote(game_id)
        r = fn("pucktracker-teammodel", "predict").remote(game_id, jersey)
        # A model trained on the other jersey is no help: on Nov 29 the white model called nearly everyone "ours".
        note = None
        if r.get("skipped"):
            note = f"Jersey color rules only: no {jersey}-jersey model yet. Sorting players on this game trains one."
        elif (r.get("guard") or {}).get("lopsided"):
            note = (f"New opponent look: the {jersey} model called {round(100 * r['guard']['ours_share'])}% of players ours, "
                    "so jersey colors were mixed in. Sort about 50 players on the sort page and press Retrain to teach it this opponent.")
            status["notes"].append(note)
        mark("teams", "done", note)

        if game.get("refs"):
            mark("rink", "running")
            fn("pucktracker-rink", "build").remote(game_id)
            mark("rink", "done")
            mark("sort", "running")
            fn("pucktracker-teammodel", "make_sort_pool").remote(game_id)
            mark("sort", "done")
            start_coach(game_id)
        else:
            # a rink set up from another game since this one was added
            m_ = __import__("re").match(r"^(?:LiveBarn-\d+-\d+-)?(.*?)_\d{4}-\d{2}-\d{2}T\d{6}", game["parts"][0]["file"])
            rk_ = all_rinks().get(m_.group(1) if m_ else "")
            if rk_:
                game.update(rink_key=m_.group(1), rink=rk_["name"], refs=rk_["refs"])
                (d / "game.json").write_text(json.dumps(game, indent=2))
                mark("rink", "running")
                fn("pucktracker-rink", "build").remote(game_id)
                mark("rink", "done")
                mark("sort", "running")
                fn("pucktracker-teammodel", "make_sort_pool").remote(game_id)
                mark("sort", "done")
                start_coach(game_id)
            else:
                note = "New rink: set up the camera once (button above the video) and the rink view is built from it."
                mark("rink", "setup", note)
                mark("sort", "skipped", "Comes after the camera setup.")
                status["notes"].append(note)
                fn("pucktracker-camera", "frames").spawn(game_id)
        status["state"] = "done"
        status["finished"] = time.time()
        save()
        return status
    except Exception as e:
        for s in status["steps"]:
            if s["state"] == "running":
                s["state"] = "failed"
        status["state"] = "failed"
        status["error"] = str(e)[-600:]
        save()
        raise


CLS_OF_FIX = {"x": "other", "r": "ref"}


def migrate_labels(game_id: str, jersey: str) -> dict:
    """After team cuts, move per-track labels (sorted players, rink click fixes, jersey tags) from each cut
    track to its pieces: a team label goes to the pieces the model gave that team (the longest piece if none),
    "other" to the longest piece, and "mixed" is dropped (the cut is the answer to it). Pool entries for a
    cut track point at its longest piece, or the pieces that carry its label. Backups: *_before_teamcut.json."""
    d = DATA / "games" / game_id
    game = json.loads((d / "game.json").read_text())
    ours = "w" if jersey == "white" else "b"
    pieces = {}
    for i, p in enumerate(game["parts"]):
        tc = DATA / "out" / pathlib.Path(p["file"]).stem / "teamcut.json"
        if tc.exists():
            for t, v in json.loads(tc.read_text())["cuts"].items():
                pieces[f"{i}:{t}"] = [(f"{i}:{pc['id']}", pc["cls"], pc["secs"]) for pc in v]

    def targets(k, cls):
        ps = pieces[k]
        if cls in ("ours", "them", "ref"):
            hit = [q for q, c, _ in ps if c == cls]
            if hit:
                return hit
        return [max(ps, key=lambda x: x[2])[0]]

    def backup(path):
        b = path.with_name(path.stem + "_before_teamcut.json")
        if not b.exists():
            b.write_bytes(path.read_bytes())
        return json.loads(b.read_text())

    n = {"sort": 0, "fix": 0, "tags": 0, "dropped_mixed": 0}
    sl = d / "sort" / "labels.json"
    if sl.exists():
        new = {}
        for k, v in backup(sl).items():
            if k not in pieces:
                new[k] = v
            elif v in ("ours", "them", "ref", "other"):
                for q in targets(k, v):
                    new[q] = v
                n["sort"] += 1
            else:
                n["dropped_mixed"] += 1
        sl.write_text(json.dumps(new))
    tf = d / "rink" / "team_fix.json"
    if tf.exists():
        new = {}
        for k, v in backup(tf).items():
            if k not in pieces:
                new[k] = v
            else:
                for q in targets(k, CLS_OF_FIX.get(v, "ours" if v == ours else "them")):
                    new[q] = v
                n["fix"] += 1
        tf.write_text(json.dumps(new))
    (d / "rink" / "dot_fix.json").unlink(missing_ok=True)
    tg = d / "tags.json"
    tags_dict = modal.Dict.from_name("pucktracker-tags", create_if_missing=True)
    src = tags_dict.get(game_id)
    if src is None and tg.exists():
        src = json.loads(tg.read_text())
    if src:
        if not (d / "tags_before_teamcut.json").exists():
            (d / "tags_before_teamcut.json").write_text(json.dumps(src))
        src = json.loads((d / "tags_before_teamcut.json").read_text())
        new = {}
        for k, v in src.items():
            if k not in pieces:
                new[k] = v
            else:
                for q in targets(k, "other" if v == "x" else "ours"):
                    new[q] = v
                n["tags"] += 1
        tg.write_text(json.dumps(new))
        tags_dict[game_id] = new
    pl = d / "sort" / "pool.json"
    if pl.exists():
        labels = json.loads(sl.read_text()) if sl.exists() else {}
        new = []
        for e in backup(pl):
            k = e["track"]
            if k not in pieces:
                new.append(e)
                continue
            lab = [q for q, _, _ in pieces[k] if q in labels]
            for q in lab or targets(k, None):
                new.append({"track": q, "guess": e.get("guess", "ours")})
        pl.write_text(json.dumps(new))
    return {"cut_tracks": len(pieces), **n}


@app.function(image=image, volumes={str(DATA): vol}, timeout=6 * 3600)
def untangle(game_id: str, rebuild: bool = True) -> dict:
    """Team-aware swap re-check for a game that is already processed: cut tracks where they change team,
    carry labels over, then redo boxes, team calls, the rink view and the sort pool.
    Re-running starts again from the original tracks (see teamcut)."""
    d = DATA / "games" / game_id
    vol.reload()
    game = json.loads((d / "game.json").read_text())
    jersey = "blue" if str(game.get("team_color", "white")).startswith("b") else "white"
    stats = list(fn("pucktracker-teammodel", "teamcut").starmap([(game_id, i, jersey, True) for i in range(len(game["parts"]))]))
    vol.reload()
    mig = migrate_labels(game_id, jersey)
    (d / "rink" / "colors.pkl").unlink(missing_ok=True)   # jersey colors are cached per track id
    vol.commit()
    res = {"teamcut": stats, "labels": mig}
    if rebuild:
        fn("pucktracker-games", "make_boxes").remote(game_id)
        list(fn("pucktracker-teammodel", "crops").starmap([(game_id, i) for i in range(len(game["parts"]))]))
        fn("pucktracker-teammodel", "torso").remote(game_id)
        res["predict"] = fn("pucktracker-teammodel", "predict").remote(game_id, jersey)
        if game.get("refs"):
            # the camera did not change, only track ids: rename tracks in the saved camera pass when possible
            rc = fn("pucktracker-rink", "relabel_cache").remote(game_id) if (d / "rink" / "chunks.pkl").exists() else {"ok": False}
            res["relabel"] = rc
            res["rink"] = fn("pucktracker-rink", "build").remote(game_id, only_produce=bool(rc.get("ok")))
            res["pool"] = fn("pucktracker-teammodel", "make_sort_pool").remote(game_id, keep=True)
    (d / "teamcut.json").write_text(json.dumps(res, default=str))
    vol.commit()
    return res


def start_coach(game_id: str):
    """First look for coaching moments once the rink view exists (sets up periods and our net by itself)."""
    try:
        fn("pucktracker-coach", "update").spawn(game_id, relearn=False)
    except Exception as e:
        print("coach update not started:", e)


@app.function(image=image, volumes={str(DATA): vol}, timeout=4 * 3600)
def finish_rink(game_id: str, only_produce: bool = False) -> dict:
    """After a new rink's camera is set up (overlay/refs/rinks.json + refs folder, rink app redeployed):
    attach it to a game that was processed without it, then redo team calls, the rink view and the sort pool."""
    import re
    d = DATA / "games" / game_id
    vol.reload()
    game = json.loads((d / "game.json").read_text())
    status = json.loads((d / "status.json").read_text())
    rinks = all_rinks()
    m = re.match(r"^(?:LiveBarn-\d+-\d+-)?(.*?)_\d{4}-\d{2}-\d{2}T\d{6}", game["parts"][0]["file"])
    key = m.group(1) if m else game.get("rink_key")
    if key not in rinks:
        raise ValueError(f"rink {key} is not set up")
    game.update(rink_key=key, rink=rinks[key]["name"], refs=rinks[key]["refs"])
    (d / "game.json").write_text(json.dumps(game, indent=2))
    status["state"] = "running"
    status["notes"] = []

    def mark(k, st, note=None):
        for s_ in status["steps"]:
            if s_["key"] == k:
                s_["state"] = st
                s_.pop("note", None)
                if note:
                    s_["note"] = note
        status["t"] = time.time()
        (d / "status.json").write_text(json.dumps(status))
        vol.commit()

    jersey = "blue" if str(game.get("team_color", "white")).startswith("b") else "white"
    mark("teams", "running")
    fn("pucktracker-teammodel", "torso").remote(game_id)
    r = fn("pucktracker-teammodel", "predict").remote(game_id, jersey)   # includes the new-opponent color check
    if r.get("skipped"):
        (d / "rink" / "team_pred.json").unlink(missing_ok=True)
    note = f"Jersey color rules only: no {jersey}-jersey model yet. Sorting players on this game trains one." if r.get("skipped") else None
    if (r.get("guard") or {}).get("lopsided"):
        note = (f"New opponent look: the {jersey} model called {round(100 * r['guard']['ours_share'])}% of players ours, "
                "so jersey colors were mixed in. Sort about 50 players on the sort page and press Retrain to teach it this opponent.")
    mark("teams", "done", note)
    mark("rink", "running")
    stats = fn("pucktracker-rink", "build").remote(game_id, only_produce=only_produce)
    mark("rink", "done")
    mark("sort", "running")
    fn("pucktracker-teammodel", "make_sort_pool").remote(game_id)
    mark("sort", "done")
    start_coach(game_id)
    status["state"] = "done"
    status["finished"] = time.time()
    (d / "status.json").write_text(json.dumps(status))
    vol.commit()
    return {"teams": r, "rink": stats}
