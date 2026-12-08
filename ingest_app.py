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
    ("master", "Building the game video"),
    ("boxes", "Placing player boxes on the video"),
    ("teams", "Sorting players into teams with the current model"),
    ("rink", "Mapping players onto the rink"),
    ("sort", "Picking players for the sort page"),
]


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
        else:
            note = "New rink: the camera needs a one-time setup before the rink view works."
            mark("rink", "skipped", note)
            mark("sort", "skipped", "Needs the rink view first.")
            status["notes"].append(note)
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


@app.function(image=image, volumes={str(DATA): vol}, timeout=4 * 3600)
def finish_rink(game_id: str) -> dict:
    """After a new rink's camera is set up (overlay/refs/rinks.json + refs folder, rink app redeployed):
    attach it to a game that was processed without it, then redo team calls, the rink view and the sort pool."""
    import re
    d = DATA / "games" / game_id
    vol.reload()
    game = json.loads((d / "game.json").read_text())
    status = json.loads((d / "status.json").read_text())
    rinks = json.loads(pathlib.Path("/root/rinks.json").read_text())
    m = re.match(r"^(.*?)_\d{4}-\d{2}-\d{2}T\d{6}", game["parts"][0]["file"])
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
    stats = fn("pucktracker-rink", "build").remote(game_id)
    mark("rink", "done")
    mark("sort", "running")
    fn("pucktracker-teammodel", "make_sort_pool").remote(game_id)
    mark("sort", "done")
    status["state"] = "done"
    status["finished"] = time.time()
    (d / "status.json").write_text(json.dumps(status))
    vol.commit()
    return {"teams": r, "rink": stats}
