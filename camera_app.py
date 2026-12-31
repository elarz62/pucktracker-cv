"""Set up the camera for a new rink from the page, without a hand calibration (Eric 2026-12-29).

1. frames(game_id): when a game comes from a rink we don't know, take about 170 stills spread over the game
   (plus one right after puck drop, which shows center ice) into games/<id>/camera/frames/.
2. check(game_id, frame, points): the person clicks up to 8 known spots on one still (center line and both
   blue lines where they meet the far boards, the 4 neutral-zone dots, the center dot). A camera is fitted to
   those clicks in seconds and the rink lines are returned, so the page can show them before the long fit.
3. setup(game_id, frame, points): the full fit over all stills (overlay/calib_rink.py), keeps about 40
   well-fitting stills spread over the camera's pan as reference frames, saves the rink to the volume
   (rinks/<slug>/, listed in rinks/rinks.json, so no redeploy is needed), builds the rink view, then measures
   the near boards (bench spike), bench doors and end-zone depth from the dots and rebuilds with them.

Progress for the page: games/<id>/camera/status.json.
"""
import json
import pathlib
import re
import subprocess
import time

import modal

app = modal.App("pucktracker-camera")
vol = modal.Volume.from_name("pucktracker-videos")
DATA = pathlib.Path("/data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("opencv-python-headless==4.10.0.84", "numpy==1.26.4", "scipy==1.13.1")
    .add_local_file("overlay/calib_rink.py", "/root/calib_rink.py")
    .add_local_file("overlay/refs/methuen-1/rink.json", "/root/cfg_template.json")
)
W = 42.5
MAX_ERR = 30   # px: clicks further off than this from any camera are likely on the wrong spot
# the spots the page asks for, in rink feet (x along the rink, y across it; the camera sits at -y)
SPOTS = {
    "center_far": (0.0, W), "blue_left_far": (-25.0, W), "blue_right_far": (25.0, W),
    "dot_far_left": (-20.0, 22.0), "dot_far_right": (20.0, 22.0),
    "dot_near_left": (-20.0, -22.0), "dot_near_right": (20.0, -22.0), "center_dot": (0.0, 0.0),
}
# settings that are about the camera or the rink, not colors: the fit and the checks fill these in
GEOM = {"C", "k1", "k2", "blue", "doty", "goal", "refs", "dot_y_min", "near_boards_y", "goal_map", "bench_zones",
        "end_squeeze", "far_blue", "goal_lines", "calib_goal"}


def gdir(game_id):
    return DATA / "games" / game_id


def load_game(game_id):
    p = gdir(game_id) / "game.json"
    return json.loads(p.read_text())


def rink_key(game):
    m = re.match(r"^(?:LiveBarn-\d+-\d+-)?(.*?)_\d{4}-\d{2}-\d{2}T\d{6}", game["parts"][0]["file"])
    return m.group(1) if m else (game.get("rink_key") or game["id"])


def set_status(game_id, **kw):
    p = gdir(game_id) / "camera" / "status.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    st = json.loads(p.read_text()) if p.exists() else {}
    st.update(kw, t=time.time())
    p.write_text(json.dumps(st))
    vol.commit()
    return st


@app.function(image=image, volumes={str(DATA): vol}, cpu=4, timeout=3600)
def frames(game_id: str, n: int = 170) -> dict:
    """Stills named by game seconds (00000 = puck drop). Full-size frames from the original videos."""
    from concurrent.futures import ThreadPoolExecutor
    vol.reload()
    game = load_game(game_id)
    out = gdir(game_id) / "camera" / "frames"
    out.mkdir(parents=True, exist_ok=True)
    spans, t0 = [], 0.0
    for p in game["parts"]:
        spans.append((t0, p))
        t0 += p["end"] - p["start"]
    dur = t0
    want = sorted({1} | {int((k + 0.5) * dur / n) for k in range(n)})

    def grab(gt):
        off, p = max((s for s in spans if s[0] <= gt), key=lambda s: s[0])
        ft = p["start"] + gt - off
        dst = out / f"{gt:05d}.jpg"
        if not dst.exists():
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{ft:.2f}", "-i", str(DATA / "videos" / p["file"]),
                            "-frames:v", "1", "-q:v", "2", str(dst)])
        return dst.exists()

    with ThreadPoolExecutor(8) as ex:
        ok = sum(ex.map(grab, want))
    names = sorted(f.stem for f in out.glob("*.jpg"))
    (gdir(game_id) / "camera" / "frames.json").write_text(json.dumps(names))
    set_status(game_id, state="ready", step="Waiting for the camera setup clicks", frames=len(names))
    return {"frames": ok}


def look_at(C):
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot
    z = -np.asarray(C, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return Rot.from_matrix(np.array([x, y, z])).as_rotvec()


def fit_seed(points: dict) -> dict:
    """Camera from the clicks. A spot that is hard to see (Haverhill Blue's far neutral dots) is easy to
    misplace, so when the clicks don't agree, up to 2 of them are left out and named in the result."""
    cam = _fit_seed(points)
    if cam["err_px"] <= 12 or len(cam["used"]) < 7:
        return cam
    import itertools
    best = cam
    for n in (1, 2):
        for drop in itertools.combinations(cam["used"], n):
            if len(cam["used"]) - n < 6:
                continue
            c = _fit_seed({k: v for k, v in points.items() if k not in drop}, start=cam["_v"])
            if c["err_px"] < best["err_px"] * 0.6 and c["err_px"] <= 15:
                best = {**c, "dropped": list(drop)}
        if best is not cam:
            break
    return best


def _fit_seed(points: dict, start=None) -> dict:
    """Camera (turn r, zoom f, position C, lens k1) from the clicked spots. Tries a few starting places."""
    import numpy as np
    from scipy.optimize import least_squares
    import sys
    sys.path.insert(0, "/root")
    from calib_rink import Hcam, dist
    keys = [k for k in SPOTS if points.get(k)]
    px = np.array([points[k] for k in keys], float)
    free = False   # fitting line spacing from 8 clicks wanders (tested on Methuen); the full fit refines it
    free_k1 = len(keys) >= 6       # wide lenses bend the lines a lot (Haverhill Blue): fit k1 when there are enough clicks

    def world(v):
        b, dy = (v[8], v[9]) if free else (25.0, 22.0)
        return np.array([[SPOTS[k][0] * b / 25, SPOTS[k][1] * (dy / 22 if k.startswith("dot_") else 1)] for k in keys])

    def res(v):
        r, f, C = v[:3], v[3], v[4:7]
        k1 = v[7] if free_k1 else 0.0
        P = world(v)
        w = np.c_[P, np.ones(len(P))] @ Hcam(r, f, C).T
        if (w[:, 2] <= 1e-6).any():
            return np.full(2 * len(P), 1e3)
        return (dist(w[:, :2] / w[:, 2:], k1, 0.0) - px).ravel()

    lo = np.r_[-np.pi, -np.pi, -np.pi, 250, -30, -120, 3, -0.4, 21, 19]
    hi = np.r_[np.pi, np.pi, np.pi, 4000, 30, -25, 60, 0.4, 29, 24.5]
    best = None
    grid = [np.r_[look_at(C0), f0, C0, 0.0, 25.0, 22.0]
            for C0 in ([0, -45, 12], [0, -55, 18], [0, -40, 9], [0, -65, 25], [5, -50, 15], [-5, -50, 15]) for f0 in (900, 1500, 2400)]
    starts = [np.asarray(start, float)] + grid[1::4] if start is not None else grid
    for v0 in starts:
        if True:
            try:
                s = least_squares(res, v0, loss="soft_l1", f_scale=10, bounds=(lo, hi))
            except Exception:
                continue
            err = float(np.sqrt(np.mean((res(s.x).reshape(-1, 2) ** 2).sum(1))))
            if best is None or err < best[0]:
                best = (err, s.x)
    err, v = best
    return {"r": [float(a) for a in v[:3]], "f": float(v[3]), "C": [float(a) for a in v[4:7]],
            "k1": float(v[7]) if free_k1 else 0.0, "blue": float(v[8]) if free else 25.0, "doty": float(v[9]) if free else 22.0,
            "err_px": round(err, 1), "used": keys, "_v": [float(a) for a in v]}


def lines_px(cam: dict, dims=None) -> dict:
    """Rink lines drawn through a camera, as pixel polylines (for the page to check the clicks)."""
    import numpy as np
    import sys
    sys.path.insert(0, "/root")
    from calib_rink import Hcam, dist
    d = {"blue": 25.0, "goal": 89.0, "doty": 22.0, **(dims or {})}
    b, g = d["blue"], d["goal"]
    ys = np.linspace(-W, W, 60)
    xs = np.linspace(-(g + 11), g + 11, 120)
    segs = {"red": [np.c_[np.zeros_like(ys), ys], np.c_[np.full_like(ys, g), ys], np.c_[np.full_like(ys, -g), ys]],
            "blue": [np.c_[np.full_like(ys, b), ys], np.c_[np.full_like(ys, -b), ys]],
            "boards": [np.c_[xs, np.full_like(xs, W)], np.c_[xs, np.full_like(xs, -W)]],
            "dots": [np.array([[sx * 20, sy * d["doty"]]]) for sx in (-1, 1) for sy in (-1, 1)] + [np.array([[0.0, 0.0]])]}
    out = {}
    H = Hcam(np.array(cam["r"]), cam["f"], np.array(cam["C"]))
    for k, ls in segs.items():
        out[k] = []
        for P in ls:
            w = np.c_[P, np.ones(len(P))] @ H.T
            ok = w[:, 2] > 1e-6
            u = np.full((len(P), 2), 1e9)
            u[ok] = w[ok, :2] / w[ok, 2:]
            # only what the lens actually sees: lens bend is a polynomial that folds far-off points back into view
            ok &= (u[:, 0] > -150) & (u[:, 0] < 2070) & (u[:, 1] > -150) & (u[:, 1] < 1230)
            p = np.zeros_like(u)
            p[ok] = dist(u[ok], cam.get("k1", 0.0), cam.get("k2", 0.0))
            run = []
            for q, o in zip(p, ok):
                if o:
                    run.append([round(float(q[0]), 1), round(float(q[1]), 1)])
                elif run:
                    out[k].append(run)
                    run = []
            if run:
                out[k].append(run)
    return out


@app.function(image=image, volumes={str(DATA): vol}, cpu=2, timeout=300)
def check(game_id: str, frame: str, points: dict) -> dict:
    """Quick camera from the clicks plus the lines it implies, for the page to draw over the still."""
    pts = {k: v for k, v in (points or {}).items() if k in SPOTS and v}
    if len(pts) < 5:
        return {"ok": False, "error": "Click at least 5 of the spots (skip the ones you can't see)."}
    cam = fit_seed(pts)
    names = dict(zip(SPOTS, ["center line at the far boards", "left blue line at the far boards", "right blue line at the far boards",
                             "far-left dot", "far-right dot", "near-left dot", "near-right dot", "center dot"]))
    if cam.get("dropped"):
        cam["note"] = "Left out " + " and ".join(names[k] for k in cam["dropped"]) + ": they didn't agree with your other clicks."
    return {"ok": cam["err_px"] <= MAX_ERR, "camera": cam, "lines": lines_px(cam, {"blue": cam["blue"], "doty": cam["doty"]}),
            "error": None if cam["err_px"] <= MAX_ERR else
            f"Those clicks don't fit a camera (off by {cam['err_px']} px). Check that each click is on the spot the guide shows."}


def pick_refs(work: pathlib.Path, keep: int = 40):
    """Stills whose fitted lines sit on the paint, spread evenly over the camera's pan."""
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot
    rink = json.loads((work / "rink.json").read_text())
    rep = json.loads((work / "calib_report.json").read_text())["q"]
    good = []
    for r in rink["refs"]:
        q = rep.get(r["file"][4:-4]) or [None, None, None]
        red, blue, far = q
        if far is not None and far > 2.5:
            continue
        if red is not None and red > 4 and "red" in rink.get("paint_ok", ["red"]):
            continue
        if blue is not None and blue > 4 and "blue" in rink.get("paint_ok", []):
            continue
        zx = Rot.from_rotvec(r["r"]).as_matrix()[2]          # where the camera looks
        good.append((float(np.arctan2(zx[0], zx[1])), (far or 0) + (blue or 0), r))
    good.sort(key=lambda g: g[0])
    if len(good) > keep:
        pick = [good[int(round(i))] for i in np.linspace(0, len(good) - 1, keep)]
    else:
        pick = good
    return rink, [g[2] for g in pick], len(good)


def run_fit(fdir, seed: dict, work: pathlib.Path, log=print):
    """Full fit; if faint goal lines pull the goal depth to a bound (Methuen) or few stills fit, fit again
    without the goal lines (depth then comes from where the goalies stand, in tune())."""
    import shutil
    import sys
    sys.path.insert(0, "/root")
    import calib_rink
    for with_goal in (True, False):
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        sd = {**seed, "cfg": {**seed["cfg"], "calib_goal": with_goal}}
        (work / "seed.json").write_text(json.dumps(sd))
        calib_rink.main(str(fdir), str(work / "seed.json"), str(work))
        rink, refs, n_good = pick_refs(work)
        log(f"fit with goal lines {with_goal}: goal {rink['goal']:.1f}, {n_good} good stills")
        if with_goal and (not 80 <= rink["goal"] <= 97 or n_good < 12):
            continue
        if not with_goal or not 84 <= rink["goal"] <= 95:
            rink["goal"], rink["goal_lines"] = 89.0, False
        else:
            rink["goal_lines"] = True
        rink["calib_goal"] = with_goal
        return rink, refs, n_good


def paint_thresholds(im, cam, cfg) -> dict:
    """Faint paint (Haverhill Blue: pinkish center line, pale blue lines) needs lower color thresholds. For
    each line color take the strictest threshold at which the clicked camera's lines land on paint, unless the
    mask then covers too much of the picture to mean anything. Lines that never land are left out of the
    checks that pick reference stills."""
    import numpy as np
    import sys
    sys.path.insert(0, "/root")
    from calib_rink import masks, project, bilinear, S, world
    WM = world({"blue": 25.0, "goal": 89.0, "doty": 22.0}, False)
    ok = {}
    for k, key, ths in (("red", "tred", (20, 15, 12, 10, 8, 6)), ("blue", "tblue", (15, 12, 10, 8))):
        p, inview = project(WM[k], np.array(cam["C"]), np.array(cam["r"]), cam["f"], cam["k1"], 0.0)
        for t in ths:
            m = masks(im, {**cfg, key: t})[k]
            q = p[inview] * S
            h, w = m.shape
            ins = (q[:, 0] > 0) & (q[:, 0] < w - 1) & (q[:, 1] > 0) & (q[:, 1] < h - 1)
            if ins.sum() < 10:
                break
            d = float(np.median(bilinear(m, q[ins]))) / S
            if (m == 0).mean() > 0.08:
                break
            if d <= 2.5:
                cfg[key] = t
                ok[k] = t
                break
    gate = [k for k in ("blue", "far") if k == "far" or k in ok] + (["red"] if "red" in ok and "blue" not in ok else [])
    cfg["calib_gate"] = gate
    cfg["paint_ok"] = sorted(ok) + ["far"]
    print("paint thresholds", ok, "gate", gate)
    return ok


def far_mask_choice(im, cam, cfg) -> bool:
    """True when the far boards read as blue (blue kickplate, Methuen) rather than the usual yellow."""
    import numpy as np
    import sys
    sys.path.insert(0, "/root")
    from calib_rink import masks, project, bilinear, S
    xs = np.linspace(-70, 70, 120)
    p, ok = project(np.c_[xs, np.full_like(xs, W)], np.array(cam["C"]), np.array(cam["r"]), cam["f"], cam["k1"], 0.0)
    sc = {}
    for fb in (False, True):
        m = masks(im, {**cfg, "far_blue": fb})["far"]
        q = p[ok] * S
        h, w = m.shape
        ins = (q[:, 0] > 0) & (q[:, 0] < w - 1) & (q[:, 1] > 0) & (q[:, 1] < h - 1)
        sc[fb] = float(np.median(bilinear(m, q[ins]))) if ins.sum() > 10 else 99.0
    print("far boards mask distance", sc)
    return sc[True] < sc[False]


def bench_finder(X, Y, e, bw=4.0, k=2.5, pad=2.0, gap=4.0, xlim=64.0):
    """Stretches of the near boards (raw x, ft) where people crowd the boards: benches, penalty box, glass."""
    import numpy as np
    xb = np.arange(-xlim, xlim + .1, bw)
    n_at = np.histogram(X[(Y < e + 4) & (Y >= e - 6)], xb)[0]
    n_ref = np.histogram(X[(Y >= e + 6) & (Y < e + 10)], xb)[0]
    if n_ref.max() == 0:
        return []
    r = n_at / (n_ref + 0.02 * n_ref.max() + 1)
    base = max(float(np.median(r[n_ref > 0.05 * n_ref.max()])), 0.05)
    zones = []
    for j in np.flatnonzero(r > k * base):
        x0, x1 = float(xb[j] - pad), float(xb[j + 1] + pad)
        if zones and x0 - zones[-1][1] <= gap:
            zones[-1][1] = x1
        else:
            zones.append([x0, x1])
    return zones


def board_x(y):
    """Where the end boards are, in rink-diagram feet, at side-to-side position y (28 ft corners)."""
    import numpy as np
    ay = np.minimum(np.abs(np.asarray(y, float)), 42.5)
    return np.where(ay <= 14.5, 100.0, 72 + np.sqrt(np.maximum(28.0 ** 2 - (ay - 14.5) ** 2, 0)))


def end_squeeze(X, Y, b, g, q=99.0, n_min=200):
    """Per end and per 5 ft of side-to-side position, how much to pull the end zones in so the farthest dots land
    at the end boards. The camera fit can stretch one corner (Haverhill Blue 2026-12-30: far right corner dots ran
    to 105-120 ft, a kid 25 ft in front of the net showed behind it). Only pulls in, never pushes out, since players
    do not always reach the near corners. X, Y raw ft. Returns {"y": [...], "-1": [k...], "1": [k...]}."""
    import numpy as np
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    ax, sx = np.abs(X), np.sign(X)
    std = np.where(ax <= g, 25 + (ax - b) * 64 / (g - b), 89 + (ax - g) * 64 / (g - b))
    ys = np.arange(-37.5, 40, 5.0)
    out = {"y": ys.tolist()}
    for s in (-1, 1):
        ks = []
        for yc in ys:
            m = (sx == s) & (np.abs(Y - yc) <= 5) & (ax > b)
            if m.sum() < n_min:
                ks.append(1.0)
                continue
            far = float(np.percentile(std[m], q))
            ks.append(round(float(min(1.0, (board_x(yc) - 1 - 25) / max(far - 25, 1e-6))), 3))
        out[str(s)] = ks
    return out


def tune(game_id: str, rdir: pathlib.Path) -> dict:
    """Measure the near boards, bench doors and end-zone depth from the first build's dots."""
    import numpy as np
    rink = json.loads((rdir / "rink.json").read_text())
    rd = gdir(game_id) / "rink"
    b, g = rink["blue"], rink.get("goal_map", rink["goal"])
    xs, ys, gs = [], [], []
    goalies = set(json.loads((rd / "meta.json").read_text()).get("goalies", []))
    for f in sorted(rd.glob("[0-9]*.json"), key=lambda p: int(p.stem)):
        for _, ds in json.loads(f.read_text())["frames"][::2]:
            for d in ds:
                if len(d) > 4 and d[4] == 0:
                    xs.append(d[1])
                    ys.append(d[2])
                    gs.append(d[0] in goalies)
    X, Y, GL = np.array(xs), np.array(ys), np.array(gs, bool)
    sx, ax = np.sign(X), np.abs(X)
    raw = sx * np.where(ax <= 25, ax * b / 25, b + (ax - 25) * (g - b) / 64)
    out = {}
    # near boards: bench rows make a spike in how many dots sit at each depth near the near boards
    h, e = np.histogram(Y, bins=np.arange(-46, -27, 1.0))
    base = max(np.median(h[e[:-1] >= -34]), 1)
    spike = [e[i] for i in range(len(h)) if e[i] < -34 and h[i] > 3 * base]
    if spike:
        dmin = float(min(-34.0, max(-42.0, max(spike) + 1.5)))
    else:
        # no bench spike: the camera fit can squeeze the near side (Haverhill Blue: dots stop at -38), so cut
        # just inside where the dots start
        lo = [e[i] for i in range(len(h)) if h[i] > 0.05 * h.max()]
        dmin = float(min(-34.0, max(-42.0, lo[0]))) if lo else -42.0
    nr = rd / "near_rows.npz"
    if nr.exists():
        # better: from the build's rows before any cutoff, leaving out the bench stretches. Walk down from normal
        # play (12 to 16 ft in) while each 1 ft row of depth still holds half the usual count. Bench rows no longer
        # decide the cut, the bench zones handle them. Checked 2026-12-29: Methuen -40 and Haverhill Gold -40
        # (both set by hand before), Haverhill Blue -36.
        d = np.load(nr)
        NX, NY = d["X"].astype(float), d["Y"].astype(float)
        keep = np.ones(len(NX), bool)
        for a, c in bench_finder(NX, NY, -38.0):
            keep &= ~((NX >= a) & (NX <= c))
        h, e = np.histogram(NY[keep], bins=np.arange(-46, -26, 1.0))
        ref = max(np.median(h[-5:]), 1)
        j = len(h) - 1
        while j > 0 and h[j - 1] >= 0.5 * ref:
            j -= 1
        dmin = float(min(-34.0, max(-40.0, e[j])))
    out["dot_y_min"] = out["near_boards_y"] = round(dmin, 1)
    # end-zone depth: the goalies' dots near the middle of each net should land 84 to 86 ft out. The camera fit
    # can squeeze the ends a lot (Haverhill Blue goalies at about 64 raw ft), so look well inside the zone.
    gx = np.abs(raw[GL & (np.abs(Y) < 6) & (np.abs(X) > 50)])
    if len(gx) > 300:
        h, e = np.histogram(gx, bins=np.arange(45, 100, 1.0))
        k = np.convolve(h, np.ones(3) / 3, "same")
        peak = e[int(np.argmax(k))] + 0.5
        out["goal_map"] = round(float(min(95.0, max(60.0, b + (peak - b) * 64 / 60))), 1)
        out["goalie_peak_raw"] = round(float(peak), 1)
    # ends, per side and per 5 ft across: pull a stretched corner in so the farthest dots reach the end boards.
    # Reads the build's raw rows from before the board clamp (the dots themselves are already clamped).
    er = rd / "end_rows.npz"
    if er.exists():
        d = np.load(er)
        out["end_squeeze"] = end_squeeze(d["X"].astype(float), d["Y"].astype(float), b, out.get("goal_map", g))
    # benches, penalty box and fans at the glass along the near boards. Two sources, combined:
    # 1. the stretches the person marked in the setup dialog (seed.json "benches", rink-diagram feet)
    # 2. a finder: per 4 ft stretch, rows at the boards (4 ft inside the cutoff and 6 ft behind it) against rows
    #    6 to 10 ft inside (normal play). Benches run 2.5x the usual ratio or more. Reads the build's
    #    near_rows.pkl (before the cutoffs), not the dots. Checked 2026-12-29 on Methuen (matches the hand cut),
    #    Haverhill Gold and Haverhill Blue (finds the bench Eric saw as dot 105). The old bump finder on dots
    #    caught only the busiest part of each bench.
    ymax = round(dmin + 3, 1)
    zones = []
    seed_p = rdir / "seed.json"
    marked = json.loads(seed_p.read_text()).get("benches") if seed_p.exists() else None
    for x0, x1 in marked or []:
        a, c = sorted(float(v) for v in (x0, x1))
        gm = out.get("goal_map", g)   # marks are in the diagram's feet, which use the new end-zone depth
        r0, r1 = (float(np.sign(v) * (abs(v) * b / 25 if abs(v) <= 25 else b + (abs(v) - 25) * (gm - b) / 64)) for v in (a, c))
        zones.append([round(r0 - 3, 1), round(r1 + 3, 1)])
    out["benches_marked"] = len(zones)
    if nr.exists():
        found = bench_finder(NX, NY, dmin)
        out["benches_found"] = found
        zones += found
    zones.sort()
    merged = []
    for z in zones:
        if merged and z[0] <= merged[-1][1] + 2:
            merged[-1][1] = max(merged[-1][1], z[1])
        else:
            merged.append(list(z))
    out["bench_zones"] = [[z[0], z[1], ymax] for z in merged]
    return out


@app.function(image=image, volumes={str(DATA): vol}, cpu=8, memory=16384, timeout=4 * 3600)
def setup(game_id: str, frame: str, points: dict) -> dict:
    import numpy as np
    import cv2
    import shutil
    import sys
    sys.path.insert(0, "/root")
    import calib_rink
    vol.reload()
    game = load_game(game_id)
    key = rink_key(game)
    slug = re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")
    rdir = DATA / "rinks" / slug
    work = rdir / "work"
    fdir = gdir(game_id) / "camera" / "frames"
    try:
        set_status(game_id, state="running", step="Fitting the camera to your clicks", pct=2, error=None, rink=slug, started=time.time())
        cam = fit_seed({k: v for k, v in points.items() if k in SPOTS and v})
        if cam["err_px"] > MAX_ERR:
            raise ValueError(f"the clicks don't fit a camera (off by {cam['err_px']} px)")
        cfg = {k: v for k, v in json.loads(pathlib.Path("/root/cfg_template.json").read_text()).items() if k not in GEOM}
        im = cv2.imread(str(fdir / f"{frame}.jpg"))
        cfg["far_blue"] = far_mask_choice(im, cam, cfg)
        paint_thresholds(im, cam, cfg)
        cfg["calib_goal"] = True
        names = sorted(f.stem for f in fdir.glob("*.jpg"))
        seed = {"cfg": cfg, "k1": cam["k1"], "k2": 0.0, "C": cam["C"], "dims": {"blue": cam["blue"], "doty": cam["doty"], "goal": 89.0},
                "frame_index": names.index(frame), "r": cam["r"], "f": cam["f"], "frame": frame}
        rdir.mkdir(parents=True, exist_ok=True)
        seed["benches"] = [[float(a), float(c)] for a, c in (points.get("benches") or [])][:4]
        (rdir / "seed.json").write_text(json.dumps(seed))
        vol.commit()
        return finish_setup(game_id, game, key, slug, seed)
    except Exception as e:
        import traceback
        traceback.print_exc()
        set_status(game_id, state="failed", error=str(e)[-300:])
        raise


def finish_setup(game_id, game, key, slug, seed):
    import shutil
    rdir = DATA / "rinks" / slug
    work = rdir / "work"
    fdir = gdir(game_id) / "camera" / "frames"
    try:
        set_status(game_id, step="Fitting the camera over the whole game (30 to 60 minutes)", pct=5)
        rink, refs, n_good = run_fit(fdir, seed, work)
        if n_good < 12:
            raise ValueError(f"only {n_good} stills fit the rink lines well; try the setup again with clicks on another still")
        rink["refs"] = refs
        for f in rdir.glob("ref_*.jpg"):
            f.unlink()
        for r in refs:
            shutil.copy(work / r["file"], rdir / r["file"])
        (rdir / "rink.json").write_text(json.dumps(rink, indent=1))
        shutil.copy(work / "sheet.jpg", gdir(game_id) / "camera" / "sheet.jpg")
        reg_p = DATA / "rinks" / "rinks.json"
        reg = json.loads(reg_p.read_text()) if reg_p.exists() else {}
        name = game.get("rink") if game.get("rink") not in (None, "", "Unknown rink") else key.replace("_", " ")
        reg[key] = {"name": name, "refs": slug, "set_up": time.time(), "from_game": game_id}
        reg_p.write_text(json.dumps(reg, indent=1))
        game.update(rink_key=key, rink=name, refs=slug)
        (gdir(game_id) / "game.json").write_text(json.dumps(game, indent=2))
        vol.commit()
        set_status(game_id, step="Mapping the game onto the rink (about 15 minutes)", pct=55, refs=len(refs),
                   fit={"C": [round(c, 1) for c in rink["C"]], "goal": round(rink["goal"], 1), "blue": round(rink["blue"], 1)})
        modal.Function.from_name("pucktracker-rink", "build").remote(game_id)
        vol.reload()
        set_status(game_id, step="Measuring the near boards, bench doors and end zones", pct=80)
        tuned = tune(game_id, rdir)
        rink = json.loads((rdir / "rink.json").read_text())
        rink.update({k: v for k, v in tuned.items() if k not in ("goalie_peak_raw", "benches_found", "benches_marked")})
        (rdir / "rink.json").write_text(json.dumps(rink, indent=1))
        vol.commit()
        set_status(game_id, step="Redoing teams, dots and the sort page with the new settings", pct=85, tuned=tuned)
        modal.Function.from_name("pucktracker-ingest", "finish_rink").remote(game_id, only_produce=True)
        set_status(game_id, state="done", step="Camera set up", pct=100)
        return {"rink": slug, "refs": len(refs), "tuned": tuned}
    except Exception as e:
        import traceback
        traceback.print_exc()
        set_status(game_id, state="failed", error=str(e)[-300:])
        raise


@app.function(image=image, volumes={str(DATA): vol}, cpu=2, memory=8192, timeout=3600)
def retune(game_id: str, slug: str) -> dict:
    """Measure the near boards, bench doors and end-zone depth again from the current dots and rebuild."""
    vol.reload()
    rdir = DATA / "rinks" / slug
    rink = json.loads((rdir / "rink.json").read_text())
    for k in ("goal_map", "dot_y_min", "near_boards_y", "bench_zones", "end_squeeze"):   # measure from an untrimmed build
        rink.pop(k, None)
    (rdir / "rink.json").write_text(json.dumps(rink, indent=1))
    vol.commit()
    modal.Function.from_name("pucktracker-rink", "build").remote(game_id, only_produce=True)
    vol.reload()
    tuned = tune(game_id, rdir)
    rink = json.loads((rdir / "rink.json").read_text())
    rink.update({k: v for k, v in tuned.items() if k not in ("goalie_peak_raw", "benches_found", "benches_marked")})
    (rdir / "rink.json").write_text(json.dumps(rink, indent=1))
    vol.commit()
    modal.Function.from_name("pucktracker-ingest", "finish_rink").remote(game_id, only_produce=True)
    set_status(game_id, tuned=tuned)
    return tuned


@app.function(image=image, volumes={str(DATA): vol}, cpu=4, timeout=3600)
def retune_game(game_id: str) -> dict:
    """The page's "Re-measure ends and benches": retune for the rink this game was played at (cents, no new fit)."""
    vol.reload()
    game = load_game(game_id)
    reg = json.loads((DATA / "rinks" / "rinks.json").read_text())
    ent = reg.get(rink_key(game))
    if not ent:
        raise ValueError("This rink was set up by hand, not from the page. Use Redo camera setup instead.")
    set_status(game_id, state="running", step="Re-measuring the ends, near boards and benches", pct=50, started=time.time())
    try:
        tuned = retune.local(game_id, ent["refs"])
    except Exception as e:
        set_status(game_id, state="failed", error=str(e)[:300])
        raise
    set_status(game_id, state="done", step="Re-measured", pct=100, tuned=tuned)
    return tuned


@app.function(image=image, volumes={str(DATA): vol}, cpu=8, memory=16384, timeout=4 * 3600)
def resume(game_id: str, redo_thresholds: bool = True) -> dict:
    """Run the setup again from the saved clicks (rinks/<slug>/seed.json, or the last fit's seed)."""
    import cv2
    vol.reload()
    game = load_game(game_id)
    key = rink_key(game)
    slug = re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-")
    rdir = DATA / "rinks" / slug
    sp = rdir / "seed.json" if (rdir / "seed.json").exists() else rdir / "work" / "seed.json"
    seed = json.loads(sp.read_text())
    names = sorted(f.stem for f in (gdir(game_id) / "camera" / "frames").glob("*.jpg"))
    frame = seed.get("frame") or names[seed["frame_index"]]
    if redo_thresholds:
        im = cv2.imread(str(gdir(game_id) / "camera" / "frames" / f"{frame}.jpg"))
        cam = {"C": seed["C"], "r": seed["r"], "f": seed["f"], "k1": seed["k1"]}
        cfg = {k: v for k, v in json.loads(pathlib.Path("/root/cfg_template.json").read_text()).items() if k not in GEOM}
        cfg["far_blue"] = far_mask_choice(im, cam, cfg)
        paint_thresholds(im, cam, cfg)
        seed["cfg"] = cfg
        seed["frame"] = frame
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "seed.json").write_text(json.dumps(seed))
    set_status(game_id, state="running", error=None, pct=5, rink=slug, started=time.time())
    return finish_setup(game_id, game, key, slug, seed)


@app.function(image=image, volumes={str(DATA): vol}, cpu=8, memory=16384, timeout=3 * 3600)
def trial(game_id: str, frame: str, points: dict) -> dict:
    """The fit part of setup() into tmp/camera_trial/<game>/, touching no rink or game: for testing on a
    rink that is already set up by hand, to compare the two."""
    import cv2
    import shutil
    import sys
    sys.path.insert(0, "/root")
    import calib_rink
    vol.reload()
    fdir = gdir(game_id) / "camera" / "frames"
    work = DATA / "tmp" / "camera_trial" / game_id
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    cam = fit_seed({k: v for k, v in points.items() if k in SPOTS and v})
    cfg = {k: v for k, v in json.loads(pathlib.Path("/root/cfg_template.json").read_text()).items() if k not in GEOM}
    cfg["far_blue"] = far_mask_choice(cv2.imread(str(fdir / f"{frame}.jpg")), cam, cfg)
    cfg["calib_goal"] = True
    names = sorted(f.stem for f in fdir.glob("*.jpg"))
    seed = {"cfg": cfg, "k1": cam["k1"], "k2": 0.0, "C": cam["C"], "dims": {"blue": cam["blue"], "doty": cam["doty"], "goal": 89.0},
            "frame_index": names.index(frame), "r": cam["r"], "f": cam["f"]}
    rink, refs, n_good = run_fit(fdir, seed, work)
    vol.commit()
    return {"seed": cam, "far_blue": cfg["far_blue"], "C": rink["C"], "k1": rink["k1"], "k2": rink["k2"], "blue": rink["blue"],
            "doty": rink["doty"], "goal": rink["goal"], "goal_lines": rink["goal_lines"], "good": n_good, "refs": len(refs)}
