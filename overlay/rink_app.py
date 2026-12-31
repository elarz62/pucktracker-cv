"""Full-game rink view: map every frame to the ice, then turn tracker boxes into top-down dots.

    modal run --detach overlay/rink_app.py::build --game-id 2026-09-26

Per rink, overlay/refs/<game>/rink.json holds the fixed camera (position, lens k1), the measured rink
dims and a set of reference frames with known pose. Each 60 s chunk of each game file is mapped in its
own container: anchor the first frame to the best-matching reference frame, then follow the camera
frame to frame (6 fps), snapping a 4-parameter camera (pan/tilt/roll + zoom) to the painted lines, and
re-anchor every 2 s when that fits the lines better.

Output on the volume, master timeline (t=0 at puck drop):
    /data/games/<id>/rink/meta.json        dims, lens, minutes
    /data/games/<id>/rink/<minute>.json     dots at 12 fps, camera per 1/6 s, footprint, line-check flags
"""
import json
import pathlib
import subprocess

import modal

app = modal.App("pucktracker-rink")
vol = modal.Volume.from_name("pucktracker-videos")
DATA = pathlib.Path("/data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("opencv-python-headless==4.10.0.84", "numpy==1.26.4", "scipy==1.13.1", "pandas==2.2.3", "scikit-learn==1.5.2")
    .add_local_dir(pathlib.Path(__file__).parent / "refs", "/root/refs")
    .add_local_dir(pathlib.Path(__file__).parent.parent / "games", "/root/games")
)
W = 42.5
S = 0.5  # mask scale


# ---------------------------------------------------------------- camera model

def load_game(game_id: str) -> dict:
    """Game definition: the repo copy for the original games, else the one written by an upload."""
    p = pathlib.Path("/root/games") / f"{game_id}.json"
    if p.exists():
        return json.loads(p.read_text())
    return json.loads((DATA / "games" / game_id / "game.json").read_text())


def refs_dir(game_id: str, game: dict = None) -> pathlib.Path:
    """Camera calibration folder. Uploaded games reuse the calibration of the same rink."""
    game = game or load_game(game_id)
    name = game.get("refs") or game_id
    v = DATA / "rinks" / name          # rinks set up from the page (camera_app.py) live on the volume
    return v if (v / "rink.json").exists() else pathlib.Path("/root/refs") / name

def _np():
    import numpy as np
    return np


def Hcam(r, f, C):
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot
    K = np.array([[f, 0, 960], [0, f, 540], [0, 0, 1.0]])
    return K @ Rot.from_rotvec(r).as_matrix() @ np.array([[1, 0, -C[0]], [0, 1, -C[1]], [0, 0, -C[2]]])


def Pcam(r, f, C):
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot
    K = np.array([[f, 0, 960], [0, f, 540], [0, 0, 1.0]])
    return K @ Rot.from_rotvec(r).as_matrix() @ np.c_[np.eye(3), -np.asarray(C)[:, None]]


def _k(k):
    return (float(k[0]), float(k[1])) if isinstance(k, (tuple, list)) else (float(k), 0.0)


def dist(p, k):
    """Radial lens: k is k1 or (k1, k2), radius normalized by 960 px around the image center."""
    import numpy as np
    k1, k2 = _k(k)
    u = (np.asarray(p, float) - [960, 540]) / 960.0
    r2 = (u ** 2).sum(-1, keepdims=True)
    return u * (1 + k1 * r2 + k2 * r2 ** 2) * 960 + [960, 540]


def undist(p, k):
    import numpy as np
    k1, k2 = _k(k)
    q = (np.asarray(p, float) - [960, 540]) / 960.0
    u = q.copy()
    for _ in range(20):
        r2 = (u ** 2).sum(-1, keepdims=True)
        u = q / (1 + k1 * r2 + k2 * r2 ** 2)
    return u * 960 + [960, 540]


class Mapper:
    def __init__(self, cfg, refdir):
        import cv2
        import numpy as np
        self.cfg, self.C, self.k1 = cfg, np.array(cfg["C"]), (cfg["k1"], cfg.get("k2", 0.0))
        b, dy = cfg["blue"], cfg["doty"]
        P = {"red": [], "blue": [], "yel": []}
        ys = np.arange(-W, W + .01, 0.5)
        P["red"].append(np.c_[np.zeros_like(ys), ys])
        a = np.linspace(0, np.pi, 50)
        P["red"].append(np.c_[10 * np.cos(a), -W + 10 * np.sin(a)])
        for sx in (-1, 1):
            P["blue"].append(np.c_[np.full_like(ys, sx * b), ys])
            for sy in (-1, 1):
                a = np.linspace(0, 2 * np.pi, 10, endpoint=False)
                P["red"].append(np.c_[sx * (b - 5) + 0.9 * np.cos(a), sy * dy + 0.9 * np.sin(a)])
        if cfg.get("goal_lines"):
            g = cfg["goal"]
            yg = np.arange(-W + 12, W - 12 + .01, 0.5)
            for sx in (-1, 1):
                P["red"].append(np.c_[np.full_like(yg, sx * g), yg])
        xm = cfg.get("far_x", 40)
        xs = np.arange(-xm, xm + .01, 0.5)
        P["yel"].append(np.c_[xs, np.full_like(xs, W)])
        # drop line samples the near boards hide from a low camera (Sep 19: ice_y_min -30)
        ymin = cfg.get("ice_y_min", -W - 1)
        self.n_center = int((P["red"][0][:, 1] >= ymin).sum())
        self.M = {k: (lambda a: a[a[:, 1] >= ymin])(np.vstack(v)) for k, v in P.items()}
        self.WG = {"red": 1.0, "blue": 0.7, "yel": 1.0}
        self.GRID = np.array([[x, y] for x in (200, 960, 1720) for y in (300, 650, 1000)], float)
        self.sift = cv2.SIFT_create(3000)
        self.bf = cv2.BFMatcher()
        self.refs = []
        for r in cfg["refs"]:
            im = cv2.imread(str(refdir / r["file"]), 0)
            k, d = self.sift.detectAndCompute(im, None)
            self.refs.append((np.float32([p.pt for p in k]), d, np.array(r["r"]), r["f"]))

    def feats(self, gray, boxes):
        import cv2
        import numpy as np
        m = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(m, (int(x1) - 10, int(y1) - 10), (int(x2) + 10, int(y2) + 10), 0, -1)
        k, d = self.sift.detectAndCompute(gray, m)
        return np.float32([p.pt for p in k]), d

    def match(self, fa, fb, min_inl=40):
        import cv2
        import numpy as np
        (pa, da), (pb, db) = fa, fb
        if da is None or db is None or len(da) < 10 or len(db) < 10:
            return None, 0
        ms = [m for m, n in (x for x in self.bf.knnMatch(da, db, k=2) if len(x) == 2) if m.distance < 0.75 * n.distance]
        if len(ms) < 20:
            return None, 0
        a = pa[[m.queryIdx for m in ms]]
        b = pb[[m.trainIdx for m in ms]]
        H, inl = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
        n = int(inl.sum()) if inl is not None else 0
        return (H if n >= min_inl else None), n

    def masks(self, bgr, boxes):
        import cv2
        import numpy as np
        cfg = self.cfg
        im = cv2.resize(bgr, None, fx=S, fy=S, interpolation=cv2.INTER_AREA).astype(np.float32)
        bb, gg, rr = cv2.split(im)
        m = {"red": rr - (gg + bb) / 2 > cfg["tred"], "blue": bb - (rr + gg) / 2 > cfg["tblue"],
             "yel": (rr + gg) / 2 - bb > cfg["tyel"]}
        if cfg.get("blue_local"):
            # faint blue lines on bright ice: compare blueness and darkness with the surrounding 31 px
            bl = bb - (rr + gg) / 2
            bgb = cv2.medianBlur(np.clip(bl + 50, 0, 255).astype(np.uint8), 31).astype(np.float32) - 50
            gray = (bb + gg + rr) / 3
            gbg = cv2.medianBlur(np.clip(gray, 0, 255).astype(np.uint8), 31).astype(np.float32)
            m["blue"] = m["blue"] | (((bl - bgb) > 7) & (gbg - gray > 4))
        if cfg.get("far_blue"):
            m["yel"] = m["blue"].copy()
        occ = np.zeros(m["red"].shape, bool)
        for x1, y1, x2, y2 in boxes:
            occ[int(y1 * S):int(y2 * S) + 2, int(x1 * S):int(x2 * S) + 2] = True
        dt = {k: cv2.distanceTransform(1 - (v & ~occ).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32) for k, v in m.items()}
        return dt, occ

    def img(self, H, P):
        import numpy as np
        w = np.c_[P, np.ones(len(P))] @ H.T
        ok = w[:, 2] > 0
        p = np.full((len(P), 2), -1e4)
        p[ok] = w[ok, :2] / w[ok, 2:]
        p[ok] = dist(p[ok], self.k1)
        return p, ok

    def pose_from_H(self, x0, Himg):
        """4-parameter pose whose ice mapping best matches an image homography (rink -> image px)."""
        import numpy as np
        from scipy.optimize import least_squares
        Gi = np.linalg.inv(Himg)
        w = np.c_[undist(self.GRID, self.k1), np.ones(len(self.GRID))] @ Gi.T
        ok = w[:, 2] > 0
        Gw = w[ok, :2] / w[ok, 2:]
        tgt = self.GRID[ok]
        if len(Gw) < 4:
            return x0
        s = least_squares(lambda x: (self.img(Hcam(x[:3], x[3], self.C), Gw)[0] - tgt).ravel(), x0,
                          x_scale=[0.01, 0.01, 0.01, 20], loss="soft_l1", f_scale=5)
        return s.x

    def refine(self, x0, Hpred, dt, occ, prior=0.3, cap=12.0):
        import numpy as np
        from scipy.ndimage import map_coordinates
        from scipy.optimize import least_squares
        H0 = Hcam(x0[:3], x0[3], self.C)
        SEL = {}
        for k, P in self.M.items():
            p, ok = self.img(H0, P)
            q = p * S
            d = dt[k]
            ins = ok & (q[:, 0] >= 2) & (q[:, 0] < d.shape[1] - 3) & (q[:, 1] >= 2) & (q[:, 1] < d.shape[0] - 3)
            idx = np.flatnonzero(ins)
            if len(idx):
                qi = q[idx]
                idx = idx[~occ[qi[:, 1].astype(int), qi[:, 0].astype(int)]]
            SEL[k] = P[idx]
        if Hpred is not None:
            w = np.c_[undist(self.GRID, self.k1), np.ones(len(self.GRID))] @ np.linalg.inv(Hpred).T
            okg = w[:, 2] > 0
            Gw, Gimg = w[okg, :2] / w[okg, 2:], self.GRID[okg]

        def r(x):
            H = Hcam(x[:3], x[3], self.C)
            out = []
            for k, P in SEL.items():
                if not len(P):
                    continue
                p, ok = self.img(H, P)
                q = p * S
                d = dt[k]
                ins = ok & (q[:, 0] >= 0) & (q[:, 0] < d.shape[1] - 1) & (q[:, 1] >= 0) & (q[:, 1] < d.shape[0] - 1)
                v = np.full(len(P), cap)
                if ins.any():
                    qi = q[ins]
                    v[ins] = np.minimum(map_coordinates(d, [qi[:, 1], qi[:, 0]], order=1), cap)
                out.append(self.WG[k] * v * np.sqrt(200 / max(len(P), 200)))
            if Hpred is not None and len(Gw):
                out.append(prior * S * (self.img(H, Gw)[0] - Gimg).ravel())
            return np.concatenate(out) if out else np.zeros(1)

        s = least_squares(r, x0, loss="soft_l1", f_scale=2.0, x_scale=[0.01, 0.01, 0.01, 20])
        return s.x

    def quality(self, x, dt, occ):
        """Median line distance in full-res px for center line, blue lines, far boards (nan if not in view)."""
        import numpy as np
        from scipy.ndimage import map_coordinates
        H = Hcam(x[:3], x[3], self.C)
        row = []
        for k in ("red", "blue", "yel"):
            Pk = self.M[k] if k != "red" else self.M["red"][:self.n_center]
            p, ok = self.img(H, Pk)
            q = p * S
            d = dt[k]
            ins = ok & (q[:, 0] >= 0) & (q[:, 0] < d.shape[1] - 1) & (q[:, 1] >= 0) & (q[:, 1] < d.shape[0] - 1)
            if ins.sum() < 10:
                row.append(float("nan"))
                continue
            qi = q[ins]
            v = map_coordinates(d, [qi[:, 1], qi[:, 0]], order=1)
            v = v[~occ[qi[:, 1].astype(int), qi[:, 0].astype(int)]]
            row.append(float(np.median(v) / S) if len(v) else float("nan"))
        return row

    def anchor(self, f, x_prev=None):
        """Best reference match -> pose guess."""
        best = None
        for rp, rd, rr, rf in self.refs:
            H, n = self.match((rp, rd), f)
            if H is not None and (best is None or n > best[0]):
                best = (n, H, rr, rf)
        if best is None:
            return None
        n, Href2new, rr, rf = best
        Hn = Href2new @ Hcam(rr, rf, self.C)
        x0 = x_prev if x_prev is not None else __import__("numpy").r_[rr, rf]
        return self.pose_from_H(__import__("numpy").r_[rr, rf], Hn), Hn


def score(q, w=(1.0, 0.3, 1.0)):
    import numpy as np
    r, b, y = [0 if np.isnan(v) else v for v in q]
    return w[0] * r + w[1] * b + w[2] * y


@app.function(image=image, volumes={str(DATA): vol}, cpu=2, memory=6144, timeout=3600)
def map_chunk(game_id: str, part: int, file: str, t0: float, t1: float, fps_src: float) -> dict:
    import cv2
    import numpy as np
    import pandas as pd
    rd = refs_dir(game_id)
    cfg = json.loads((rd / "rink.json").read_text())
    mp = Mapper(cfg, rd)
    stem = pathlib.Path(file).stem
    tr = pd.read_csv(DATA / "out" / stem / "tracks.csv", usecols=["frame", "track_id", "x1", "y1", "x2", "y2"])
    tr = tr[(tr.frame >= (t0 - 1) * fps_src) & (tr.frame <= (t1 + 1) * fps_src)]
    byf = {f: g for f, g in tr.groupby("frame")}
    cmd = ["ffmpeg", "-v", "error", "-ss", str(t0), "-i", str(DATA / "videos" / file), "-t", str(t1 - t0),
           "-vf", "fps=6", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = 0
    poses, quals, src = [], [], []
    feats_rows = []
    x = None
    f_prev = None
    since_anchor = 99
    while True:
        buf = proc.stdout.read(1920 * 1080 * 3)
        if len(buf) < 1920 * 1080 * 3:
            break
        bgr = np.frombuffer(buf, np.uint8).reshape(1080, 1920, 3)
        t = t0 + n / 6.0
        fr = int(round(t * fps_src))
        g = byf.get(fr)
        boxes = g[["x1", "y1", "x2", "y2"]].values if g is not None else np.zeros((0, 4))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        f = mp.feats(gray, boxes)
        dt, occ = mp.masks(bgr, boxes)
        cands = []
        if x is not None and f_prev is not None:
            step, _ = mp.match(f_prev, f, min_inl=30)
            if step is not None:
                Hp = step @ Hcam(x[:3], x[3], mp.C)
                xc = mp.refine(x, Hp, dt, occ)
                cands.append(("chain", xc))
        if x is None or since_anchor >= 12 or not cands or score(mp.quality(cands[0][1], dt, occ), cfg.get("score_w", (1.0, 0.3, 1.0))) > 6:
            a = mp.anchor(f)
            if a is not None:
                xa = mp.refine(a[0], a[1], dt, occ)
                cands.append(("anchor", xa))
            since_anchor = 0
        if not cands:
            poses.append([np.nan] * 4)
            quals.append([np.nan] * 3)
            src.append("none")
            x = None
        else:
            qs = [mp.quality(c[1], dt, occ) for c in cands]
            k = int(np.argmin([score(q, cfg.get("score_w", (1.0, 0.3, 1.0))) for q in qs]))
            x = cands[k][1]
            poses.append(list(map(float, x)))
            quals.append(qs[k])
            src.append(cands[k][0])
            # team features for boxes in this frame
            if g is not None and len(g):
                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                Pm = Pcam(x[:3], x[3], mp.C)
                Hi = np.linalg.inv(Hcam(x[:3], x[3], mp.C))
                lo, hi = cfg["hue"]
                for rw in g.itertuples():
                    x1, y1, x2, y2 = int(rw.x1), int(rw.y1), int(rw.x2), int(rw.y2)
                    top = hsv[max(y1, 0):y1 + max(2, int((y2 - y1) * 0.55)), max(x1, 0):x2]
                    if top.size == 0:
                        continue
                    hue_ok = ((top[..., 0] >= lo) & (top[..., 0] <= hi)) if not cfg.get("colored_any") else True
                    bl = float((hue_ok & (top[..., 1] > cfg["smin"]) & (top[..., 2] > cfg["vmin"])).mean())
                    w = Hi @ np.r_[undist([[(x1 + x2) / 2, y2]], mp.k1)[0], 1]
                    X, Y = w[:2] / w[2]
                    Z = np.linspace(0, 9, 91)
                    ww = np.c_[np.full(91, X), np.full(91, Y), Z, np.ones(91)] @ Pm.T
                    yy = dist(ww[:, :2] / ww[:, 2:], mp.k1)[:, 1]
                    feats_rows.append((int(rw.track_id), bl, float(Z[np.argmin(np.abs(yy - y1))]), float(Y)))
        f_prev = f
        since_anchor += 1
        n += 1
    proc.wait()
    return {"part": part, "t0": t0, "poses": poses, "quals": quals, "src": src, "feats": feats_rows}


def color_feat(hsv, lab):
    """Jersey color signature of a torso crop: hue x saturation histogram of lit pixels, mean Lab,
    share of dark and of white pixels."""
    import numpy as np
    h, sat, v = hsv[..., 0].ravel(), hsv[..., 1].ravel(), hsv[..., 2].ravel()
    lit = v > 50
    hist = np.histogram2d(h[lit], np.minimum(sat[lit], 255), bins=[12, 3], range=[[0, 180], [0, 256]])[0].ravel()
    hist = hist / max(hist.sum(), 1)
    L = lab.reshape(-1, 3).mean(0) / 255.0
    return np.r_[hist, L, (v < 60).mean(), ((sat < 40) & (v > 150)).mean()].astype(np.float32)


@app.function(image=image, volumes={str(DATA): vol}, cpu=2, memory=4096, timeout=3600)
def color_chunk(game_id: str, part: int, file: str, t0: float, t1: float, fps_src: float) -> dict:
    """Jersey color samples for every tracker box, 2 frames a second, straight from the source video."""
    import cv2
    import numpy as np
    import pandas as pd
    stem = pathlib.Path(file).stem
    tr = pd.read_csv(DATA / "out" / stem / "tracks.csv", usecols=["frame", "track_id", "x1", "y1", "x2", "y2"])
    tr = tr[(tr.frame >= (t0 - 1) * fps_src) & (tr.frame <= (t1 + 1) * fps_src)]
    byf = {f: g for f, g in tr.groupby("frame")}
    cmd = ["ffmpeg", "-v", "error", "-ss", str(t0), "-i", str(DATA / "videos" / file), "-t", str(t1 - t0),
           "-vf", "fps=2", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    out, n = {}, 0
    while True:
        buf = proc.stdout.read(1920 * 1080 * 3)
        if len(buf) < 1920 * 1080 * 3:
            break
        bgr = np.frombuffer(buf, np.uint8).reshape(1080, 1920, 3)
        g = byf.get(int(round((t0 + n / 2.0) * fps_src)))
        n += 1
        if g is None:
            continue
        for rw in g.itertuples():
            x1, y1, x2, y2 = max(int(rw.x1), 0), max(int(rw.y1), 0), min(int(rw.x2), 1919), min(int(rw.y2), 1079)
            h, w = y2 - y1, x2 - x1
            if h < 24 or w < 6:
                continue
            crop = bgr[y1 + int(0.12 * h):y1 + int(0.55 * h), x1 + int(0.2 * w):x2 - int(0.2 * w)]
            if crop.size == 0:
                continue
            f = color_feat(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), cv2.cvtColor(crop, cv2.COLOR_BGR2LAB))
            out.setdefault((part, int(rw.track_id)), []).append(f)
    return out


@app.function(image=image, volumes={str(DATA): vol}, cpu=4, memory=16384, timeout=4 * 3600)
def build(game_id: str, chunk: float = 60.0, link_s: float = 1.5, hold_end_s: float = 1.0, only_produce: bool = False) -> dict:
    import numpy as np
    import pickle
    try:   # a warm container keeps an old view of the volume: fixes and settings saved since would be missed
        vol.reload()
    except Exception as e:
        print("volume reload skipped:", e)
    game = load_game(game_id)
    out = DATA / "games" / game_id / "rink"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "chunks.pkl"
    fps = {}
    for i, p in enumerate(game["parts"]):
        pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                             "-of", "csv=p=0", str(DATA / "videos" / p["file"])], capture_output=True, text=True).stdout.strip()
        a, b = pr.split("/")
        fps[i] = float(a) / float(b)
    if only_produce and cache.exists():
        res = pickle.loads(cache.read_bytes())
    else:
        jobs = []
        for i, p in enumerate(game["parts"]):
            t = float(p["start"])
            while t < p["end"]:
                jobs.append((game_id, i, p["file"], t, min(t + chunk, float(p["end"])), fps[i]))
                t += chunk
        res = list(map_chunk.starmap(jobs, order_outputs=True))
        cache.write_bytes(pickle.dumps(res))
        vol.commit()
    cpath = out / "colors.pkl"
    if not cpath.exists():
        jobs = []
        for i, p in enumerate(game["parts"]):
            t = float(p["start"])
            while t < p["end"]:
                jobs.append((game_id, i, p["file"], t, min(t + chunk, float(p["end"])), fps[i]))
                t += chunk
        colors = {}
        for d in color_chunk.starmap(jobs, order_outputs=True):
            for k, v in d.items():
                colors.setdefault(k, []).extend(v)
        colors = {k: np.median(np.array(v), 0) for k, v in colors.items() if len(v)}
        cpath.write_bytes(pickle.dumps(colors))
        vol.commit()
    colors = pickle.loads(cpath.read_bytes())
    stats = produce(game_id, game, res, fps, out, link_s, hold_end_s, colors=colors)
    vol.commit()
    return stats


@app.function(image=image, volumes={str(DATA): vol}, cpu=2, memory=8192, timeout=3600)
def relabel_cache(game_id: str, src_name: str = "tracks_before_teamcut.csv", dry: bool = False) -> dict:
    """After team cuts (team_model_app.teamcut) only track ids change, not the camera, so rename the tracks in
    the cached camera pass (chunks.pkl) instead of redoing it (a full camera pass costs about $3.50 a game).
    Feature rows carry no frame number, so the camera pass is replayed over the original tracks to recover
    each row's frame; any chunk that does not match row for row is reported and nothing is written."""
    import numpy as np
    import pandas as pd
    import pickle
    vol.reload()
    game = load_game(game_id)
    cache = DATA / "games" / game_id / "rink" / "chunks.pkl"
    res = pickle.loads(cache.read_bytes())
    parts = {}
    for i, p in enumerate(game["parts"]):
        od = DATA / "out" / pathlib.Path(p["file"]).stem
        src = od / src_name
        if not src.exists() or not (od / "teamcut.json").exists():
            continue
        pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                             "-of", "csv=p=0", str(DATA / "videos" / p["file"])], capture_output=True, text=True).stdout.strip()
        a, b = pr.split("/")
        tr = pd.read_csv(src, usecols=["frame", "track_id", "x1", "y1", "x2", "y2"])
        cuts = {int(t): v for t, v in json.loads((od / "teamcut.json").read_text())["cuts"].items()}
        parts[i] = (float(a) / float(b), {f: g for f, g in tr.groupby("frame")}, cuts)
    H, W = range(1080), range(1920)
    bad, renamed, first_bad = 0, 0, None
    for r in res:
        if r["part"] not in parts:
            continue
        fps, byf, cuts = parts[r["part"]]
        frames = []
        for n, pose in enumerate(r["poses"]):
            if np.isnan(pose[0]):
                continue
            fr = int(round((r["t0"] + n / 6.0) * fps))
            g = byf.get(fr)
            if g is None:
                continue
            for rw in g.itertuples():
                x1, y1, x2, y2 = int(rw.x1), int(rw.y1), int(rw.x2), int(rw.y2)
                if len(H[max(y1, 0):y1 + max(2, int((y2 - y1) * 0.55))]) and len(W[max(x1, 0):x2]):
                    t = int(rw.track_id)
                    nid = next((pc["id"] for pc in cuts.get(t, ()) if pc["from"] <= fr < pc["to"]), t)
                    frames.append((t, nid))
        # rows may hold the original ids or, when the cuts were already applied, the new ones
        if len(frames) != len(r["feats"]) or any(row[0] not in f for f, row in zip(frames, r["feats"])):
            bad += 1
            if bad == 1:
                first_bad = {"part": r["part"], "t0": r["t0"], "n": len(frames), "feats": len(r["feats"]), "fps": fps,
                             "at": next(((j, frames[j], r["feats"][j][0]) for j in range(min(len(frames), len(r["feats"]))) if r["feats"][j][0] not in frames[j]), None)}
            continue
        new = []
        for (t, nid), row in zip(frames, r["feats"]):
            renamed += nid != row[0]
            new.append((nid,) + tuple(row[1:]))
        r["_new"] = new
    if bad or dry:
        return {"ok": not bad, "bad_chunks": bad, "chunks": len(res), "renamed_rows": renamed, "first_bad": first_bad}
    for r in res:
        if "_new" in r:
            r["feats"] = r.pop("_new")
    cache.write_bytes(pickle.dumps(res))
    vol.commit()
    return {"ok": True, "renamed_rows": renamed}


def learn_teams(game_id, team, fixes, feats, hmed, colors, out):
    """Team-color model trained on every player's jersey colors.

    Labels, weakest to strongest: the color rules (weight 1), jersey-number tags from the Shift Marker
    (all our team, weight 10), and click-fixes from the rink page (weight 30). Players the model is sure
    about (>= 0.75) and that disagree with the rules get re-colored; click-fixes are applied on top by
    the caller, so they always win. Scored honestly: 5-fold, each tagged player is predicted by a model
    that never saw its tag."""
    import numpy as np
    import pickle
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    keys = [k for k in colors if k in feats and k in team]
    if not keys:
        return {"changed": {}, "fixes": len(fixes), "note": "no color samples"}
    game = load_game(game_id)
    ours = "b" if str(game.get("jersey", game.get("team_color", "white"))).startswith("b") else "w"

    def xrow(k):
        v = np.array(feats[k])
        return np.r_[colors[k], np.median(v[:, 0]), np.log(max(np.median(v[:, 1]), 0.5) / hmed)]
    X = np.array([xrow(k) for k in keys])
    pk = lambda a: (int(a.split(":")[0]), int(a.split(":")[1]))
    fx = {pk(a): t for a, t in fixes.items()}
    tp = DATA / "games" / game_id / "tags.json"
    tags = {pk(a): ours for a, v in (json.loads(tp.read_text()) if tp.exists() else {}).items() if str(v).isdigit()}
    rules = np.array([team[k] for k in keys])
    raw_rules = rules.copy()
    # the trained team model (team_model_app.py), when this game has predictions: its confident calls
    # replace the color rules as the starting point, and its probabilities become extra features
    pp = DATA / "games" / game_id / "rink" / "team_pred.json"
    nn = json.loads(pp.read_text()) if pp.exists() else None
    if nn:
        # the model's "ours" is the jersey color it was trained on, which a game in the other jersey can
        # still use as a color call (a white model on a blue game: its "ours" means the white team)
        mo = "b" if str(nn.get("jersey", "white")).startswith("b") else "w"
        code = {"ours": mo, "them": "b" if mo == "w" else "w", "ref": "r", "other": "x", "goalie": None}   # goalie: team from the net he guards
        cls_nn = nn["classes"]
        Pn = np.array([nn["tracks"].get(f"{k[0]}:{k[1]}", [0.25] * len(cls_nn)) for k in keys])
        for i in range(len(keys)):
            j = int(np.argmax(Pn[i]))
            # a referee call must agree with the height rule unless the model is very sure (Sep 19's netting
            # made it call many kids referees)
            need = 0.9 if (cls_nn[j] == "ref" and raw_rules[i] != "r") else 0.6
            # "not a player" from the model alone never removes a dot: fans are already dropped by their
            # position, and at Sep 19 it called kids behind the netting "not a player"
            if Pn[i, j] >= need and cls_nn[j] not in ("other", "goalie"):
                rules[i] = code[cls_nn[j]]
        X = np.c_[X, Pn * 3]
    y = np.array([fx.get(k, tags.get(k, rules[i])) for i, k in enumerate(keys)])
    wt = np.array([30.0 if k in fx else 10.0 if k in tags else 1.0 for k in keys])

    def fit(mask):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))
        m.fit(X[mask], y[mask], logisticregression__sample_weight=wt[mask])
        return m

    def relabel(m, idx):
        P = m.predict_proba(X[idx])
        cls = np.array(m.classes_)
        j = P.argmax(1)
        pred = cls[j]
        sure = (P[np.arange(len(idx)), j] >= 0.75) & np.isin(pred, ["w", "b", "r"])
        sure &= (pred != "r") | (rules[idx] == "r") | (P[np.arange(len(idx)), j] >= 0.9)
        return np.where(sure, pred, rules[idx])

    tag_idx = np.array([i for i, k in enumerate(keys) if k in tags and k not in fx])
    ev = {}
    if len(tag_idx) >= 20:
        rng = np.random.default_rng(0)
        fold = rng.integers(0, 5, len(tag_idx))
        got = np.empty(len(tag_idx), dtype=object)
        for f_ in range(5):
            hide = tag_idx[fold == f_]
            mask = np.ones(len(keys), bool)
            mask[hide] = False
            got[fold == f_] = relabel(fit(mask), hide)
        n_ = len(tag_idx)
        ev = {"tagged_players": int(n_), "rules_right_pct": round(100 * float((raw_rules[tag_idx] == ours).mean()), 1),
              "team_model_used": bool(nn),
              "learned_right_pct": round(100 * float((got == ours).mean()), 1)}
    m = fit(np.ones(len(keys), bool))
    new = relabel(m, np.arange(len(keys)))
    changed = {k: str(new[i]) for i, k in enumerate(keys) if new[i] != raw_rules[i]}
    (out / "team_model.pkl").write_bytes(pickle.dumps({"model": m, "classes": list(m.classes_)}))
    # keep every labeled color signature so later games can start from all of them
    lib = DATA / "models" / "team_fixes"
    lib.mkdir(parents=True, exist_ok=True)
    (lib / f"{game_id}.pkl").write_bytes(pickle.dumps({k: (X[i], y[i], wt[i]) for i, k in enumerate(keys) if wt[i] > 1}))
    info = {"fixes": len(fx), "tags": len(tags), "players": len(keys), "recolored": len(changed),
            "recolored_to": {c: sum(v == c for v in changed.values()) for c in "wbr"}, **ev}
    (out / "learn_changes.json").write_text(json.dumps({f"{k[0]}:{k[1]}": [str(raw_rules[keys.index(k)]), v] for k, v in changed.items()}))
    (out / "learn.json").write_text(json.dumps({**info, "built": __import__("time").time()}))
    return {**info, "changed": changed}


def load_fixes(rk):
    """Hand color fixes for one game. Fixes from before clicks were logged with a time are in
    team_fix_base.json (or team_fix.json for games never fixed since). Each click since is its own file in
    fixlog/, so two clicks at once can't overwrite each other, and carries the video time it was made at.
    Returns (fixes, timed): fixes is track -> team for the whole track; timed is track -> [(time, team)]
    for tracks clicked to different colors at different times (the tracker handed the box to another person,
    Eric 2026-12-28: Dec 20 dot 10 was our skater at the faceoff, then the referee)."""
    rd = lambda n: json.loads((rk / n).read_text()) if (rk / n).exists() else None
    fixes = dict(rd("team_fix_base.json") or rd("team_fix.json") or {})
    log = []
    if (rk / "fixlog").exists():
        for f in sorted((rk / "fixlog").glob("*.json")):
            try:
                log.append(json.loads(f.read_text()))
            except Exception:
                pass
    log.sort(key=lambda e: e.get("at", 0))
    timed = {}
    for e in log:
        if e.get("team") not in ("w", "b", "r", "x"):
            continue
        for k in e.get("tracks", []):
            if e.get("t") is None:
                fixes[k] = e["team"]
                timed.pop(k, None)
            else:
                timed.setdefault(k, []).append((float(e["t"]), e["team"]))
    clicks = {k: list(v) for k, v in timed.items()}   # every click with a time, for stretch coloring
    for k, es in list(timed.items()):
        if len({tm for _, tm in es}) == 1:   # one color however often clicked: a plain whole-track fix
            fixes[k] = es[-1][1]
            del timed[k]
        else:
            fixes.pop(k, None)
    return fixes, timed, clicks


SEG_IOU = 0.15     # a crossing: this track's box overlaps another this much (where trackers swap people)
SEG_SURE = 0.6     # the model "clearly sees" a team in a stretch: mean probability at least this, 2+ looks


def stretch_colors(gq, tid, clicks, others, samp, letters):
    """Color one clicked track stretch by stretch (Eric 2026-12-30: one click should be enough when the
    tracker hands the box to another kid). The track is cut at every crossing. The stretch holding a click
    takes its color, and the color carries over crossings to the neighbouring stretches until the model's
    own looks at a stretch (twice a second, saved by the swap check) clearly show another team. Stretches
    no click reaches take the model's color for that stretch. Returns [(rows, team, by_hand)] or None
    when there are no model looks for this track."""
    import numpy as np
    if samp is None:
        return None
    frs, P = samp
    lo_, hi_ = gq.mt.iloc[0] - 1.0, gq.mt.iloc[-1] + 1.0
    ent = [e for e in clicks if lo_ <= e[0] <= hi_]
    if not ent:
        return None
    # crossings: peaks of this box's overlap with any other box
    o = others[(others.track_id != tid) & others.frame.isin(gq.frame)]
    m = gq[["frame", "mt", "x1", "y1", "x2", "y2"]].merge(o[["frame", "x1", "y1", "x2", "y2"]], on="frame", suffixes=("", "_o"))
    cuts = []
    if len(m):
        iw = (np.minimum(m.x2, m.x2_o) - np.maximum(m.x1, m.x1_o)).clip(0)
        ih = (np.minimum(m.y2, m.y2_o) - np.maximum(m.y1, m.y1_o)).clip(0)
        inter = iw * ih
        m = m.assign(iou=inter / ((m.x2 - m.x1) * (m.y2 - m.y1) + (m.x2_o - m.x1_o) * (m.y2_o - m.y1_o) - inter))
        pk = m.groupby("frame").agg(mt=("mt", "first"), iou=("iou", "max")).sort_values("mt")
        on = pk.iou.values >= SEG_IOU
        j = 0
        while j < len(pk):
            if on[j]:
                k = j
                while k + 1 < len(pk) and on[k + 1] and pk.mt.values[k + 1] - pk.mt.values[k] < 0.5:
                    k += 1
                cuts.append(float(pk.mt.values[j + int(np.argmax(pk.iou.values[j:k + 1]))]))
                j = k + 1
            else:
                j += 1
    edges = [-1e18] + cuts + [1e18]
    segs = []
    for lo, hi in zip(edges, edges[1:]):
        sub = gq[(gq.mt >= lo) & (gq.mt < hi)]
        if not len(sub):
            continue
        sel = (frs >= sub.frame.min()) & (frs <= sub.frame.max())
        call, weak = None, None
        if sel.sum() >= 2:
            mp = P[sel].mean(0)
            best = max([c for c in letters if c != "g"], key=lambda c: mp[letters[c]])
            weak = best
            if mp[letters[best]] >= SEG_SURE:
                call = best
            elif "g" in letters and mp[letters["g"]] >= SEG_SURE:
                call = "g"   # clearly a goalie: a skater's click doesn't carry onto him (Dec 28 1:21, 95/85)
        segs.append([sub, lo, hi, call, None, weak])
    if not segs:
        return None
    # clicks: the latest click inside a stretch decides it
    for t_, tm in ent:
        for sg in segs:
            if sg[1] <= t_ < sg[2] or (sg is segs[0] and t_ < sg[2]) or (sg is segs[-1] and t_ >= sg[1]):
                sg[4] = tm
                break
    # carry each click outwards, nearest first, until the model clearly sees another team
    owner = [sg[4] for sg in segs]
    frontier = [j for j, v in enumerate(owner) if v]
    while frontier:
        nxt = []
        for j in frontier:
            for k in (j - 1, j + 1):
                if 0 <= k < len(segs) and owner[k] is None and segs[k][4] is None:
                    c = segs[k][3]
                    if c is None or c == owner[j] or (owner[j] == "x"):
                        owner[k] = owner[j]
                        nxt.append(k)
        frontier = nxt
    out = []
    for sg, ow in zip(segs, owner):
        if len(sg[0]) < 2:
            continue
        tm, hand = (ow, True) if ow else (sg[5], False)
        if out and out[-1][1] == tm and out[-1][2] == hand:
            out[-1] = (pd_concat([out[-1][0], sg[0]]), tm, hand)
        else:
            out.append((sg[0], tm, hand))
    return out or None


def pd_concat(xs):
    import pandas as pd
    return pd.concat(xs)


def fix_pieces(gq, tid, entries, others):
    """Cut one track where the hand fixes change color. Each cut goes where the box overlaps another box most
    between the two clicks (that is where trackers swap people), else halfway. Only clicks made while this
    track was alive count. Returns [(rows, team)]; None when the fixes on this track don't disagree."""
    import numpy as np
    lo_, hi_ = gq.mt.iloc[0] - 1.0, gq.mt.iloc[-1] + 1.0
    ent = sorted(e for e in entries if lo_ <= e[0] <= hi_)
    runs = []
    for t_, tm in ent:
        if runs and runs[-1][2] == tm:
            runs[-1][1] = t_
        else:
            runs.append([t_, t_, tm])
    if not runs:
        return None
    cuts = []
    for a, b in zip(runs, runs[1:]):
        cut = (a[1] + b[0]) / 2
        w = gq[(gq.mt > a[1]) & (gq.mt < b[0])]
        if len(w):
            o = others[(others.track_id != tid) & others.frame.isin(w.frame)]
            m = w[["frame", "mt", "x1", "y1", "x2", "y2"]].merge(o[["frame", "x1", "y1", "x2", "y2"]], on="frame", suffixes=("", "_o"))
            if len(m):
                iw = (np.minimum(m.x2, m.x2_o) - np.maximum(m.x1, m.x1_o)).clip(0)
                ih = (np.minimum(m.y2, m.y2_o) - np.maximum(m.y1, m.y1_o)).clip(0)
                inter = iw * ih
                iou = inter / ((m.x2 - m.x1) * (m.y2 - m.y1) + (m.x2_o - m.x1_o) * (m.y2_o - m.y1_o) - inter)
                if iou.max() >= 0.05:
                    cut = float(m.mt.values[int(np.argmax(iou.values))])
        cuts.append(cut)
    edges = [-1e18] + cuts + [1e18]
    out = []
    for r, lo, hi in zip(runs, edges, edges[1:]):
        sub = gq[(gq.mt >= lo) & (gq.mt < hi)]
        if len(sub) >= 2:
            out.append((sub, r[2]))
    return out


def produce(game_id, game, res, fps, out, link_s, hold_end_s, colors=None, min_life=0.6, merge_ft=3.0, dup_ft=2.0, dup_share=0.9, dup_min_s=1.0, cap={'w': 8, 'b': 8, 'r': 3}):
    import numpy as np
    import pandas as pd
    from scipy.spatial.transform import Rotation as Rot, Slerp
    cfg = json.loads((refs_dir(game_id, game) / "rink.json").read_text())
    C, k1, b, dy, g = np.array(cfg["C"]), (cfg["k1"], cfg.get("k2", 0.0)), cfg["blue"], cfg["doty"], cfg["goal"]
    lags = game.get("box_lags") or [0.0] * len(game["parts"])   # source video -> master.mp4 delay per file
    offs, t = [], 0.0
    for p in game["parts"]:
        offs.append(t)
        t += p["end"] - p["start"]
    duration = t

    # where the painted goal line really maps (raw ft). Calibration can squeeze the end zones
    # (Sarah Duval: net base and goalie measure ~82 when the fit says 89), so dots stretch from here.
    g = cfg.get("goal_map", g)

    esq = cfg.get("end_squeeze")   # per end and side-to-side position: pull a stretched corner in (camera_app.tune)

    def to_std(X, Y, inside=True):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        ax, s = np.abs(X), np.sign(X)
        xs = np.where(ax <= b, ax * 25 / b, np.where(ax <= g, 25 + (ax - b) * 64 / (g - b), 89 + (ax - g) * 64 / (g - b)))
        ay = np.abs(Y)
        ys = np.where(ay <= dy, ay * 22 / dy, 22 + (ay - dy) * (20.5 / (W - dy)))
        ys = np.sign(Y) * ys
        if esq:
            k = np.where(s < 0, np.interp(ys, esq["y"], esq["-1"]), np.interp(ys, esq["y"], esq["1"]))
            xs = np.where(xs > 25, 25 + (xs - 25) * k, xs)
        if inside:
            # a dot can't be outside the boards: what's left past them (fit error, a fan at the glass) is put
            # 1 ft inside, at the same side-to-side spot, or on the corner curve
            ays = np.minimum(np.abs(ys), 41.5)
            cx, cy = xs - 72, ays - 14.5
            r = np.hypot(cx, cy)
            corner = (xs > 72) & (ays > 14.5) & (r > 27)
            xs = np.where(corner, 72 + cx * 27 / np.maximum(r, 1e-6), np.minimum(xs, 99))
            ays = np.where(corner, 14.5 + cy * 27 / np.maximum(r, 1e-6), ays)
            ys = np.sign(ys) * ays
        return s * xs, ys

    # master-timeline camera samples
    cam = []  # (mt, pose(4), good)
    feats = {}
    for r in res:
        p = game["parts"][r["part"]]
        for n, (x, q) in enumerate(zip(r["poses"], r["quals"])):
            mt = offs[r["part"]] + r["t0"] + n / 6.0 - p["start"] + lags[r["part"]]
            gi = [{"red": 0, "blue": 1, "yel": 2}[k_] for k_ in cfg.get("gate", ["red", "yel"])]
            vis_ = [q[i_] for i_ in gi if q[i_] is not None and not np.isnan(q[i_])]
            good = (not np.isnan(x[0])) and len(vis_) > 0 and max(vis_) <= cfg.get("gate_px", 6)
            cam.append((mt, x, good, r["part"]))
        for tid, bl, h, Y in r["feats"]:
            feats.setdefault((r["part"], tid), []).append((bl, h, Y))
    cam.sort(key=lambda c: c[0])
    cam_t = np.array([c[0] for c in cam])
    cam_good = np.array([c[2] for c in cam])
    cam_x = np.array([c[1] for c in cam], float)
    # team per track
    hs = [np.median(np.array(v)[:, 1]) for v in feats.values() if len(v) >= 3]
    hmed = float(np.median(hs)) if hs else 4.0
    old = {}
    for i, p in enumerate(game["parts"]):
        tmo = pd.read_csv(DATA / "out" / pathlib.Path(p["file"]).stem / "teams.csv")
        for r_ in tmo.itertuples():
            old[(i, int(r_.track_id))] = (r_.team, float(getattr(r_, "colored", 0) or 0))
    # Dark jerseys against white ones (Nov 29: navy vs white, where the blue-hue rule called everyone white):
    # chest brightness per track (team_model_app.torso) splits in two clear groups; used for uploaded games
    # when the split is clean.
    dark = set()
    tp = DATA / "games" / game_id / "rink" / "torso.json"
    if game.get("source") == "upload" and tp.exists():
        tv = {tuple(map(int, k.split(":"))): v for k, v in json.loads(tp.read_text()).items()}
        vals = np.array([tv[k] for k in feats if k in tv])
        if len(vals) > 50:
            cand = np.arange(60, 160)
            best = max(cand, key=lambda c: (vals < c).mean() * (vals >= c).mean() * (vals[vals >= c].mean() - vals[vals < c].mean()) ** 2
                       if 0 < (vals < c).sum() < len(vals) else 0)
            lo, hi = vals[vals < best], vals[vals >= best]
            if min(len(lo), len(hi)) > 0.2 * len(vals) and hi.mean() - lo.mean() > 50:
                dark = {k for k in feats if tv.get(k, 255) < best}
                print("dark-jersey split at", int(best), len(dark), "of", len(feats))
    team = {}
    for key, v in feats.items():
        v = np.array(v)
        bl, h = np.median(v[:, 0]), np.median(v[:, 1])
        ot, oc = old.get(key, ("unknown", 0.0))
        is_b = (key in dark) if dark else (bl > cfg["blue_frac"] or ot == "blue" or oc > 0.2)
        tall = h > cfg["ref_ratio"] * hmed and len(v) >= 3
        if dark:   # striped referees read as dark, so height decides first
            team[key] = "r" if tall else ("b" if is_b else "w")
        else:
            team[key] = "b" if is_b else ("r" if tall else "w")
    # team fixes made by clicking dots on the /rink page (track key "part:tid" -> team)
    (out / "rules_team.json").write_text(json.dumps({f"{k[0]}:{k[1]}": v for k, v in team.items()}))
    fixes, timed, clicks = load_fixes(DATA / "games" / game_id / "rink")
    ours_l = "b" if str(game.get("team_color", "white")).startswith("b") else "w"
    them_l = "w" if ours_l == "b" else "b"
    learn = learn_teams(game_id, team, fixes, feats, hmed, colors or {}, out)
    for k_, v_ in learn.pop("changed").items():
        team[k_] = v_
    for k_, v_ in fixes.items():
        pp, tt = k_.split(":")
        team[(int(pp), int(tt))] = v_
    # median rink depth per track (to tell far-boards players from fans in the stands)
    ymed = {key: float(np.median(np.array(v)[:, 2])) for key, v in feats.items()}
    # project all tracks
    segs = []
    sdbg = []   # rows near the near boards before the cutoffs: camera setup finds the benches from these
    spans, split_keys, eff = {}, {}, {}   # track time spans; tracks cut by hand fixes; their longest piece's color
    for i, p in enumerate(game["parts"]):
        stem = pathlib.Path(p["file"]).stem
        tr = pd.read_csv(DATA / "out" / stem / "tracks.csv", usecols=["frame", "track_id", "x1", "y1", "x2", "y2"])
        tm = pd.read_csv(DATA / "out" / stem / "teams.csv").set_index("track_id")["team"]
        samp = {}   # the swap check's model looks per track (frames, probabilities), for stretch coloring
        sp_ = DATA / "out" / stem / "team_samples.npz"
        letters = {}
        if sp_.exists():
            z = np.load(sp_)
            cls_ = [str(c) for c in z["classes"]]
            letters = {l_: cls_.index(c) for l_, c in ((ours_l, "ours"), (them_l, "them"), ("r", "ref"), ("g", "goalie")) if c in cls_}
            o_ = np.argsort(z["tid"], kind="stable")
            tids, frs_, P_ = z["tid"][o_], z["frame"][o_], z["P"][o_].astype(np.float32)
            bnd = np.flatnonzero(np.diff(tids)) + 1
            for a_, b_ in zip(np.r_[0, bnd], np.r_[bnd, len(tids)]):
                q = np.argsort(frs_[a_:b_])
                samp[int(tids[a_])] = (frs_[a_:b_][q], P_[a_:b_][q])
        st = tr.track_id.map(tm).fillna("u") == "stands"
        on_ice = tr.track_id.map(lambda t_: ymed.get((i, t_), 99.0) < W - 0.5)
        tr = tr[~st | on_ice]
        step = max(1, round(fps[i] / 12))
        tr = tr[tr.frame % step == 0]
        tr["t"] = tr.frame / fps[i]
        tr = tr[(tr.t >= p["start"]) & (tr.t < p["end"])].copy()
        tr["mt"] = offs[i] + tr.t - p["start"] + lags[i]
        sel = (cam_t >= offs[i] - 1) & (cam_t <= offs[i] + p["end"] - p["start"] + 1) & np.array([c[3] == i for c in cam]) & cam_good
        ct, cx = cam_t[sel], cam_x[sel]
        if len(ct) < 2:
            continue
        sl = Slerp(ct, Rot.from_rotvec(cx[:, :3]))
        # drop rows far from any good camera sample (mapping lost)
        idx = np.searchsorted(ct, tr.mt.values).clip(1, len(ct) - 1)
        near = np.minimum(np.abs(ct[idx] - tr.mt.values), np.abs(ct[idx - 1] - tr.mt.values))
        tr = tr[near <= 0.34]
        foot = undist(np.c_[(tr.x1 + tr.x2) / 2, tr.y2].astype(float), k1)
        mts = tr.mt.values.clip(ct[0], ct[-1])
        R = sl(mts).as_matrix()
        fz = np.interp(mts, ct, cx[:, 3])
        XY = np.zeros((len(tr), 2))
        for j in range(len(tr)):
            K = np.array([[fz[j], 0, 960], [0, fz[j], 540], [0, 0, 1.0]])
            H = K @ R[j] @ np.array([[1, 0, -C[0]], [0, 1, -C[1]], [0, 0, -C[2]]])
            w = np.linalg.solve(H, np.r_[foot[j], 1])
            XY[j] = w[:2] / w[2]
        tr["X"], tr["Y"] = XY[:, 0], XY[:, 1]
        tr = tr[(tr.X.abs() < max(g, cfg["goal"]) + 13) & (tr.Y.abs() < W + 2)]
        # feet hidden: boxes cut off by the bottom of the frame, or standing where a low camera can't see the
        # ice (near the near boards). At Sep 19 these were fans along the glass in front of the camera.
        # Feet cut off by the frame bottom (fans at the glass) or behind the near boards are not players.
        # Not ice_y_min: that one hides near-board line samples from the camera fit, and used here it dropped
        # every kid within 12 ft of the near boards (Eric, Nov 29).
        sdbg.append(tr[(tr.Y < -W + 16) & (tr.y2 < 1072)].assign(part=i)[["part", "track_id", "mt", "X", "Y"]])
        tr = tr[(tr.y2 < 1072) & (tr.Y >= cfg.get("dot_y_min", -W - 1.5))]
        # bench doors: coaches and kids leaning over the near boards map just inside the ice there
        # (Methuen: x -34..-20 and 12..32, y < -35; fans at the netting -60..-42). Each zone is [x0, x1, y_max].
        for x0, x1, ymx in cfg.get("bench_zones", []):
            tr = tr[~((tr.X >= x0) & (tr.X <= x1) & (tr.Y < ymx))]
        for tid, gq0 in tr.sort_values("mt").groupby("track_id"):
            if len(gq0) < 2:
                continue
            key = f"{i}:{tid}"
            ps = stretch_colors(gq0, tid, clicks[key], tr, samp.get(tid), letters) if key in clicks else None
            if ps is None:
                ps = fix_pieces(gq0, tid, timed[key], tr) if key in timed else None
                ps = [(q, tm_, True) for q, tm_ in ps] if ps else [(gq0, fixes.get(key), key in fixes)]
            if len(ps) > 1:
                split_keys[key] = [[round(float(q.mt.iloc[0]), 2), round(float(q.mt.iloc[-1]), 2), tm_] for q, tm_, _ in ps]
            for gq, tm_, hand in ps:
                fx = tm_ if hand else None
                tm = tm_ or team.get((i, tid), "w")
                spans[key] = [min(spans.get(key, [1e9])[0], round(float(gq.mt.iloc[0]), 2)), max(spans.get(key, [0, -1])[1], round(float(gq.mt.iloc[-1]), 2))]
                if fx and key in timed:
                    eff[key] = max([eff.get(key, (0, tm)), (float(gq.mt.iloc[-1] - gq.mt.iloc[0]), tm)])
                if tm == "x":  # marked "not a player" on the page
                    continue
                X = gq.X.rolling(5, center=True, min_periods=1).median().rolling(5, center=True, min_periods=1).mean().values
                Y = gq.Y.rolling(5, center=True, min_periods=1).median().rolling(5, center=True, min_periods=1).mean().values
                segs.append({"team": tm, "t": gq.mt.values, "X": X, "Y": Y, "key": key, "fx": fx,
                             "B": gq[["x1", "y1", "x2", "y2"]].values.round().astype(int)})
    if sdbg:
        nr = pd.concat(sdbg)
        np.savez_compressed(out / "near_rows.npz", X=nr.X.values.astype("float32"), Y=nr.Y.values.astype("float32"))
    # goalies (Eric 2026-12-03: our goalie kept coming up white, and fixing one piece of track left the next one
    # wrong). A track that stays in a crease is that net's goalie; its color is the majority color of everyone
    # seen in that crease within 2.5 minutes, compared with the other crease (hand fixes count 5x). Hand fixes on the goalie itself still win.
    crease = []   # (time, end, team, weight) per crease row, from every track
    gsegs = []
    goalie_keys = set()
    gfp = DATA / "games" / game_id / "rink" / "goalie_fix.json"
    not_goalie = set(json.loads(gfp.read_text())) if gfp.exists() else set()   # "Not a goalie" clicks, per track
    # goalies by look (team model "goalie" class, 2026-12-09): the crease test misses goalies whose mapped spot
    # wobbles (Haverhill far net: 75 to 96 ft out as the camera pans) or whose box the tracker hands around
    tpp = DATA / "games" / game_id / "rink" / "team_pred.json"
    tpj = json.loads(tpp.read_text()) if tpp.exists() else {}
    look_goalie = set()
    if "goalie" in tpj.get("classes", []):
        jg = tpj["classes"].index("goalie")
        # top class goalie, or close to it: a goalie track often carries a few skater boxes (Dec 5 0:2200 at 0.47)
        look_goalie = {k: p[jg] for k, p in tpj["tracks"].items() if p[jg] >= 0.35 and p[jg] >= max(p) - 0.05}
    crease_keys = {}
    for k_, s_ in enumerate(segs):
        inc = (np.abs(s_["X"]) > g - 7) & (np.abs(s_["Y"]) < 12)   # 12 ft: goalies hug the posts and the far side maps a few feet off (Dec 5)
        if s_["team"] in ("w", "b") and inc.any():
            w_ = 5.0 if s_.get("fx") else 1.0
            for t_, x_ in zip(s_["t"][inc][::3], s_["X"][inc][::3]):
                crease.append((t_, np.sign(x_), s_["team"], w_))
        crease_like = inc.mean() >= 0.7 and s_["t"][-1] - s_["t"][0] >= 1.0
        if crease_like:
            crease_keys[s_["key"]] = round(crease_keys.get(s_["key"], 0.0) + float(s_["t"][-1] - s_["t"][0]), 1)
        if (crease_like or s_["key"] in look_goalie) and s_["key"] not in not_goalie:
            goalie_keys.add(s_["key"])   # drawn with a G on the page, fixed or not
            if not s_.get("fx"):
                gsegs.append(k_)
    (DATA / "games" / game_id / "rink" / "goalie_keys.json").write_text(json.dumps(crease_keys))   # seeds the goalie class
    n_goalie = 0
    if crease:
        C_ = np.array([(c[0], c[1], 1.0 if c[2] == "b" else 0.0, c[3]) for c in crease])
        for k_ in gsegs:
            s_ = segs[k_]
            tm_, end_ = float(np.median(s_["t"])), np.sign(np.median(s_["X"]))
            near_ = np.abs(C_[:, 0] - tm_) < 150
            m_, o_ = near_ & (C_[:, 1] == end_), near_ & (C_[:, 1] == -end_)
            if C_[m_, 3].sum() < 20 or C_[o_, 3].sum() < 20:
                continue
            # compare the two ends: the crease that is bluer than the other one holds the blue goalie
            fb = (C_[m_, 2] * C_[m_, 3]).sum() / C_[m_, 3].sum()
            fo = (C_[o_, 2] * C_[o_, 3]).sum() / C_[o_, 3].sum()
            want = "b" if fb - fo >= 0.1 else ("w" if fo - fb >= 0.1 else None)
            if want and want != s_["team"]:
                s_["team"] = want
                n_goalie += 1
    # link short dropouts: a dot that disappears continues if a same-color detection shows up near where it was heading
    segs.sort(key=lambda s: s["t"][0])
    ends = []
    for k, s in enumerate(segs):
        m = s["t"] >= s["t"][-1] - 0.5
        dtt = s["t"][-1] - s["t"][m][0]
        v = np.array([s["X"][-1] - s["X"][m][0], s["Y"][-1] - s["Y"][m][0]]) / dtt if dtt > 0.15 else np.zeros(2)
        speed = np.hypot(*v)
        if speed > 25:
            v *= 25 / speed
        ends.append(v)
    starts = np.array([s["t"][0] for s in segs])
    cand = []
    for k, s in enumerate(segs):
        te = s["t"][-1]
        lo, hi = np.searchsorted(starts, te - 0.25), np.searchsorted(starts, te + link_s)
        for j in range(lo, hi):
            if j <= k or segs[j]["team"] != s["team"]:  # j > k: links only go forward, so no cycles
                continue
            gap = segs[j]["t"][0] - te
            pred = np.array([s["X"][-1], s["Y"][-1]]) + ends[k] * max(gap, 0)
            d = np.hypot(segs[j]["X"][0] - pred[0], segs[j]["Y"][0] - pred[1])
            if d < 4 + 6 * max(gap, 0):
                cand.append((d + 2 * max(gap, 0), k, j))
    cand.sort()
    nxt, prv = {}, {}
    for c, k, j in cand:
        if k in nxt or j in prv:
            continue
        nxt[k], prv[j] = j, k
    dot = {}
    did = 0
    for k in range(len(segs)):
        if k in prv:
            continue
        j = k
        while True:
            dot[j] = did
            if j not in nxt:
                break
            j = nxt[j]
        did += 1
    life = {}
    for k, s_ in enumerate(segs):
        life[dot[k]] = life.get(dot[k], 0.0) + (s_["t"][-1] - s_["t"][0])
    keep_dot = {d_ for d_, L in life.items() if L >= min_life}
    # sample everything at 12 fps on the master clock
    grid = np.round(np.arange(0, duration, 1 / 12), 3)
    frames = {}

    def put(t, row):
        frames.setdefault(int(round(t * 12)), []).append(row)

    end_x, end_y = [], []
    for k, s in enumerate(segs):
        if dot[k] not in keep_dot:
            continue
        if s["team"] in ("w", "b", "r"):   # raw spots past the blue lines, before the end squeeze and board clamp
            m_ = np.abs(np.asarray(s["X"], float)) > b
            end_x.append(np.asarray(s["X"], float)[m_][::3])
            end_y.append(np.asarray(s["Y"], float)[m_][::3])
        sx, sy = to_std(s["X"], s["Y"])
        d = dot[k]
        for t_, x_, y_, bx_ in zip(s["t"], sx, sy, s["B"]):   # measured rows also carry the tracker box (1080p px)
            put(t_, [d, round(float(x_), 1), round(float(y_), 1), s["team"], 0, *map(int, bx_)])
        if k in nxt:  # bridge the gap
            j = nxt[k]
            nx, ny = to_std(segs[j]["X"][:1], segs[j]["Y"][:1])
            t_a, t_b = s["t"][-1], segs[j]["t"][0]
            for q in range(int(round(t_a * 12)) + 1, int(round(t_b * 12))):
                u = (q / 12 - t_a) / max(t_b - t_a, 1e-6)
                put(q / 12, [d, round(float(sx[-1] + (nx[0] - sx[-1]) * u), 1), round(float(sy[-1] + (ny[0] - sy[-1]) * u), 1), s["team"], 1])
        elif hold_end_s > 0:  # hold the last spot briefly
            for q in range(int(round(s["t"][-1] * 12)) + 1, int(round((s["t"][-1] + hold_end_s) * 12))):
                put(q / 12, [d, round(float(sx[-1]), 1), round(float(sy[-1]), 1), s["team"], 2])
    # one row per dot per frame (prefer the measured row over a held one)
    for q, rows in frames.items():
        best = {}
        for r in rows:
            if r[0] not in best or r[4] < best[r[0]][4]:
                best[r[0]] = r
        frames[q] = list(best.values())
    # true duplicates only: two measured dots of the same team that sit on top of each other
    # (< dup_ft) for nearly all the time they coexist, for at least dup_min_s. Kids crossing in
    # front of each other are close only briefly, so both are kept.
    co, close = {}, {}
    for rows in frames.values():
        ms = [r for r in rows if r[4] == 0]
        for a in range(len(ms)):
            for c in range(a + 1, len(ms)):
                ra, rc = ms[a], ms[c]
                if ra[3] != rc[3]:
                    continue
                key = (min(ra[0], rc[0]), max(ra[0], rc[0]))
                co[key] = co.get(key, 0) + 1
                if np.hypot(ra[1] - rc[1], ra[2] - rc[2]) < dup_ft:
                    close[key] = close.get(key, 0) + 1
    dup_pairs = {k for k, n in close.items() if n >= dup_min_s * 12 and n >= dup_share * co[k]}
    drop = {}  # dot -> set of dots it duplicates (drop the shorter-lived one where both show)
    for a_, c_ in dup_pairs:
        lo_, hi_ = (a_, c_) if life[a_] < life[c_] else (c_, a_)
        drop.setdefault(lo_, set()).add(hi_)
    n_dup_rows = n_frag_rows = 0
    capped = []
    for q, rows in frames.items():
        here = {r[0]: r for r in rows}
        kept = []
        for r in sorted(rows, key=lambda r: (r[4] > 0, -life[r[0]])):
            o = next((here[d_] for d_ in drop.get(r[0], ()) if d_ in here), None)
            if o is not None and np.hypot(o[1] - r[1], o[2] - r[2]) < merge_ft:
                n_dup_rows += 1
                continue
            kept.append(r)
        # split detections: the tracker sometimes puts a second box on part of a kid (upper or lower body).
        # Drop a same-team box that sits almost entirely inside another one, so the fragment doesn't use a
        # team slot. Two real kids crossing rarely nest like that: the far kid's feet sit higher on screen.
        solid = [r for r in kept if r[4] == 0 and len(r) > 8]
        frag = set()
        for a_ in solid:
            aa = (a_[7] - a_[5]) * (a_[8] - a_[6])
            for c_ in solid:
                if c_ is a_ or c_[3] != a_[3] or id(c_) in frag:
                    continue
                ca = (c_[7] - c_[5]) * (c_[8] - c_[6])
                if ca < aa or (ca == aa and c_[0] < a_[0]):
                    continue
                iw = min(a_[7], c_[7]) - max(a_[5], c_[5])
                ih = min(a_[8], c_[8]) - max(a_[6], c_[6])
                if iw > 0 and ih > 0 and iw * ih >= 0.75 * aa and iw >= 0.7 * (a_[7] - a_[5]):
                    frag.add(id(a_))
                    break
        n_frag_rows += len(frag)
        kept = [r for r in kept if id(r) not in frag]
        count, out_ = {}, []
        for r in kept:
            if count.get(r[3], 0) >= cap.get(r[3], 6):
                capped.append([round(q / 12, 2), r[0], r[3], r[8] - r[6] if len(r) > 8 else 0, round(life[r[0]], 1), *r[5:9]])
                continue
            count[r[3]] = count.get(r[3], 0) + 1
            out_.append(r)
        frames[q] = out_
    # which tracks make up each dot (so a team fix on the page can be saved per track)
    dots_tracks = {}
    for k, s_ in enumerate(segs):
        if dot[k] in keep_dot:
            dots_tracks.setdefault(str(dot[k]), []).append(s_["key"])
    # goalie dots: most of the dot's time is spent on track pieces that live in a crease
    gtime = {}
    for k, s_ in enumerate(segs):
        if dot[k] in keep_dot:
            d_ = s_["t"][-1] - s_["t"][0]
            a_ = gtime.setdefault(dot[k], [0.0, 0.0])
            a_[0] += d_
            a_[1] += d_ if s_["key"] in goalie_keys else 0.0
    # a dot can carry a skating stretch before it settles in the net (Dec 5 dot 218: 16 s skating, 13 s in the crease);
    # the G is only drawn during crease pieces (goalie_spans), so 3 s of crease time is enough
    goalie_dots = sorted(int(d_) for d_, (tot, gl) in gtime.items() if tot > 0 and (gl / tot >= 0.5 or gl >= 3.0))
    # A goalie dot can be linked onto a skater's track later (Eric 2026-12-09: a G at center ice), so the page
    # draws the G only while the dot is on one of its crease track pieces.
    gspans = {}
    for k, s_ in enumerate(segs):
        if dot[k] in keep_dot and int(dot[k]) in goalie_dots and s_["key"] in goalie_keys:
            # third value: how sure we are it is the goalie (the page shows one G per net, the surest)
            sc = 0.5 + look_goalie.get(s_["key"], 0.0) if s_["key"] in look_goalie else 0.4 + 0.1 * min(1.0, crease_keys.get(s_["key"], 0.0) / 10)
            gspans.setdefault(str(int(dot[k])), []).append([round(float(s_["t"][0]), 2), round(float(s_["t"][-1]), 2), round(sc, 3)])
    # keep the last build's dot -> tracks map, so a fix clicked on a page still showing that build is saved
    # to the right kid instead of being refused (Eric 2026-12-28: fixes made during a rebuild were lost)
    try:
        old_built = json.loads((out / "meta.json").read_text()).get("built")
        if (out / "dots.json").exists() and old_built is not None:
            (out / "dots_prev.json").write_text(json.dumps({"built": old_built, "dots": json.loads((out / "dots.json").read_text())}))
    except Exception as e:
        print("dots_prev not kept:", e)
    (out / "dots.json").write_text(json.dumps(dots_tracks))
    # dots holding a hand-fixed track: the page marks them, so a fix still shows as done after a rebuild
    fixed_dots = {}
    for k, s_ in enumerate(segs):
        if dot[k] in keep_dot and s_.get("fx") in ("w", "b", "r"):
            fixed_dots.setdefault(str(dot[k]), []).append(s_["fx"])
    fixed_dots = {d_: max(set(vs), key=vs.count) for d_, vs in fixed_dots.items()}
    # when each track is on screen (a fix clicked at a time goes only to the tracks alive then), which tracks
    # hand fixes cut in pieces, and every fix as it stands (read by the team model and the coach)
    rk = DATA / "games" / game_id / "rink"
    (rk / "track_spans.json").write_text(json.dumps(spans))
    (rk / "split_tracks.json").write_text(json.dumps(split_keys))
    if (rk / "team_fix_base.json").exists():
        (rk / "team_fix.json").write_text(json.dumps({**fixes, **{k_: v_[1] for k_, v_ in eff.items()}}))
    (out / "capped.json").write_text(json.dumps(capped))
    (out / "dot_fix.json").unlink(missing_ok=True)  # page fixes are now baked in through team_fix.json
    # write per-minute files
    bx = np.r_[np.c_[np.linspace(0, 1919, 16), np.full(16, 1079)], np.c_[np.full(6, 1919), np.linspace(1079, 0, 6)],
               np.c_[np.linspace(1919, 0, 16), np.zeros(16)], np.c_[np.zeros(6), np.linspace(0, 1079, 6)]]
    nmin = int(np.ceil(duration / 60))
    for m in range(nmin):
        fr = [[q / 12, frames[q]] for q in range(m * 720, (m + 1) * 720) if q in frames]
        sel = (cam_t >= m * 60) & (cam_t < (m + 1) * 60)
        Hs, fp, gd, ts = [], [], [], []
        for t_, x_, good in zip(cam_t[sel], cam_x[sel], cam_good[sel]):
            ts.append(round(float(t_), 3))
            gd.append(int(good))
            if not good:
                Hs.append(None)
                fp.append([])
                continue
            H = Hcam(x_[:3], x_[3], C)
            H = H / H[2, 2]
            Hs.append([round(float(v), 7) for v in H.ravel()])
            w = np.c_[undist(bx, k1), np.ones(len(bx))] @ np.linalg.inv(H).T
            ok = w[:, 2] > 0
            pts = w[ok, :2] / w[ok, 2:]
            pts = pts[(np.abs(pts[:, 0]) < 300) & (np.abs(pts[:, 1]) < 200)]
            if len(pts) > 2:
                sx, sy = to_std(np.clip(pts[:, 0], -150, 150), np.clip(pts[:, 1], -80, 80), inside=False)
                fp.append(np.round(np.c_[sx, sy], 1).tolist())
            else:
                fp.append([])
        (out / f"{m}.json").write_text(json.dumps({"frames": fr, "cam_t": ts, "H": Hs, "foot": fp, "good": gd}, separators=(",", ":")))
    meta = {"game": game_id, "goalies": goalie_dots, "goalie_spans": gspans, "duration": duration, "minutes": nmin, "k1": k1[0], "k2": k1[1],
            "dims": {"W": W, "blue": b, "doty": dy, "goal": g},
            "near_y": cfg.get("near_boards_y"), "dot_y_min": cfg.get("dot_y_min", -W - 1.5), "link_s": link_s, "hold_end_s": hold_end_s, "fixed": fixed_dots, "built": __import__("time").time()}
    if end_x:   # camera_app.tune measures the end squeeze from these
        np.savez_compressed(out / "end_rows.npz", X=np.concatenate(end_x).astype("float32"),
                            Y=np.concatenate(end_y).astype("float32"))
    (out / "meta.json").write_text(json.dumps(meta))
    src = [s for r in res for s in r["src"]]
    return {"camera_samples": len(cam), "good_pct": round(100 * float(cam_good.mean()), 1),
            "anchor_pct": round(100 * src.count("anchor") / max(len(src), 1), 1), "segments": len(segs),
            "links": len(nxt), "dots": did, "learn": learn, "dup_pairs": len(dup_pairs), "dup_rows_dropped": n_dup_rows, "fragment_rows_dropped": n_frag_rows, "goalie_recolored": n_goalie, "goalie_dots": len(goalie_dots), "teams": {t: list(team.values()).count(t) for t in "wbr"},
            "bad_minutes": [int(m) for m in range(nmin) if ((cam_t >= m * 60) & (cam_t < (m + 1) * 60)).any()
                            and cam_good[(cam_t >= m * 60) & (cam_t < (m + 1) * 60)].mean() < 0.8]}


@app.local_entrypoint()
def test_chunk(t0: float = 330, t1: float = 345):
    import numpy as np
    r = map_chunk.remote("2026-09-26", 1, "Somerville_Veterans_Memorial_Rink_Rink_1_2026-09-26T142957.mp4", t0, t1, 24.0)
    print("frames", len(r["poses"]), "src", {s: r["src"].count(s) for s in set(r["src"])})
    q = np.array(r["quals"], float)
    print("median line px red,blue,far", np.nanmedian(q, 0).round(1), "bad", int(((np.nan_to_num(q[:, 0]) > 6) | (np.nan_to_num(q[:, 2]) > 6)).sum()))
    np.save("/tmp/chunk_poses.npy", np.array(r["poses"]))
