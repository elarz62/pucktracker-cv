"""Calibrate one rink's camera from many frames spread over a game (no hand marking).

    python calib_rink.py <frames_dir> <seed.json> <out_dir>

The camera sits at a fixed spot and only turns and zooms. Unknowns: camera position C, lens k1 and k2,
rink dims (blue line, faceoff-dot depth, goal line), and per frame a rotation and focal length.
Two kinds of evidence, fitted together:
  * features matched between overlapping frames (a turning camera must map one onto the other),
  * painted lines: center red, goal lines, blue lines and the far boards must sit on the line pixels.
Start: one frame's rough pose (seed.json), spread to every frame through the feature matches.
Writes rink.json + ref_*.jpg for rink_app.py, and a contact sheet with the fitted lines drawn.
"""
import json
import pathlib
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot

W = 42.5
S = 0.5
NORM = 960.0


def dist(p, k1, k2):
    u = (p - [960, 540]) / NORM
    r2 = (u ** 2).sum(-1, keepdims=True)
    return u * (1 + k1 * r2 + k2 * r2 ** 2) * NORM + [960, 540]


def undist(p, k1, k2):
    q = (np.asarray(p, float) - [960, 540]) / NORM
    u = q.copy()
    for _ in range(20):
        r2 = (u ** 2).sum(-1, keepdims=True)
        u = q / (1 + k1 * r2 + k2 * r2 ** 2)
    return u * NORM + [960, 540]


def Hcam(r, f, C):
    K = np.array([[f, 0, 960], [0, f, 540], [0, 0, 1.0]])
    return K @ Rot.from_rotvec(r).as_matrix() @ np.array([[1, 0, -C[0]], [0, 1, -C[1]], [0, 0, -C[2]]])


def world(dims, goal_lines=True):
    """Line samples in rink feet, by mask: red (center line, goal lines), blue (blue lines), far (far boards).
    goal_lines=False leaves the goal lines out (rinks where they are too faint or too far off to see)."""
    b, g = dims["blue"], dims["goal"]
    ys = np.arange(-W, W + .01, 1.0)
    yg = np.arange(-W + 12, W - 12 + .01, 1.0)
    xf = np.linspace(-(g - 15), g - 15, 149)
    if not goal_lines:
        yg = yg[:0]
    return {"red": np.r_[np.c_[np.zeros_like(ys), ys], np.c_[np.full_like(yg, g), yg], np.c_[np.full_like(yg, -g), yg]],
            "blue": np.r_[np.c_[np.full_like(ys, b), ys], np.c_[np.full_like(ys, -b), ys]],
            "far": np.c_[xf, np.full_like(xf, W)]}


def masks(bgr, cfg):
    im = cv2.resize(bgr, None, fx=S, fy=S, interpolation=cv2.INTER_AREA).astype(np.float32)
    bb, gg, rr = cv2.split(im)
    m = {"red": rr - (gg + bb) / 2 > cfg["tred"], "blue": bb - (rr + gg) / 2 > cfg["tblue"]}
    m["far"] = m["blue"].copy() if cfg.get("far_blue") else (rr + gg) / 2 - bb > cfg["tyel"]
    return {k: cv2.distanceTransform(1 - v.astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32) for k, v in m.items()}


def project(P, C, r, f, k1, k2):
    w = np.c_[P, np.ones(len(P))] @ Hcam(r, f, C).T
    ok = w[:, 2] > 1e-6
    p = np.full((len(P), 2), -1e4)
    p[ok] = dist(w[ok, :2] / w[ok, 2:], k1, k2)
    return p, ok


def bilinear(d, q):
    h, w = d.shape
    x = np.clip(q[:, 0], 0, w - 1.001)
    y = np.clip(q[:, 1], 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    return (d[y0, x0] * (1 - fx) * (1 - fy) + d[y0, x0 + 1] * fx * (1 - fy) + d[y0 + 1, x0] * (1 - fx) * fy + d[y0 + 1, x0 + 1] * fx * fy)


def main(frdir, seedf, outdir):
    frdir, outdir = pathlib.Path(frdir), pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    seed = json.loads(pathlib.Path(seedf).read_text())
    cfg = seed["cfg"]
    files = sorted(frdir.glob("*.jpg"))
    N = len(files)
    print("frames", N)
    sift = cv2.SIFT_create(2500)
    bf = cv2.BFMatcher()
    imgs, feats, dts = [], [], []
    for f in files:
        im = cv2.imread(str(f))
        imgs.append(im)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        mk = np.full(g.shape, 255, np.uint8)
        mk[int(0.62 * g.shape[0]):] = 0          # skip the glass and crowd right in front of the camera
        k, d = sift.detectAndCompute(g, mk)
        feats.append((np.float32([p.pt for p in k]), d))
        dts.append(masks(im, cfg))
    k1, k2 = seed["k1"], seed.get("k2", 0.0)
    # ---- pairwise matches (undistorted with the seed lens, only to pick inliers)
    pairs = {}
    for i in range(N):
        for j in range(i + 1, min(N, i + 9)):
            (pa, da), (pb, db) = feats[i], feats[j]
            if da is None or db is None or len(da) < 20 or len(db) < 20:
                continue
            ms = [m for m, n in (x for x in bf.knnMatch(da, db, k=2) if len(x) == 2) if m.distance < 0.7 * n.distance]
            if len(ms) < 30:
                continue
            a, b = pa[[m.queryIdx for m in ms]], pb[[m.trainIdx for m in ms]]
            H, inl = cv2.findHomography(undist(a, k1, k2), undist(b, k1, k2), cv2.RANSAC, 4.0)
            if H is None or inl.sum() < 40:
                continue
            sel = np.flatnonzero(inl.ravel())
            rng = np.random.default_rng(i * 1000 + j)
            sel = rng.choice(sel, min(80, len(sel)), replace=False)
            pairs[(i, j)] = (a[sel], b[sel], H, int(inl.sum()))
    print("pairs", len(pairs))
    # ---- initial poses: seed frame, then spread along the strongest matches
    C = np.array(seed["C"], float)
    dims = dict(seed["dims"])
    x = np.full((N, 4), np.nan)
    s0 = seed["frame_index"]
    x[s0] = np.r_[seed["r"], seed["f"]]
    GRID = np.array([[px, py] for px in (300, 960, 1620) for py in (350, 600, 850)], float)

    def pose_from_H(x0, Hw):
        Gi = np.linalg.inv(Hw)
        w = np.c_[undist(GRID, k1, k2), np.ones(len(GRID))] @ Gi.T
        ok = w[:, 2] > 0
        Gw = w[ok, :2] / w[ok, 2:]
        tgt = undist(GRID[ok], k1, k2)
        s = least_squares(lambda v: ((np.c_[Gw, np.ones(len(Gw))] @ Hcam(v[:3], v[3], C).T)[:, :2] /
                                     (np.c_[Gw, np.ones(len(Gw))] @ Hcam(v[:3], v[3], C).T)[:, 2:] - tgt).ravel(),
                          x0, x_scale=[0.01, 0.01, 0.01, 20], loss="soft_l1", f_scale=5)
        return s.x

    done = {s0}
    while True:
        best = None
        for (i, j), (_, _, H, n) in pairs.items():
            if (i in done) != (j in done) and (best is None or n > best[0]):
                best = (n, i, j, H)
        if best is None:
            break
        n, i, j, H = best
        if i in done:
            new, xn = j, pose_from_H(x[i], H @ Hcam(x[i, :3], x[i, 3], C))
        else:
            new, xn = i, pose_from_H(x[j], np.linalg.inv(H) @ Hcam(x[j, :3], x[j, 3], C))
        if not 300 < xn[3] < 3000:      # a bad match (players crowding the lens) gives a nonsense zoom: skip that pair
            del pairs[(i, j)]
            continue
        x[new] = xn
        done.add(new)
    use = sorted(done)
    print("initialized", len(use), "of", N)
    # drop pairs that disagree badly with the starting poses (wrong matches)
    for (i, j) in list(pairs):
        if i not in done or j not in done:
            continue
        a, b = pairs[(i, j)][:2]
        ray = np.c_[(undist(a, k1, k2) - [960, 540]) / x[i, 3], np.ones(len(a))] @ Rot.from_rotvec(x[i, :3]).as_matrix()
        c = ray @ Rot.from_rotvec(x[j, :3]).as_matrix().T
        e = np.full(len(a), 1e9)
        okz = c[:, 2] > 1e-3
        e[okz] = np.linalg.norm(dist(c[okz, :2] / c[okz, 2:] * x[j, 3] + [960, 540], k1, k2) - b[okz], axis=1)
        if np.median(e) > 80:
            del pairs[(i, j)]
    print("pairs kept", len(pairs))
    idx = {f: n for n, f in enumerate(use)}
    pr = [(i, j, v) for (i, j), v in pairs.items() if i in idx and j in idx]
    # line samples per frame, chosen at the initial pose (only points in view)
    WM = world(dims, cfg.get("calib_goal", True))
    ymin = cfg.get("ice_y_min", -W - 1)
    vis = {}
    for f in use:
        for key, P in WM.items():
            p, ok = project(P, C, x[f, :3], x[f, 3], k1, k2)
            q = p * S
            h, w_ = dts[f][key].shape
            ins = ok & (q[:, 0] > 2) & (q[:, 0] < w_ - 3) & (q[:, 1] > 2) & (q[:, 1] < h - 3) & (P[:, 1] >= ymin)
            vis[(f, key)] = np.flatnonzero(ins)
    G = 9  # C(3), k1, k2, blue, doty, goal, spare
    nP = G + 4 * len(use)

    def unpack(v):
        Cv, k1v, k2v = v[:3], v[3], v[4]
        dv = {"blue": v[5], "doty": v[6], "goal": v[7]}
        X = v[G:].reshape(-1, 4)
        return Cv, k1v, k2v, dv, X

    WGT = {"red": 0.5, "blue": 1.0, "far": 1.0}

    def resid(v):
        Cv, k1v, k2v, dv, X = unpack(v)
        WMv = world(dv, cfg.get("calib_goal", True))
        out = []
        for f in use:
            r_, f_ = X[idx[f], :3], X[idx[f], 3]
            for key, P in WMv.items():
                sel = vis[(f, key)]
                if not len(sel):
                    continue
                p, ok = project(P[sel], Cv, r_, f_, k1v, k2v)
                d = np.minimum(bilinear(dts[f][key], p * S), 15.0)
                d[~ok] = 15.0
                out.append(WGT[key] * d * np.sqrt(60 / max(len(sel), 60)))
        for i, j, (a, b, _, _) in pr:
            # ray through a in frame i, seen from frame j (rotation + zoom only)
            ri, fi = X[idx[i], :3], X[idx[i], 3]
            rj, fj = X[idx[j], :3], X[idx[j], 3]
            ua = undist(a, k1v, k2v)
            ray = np.c_[(ua - [960, 540]) / fi, np.ones(len(ua))] @ Rot.from_rotvec(ri).as_matrix()   # R_i^T * k^-1 u
            c = ray @ Rot.from_rotvec(rj).as_matrix().T
            pj = c[:, :2] / c[:, 2:] * fj + [960, 540]
            out.append(0.5 * S * (dist(pj, k1v, k2v) - b).ravel())
        out.append(np.array([20 * (dv["goal"] - 89.0) / 89.0 * 0]))   # goal left free; kept for shape
        return np.concatenate(out)

    v0 = np.r_[C, k1, k2, dims["blue"], dims["doty"], dims["goal"], 0, x[use].ravel()]
    # Jacobian sparsity
    r0 = resid(v0)
    J = lil_matrix((len(r0), nP), dtype=int)
    row = 0
    for f in use:
        for key in WM:
            n = len(vis[(f, key)])
            if not n:
                continue
            J[row:row + n, :8] = 1
            J[row:row + n, G + 4 * idx[f]:G + 4 * idx[f] + 4] = 1
            row += n
    for i, j, (a, b, _, _) in pr:
        n = 2 * len(a)
        J[row:row + n, 3:5] = 1
        J[row:row + n, G + 4 * idx[i]:G + 4 * idx[i] + 4] = 1
        J[row:row + n, G + 4 * idx[j]:G + 4 * idx[j] + 4] = 1
        row += n
    J[row:row + 1, 7] = 1
    lo = np.r_[C - [20, 20, 15], -0.5, -0.5, 12, 14, 50, -1, np.tile([-np.inf, -np.inf, -np.inf, 250], len(use))]
    hi = np.r_[C + [20, 20, 15], 0.5, 0.5, 32, 30, 100, 1, np.tile([np.inf, np.inf, np.inf, 3000], len(use))]
    v0 = np.clip(v0, lo + 1e-9, hi - 1e-9)
    print("residuals", len(r0), "start rms", round(float(np.sqrt(np.mean(r0 ** 2))), 2))
    sol = least_squares(resid, v0, jac_sparsity=J, loss="soft_l1", f_scale=3.0, bounds=(lo, hi), x_scale="jac", max_nfev=60, verbose=1)
    Cv, k1v, k2v, dv, X = unpack(sol.x)
    print("C", Cv.round(2), "k1", round(k1v, 4), "k2", round(k2v, 4), "dims", {k: round(v, 2) for k, v in dv.items()})
    # per-frame line fit (median px) and refs
    WMv = world(dv, cfg.get("calib_goal", True))
    q = {}
    for f in use:
        row_ = []
        for key in ("red", "blue", "far"):
            p, ok = project(WMv[key], Cv, X[idx[f], :3], X[idx[f], 3], k1v, k2v)
            qq = p * S
            h, w_ = dts[f][key].shape
            ins = ok & (qq[:, 0] >= 0) & (qq[:, 0] < w_ - 1) & (qq[:, 1] >= 0) & (qq[:, 1] < h - 1) & (WMv[key][:, 1] >= ymin)
            row_.append(float(np.median(bilinear(dts[f][key], qq[ins])) / S) if ins.sum() >= 10 else None)
        q[f] = row_
    gate = {"red": 0, "blue": 1, "far": 2}
    gk = [gate[k] for k in cfg.get("calib_gate", ["red", "blue", "far"])]
    good = [f for f in use if all(q[f][i] is None or q[f][i] <= 4 for i in gk) and sum(q[f][i] is not None for i in gk) >= min(2, len(gk))]
    np.savez(outdir / "poses.npz", names=np.array([files[f].stem for f in use]), X=X)
    print("frames fitting within 4 px:", len(good), "of", len(use))
    refs = []
    for f in good:
        name = f"ref_{files[f].stem}.jpg"
        cv2.imwrite(str(outdir / name), imgs[f], [cv2.IMWRITE_JPEG_QUALITY, 92])
        refs.append({"file": name, "r": [float(v) for v in X[idx[f], :3]], "f": float(X[idx[f], 3])})
    rink = {"C": [float(v) for v in Cv], "k1": float(k1v), "k2": float(k2v), "blue": float(dv["blue"]), "doty": float(dv["doty"]),
            "goal": float(dv["goal"]), "refs": refs, **{k: v for k, v in cfg.items()}}
    (outdir / "rink.json").write_text(json.dumps(rink, indent=1))
    (outdir / "calib_report.json").write_text(json.dumps({"q": {files[f].stem: q[f] for f in use}, "not_initialized": [files[f].stem for f in range(N) if f not in done]}))
    # contact sheet
    tiles = []
    for f in use[:: max(1, len(use) // 24)][:24]:
        im = imgs[f].copy()
        for key, col in (("red", (0, 0, 255)), ("blue", (255, 80, 0)), ("far", (0, 220, 255))):
            P = world(dv, cfg.get("calib_goal", True))[key]
            p, ok = project(P, Cv, X[idx[f], :3], X[idx[f], 3], k1v, k2v)
            for pt in p[ok]:
                if 0 <= pt[0] < 1920 and 0 <= pt[1] < 1080:
                    cv2.circle(im, (int(pt[0]), int(pt[1])), 3, col, -1)
        cv2.putText(im, files[f].stem, (20, 60), 0, 2, (0, 0, 255), 4)
        tiles.append(cv2.resize(im, (480, 270)))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(outdir / "sheet.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
