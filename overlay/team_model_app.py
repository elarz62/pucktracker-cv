"""Team model: is this player ours, the other team, a referee, or not a player at all?

Trained once per jersey color (ours in white, ours in blue) and reused for every game in that jersey.

    modal run overlay/team_model_app.py::main --jersey white --train 2026-09-26 --test 2026-09-19

Steps:
  1. crops: up to 6 crops of every track in the current tracks.csv, per game part (CPU, cached).
  2. train (GPU): DINOv2 ViT-B/14 with its last 4 blocks fine-tuned plus a 4-way head.
     Labels from the training game(s):
       ours  = jersey-number tags from the Shift Marker, plus rink-page fixes to our color
       them  = tracks both the old and the new color rules call the other color (not tagged)
       ref   = tracks both the old classifier and the height rule call a referee, plus ref fixes
       other = "not a player" tags and fixes, plus a sample of crowd tracks off the ice
  3. predict: per-track probabilities for any game, saved to /data/games/<id>/rink/team_pred.json.
     The rink build reads them (see learn_teams in rink_app.py).
Honest test: the held-out game's jersey tags (all ours) are never used in training.
"""
import json
import pathlib

import modal

app = modal.App("pucktracker-teammodel")
vol = modal.Volume.from_name("pucktracker-videos")
STATUS = modal.Dict.from_name("pucktracker-status", create_if_missing=True)   # "train_<jersey>": progress for the pages
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "git", "ffmpeg")
    .pip_install("torch==2.4.1", "torchvision==0.19.1", "opencv-python-headless==4.10.0.84", "pandas==2.2.3",
                 "scikit-learn==1.5.2", "numpy==1.26.4")
)
DATA = pathlib.Path("/data")
CH, CW = 168, 84          # crop size (multiples of the 14 px ViT patch)
PER_TRACK = 6
CLASSES = ["ours", "them", "ref", "other", "goalie"]   # goalie added 2026-12-09: goalies by look, either team
GOALIE_TAGS = {"2026-09-26": {"10"}}   # jersey numbers that were goalies in tagged games (Sep 26 roster: #10)
GOALIE_SEED_S = 8.0   # crease tracks at least this long seed the goalie class until enough are sorted by hand


def gdir(g):
    return DATA / "games" / g


@app.function(image=image, volumes={str(DATA): vol}, cpu=4, memory=16384, timeout=2 * 3600)
def crops(game_id: str, part: int) -> dict:
    import cv2
    import numpy as np
    import pandas as pd
    game = json.loads((gdir(game_id) / "game.json").read_text())
    p = game["parts"][part]
    stem = pathlib.Path(p["file"]).stem
    tr = pd.read_csv(DATA / "out" / stem / "tracks.csv", usecols=["frame", "track_id", "x1", "y1", "x2", "y2"])
    cap = cv2.VideoCapture(str(DATA / "videos" / p["file"]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    tr = tr[(tr.frame >= p["start"] * fps) & (tr.frame < p["end"] * fps) & (tr.y2 - tr.y1 >= 20)]
    want = {}
    for t, g in tr.groupby("track_id"):
        if len(g) < 4:
            continue
        rows = g.iloc[np.linspace(0, len(g) - 1, min(PER_TRACK, len(g))).astype(int)]
        for r in rows.itertuples():
            want.setdefault(int(r.frame), []).append((int(t), r.x1, r.y1, r.x2, r.y2))
    ids, ims, hs = [], [], []
    f = -1
    for target in sorted(want):
        if target - f > 48:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            f = target
        while f < target:
            cap.grab()
            f += 1
        ok, im = cap.read()
        f += 1
        if not ok:
            break
        for t, x1, y1, x2, y2 in want[target]:
            px, py = 0.1 * (x2 - x1), 0.05 * (y2 - y1)
            a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
            c = im[b:int(y2 + py), a:int(x2 + px)]
            if c.size and c.shape[0] >= 16 and c.shape[1] >= 8:
                ids.append(f"{part}:{t}")
                hs.append(int(y2 - y1))
                ims.append(cv2.cvtColor(cv2.resize(c, (CW, CH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    np.savez(gdir(game_id) / f"team_crops_{part}.npz", ids=np.array(ids), ims=np.stack(ims), hs=np.array(hs))
    vol.commit()
    return {"game": game_id, "part": part, "tracks": len(set(ids)), "crops": len(ids)}


def load_crops(game_id):
    import numpy as np
    n = len(json.loads((gdir(game_id) / "game.json").read_text())["parts"])
    ids, ims = [], []
    for part in range(n):
        z = np.load(gdir(game_id) / f"team_crops_{part}.npz")
        ids.append(z["ids"])
        ims.append(z["ims"])
    return np.concatenate(ids), np.concatenate(ims)


def labels(game_id, jersey):
    """Track -> class for a training game (see module doc)."""
    import numpy as np
    import pandas as pd
    import pickle
    game = json.loads((gdir(game_id) / "game.json").read_text())
    ours_code = "w" if jersey == "white" else "b"
    them_old = "blue" if jersey == "white" else "white"
    lab = {}
    # rule labels from the rink build (team per track before fixes), when the game has one
    rink = gdir(game_id) / "rink"
    rule = {}
    if (rink / "rules_team.json").exists():
        rule = json.loads((rink / "rules_team.json").read_text())
    for i, p in enumerate(game["parts"]):
        tm = pd.read_csv(DATA / "out" / pathlib.Path(p["file"]).stem / "teams.csv")
        n_stands = 0
        for r in tm.itertuples():
            k = f"{i}:{int(r.track_id)}"
            if r.team == them_old and rule.get(k, "b" if ours_code == "w" else "w") != ours_code:
                lab[k] = "them"
            elif r.team == "ref" and rule.get(k, "r") == "r":
                lab[k] = "ref"
            elif r.team == "stands" and n_stands < 400 and rule.get(k) is None:
                lab[k] = "other"
                n_stands += 1
    tags = json.loads((gdir(game_id) / "tags.json").read_text()) if (gdir(game_id) / "tags.json").exists() else {}
    for k, v in tags.items():
        if str(v).isdigit():
            lab[k] = "ours"
        elif v == "x":
            lab[k] = "other"
    sl = gdir(game_id) / "sort" / "labels.json"
    hand = json.loads(sl.read_text()) if sl.exists() else {}
    # Auto "ref" labels were mostly wrong (42% vs Eric's sorts), so enough hand refs replace them.
    # Auto "them" labels were 93% right and dropping them halved recall on the other team, so they stay.
    for c in ("ref",):
        if sum(v == c for v in hand.values()) >= 40:
            lab = {k: v for k, v in lab.items() if v != c}
    fx = json.loads((rink / "team_fix.json").read_text()) if (rink / "team_fix.json").exists() else {}
    # tracks that hold two people (hand-fixed to different colors at different times) teach nothing clean
    split = json.loads((rink / "split_tracks.json").read_text()) if (rink / "split_tracks.json").exists() else {}
    fx = {k: v for k, v in fx.items() if k not in split}
    for k, v in fx.items():
        lab[k] = {"x": "other", "r": "ref"}.get(v, "ours" if v == ours_code else "them")
    # goalies: tagged goalie numbers, plus tracks that sat in a crease (from the rink build) until 40 are sorted by hand
    for k, v in tags.items():
        if str(v) in GOALIE_TAGS.get(game_id, ()):
            lab[k] = "goalie"
    gk = rink / "goalie_keys.json"
    if gk.exists() and sum(v == "goalie" for v in hand.values()) < 40:
        nog = set(json.loads((rink / "goalie_fix.json").read_text())) if (rink / "goalie_fix.json").exists() else set()
        for k, d in json.loads(gk.read_text()).items():
            if d >= GOALIE_SEED_S and k not in nog and lab.get(k) != "ref":
                lab[k] = "goalie"
    for k, v in hand.items():
        if v in CLASSES:
            lab[k] = v
    return lab


def backbone():
    import torch
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")


def make_prep(dev):
    import torch
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def prep(x):
        x = torch.as_tensor(x, device=dev).permute(0, 3, 1, 2).float() / 255.0
        return (x - mean) / std
    return prep


def finetune(m, X, y, epochs, prep, dev="cuda", progress=None):
    import numpy as np
    import torch
    import torch.nn as nn
    for p in m.parameters():
        p.requires_grad = False
    for blk in m.blocks[-4:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in m.norm.parameters():
        p.requires_grad = True
    head = nn.Linear(768, len(CLASSES)).to(dev)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": params, "lr": 2e-5}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=0.05)
    y = np.asarray(y)
    yt = torch.tensor(y, device=dev)
    cnt = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = 1.0 / np.maximum(cnt[y], 1)
    w /= w.sum()
    steps = max(200, epochs * len(X) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-5, 1e-3], total_steps=steps)
    rng = np.random.default_rng(0)
    loss_f = nn.CrossEntropyLoss(label_smoothing=0.1)
    m.train()
    for s in range(steps):
        if progress and s % max(1, steps // 20) == 0:
            progress(s / steps)
        b = rng.choice(len(X), 64, p=w)
        x = prep(X[b])
        if rng.random() < 0.5:
            x = x.flip(3)
        x = x * (1 + 0.3 * (torch.rand(len(b), 1, 1, 1, device=dev) - 0.5)) + 0.3 * (torch.rand(len(b), 1, 1, 1, device=dev) - 0.5)
        dy, dx = rng.integers(-10, 11), rng.integers(-6, 7)
        x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_f(head(m(x)), yt[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    m.eval()
    return head


def predict_tracks(m, head, ids, X, prep):
    import numpy as np
    import torch
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(0, len(X), 512):
            out.append(torch.softmax(head(m(prep(X[k:k + 512]))).float(), 1).cpu().numpy())
    P = np.concatenate(out)
    res = {}
    order = np.argsort(ids, kind="stable")
    ids_s, P_s = ids[order], P[order]
    cuts = np.flatnonzero(ids_s[1:] != ids_s[:-1]) + 1
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(ids_s)]):
        res[str(ids_s[a])] = [round(float(v), 4) for v in P_s[a:b].mean(0)]
    return res


@app.function(image=image, gpu="L4", volumes={str(DATA): vol}, cpu=8, memory=65536, timeout=3 * 3600)
def train(jersey: str, train_games: list, test_games: list, epochs: int = 6, holdout: dict = None, report_progress: bool = False) -> dict:
    """holdout {track: label}: kept out of training and scored afterwards; the model is then NOT saved."""
    import time
    import numpy as np
    import torch
    dev = "cuda"
    prep = make_prep(dev)
    Xs, ys = [], []
    stats = {}
    for g in train_games:
        ids, X = load_crops(g)
        lab = labels(g, jersey)
        if holdout:
            lab = {k: v for k, v in lab.items() if k not in holdout}
        sel = np.array([lab.get(str(i)) is not None for i in ids])
        Xs.append(X[sel])
        ys.append([CLASSES.index(lab[str(i)]) for i in ids[sel]])
        stats[g] = {c: int(sum(v == c for v in lab.values())) for c in CLASSES}
    X, y = np.concatenate(Xs), np.concatenate(ys)
    m = backbone().to(dev)
    def progress(f):
        if report_progress:
            st = STATUS.get(f"train_{jersey}", {}) or {}
            st.update(state="running", step="Training the model on the GPU", pct=round(5 + 75 * f), t=time.time())
            STATUS[f"train_{jersey}"] = st
    head = finetune(m, X, y, epochs, prep, progress=progress)
    if holdout:
        g = train_games[0]
        ids, Xg = load_crops(g)
        keep = np.isin(ids, list(holdout))
        pred = predict_tracks(m, head, ids[keep], Xg[keep], prep)
        top = {k: CLASSES[int(np.argmax(p))] for k, p in pred.items()}
        res = {c: [int(sum(top[k] == c for k in top if holdout[k] == c)), int(sum(holdout[k] == c for k in top))] for c in CLASSES}
        return {"holdout_right": int(sum(top[k] == holdout[k] for k in top)), "holdout_n": len(top), "by_class": res,
                "pred": top}
    torch.save({"model": m.state_dict(), "head": head.state_dict(), "classes": CLASSES, "jersey": jersey,
                "trained_on": train_games}, DATA / "models" / f"team_{jersey}.pt")
    report = {"train_labels": stats}
    for g in list(train_games) + list(test_games):
        ids, Xg = load_crops(g)
        pred = predict_tracks(m, head, ids, Xg, prep)
        (gdir(g) / "rink").mkdir(parents=True, exist_ok=True)
        (gdir(g) / "rink" / "team_pred.json").write_text(json.dumps({"jersey": jersey, "classes": CLASSES, "tracks": pred}))
        if g in test_games:
            tags = json.loads((gdir(g) / "tags.json").read_text())
            ours = [k for k, v in tags.items() if str(v).isdigit() and k in pred]
            xs = [k for k, v in tags.items() if v == "x" and k in pred]
            top = {k: CLASSES[int(np.argmax(p))] for k, p in pred.items()}
            report[g] = {"tracks": len(pred), "tagged_ours": len(ours),
                         "ours_called_ours_pct": round(100 * np.mean([top[k] == "ours" for k in ours]), 1) if ours else None,
                         "not_player_tags": len(xs),
                         "not_player_called_ours_pct": round(100 * np.mean([top[k] == "ours" for k in xs]), 1) if xs else None,
                         "split": {c: sum(v == c for v in top.values()) for c in CLASSES}}
    vol.commit()
    return report


LOPSIDED = 0.7      # a model that calls more than this share of a game's players "ours" doesn't know the opponent
OVERCALL = 0.08     # ...or calls this much more of the game "ours" than the jersey colors do
COLOR_W = 0.7       # then the per-game jersey color split gets this weight (Haverhill 2026-12-05: 30/40 -> 37/40)


def color_guard(ids, X, pred, classes, jersey):
    """Sanity check on the model's team calls for one game. Each team has about as many skaters on the ice, so
    the model calling most players "ours" means it has never seen this opponent's jersey (Haverhill: 86% when
    the truth was 59%). Then the two jersey groups are found by color in this game alone (two clusters on the
    chest: white share, dark share, hue), the group matching our jersey is ours, and that vote is mixed in.
    Refs and not-a-player calls stay the model's. Returns (pred, info)."""
    import cv2
    import numpy as np
    from sklearn.cluster import KMeans
    io, it = classes.index("ours"), classes.index("them")
    players = [k for k, p in pred.items() if int(np.argmax(p)) in (io, it)]
    share = float(np.mean([pred[k][io] > pred[k][it] for k in players])) if players else 0.0
    info = {"players": len(players), "ours_share": round(share, 3), "lopsided": False}
    if len(players) < 10:
        return pred, info
    keep = np.isin(ids, players)

    def feat(im):
        t = im[34:84, 22:62]
        h, s, v = cv2.cvtColor(t, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float).T
        col = (s > 70) & (v > 60)
        return np.r_[((s < 50) & (v > 150)).mean(), (v < 80).mean(), np.histogram(h[col], bins=6, range=(0, 180))[0] / len(v)]
    F = np.array([feat(im) for im in X[keep]])
    # Three groups first: a goalie in a third jersey color (Nov 29's teal goalie) or refs the model missed form a
    # small group of their own and sit out the vote, so they can't drag either team's color. If no group is
    # small, it is just two jerseys.
    km = KMeans(3, n_init=10, random_state=0).fit(F)
    sizes = np.bincount(km.labels_, minlength=3) / len(F)
    odd = int(np.argmin(sizes)) if sizes.min() < 0.15 else None
    if odd is None:
        km = KMeans(2, n_init=10, random_state=0).fit(F)
    main = [c for c in range(len(km.cluster_centers_)) if c != odd]
    oc = max(main, key=lambda c: km.cluster_centers_[c, 0 if jersey == "white" else 1])
    votes = {}
    for k, l in zip(ids[keep], km.labels_):
        if l != odd:
            votes.setdefault(str(k), []).append(int(l == oc))
    info["odd_group_share"] = round(float(sizes.min()), 3) if odd is not None else None
    # The full Dec 5 game called 69.8% ours, just under the line, while its jersey colors said 58%. A model that
    # calls clearly more players ours than the colors do is folding the new opponent into us (Dec 5 +0.12,
    # Haverhill clip +0.22; known games Sep 19 +0.02, Sep 26 -0.14, Nov 29 -0.25).
    color_share = float(np.mean([np.mean(votes[k]) >= 0.5 for k in players if k in votes]))
    info["color_ours_share"] = round(color_share, 3)
    info["lopsided"] = share > LOPSIDED or share - color_share > OVERCALL
    if not info["lopsided"]:
        return pred, info
    out = dict(pred)
    for k in players:
        if k not in votes:   # all of its crops were in the odd group: keep the model's call (the rink build's crease rule colors goalies)
            continue
        p = list(pred[k])
        team = p[io] + p[it]
        pm = p[io] / max(team, 1e-9)
        mix = float(np.clip(0.5 + COLOR_W * (np.mean(votes[k]) - 0.5) + (1 - COLOR_W) * (pm - 0.5), 0, 1))
        p[io], p[it] = round(team * mix, 4), round(team * (1 - mix), 4)
        out[k] = p
    info["ours_share_after"] = round(float(np.mean([out[k][io] > out[k][it] for k in players])), 3)
    return out, info


@app.function(image=image, gpu="L4", volumes={str(DATA): vol}, cpu=8, memory=32768, timeout=2 * 3600)
def predict(game_id: str, jersey: str) -> dict:
    """Team calls for a new game with the saved model for this jersey (no training)."""
    import numpy as np
    import torch
    import torch.nn as nn
    vol.reload()
    mp = DATA / "models" / f"team_{jersey}.pt"
    if not mp.exists():
        return {"skipped": f"no {jersey} model yet"}
    dev = "cuda"
    ck = torch.load(mp, map_location=dev)
    m = backbone().to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    head = nn.Linear(768, len(ck["classes"])).to(dev)
    head.load_state_dict(ck["head"])
    ids, X = load_crops(game_id)
    pred = predict_tracks(m, head, ids, X, make_prep(dev))
    rk = gdir(game_id) / "rink"
    rk.mkdir(parents=True, exist_ok=True)
    (rk / "team_pred_model.json").write_text(json.dumps({"jersey": jersey, "classes": ck["classes"], "tracks": pred}))
    pred, guard = color_guard(ids, X, pred, ck["classes"], jersey)
    (rk / "team_pred.json").write_text(json.dumps({"jersey": jersey, "classes": ck["classes"], "tracks": pred, "guard": guard}))
    vol.commit()
    top = [ck["classes"][int(np.argmax(p))] for p in pred.values()]
    return {"tracks": len(pred), "split": {c: top.count(c) for c in ck["classes"]}, "guard": guard}


CUT_P = 0.6          # a sample counts toward a team when the model is at least this sure
CUT_RUN = 3          # samples (half a second apart) in a row before a team stretch counts
CUT_RUN_P = 0.75     # and the stretch's average certainty
CUT_MIN_IOU = 0.15   # a cut needs a real crossing: the track's box overlapping another this much
CUT_STRICT = set()   # 2026-12-30: blue retrained on 445 Dec 28 sorts; normal mode cut 19 of 20 checked swaps right (brightness: about half)


def team_runs(P, classes, cut_p=CUT_P, cut_run=CUT_RUN, cut_run_p=CUT_RUN_P):
    """Confident team stretches in one track's samples: [(class, first_sample, last_sample)].
    Only ours/them/ref count; short or weak stretches are folded into their neighbours as noise."""
    import numpy as np
    keep = [classes.index(c) for c in ("ours", "them", "ref") if c in classes]
    seq = []
    for i, p in enumerate(P):
        c = keep[int(np.argmax(p[keep]))]
        if p[c] >= cut_p:
            seq.append((i, c))
    runs = []
    for i, c in seq:
        if runs and runs[-1][0] == c:
            runs[-1][2] = i
            runs[-1][3].append(i)
        else:
            runs.append([c, i, i, [i]])
    while True:
        weak = [j for j, r in enumerate(runs) if len(r[3]) < cut_run or float(np.mean([P[i][r[0]] for i in r[3]])) < cut_run_p]
        if not weak:
            break
        runs.pop(min(weak, key=lambda j: len(runs[j][3])))
        merged = []
        for r in runs:
            if merged and merged[-1][0] == r[0]:
                merged[-1][2] = r[2]
                merged[-1][3] += r[3]
            else:
                merged.append(r)
        runs = merged
    return [(classes[r[0]], r[1], r[2]) for r in runs]


def flip_count(P, classes, th=0.7):
    """The step 1 swap measure: at least 2 sure ours and 2 sure them, with at most 2 changes between them."""
    io, it = classes.index("ours"), classes.index("them")
    s = "".join("O" if p[io] > th else "T" if p[it] > th else "" for p in P)
    ch = sum(1 for i in range(1, len(s)) if s[i] != s[i - 1])
    return s.count("O") >= 2 and s.count("T") >= 2 and ch <= 2


@app.function(image=image, gpu="L4", volumes={str(DATA): vol}, cpu=8, memory=65536, timeout=3 * 3600)
def teamcut(game_id: str, part: int, jersey: str, apply: bool = False, strict: bool = None, bright: bool = False) -> dict:
    """Team-aware swap re-check for one game part. The tracker sometimes hands a box from one kid to another
    when they cross; when the two kids are on different teams the track changes team partway through.
    Look at every track twice a second with the team model, find tracks that hold one team for a while and
    then another, and cut them at the crossing (the frame where the box overlaps another box the most).
    The original tracks.csv / teams.csv are kept as *_before_teamcut.csv and are always the starting point,
    so this can be re-run. Writes out/<stem>/teamcut.json (pieces per cut track) and, with apply, the new
    tracks.csv / teams.csv. Crops around each cut go to tmp/teamcut_<game>_<part>.npz for checking by eye."""
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    vol.reload()
    if strict is None:
        strict = jersey in CUT_STRICT
    prm = (0.8, 5, 0.9) if strict else (CUT_P, CUT_RUN, CUT_RUN_P)
    game = json.loads((gdir(game_id) / "game.json").read_text())
    p = game["parts"][part]
    od = DATA / "out" / pathlib.Path(p["file"]).stem
    for n in ("tracks", "teams"):
        if not (od / f"{n}_before_teamcut.csv").exists():
            (od / f"{n}_before_teamcut.csv").write_bytes((od / f"{n}.csv").read_bytes())
    tr = pd.read_csv(od / "tracks_before_teamcut.csv")
    tm = pd.read_csv(od / "teams_before_teamcut.csv")
    cap = cv2.VideoCapture(str(DATA / "videos" / p["file"]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    step = max(1, int(round(fps / 2)))
    win = tr[(tr.frame >= p["start"] * fps) & (tr.frame < p["end"] * fps) & (tr.y2 - tr.y1 >= 20)]
    want, samp = {}, {}
    for t, g in win.groupby("track_id"):
        g = g[~(g.frame // step).duplicated()]
        if len(g) < 2 * prm[1]:
            continue
        samp[int(t)] = g.frame.values
        for r in g.itertuples():
            want.setdefault(int(r.frame), []).append((int(t), r.x1, r.y1, r.x2, r.y2))
    keys, ims = [], []
    f = -1
    for target in sorted(want):
        if target - f > 48:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            f = target
        while f < target:
            cap.grab()
            f += 1
        ok, im = cap.read()
        f += 1
        if not ok:
            break
        for t, x1, y1, x2, y2 in want[target]:
            px, py = 0.1 * (x2 - x1), 0.05 * (y2 - y1)
            a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
            c = im[b:int(y2 + py), a:int(x2 + px)]
            if c.size and c.shape[0] >= 16 and c.shape[1] >= 8:
                keys.append((t, target))
                ims.append(cv2.cvtColor(cv2.resize(c, (CW, CH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    X = np.stack(ims)
    dev = "cuda"
    ck = torch.load(DATA / "models" / f"team_{jersey}.pt", map_location=dev)
    classes = ck["classes"]
    m = backbone().to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    head = nn.Linear(768, len(classes)).to(dev)
    head.load_state_dict(ck["head"])
    prep = make_prep(dev)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(0, len(X), 512):
            out.append(torch.softmax(head(m(prep(X[k:k + 512]))).float(), 1).cpu().numpy())
    P = np.concatenate(out)
    bstat = None
    if bright:
        # chest brightness splits a light team from a dark one far better than the model can (Dec 28: navy about
        # 40, white about 150). Keep the model's player/ref/other call, and let brightness split the player
        # share between ours and them where it is clear. Threshold per game (Otsu on player crops), and which
        # side is ours comes from the model's own average.
        # median, not mean: a navy jersey's white crest or a white jersey's red stripes don't move it
        gray = np.median(X[:, int(CH * 0.22):int(CH * 0.55), int(CW * 0.3):int(CW * 0.7)].astype(np.float32).mean(axis=3).reshape(len(X), -1), axis=1)
        io, it = classes.index("ours"), classes.index("them")
        pl = P[:, io] + P[:, it]
        v = gray[pl > 0.6]
        cand = np.arange(40, 200, 2.0)
        sc = [(v < c).mean() * (v >= c).mean() * (v[v >= c].mean() - v[v < c].mean()) ** 2 if 0 < (v < c).sum() < len(v) else 0 for c in cand]
        thr = float(cand[int(np.argmax(sc))])
        dark = gray < thr
        ours_dark = P[dark & (pl > 0.6), io].mean() > P[~dark & (pl > 0.6), io].mean()
        lo, hi = v[v < thr], v[v >= thr]
        gap = float(hi.mean() - lo.mean()) if len(lo) and len(hi) else 0.0
        if gap > 35:
            s_ = max(gap / 8, 4.0)
            pdk = 1 / (1 + np.exp((gray - thr) / s_))          # how dark, 0..1
            po = pdk if ours_dark else 1 - pdk
            P = P.copy()
            P[:, io], P[:, it] = pl * po, pl * (1 - po)
        bstat = {"threshold": thr, "gap": round(gap, 1), "ours_dark": bool(ours_dark), "used": gap > 35}
    per = {}
    for j, (t, fr) in enumerate(keys):
        per.setdefault(t, []).append((fr, j))
    byf = {fr: g for fr, g in tr.groupby("frame")}
    next_id = int(tr.track_id.max()) + 1
    cuts, look = {}, []
    before = after = n_tr = 0
    t_before = t_after = t_all = 0.0
    for t, rows in per.items():
        rows.sort()
        frs = np.array([r[0] for r in rows])
        Pt = P[[r[1] for r in rows]]
        dur = (frs[-1] - frs[0]) / fps
        top = classes[int(np.argmax(Pt.mean(0)))]
        is_player = top in ("ours", "them")
        if is_player and dur >= 2:
            n_tr += 1
            t_all += dur
            if flip_count(Pt, classes):
                before += 1
                t_before += dur
        runs = team_runs(Pt, classes, *prm)
        if len(runs) < 2 or len(runs) > 4:   # one team, or flickering back and forth (unsure, leave it)
            if is_player and dur >= 2 and flip_count(Pt, classes):
                after += 1
                t_after += dur
            continue
        bounds, ious = [], []
        for (ca, a0, a1), (cb, b0, b1) in zip(runs[:-1], runs[1:]):
            fa, fb = int(frs[a1]), int(frs[b0])
            best, cut = 0.05, (fa + fb + 1) // 2
            for fr in range(fa + 1, fb + 1):
                g = byf.get(fr)
                if g is None:
                    continue
                me = g[g.track_id == t]
                if not len(me):
                    continue
                x1, y1, x2, y2 = me[["x1", "y1", "x2", "y2"]].values[0]
                o = g[g.track_id != t]
                if not len(o):
                    continue
                ix = np.clip(np.minimum(x2, o.x2.values) - np.maximum(x1, o.x1.values), 0, None)
                iy = np.clip(np.minimum(y2, o.y2.values) - np.maximum(y1, o.y1.values), 0, None)
                inter = ix * iy
                iou = inter / ((x2 - x1) * (y2 - y1) + (o.x2.values - o.x1.values) * (o.y2.values - o.y1.values) - inter)
                if iou.max() > best:
                    best, cut = float(iou.max()), fr
            bounds.append(int(cut))
            ious.append(best)
            look.append((t, rows[max(a0, a1 - 3):a1 + 1], rows[b0:b0 + 4], ca, cb, cut, best))
        # cut only where the box really crossed another one. Without a crossing the team evidence is flickering
        # (Dec 28: every by-eye false cut had no overlap; real swaps overlapped 0.15 to 0.8)
        keep_b = [j for j, (fr_, bst) in enumerate(zip(bounds, ious)) if bst >= CUT_MIN_IOU]
        if not keep_b:
            look = look[:len(look) - len(bounds)]
            if is_player and dur >= 2 and flip_count(Pt, classes):
                after += 1
                t_after += dur
            continue
        if len(keep_b) < len(bounds):
            look = look[:len(look) - len(bounds)] + [lk for j, lk in enumerate(look[len(look) - len(bounds):]) if j in keep_b]
            groups, cur = [], [runs[0]]
            for j in range(1, len(runs)):
                if j - 1 in keep_b:
                    groups.append(cur)
                    cur = []
                cur.append(runs[j])
            groups.append(cur)
            runs = [(max(g_, key=lambda r_: r_[2] - r_[1])[0], g_[0][1], g_[-1][2]) for g_ in groups]
            bounds = [bounds[j] for j in keep_b]
        pieces = []
        edges = [-10 ** 9] + bounds + [10 ** 9]
        for k, (c, a0, a1) in enumerate(runs):
            nid = t if k == 0 else next_id
            if k:
                next_id += 1
            pieces.append({"id": int(nid), "from": int(edges[k]), "to": int(edges[k + 1]), "cls": c,
                           "secs": round(float(frs[a1] - frs[a0]) / fps, 1)})
            ps = Pt[a0:a1 + 1]
            if is_player and (frs[a1] - frs[a0]) / fps >= 2 and flip_count(ps, classes):
                after += 1
                t_after += (frs[a1] - frs[a0]) / fps
        cuts[int(t)] = pieces
    t_before, t_after, t_all = float(t_before), float(t_after), float(t_all)
    res = {"part": part, "samples": len(X), "tracks_checked": len(per), "cut_tracks": len(cuts),
           "new_pieces": sum(len(v) - 1 for v in cuts.values()), "player_tracks": n_tr,
           "flips_before": before, "flips_after": after,
           "flip_time_before_pct": round(100 * t_before / max(t_all, 1), 2), "flip_time_after_pct": round(100 * t_after / max(t_all, 1), 2),
           "bright": bstat}
    (od / "teamcut.json").write_text(json.dumps({"applied": bool(apply), "fps": fps, "stats": res,
                                                  "cuts": {str(k): v for k, v in cuts.items()}}))
    # keep the model's look at every sample (twice a second per track), under the track id each sample ends up
    # with after the cuts: the rink build colors stretches of a track from these (a click colors its stretch
    # and carries until the model clearly sees someone else)
    s_tid = np.array([t for t, _ in keys])
    s_fr = np.array([fr for _, fr in keys])
    fin = s_tid.copy()
    for t, pieces in cuts.items():
        sel = s_tid == t
        for pc in pieces[1:]:
            fin[sel & (s_fr >= pc["from"]) & (s_fr < pc["to"])] = pc["id"]
    if apply:
        np.savez_compressed(od / "team_samples.npz", tid=fin.astype(np.int32), frame=s_fr.astype(np.int32),
                            P=P.astype(np.float16), classes=np.array(classes))
    if apply:
        tid = tr.track_id.values.copy()
        fr = tr.frame.values
        for t, pieces in cuts.items():
            sel = tid == t
            for pc in pieces[1:]:
                tid[sel & (fr >= pc["from"]) & (fr < pc["to"])] = pc["id"]
        tr2 = tr.copy()
        tr2["track_id"] = tid
        tr2.to_csv(od / "tracks.csv", index=False)
        tmi = tm.set_index("track_id")
        extra = []
        for t, pieces in cuts.items():
            if t in tmi.index:
                for pc in pieces[1:]:
                    r = tmi.loc[t].copy()
                    r.name = pc["id"]
                    extra.append(r)
        tm2 = pd.concat([tmi, pd.DataFrame(extra)]) if extra else tmi
        tm2.index.name = "track_id"
        tm2.reset_index().to_csv(od / "teams.csv", index=False)
    # crops around a sample of cuts, for checking by eye
    rng = np.random.default_rng(part)
    pick = rng.permutation(len(look))[:60]
    strips, info = [], []
    for i in pick:
        t, ra, rb, ca, cb, cut, best = look[i]
        a = [X[j] for _, j in ra][-4:]
        b = [X[j] for _, j in rb][:4]
        a = [np.zeros_like(X[0])] * (4 - len(a)) + a
        b = b + [np.zeros_like(X[0])] * (4 - len(b))
        strips.append(np.hstack(a + [np.full((CH, 6, 3), 255, np.uint8)] + b))
        info.append([part, t, ca, cb, cut, round(best, 2), round(cut / fps, 1)])
    (DATA / "tmp").mkdir(exist_ok=True)
    if strips:
        np.savez(DATA / "tmp" / f"teamcut_{game_id}_{part}.npz", strips=np.stack(strips), info=np.array(info, dtype=object))
    vol.commit()
    return res


@app.function(image=image, volumes={str(DATA): vol}, cpu=4, memory=32768, timeout=3600)
def torso(game_id: str) -> dict:
    """Median brightness of the middle of each player's chest, per track: dark jerseys vs white jerseys split
    cleanly on it (Nov 29: peaks near 50 and 135). Writes rink/torso.json; the rink build uses it."""
    import cv2
    import numpy as np
    vol.reload()
    n = len(json.loads((gdir(game_id) / "game.json").read_text())["parts"])
    res = {}
    for part in range(n):
        z = np.load(gdir(game_id) / f"team_crops_{part}.npz")
        for k, im in zip(z["ids"], z["ims"]):
            t = cv2.cvtColor(im[34:84, 28:56], cv2.COLOR_RGB2HSV)
            res.setdefault(str(k), []).append(float(np.median(t[..., 2])))
    out = {k: round(float(np.median(v)), 1) for k, v in res.items()}
    (gdir(game_id) / "rink").mkdir(parents=True, exist_ok=True)
    (gdir(game_id) / "rink" / "torso.json").write_text(json.dumps(out))
    vol.commit()
    return {"tracks": len(out)}


@app.function(image=image, volumes={str(DATA): vol}, cpu=4, memory=16384, timeout=3600)
def make_sort_pool(game_id: str, n: int = 600, keep: bool = False) -> dict:
    """Players worth a hand label: tracks that became dots on the rink, not already tagged or fixed,
    mixing the model's least sure calls with its 'them' and 'ref' calls (the classes with no hand labels).
    Writes /data/games/<id>/sort/pool.json and a 3-crop thumbnail per player."""
    import cv2
    import numpy as np
    vol.reload()
    rink = gdir(game_id) / "rink"
    dots = json.loads((rink / "dots.json").read_text())
    on_ice = {k for v in dots.values() for k in v}
    pred = json.loads((rink / "team_pred.json").read_text())["tracks"] if (rink / "team_pred.json").exists() else {}
    tags = json.loads((gdir(game_id) / "tags.json").read_text()) if (gdir(game_id) / "tags.json").exists() else {}
    fx = json.loads((rink / "team_fix.json").read_text()) if (rink / "team_fix.json").exists() else {}
    ids, ims = load_crops(game_id)
    cnt = {}
    for i in ids:
        cnt[str(i)] = cnt.get(str(i), 0) + 1
    sl = gdir(game_id) / "sort" / "labels.json"
    hand = json.loads(sl.read_text()) if sl.exists() else {}
    # keep: after a re-check rebuild, players already in the pool stay (sorted ones keep their place)
    kept = []
    if keep and (gdir(game_id) / "sort" / "pool.json").exists():
        # players already sorted stay; unsorted ones stay only if they are still on the ice in this rink build
        kept = [e["track"] for e in json.loads((gdir(game_id) / "sort" / "pool.json").read_text())
                if cnt.get(e["track"], 0) >= 3 and (e["track"] in hand or e["track"] in on_ice)]
        kept = list(dict.fromkeys(kept))
    cand = [k for k in on_ice if k not in tags and k not in fx and k not in hand and k not in kept and cnt.get(k, 0) >= 3]
    rng = np.random.default_rng(0)
    rng.shuffle(cand)
    guess = {k: CLASSES[int(np.argmax(pred[k]))] if k in pred else "ours" for k in cand}
    sure = {k: max(pred[k]) if k in pred else 0.0 for k in cand}
    pick = []
    for k in sorted(cand, key=lambda k: sure[k])[: int(n * 0.35)]:
        pick.append(k)
    for c, share in (("them", 0.3), ("ref", 0.2), ("ours", 0.15)):
        pick += [k for k in cand if guess[k] == c and k not in pick][: int(n * share)]
    pick = list(dict.fromkeys(pick))[:max(0, n - len(kept))]
    rng.shuffle(pick)
    pick = kept + pick
    for k in kept:
        guess[k] = CLASSES[int(np.argmax(pred[k]))] if k in pred else "ours"
    out = gdir(game_id) / "sort"
    out.mkdir(parents=True, exist_ok=True)
    order = np.argsort(ids, kind="stable")
    ids_s = ids[order]
    for k in pick:
        a, b = np.searchsorted(ids_s, k, "left"), np.searchsorted(ids_s, k, "right")
        sel = order[a:b][np.linspace(0, b - a - 1, 3).astype(int)]
        strip = np.hstack([ims[j] for j in sel])
        cv2.imwrite(str(out / f"{k.replace(':', '_')}.jpg"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out / "pool.json").write_text(json.dumps([{"track": k, "guess": guess[k]} for k in pick]))
    vol.commit()
    return {"pool": len(pick), "by_guess": {c: sum(guess[k] == c for k in pick) for c in CLASSES}}


@app.function(image=image, volumes={str(DATA): vol}, cpu=4, memory=16384, timeout=3600)
def add_goalie_candidates(game_id: str, n: int = 60) -> dict:
    """Put up to n likely goalies at the front of the sort pool: tracks that sat in a crease (rink build) and
    tracks the model calls goalie, not yet sorted. Thumbnails like make_sort_pool."""
    import cv2
    import numpy as np
    vol.reload()
    rink = gdir(game_id) / "rink"
    pool_p = gdir(game_id) / "sort" / "pool.json"
    pool = json.loads(pool_p.read_text()) if pool_p.exists() else []
    sl = gdir(game_id) / "sort" / "labels.json"
    hand = json.loads(sl.read_text()) if sl.exists() else {}
    have = {e["track"] for e in pool} | set(hand)
    ids, ims = load_crops(game_id)
    cnt = {}
    for i in ids:
        cnt[str(i)] = cnt.get(str(i), 0) + 1
    gk = json.loads((rink / "goalie_keys.json").read_text()) if (rink / "goalie_keys.json").exists() else {}
    pred = json.loads((rink / "team_pred.json").read_text()) if (rink / "team_pred.json").exists() else {}
    pg = {}
    if "goalie" in pred.get("classes", []):
        j = pred["classes"].index("goalie")
        pg = {k: p[j] for k, p in pred["tracks"].items()}
    cand = sorted({k for k in gk} | {k for k, p in pg.items() if p >= 0.3}, key=lambda k: -(gk.get(k, 0) / 10 + pg.get(k, 0)))
    cand = [k for k in cand if k not in have and cnt.get(k, 0) >= 3]
    pick = cand[:n]
    out = gdir(game_id) / "sort"
    out.mkdir(parents=True, exist_ok=True)
    order = np.argsort(ids, kind="stable")
    ids_s = ids[order]
    for k in pick:
        a, b = np.searchsorted(ids_s, k, "left"), np.searchsorted(ids_s, k, "right")
        sel = order[a:b][np.linspace(0, b - a - 1, 3).astype(int)]
        cv2.imwrite(str(out / f"{k.replace(':', '_')}.jpg"), cv2.cvtColor(np.hstack([ims[j] for j in sel]), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    pool = [{"track": k, "guess": "goalie"} for k in pick] + pool
    pool_p.write_text(json.dumps(pool))
    vol.commit()
    return {"added": len(pick), "candidates": len(cand), "crease_tracks": len(gk)}


@app.function(image=image, volumes={str(DATA): vol}, timeout=4 * 3600)
def retrain(jersey: str, games: list) -> dict:
    """Retrain the jersey model on every labeled game (tags, fixes, sorted players), then rebuild the rink views.
    Progress goes to the "pucktracker-status" Dict under train_<jersey> for the rink and sort pages."""
    import time
    key = f"train_{jersey}"
    st = {"state": "running", "step": "Starting a GPU", "pct": 2, "started": time.time(), "t": time.time(), "games": games}
    STATUS[key] = st

    def upd(**kw):
        cur = STATUS.get(key, {}) or {}
        cur.update(kw, t=time.time())
        STATUS[key] = cur
    try:
        vol.reload()
        rep = train.remote(jersey, games, [], report_progress=True)
        upd(step="Scoring every player with the new model", pct=82)
        build = modal.Function.from_name("pucktracker-rink", "build")
        todo = [g for g in games if (gdir(g) / "rink" / "chunks.pkl").exists()]   # only games with a rink view
        for i, g in enumerate(todo):
            upd(step=f"Rebuilding the rink view ({i + 1} of {len(todo)})", pct=85 + int(14 * i / max(1, len(todo))), game=g)
            build.remote(g, only_produce=True)
        (DATA / "models" / f"team_{jersey}_last.json").write_text(json.dumps({"done": time.time(), "report": rep, "games": games}))
        vol.commit()
        upd(state="done", step="Done", pct=100, finished=time.time())
        return rep
    except Exception as e:
        upd(state="failed", step="Stopped", error=str(e)[-300:])
        raise

@app.local_entrypoint()
def main(jersey: str = "white", train: str = "2026-09-26", test: str = "2026-09-19", skip_crops: bool = False, epochs: int = 6):
    games = [g for g in (train.split(",") + test.split(",")) if g]
    if not skip_crops:
        jobs = []
        for g in games:
            n = len(json.loads((pathlib.Path(__file__).parent.parent / "games" / f"{g}.json").read_text())["parts"])
            jobs += [(g, i) for i in range(n)]
        for r in crops.starmap(jobs):
            print(r)
    print(json.dumps(globals()["train"].remote(jersey, train.split(","), [g for g in test.split(",") if g], epochs), indent=1))
