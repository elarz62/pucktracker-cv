"""Update button for the coaching page: relearn colors, rebuild dots, rerun the finders, merge with graded moments.

Deploy: modal deploy coach/coach_app.py. The games app spawns update(game_id) and the page polls coach/update.json.
Per game settings live at /data/games/<id>/coach/config.json: {"ours": "b", "breaks": [s, s], "p1_sign": 1}."""
import json, pathlib, sys, time
import modal

app = modal.App("pucktracker-coach")
vol = modal.Volume.from_name("pucktracker-videos")
DATA = pathlib.Path("/data")
image = (modal.Image.debian_slim(python_version="3.11").apt_install("fonts-dejavu-core")
         .pip_install("numpy==2.1.3", "pandas==2.2.3", "matplotlib==3.9.2", "pillow==11.0.0")
         .add_local_file(pathlib.Path(__file__).parent / "finders.py", "/root/finders.py"))

KINDS = ("bunch", "net", "width", "high", "sneak", "mark", "weak")   # the rush finders (gap, backcheck) stay off: not trustworthy yet
GOOD = ("g_net", "g_width", "g_high", "g_space", "g_mark", "g_weak")   # good plays (Eric 2026-12-09)
# The players at their blue line are our D, not forwards (Eric 2026-12-11), so the blue-line finders are named for the D.
NOTE = ("Found by pattern finders on the dots, with template text; not yet checked on video. Periods and our net come from "
        "where our goalie stands. Possession is not known (no puck tracking).")
LABEL = {"bunch": "Bunching", "net": "Net front", "width": "Width", "high": "Nobody at the points", "sneak": "Behind our D", "mark": "Man, you, net", "g_mark": "Man, you, net covered",
         "weak": "Weak side collapsed", "g_weak": "Weak side holds the middle",
         "g_net": "Net front covered", "g_width": "Three lanes", "g_high": "D holds the line", "g_space": "Good spacing"}
OLD_LABEL = {"Nobody high": "high", "High forward": "g_high"}
NEW_MAX = 6
GOOD_MAX = 6
GOOD_PER_KIND = 2
SPACING = 20.0   # seconds between moments


def zone(a):
    return "Our zone" if a < -25 else ("Their zone" if a > 25 else "Neutral zone")


def text(kind, e, period):
    i, d = e["info"], max(1, round(e["dur"]))
    if kind == "bunch":
        return dict(title=f"{i['n']} of ours inside 15 ft",
                    saw=f"{zone(i['at'][0])}, period {period}. For about {d} seconds {i['n']} of our skaters stay within about 15 ft of each other, with their players close by.",
                    why="Only one or two players can win a puck battle. The rest in the pile can't take a pass, and the far side is left open.",
                    cue="Two on the puck at most. Everyone else gets open or gets back.")
    if kind == "net":
        return dict(title="Nobody of ours at our net front",
                    saw=f"Our zone, period {period}. For about {d} seconds their players are deep in our zone and none of ours is in the slot. Our closest skater is about {i['nearest_to_slot_ft']} ft from it.",
                    why="Players at our net are there for rebounds and tips. If no one ties up their sticks, any shot becomes a second chance.",
                    cue="Low defenseman owns the net front: find a stick, then the puck.")
    if kind == "width":
        return dict(title=f"{i['n']} of ours skating up one lane",
                    saw=f"{zone(i.get('at', 0))}, period {period}. {i['n']} of our players move up ice inside a {i['lane_ft']} ft wide lane for about {d} seconds.",
                    why="Attacking in one lane lets one defender cover everyone. Width stretches their defense and opens the middle.",
                    cue="Fill three lanes: wide, middle, wide.")
    if kind == "g_net":
        return dict(title="Net front covered",
                    saw=f"Our zone, period {period}. For about {d} seconds {i['their_deep']} of their players are deep in our zone and one of ours holds the slot.",
                    why="A player at the net front takes away rebounds, tips and screens, so their shots stay one-and-done.",
                    cue="Keep it up: low defenseman owns the net front, stick on stick.")
    if kind == "g_width":
        return dict(title="Three lanes on the rush",
                    saw=f"{zone(i.get('at', 0))}, period {period}. {i['n']} of our players move up ice spread about {i['lane_ft']} ft across for about {d} seconds.",
                    why="Spreading wide, middle, wide makes one defender pick a lane, which opens a pass or the middle.",
                    cue="This is it: wide, middle, wide every rush.")
    if kind == "g_high":
        return dict(title="Defense holds the blue line",
                    saw=f"Their zone, period {period}. For about {d} seconds our forwards work deep while our defense holds the line, about {i['high_ft_in']} ft inside their blue line.",
                    why="D at the points keep the puck in the zone, give the forwards an outlet, and are first back if they clear it.",
                    cue="Keep doing this: D walk the line, forwards work low.")
    if kind == "sneak":
        return dict(title="Backcheck: one of theirs got behind us",
                    saw=f"Period {period}. While we attack, one of their players slips out of their zone and gets about {i['behind_ft']} ft behind our last skater for about {d} seconds.",
                    why="A player behind all of us is one pass from a breakaway. Whoever is closest has to skate back and pick him up.",
                    cue="Backcheck: skate back hard and find the open player, not the puck. Get between him and our net.")
    if kind == "mark":
        far = f"our closest player on his net side is about {i['open_ft']} ft away" if i.get("open_ft") else "none of ours is between him and our net"
        return dict(title="Man, you, net: open player in our slot",
                    saw=f"Our zone, period {period}. For about {d} seconds one of their players stands in our slot and {far}.",
                    why="A player alone in front of our net gets a free shot or a rebound. Most goals at this age come from right there.",
                    cue="Man, you, net: find a player in front of our net and stay between him and the net, stick on his stick.")
    if kind == "weak":
        far = f"our closest player is about {i['open_ft']} ft from him" if i.get("open_ft") else "none of ours is near him"
        return dict(title="Weak side collapsed: everyone went to the puck",
                    saw=f"Our zone, period {period}. For about {d} seconds the puck is on one side and all of our players are over there with it. One of their players sits alone on the far side near our net, and {far}.",
                    why="When everyone goes to the puck, one pass across the ice gives them an open shot. The far side is where goals come from.",
                    cue="Strong side helps the puck. Weak side stays home: middle of the ice, between their far-side player and our net.")
    if kind == "g_weak":
        return dict(title="Weak side holds the middle",
                    saw=f"Our zone, period {period}. For about {d} seconds the puck is on one side and one of ours stays on the far half of the slot, near their weak-side player.",
                    why="Staying home on the weak side takes away the cross-ice pass and the back-door shot.",
                    cue="That's the job: weak side stays in the middle and watches the far side.")
    if kind == "g_mark":
        return dict(title="Man, you, net: slot covered",
                    saw=f"Our zone, period {period}. For about {d} seconds every one of their players in our slot has one of ours right beside him, on the net side.",
                    why="With their players tied up in front, shots come from far out and the goalie sees them.",
                    cue="Keep it up: man, you, net.")
    if kind == "g_space":
        return dict(title=f"{i['n']} of ours spread out in their zone",
                    saw=f"Their zone, period {period}. For about {d} seconds {i['n']} of our skaters are in their zone and no two are closer than about {i['closest_ft']} ft.",
                    why="Spread out, every player is a passing option and one defender can't cover two of ours.",
                    cue="Good spacing: find open ice, don't chase the puck.")
    return dict(title="Nobody at the points",
                saw=f"Their zone, period {period}. For about {d} seconds none of our skaters is between their blue line and the top of the circles, so both D are down low.",
                why="With both D below the circles, a cleared puck or one pass turns into an odd-man rush the other way.",
                cue="One D pinches at a time. The other holds the line, and a forward covers the point if both go.")


def snapshot(path, minute, t, kind, e, g):
    from PIL import Image, ImageDraw, ImageFont
    S = 5
    W, H = 200 * S + 40, 85 * S + 40
    P = lambda x, y: (20 + (x + 100) * S, 20 + (42.5 - y) * S)
    F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    im = Image.new("RGB", (W, H), (238, 243, 247))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([P(-100, 42.5), P(100, -42.5)], radius=28 * S, outline=(150, 160, 170), width=3, fill=(246, 249, 252))
    for x, c, w in ((0, (214, 40, 40), 4), (25, (31, 95, 214), 4), (-25, (31, 95, 214), 4), (89, (214, 40, 40), 2), (-89, (214, 40, 40), 2)):
        d.line([P(x, 40), P(x, -40)], fill=c, width=w)
    for cx in (-69, 69):
        for cy in (-22, 22):
            d.ellipse([P(cx - 15, cy + 15), P(cx + 15, cy - 15)], outline=(214, 40, 40), width=2)
    d.ellipse([P(-15, 15), P(15, -15)], outline=(31, 95, 214), width=2)
    gx = 89 * g
    d.text((P(gx, 0)[0] - (70 if g > 0 else -10), P(0, -42.5)[1] + 4), "OUR NET", fill=(31, 95, 214), font=F)
    d.rectangle([P(gx - (4 if g > 0 else 0), 3), P(gx + (0 if g > 0 else 4), -3)], fill=(31, 95, 214))
    hl = (31, 157, 85) if kind.startswith("g_") else (242, 183, 5)
    if kind in ("bunch", "sneak", "mark", "weak"):
        a, y = e["info"]["at"]
        x = -a * g
        d.ellipse([P(x - 15, y + 15), P(x + 15, y - 15)], outline=hl, width=5)
    elif kind in ("net", "g_net", "g_mark", "g_weak"):
        x0, x1 = sorted([60 * g, 89 * g])
        d.rectangle([P(x0, 12), P(x1, -12)], outline=hl, width=5)
    elif kind in ("high", "g_high"):
        x0, x1 = sorted([-20 * g, -48 * g])
        d.rectangle([P(x0, 40), P(x1, -40)], outline=hl, width=5)
    fr = min(minute["frames"], key=lambda f: abs(f[0] - t))
    for p in fr[1]:
        if p[4]:
            continue
        x, y = P(p[1], p[2])
        col = {"w": (255, 255, 255), "b": (47, 111, 224), "r": (31, 157, 85)}.get(p[3], (150, 150, 150))
        d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=col, outline=(23, 32, 42), width=2)
    im.save(path)


def auto_config(rd, ours):
    """Periods and our net from where the goalies stand (no hand setup needed for a new game).
    Goalie dots inside their goalie spans at |x| >= 60 vote for the side of our net (our color at our net,
    theirs at the other); the two breaks are the split that best fits "our net on one side, then the
    other, then back", each moved to the middle of the goalie-free gap around it (the intermission)."""
    import numpy as np
    meta = json.loads((rd / "meta.json").read_text())
    spans = meta.get("goalie_spans", {})
    T, S = [], []
    for f in rd.glob("[0-9]*.json"):
        for fr in json.loads(f.read_text())["frames"]:
            t = fr[0]
            for p in fr[1]:
                sp = spans.get(str(p[0]))
                if not sp or abs(p[1]) < 60 or p[3] not in "wb" or not any(a <= t <= b for a, b, _ in sp):
                    continue
                T.append(t)
                S.append(np.sign(p[1]) * (1 if p[3] == ours else -1))
    if len(T) < 200:
        raise ValueError("too few goalie sightings to find the periods")
    o = np.argsort(T)
    T, S = np.array(T)[o], np.array(S)[o]
    c = np.r_[0, np.cumsum(S)]
    grid = np.arange(300, meta["duration"] - 300, 10)
    idx = np.searchsorted(T, grid)
    best = None
    for i in range(len(grid)):
        for j in range(i + 60, len(grid)):
            v = c[idx[i]] - (c[idx[j]] - c[idx[i]]) + (c[-1] - c[idx[j]])
            for s in (1, -1):
                if best is None or s * v > best[0]:
                    best = (s * v, grid[i], grid[j], s)
    sc, b1, b2, s = best

    def mid_gap(b):
        w = T[(T > b - 150) & (T < b + 150)]
        if len(w) < 2:
            return int(b)
        k = int(np.argmax(np.diff(w)))
        return int(round((w[k] + w[k + 1]) / 2))
    return {"ours": ours, "breaks": [mid_gap(b1), mid_gap(b2)], "p1_sign": int(s),
            "source": f"auto from goalie positions, {round((sc / len(S) + 1) / 2 * 100)}% of goalie sightings agree"}


@app.function(image=image, volumes={str(DATA): vol}, cpu=2, memory=8192, timeout=30 * 60)
def update(game_id: str, relearn: bool = True) -> dict:
    sys.path.insert(0, "/root")
    import numpy as np
    from finders import load_rows, find, sureness, goal_sign_fn, period_of
    cd = DATA / "games" / game_id / "coach"
    rd = DATA / "games" / game_id / "rink"
    st = lambda **k: ((cd / "update.json").write_text(json.dumps({"at": time.time(), **k})), vol.commit())
    try:
        vol.reload()
        cd.mkdir(parents=True, exist_ok=True)
        if not (cd / "config.json").exists():   # new game: set itself up from the goalies (Eric 2026-12-21)
            st(state="running", step="Finding periods and our net from the goalies")
            g = json.loads((DATA / "games" / game_id / "game.json").read_text())
            ours = "b" if str(g.get("team_color", "white")).startswith("b") else "w"
            (cd / "config.json").write_text(json.dumps(auto_config(rd, ours)))
        if not (cd / "moments.json").exists():
            (cd / "moments.json").write_text(json.dumps({"game": game_id, "note": NOTE, "moments": [], "updated": time.time()}))
        cfg = json.loads((cd / "config.json").read_text())
        cfg["near_y"] = json.loads((rd / "meta.json").read_text()).get("near_y") if (rd / "meta.json").exists() else None
        if relearn:
            st(state="running", step="Relearning colors and rebuilding dots")
            modal.Function.from_name("pucktracker-rink", "build").remote(game_id, only_produce=True)
            vol.reload()
        st(state="running", step="Looking for moments")
        files = sorted(rd.glob("[0-9]*.json"), key=lambda p: int(p.stem))
        minutes = {int(p.stem): json.loads(p.read_text()) for p in files}
        df, cams = load_rows(minutes.values())
        team = df.groupby("dot").team.agg(lambda s: s.mode()[0]).to_dict()
        rj = lambda n, dflt: json.loads((rd / n).read_text()) if (rd / n).exists() else dflt
        conf = sureness(rj("dots.json", {}), rj("torso.json", {}), rj("team_fix.json", {}), team)
        eps, ev = find(df, cams, conf, cfg, cfg.get("ours", "b"))
        for g in ev["goals"]:
            g["period"] = period_of(g["t"], cfg)
        (cd / "events.json").write_text(json.dumps(ev))
        sign = goal_sign_fn(cfg)

        M = json.loads((cd / "moments.json").read_text())
        grades = json.loads((cd / "grades.json").read_text()) if (cd / "grades.json").exists() else {}
        (cd / "moments_before_update.json").write_text(json.dumps(M))
        inv = {**OLD_LABEL, **{v: k for k, v in LABEL.items()}}

        def found(m):
            k = inv.get(m["kind"])
            return any(e["t0"] < m["end"] and e["t1"] > m["start"] for e in eps.get(k, []))
        keep, dropped = [], 0
        for m in M["moments"]:
            m["still_found"] = found(m)
            if m["kind"] == LABEL["sneak"] and m.get("auto"):   # backcheck wording (Eric 2026-12-11, 10U basics)
                new = text("sneak", {"info": {"behind_ft": 0}, "dur": 1}, m["period"])
                m.update(title=new["title"], why=new["why"], cue=new["cue"])
            if m["kind"] in OLD_LABEL:   # renamed kinds: new name and words, old saw kept when no episode matches
                k = OLD_LABEL[m["kind"]]
                m["kind"] = LABEL[k]
                hit = [e for e in eps.get(k, []) if e["t0"] < m["end"] and e["t1"] > m["start"]]
                new = text(k, hit[0] if hit else {"info": {"high_ft_in": 0}, "dur": 1}, m["period"])
                m.update(title=new["title"], why=new["why"], cue=new["cue"],
                         saw=new["saw"] if hit else m["saw"].replace("while one stays high", "while our defense holds the line"))
            if str(m["id"]) in grades or m["still_found"]:
                keep.append(m)
            else:
                dropped += 1
        rank = lambda z: -z[1]["sev"] * z[1]["dur"]
        cands = sorted(((k, e) for k in KINDS for e in eps.get(k, [])), key=rank)
        top_new = [c for k in ("sneak", "mark", "weak") for c in [c for c in cands if c[0] == k][:2]]   # new kinds: make sure Eric sees a couple
        cands = top_new + [c for c in cands if c not in top_new]
        # good plays: the best few of each kind, so one common kind (a forward high) can't fill the list
        good = []
        for k in GOOD:
            good += sorted(((k, e) for e in eps.get(k, [])), key=rank)[:GOOD_PER_KIND * 2]
        good.sort(key=rank)
        nid = max([m["id"] for m in M["moments"]] + [-1]) + 1
        added = []
        n_bad = n_good = 0
        per_kind = {}
        for k, e in cands + good:
            is_good = k in GOOD
            if (n_good if is_good else n_bad) >= (GOOD_MAX if is_good else NEW_MAX):
                continue
            if is_good and per_kind.get(k, 0) >= GOOD_PER_KIND:
                continue
            t = round((e["t0"] + e["t1"]) / 2, 1)
            near = [m for m in keep + added if abs(t - m["t"]) < SPACING]
            if k in ("sneak", "mark", "weak"):   # they show a different player than the moment next to it, so only the same kind blocks it
                near = [m for m in near if m["kind"] == LABEL[k]]
            if near:
                continue
            per = period_of(t, cfg)
            m = dict(id=nid, kind=LABEL[k], t=t, start=round(e["t0"] - 4, 1), end=round(e["t1"] + 3, 1), period=per,
                     img=f"{nid}.png", auto=True, still_found=True, good=is_good, **text(k, e, per))
            if is_good:
                n_good += 1
                per_kind[k] = per_kind.get(k, 0) + 1
            else:
                n_bad += 1
            snapshot(cd / f"{nid}.png", minutes[int(t // 60)], t, k, e, float(sign(np.array([t]))[0]))
            added.append(m)
            nid += 1
        M["moments"] = sorted(keep + added, key=lambda m: m["t"])
        M["updated"] = time.time()
        (cd / "moments.json").write_text(json.dumps(M, indent=1))
        res = dict(added=len(added), good_added=n_good, dropped=dropped, kept=len(keep), faceoffs=len(ev["faceoffs"]), goals=len(ev["goals"]), line_changes=len(ev["changes"]),
                   no_longer_found=[m["id"] for m in keep if not m["still_found"]])
        st(state="done", **res)
        return res
    except Exception as ex:   # the page shows this
        st(state="error", error=f"{type(ex).__name__}: {ex}"[:300])
        raise
