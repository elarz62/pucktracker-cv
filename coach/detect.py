"""Coaching-moment finders for one game. Input: rink minute files (dots in standard rink feet).
Coordinates are turned so we always attack toward +a: our net at a=-89, theirs at a=+89."""
import json, glob, sys, numpy as np, pandas as pd
from matplotlib.path import Path

RD = sys.argv[1] if len(sys.argv) > 1 else '../c29/rink'
OURS, THEM = 'b', 'w'
STEP = 0.25   # analysis sample, seconds


def our_goal_sign(t):   # Nov 29: our net at +x in periods 1 and 3, at -x in period 2
    return np.where((t < 1020) | (t >= 2220), 1.0, -1.0)


rows, cams = [], []
for f in glob.glob(RD + '/[0-9]*.json'):
    D = json.load(open(f))
    for fr in D['frames']:
        for p in fr[1]:
            rows.append((fr[0], p[0], p[1], p[2], p[3], p[4]))
    for t, fp, g in zip(D['cam_t'], D['foot'], D['good']):
        cams.append((t, fp, g))
cams.sort(key=lambda c: c[0])
cam_t = np.array([c[0] for c in cams])
df = pd.DataFrame(rows, columns=['t', 'dot', 'x', 'y', 'team', 'held'])
df = df[df.team.isin([OURS, THEM])]
# team sureness per dot (model probability for its color, 1.0 when hand fixed); see conf.json
CONF = json.load(open('conf.json'))
df['c'] = df['dot'].astype(str).map(CONF).fillna(0.5)
SURE = 0.75
df['a'] = -df.x * our_goal_sign(df.t.values)
df['q'] = np.round(df.t / STEP).astype(int)
df = df.sort_values(['dot', 't']).drop_duplicates(['dot', 'q'])
# velocity per dot (ft/s, a-direction and speed), smoothed over ~0.5 s
df['va'] = df.groupby('dot').a.diff() / df.groupby('dot').t.diff()
df['vy'] = df.groupby('dot').y.diff() / df.groupby('dot').t.diff()
df[['va', 'vy']] = df.groupby('dot')[['va', 'vy']].transform(lambda s: s.rolling(3, min_periods=1, center=True).mean())
df['sp'] = np.hypot(df.va, df.vy)
# goalies: drop dots sitting in either crease, and whole dots that live there (a goalie roams a few
# feet out of the crease and would otherwise count as a skater, Eric 2026-12-03)
med = df.groupby('dot')[['x', 'y']].median()
goalie_dots = set(med[(med.x.abs() > 78) & (med.y.abs() < 10)].index)
df = df[~((df.a.abs() > 80) & (df.y.abs() < 8)) & ~df['dot'].isin(goalie_dots)]
# and per frame, each team's player closest to its own net (within 18 ft of the goal mouth) is its goalie:
# goalies come out to play the puck and depth near the end boards is the least accurate part of the map
own = np.where(df.team == OURS, -89.0, 89.0)
df['dnet'] = np.hypot(df.a - own, df.y)
cl = df[df.dnet < 18].sort_values('dnet').drop_duplicates(['q', 'team']).index
df = df.drop(cl)

# stoppages (Eric 2026-12-03: line changes during a stoppage read as breakouts and zone entries).
# A faceoff is 7+ skaters standing within 25 ft of a faceoff spot for 2 s. A moment is a stoppage when it
# overlaps a faceoff, or when the next faceoff comes within 20 s with no fast skating in between, unless a
# faceoff just ended (within 15 s before it): then the puck was just dropped and play is live.
SPOTS = [(0, 0)] + [(sx * 20, sy * 22) for sx in (-1, 1) for sy in (-1, 1)] + [(sx * 69, sy * 22) for sx in (-1, 1) for sy in (-1, 1)]
ser = []
for q, F in df[df.held == 0].groupby('q'):
    P = F[['x', 'y']].values
    sp = F.sp.values
    fo = max(int(((np.hypot(P[:, 0] - sx, P[:, 1] - sy) < 25) & (sp < 3)).sum()) for sx, sy in SPOTS)
    ser.append((q * STEP, fo, np.nanmedian(sp) if len(sp) else 0, np.nanpercentile(sp, 90) if np.isfinite(sp).any() else 0))
ser = pd.DataFrame(ser, columns=['t', 'fo', 'med', 'p90']).set_index('t')
r2 = ser.rolling(8, min_periods=4)   # 2 s windows
is_fo = ((r2.fo.min() >= 7) & (r2.med.mean() < 3)).values
P90 = r2.p90.mean()
ts = ser.index.values
FACEOFFS = []
fo_t = ts[is_fo]
i = 0
while i < len(fo_t):
    j = i
    while j + 1 < len(fo_t) and fo_t[j + 1] - fo_t[j] < 3:
        j += 1
    FACEOFFS.append((round(float(fo_t[i]) - 2, 2), round(float(fo_t[j]) + 0.5, 2)))
    i = j + 1
json.dump(FACEOFFS, open('faceoffs.json', 'w'))


def stopped(t0, t1):
    if any(a < t1 and b > t0 for a, b in FACEOFFS):
        return True
    prev = [b for a, b in FACEOFFS if b <= t0]
    if prev and t0 - prev[-1] < 15:
        return False
    nxt = [a for a, b in FACEOFFS if a >= t1]
    if not nxt or nxt[0] - t1 > 20:
        return False
    between = P90[(P90.index >= t1) & (P90.index <= nxt[0])]
    return not (between >= 14).any()


def visible(t, pts):
    """True when the camera saw every rink point in pts (a, y) at time t."""
    i = int(np.clip(np.searchsorted(cam_t, t), 0, len(cam_t) - 1))
    fp, good = cams[i][1], cams[i][2]
    if not good or len(fp) < 3:
        return False
    g = our_goal_sign(np.array([t]))[0]
    poly = Path(np.array(fp))
    return bool(np.all(poly.contains_points(np.array([[-a * g, y] for a, y in pts]))))


frames = {q: g for q, g in df.groupby('q')}
qs = sorted(frames)
hits = {k: [] for k in ('bunch', 'high', 'gap', 'net', 'backcheck', 'width')}

for q in qs:
    F = frames[q]
    t = q * STEP
    # presence checks use only players whose color is sure; absence checks treat an unsure dot as
    # possibly ours, so a wrong color can't invent a missing defender
    us, th = F[(F.team == OURS) & (F.c >= SURE)], F[(F.team == THEM) & (F.c >= SURE)]
    maybe_us = F[(F.team == OURS) | (F.c < SURE)]
    if len(us) < 3 or np.nanmedian(F.sp) < 4:   # skip stoppages and faceoff lineups
        continue
    allp = F
    ca = allp.a.mean()
    # 1 bunching: 4+ of ours within 15 ft of their centroid, moving (not a faceoff lineup)
    if len(us) >= 4:
        P = us[['a', 'y']].values
        best = None
        for i in range(len(P)):
            d = np.hypot(*(P - P[i]).T)
            grp = np.argsort(d)[:4]
            c = P[grp].mean(0)
            r = np.hypot(*(P[grp] - c).T).max()
            if r <= 15 and (best is None or r < best[0]):
                best = (r, grp, c)
        if best and len(th) and np.hypot(th.a - best[2][0], th.y - best[2][1]).min() < 25 and np.nanmedian(us.sp.values[best[1]]) >= 6:
            hits['bunch'].append((t, float(15 - best[0]), {'n': int(sum(np.hypot(*(P - best[2]).T) <= 15)), 'at': [round(best[2][0]), round(best[2][1])]}))
    # 2 nobody high: play deep in their zone, none of ours between their blue line and the top of the circles
    if (us.a > 25).sum() >= 3 and ca > 45 and visible(t, [(32, -15), (32, 15)]):
        if not ((maybe_us.a > 20) & (maybe_us.a < 48)).any():
            hits['high'].append((t, float(us.a.min() - 25), {'highest_ft_in': round(float(us.a.min() - 25))}))
    # 3 gap on the rush: an opponent skating at our net crosses our blue line
    for _, r in th.iterrows():
        if -28 < r.a < -22 and r.va < -8:
            gs = maybe_us[maybe_us.a < r.a]
            if not visible(t, [(r.a - 30, r.y), (r.a, 0)]):
                continue
            gap = float(np.hypot(gs.a - r.a, gs.y - r.y).min()) if len(gs) else 99.0
            if gap > 20:
                hits['gap'].append((t, gap, {'gap_ft': round(gap) if gap < 99 else None, 'goal_side': int(len(gs))}))
    # 4 net front empty: play in our zone, nobody of ours in the slot
    if (th.a < -50).sum() >= 2 and visible(t, [(-80, -10), (-80, 10), (-62, 0)]):
        slot = maybe_us[(maybe_us.a < -60) & (maybe_us.y.abs() < 12)]
        if len(slot) == 0:
            near = float(np.hypot(us.a + 72, us.y).min())
            hits['net'].append((t, near, {'nearest_to_slot_ft': round(near)}))
    # 5 backcheck: 2+ opponents rushing our way in the neutral zone or our zone, outnumbering ours goal-side
    rush = th[(th.va < -10) & (th.a < 15) & (th.a > -60)]
    if len(rush) >= 2:
        lead = rush.a.min()
        back = maybe_us[maybe_us.a < lead]
        if len(back) < len(rush) and visible(t, [(lead - 25, 0), (lead, 0)]):
            hits['backcheck'].append((t, float(len(rush) - len(back)), {'attackers': int(len(rush)), 'defenders_back': int(len(back))}))
    # 6 width: 3+ of ours skating up ice in the neutral or their zone, all inside a 20 ft lane
    fw = us[(us.va > 5) & (us.a > -10)]
    if len(fw) >= 3:
        spread = float(fw.y.max() - fw.y.min())
        if spread < 20 and visible(t, [(fw.a.mean(), -30), (fw.a.mean(), 30)]):
            hits['width'].append((t, 20 - spread, {'lane_ft': round(spread), 'n': int(len(fw))}))


def episodes(h, min_s, gap_s=1.0):
    """Join hit samples into episodes lasting >= min_s; score = mean severity x duration."""
    out, cur = [], []
    for t, s, info in sorted(h, key=lambda z: z[0]):
        if cur and t - cur[-1][0] > gap_s:
            out.append(cur); cur = []
        cur.append((t, s, info))
    if cur:
        out.append(cur)
    eps = []
    for e in out:
        d = e[-1][0] - e[0][0] + STEP
        if d >= min_s and not stopped(e[0][0], e[-1][0] + STEP):
            mid = e[len(e) // 2]
            eps.append({'t0': round(e[0][0], 2), 't1': round(e[-1][0] + STEP, 2), 'dur': round(d, 1),
                        'sev': round(float(np.mean([z[1] for z in e])), 1), 'info': mid[2]})
    return eps


MIN = {'bunch': 3, 'high': 4, 'gap': 0.25, 'net': 3, 'backcheck': 1.5, 'width': 3}
res = {k: episodes(v, MIN[k]) for k, v in hits.items()}
json.dump(res, open('episodes.json', 'w'))
for k, v in res.items():
    print(k, len(v), 'episodes;', 'total', round(sum(e['dur'] for e in v)), 's')
