"""Coaching-moment finders for one game, shared by detect.py (local) and coach_app.py (Update button).

Input: the rink minute files (dots in standard rink feet). Coordinates are turned so we always attack toward +a:
our net at a=-89, theirs at a=+89. See README.md for how each finder and the stoppage rule were tuned."""
import numpy as np
import pandas as pd
from matplotlib.path import Path

STEP = 0.25   # analysis sample, seconds
SURE = 0.75
MIN = {'bunch': 3, 'high': 4, 'gap': 0.25, 'net': 3, 'backcheck': 1.5, 'width': 3,
       # good plays (Eric 2026-12-09): the mirror images, held longer so only clear examples count
       'g_net': 3, 'g_width': 2, 'g_high': 5, 'g_space': 4,
       # one of theirs slips out of their zone behind our defense (Eric 2026-12-11)
       'sneak': 1.5,
       # man-you-net (Eric 2026-12-11, 10U basics): one of theirs in front of our net with none of ours goal side of him
       'mark': 1.5, 'g_mark': 2,
       # strong side / weak side (Eric 2026-12-11, 10U foundation)
       'weak': 1.5, 'g_weak': 2}
MARK_FT = 12   # a defender this close and closer to our net counts as marking him
SNEAK_BEHIND = 8    # ft behind our last skater
SNEAK_FROM = 8      # s: the player must have been in their own zone this recently
SPOTS = [(0, 0)] + [(sx * 20, sy * 22) for sx in (-1, 1) for sy in (-1, 1)] + [(sx * 69, sy * 22) for sx in (-1, 1) for sy in (-1, 1)]


def goal_sign_fn(cfg):
    """cfg: {"breaks": [end of P1, end of P2] in video seconds, "p1_sign": +1 when our net is at +x in period 1}."""
    b1, b2 = cfg["breaks"]
    s = float(cfg.get("p1_sign", 1))
    return lambda t: np.where((t < b1) | (t >= b2), s, -s)


def period_of(t, cfg):
    b1, b2 = cfg["breaks"]
    return 1 if t < b1 else (2 if t < b2 else 3)


def sureness(dots, torso, fixes, team_of_dot):
    """Team sureness per dot: 1.0 when hand fixed or the chest brightness agrees with its color, else 0.3."""
    conf = {}
    for k, tr in dots.items():
        t = team_of_dot.get(int(k))
        if t is None:
            continue
        if any(x in fixes for x in tr):
            conf[k] = 1.0
            continue
        vs = [torso[x] for x in tr if torso.get(x) is not None]
        if not vs:
            conf[k] = 0.5
            continue
        v = float(np.median(vs))
        conf[k] = 1.0 if (t == 'b' and v < 85) or (t == 'w' and v > 120) else 0.3
    return conf


def load_rows(minutes):
    """minutes: iterable of parsed minute json dicts. Returns (dot rows DataFrame, camera list)."""
    rows, cams = [], []
    for D in minutes:
        for fr in D['frames']:
            for p in fr[1]:
                rows.append((fr[0], p[0], p[1], p[2], p[3], p[4]))
        for t, fp, g in zip(D['cam_t'], D['foot'], D['good']):
            cams.append((t, fp, g))
    cams.sort(key=lambda c: c[0])
    return pd.DataFrame(rows, columns=['t', 'dot', 'x', 'y', 'team', 'held']), cams


def _segments(times, join_s, min_s):
    segs = []
    for x in times:
        if segs and x - segs[-1][1] <= join_s:
            segs[-1][1] = x
        else:
            segs.append([x, x])
    return [(float(a), float(b)) for a, b in segs if b - a >= min_s]


def game_events(df, cfg):
    """Faceoffs, goals and line changes from the dots (Eric 2026-12-11).

    Faceoff: 6+ players within 30 ft of a faceoff spot, nearly still, and the two teams on opposite sides of the
    spot along the rink (the onside rule), held for 1 s+ (3 s smoothing). Center-ice faceoffs only happen at period
    starts and after goals, so a center faceoff that isn't the first one after a period break is a likely goal.
    Line change: a team's dots ending and starting at its bench door (2+ of each inside 10 s); the bench is found
    per game as the 30 ft stretch of near boards where that team's dots most often start.
    Returns dict(faceoffs=[(t0, t1, spot)], goals=[{t, scored_by}], changes=[(t0, t1, team)])."""
    D = df[df.team.isin(['w', 'b'])].copy()
    D['q'] = np.round(D.t / STEP).astype(int)
    D = D.sort_values(['dot', 't']).drop_duplicates(['dot', 'q'])
    dt = D.groupby('dot').t.diff()
    D['sp'] = np.hypot(D.groupby('dot').x.diff() / dt, D.groupby('dot').y.diff() / dt)
    D['sp'] = D.groupby('dot').sp.transform(lambda z: z.rolling(3, min_periods=1, center=True).mean())
    rows = []
    for q, F in D.groupby('q'):
        X, Y, T, V = F.x.values, F.y.values, F.team.values, F.sp.values
        best = (0, 0.0, np.nan, -1)
        for k, (sx, sy) in enumerate(SPOTS):
            c = np.hypot(X - sx, Y - sy) < 30
            w, b = X[c & (T == 'w')] - sx, X[c & (T == 'b')] - sx
            if c.sum() < 6 or len(w) < 2 or len(b) < 2:
                continue
            split = max(((w < 2).mean() + (b > -2).mean()) / 2, ((w > -2).mean() + (b < 2).mean()) / 2)
            if (c.sum(), split) > best[:2]:
                best = (int(c.sum()), float(split), float(np.nanmedian(V[c])), k)
        rows.append((q * STEP,) + best)
    S = pd.DataFrame(rows, columns=['t', 'n', 'split', 'sp', 'spot']).set_index('t')
    r = S.rolling(12, min_periods=6, center=True)
    ok = (r.n.median() >= 6) & (r.split.mean() >= 0.85) & (r.sp.mean() < 3.5)
    faceoffs = []
    for a, b in _segments(S.index[ok.values], 3, 1):
        spot = int(S.loc[a:b].spot.mode()[0])
        faceoffs.append((round(a - 2, 2), round(b + 0.5, 2), spot))
    # goals: center faceoffs minus the first after the game start and each period break
    b1, b2 = cfg['breaks']
    centers = [f for f in faceoffs if f[2] == 0]
    merged = []
    for f in centers:
        if merged and f[0] - merged[-1][1] < 15:
            merged[-1] = (merged[-1][0], f[1], 0)
        else:
            merged.append(f)
    starts = set()
    for brk in (0, b1, b2):
        after = [f for f in merged if f[1] > brk]
        if after:
            starts.add(after[0])
    sign = goal_sign_fn(cfg)
    goals = []
    for f in merged:
        if f in starts:
            continue
        W = D[(D.t > f[0] - 40) & (D.t < f[0] - 10)]   # where play was before the stoppage
        side = None
        if len(W) and abs(W.x.mean()) >= 25:
            ours_net = float(sign(np.array([f[0]]))[0]) * 89
            side = 'them' if np.sign(W.x.mean()) == np.sign(ours_net) else 'us'
        goals.append({'t': round(f[0], 1), 'scored_by': side})
    # line changes at each team's bench door
    g = D.groupby('dot')
    life = g.agg(t0=('t', 'min'), t1=('t', 'max'), team=('team', lambda z: z.mode()[0]))
    life = life.join(D.loc[g.t.idxmin(), ['dot', 'x', 'y']].set_index('dot').add_prefix('s'))
    life = life.join(D.loc[g.t.idxmax(), ['dot', 'x', 'y']].set_index('dot').add_prefix('e'))
    life = life[life.t1 - life.t0 > 2]
    near = float(cfg.get('near_y') or -40) + 10
    changes = []
    for team in ('w', 'b'):
        L = life[life.team == team]
        sx = L[L.sy < near].sx.values
        if len(sx) < 10:
            continue
        lo = max(range(-90, 61, 5), key=lambda a: int(((sx >= a) & (sx < a + 30)).sum()))
        door = lambda x: (x >= lo) & (x < lo + 30)
        births = np.sort(L[(L.sy < near) & door(L.sx)].t0.values)
        deaths = np.sort(L[(L.ey < near) & door(L.ex)].t1.values)
        hit = [t for t in np.arange(0, float(D.t.max()), 1.0)
               if ((births >= t) & (births < t + 10)).sum() >= 2 and ((deaths >= t - 5) & (deaths < t + 10)).sum() >= 2]
        changes += [(round(a - 5, 1), round(b + 15, 1), team) for a, b in _segments(hit, 10, 0)]
    return dict(faceoffs=faceoffs, goals=goals, changes=sorted(changes))


def find(df, cams, conf, cfg, ours='b'):
    """Returns (episodes per kind, game events from game_events)."""
    them = 'w' if ours == 'b' else 'b'
    ev = game_events(df, cfg)
    sign = goal_sign_fn(cfg)
    cam_t = np.array([c[0] for c in cams])
    df = df[df.team.isin([ours, them])].copy()
    df['c'] = df['dot'].astype(str).map(conf).fillna(0.5)
    df['a'] = -df.x * sign(df.t.values)
    df['q'] = np.round(df.t / STEP).astype(int)
    df = df.sort_values(['dot', 't']).drop_duplicates(['dot', 'q'])
    df['va'] = df.groupby('dot').a.diff() / df.groupby('dot').t.diff()
    df['vy'] = df.groupby('dot').y.diff() / df.groupby('dot').t.diff()
    df[['va', 'vy']] = df.groupby('dot')[['va', 'vy']].transform(lambda s: s.rolling(3, min_periods=1, center=True).mean())
    df['sp'] = np.hypot(df.va, df.vy)
    # goalies: crease rows, dots that live in a crease, and per frame each team's player closest to its own net
    med = df.groupby('dot')[['x', 'y']].median()
    goalie_dots = set(med[(med.x.abs() > 78) & (med.y.abs() < 10)].index)
    df = df[~((df.a.abs() > 80) & (df.y.abs() < 8)) & ~df['dot'].isin(goalie_dots)]
    own = np.where(df.team == ours, -89.0, 89.0)
    df['dnet'] = np.hypot(df.a - own, df.y)
    near_net = {q: G for q, G in df[df.team == ours].groupby('q')}   # before the drop below: man-you-net needs our D at the net
    df = df.drop(df[df.dnet < 18].sort_values('dnet').drop_duplicates(['q', 'team']).index)

    # stoppages: p90 speed tells whether play went on between an episode and the next faceoff
    ser = []
    for q, F in df[df.held == 0].groupby('q'):
        sp = F.sp.values
        ser.append((q * STEP, np.nanpercentile(sp, 90) if np.isfinite(sp).any() else 0))
    ser = pd.DataFrame(ser, columns=['t', 'p90']).set_index('t')
    P90 = ser.p90.rolling(8, min_periods=4).mean()
    faceoffs = [(a, b) for a, b, _ in ev['faceoffs']]
    changes = [(a, b) for a, b, _ in ev['changes']]                      # either team changing
    our_changes = [(a, b) for a, b, team in ev['changes'] if team == ours]   # for 'sneak': a fresh one of theirs behind our D still counts

    def stopped(t0, t1, kind=None):
        if any(a < t1 and b > t0 for a, b in faceoffs + (our_changes if kind == 'sneak' else changes)):
            return True
        nxt = [a for a, b in faceoffs if a >= t1]
        if not nxt or nxt[0] - t1 > 20:
            return False
        between = P90[(P90.index >= t1) & (P90.index <= nxt[0])]
        return not (between >= 15).any()

    def visible(t, pts):
        i = int(np.clip(np.searchsorted(cam_t, t), 0, len(cam_t) - 1))
        fp, good = cams[i][1], cams[i][2]
        if not good or len(fp) < 3:
            return False
        g = sign(np.array([t]))[0]
        return bool(np.all(Path(np.array(fp)).contains_points(np.array([[-a * g, y] for a, y in pts]))))

    hits = {k: [] for k in MIN}
    in_their_zone = {}   # their dot -> last time it was inside their own zone (a > 25)
    for q, F in df.groupby('q'):
        t = q * STEP
        for d in F[(F.team == them) & (F.a > 25)]['dot']:
            in_their_zone[d] = t
        us, th = F[(F.team == ours) & (F.c >= SURE)], F[(F.team == them) & (F.c >= SURE)]
        maybe_us = F[(F.team == ours) | (F.c < SURE)]
        if len(us) < 3 or np.nanmedian(F.sp) < 4:
            continue
        ca = F.a.mean()
        if len(us) >= 4:   # bunching
            P = us[['a', 'y']].values
            best = None
            for i in range(len(P)):
                grp = np.argsort(np.hypot(*(P - P[i]).T))[:4]
                c = P[grp].mean(0)
                r = np.hypot(*(P[grp] - c).T).max()
                if r <= 15 and (best is None or r < best[0]):
                    best = (r, grp, c)
            if best and len(th) and np.hypot(th.a - best[2][0], th.y - best[2][1]).min() < 25 and np.nanmedian(us.sp.values[best[1]]) >= 6:
                hits['bunch'].append((t, float(15 - best[0]), {'n': int(sum(np.hypot(*(P - best[2]).T) <= 15)), 'at': [round(best[2][0]), round(best[2][1])]}))
        if (us.a > 25).sum() >= 3 and ca > 45 and visible(t, [(32, -15), (32, 15)]):   # nobody high
            if not ((maybe_us.a > 20) & (maybe_us.a < 48)).any():
                hits['high'].append((t, float(us.a.min() - 25), {'highest_ft_in': round(float(us.a.min() - 25))}))
        for _, r in th.iterrows():   # gap on the rush
            if -28 < r.a < -22 and r.va < -8:
                gs = maybe_us[maybe_us.a < r.a]
                if not visible(t, [(r.a - 30, r.y), (r.a, 0)]):
                    continue
                gap = float(np.hypot(gs.a - r.a, gs.y - r.y).min()) if len(gs) else 99.0
                if gap > 20:
                    hits['gap'].append((t, gap, {'gap_ft': round(gap) if gap < 99 else None, 'goal_side': int(len(gs))}))
        if (th.a < -50).sum() >= 2 and visible(t, [(-80, -10), (-80, 10), (-62, 0)]):   # net front
            if len(maybe_us[(maybe_us.a < -60) & (maybe_us.y.abs() < 12)]) == 0:
                near = float(np.hypot(us.a + 72, us.y).min())
                hits['net'].append((t, near, {'nearest_to_slot_ft': round(near)}))
        rush = th[(th.va < -10) & (th.a < 15) & (th.a > -60)]   # backcheck
        if len(rush) >= 2:
            lead = rush.a.min()
            back = maybe_us[maybe_us.a < lead]
            if len(back) < len(rush) and visible(t, [(lead - 25, 0), (lead, 0)]):
                hits['backcheck'].append((t, float(len(rush) - len(back)), {'attackers': int(len(rush)), 'defenders_back': int(len(back))}))
        fw = us[(us.va > 5) & (us.a > -10)]   # width
        if len(fw) >= 3:
            spread = float(fw.y.max() - fw.y.min())
            if spread < 20 and visible(t, [(fw.a.mean(), -30), (fw.a.mean(), 30)]):
                hits['width'].append((t, 20 - spread, {'lane_ft': round(spread), 'n': int(len(fw)), 'at': round(float(fw.a.mean()))}))

        # behind our D: we're attacking, one of theirs (sure color) leaves their zone and gets past our last skater.
        # Our last skater counts unsure colors too, so a miscolored kid of ours can't make a fake one.
        if (maybe_us.a > 0).sum() >= 2:
            last = float(maybe_us.a.min())
            for _, r in th.iterrows():
                if r.a < min(20.0, last - SNEAK_BEHIND) and t - in_their_zone.get(r['dot'], -99) <= SNEAK_FROM \
                        and visible(t, [(r.a, r.y), ((r.a + last) / 2, 0), (last, -15), (last, 15)]):
                    hits['sneak'].append((t, float(last - r.a), {'behind_ft': round(last - r.a), 'at': [round(r.a), round(r.y)]}))
                    break

        # man-you-net: their sure-colored players in the slot in front of our net (-82 < a < -55, |y| < 20),
        # while we're defending with 3+ in our zone (otherwise it's a rush, which Behind our D covers)
        if (maybe_us.a < -25).sum() >= 3:
            hp = th[(th.a < -55) & (th.a > -82) & (th.y.abs() < 20)]   # the slot, not the goal line or behind the net
            if len(hp) and visible(t, [(-80, -15), (-80, 15), (-55, -20), (-55, 20)]):
                open_d, marked = [], 0
                for _, r in hp.iterrows():
                    dn = np.hypot(r.a + 89, r.y)
                    allus = pd.concat([maybe_us, near_net.get(q, maybe_us.iloc[:0])]).drop_duplicates('dot')
                    gs = allus[np.hypot(allus.a + 89, allus.y) < dn + 3]   # level with him counts
                    d = float(np.hypot(gs.a - r.a, gs.y - r.y).min()) if len(gs) else 99.0
                    if d > MARK_FT:
                        open_d.append((d, r))
                    else:
                        marked += 1
                if open_d:
                    d, r = max(open_d, key=lambda z: z[0])
                    hits['mark'].append((t, min(d, 30.0), {'open_ft': round(d) if d < 99 else None, 'n_open': len(open_d), 'at': [round(r.a), round(r.y)]}))
                elif marked >= 1:
                    hits['g_mark'].append((t, float(marked), {'marked': marked}))

        # strong side / weak side in our zone. The puck side is where the play is packed: the densest 20 ft group of
        # all skaters in our end (the camera tilt is too flat to say which side of the ice it aims at).
        P = F[F.a < -25][['a', 'y']].values
        if len(P) >= 5 and (maybe_us.a < -25).sum() >= 4:
            cnt = (np.hypot(*(P[:, None, :] - P[None, :, :]).transpose(2, 0, 1)) < 20).sum(1)
            ca_, cy = P[cnt == cnt.max()].mean(0)
            if ca_ < -40 and abs(cy) >= 10:
                sd = np.sign(cy)
                ours_z = maybe_us[maybe_us.a < -25]
                th_all = F[(F.team == them) & (F.a < -40) & (F.y * sd < -5)]   # any color sureness: ours are checked loosely too
                if len(th_all) and visible(t, [(-60, -sd * 25), (-80, -sd * 15)]):
                    w = th_all.iloc[int(np.argmin(np.hypot(th_all.a + 89, th_all.y)))]
                    near = float(np.hypot(ours_z.a - w.a, ours_z.y - w.y).min()) if len(ours_z) else 99.0
                    weak_slot = ours_z[(ours_z.a < -50) & (ours_z.a > -82) & (ours_z.y * sd <= 2) & (ours_z.y * sd > -20)]
                    if near > 15 and not len(weak_slot):   # everyone of ours over on the puck side, their far-side player alone
                        hits['weak'].append((t, min(near, 30.0), {'n': int((ours_z.y * sd > -3).sum()), 'open_ft': round(near) if near < 99 else None, 'at': [round(w.a), round(w.y)]}))
                    elif len(us[(us.a < -50) & (us.a > -82) & (us.y * sd <= 2) & (us.y * sd > -20)]):   # sure-colored one of ours holds the weak side of the slot
                        hits['g_weak'].append((t, float(len(th_all)), {'their_weak': int(len(th_all))}))

        # ---- good plays. Presence checks: only sure-colored players of ours count, so a wrong color can't invent one.
        if (th.a < -50).sum() >= 2 and visible(t, [(-80, -10), (-80, 10), (-62, 0)]):   # net front covered
            slot = us[(us.a < -60) & (us.y.abs() < 12)]
            if len(slot):
                hits['g_net'].append((t, float((th.a < -50).sum()), {'their_deep': int((th.a < -50).sum())}))
        if len(fw) >= 3:   # three lanes on the rush
            spread = float(fw.y.max() - fw.y.min())
            if spread >= 45 and visible(t, [(fw.a.mean(), -30), (fw.a.mean(), 30)]):
                hits['g_width'].append((t, spread - 45, {'lane_ft': round(spread), 'n': int(len(fw)), 'at': round(float(fw.a.mean()))}))
        deep_th = th[th.a > 25]
        if (us.a > 25).sum() >= 3 and len(deep_th) >= 2 and ca > 45 and visible(t, [(32, -15), (32, 15)]):
            high = us[(us.a > 25) & (us.a < 50)]
            if len(high) and (us.a > 55).sum() >= 2:   # one high, at least two low working the puck
                hits['g_high'].append((t, float((us.a > 55).sum()), {'high_ft_in': round(float(high.a.min() - 25))}))
            P = us[us.a > 25][['a', 'y']].values
            if len(P) >= 4:   # spread out in their zone
                dd = np.hypot(*(P[:, None, :] - P[None, :, :]).transpose(2, 0, 1))
                mind = float(dd[np.triu_indices(len(P), 1)].min())
                if mind >= 15:
                    hits['g_space'].append((t, mind - 15, {'n': int(len(P)), 'closest_ft': round(mind)}))

    def episodes(h, min_s, kind=None, gap_s=1.0):
        out, cur = [], []
        for t, s, info in sorted(h, key=lambda z: z[0]):
            if cur and t - cur[-1][0] > gap_s:
                out.append(cur)
                cur = []
            cur.append((t, s, info))
        if cur:
            out.append(cur)
        eps = []
        for e in out:
            d = e[-1][0] - e[0][0] + STEP
            if d >= min_s and not stopped(e[0][0], e[-1][0] + STEP, kind):
                eps.append({'t0': round(e[0][0], 2), 't1': round(e[-1][0] + STEP, 2), 'dur': round(d, 1),
                            'sev': round(float(np.mean([z[1] for z in e])), 1), 'info': e[len(e) // 2][2]})
        return eps

    return {k: episodes(v, MIN[k], k) for k, v in hits.items()}, ev
