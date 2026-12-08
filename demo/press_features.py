"""Per-press features for every POV attack press (hits AND misses) from the full dump -> demo/data/press_features.csv.gz.
Re-creates the natural-experiment covariates (reversal after victim overshoot, tangential speed, range ...) without conditioning on a hit.
usage: python -m demo.press_features [--workers 6]"""
import argparse, glob, os
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from demo.fulldata import FullDemo, FULL, TICK, SPY, IN_ATTACK
from spycore.paths import DATA

OUT = os.path.join(DATA, 'press_features.csv.gz')
LOOK = 70            # ticks of history (~1.05 s)


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def feat(d, a_ent, T, a_yaw=None, maxr=150.0):
    """features of spy a_ent at tick T against its nearest enemy; a_yaw: view yaw of A at T (usercmd for POV, else tracked)"""
    ta = d.track(a_ent, T - LOOK, T, 2)
    if not np.isfinite(ta['x'][-1]) or ta['cls'][-1] != SPY:
        return None
    best = None
    for e in sorted(d._idx.keys()):
        if e == a_ent:
            continue
        tb = d.track(e, T - LOOK, T, 2)
        if not np.isfinite(tb['x'][-1]) or tb['hp'][-1] <= 0 or tb['team'][-1] == ta['team'][-1]:
            continue
        r = float(np.hypot(tb['x'][-1] - ta['x'][-1], tb['y'][-1] - ta['y'][-1]))
        if best is None or r < best[0]:
            best = (r, e, tb)
    if best is None or best[0] > maxr:
        return None
    r, e, tb = best
    n = len(ta['x'])
    rel = np.c_[ta['x'] - tb['x'], ta['y'] - tb['y']]
    W = 2
    prev = 0.0; n_rev = 0; rev_after_over = 0; max_over_any = -999.0; max_over_flip = -999.0

    def over(i, sg):
        beta = wrap180(np.degrees(np.arctan2(rel[i, 1], rel[i, 0])) - tb['yaw'][i])
        return -beta * sg
    for i in range(W, n):
        if not (np.isfinite(rel[i]).all() and np.isfinite(rel[i - W]).all() and np.isfinite(tb['yaw'][i])):
            continue
        v = (np.array([ta['x'][i], ta['y'][i]]) - np.array([ta['x'][i - W], ta['y'][i - W]])) / (W * 2 * TICK)
        rr = max(float(np.hypot(*rel[i])), 1e-6)
        tang = (rel[i, 0] * v[1] - rel[i, 1] * v[0]) / rr
        sg = float(np.sign(tang)) if abs(tang) > 60 else 0.0
        if sg != 0:
            max_over_any = max(max_over_any, over(i, sg))
        if sg != 0 and prev != 0 and sg != prev:
            n_rev += 1
            ov = over(max(i - W * 2, 0), prev)
            max_over_flip = max(max_over_flip, ov)
            if ov > 20:
                rev_after_over = 1
        if sg != 0:
            prev = sg
    rear = abs(wrap180(np.degrees(np.arctan2(rel[-1, 1], rel[-1, 0])) - tb['yaw'][-1]))
    ay = a_yaw if a_yaw is not None else ta['yaw'][-1]
    a_err = abs(wrap180(ay - np.degrees(np.arctan2(-rel[-1, 1], -rel[-1, 0]))))
    vv = (np.array([ta['x'][-1], ta['y'][-1]]) - np.array([ta['x'][-1 - W], ta['y'][-1 - W]])) / (W * 2 * TICK) if np.isfinite(ta['x'][-1 - W]) else np.array([np.nan, np.nan])
    return dict(ent_b=e, cls_b=int(tb['cls'][-1]), range=r, rear_deg=float(rear), view_err=float(a_err), dz=float(tb['z'][-1] - ta['z'][-1]),
                speed=float(np.hypot(*vv)), n_rev=n_rev, rev_after_over=rev_after_over, max_over_any=max_over_any, max_over_flip=max_over_flip, ping=float(ta['ping'][-1]),
                name_b=d.uid_name.get(next((uu for uu, es in d.uid_ent.items() if e in es), -1), '?'))


def one(stem):
    """POV presses (hits and misses)"""
    d = FullDemo(stem)
    if d.pov_ent is None or not len(d.uc['tick']):
        return []
    u = d.uc; att = (u['btn'] & IN_ATTACK) > 0
    edge = np.flatnonzero(att & ~np.r_[False, att[:-1]])
    hits = [(h['tick'], h['stab'], h['vic']) for h in d.knife_hits() if h['att'] == d.pov_uid]
    out = []
    for k in edge:
        T = int(u['tick'][k])
        if T < LOOK + 2:
            continue
        f = feat(d, d.pov_ent, T, a_yaw=float(u['yaw'][k]))
        if f is None:
            continue
        vis = [(ht, st) for ht, st, v in hits if T - 1 <= ht <= T + 12]
        out.append(dict(demo=stem, tick=T, hit=int(bool(vis)), stab=int(any(s for _, s in vis)), **f))
    return out


def one_others(stem):
    """independent replication: knife hits by every OTHER spy (events only; no press/miss info available for them)"""
    d = FullDemo(stem)
    out = []
    for h in d.knife_hits():
        if h['att'] == d.pov_uid or h['att'] not in d.uid_ent:
            continue
        a_ent = sorted(d.uid_ent[h['att']])[0]
        ping = d.track(a_ent, h['tick'], h['tick'], 1)['ping'][0]
        T = h['tick'] - int(round((ping if np.isfinite(ping) else 40) / 1000 / TICK)) - 1
        if T < LOOK + 2:
            continue
        f = feat(d, a_ent, T)
        if f is None or f['ent_b'] not in {e for e in d.uid_ent.get(h['vic'], set())}:
            continue
        out.append(dict(demo=stem, tick=T, att_name=d.uid_name.get(h['att'], '?'), hit=1, stab=h['stab'], **f))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--others', action='store_true'); a = ap.parse_args()
    stems = sorted(os.path.basename(p) for p in glob.glob(os.path.join(FULL, '*')) if os.path.exists(os.path.join(p, 'players.bin')))
    if a.limit:
        stems = stems[:a.limit]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(one_others if a.others else one, stems)):
            rows += r
            if i % 40 == 0:
                print(i, '/', len(stems), len(rows), flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT.replace('press_features', 'others_hit_features') if a.others else OUT, index=False)
    print('wrote', len(df), 'rows; hit', df.hit.mean().round(3), 'stab', df.stab.mean().round(3))


if __name__ == '__main__':
    main()
