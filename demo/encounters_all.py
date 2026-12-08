"""Outcome-independent encounter table over ALL demos, ALL visible players, both roles.
Encounter = directed pair (A = spy, B = enemy-team player) that stays within RANGE u (both visible, alive) for >= MIN_S s (gaps <= GAP_S merged).
Outcomes come from knife-hit events inside the encounter window (so fights without any hit are included -> removes the 'only my kill clips' selection).
POV presses (hits and misses) are in demo/press_features.py.
usage: python -m demo.encounters_all [--workers 6]   -> demo/data/encounters_all.csv.gz"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from demo.fulldata import FullDemo, FULL, TICK, SPY, IN_ATTACK
from spycore.paths import DATA

RANGE, MIN_S, GAP_S, STEP = 300.0, 0.5, 1.0, 2          # STEP ticks per grid cell
OUT_ENC = os.path.join(DATA, 'encounters_all.csv.gz')
OUT_PRESS = os.path.join(DATA, 'pov_presses.csv.gz')


def segments(mask, gap):
    """runs of True merged across gaps <= gap cells; returns [(i0, i1)] inclusive"""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > gap + 1)
    starts = np.r_[idx[0], idx[cuts + 1]]; ends = np.r_[idx[cuts], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def process(stem):
    d = FullDemo(stem)
    t_end = int(d.p['tick'].max()) if len(d.p) else 0
    if t_end < 100:
        return stem, [], []
    ents = sorted(d._idx.keys())
    tr = {e: d.track(e, 0, t_end, STEP) for e in ents}
    grid = tr[ents[0]]['tick']
    hits = d.knife_hits()
    deaths = d.deaths()
    rows = []
    gap = int(GAP_S / (TICK * STEP)); minc = int(MIN_S / (TICK * STEP))
    for a in ents:
        A = tr[a]
        spy_a = (A['cls'] == SPY) & (A['hp'] > 0)
        if not spy_a.any():
            continue
        for b in ents:
            if a == b:
                continue
            B = tr[b]
            ok = spy_a & (B['hp'] > 0) & (A['team'] != B['team']) & ~np.isnan(B['x']) & ~np.isnan(A['x'])
            if not ok.any():
                continue
            dist = np.hypot(A['x'] - B['x'], A['y'] - B['y'])
            near = ok & (dist < RANGE)
            for i0, i1 in segments(near, gap):
                if i1 - i0 + 1 < minc:
                    continue
                t0, t1 = int(grid[i0]), int(grid[i1])
                seg = slice(i0, i1 + 1)
                uids_a = {u for u, es in d.uid_ent.items() if a in es}; uids_b = {u for u, es in d.uid_ent.items() if b in es}
                w0, w1 = t0 - 10, t1 + 40
                hab = [h for h in hits if h['att'] in uids_a and h['vic'] in uids_b and w0 <= h['tick'] <= w1]
                hba = [h for h in hits if h['att'] in uids_b and h['vic'] in uids_a and w0 <= h['tick'] <= w1]
                da = [x for x in deaths if x['victim_uid'] in uids_a and w0 <= x['tick'] <= w1]
                db = [x for x in deaths if x['victim_uid'] in uids_b and w0 <= x['tick'] <= w1]
                first = 'none'
                evs = sorted([(h['tick'], 'a_' + ('stab' if h['stab'] else 'hit')) for h in hab] + [(h['tick'], 'b_' + ('stab' if h['stab'] else 'hit')) for h in hba])
                if evs:
                    first = evs[0][1]
                dd = dist[seg]; dd = dd[~np.isnan(dd)]
                rows.append(dict(demo=stem, ent_a=a, ent_b=b, name_a=d.uid_name.get(next(iter(uids_a), -1), '?'), name_b=d.uid_name.get(next(iter(uids_b), -1), '?'),
                                 cls_a=int(np.nanmedian(A['cls'][seg])), cls_b=int(np.nanmedian(B['cls'][seg])), team_a=int(np.nanmedian(A['team'][seg])),
                                 t0=t0, t1=t1, dur_s=round((t1 - t0) * TICK, 2), min_dist=round(float(dd.min()), 1), mean_dist=round(float(dd.mean()), 1),
                                 a_pov=int(a == d.pov_ent), b_pov=int(b == d.pov_ent),
                                 hit_ab=len(hab), stab_ab=sum(h['stab'] for h in hab), hit_ba=len(hba), stab_ba=sum(h['stab'] for h in hba),
                                 a_dies=len(da), b_dies=len(db), a_dies_other=len([x for x in da if not (x['weapon_id'] == 7 and x['attacker_uid'] in uids_b)]),
                                 b_dies_other=len([x for x in db if not (x['weapon_id'] == 7 and x['attacker_uid'] in uids_a)]),
                                 first=first, ping_a=float(np.nanmedian(A['ping'][seg])), ping_b=float(np.nanmedian(B['ping'][seg])),
                                 vis_frac=round(float(np.mean(ok[seg])), 3)))
    presses = []   # POV presses live in demo/press_features.py (single definition)
    return stem, rows, presses


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    stems = sorted(os.path.basename(p) for p in glob.glob(os.path.join(FULL, '*')) if os.path.exists(os.path.join(p, 'players.bin')))
    if a.limit:
        stems = stems[:a.limit]
    enc, prs = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (s, r, p) in enumerate(ex.map(process, stems)):
            enc += r; prs += p
            if i % 20 == 0:
                print(i, '/', len(stems), len(enc), 'enc', len(prs), 'presses', flush=True)
    pd.DataFrame(enc).to_csv(OUT_ENC, index=False)
    print('wrote', len(enc), 'encounters')


if __name__ == '__main__':
    main()
