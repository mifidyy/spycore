"""Phase C dataset: policy samples for every (actor, other) pair in the outcome-independent encounter table.
Actor = ent_b of each directed encounter (so spy-vs-spy fights contribute both agents, once each); other = ent_a (the spy).
One sample per 4-tick block (0.06 s). Features describe what the actor can know: the OTHER player's state `DELAY` ticks ago (interp + latency), its own state, its recent key/yaw history.
Targets: next block's decoded key combo (9-way, SDK-physics inversion, demo/decode_keys.py) and next block's yaw change.
usage: python -m demo.opp_dataset [--workers 6] -> demo/data/opp/<demo>.npz and demo/data/opp_all.npz"""
import argparse, glob, os
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from demo.fulldata import FullDemo, FULL, TICK
from demo.decode_keys import decode_blocks, BLOCK, CLASS_SPEED, COMBOS
from demo.opp_features import make_features, FEATURES, DELAY_BLOCKS, wrap
from spycore.paths import DATA

OUT = os.path.join(DATA, 'opp')


def build_demo(args):
    stem, enc = args
    d = FullDemo(stem)
    t_lo = int(d.p['tick'].min()) + 8; t_hi = int(d.p['tick'].max()) - 8
    ents = sorted(set(enc.ent_a) | set(enc.ent_b))
    tr = {e: d.exact_track(e, t_lo, t_hi, BLOCK) for e in ents}
    keys = {}
    for e in ents:
        T = tr[e]
        cl = np.nanmedian(T['cls']) if np.isfinite(T['cls']).any() else 8
        M = CLASS_SPEED.get(int(cl), 320.0)
        best, bc, mg = decode_blocks(T['x'], T['y'], T['yaw'], M)
        kf = np.full(len(T['x']), np.nan); ks = np.full(len(T['x']), np.nan)
        for i, b in enumerate(best):
            if b >= 0:
                kf[i], ks[i] = COMBOS[b]
        keys[e] = (kf, ks, np.r_[best, -1], np.r_[mg, np.nan])
    uid_name = {u: n for u, n in d.uid_name.items()}
    ent_name = {}
    for u, es in d.uid_ent.items():
        for e in es:
            ent_name[e] = uid_name.get(u, '?')
    rows_X, rows_meta, rows_k, rows_dy = [], [], [], []
    seen = set()
    for _, r in enc.iterrows():
        a, b = int(r.ent_a), int(r.ent_b)
        A, B = tr[a], tr[b]
        i0 = int(max(0, np.ceil((r.t0 - t_lo) / BLOCK))); i1 = int(min(len(B['x']) - 2, (r.t1 - t_lo) // BLOCK))
        if i1 - i0 < 6:
            continue
        kfB, ksB, kB, mgB = keys[b]
        idx = np.arange(max(i0, 5), i1)
        idx = idx[[(int(i), a, b) not in seen for i in idx]]
        if len(idx) == 0:
            continue
        for i in idx:
            seen.add((int(i), a, b))
        j = idx - DELAY_BLOCKS
        okm = np.isfinite(B['x'][idx]) & np.isfinite(B['x'][idx + 1]) & np.isfinite(A['x'][j]) & np.isfinite(kB[idx] if kB.dtype.kind == 'f' else np.ones(len(idx))) & (kB[idx] >= 0)
        okm &= np.isfinite(B['yaw'][idx]) & np.isfinite(B['yaw'][idx - 4]) & np.isfinite(A['yaw'][j]) & np.isfinite(kfB[idx - 2]) & np.isfinite(ksB[idx - 2]) & np.isfinite(kfB[idx - 1]) & np.isfinite(ksB[idx - 1]) & np.isfinite(A['x'][j - 2]) & np.isfinite(B['x'][idx - 2])
        idx, j = idx[okm], j[okm]
        if len(idx) == 0:
            continue
        H6 = idx[:, None] + np.arange(-5, 1)[None]; H3 = j[:, None] + np.arange(-2, 1)[None]
        X = make_features(B['x'][H6], B['y'][H6], B['yaw'][H6], kfB[H6], ksB[H6], B['z'][H6], A['x'][H3], A['y'][H3], A['yaw'][H3], A['z'][H3], B['cls'][idx], B['ping'][idx])
        rows_X.append(X.astype(np.float32))
        rows_k.append(kB[idx].astype(np.int8)); rows_dy.append(wrap(B['yaw'][idx + 1] - B['yaw'][idx]).astype(np.float32))
        rows_meta.append(np.c_[np.full(len(idx), 0), np.full(len(idx), b), np.full(len(idx), a), t_lo + idx * BLOCK, np.full(len(idx), int(b == d.pov_ent)), np.full(len(idx), int(a == d.pov_ent)),
                               mgB[idx].astype(np.float32), np.full(len(idx), r.cls_a)].astype(np.float32))
    if not rows_X:
        return stem, 0
    X = np.concatenate(rows_X); meta = np.concatenate(rows_meta)
    names = np.array([ent_name.get(int(e), '?') for e in meta[:, 1]])
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, stem + '.npz'), X=X, key=np.concatenate(rows_k), dyaw=np.concatenate(rows_dy), meta=meta, actor=names)
    return stem, len(X)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    enc = pd.read_csv(os.path.join(DATA, 'encounters_all.csv.gz'))
    enc = enc[enc.dur_s >= 1.0]
    jobs = [(s, g) for s, g in enc.groupby('demo')]
    if a.limit:
        jobs = jobs[:a.limit]
    tot = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (s, n) in enumerate(ex.map(build_demo, jobs)):
            tot += n
            if i % 20 == 0:
                print(i, '/', len(jobs), tot, flush=True)
    print('samples', tot)


if __name__ == '__main__':
    main()
