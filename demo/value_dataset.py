"""Phase D dataset: two-sided fight states sampled every 0.12 s inside every directed encounter (A = spy, B = enemy), labelled with what happens in the next H seconds:
A stabs B / B stabs A / hits / deaths. Features exist in a TRUE-state version (what a coach sees) and an OBSERVED-by-A version (B's state seen `obs_blocks` late: what A can act on).
usage: python -m demo.value_dataset [--workers 6] -> demo/data/value/<demo>.npz"""
import argparse, glob, os
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from demo.fulldata import FullDemo, TICK
from demo.decode_keys import decode_blocks, BLOCK, CLASS_SPEED, COMBOS
from spycore.paths import DATA

OUT = os.path.join(DATA, 'value')
H_BLOCKS = 16                # label horizon 16 blocks = 0.96 s
STEP = 2                     # sample every 2 blocks
OBS = 5                      # B seen 5 blocks (0.3 s) late for the observed version (tau 0.2 + ping/2 + lerp)
NAMES = ['rng', 'dz', 'vA', 'vB', 'marginA', 'marginB', 'viewA', 'viewB', 'rad', 'tan', 'tangA', 'tangB', 'yawrateA', 'yawrateB', 'overA', 'overB', 'revA_n', 'revA_since', 'revB_n', 'revB_since',
         'pingA', 'pingB', 'closing', 'dyawB_to_A', 'speedratio']


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def keysx(T, M):
    best, bc, mg = decode_blocks(T['x'], T['y'], T['yaw'], M)
    ks = np.full(len(T['x']), np.nan); kf = np.full(len(T['x']), np.nan)
    for i, b in enumerate(best):
        if b >= 0:
            kf[i], ks[i] = COMBOS[b]
    return kf, ks


def state_feats(A, B, ksA, ksB, ia, ib, blk=BLOCK):
    """features at block indices ia (A) / ib (B) (arrays); ib != ia gives the 'B seen late' version"""
    h = blk * TICK
    dx = B['x'][ib] - A['x'][ia]; dy = B['y'][ib] - A['y'][ia]
    rng = np.hypot(dx, dy)
    brg_AB = np.degrees(np.arctan2(dy, dx))                     # bearing A->B
    marginA = np.abs(wrap(brg_AB + 180 - B['yaw'][ib])) - 90          # |bearing of A in B's frame| - 90  (>0: A behind B's shoulder line)
    # B behind A (A exposed): angle between A's facing and the vector A->B exceeds 90 deg
    marginB = np.abs(wrap(brg_AB - A['yaw'][ia])) - 90
    viewA = np.abs(wrap(A['yaw'][ia] - brg_AB)); viewB = np.abs(wrap(B['yaw'][ib] - (brg_AB + 180)))
    vA = np.c_[(A['x'][ia] - A['x'][ia - 2]), (A['y'][ia] - A['y'][ia - 2])] / (2 * h); vB = np.c_[(B['x'][ib] - B['x'][ib - 2]), (B['y'][ib] - B['y'][ib - 2])] / (2 * h)
    u = np.c_[dx, dy] / np.maximum(rng, 1e-6)[:, None]; tg = np.c_[-u[:, 1], u[:, 0]]
    rel = vB - vA
    rad = (rel * u).sum(1); tan = (rel * tg).sum(1)
    tangA = (vA * tg).sum(1); tangB = (vB * tg).sum(1)                 # signed tangential speeds around the A->B line
    yrA = wrap(A['yaw'][ia] - A['yaw'][ia - 2]) / (2 * h); yrB = wrap(B['yaw'][ib] - B['yaw'][ib - 2]) / (2 * h)
    sgnA = np.sign(tangA); sgnB = np.sign(tangB)
    # overshoot: B's view swung past A in A's travel direction (positive = past)
    betaB = wrap(brg_AB + 180 - B['yaw'][ib])                          # bearing of A in B frame
    overA = -betaB * sgnA
    betaA = wrap(brg_AB - A['yaw'][ia])                                  # bearing of B in A frame
    overB = betaA * sgnB * -1
    def revs(ks, idx):
        seq = np.stack([ks[idx + k] for k in range(-8, 0)], 1)
        n = np.zeros(len(idx)); since = np.full(len(idx), 8.0); last = np.full(len(idx), np.nan)
        for c in range(8):
            v = seq[:, c]; m = (v != 0) & np.isfinite(v)
            sw = m & np.isfinite(last) & (v != last)
            n += sw; since = np.where(sw, 8 - c, since); last = np.where(m, v, last)
        return n, since
    rA_n, rA_s = revs(ksA, ia); rB_n, rB_s = revs(ksB, ib)
    closing = -rad
    dyB = wrap(B['yaw'][ib] - B['yaw'][ib - 1])
    X = np.c_[rng, B['z'][ib] - A['z'][ia], np.hypot(*vA.T), np.hypot(*vB.T), marginA, marginB, viewA, viewB, rad, tan, tangA, tangB, yrA, yrB, overA, overB, rA_n, rA_s, rB_n, rB_s,
              A['ping'][ia], B['ping'][ib], closing, dyB, np.hypot(*vA.T) / np.maximum(np.hypot(*vB.T), 1.0)]
    return X.astype(np.float32)


def build_demo(args):
    stem, enc = args
    d = FullDemo(stem)
    t_lo = int(d.p['tick'].min()) + 8; t_hi = int(d.p['tick'].max()) - 8
    ents = sorted(set(enc.ent_a) | set(enc.ent_b))
    tr = {e: d.exact_track(e, t_lo, t_hi, BLOCK) for e in ents}
    kk = {e: keysx(tr[e], CLASS_SPEED.get(int(np.nanmedian(tr[e]['cls'])) if np.isfinite(tr[e]['cls']).any() else 8, 320.0)) for e in ents}
    ks = {e: kk[e][1] for e in ents}; kfs = {e: kk[e][0] for e in ents}
    hits = d.knife_hits(); deaths = d.deaths()
    uids = {e: {u for u, es in d.uid_ent.items() if e in es} for e in ents}
    ent_name = {}
    for u, es in d.uid_ent.items():
        for e in es:
            ent_name[e] = d.uid_name.get(u, '?')
    rows = {k: [] for k in ['XT', 'XO', 'y', 'meta', 'name', 'act']}
    seen = set()
    for _, r in enc.iterrows():
        a, b = int(r.ent_a), int(r.ent_b)
        A, B = tr[a], tr[b]
        i0 = int(max(10, np.ceil((r.t0 - t_lo) / BLOCK))); i1 = int(min(len(A['x']) - H_BLOCKS - 2, (r.t1 - t_lo) // BLOCK))
        idx = np.arange(i0, i1, STEP)
        idx = np.array([i for i in idx if (int(i), a, b) not in seen], int)
        if len(idx) < 2:
            continue
        for i in idx:
            seen.add((int(i), a, b))
        ok = np.isfinite(A['x'][idx]) & np.isfinite(B['x'][idx]) & np.isfinite(A['x'][idx - 2]) & np.isfinite(B['x'][idx - 2]) & np.isfinite(A['yaw'][idx]) & np.isfinite(B['yaw'][idx]) & np.isfinite(B['x'][idx - OBS]) & np.isfinite(B['x'][idx - OBS - 2]) & np.isfinite(B['yaw'][idx - OBS])
        ok &= (A['hp'][idx] > 0) & (B['hp'][idx] > 0) & (A['cls'][idx] == 8)
        idx = idx[ok]
        if len(idx) == 0:
            continue
        XT = state_feats(A, B, ks[a], ks[b], idx, idx)
        XO = state_feats(A, B, ks[a], ks[b], idx, idx - OBS)
        t = t_lo + idx * BLOCK
        T1 = t + H_BLOCKS * BLOCK
        def ev(att_u, vic_u, stab_only):
            out = np.zeros(len(idx), np.int8)
            for h in hits:
                if h['att'] in att_u and h['vic'] in vic_u and (h['stab'] or not stab_only):
                    out |= ((h['tick'] > t) & (h['tick'] <= T1)).astype(np.int8)
            return out
        def dies(vic_u):
            out = np.zeros(len(idx), np.int8)
            for x in deaths:
                if x['victim_uid'] in vic_u:
                    out |= ((x['tick'] > t) & (x['tick'] <= T1)).astype(np.int8)
            return out
        y = np.c_[ev(uids[a], uids[b], True), ev(uids[b], uids[a], True), ev(uids[a], uids[b], False), ev(uids[b], uids[a], False), dies(uids[a]), dies(uids[b])]
        rows['act'].append(np.c_[kfs[a][idx], ks[a][idx], kfs[a][idx + 1], ks[a][idx + 1]].astype(np.float32))
        rows['XT'].append(XT); rows['XO'].append(XO); rows['y'].append(y.astype(np.int8))
        rows['meta'].append(np.c_[np.full(len(idx), a == d.pov_ent), np.full(len(idx), b == d.pov_ent), t, np.full(len(idx), r.cls_b), np.full(len(idx), a), np.full(len(idx), b)].astype(np.float32))
        rows['name'] += [ent_name.get(b, '?')] * len(idx)
    if not rows['XT']:
        return stem, 0
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, stem + '.npz'), XT=np.concatenate(rows['XT']), XO=np.concatenate(rows['XO']), y=np.concatenate(rows['y']), act=np.concatenate(rows['act']), meta=np.concatenate(rows['meta']), name=np.array(rows['name']))
    return stem, sum(len(x) for x in rows['XT'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    enc = pd.read_csv(os.path.join(DATA, 'encounters_all.csv.gz'))
    enc = enc[(enc.dur_s >= 1.0) & (enc.cls_b == 8)]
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
