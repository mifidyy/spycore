"""Phase C validation: facing-at-press AUC for the learned opponent model, on real knife hits (spy -> spy).
Question: from what the spy could have seen (victim track up to d_obs ago), can we predict backstab-vs-plain-hit at the server's resolution instant?
Predictors: oracle (true state), stale (last seen state frozen), stale+position lead (R4 old recipe), learned rollout (generic / player-specific).
usage: python -m demo.opp_eval [--mc 48] [--tau 0.2] [--max-hits 8000]"""
from spycore.paths import REFERENCE_PLAYER
import argparse, glob, json, os, zlib
import numpy as np, pandas as pd
from demo.fulldata import FullDemo, FULL, TICK
from demo.decode_keys import decode_blocks, BLOCK, CLASS_SPEED, COMBOS
from demo.opp_model import is_test
from demo.opp_rollout import Policy, rollout
from demo.predict_eval import auc
from spycore.paths import DATA, FINDINGS
from sim import core

LERP = 0.1
REW_EXTRA = 0.0


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def keys_for(T, M):
    best, bc, mg = decode_blocks(T['x'], T['y'], T['yaw'], M)
    kf = np.full(len(T['x']), np.nan); ks = np.full(len(T['x']), np.nan)
    for i, b in enumerate(best):
        if b >= 0:
            kf[i], ks[i] = COMBOS[b]
    return kf, ks


def lin(arr, tf):
    i = int(np.floor(tf)); w = tf - i
    return arr[i] * (1 - w) + arr[i + 1] * w


def lin_yaw(arr, tf):
    i = int(np.floor(tf)); w = tf - i
    return (arr[i] + wrap(arr[i + 1] - arr[i]) * w) % 360


def collect(stem, tau, delta=0.0, victim=''):
    d = FullDemo(stem)
    if d.pov_ent is None or not len(d.uc['tick']):
        return []
    hits = [h for h in d.knife_hits() if h['att'] == d.pov_uid and h['vic'] in d.uid_ent and (not victim or victim in d.uid_name.get(h['vic'], '').lower())]
    if not hits:
        return []
    t_lo = int(d.p['tick'].min()) + 8; t_hi = int(d.p['tick'].max()) - 8
    A = d.exact_track(d.pov_ent, t_lo, t_hi, BLOCK)
    cache = {}
    out = []
    for h in hits:
        for e in sorted(d.uid_ent[h['vic']]):
            if e not in cache:
                B = d.exact_track(e, t_lo, t_hi, BLOCK)
                cl = np.nanmedian(B['cls']) if np.isfinite(B['cls']).any() else 0
                M = CLASS_SPEED.get(int(cl), 320.0)
                kf, ks = keys_for(B, M) if cl == 8 else (None, None)
                cache[e] = (B, kf, ks, M, cl)
            B, kf, ks, M, cl = cache[e]
            if cl != 8 or kf is None:
                continue
            tf = (h['tick'] + delta - t_lo) / BLOCK
            g = int(np.floor(tf))
            if g < 12 or g + 3 >= len(B['x']):
                continue
            ping = A['ping'][g] if np.isfinite(A['ping'][g]) else 40.0
            nb = max(2, int(round((tau + ping / 2000.0 + LERP) / (BLOCK * TICK))))
            g0 = g - nb
            if g0 < 6 or not (np.isfinite(B['x'][g0 - 5:g + 3]).all() and np.isfinite(A['x'][g0 - 4:g + 3]).all() and np.isfinite(kf[g0 - 3:g0]).all() and np.isfinite(ks[g0 - 5:g0]).all()):
                continue
            hb = np.arange(g0 - 5, g0 + 1)
            Bh = dict(x=B['x'][hb], y=B['y'][hb], yaw=B['yaw'][hb], kf=np.r_[kf[g0 - 5:g0], 0.0], ks=np.r_[ks[g0 - 5:g0], 0.0])
            ab = np.arange(g0 - 4, g0 - 4 + 12)
            ab = np.clip(ab, 0, len(A['x']) - 1)
            Ap = dict(x=A['x'][ab], y=A['y'][ab], yaw=A['yaw'][ab], z=A['z'][ab])
            rew = (ping / 1000.0 + LERP + REW_EXTRA) / (BLOCK * TICK)            # blocks
            out.append(dict(tf=tf, demo=stem, test=is_test(stem), test2=((zlib.crc32((stem + 'p').encode()) % 100) < 30), vic=d.uid_name.get(h['vic'], '?'), stab=h['stab'], g=g, nb=nb, ping=ping, rew=rew, Bh=Bh, Ap=Ap,
                            v0=np.array([(B['x'][g0] - B['x'][g0 - 1]), (B['y'][g0] - B['y'][g0 - 1])]) / (BLOCK * TICK), M=M, cls=cl, Bz=B['z'][g0], Az=A['z'][g0], pingB=B['ping'][g0],
                            A_g=(lin(A['x'], tf), lin(A['y'], tf), lin_yaw(A['yaw'], tf)), B_true=(B['x'][g - 6:g + 3], B['y'][g - 6:g + 3], B['yaw'][g - 6:g + 3]), B_stale=(B['x'][g0], B['y'][g0], B['yaw'][g0]),
                            B_vel0=np.array([(B['x'][g0] - B['x'][g0 - 2]), (B['y'][g0] - B['y'][g0 - 2])]) / (2 * BLOCK * TICK)))
    return out


def passes(pa, ya, pb, yb):
    c1, c2, c3, _ = core.angle_checks(pa, ya, pb, yb)
    rel = pa - pb
    beta = np.abs(wrap(np.degrees(np.arctan2(rel[:, 1], rel[:, 0]) - yb)))
    return (c1 & c2 & c3), beta - 90.0


def at(P, t, yaw=False):
    """per-row linear interpolation of P (n, T) at fractional column t (n,)"""
    t = np.clip(t, 0, P.shape[1] - 1.001)
    i = np.floor(t).astype(int); w = t - i; r = np.arange(len(P))
    if yaw:
        return (P[r, i] + wrap(P[r, i + 1] - P[r, i]) * w) % 360
    return P[r, i] * (1 - w) + P[r, i + 1] * w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mc', type=int, default=48); ap.add_argument('--tau', type=float, default=0.2); ap.add_argument('--max-hits', type=int, default=8000)
    ap.add_argument('--policies', default='generic'); ap.add_argument('--delta', type=float, default=0.0); ap.add_argument('--rew-extra', type=float, default=0.0)
    ap.add_argument('--sweep', action='store_true'); ap.add_argument('--victim', default=''); ap.add_argument('--tag', default='')
    a = ap.parse_args()
    global REW_EXTRA
    REW_EXTRA = a.rew_extra
    stems = sorted(os.path.basename(p) for p in glob.glob(os.path.join(FULL, '*')))
    recs = []
    for s in stems:
        recs += collect(s, a.tau, a.delta, a.victim)
        if len(recs) > a.max_hits:
            break
    print('hits with complete histories', len(recs), 'held-out demo hits', sum(r['test'] for r in recs), flush=True)
    G = len(recs); N = a.mc
    pa = np.array([[r['A_g'][0], r['A_g'][1]] for r in recs]); ya = np.radians(np.array([r['A_g'][2] for r in recs]))
    stab = np.array([r['stab'] for r in recs])
    res = pd.DataFrame(dict(demo=[r['demo'] for r in recs], test=[r['test'] for r in recs], test2=[r['test2'] for r in recs], vic=[r['vic'] for r in recs], stab=stab, ping=[r['ping'] for r in recs]))
    rew = np.array([r['rew'] for r in recs]); nb = np.array([r['nb'] for r in recs]); tf = np.array([r['tf'] for r in recs]); g = np.array([r['g'] for r in recs])
    # oracle: true victim yaw at the instant, position rewound
    bx = np.stack([r['B_true'][0] for r in recs]); by = np.stack([r['B_true'][1] for r in recs]); byaw = np.stack([r['B_true'][2] for r in recs])
    rel_t = tf - (g - 6)
    ox = at(bx, rel_t - rew); oy = at(by, rel_t - rew); oyaw = at(byaw, rel_t, yaw=True)
    ps, mg = passes(pa, ya, np.c_[ox, oy], np.radians(oyaw)); res['oracle_pass'] = ps.astype(float); res['oracle_margin'] = mg
    sx = np.array([r['B_stale'][0] for r in recs]); sy = np.array([r['B_stale'][1] for r in recs]); syaw = np.array([r['B_stale'][2] for r in recs])
    ps, mg = passes(pa, ya, np.c_[sx, sy], np.radians(syaw)); res['stale_pass'] = ps.astype(float); res['stale_margin'] = mg
    vel = np.stack([r['B_vel0'] for r in recs])
    ps, mg = passes(pa, ya, np.c_[sx, sy] + vel * a.tau, np.radians(syaw)); res['stalepos_pass'] = ps.astype(float); res['stalepos_margin'] = mg
    out = {}
    def summarise(res):
        o = {}
        for sub, m in (('heldout_demos', res.test), ('heldout_player_split(test2)', res.test2), ('all_demos', np.ones(len(res), bool))):
            r = res[m]
            o[sub] = dict(n=int(len(r)), stab_rate=round(float(r.stab.mean()), 3), **{c: round(auc(r[c], r.stab), 4) for c in res.columns if c.endswith('_pass') or c.endswith('_margin') or c.endswith('_margin_med')})
        return o
    if a.sweep:
        print(json.dumps(summarise(res)['all_demos'])); return
    rng = np.random.default_rng(0)
    pols = {n: Policy(n) for n in a.policies.split(',')}
    nbm = int(nb.max()) + 1
    rep = lambda arr: np.repeat(arr, N, axis=0)
    Bh = {k: rep(np.stack([r['Bh'][k] for r in recs])) for k in ['x', 'y', 'yaw', 'kf', 'ks']}
    Ap = {k: rep(np.stack([np.r_[r['Ap'][k], np.full(max(0, nbm + 2 - len(r['Ap'][k])), np.nan)][:nbm + 2] for r in recs])) for k in ['x', 'y', 'yaw', 'z']}
    v0 = rep(np.stack([r['v0'] for r in recs])); Bz = rep(np.array([r['Bz'] for r in recs])); Az = rep(np.array([r['Az'] for r in recs])); pingB = rep(np.array([r['pingB'] for r in recs]))
    cls = rep(np.array([r['cls'] for r in recs])); Mv = rep(np.array([r['M'] for r in recs]))
    names = np.array([r['vic'] for r in recs]); isaw = np.array([REFERENCE_PLAYER in n.lower() for n in names])
    for name, pol in pols.items():
        PX, PY, PYAW = rollout(pol, rng, {k: v.copy() for k, v in Bh.items()}, Ap, nbm, Mv, cls, pingB, Bz, Az, v0)
        PX = PX.reshape(G, N, -1); PY = PY.reshape(G, N, -1); PYAW = PYAW.reshape(G, N, -1)
        pf = np.zeros(G); mm = np.zeros(G); mmed = np.zeros(G)
        for i in range(G):
            t_end = tf[i] - (g[i] - nb[i])                       # column (relative to g0) of the strike instant
            px = at(PX[i], np.full(N, t_end - rew[i])); py = at(PY[i], np.full(N, t_end - rew[i])); yb = np.radians(at(PYAW[i], np.full(N, t_end), yaw=True))
            ps, mg = passes(np.repeat(pa[i:i + 1], N, 0), np.repeat(ya[i:i + 1], N), np.c_[px, py], yb)
            pf[i] = ps.mean(); mm[i] = mg.mean(); mmed[i] = np.median(mg)
        res[f'{name}_pass'] = pf; res[f'{name}_margin'] = mm; res[f'{name}_margin_med'] = mmed
    res.to_csv(os.path.join(DATA, f'opp_eval{a.tag}.csv'), index=False)
    out = summarise(res)
    json.dump(out, open(os.path.join(FINDINGS, f'DEMO/C_opp_eval{a.tag}.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
