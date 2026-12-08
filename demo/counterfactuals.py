"""Interventional checks with the replay engine: take REAL fight states, force one of your actions for 0.18 s ('keep circling' / 'reverse' / 'stop' / 'charge'),
let both players continue with the learned policies (A = your model, B = opponent model), and measure how often a strike opening appears in the next 0.72 s
(opening = the code-verified strike rule would succeed at that tick: B rewound by ping+0.1 s, B facing current, A reach hull).
Compare with the observational natural experiment (reversal after overshoot: +0.16 P(stab|press)).
usage: python -m demo.counterfactuals [--n 3000] [--mc 48]"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from demo.fulldata import FullDemo, TICK
from demo.decode_keys import BLOCK, CLASS_SPEED
from demo.opp_eval import keys_for, LERP
from demo.opp_rollout import Policy
from demo.replay_engine import simulate
from demo.value_model import is_test
from spycore.paths import DATA, FINDINGS
from sim import core

SH = os.path.join(DATA, 'value')
NBT = 12
FORCE_BLOCKS = 3


def collect(n_max, seed=0, held_out_only=True):
    """select real decision states: you (A) are circling, the victim's view has swung past you in your direction of travel by > 20 deg, 55-130 u apart"""
    rng = np.random.default_rng(seed)
    items = []
    for f in sorted(glob.glob(os.path.join(SH, '*.npz'))):
        stem = os.path.basename(f)[:-4]
        if held_out_only and not is_test(stem):
            continue
        z = np.load(f)
        X, meta = z['XT'], z['meta']
        from demo.value_dataset import NAMES
        ix = {k: i for i, k in enumerate(NAMES)}
        m = (meta[:, 0] == 1) & (meta[:, 3] == 8) & (np.abs(X[:, ix['tangA']]) > 100) & (X[:, ix['overA']] > 20) & (X[:, ix['rng']] > 55) & (X[:, ix['rng']] < 130)
        for i in np.flatnonzero(m):
            items.append((stem, int(meta[i, 2]), int(meta[i, 4]), int(meta[i, 5]), float(X[i, ix['rng']]), float(X[i, ix['overA']])))
    if len(items) > n_max:
        items = [items[i] for i in rng.choice(len(items), n_max, replace=False)]
    return items


def build(items, nbt=NBT):
    by = {}
    for it in items:
        by.setdefault(it[0], []).append(it)
    recs = []
    for stem, its in by.items():
        d = FullDemo(stem)
        t_lo = int(d.p['tick'].min()) + 8; t_hi = int(d.p['tick'].max()) - 8
        cache = {}
        def get(e, M):
            if e not in cache:
                T = d.exact_track(e, t_lo, t_hi, BLOCK)
                kf, ks = keys_for(T, M)
                cache[e] = (T, kf, ks)
            return cache[e]
        for (_, t, a, b, rg, ov) in its:
            A, kfA, ksA = get(a, 320.0); B, kfB, ksB = get(b, 320.0)
            g0 = int(round((t - t_lo) / BLOCK))
            if g0 < 8 or g0 + nbt + 2 >= len(A['x']):
                continue
            hb = np.arange(g0 - 5, g0 + 1); ab = np.arange(g0 - 5, g0 + nbt + 1)
            if not (np.isfinite(B['x'][hb]).all() and np.isfinite(A['x'][ab]).all() and np.isfinite(kfB[g0 - 3:g0]).all() and np.isfinite(ksB[g0 - 5:g0]).all() and np.isfinite(kfA[g0 - 3:g0]).all() and np.isfinite(ksA[g0 - 5:g0]).all()):
                continue
            ping = A['ping'][g0] if np.isfinite(A['ping'][g0]) else 40.0
            recs.append(dict(demo=stem, g0=g0, rg=rg, ov=ov, ping=ping, ksA_prev=float(ksA[g0 - 1]), kfA_prev=float(kfA[g0 - 1]),
                             Bh_x=B['x'][hb], Bh_y=B['y'][hb], Bh_yaw=B['yaw'][hb], Bh_kf=np.r_[kfB[g0 - 5:g0], 0.0], Bh_ks=np.r_[ksB[g0 - 5:g0], 0.0], Bz=B['z'][g0], M_B=320.0, cls_B=8.0, ping_B=B['ping'][g0],
                             v0_B=np.array([B['x'][g0] - B['x'][g0 - 1], B['y'][g0] - B['y'][g0 - 1]]) / (BLOCK * TICK),
                             A_x=A['x'][ab], A_y=A['y'][ab], A_yaw=A['yaw'][ab], Az=A['z'][g0], M_A=320.0, cls_A=8.0, ping_A=ping,
                             Ah_kf=np.r_[kfA[g0 - 5:g0], 0.0], Ah_ks=np.r_[ksA[g0 - 5:g0], 0.0], v0_A=np.array([A['x'][g0] - A['x'][g0 - 1], A['y'][g0] - A['y'][g0 - 1]]) / (BLOCK * TICK)))
    return recs


def stack(recs):
    S = {k: np.stack([r[k] for r in recs]) for k in ['Bh_x', 'Bh_y', 'Bh_yaw', 'Bh_kf', 'Bh_ks', 'Bz', 'M_B', 'cls_B', 'ping_B', 'v0_B', 'A_x', 'A_y', 'A_yaw', 'Az', 'M_A', 'cls_A', 'ping_A', 'Ah_kf', 'Ah_ks', 'v0_A']}
    return S


def openings(out, rew_ticks, t_from, t_to):
    """per (scenario, MC) boolean opening at each tick in [t_from, t_to]; returns (S, N, T)"""
    posA, posB, yawA, yawB, PRE = out['posA'], out['posB'], out['yawA'], out['yawB'], out['PRE']
    S, N = posA.shape[:2]; n = S * N
    rew = np.repeat(np.asarray(rew_ticks).round().astype(int), N)
    walls = np.full((n, 1, 4), 1e9); walls[..., 2:4] = 1e9 + 1
    res = []
    r = np.arange(n)
    pA = posA.reshape(n, -1, 2); pB = posB.reshape(n, -1, 2); yA = yawA.reshape(n, -1); yB = yawB.reshape(n, -1)
    for t in range(t_from, t_to + 1):
        ia = PRE + t; ib = np.clip(PRE + t - rew, 0, pB.shape[1] - 1)
        pa = pA[:, ia]; pb = pB[r, ib]; ya = np.radians(yA[:, ia]); yb = np.radians(yB[:, ia])
        hit = core.hit_check(pa, ya, pb, walls)
        c1, c2, c3, _ = core.angle_checks(pa, ya, pb, yb)
        res.append((hit & c1 & c2 & c3).reshape(S, N))
    return np.stack(res, 2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=3000); ap.add_argument('--mc', type=int, default=48); ap.add_argument('--all-demos', action='store_true'); a = ap.parse_args()
    items = collect(a.n, held_out_only=not a.all_demos)
    recs = build(items)
    print('real decision states (circling, victim view overshot you >20 deg, 55-130 u):', len(recs), flush=True)
    polA = Policy('pov', 0.3); polB = Policy('generic', 0.3); rng = np.random.default_rng(0)
    S = len(recs)
    base = stack(recs)
    rew = np.array([(r['ping'] / 1000.0 + LERP) / TICK for r in recs])
    side = np.array([r['ksA_prev'] for r in recs]); fwd = np.array([r['kfA_prev'] for r in recs])
    side = np.where(side == 0, 1.0, side)                              # pick a direction if the decode says none
    arms = {'keep': (fwd, side), 'reverse': (fwd, -side), 'stop': (np.zeros(S), np.zeros(S)), 'charge': (np.ones(S), np.zeros(S)), 'retreat': (-np.ones(S), np.zeros(S))}
    res = {}
    t0, t1 = 8, NBT * BLOCK                                              # openings from 0.12 s to 0.72 s after the decision
    for name, (f, s) in arms.items():
        forced = dict(k=np.zeros(S, int), n=np.full(S, FORCE_BLOCKS), f=f, s=s)
        o = simulate(base, a.mc, rng, polB, polA=polA, a_mode='sim', a_forced=forced, nb_total=NBT, resolve=False)
        op = openings(o, rew, t0, t1)                                    # (S, N, T)
        any_open = op.any(2).mean(1); frac = op.mean((1, 2))
        res[name] = dict(p_any_opening=float(any_open.mean()), mean_open_frac=float(frac.mean()), per_scenario=any_open)
        print(name, 'P(any opening in 0.12-0.72 s) %.3f   mean fraction of ticks open %.3f' % (any_open.mean(), frac.mean()), flush=True)
    out = {'n_states': S, 'mc': a.mc, 'window_s': [t0 * TICK, t1 * TICK], 'forced_s': FORCE_BLOCKS * BLOCK * TICK}
    rng2 = np.random.default_rng(1)
    for name in res:
        out[name] = dict(p_any_opening=round(res[name]['p_any_opening'], 4), mean_open_frac=round(res[name]['mean_open_frac'], 4))
        if name != 'keep':
            diff = res[name]['per_scenario'] - res['keep']['per_scenario']
            bs = [rng2.choice(diff, len(diff)).mean() for _ in range(1000)]
            out[name]['diff_vs_keep'] = [round(float(diff.mean()), 4), round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]
    json.dump(out, open(os.path.join(FINDINGS, 'DEMO/D_counterfactual_circling.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
