"""runner.py — standard configuration + helpers to run a batch of episodes and summarise (success, failure parts, value, worst-case)."""
import json, os
import numpy as np
from . import env as E, bmodels as BM, amodels as AM, scenarios as SC

from spycore.paths import FINDINGS as OUTDIR   # generated results (spycore/paths.py)

# Layer-2 default profile (see profile_real.yaml; speeds are swept, 300 is only a sweep centre)
DEFAULT_ENV = dict(dt=0.015, T=10.0, M=(300.0, 300.0), L_out=(0.03, 0.03), L_in=(0.03, 0.03), lerp=(0.1, 0.1),
                   width_scale=1.0, cooldown=0.8, b_attacks=False, rewind_facing=False, geom_scale=1.0)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(c - h, 0.0), min(c + h, 1.0))


def run_batch(N, seed, B_family='gain', A_name='param', A_kw=None, env_kw=None, B_fixed=None, A_ctrl_kw=None, scenario='open',
              R0=350.0, A_bearing=60.0, B_params=None, scen_kw=None, return_ctrl=False, tau_range=(0.12, 0.30), A_params=None):
    rng = np.random.default_rng(seed)
    ek = dict(DEFAULT_ENV)
    if env_kw:
        ek.update(env_kw)
    sk = scen_kw or {}
    if scenario == 'open':
        walls = SC.open_arena(N)
    elif scenario == 'corner':
        walls = SC.corner(N, **sk)
    elif scenario == 'corridor':
        walls = SC.corridor(N, **sk)
    else:
        walls = scenario
    env = E.Env(N, walls=walls, seed=seed, **ek)
    Bp = B_params if B_params is not None else BM.sample_B_params(N, rng, B_family, fixed=B_fixed, tau_range=tau_range)
    Ap = A_params if A_params is not None else AM.make_baseline(A_name, N, **(A_kw or {}))
    if scenario == 'corridor':
        pA, yA, pB, yB = _corridor_init(N, rng, R0, sk)
    elif scenario == 'corner':
        pA, yA, pB, yB = _corner_init(N, rng)
    else:
        pA, yA, pB, yB = SC.initial_open(N, rng, R0=R0, A_bearing_range_deg=A_bearing)
    env.reset(pA, yA, pB, yB)
    ck = dict(tau=0.2, aim_sigma_deg=0.5)
    if A_ctrl_kw:
        ck.update(A_ctrl_kw)
    ca = AM.ACtrl(Ap, N, rng, **ck)
    cb = BM.BCtrl(Bp, N, rng)
    res = env.run(ca, cb)
    res['phat'] = ca.phat_at_strike.copy()
    res['B_vis_frac'] = cb.vis_ticks / np.maximum(cb.live_ticks, 1)
    res['pred_err'] = ca.pe_sum / np.maximum(ca.pe_n, 1) if hasattr(ca, 'pe_sum') else np.zeros(N)
    res['feat'] = getattr(ca, 'feat', None)
    res['Bp'] = Bp
    res['Ap'] = Ap
    res['M'] = env.M.copy()
    if return_ctrl:
        return res, env, ca, cb
    return res


def _corner_init(N, rng):
    pB = np.stack([rng.uniform(-260, -140, N), rng.uniform(-120, 120, N)], axis=1)
    pA = np.stack([rng.uniform(230, 350, N), rng.uniform(-160, 160, N)], axis=1)
    yA = np.arctan2(pB[:, 1] - pA[:, 1], pB[:, 0] - pA[:, 0])
    yB = np.arctan2(pA[:, 1] - pB[:, 1], pA[:, 0] - pB[:, 0]) + np.radians(rng.normal(0, 10, N))
    return pA, yA, pB, yB


def _corridor_init(N, rng, R0, sk):
    pB = np.stack([rng.uniform(-100, 100, N), rng.uniform(-30, 30, N)], axis=1)
    pA = pB + np.array([R0, 0.0]) * np.where(rng.random(N) < 0.5, 1, -1)[:, None] + np.stack([np.zeros(N), rng.uniform(-30, 30, N)], axis=1)
    pA[:, 0] = np.clip(pA[:, 0], -650, 650)
    yA = np.arctan2(pB[:, 1] - pA[:, 1], pB[:, 0] - pA[:, 0])
    yB = np.arctan2(pA[:, 1] - pB[:, 1], pA[:, 0] - pB[:, 0]) + np.radians(rng.normal(0, 10, N))
    return pA, yA, pB, yB


def summarize(res, c=1.0, mask=None):
    oc = res['outcome']
    if mask is not None:
        oc = oc[mask]
    n = len(oc)
    ns = int((oc == E.OUT_SUCCESS).sum())
    nf = int((oc == E.OUT_HIT_ANGLE_FAIL).sum())
    nm = int((oc == E.OUT_MISS).sum())
    nab = int((oc == E.OUT_A_HIT).sum())
    nto = int((oc == E.OUT_RUNNING).sum())
    att = ns + nf + nm
    p, lo, hi = wilson(ns, n)
    return dict(n=n, success=ns / n, success_ci=(lo, hi), hit_angle_fail=nf / n, miss=nm / n, timeout=nto / n, A_hit=nab / n,
                attempts=att / n, value=(ns - c * (nf + nm + nab)) / n, precision=(ns / att if att else float('nan')))


def stratified_worst(res, key_fn, nbins=5, min_n=30, c=1.0):
    """worst-case over the B population: success rate within quantile bins of a B-parameter; returns min cell + CVaR-like mean of worst 20%."""
    v = key_fn(res)
    qs = np.quantile(v, np.linspace(0, 1, nbins + 1))
    out = []
    for i in range(nbins):
        m = (v >= qs[i]) & (v <= qs[i + 1]) if i == nbins - 1 else (v >= qs[i]) & (v < qs[i + 1])
        if m.sum() >= min_n:
            out.append(summarize(res, c, m)['success'])
    return dict(min_cell=float(min(out)) if out else float('nan'), cells=[float(x) for x in out])


def save_json(obj, name, sub):
    d = os.path.join(OUTDIR, sub)
    os.makedirs(d, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(os.path.join(d, name), 'w') as f:
        json.dump(obj, f, indent=1, default=conv)


def figpath(sub, name):
    d = os.path.join(OUTDIR, sub)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)
