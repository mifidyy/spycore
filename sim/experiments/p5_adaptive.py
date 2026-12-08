"""Phase 5 — adaptive opponents. (a) B that suppresses its response to a repeated feint after being fooled, (b) B that switches control mode mid-encounter,
(c) B that picks a best response from a small menu per encounter. Every A strategy is re-evaluated; rules that only work on non-adaptive B are downgraded."""
import numpy as np, json, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sim import runner as R, env as E, bmodels as BM, amodels as AM
from sim.core import wrap
from sim import bmodels
from sim.experiments import p4_discovery as P4

SUB = 'P5'


class BFoolSuppress(BM.BCtrl):
    """(a) After being 'fooled' (large tracking error right after A reversed its lateral direction) B widens its dead zone for subsequent small lateral changes."""
    def __init__(self, P, N, rng, dt=0.015, extra_dz=14.0, theta_fool_deg=22.0):
        super().__init__(P, N, rng, dt)
        self.base_dz = P['dz'].copy()
        self.extra = extra_dz
        self.th = np.radians(theta_fool_deg)
        self.fooled = np.zeros(N)
        self.last_sign = np.zeros(N)
        self.last_rev_t = np.full(N, -999)
        self.last_fool_t = np.full(N, -999)

    def act(self, env):
        N, dt, t = self.N, env.dt, env.t
        per = self.per
        # A's tangential direction as seen by B
        if per.seen_any.any():
            rel = per.belief - env.pos[:, 1]
            u = rel / np.maximum(np.linalg.norm(rel, axis=1), 1e-6)[:, None]
            tang = per.belief_vel[:, 0] * (-u[:, 1]) + per.belief_vel[:, 1] * u[:, 0]
            sgn = np.where(np.abs(tang) > 40.0, np.sign(tang), self.last_sign)
            rev = (sgn != self.last_sign) & (self.last_sign != 0)
            self.last_rev_t = np.where(rev, t, self.last_rev_t)
            self.last_sign = sgn
            e = np.abs(wrap(np.arctan2(rel[:, 1], rel[:, 0]) - self.yloc)) if self.yloc is not None else np.zeros(N)
            fooled_now = ((t - self.last_rev_t) * dt < 0.6) & (e > self.th) & ((t - self.last_fool_t) * dt > 0.8)
            self.fooled += fooled_now
            self.last_fool_t = np.where(fooled_now, t, self.last_fool_t)
        self.P['dz'] = self.base_dz + self.extra * np.minimum(self.fooled, 3)
        return super().act(env)


class BFoolAttend(BFoolSuppress):
    """(a') after being fooled B 'wakes up': its effective delay shrinks (x0.7 per fooling, floor 0.45) and gain goes to 1 (a stronger adaptation than only widening the dead zone)."""
    def __init__(self, P, N, rng, dt=0.015):
        super().__init__(P, N, rng, dt, extra_dz=0.0)
        self.base_tau = self.per.tau.copy()
        self.base_kr = P['kr'].copy()

    def act(self, env):
        f = np.minimum(self.fooled, 2)
        self.per.tau = self.base_tau * np.maximum(0.7 ** f, 0.45)
        self.P['kr'] = np.where(self.fooled > 0, 1.0, self.base_kr)
        return super().act(env)


class BModeSwitch(BM.BCtrl):
    """(b) at a random time in [2,5] s B switches its control mode (movement pattern, gains)."""
    KEYS = ['spat', 'fpat', 'kr', 'kt', 'dz', 'H', 'over', 'r_hold']

    def __init__(self, P, N, rng, dt=0.015):
        super().__init__(P, N, rng, dt)
        P2 = BM.sample_B_params(N, np.random.default_rng(int(rng.integers(1 << 30))), P['family'])
        self.P2 = {k: P2[k] for k in self.KEYS}
        self.t_sw = np.rint(rng.uniform(2.0, 5.0, N) / dt).astype(int)

    def act(self, env):
        sw = env.t == self.t_sw
        if sw.any():
            for k in self.KEYS:
                self.P[k] = np.where(sw, self.P2[k], self.P[k])
        return super().act(env)


class BMenu(BM.BCtrl):
    """(c) B tries each of 3 STRONG presets for 1.5 s (fast reaction, look-ahead, full gain), measures 'threat' (fraction of time A sits beyond 60 deg of bearing,
    i.e. toward B's flank/rear, or closer than 90 u), then commits to the least-threatening preset. (First version used weak presets and made A *better* off;
    replaced after seeing that: a stress test must be at least as strong as the population.)"""
    PRESETS = [dict(spat=0, fpat=0, kr=1.0, over=0.1, dz=0.0, H=0.25, kt=0.0, tau_scale=0.7),                            # fast rotate-tracker with look-ahead, standing
               dict(spat=1, fpat=2, kr=1.0, over=0.0, dz=2.0, H=0.2, kt=1.0, dzt=2.0, r_hold=130.0, tau_scale=0.7),      # strafe-aligner + full-gain rotation, range hold
               dict(spat=3, fpat=3, kr=1.0, over=0.0, dz=1.0, H=0.25, kt=0.0, tau_scale=0.7)]                            # retreating orbiter with look-ahead

    def __init__(self, P, N, rng, dt=0.015, W=1.5):
        super().__init__(P, N, rng, dt)
        self.W = int(W / dt)
        self.threat = np.zeros((N, 3))
        self.base_tau = self.per.tau.copy()

    def _apply(self, idx):
        for k in ['spat', 'fpat', 'kr', 'over', 'dz', 'H', 'kt', 'dzt', 'r_hold']:
            base = np.asarray(self.P[k], float)
            vals = np.array([pr.get(k, np.nan) for pr in self.PRESETS], float)
            v = vals[idx]
            self.P[k] = np.where(np.isnan(v), base, v)
            if k in ('spat', 'fpat'):
                self.P[k] = self.P[k].astype(int)
        sc = np.array([pr.get('tau_scale', 1.0) for pr in self.PRESETS])[idx]
        self.per.tau = self.base_tau * sc

    def act(self, env):
        t = env.t
        w = t // self.W
        if w < 3:
            idx = np.full(self.N, w)
        else:
            idx = np.argmin(self.threat, axis=1)
        self._apply(idx)
        out = super().act(env)
        if t // self.W < 3:
            rel = env.pos[:, 0] - env.pos[:, 1]
            bearing = np.abs(wrap(np.arctan2(rel[:, 1], rel[:, 0]) - self.yloc))
            thr = (bearing > np.radians(60)) | (np.linalg.norm(rel, axis=1) < 90)
            self.threat[:, t // self.W] += thr & ~env.done
        return out


FAMILIES = {'non_adaptive': BM.BCtrl, 'fool_suppress': BFoolSuppress, 'fool_attend': BFoolAttend, 'mode_switch': BModeSwitch, 'menu': BMenu}


def run_with(ctrl_cls, fam, N, seed, A_name=None, A_kw=None, A_params=None, T=8.0):
    from sim import scenarios as SC
    rng = np.random.default_rng(seed)
    env = E.Env(N, walls=SC.open_arena(N), seed=seed, T=T, **{k: v for k, v in R.DEFAULT_ENV.items() if k not in ('T',)})
    Bp = BM.sample_B_params(N, rng, fam)
    Ap = A_params if A_params is not None else AM.make_baseline(A_name, N, **(A_kw or {}))
    pA, yA, pB, yB = SC.initial_open(N, rng, R0=350.0)
    env.reset(pA, yA, pB, yB)
    ca = AM.ACtrl(Ap, N, rng, tau=0.2, aim_sigma_deg=0.5)
    cb = ctrl_cls(Bp, N, rng)
    res = env.run(ca, cb)
    res['fooled'] = getattr(cb, 'fooled', None)
    return res


def opt_params(N):
    f = os.path.join(R.OUTDIR, 'P4', 'p4_results.json')
    if os.path.exists(f):
        d = json.load(open(f))['optimised']['worst_case']['params']
        d = {k: (1e9 if v == 'disabled' else v) for k, v in d.items()}
        return AM.default_A_params(N, **d)
    return AM.default_A_params(N, th_flip=1e9)


def run(quick=False):
    n = 600 if quick else 1500
    out = {'table': {}}
    strategies = {'direct': dict(A_name='direct'), 'const_lateral': dict(A_name='const_lateral', A_kw=dict(p_th=0.5)),
                  'alt_feint': dict(A_name='alt_feint', A_kw=dict(p_th=0.5)), 'second_guess': dict(A_name='second_guess', A_kw=dict(p_th=0.5)),
                  'optimised(P4 worst-case)': dict(A_params=opt_params(n))}
    for fam in ['gain', 'pattern']:
        for bname, cls in FAMILIES.items():
            for sn, kw in strategies.items():
                res = run_with(cls, fam, n, 11000, **kw)
                s = R.summarize(res, 0.25)
                out['table'][f'{fam}|{bname}|{sn}'] = dict(success=s['success'], value=s['value'], attempts=s['attempts'], timeout=s['timeout'],
                                                           success_ci=s['success_ci'])
    T = out['table']
    drops = {}
    for fam in ['gain', 'pattern']:
        for sn in strategies:
            base = T[f'{fam}|non_adaptive|{sn}']['success']
            for bname in ['fool_suppress', 'fool_attend', 'mode_switch', 'menu']:
                cur = T[f'{fam}|{bname}|{sn}']['success']
                drops[f'{fam}|{bname}|{sn}'] = dict(non_adaptive=base, adaptive=cur, ratio=(cur / base if base > 0 else float('nan')))
    out['robustness'] = drops
    verdicts = {}
    for sn in strategies:
        ratios = [drops[f'{f}|{b}|{sn}']['ratio'] for f in ['gain', 'pattern'] for b in ['fool_suppress', 'fool_attend', 'mode_switch', 'menu']]
        worst = float(np.nanmin(ratios))
        verdicts[sn] = dict(worst_ratio=worst, status='holds (>=0.8 of non-adaptive in all adaptive variants)' if worst >= 0.8 else ('downgraded (0.5-0.8)' if worst >= 0.5 else 'dropped (<0.5 in at least one adaptive variant)'))
    out['rule_status'] = verdicts
    # specific: alt_feint (repeated feint) vs fool-suppress
    out['verdict'] = {
        'P5a repeated naive feints lose effectiveness against a B that suppresses its response after being fooled': dict(
            passed=bool(all(T[f'{f}|fool_suppress|alt_feint']['success'] < T[f'{f}|non_adaptive|alt_feint']['success'] for f in ['gain', 'pattern'])),
            detail={f: (T[f'{f}|non_adaptive|alt_feint']['success'], T[f'{f}|fool_suppress|alt_feint']['success']) for f in ['gain', 'pattern']}, label='SIM-BY-CONSTRUCTION (B adaptation is my construction)'),
        'P5b the optimised (P4) A retains >=0.8 of its non-adaptive success against all adaptive B variants': dict(
            passed=bool(verdicts['optimised(P4 worst-case)']['worst_ratio'] >= 0.8), detail=verdicts['optimised(P4 worst-case)'], label='SIM-SUPPORTED if pass (3 adaptive structures x 2 families)'),
    }
    R.save_json(out, 'p5_results.json', SUB)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for k, fam in enumerate(['gain', 'pattern']):
        for j, bname in enumerate(FAMILIES):
            ax[k].bar(np.arange(len(strategies)) + (j - 2) * 0.16, [T[f'{fam}|{bname}|{sn}']['success'] for sn in strategies], 0.16, label=bname)
        ax[k].set_xticks(range(len(strategies))); ax[k].set_xticklabels(list(strategies), rotation=20, fontsize=7); ax[k].set_title(f'{fam}: P(success) vs adaptive B'); ax[k].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(R.figpath(SUB, 'p5_adaptive.png'), dpi=80); plt.close()
    return out


if __name__ == '__main__':
    r = run(quick=True)
    for k, v in r['rule_status'].items():
        print(k, v)
    for k, v in r['verdict'].items():
        print(k, '->', 'PASS' if v['passed'] else 'FAIL')
