"""E6 — vertical play with the z-layer: ledges (stairs/drops), a ducking attacker, and an airborne (jumping) victim, against opponents fitted to real victims.
Strategies are the 2-D ones plus automatic pitch aim; nothing is re-optimised for the vertical cases (this measures how far the flat conclusions travel)."""
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sim import runner as R, env as E, bmodels as BM, amodels as AM, scenarios as SC

SUB = 'E6'


class BJump(BM.BCtrl):
    """B jumps once at a random time in [2, 6] s (airborne ~0.72 s: velocity can then change laterally by at most the 30 u/s air cap)."""
    def __init__(self, P, N, rng, dt=0.015):
        super().__init__(P, N, rng, dt)
        self.tj = np.rint(rng.uniform(2.0, 6.0, N) / dt).astype(int)

    def act(self, env):
        out = super().act(env)
        out['jump'] = env.t == self.tj
        return out


def run_case(name, strat, N, seed, floor=(0.0, 0.0), duck=(False, False), jumper=False):
    rng = np.random.default_rng(seed)
    kw = dict(use_z=True, floor_z=floor, duck=duck, T=8.0)
    ek = dict(R.DEFAULT_ENV); ek.update(kw)
    env = E.Env(N, walls=SC.open_arena(N), seed=seed, **ek)
    Bp = BM.sample_B_params(N, rng, 'fitted')
    Ap = AM.make_baseline(strat, N, **({} if strat == 'direct' else dict(p_th=0.5)))
    pA, yA, pB, yB = SC.initial_open(N, rng, R0=350.0)
    env.reset(pA, yA, pB, yB)
    ca = AM.ACtrl(Ap, N, rng, tau=0.2, aim_sigma_deg=0.5)
    cb = (BJump if jumper else BM.BCtrl)(Bp, N, rng)
    res = env.run(ca, cb)
    return R.summarize(res, 0.25), res


def run(quick=False):
    N = 600 if quick else 1500
    cases = {'flat': {}, 'A on ledge +40': dict(floor=(40.0, 0.0)), 'A on ledge +80': dict(floor=(80.0, 0.0)), 'B on ledge +60 (A below)': dict(floor=(0.0, 60.0)),
             'A ducking': dict(duck=(True, False)), 'B jumps once': dict(jumper=True)}
    out = {}
    for cn, kw in cases.items():
        out[cn] = {}
        for st in ['direct', 'const_lateral', 'second_guess']:
            s, res = run_case(cn, st, N, 4242, **kw)
            out[cn][st] = dict(success=s['success'], miss=s['miss'], hit_angle_fail=s['hit_angle_fail'], timeout=s['timeout'], p_open=float(np.mean(res['first_open'] >= 0)))
    R.save_json(out, 'e6_results.json', SUB)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.25
    for j, st in enumerate(['direct', 'const_lateral', 'second_guess']):
        ax.bar(np.arange(len(cases)) + (j - 1) * w, [out[c][st]['success'] for c in cases], w, label=st)
    ax.set_xticks(range(len(cases))); ax.set_xticklabels(list(cases), rotation=20, fontsize=8); ax.set_ylabel('P(success) vs fitted victims'); ax.legend(); ax.set_title('z-layer: how far do the flat conclusions travel?')
    plt.tight_layout(); plt.savefig(R.figpath(SUB, 'e6_vertical.png'), dpi=85); plt.close()
    flat = out['flat']['second_guess']['success']
    out['verdict'] = {
        'E6a second-guess still best (or tied best) in every vertical case': dict(passed=bool(all(out[c]['second_guess']['success'] >= max(out[c][s]['success'] for s in ('direct', 'const_lateral')) - 0.005 for c in cases)), label='SIM (opponents fitted to real victims; z-layer ported from SDK constants)'),
        'E6b a ledge offset of 80 u cuts second-guess success by > 30 % vs flat': dict(passed=bool(out['A on ledge +80']['second_guess']['success'] < 0.7 * flat), flat=flat, ledge80=out['A on ledge +80']['second_guess']['success'], label='SIM'),
        'E6c a jumping victim is easier to stab than a grounded one (it cannot steer laterally)': dict(passed=bool(out['B jumps once']['second_guess']['success'] > flat), flat=flat, jumps=out['B jumps once']['second_guess']['success'], label='SIM-BY-CONSTRUCTION of the ported air control; the victim jumps once at random and the attacker does not time its strike to the jump'),
    }
    R.save_json(out, 'e6_results.json', SUB)
    return out


if __name__ == '__main__':
    r = run(quick=True)
    for c in r:
        if c != 'verdict':
            print(c, {s: round(v['success'], 3) for s, v in r[c].items()})
    for k, v in r['verdict'].items():
        print(k, '->', v['passed'])
