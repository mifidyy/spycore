"""M5 exit test: do the sim's main conclusions survive when the opponent's response parameters come from real victims (family 'fitted') instead of my priors ('gain')?"""
import os
import json, numpy as np
from sim import runner as R, env as E, amodels as AM
from demo.fit_B import main as _  # noqa  (ensures module importable)
from spycore.paths import FINDINGS

def boot(a, b, B=300, seed=0):
    rng = np.random.default_rng(seed); d = a.astype(float) - b.astype(float); n = len(d)
    bs = [d[rng.integers(0, n, n)].mean() for _ in range(B)]
    return [float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]

def opt_params(N):
    d = json.load(open(os.path.join(FINDINGS, 'P4/p4_results.json')))['optimised']['worst_case']['params']
    d = {k: (1e9 if v == 'disabled' else v) for k, v in d.items()}
    return AM.default_A_params(N, **d)

def main(N=2500):
    out = {}
    for fam in ['gain', 'fitted']:
        res = {}
        succ = {}
        for st, kw in dict(direct=dict(A_name='direct'), const_lateral=dict(A_name='const_lateral', A_kw=dict(p_th=0.5)), alt_feint=dict(A_name='alt_feint', A_kw=dict(p_th=0.5)),
                           second_guess=dict(A_name='second_guess', A_kw=dict(p_th=0.5)), optimised_P4=dict(A_params=opt_params(N))).items():
            r = R.run_batch(N, 777, B_family=fam, env_kw=dict(T=8.0), **kw)
            s = R.summarize(r, 0.25)
            succ[st] = r['outcome'] == E.OUT_SUCCESS
            res[st] = dict(success=s['success'], value_c025=s['value'], hit_angle_fail=s['hit_angle_fail'], miss=s['miss'], timeout=s['timeout'], p_open=float(np.mean(r['first_open'] >= 0)))
        res['paired_vs_const_lateral'] = {st: boot(succ[st], succ['const_lateral']) for st in succ if st != 'const_lateral'}
        out[fam] = res
    json.dump(out, open(os.path.join(FINDINGS, 'DEMO/m5_conclusions.json'), 'w'), indent=1)
    for fam in out:
        print(fam, {k: round(v['success'], 3) for k, v in out[fam].items() if isinstance(v, dict) and 'success' in v})
        print('   paired vs const_lateral', {k: [round(x, 3) for x in v] for k, v in out[fam]['paired_vs_const_lateral'].items()})

if __name__ == '__main__':
    main()
