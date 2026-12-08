"""E5 — corners, corridors, occlusion. Walls change (i) whether B sees A (FOV+LOS+memory) and (ii) A's/B's movement freedom.
Tests H6: constrained environments improve A's ability to predict B / A's success; plus the effect of B's memory time and of a waiting (ambush) A."""
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sim import runner as R, env as E

SUB = 'E5'
FAMS = ['gain', 'pattern', 'fsm']
SCENS = [('open', {}), ('corner', {}), ('corridor', dict(width=300.0)), ('corridor', dict(width=160.0))]


def label(sc):
    return sc[0] + (f"{int(sc[1]['width'])}" if 'width' in sc[1] else '')


def run(quick=False):
    n = 500 if quick else 1200
    out = {'table': {}}
    STR = {'direct': dict(A_name='direct'), 'const_lateral': dict(A_name='const_lateral', A_kw=dict(p_th=0.5, r_orb=80, r_app=200)),
           'second_guess': dict(A_name='second_guess', A_kw=dict(p_th=0.5, r_orb=80, r_app=200)),
           'param': dict(A_name='param', A_kw=dict(p_th=0.5, r_orb=80, r_app=200)),
           'waiter': dict(A_name='param', A_kw=dict(p_th=0.5, r_orb=80, r_app=160, wait=1.0))}
    for sc in SCENS:
        lab = label(sc)
        for fam in FAMS:
            for st, kw in STR.items():
                res = R.run_batch(n, 900, B_family=fam, scenario=sc[0], scen_kw=sc[1], env_kw=dict(T=8.0), R0=300.0, **kw)
                s = R.summarize(res)
                out['table'][f'{lab}|{fam}|{st}'] = dict(success=s['success'], value=s['value'], timeout=s['timeout'], p_open=float(np.mean(res['first_open'] >= 0)),
                                                         B_visible_frac=float(np.mean(res['B_vis_frac'])), pred_err_03s=float(np.median(res['pred_err'][res['pred_err'] > 0])) if (res['pred_err'] > 0).any() else float('nan'))
    # memory sweep in corner (B's T_mem)
    mem = {}
    for tm in (0.0, 0.5, 1.0, 2.0, 4.0):
        res = R.run_batch(n, 901, B_family='gain', scenario='corner', env_kw=dict(T=8.0), A_name='param', A_kw=dict(p_th=0.5, r_orb=80, r_app=200), B_fixed=dict(T_mem=tm))
        s = R.summarize(res)
        mem[str(tm)] = dict(success=s['success'], value=s['value'], p_open=float(np.mean(res['first_open'] >= 0)), B_visible_frac=float(np.mean(res['B_vis_frac'])))
    out['B_memory_sweep_corner'] = mem
    T = out['table']
    labs = [label(sc) for sc in SCENS]
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    for ax, key, title in zip(axs, ['success', 'p_open', 'pred_err_03s'], ['P(success), param strategy', 'P(true opening occurs), param', 'median error of A\'s 0.3 s B-position prediction (u)']):
        for fam in FAMS:
            ax.plot(range(len(labs)), [T[f'{l}|{fam}|param'][key] for l in labs], 'o-', label=fam)
        ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs); ax.set_title(title); ax.legend()
    plt.tight_layout(); plt.savefig(R.figpath(SUB, 'e5_environment.png'), dpi=85); plt.close()
    # verdicts
    def avg(lab, st, key):
        return float(np.mean([T[f'{lab}|{f}|{st}'][key] for f in FAMS]))
    out['verdict'] = {
        'H6 constrained geometry (corridor 160) lowers A\'s prediction error of B vs open arena': dict(
            passed=bool(avg('corridor160', 'param', 'pred_err_03s') < avg('open', 'param', 'pred_err_03s')),
            open=avg('open', 'param', 'pred_err_03s'), corridor160=avg('corridor160', 'param', 'pred_err_03s'), label='SIM (partly by construction: walls clip B\'s motion)'),
        'H6b constrained geometry raises A\'s success vs open arena (param strategy, mean over families)': dict(
            passed=bool(avg('corridor160', 'param', 'success') > avg('open', 'param', 'success')),
            open=avg('open', 'param', 'success'), corridor160=avg('corridor160', 'param', 'success'), corridor300=avg('corridor300', 'param', 'success'), label='SIM-SUPPORTED if holds in all 3 B families'),
        'H6c occlusion (corner) reduces B\'s visibility of A and raises P(opening) vs open': dict(
            passed=bool(avg('corner', 'param', 'B_visible_frac') < avg('open', 'param', 'B_visible_frac') and avg('corner', 'param', 'p_open') > avg('open', 'param', 'p_open')),
            vis_open=avg('open', 'param', 'B_visible_frac'), vis_corner=avg('corner', 'param', 'B_visible_frac'), popen_open=avg('open', 'param', 'p_open'), popen_corner=avg('corner', 'param', 'p_open'), label='SIM'),
        'H6d B memory matters at a corner (success drops as T_mem grows)': dict(passed=bool(mem['4.0']['success'] < mem['0.0']['success']), detail=mem, label='SIM-BY-CONSTRUCTION (B memory is built into the controller)'),
        'H6e a waiting (ambush) A beats an approaching A in the corner scenario': dict(
            passed=bool(avg('corner', 'waiter', 'success') > avg('corner', 'param', 'success')), waiter=avg('corner', 'waiter', 'success'), param=avg('corner', 'param', 'success'), label='SIM (model-dependent)'),
    }
    R.save_json(out, 'e5_results.json', SUB)
    return out


if __name__ == '__main__':
    r = run(quick=True)
    for k, v in r['verdict'].items():
        print(k, '->', 'PASS' if v['passed'] else 'FAIL', {a: b for a, b in v.items() if a not in ('passed', 'label', 'detail')})
