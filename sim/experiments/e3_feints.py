"""E3 — feints, commitment, look-ahead exploitation vs baselines (direct approach, constant lateral motion, naive alternating feints, second-guessing).
Paired design: same seed => same B parameters and initial conditions across strategies. Reports success, failure parts, cost-adjusted value,
time to opening, opening duration, calibration, worst-case over the B population; H3/H4/H5 verdicts."""
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sim import runner as R, env as E

SUB = 'E3'
FAMS = ['gain', 'fsm', 'pattern', 'mpc']
STRATS = ['direct', 'const_lateral', 'alt_feint', 'second_guess', 'param']
PTH = 0.5


def boot_diff(a, b, B=400, seed=0):
    rng = np.random.default_rng(seed)
    d = a.astype(float) - b.astype(float)
    n = len(d)
    bs = [d[rng.integers(0, n, n)].mean() for _ in range(B)]
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def run(quick=False):
    n = 700 if quick else 1500
    nm = 300 if quick else 600
    out = {'strategies': {}, 'paired': {}}
    store = {}
    for fam in FAMS:
        N = nm if fam == 'mpc' else n
        for st in STRATS:
            kw = {} if st == 'direct' else dict(p_th=PTH)
            res = R.run_batch(N, 100, B_family=fam, A_name=st, A_kw=kw)
            store[(fam, st)] = res
            summ = R.summarize(res)
            med_open = float(np.median(res['first_open'][res['first_open'] >= 0] * 0.015)) if (res['first_open'] >= 0).any() else float('nan')
            dur = float(np.mean(res['max_run'][res['first_open'] >= 0] * 0.015)) if (res['first_open'] >= 0).any() else float('nan')
            tau = res['Bp']['tau']
            wc = R.stratified_worst(res, lambda r: r['Bp']['tau'], nbins=4, min_n=30)
            summ.update(time_to_first_opening_s=med_open, mean_opening_duration_s=dur, frac_with_opening=float(np.mean(res['first_open'] >= 0)),
                        worst_tau_cell_success=wc['min_cell'], exposure_s=float(np.mean(res['exposure']) * 0.015))
            out['strategies'][f'{fam}/{st}'] = summ
    # pooled across families (equal weights)
    pooled = {}
    for st in STRATS:
        succ = np.mean([out['strategies'][f'{f}/{st}']['success'] for f in FAMS])
        val = np.mean([out['strategies'][f'{f}/{st}']['value'] for f in FAMS])
        worst_fam = min(out['strategies'][f'{f}/{st}']['success'] for f in FAMS)
        pooled[st] = dict(success=float(succ), value=float(val), worst_family_success=float(worst_fam),
                          worst_tau_cell=float(min(out['strategies'][f'{f}/{st}']['worst_tau_cell_success'] for f in FAMS)))
    out['pooled'] = pooled

    # ---- H3: feint advantage (alt_feint, n=2 param) over constant lateral, paired, by B parameter
    paired = {}
    for fam in FAMS:
        o = {}
        for st in ['alt_feint', 'param', 'second_guess', 'direct']:
            a = store[(fam, st)]['outcome'] == E.OUT_SUCCESS
            b = store[(fam, 'const_lateral')]['outcome'] == E.OUT_SUCCESS
            o[st + '_minus_const_lateral'] = boot_diff(a, b)
        paired[fam] = o
    out['paired'] = paired
    # feint advantage by B dead zone / tau / overshoot quartiles (gain family)
    gain_alt = store[('gain', 'alt_feint')]['outcome'] == E.OUT_SUCCESS
    gain_const = store[('gain', 'const_lateral')]['outcome'] == E.OUT_SUCCESS
    Bp = store[('gain', 'alt_feint')]['Bp']
    adv = {}
    for key, lab in [('dz', 'dead zone (deg)'), ('tau', 'delay τ (s)'), ('over', 'overshoot'), ('H', 'look-ahead H (s)'), ('sigma', 'aim noise (deg)'), ('kr', 'rotation gain')]:
        v = Bp[key]
        qs = np.quantile(v, [0, .25, .5, .75, 1.0])
        cells = []
        for i in range(4):
            m = (v >= qs[i]) & (v <= qs[i + 1])
            cells.append(dict(range=[float(qs[i]), float(qs[i + 1])], adv=boot_diff(gain_alt[m], gain_const[m])))
        adv[lab] = cells
    out['feint_advantage_by_B_param_gain'] = adv
    # ---- H4 commitment: param with commit rule vs same without commit rule (th_commit=inf, n_feint=2)
    h4 = {}
    for fam in ['gain', 'pattern']:
        N = n
        base = R.run_batch(N, 100, B_family=fam, A_name='param', A_kw=dict(p_th=PTH, th_commit=1e9))
        com = store[(fam, 'param')]
        h4[fam] = boot_diff(com['outcome'] == E.OUT_SUCCESS, base['outcome'] == E.OUT_SUCCESS)
    out['commit_rule_advantage'] = h4
    # ---- H5 look-ahead: success of strategies by B look-ahead H quartile (gain family)
    la = {}
    for st in ['const_lateral', 'second_guess', 'alt_feint']:
        res = store[('gain', st)]
        v = res['Bp']['H']; qs = np.quantile(v, [0, .25, .5, .75, 1.0])
        la[st] = [float(np.mean((res['outcome'] == E.OUT_SUCCESS)[(v >= qs[i]) & (v <= qs[i + 1])])) for i in range(4)]
    out['success_by_B_lookahead_quartile_gain'] = la
    # ---- calibration for param strategy (pooled)
    ph, ok = [], []
    for fam in FAMS:
        res = store[(fam, 'param')]
        m = np.isfinite(res['phat']) & (res['outcome'] > 0)
        ph.append(res['phat'][m]); ok.append((res['outcome'][m] == E.OUT_SUCCESS))
    ph = np.concatenate(ph); ok = np.concatenate(ok)
    bins = np.linspace(0, 1, 6)
    cal = []
    for i in range(5):
        m = (ph >= bins[i]) & (ph < bins[i + 1] + (1e-9 if i == 4 else 0))
        cal.append(dict(bin=[float(bins[i]), float(bins[i + 1])], n=int(m.sum()), predicted=float(ph[m].mean()) if m.sum() else None, observed=float(ok[m].mean()) if m.sum() else None))
    out['calibration_param_strategy'] = cal
    # ---- p_th sensitivity
    sens = {}
    for pth in (0.2, 0.5, 0.8):
        res = R.run_batch(n, 100, B_family='gain', A_name='param', A_kw=dict(p_th=pth))
        s = R.summarize(res); sens[str(pth)] = dict(success=s['success'], value=s['value'], attempts=s['attempts'], precision=s['precision'], timeout=s['timeout'])
    out['p_th_sensitivity_gain'] = sens
    # ---- figures
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    w = 0.16
    for j, st in enumerate(STRATS):
        axs[0].bar(np.arange(len(FAMS)) + (j - 2) * w, [out['strategies'][f'{f}/{st}']['success'] for f in FAMS], w, label=st)
    axs[0].set_xticks(range(len(FAMS))); axs[0].set_xticklabels(FAMS); axs[0].set_ylabel('P(success) per episode'); axs[0].legend(fontsize=8); axs[0].set_title('E3: A strategies vs B families (same B draws)')
    for j, st in enumerate(STRATS):
        axs[1].bar(np.arange(len(FAMS)) + (j - 2) * w, [out['strategies'][f'{f}/{st}']['value'] for f in FAMS], w, label=st)
    axs[1].set_xticks(range(len(FAMS))); axs[1].set_xticklabels(FAMS); axs[1].set_ylabel('value = P(succ) − 1.0·P(failed attempt)'); axs[1].axhline(0, color='k', lw=.5); axs[1].set_title('cost-adjusted value')
    c = [x for x in cal if x['n']]
    axs[2].plot([x['predicted'] for x in c], [x['observed'] for x in c], 'o-'); axs[2].plot([0, 1], [0, 1], 'k--'); axs[2].set_xlabel('A estimated P(success)'); axs[2].set_ylabel('observed success rate given attempt')
    axs[2].set_title('confidence calibration (param strategy)')
    plt.tight_layout(); plt.savefig(R.figpath(SUB, 'e3_strategies.png'), dpi=85); plt.close()
    fig, axs = plt.subplots(1, 4, figsize=(18, 4))
    for ax, lab in zip(axs, ['dead zone (deg)', 'delay τ (s)', 'overshoot', 'look-ahead H (s)']):
        cells = adv[lab]
        ax.errorbar(range(4), [c['adv'][0] for c in cells], yerr=[[c['adv'][0] - c['adv'][1] for c in cells], [c['adv'][2] - c['adv'][0] for c in cells]], fmt='o-')
        ax.axhline(0, color='k', lw=.5); ax.set_xticks(range(4)); ax.set_xticklabels([f"{c['range'][0]:.2f}–{c['range'][1]:.2f}" for c in cells], fontsize=7)
        ax.set_title(f'alt-feint minus const-lateral\nby B {lab} quartile'); ax.set_ylabel('Δ P(success)')
    plt.tight_layout(); plt.savefig(R.figpath(SUB, 'e3_feint_advantage.png'), dpi=85); plt.close()

    # ---- verdicts
    alt_vs = [paired[f]['alt_feint_minus_const_lateral'] for f in FAMS]
    feint_helps = sum(1 for x in alt_vs if x[1] > 0)
    feint_hurts = sum(1 for x in alt_vs if x[2] < 0)
    dz_cells = adv['dead zone (deg)']
    tau_cells = adv['delay τ (s)']
    h3_cond = (dz_cells[3]['adv'][0] > dz_cells[0]['adv'][0]) or (tau_cells[3]['adv'][0] > tau_cells[0]['adv'][0])
    out['verdict'] = {
        'H3 feints (naive alternating) beat constant lateral motion': dict(passed=bool(feint_helps >= 3), n_families_with_significant_gain=feint_helps, n_families_significantly_worse=feint_hurts,
                                                                       diffs=alt_vs, label='SIM-SUPPORTED if gain holds across all 4 B structures; otherwise not supported'),
        'H3b feint advantage is larger for high-dead-zone or high-delay B than for low (gain family)': dict(passed=bool(h3_cond), dz=[c['adv'] for c in dz_cells], tau=[c['adv'] for c in tau_cells], label='SIM-BY-CONSTRUCTION (gain family only; model-dependent)'),
        'H4 commit-on-lag rule beats no-commit rule': dict(passed=bool(all(v[1] > 0 for v in h4.values())), diffs=h4, label='SIM-SUPPORTED if both families'),
        'H5 second-guessing (flip when B over-leads) beats constant lateral': dict(passed=bool(sum(1 for f in FAMS if paired[f]['second_guess_minus_const_lateral'][1] > 0) >= 3), diffs={f: paired[f]['second_guess_minus_const_lateral'] for f in FAMS}, label='SIM-SUPPORTED if ≥3/4 families'),
        '"Closing distance helps": direct approach (r→contact) beats constant lateral': dict(passed=bool(all(paired[f]['direct_minus_const_lateral'][1] > 0 for f in FAMS)), diffs={f: paired[f]['direct_minus_const_lateral'] for f in FAMS}, label='tested, not asserted (see E4 for range dependence)'),
    }
    R.save_json(out, 'e3_results.json', SUB)
    return out


if __name__ == '__main__':
    import json
    r = run(quick=True)
    for k, v in r['pooled'].items():
        print(k, {a: round(b, 3) for a, b in v.items()})
    for k, v in r['verdict'].items():
        print(k, '->', 'PASS' if v['passed'] else 'FAIL')
