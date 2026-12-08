"""M6c: decision-level critique on real encounters.
 (1) facing-prediction test: how well does the fitted victim tracker predict the victim's yaw at the press, compared with 'what was seen' (stale) and the truth?
 (2) personalised press gate: P(backstab | press, predicted margin) from the user's real presses -> break-even failure cost -> which presses to withhold and the expected gain.
 (3) per-encounter critique plots/lines (range, margin, reversals vs overshoot, press) for sample encounters."""
from spycore.paths import REFERENCE_PLAYER
import os
import json, numpy as np, pandas as pd
from demo.encounters import all_encounters
from demo.loader import TICK
from demo.predict_eval import wrap, auc, predict_at, LERP
from demo.fit_B import simulate
from demo.natural_experiments import tangential_sign, overshoot_deg
from sim import core
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from spycore.paths import DATA, FINDINGS

F = np.load(os.path.join(DATA, 'fitted_B.npz'))
MED = dict(d=int(np.median(F['d'])), k=float(np.median(F['k'])), dz=float(np.median(F['dz'])), H=float(np.median(F['H'])), upd=int(np.median(F['upd'])))


def press_indices(e):
    att = e['attack']
    return np.where(att[1:] & ~att[:-1])[0] + 1


def facing_prediction_test(enc):
    rows = []
    for e in enc:
        n = len(e['ticks'])
        for (th, stab) in e['pov_hits']:
            k = int(th - e['ticks'][0])
            if k < 120 or k >= n:
                continue
            pt = int(round(e['pingA'][k] / 1000 / TICK)); i = k - (pt + 1)
            rew = int(round((e['pingA'][k] / 1000 + LERP) / TICK))
            lout = max(pt // 2, 1)
            T = min(i + lout + 1, n)
            s0 = max(T - 150, 0)
            pA = e['pA'][s0:T, :2][None]; pB = e['pB'][s0:T, :2][None]; yB = e['yB'][s0:T]
            ys = simulate(pA, pB, np.array([yB[0]]), np.array([[MED['d']]]), np.array([[MED['k']]]), np.array([[MED['dz']]]), np.array([[MED['H']]]), MED['upd'], T - s0)[0, 0]
            y_sim = ys[-1]                                       # simulated victim yaw at (press + one-way latency)
            y_real = e['yB'][min(i + lout, n - 1)]
            d_stale = int(round((0.2 + e['pingA'][k] / 2000 + LERP) / TICK))
            y_stale = e['yB'][max(i - d_stale, 0)]
            pb = e['pB'][max(i - rew, 0), :2]; pa = e['pA'][i, :2]; ya = e['yA'][i]
            rel = pa - pb
            row = dict(stab=stab)
            for name, yy in dict(real=y_real, sim=y_sim, stale=y_stale).items():
                row[f'm_{name}'] = float(np.degrees(abs(wrap(np.arctan2(rel[1], rel[0]) - yy))) - 90)
            row['yaw_err_sim_deg'] = float(np.degrees(abs(wrap(y_sim - y_real)))); row['yaw_err_stale_deg'] = float(np.degrees(abs(wrap(y_stale - y_real))))
            row['range'] = float(np.hypot(*rel))
            rows.append(row)
    df = pd.DataFrame(rows); df = df[df.range < 150]
    y = df.stab.to_numpy()
    return dict(n=int(len(df)), auc_true_yaw=auc(df.m_real, y), auc_fitted_tracker_yaw=auc(df.m_sim, y), auc_stale_yaw=auc(df.m_stale, y),
                median_yaw_error_deg=dict(fitted_tracker=float(df.yaw_err_sim_deg.median()), stale=float(df.yaw_err_stale_deg.median())),
                p90_yaw_error_deg=dict(fitted_tracker=float(df.yaw_err_sim_deg.quantile(.9)), stale=float(df.yaw_err_stale_deg.quantile(.9))))


def press_table(enc):
    rows = []
    for e in enc:
        n = len(e['ticks'])
        ht = np.array([h[0] - e['ticks'][0] for h in e['pov_hits']]); hs = np.array([h[1] for h in e['pov_hits']])
        for i in press_indices(e):
            if i < 40 or i >= n - 14:
                continue
            rg = float(np.hypot(*(e['pA'][i, :2] - e['pB'][i, :2])))
            if rg > 200:
                continue
            m = (ht >= i) & (ht <= i + 14)
            marg, ps, _ = predict_at(e, i, 0.2, True, False)
            rows.append(dict(range=rg, margin=marg, hit=int(m.any()), stab=int(m.any() and hs[m][0] == 1), victim=e['victim_name']))
    return pd.DataFrame(rows)


def gate_analysis(pt):
    out = {'n_presses': int(len(pt)), 'overall_stab_per_press': float(pt.stab.mean()), 'by_margin_bin': {}}
    bins = [-180, -60, -30, -10, 10, 30, 60, 180]
    g = pt.groupby(pd.cut(pt.margin, bins), observed=True).stab.agg(['count', 'mean'])
    out['by_margin_bin'] = {str(k): [int(v['count']), round(float(v['mean']), 3)] for k, v in g.iterrows()}
    out['value_by_cost'] = {}
    for c in (0.1, 0.25, 0.5, 1.0):
        thr_p = c / (1 + c)
        # best margin threshold m*: maximise sum over presses with margin>=m* of (stab - c*(1-stab))
        base = float((pt.stab - c * (1 - pt.stab)).sum())
        cand = [(float((pt[pt.margin >= m].stab - c * (1 - pt[pt.margin >= m].stab)).sum()), float(m)) for m in np.arange(-60, 80, 5)] + [(0.0, 999.0)]
        best = max(cand)
        v_best, m_best = best
        out['value_by_cost'][str(c)] = dict(break_even_P=round(thr_p, 3), value_per_press_now=round(base / len(pt), 4), best_margin_gate_deg=float(m_best), value_per_press_gated=round(v_best / len(pt), 4),
                                            presses_kept_frac=float((pt.margin >= m_best).mean()), stabs_kept_frac=float(pt[pt.margin >= m_best].stab.sum() / max(pt.stab.sum(), 1)))
    # range rule: presses beyond 1.9 widths (91 u)
    far = pt[pt.range > 91]
    out['presses_beyond_91u'] = dict(frac=float(len(far) / len(pt)), stab=float(far.stab.mean()) if len(far) else None, hit=float(far.hit.mean()) if len(far) else None)
    return out


def critique_plots(enc):
    pick = [e for e in enc if e['backstab'] and REFERENCE_PLAYER in e['victim_name'].lower()][:4] + [e for e in enc if not e['backstab'] and REFERENCE_PLAYER in e['victim_name'].lower()][:4]
    fig, axs = plt.subplots(2, 4, figsize=(21, 8))
    lines = []
    for ax, e in zip(axs.flat, pick):
        t = (e['ticks'] - e['tick']) * TICK
        rel = e['pA'][:, :2] - e['pB'][:, :2]
        rg = np.hypot(rel[:, 0], rel[:, 1])
        beta = np.degrees(np.abs(wrap(np.arctan2(rel[:, 1], rel[:, 0]) - e['yB'])))
        ov = np.array([overshoot_deg(e, i, tangential_sign(e, i)[0]) if (i > 8 and tangential_sign(e, i)[0] != 0) else np.nan for i in range(len(t))])
        ax.plot(t, beta - 90, 'b', label='rear margin (true), deg'); ax.plot(t, ov, 'm', alpha=.6, label='victim overshoot past you, deg'); ax.axhline(0, color='k', lw=.5); ax.axhline(20, color='m', ls=':', lw=.7)
        ax.set_ylim(-150, 100)
        ax2 = ax.twinx(); ax2.plot(t, rg, 'g', alpha=.6); ax2.axhline(90, color='g', ls=':'); ax2.set_ylim(0, 300)
        sgn = np.array([tangential_sign(e, i)[0] if i > 8 else 0 for i in range(len(t))])
        flips = [i for i in range(10, len(t)) if sgn[i] != 0 and sgn[i - 1] != 0 and sgn[i] != sgn[i - 1]]
        for i in flips:
            ax.axvline(t[i], color='orange', lw=1)
        pr = press_indices(e)
        ax.scatter(t[pr], np.full(len(pr), 92), marker='v', color='r', s=25)
        ax.axvline(0, color='r', ls='--')
        ax.set_title(f"{'BACKSTAB' if e['backstab'] else 'plain hit'} vs {e['victim_name'][:14]} | orange = your direction reversals, red ▼ = presses", fontsize=8)
        ov_before = np.nanmax(ov[:len(t) - 15]) if np.isfinite(ov[:len(t) - 15]).any() else np.nan
        lines.append(f"{e['demo']} tick {e['tick']}: {'BACKSTAB' if e['backstab'] else 'plain hit'}; reversals={len(flips)}; max overshoot before hit={ov_before:.0f}°; range at hit={rg[-16]:.0f}u")
    axs.flat[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FINDINGS, 'DEMO/m6c_critique_ref.png'), dpi=75)
    return lines


def main():
    enc = all_encounters()
    out = {}
    out['facing_prediction'] = facing_prediction_test(enc)
    pt = press_table(enc)
    pt.to_csv(os.path.join(DATA, 'press_table.csv'), index=False)
    out['press_gate'] = gate_analysis(pt)
    out['critique_lines'] = critique_plots(enc)
    json.dump(out, open(os.path.join(FINDINGS, 'DEMO/m6c_critique.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'critique_lines'}, indent=1))


if __name__ == '__main__':
    main()
