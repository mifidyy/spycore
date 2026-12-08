"""Natural experiments on real hits (P(stab | hit)): does what the playbook says matter in the user's real encounters?
(1) range at the press, (2) a recent reversal after the victim's view overshot (R2), (3) margin gate (done in predict_eval),
and (4) critique plots: timelines (range, margin, spy tangential direction, press) for sample encounters incl. vs the strongest victim."""
from spycore.paths import REFERENCE_PLAYER
import os
import numpy as np, pandas as pd, json
from demo.encounters import all_encounters
from demo.loader import TICK
from demo.predict_eval import wrap, LERP
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from spycore.paths import DATA, FINDINGS


def tangential_sign(e, i, win=4):
    """sign of A's tangential motion around B (CCW positive) at index i (None if slow)"""
    rel = e['pA'][i, :2] - e['pB'][i, :2]
    v = (e['pA'][i, :2] - e['pA'][i - win, :2]) / (win * TICK)
    r = np.hypot(*rel)
    tang = (rel[0] * v[1] - rel[1] * v[0]) / max(r, 1e-6)
    return (np.sign(tang) if abs(tang) > 60 else 0.0), tang


def overshoot_deg(e, i, sgn):
    """victim view swung past A in A's direction of travel: beta = bearing of A in victim frame; overshoot positive if beta*sgn < 0 (victim looks beyond A in the travel direction)"""
    rel = e['pA'][i, :2] - e['pB'][i, :2]
    beta = wrap(np.arctan2(rel[1], rel[0]) - e['yB'][i])
    return float(np.degrees(-beta * sgn))


def build():
    enc = all_encounters()
    rows = []
    for e in enc:
        for (th, stab) in e['pov_hits']:
            k = int(th - e['ticks'][0])
            if k < 80 or k >= len(e['ticks']):
                continue
            pt = int(round(e['pingA'][k] / 1000 / TICK)); i = k - (pt + 1)
            if i < 70:
                continue
            rg = float(np.hypot(*(e['pA'][i, :2] - e['pB'][i, :2])))
            if rg > 150:
                continue
            # look back 1.0 s: did A reverse tangential direction right after the victim's view overshot A by > 20 deg?
            rev_after_over = 0; max_over = -999.0; n_rev = 0
            prev = 0.0; max_over_any = -999.0
            for j in range(i - 66, i + 1, 2):
                s, _ = tangential_sign(e, j)
                if s != 0:
                    max_over_any = max(max_over_any, overshoot_deg(e, j, s))
                if s != 0 and prev != 0 and s != prev:
                    n_rev += 1
                    ov = overshoot_deg(e, j - 4, prev)       # overshoot just before the flip, measured in the old travel direction
                    max_over = max(max_over, ov)
                    if ov > 20:
                        rev_after_over = 1
                if s != 0:
                    prev = s
            rows.append(dict(demo=e['demo'], victim=e['victim_name'], stab=stab, range=rg, n_rev=n_rev, rev_after_over=rev_after_over, max_over_at_flip=max_over, max_over_any=max_over_any, ping=float(e['pingA'][k]),
                             speed=float(np.hypot(*(e['pA'][i, :2] - e['pA'][i - 4, :2])) / (4 * TICK)), dz=float(e['pB'][i, 2] - e['pA'][i, 2])))
    return pd.DataFrame(rows), enc


def boot_diff(a, b, B=500, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(B)]
    return [float(a.mean() - b.mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def main():
    df, enc = build()
    df.to_csv(os.path.join(DATA, 'natural_experiments.csv'), index=False)
    out = dict(n=int(len(df)), base_stab_rate=float(df.stab.mean()))
    # (1) range bins
    bins = [0, 40, 55, 70, 85, 100, 150]
    g = df.groupby(pd.cut(df['range'], bins), observed=True).stab.agg(['count', 'mean'])
    out['stab_share_by_range_at_press'] = {str(k): [int(v['count']), round(float(v['mean']), 3)] for k, v in g.iterrows()}
    # (2) reversal after overshoot, matched on range tercile and speed>150
    d2 = df[df.speed > 120].copy()
    d2['rbin'] = pd.qcut(d2['range'], 3, labels=False, duplicates='drop')
    res = []
    w = []
    for rb, gg in d2.groupby('rbin'):
        a, b = gg[gg.rev_after_over == 1], gg[gg.rev_after_over == 0]
        if len(a) >= 15 and len(b) >= 15:
            res.append((len(a), boot_diff(a.stab, b.stab)))
    out['reversal_after_overshoot_effect_by_range_tercile'] = [[n, d] for n, d in res]
    a, b = d2[d2.rev_after_over == 1], d2[d2.rev_after_over == 0]
    out['reversal_after_overshoot_overall'] = dict(n_with=int(len(a)), n_without=int(len(b)), stab_with=float(a.stab.mean()), stab_without=float(b.stab.mean()), diff_ci=boot_diff(a.stab, b.stab))
    # any reversal vs none
    a2, b2 = d2[d2.n_rev > 0], d2[d2.n_rev == 0]
    out['any_reversal_overall'] = dict(n_with=int(len(a2)), n_without=int(len(b2)), stab_with=float(a2.stab.mean()), stab_without=float(b2.stab.mean()), diff_ci=boot_diff(a2.stab, b2.stab))
    # 3-way: overshoot>20 with reversal / overshoot>20 without reversal / no overshoot (any time in last 1 s while A moves tangentially)
    d3 = d2.copy()
    d3['grp'] = np.where(d3.rev_after_over == 1, 'overshoot+reversal', np.where(d3.max_over_any > 20, 'overshoot,no reversal', 'no overshoot'))
    out['three_way'] = {g: [int(len(x)), round(float(x.stab.mean()), 3)] for g, x in d3.groupby('grp')}
    x1, x2, x3 = d3[d3.grp == 'overshoot+reversal'], d3[d3.grp == 'overshoot,no reversal'], d3[d3.grp == 'no overshoot']
    out['reversal_vs_noreversal_given_overshoot'] = boot_diff(x1.stab, x2.stab)
    out['overshoot_noreversal_vs_none'] = boot_diff(x2.stab, x3.stab)
    # vs strongest victim name containing REFERENCE_PLAYER
    aw = df[df.victim.str.contains(REFERENCE_PLAYER, case=False)]; ot = df[~df.victim.str.contains(REFERENCE_PLAYER, case=False)]
    out['victim_strength'] = dict(ref_n=int(len(aw)), ref_stab=float(aw.stab.mean()), others_n=int(len(ot)), others_stab=float(ot.stab.mean()), diff_ci=boot_diff(aw.stab, ot.stab))
    json.dump(out, open(os.path.join(FINDINGS, 'DEMO/m6_natural_experiments.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))
    # critique timelines
    pick = []
    for e in enc:
        if e['backstab'] and len(pick) < 3 and REFERENCE_PLAYER in e['victim_name'].lower():
            pick.append(e)
    for e in enc:
        if (not e['backstab']) and len(pick) < 6:
            pick.append(e)
    fig, axs = plt.subplots(2, 3, figsize=(17, 7))
    for ax, e in zip(axs.flat, pick):
        t = (e['ticks'] - e['tick']) * TICK
        rg = np.hypot(*(e['pA'][:, :2] - e['pB'][:, :2]).T)
        rel = e['pA'][:, :2] - e['pB'][:, :2]
        beta = np.degrees(np.abs(wrap(np.arctan2(rel[:, 1], rel[:, 0]) - e['yB'])))
        ax.plot(t, beta - 90, label='margin (|β|−90°), true state'); ax.axhline(0, color='k', lw=.5); ax.set_ylim(-190, 100)
        ax2 = ax.twinx(); ax2.plot(t, rg, 'g', alpha=.6, label='range (u)'); ax2.set_ylim(0, 400); ax2.axhline(90, color='g', ls=':')
        pr = np.where(e['attack'])[0]
        ax.scatter(t[pr], np.full(len(pr), 95), marker='|', color='r', s=40)
        ax.axvline(0, color='r', ls='--'); ax.set_title(f"{e['victim_name']}  {'BACKSTAB' if e['backstab'] else 'plain hit'}  (red ticks = attack held)", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(FINDINGS, 'DEMO/m6_critique_examples.png'), dpi=80)


if __name__ == '__main__':
    main()
