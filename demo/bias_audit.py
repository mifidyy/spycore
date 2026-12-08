"""Phase A bias audit: re-estimate the earlier (hit-window-based) headline numbers on the unbiased tables
(all POV presses incl. misses; all encounters of all players; independent replication on other spies' hits).
usage: python -m demo.bias_audit  -> findings/DEMO/A_bias_audit.json + A_bias_audit.md"""
from spycore.paths import REFERENCE_PLAYER
import json, os
import numpy as np, pandas as pd
from demo.fulldata import TICK
from spycore.paths import DATA, FINDINGS

RNG = np.random.default_rng(0)


def boot(a, b, B=1000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or len(b) < 5:
        return [float('nan')] * 3
    d = [RNG.choice(a, len(a)).mean() - RNG.choice(b, len(b)).mean() for _ in range(B)]
    return [round(float(a.mean() - b.mean()), 3), round(float(np.quantile(d, .025)), 3), round(float(np.quantile(d, .975)), 3)]


def three_way(df, outcome):
    d = df[df.speed > 120].copy()
    d['grp'] = np.where(d.rev_after_over == 1, 'overshoot+reversal', np.where(d.max_over_any > 20, 'overshoot,no reversal', 'no overshoot'))
    res = {g: [int(len(x)), round(float(x[outcome].mean()), 3)] for g, x in d.groupby('grp')}
    x1, x2, x3 = (d[d.grp == k][outcome] for k in ['overshoot+reversal', 'overshoot,no reversal', 'no overshoot'])
    res['reversal_vs_noreversal_given_overshoot'] = boot(x1, x2)
    res['overshoot_noreversal_vs_none'] = boot(x2, x3)
    # matched on range tercile
    d['rb'] = pd.qcut(d['range'], 3, labels=False, duplicates='drop')
    per = []
    for rb, g in d.groupby('rb'):
        a, b = g[g.rev_after_over == 1][outcome], g[g.rev_after_over == 0][outcome]
        per.append([int(len(a)), int(len(b)), boot(a, b)])
    res['by_range_tercile(n_rev,n_no,diff_ci)'] = per
    return res


def main():
    out = {}
    enc = pd.read_csv(os.path.join(DATA, 'encounters_all.csv.gz')); pr = pd.read_csv(os.path.join(DATA, 'press_features.csv.gz'))
    oth = pd.read_csv(os.path.join(DATA, 'others_hit_features.csv.gz')) if os.path.exists(os.path.join(DATA, 'others_hit_features.csv.gz')) else None
    # --- 1 inventory
    ss = enc[(enc.cls_b == 8)]
    out['inventory'] = dict(directed_encounters=int(len(enc)), demos=int(enc.demo.nunique()), spy_vs_spy_directed=int(len(ss)),
                            frac_encounters_with_any_knife_hit=round(float(((enc.hit_ab + enc.hit_ba) > 0).mean()), 3),
                            frac_with_a_stab=round(float((enc.stab_ab > 0).mean()), 3), pov_presses=int(len(pr)), others_hits=None if oth is None else int(len(oth)))
    # --- 2 duel records, spy vs spy, per unordered fight (take a<b rows only)
    f = ss[ss.ent_a < ss.ent_b]
    out['spy_vs_spy_fights'] = dict(n=int(len(f)), frac_hit=round(float(((f.hit_ab + f.hit_ba) > 0).mean()), 3), stab_ab=int(f.stab_ab.sum()), stab_ba=int(f.stab_ba.sum()),
                                    first_outcomes=f['first'].value_counts().to_dict())
    pov = ss[ss.a_pov == 1]
    aw = pov[pov.name_b.str.contains(REFERENCE_PLAYER, case=False, na=False)]
    oth_pov = pov[~pov.name_b.str.contains(REFERENCE_PLAYER, case=False, na=False)]
    def rec(x):
        return dict(fights=int(len(x)), you_stab=int(x.stab_ab.sum()), you_hit=int(x.hit_ab.sum()), they_stab=int(x.stab_ba.sum()), they_hit=int(x.hit_ba.sum()),
                    you_die_other=int(x.a_dies_other.sum()), they_die_other=int(x.b_dies_other.sum()), you_first_stab=int((x['first'] == 'a_stab').sum()), they_first_stab=int((x['first'] == 'b_stab').sum()),
                    frac_fights_you_die=round(float((x.a_dies > 0).mean()), 3) if len(x) else None, frac_fights_they_die=round(float((x.b_dies > 0).mean()), 3) if len(x) else None)
    out['you_vs_ref_fights'] = rec(aw); out['you_vs_other_spies_fights'] = rec(oth_pov)
    # per-opponent ranking by fights (>=30) of stab ratio
    g = pov.groupby('name_b').apply(lambda x: pd.Series(dict(fights=len(x), you_stab=x.stab_ab.sum(), they_stab=x.stab_ba.sum())), include_groups=False)
    g = g[g.fights >= 30]; g['ratio'] = (g.you_stab + 1) / (g.they_stab + 1)
    out['you_vs_opponents_ge30_fights'] = g.sort_values('ratio').round(2).reset_index().head(40).to_dict('records')
    # --- 3 press tables
    bins = [0, 40, 55, 70, 85, 100, 120, 150]
    t = pr.groupby(pd.cut(pr['range'], bins), observed=True).agg(n=('hit', 'size'), p_hit=('hit', 'mean'), p_stab=('stab', 'mean'))
    t['p_stab_given_hit'] = pr[pr.hit == 1].groupby(pd.cut(pr[pr.hit == 1]['range'], bins), observed=True).stab.mean()
    out['presses_by_range'] = {str(k): [int(v.n), round(v.p_hit, 3), round(v.p_stab, 3), None if pd.isna(v.p_stab_given_hit) else round(v.p_stab_given_hit, 3)] for k, v in t.iterrows()}
    out['presses_overall'] = dict(p_hit=round(float(pr.hit.mean()), 3), p_stab=round(float(pr.stab.mean()), 3), p_stab_given_hit=round(float(pr[pr.hit == 1].stab.mean()), 3))
    # true rear angle gate (range <= 100)
    c = pr[pr['range'] <= 100]
    rb = [0, 60, 80, 90, 100, 120, 150, 181]
    out['presses_by_true_rear_deg(range<=100) [n,p_hit,p_stab]'] = {str(k): [int(len(g)), round(g.hit.mean(), 3), round(g.stab.mean(), 3)] for k, g in c.groupby(pd.cut(c.rear_deg, rb, right=False), observed=True)}
    # --- 4 reversal effect, on all presses (P(stab|press)) and on hits only (comparable to the old analysis)
    out['reversal_effect_all_presses(range<=150, speed>120): P(stab|press)'] = three_way(pr, 'stab')
    out['reversal_effect_hits_only: P(stab|hit)  [old, selected windows: 0.434 / 0.158 / 0.154, diff +0.277]'] = three_way(pr[pr.hit == 1], 'stab')
    if oth is not None and len(oth):
        out['replication_other_spies_hits: P(stab|hit)'] = three_way(oth, 'stab')
        out['replication_other_spies_n'] = int(len(oth))
    # --- 5 selection check: presses near a POV stab vs far (is the saved-on-ds_mark selection visible inside the demo?)
    near = np.zeros(len(pr), bool)
    stabt = pr[pr.stab == 1].groupby('demo').tick.apply(np.array).to_dict()
    for i, (dm, tk) in enumerate(zip(pr.demo.values, pr.tick.values)):
        a = stabt.get(dm)
        if a is not None:
            near[i] = bool(((np.abs(a - tk) <= 1500) & (np.abs(a - tk) > 30)).any())      # another stab within +-22 s (excluding itself)
    pr = pr.assign(near_other_stab=near)
    out['selection_check_presses_near_another_stab_(22s)'] = dict(near_n=int(near.sum()), near_p_stab=round(float(pr[near].stab.mean()), 3), far_n=int((~near).sum()), far_p_stab=round(float(pr[~near].stab.mean()), 3),
                                                                 diff_ci=boot(pr[near].stab, pr[~near].stab))
    json.dump(out, open(os.path.join(FINDINGS, 'DEMO/A_bias_audit.json'), 'w'), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str)[:9000])


if __name__ == '__main__':
    main()
