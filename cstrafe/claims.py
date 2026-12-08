"""Test the circle-strafing tutorial's claims on the swing table (hits AND misses of recording spies, real spy keys, decoded victim keys).

Each claim -> dict(id, title, quote, source, how, table, effect, verdict, why, sweep, examples). Verdicts: SUPPORTED / CONTRADICTED / MIXED / NOT MEASURABLE.
All effects are observational: both players react to each other. Differences are range-stratified (the hit window is the biggest confounder) with demo-cluster bootstrap CIs.
usage: python -m cstrafe.claims   -> findings/V3/cstrafe.json, cstrafe.md
"""
import json, os, sys
import numpy as np, pandas as pd
from cstrafe.levels import victim_level, stab_type, PRESCRIBED, LEVEL_NAMES
from cstrafe.stats import rate_ci, diff_ci, RB
from spycore.paths import DATA, FINDINGS

SW = os.path.join(DATA, 'cstrafe_swings.pkl')
OUT = os.path.join(FINDINGS, 'V3')


def load():
    df = pd.read_pickle(SW)
    df['stab'] = (df.result == 'stab').astype(int); df['hit'] = (df.result != 'miss').astype(int)
    df['lvl3'] = df.apply(victim_level, axis=1); df['typ'] = df.apply(stab_type, axis=1)
    lv4 = os.path.join(DATA, 'cstrafe_swing_lv4.pkl')       # v4 levels (cstrafe.swing_levels: the same rule as the fights); v3 kept as lvl3
    if os.path.exists(lv4):
        df = df.merge(pd.read_pickle(lv4)[['stem', 'block', 'col', 'target', 'lvl4']], on=['stem', 'block', 'col', 'target'], how='left')
        df['lvl'] = df.lvl4.fillna('mixed')
    else:
        df['lvl'] = df.lvl3
    df['rb'] = pd.cut(df['range'], RB, labels=False, include_lowest=True).astype('Int64').astype(str)
    df['rbl'] = df.rb + '_' + df.lvl.astype(str)
    df['rrb'] = pd.cut(df['rear'], [-1, 60, 90, 110, 135, 181], labels=False).astype('Int64').astype(str)      # where he is looking at the swing
    df['rbr'] = df.rb + '_' + df.rrb
    d = df[(df['range'] <= 100) & (df.s_have_keys == 1) & (df.v_obs >= 12)].copy().reset_index(drop=True)
    return df, d


def row(label, d, m, y='stab'):
    r, lo, hi, n = rate_ci(d, m, y)
    return dict(label=label, rate=round(float(r), 4) if n else None, lo=None if not n or np.isnan(lo) else round(float(lo), 4), hi=None if not n or np.isnan(hi) else round(float(hi), 4), n=int(n))


def dd(d, m1, m0, y='stab', strat='rb'):
    p, lo, hi, n1, n0, raw = diff_ci(d, m1, m0, y, strat=strat)
    return dict(diff=None if np.isnan(p) else round(p, 4), lo=None if np.isnan(lo) else round(lo, 4), hi=None if np.isnan(hi) else round(hi, 4), n1=n1, n0=n0, raw=round(raw, 4))


def examples(d, m, k=6, seed=3, prefer_stab=True):
    x = d[m]
    if prefer_stab and x.stab.sum() >= k:
        x = x[x.stab == 1]
    x = x.sample(min(k, len(x)), random_state=seed) if len(x) else x
    return [dict(stem=r.stem, block=int(r.block), col=int(r.col), target=int(r.target), result=r.result, range=round(float(r['range']))) for _, r in x.iterrows()]


def sig(e):
    """effect sign status from a dd() result"""
    if e['diff'] is None or e['lo'] is None:
        return 0
    return 1 if e['lo'] > 0 else (-1 if e['hi'] < 0 else 0)


def verdict_from(e, expect_pos=True, narrow=0.02):
    """SUPPORTED / CONTRADICTED / MIXED(inconclusive) / CONTRADICTED (no effect: CI inside +-narrow) from a dd() effect"""
    sgn = sig(e)
    if sgn == (1 if expect_pos else -1):
        return 'SUPPORTED'
    if sgn == (-1 if expect_pos else 1):
        return 'CONTRADICTED'
    if e['lo'] is not None and e['hi'] is not None and max(abs(e['lo']), abs(e['hi'])) < narrow:
        return 'CONTRADICTED'
    return 'MIXED'


def claim_matador(d):
    mat = d.s_rev_07 >= 1
    out = dict(id='C1', title='Matadors do not work against consistent strafers', source='P1',
               quote='Against a player who has a consistent and good strafe, no matter how much you try, you won\'t be able to stab him by leading him into a matador.',
               how='Matador = spy reverses his strafe key within 0.7 s before the swing [op]. Strafer = victim holds a strafe key >= 80 % of the last second [op, decoded keys]. Outcome: backstab per swing within 100 u.')
    strafer, non = d.v_strafe >= 0.8, d.v_strafe < 0.3
    out['table'] = [row('matador vs strafer', d, mat & strafer), row('no matador vs strafer', d, ~mat & strafer), row('matador vs non-strafer (W/S/standing)', d, mat & non), row('no matador vs non-strafer', d, ~mat & non)]
    e1 = dd(d, mat & strafer, ~mat & strafer); e2 = dd(d, mat & non, mat & strafer)
    out['effect'] = dict(matador_vs_none_on_strafers=e1, nonstrafer_vs_strafer_given_matador=e2)
    r = out['table'][0]
    sweep = []
    for th in (0.6, 0.7, 0.8, 0.9):
        s_, n_ = d.v_strafe >= th, d.v_strafe < 0.3
        sweep.append(dict(strafer_threshold=th, matador_vs_strafer=row('', d, mat & s_)['rate'], matador_vs_nonstrafer=row('', d, mat & n_)['rate']))
    for lbl, col in (('reversal in 1.2 s', 'a12'),):
        m12 = d.s_rev_12 >= 1
        sweep.append(dict(variant=lbl, matador_vs_strafer=row('', d, m12 & strafer)['rate'], matador_vs_nonstrafer=row('', d, m12 & non)['rate']))
    out['sweep'] = sweep
    if r['rate'] is not None and r['rate'] <= 0.03 and sig(e2) == 1:
        v, why = 'SUPPORTED', 'a matador swing against a consistent strafer backstabs %.1f %% (CI %s-%s), versus %.1f %% against non-strafers; the gap survives range stratification.' % (100 * r['rate'], r['lo'], r['hi'], 100 * out['table'][2]['rate'])
    elif sig(e2) == 1:
        v, why = 'MIXED', 'matadors are clearly worse against strafers than non-strafers, but %.1f %% still land (the claim says never).' % (100 * r['rate'])
    else:
        v, why = 'CONTRADICTED', 'no lower stab rate against consistent strafers.'
    out['verdict'], out['why'] = v, why
    out['examples'] = examples(d, mat & strafer & (d.stab == 1), 4) + examples(d, mat & strafer & (d.stab == 0), 3, prefer_stab=False)
    return out


def claim_toward(d):
    out = dict(id='C2', title='Strafing towards you cuts the turn: the matador ends just out of reach', source='P1',
               quote='he strafe runs at you... he gets to you just a little faster... once you strafe back he\'s too far away from you to actually stab.',
               how='W+strafe victim = forward and a strafe key in >= 50 % of the last second; W-only = forward without strafe >= 50 % [op]. Matador swings only. Test (a) is the claimed range effect (do matadors end out of reach: hit rate), test (b) the stab rate. "Arrives faster" is NOT tested: radial speed of a diagonal runner is lower by geometry, so a closing-speed comparison cannot test it.')
    mat = d.s_rev_07 >= 1
    wst_d, wo_d = d.v_wstrafe >= 0.5, d.v_w >= 0.5
    out['table'] = [row('matador lands a hit vs W+strafe', d, mat & wst_d, 'hit'), row('matador lands a hit vs W-only', d, mat & wo_d, 'hit'),
                    row('matador backstab vs W+strafe', d, mat & wst_d), row('matador backstab vs W-only', d, mat & wo_d)]
    e_hit = dd(d, mat & wst_d, mat & wo_d, y='hit'); e_stab = dd(d, mat & wo_d, mat & wst_d)
    out['effect'] = dict(hit_wstrafe_minus_wonly=e_hit, stab_wonly_minus_wstrafe=e_stab)
    out['sweep'] = []
    parts_ok = [sig(e_hit) == -1, sig(e_stab) == 1]
    if all(parts_ok):
        v = 'SUPPORTED'
    elif any(parts_ok):
        v = 'MIXED'
    else:
        v = 'CONTRADICTED'
    out['verdict'] = v
    out['why'] = 'against W+strafe victims a matador swing connects MORE often (%+.1f points hit, so it does not end out of reach) but backstabs %.1f points less than against W-only victims: the penalty is in the angle, not the range.' % (100 * (e_hit['diff'] or 0), 100 * (e_stab['diff'] or 0))
    out['examples'] = examples(d, mat & wst_d & (d.stab == 0) & (d.hit == 1), 4, prefer_stab=False)
    return out


def claim_adjust(d):
    circ = d.typ == 'circle'
    out = dict(id='C3', title='The close-range "look away" (adjusting) decides the circle strafe', source='P1',
               quote='The second being when you get real close to them looks away. This last moment is the crucial point of your circle strafe.',
               how='Look-away = the victim\'s view moves >= 25 deg further off the spy during the last 0.5 s [op]. First-sight overshoot is not measurable (line of sight is unknown). Within 100 u.')
    th = 25
    la, no = d.aim_v_chg >= th, d.aim_v_chg <= 0
    out['table'] = [row('look-away, all swings', d, la), row('no look-away, all swings', d, no), row('look-away, circle strafes', d, la & circ), row('no look-away, circle strafes', d, no & circ)]
    e_all = dd(d, la, no); e_c = dd(d, la & circ, no & circ)
    e_adj = dd(d, la, no, strat='rbr')                # same range AND same angle at the swing: does the look-away add anything beyond the geometry?
    out['effect'] = dict(all=e_all, circle=e_c, rear_adjusted=e_adj)
    out['sweep'] = [dict(threshold=t, diff_all=dd(d, d.aim_v_chg >= t, no)['diff'], diff_circle=dd(d, (d.aim_v_chg >= t) & circ, no & circ)['diff']) for t in (15, 25, 40, 60)]
    if sig(e_all) == 1 and sig(e_adj) == 1:
        v, why = 'SUPPORTED', 'swings made while the victim\'s view moves off the spy backstab %+.1f points more (range-stratified CI %s..%s), %+.1f among circle strafes, and still %+.1f points at the same swing angle: the look-away adds more than the geometry it creates.' % (100 * e_all['diff'], e_all['lo'], e_all['hi'], 100 * (e_c['diff'] or 0), 100 * e_adj['diff'])
    elif sig(e_all) == 1:
        v, why = 'MIXED', 'swings made while the victim\'s view moves off the spy backstab %+.1f points more (CI %s..%s), but at the same angle at the swing the effect is %+.1f (CI %s..%s): the look-away acts through the angle it creates (the claim\'s mechanism), it is not an extra signal.' % (100 * e_all['diff'], e_all['lo'], e_all['hi'], 100 * (e_adj['diff'] or 0), e_adj['lo'], e_adj['hi'])
    elif sig(e_all) == -1:
        v, why = 'CONTRADICTED', 'victims turning away are not easier to stab.'
    else:
        v, why = 'MIXED', 'no clear stratified effect (%s).' % e_all
    out['verdict'], out['why'] = v, why
    out['examples'] = examples(d, la & circ & (d.stab == 1), 6)
    return out


def claim_backward(d):
    circ = (d.typ == 'circle')
    c = d[circ]
    out = dict(id='C4', title='Every good circle strafe pulls the victim backwards', source='P1',
               quote='every circle strafe eventually gravitates backwards... the guy you\'re stabbing is getting pulled backwards.',
               how='Victim velocity along his own facing over the last 0.24 s before the swing; negative = moving backwards relative to his view. Circle strafe = spy holds one strafe key >= 0.9 s, little W, no reversal [op].')
    st, ns = c.stab == 1, c.stab == 0
    out['table'] = [dict(label='victim forward velocity at stabs (u/s, mean)', rate=round(float(c.loc[st, 'v_fwd_end'].mean()), 1), n=int(st.sum())), dict(label='... at non-stabs', rate=round(float(c.loc[ns, 'v_fwd_end'].mean()), 1), n=int(ns.sum())),
                    dict(label='share moving backwards (< -20 u/s) at stabs', rate=round(float((c.loc[st, 'v_fwd_end'] < -20).mean()), 3), n=int(st.sum())),
                    dict(label='... at non-stabs', rate=round(float((c.loc[ns, 'v_fwd_end'] < -20).mean()), 3), n=int(ns.sum())),
                    dict(label='share moving backwards, all non-circle swings', rate=round(float((d.loc[~circ, 'v_fwd_end'] < -20).mean()), 3), n=int((~circ).sum()))]
    out['effect'] = dict(back_share_stab=out['table'][2]['rate'], back_share_nonstab=out['table'][3]['rate'])
    diff = out['table'][2]['rate'] - out['table'][3]['rate']
    out['sweep'] = []
    if out['table'][2]['rate'] > 0.5 and diff > 0.1:
        v = 'SUPPORTED'
    elif diff > 0.05:
        v = 'MIXED'
    else:
        v = 'CONTRADICTED'
    out['verdict'] = v
    out['why'] = '%.0f %% of circle-strafe stabs hit a victim who was moving backwards, against %.0f %% of circle-strafe swings that did not stab.' % (100 * out['table'][2]['rate'], 100 * out['table'][3]['rate'])
    out['examples'] = examples(d, circ & (d.stab == 1) & (d.v_fwd_end < -20), 5)
    return out


def claim_clutchy(d):
    circ = d.typ == 'circle'
    s = d[d.stab == 1]
    a, b = s[s.typ == 'circle'].rear.dropna(), s[s.typ != 'circle'].rear.dropna()
    out = dict(id='C5', title='Circle-strafe stabs are "clutchy": the angle is just past the threshold', source='P5',
               quote='the best stabs you do are... clutchy... almost not stabs.',
               how='Rear angle of the spy in the victim\'s frame at the swing (90 deg = threshold, 180 = dead behind), for swings that backstabbed.')
    rng = np.random.default_rng(1)
    bs = []
    ss = s.groupby('stem')
    stems = s.stem.unique()
    by = {k: g for k, g in ss}
    for _ in range(300):
        x = pd.concat([by[k] for k in rng.choice(stems, len(stems))])
        ca, cb = x[x.typ == 'circle'].rear, x[x.typ != 'circle'].rear
        if len(ca) and len(cb):
            bs.append(ca.median() - cb.median())
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    out['table'] = [dict(label='median rear angle, circle-strafe stabs (deg)', rate=round(float(a.median()), 1), n=int(len(a))), dict(label='median rear angle, other stabs (deg)', rate=round(float(b.median()), 1), n=int(len(b))),
                    dict(label='share of stabs within 90-120 deg, circle', rate=round(float(((a >= 90) & (a < 120)).mean()), 3), n=int(len(a))), dict(label='... other stabs', rate=round(float(((b >= 90) & (b < 120)).mean()), 3), n=int(len(b)))]
    dmed = float(a.median() - b.median())
    out['effect'] = dict(median_diff=round(dmed, 1), lo=round(float(lo), 1), hi=round(float(hi), 1))
    out['sweep'] = []
    out['verdict'] = 'SUPPORTED' if hi < 0 else ('CONTRADICTED' if lo > 0 else 'MIXED')
    out['why'] = 'circle-strafe stabs sit %+.1f deg from other stabs (CI %.1f..%.1f); negative = closer to the 90 deg threshold.' % (dmed, lo, hi)
    out['examples'] = examples(d, circ & (d.stab == 1) & (d.rear < 110), 5)
    return out


def claim_walls(d):
    circ = d.typ == 'circle'
    out = dict(id='C7', title='Walls near you or him during the commit ruin the circle strafe', source='P1/P3',
               quote='touching a wall for a second can deny you the stab; a turned strafe always ends at the wall.',
               how='Minimum distance (u) from the spy to any BSP wall in the last 1.2 s (maps with BSP only; static props are not in the BSP, so this is a lower bound on cover).')
    w = d[d.s_wall_min.notna()]
    out['table'] = []
    sweep = []
    for th in (24, 32, 48, 64):
        near, far = w.s_wall_min < th, w.s_wall_min >= th
        e = dd(w, near, far)
        sweep.append(dict(threshold=th, diff_all=e['diff'], lo=e['lo'], hi=e['hi'], n_near=e['n1']))
    near, far = w.s_wall_min < 32, w.s_wall_min >= 32
    out['table'] = [row('spy within 32 u of a wall (all swings)', w, near), row('spy farther than 32 u', w, far), row('spy within 32 u, circle strafes', w, near & (w.typ == 'circle')), row('farther, circle strafes', w, far & (w.typ == 'circle'))]
    e = dd(w, near, far); e_c = dd(w, near & (w.typ == 'circle'), far & (w.typ == 'circle'))
    vn = w.v_wall_end < 60
    e_v = dd(w, vn, ~vn)
    out['effect'] = dict(spy_near_wall=e, spy_near_wall_circle=e_c, victim_near_wall=e_v)
    out['sweep'] = sweep
    v = verdict_from(e_c, expect_pos=False, narrow=0.0) if sig(e_c) != 0 else 'MIXED'
    why = 'the claim is about circle strafes: next to a wall they backstab %+.1f points (CI %s..%s, only %d swings, inconclusive). Over ALL swings, swings within 32 u of a wall backstab %+.1f points MORE (CI %s..%s) and swings with the victim near a wall %+.1f more: walls are associated with stabs overall (cornered victims, tight spaces), the opposite of "walls ruin it".' % (100 * (e_c['diff'] or 0), e_c['lo'], e_c['hi'], e_c['n1'], 100 * e['diff'], e['lo'], e['hi'], 100 * (e_v['diff'] or 0))
    out['verdict'], out['why'] = v, why
    out['examples'] = examples(w, near & (w.stab == 0) & (w.typ == 'circle'), 4, prefer_stab=False)
    return out


def claim_slalom(d):
    out = dict(id='C12', title='Slalom: stab right after he gets behind you, from the other side', source='P5',
               quote='this stab slalom happens immediately after they get behind you.',
               how='Slalom = in the last second the victim\'s view crossed to the opposite side while the spy was behind his view (|aim| > 135 deg on both sides of a sign flip) [op]; swing outcome within 100 u.')
    sl = d.slalom == 1
    e = dd(d, sl, ~sl); e_adj = dd(d, sl, ~sl, strat='rbr')
    out['table'] = [row('slalom swings', d, sl), row('other swings', d, ~sl)]
    out['effect'] = dict(raw=e, rear_adjusted=e_adj)
    out['sweep'] = []
    out['verdict'] = 'SUPPORTED' if sig(e_adj) == 1 else ('CONTRADICTED' if sig(e_adj) == -1 else ('MIXED' if sig(e) == 1 else 'CONTRADICTED'))
    out['why'] = 'swings right after the victim\'s view flipped across the spy backstab %+.1f points more than other swings (CI %s..%s); at the same range AND the same angle at the swing the difference is %+.1f (CI %s..%s). %s' % (100 * (e['diff'] or 0), e['lo'], e['hi'], 100 * (e_adj['diff'] or 0), e_adj['lo'], e_adj['hi'], 'The raw gap is mostly the geometry (he has just turned his back).' if sig(e_adj) != 1 else 'More than the geometry alone.')
    out['examples'] = examples(d, sl & (d.stab == 1), 5)
    return out


def claim_lookaway(d):
    circ = d.typ == 'circle'
    c = d[circ]
    out = dict(id='C11', title='Looking away from him while circling gives better angles', source='P5',
               quote='turn my view away from him, thus widening my circle... what wouldn\'t have been a stab is going to be a shoulder stab.',
               how='Spy\'s peak view error away from the victim in the 0.7 s before the swing (real spy view); circle strafes only; outcome and rear angle at the swing.')
    hi_, lo_ = c.aim_s_peak >= 60, c.aim_s_peak < 30
    out['table'] = [row('peak look-away >= 60 deg', c, hi_), row('peak look-away < 30 deg', c, lo_), dict(label='mean rear angle at swing, >= 60 deg', rate=round(float(c.loc[hi_, 'rear'].mean()), 1), n=int(hi_.sum())), dict(label='... < 30 deg', rate=round(float(c.loc[lo_, 'rear'].mean()), 1), n=int(lo_.sum()))]
    e = dd(c.reset_index(drop=True), (c.aim_s_peak >= 60).reset_index(drop=True), (c.aim_s_peak < 30).reset_index(drop=True))
    out['effect'] = e
    out['sweep'] = []
    out['verdict'] = 'SUPPORTED' if sig(e) == 1 else ('CONTRADICTED' if sig(e) == -1 else 'MIXED')
    out['why'] = 'circle strafes with a large look-away backstab %+.1f points more (CI %s..%s); mean rear angle %.0f vs %.0f deg.' % (100 * (e['diff'] or 0), e['lo'], e['hi'], out['table'][2]['rate'], out['table'][3]['rate'])
    out['examples'] = examples(d, circ & (d.aim_s_peak >= 60) & (d.stab == 1), 5)
    return out


def claim_backoff(d):
    out = dict(id='C15', title='Strafers who now and then back off become stabbable', source='P1',
               quote='players who back off now and then mid-strafe become stabbable.',
               how='Victims that strafe >= 60 % of the last second: share of S key presses in the window 10-50 % ("intermittent") vs < 5 % ("never").')
    s = d[d.v_strafe >= 0.6]
    inter, never = (s.v_s >= 0.1) & (s.v_s <= 0.5), s.v_s < 0.05
    e = dd(s.reset_index(drop=True), inter.reset_index(drop=True), never.reset_index(drop=True))
    out['table'] = [row('intermittent back-off', s, inter), row('never backs off', s, never)]
    out['effect'] = e
    out['sweep'] = []
    out['verdict'] = verdict_from(e)
    out['why'] = 'strafers that mix in backward steps are stabbed %+.1f points more often (CI %s..%s).' % (100 * (e['diff'] or 0), e['lo'], e['hi'])
    out['examples'] = examples(s, inter & (s.stab == 1), 4)
    return out


def claim_matched(d):
    out = dict(id='C10b', title='Use the stab that fits his level', source='P5',
               quote='once you figure out a person\'s level all you have to do is to keep going for the same type of stab on him over and over.',
               how='For each swing: victim level from his last second (levels 0, 1, 3, 4, 4.1) and the spy\'s stab type from his own keys. "Matched" = the stab the tutorial prescribes for that level (matador for 0, circle for 1, glue for 3, backpedal for 4, glue for 4.1). Stratified by range and level.')
    x = d[d.lvl.isin(list(PRESCRIBED)) & d.typ.notna()].copy().reset_index(drop=True)
    x['matched'] = [PRESCRIBED[l] == t for l, t in zip(x.lvl, x.typ)]
    e = dd(x, x.matched, ~x.matched, strat='rbl')
    tab = []
    for l in ['0', '1', '3', '4', '4.1']:
        for t in ['matador', 'circle', 'glue', 'backpedal', 'other']:
            m = (x.lvl == l) & (x.typ == t)
            if m.sum() >= 15:
                r = row('%s | %s' % (l, t), x, m)
                r['level'], r['stab_type'], r['prescribed'] = l, t, PRESCRIBED[l] == t
                tab.append(r)
    out['table'] = tab
    wins, tot = [], 0
    for l in ['0', '1', '3', '4']:
        cells = [r for r in tab if r['level'] == l and r['stab_type'] != 'other' and r['n'] >= 40]
        pres = [r for r in cells if r['prescribed']]
        if pres and len(cells) >= 2:
            tot += 1
            if pres[0]['rate'] >= max(r['rate'] for r in cells) - 1e-9:
                wins.append(l)
    e['levels_where_prescribed_is_best'] = wins; e['levels_compared'] = tot
    out['effect'] = e
    out['sweep'] = []
    if sig(e) == 1 and tot and len(wins) > tot / 2:
        out['verdict'] = 'SUPPORTED'
    elif sig(e) == -1 or (tot and not wins):
        out['verdict'] = 'CONTRADICTED'
    else:
        out['verdict'] = 'MIXED'
    out['why'] = 'pooled, prescribed-for-level stabs backstab %+.1f points more than other types at the same level and range (CI %s..%s), but the prescribed stab is the best of the four types in only %d of %d levels (%s): the pooled gain is carried by level 0 (matador vs W/S-only victims). Stab types are crude labels from our own key rules.' % (100 * (e['diff'] or 0), e['lo'], e['hi'], len(wins), tot, ', '.join(wins) or 'none')
    out['examples'] = examples(x, x.matched & (x.stab == 1), 5)
    return out


def level_stability(df):
    """does a player keep his level? split-half over demos, victims with enough attempts"""
    out = dict(id='C10a', title='A player\'s level is stable ("your level is what your fingers know")', source='P5',
               quote='your level is what your fingers know.',
               how='Victims with >= 12 swings against them in >= 4 demos; swings split by demo parity into two halves; per-victim share of each level in each half; Spearman correlation across victims (null = shuffled victims).')
    x = df[(df['range'] <= 150) & df.lvl.notna() & (df.vic_sid != '')].copy()
    cnt = x.groupby('vic_sid').agg(n=('stab', 'size'), nd=('stem', 'nunique'))
    keep = cnt[(cnt.n >= 12) & (cnt.nd >= 4)].index
    x = x[x.vic_sid.isin(keep)]
    ranks = {s: i for i, s in enumerate(sorted(x.stem.unique()))}
    x['half'] = x.stem.map(ranks) % 2
    tab = []
    from scipy.stats import spearmanr
    rng = np.random.default_rng(0)
    res = {}
    for L in ['0', '1', '3', '4']:
        sh = x.assign(isL=(x.lvl == L).astype(float)).groupby(['vic_sid', 'half']).isL.mean().unstack()
        sh = sh.dropna()
        if len(sh) < 8:
            continue
        r = spearmanr(sh[0], sh[1])[0]
        null = [spearmanr(sh[0], rng.permutation(sh[1].values))[0] for _ in range(200)]
        res[L] = float(r)
        tab.append(dict(label='level %s: split-half correlation of share' % L, rate=round(float(r), 3), lo=round(float(np.percentile(null, 2.5)), 3), hi=round(float(np.percentile(null, 97.5)), 3), n=int(len(sh))))
    out['table'] = tab
    out['effect'] = res
    out['sweep'] = []
    m = np.mean(list(res.values())) if res else np.nan
    out['verdict'] = 'SUPPORTED' if m > 0.3 else ('MIXED' if m > 0.15 else 'CONTRADICTED')
    out['why'] = 'average split-half correlation %.2f across levels (shuffle null about 0 +- 0.15). Victims in this table are mostly repeat opponents (the recorders\' regulars), and the level comes from decoded keys + a threshold rule.' % m
    out['examples'] = []
    return out


def bearing_determinism(stems, limit=160):
    """C6: is a victim's strafe direction a function of where the spy is relative to him?"""
    import demo.ptrack as P, demo.pairs as PR
    rng = np.random.default_rng(0)
    stems = list(rng.permutation(stems))[:limit]
    side_hit, pers_hit, n_side, n_pers = 0, 0, 0, 0
    pairs_ = []
    for s in stems:
        try:
            pt = P.PT(s)
        except Exception:  # noqa
            continue
        spies = [i for i, c in enumerate(pt.cols) if c['cls'] == 8]
        for a in spies:
            for b in PR.enemies(pt, a):
                if pt.cols[b]['recorder']:
                    continue
                pr = PR.pair(pt, a, b)
                ks = pt.A['ks'][:, b]
                m = (np.abs(ks) == 1) & (pr['d'] < 250) & (np.abs(pr['aim_b']) > 20) & (np.abs(pr['aim_b']) < 160)
                m[0] = False
                side = np.sign(pr['aim_b'])
                idx = np.flatnonzero(m)
                pairs_.append((ks[idx] * side[idx], ks[idx], np.r_[ks[idx[1:]] == ks[idx[:-1]], False]))
    if not pairs_:
        return None
    toward = np.concatenate([p[0] for p in pairs_]); pers = np.concatenate([p[2] for p in pairs_])
    ptoward = float((toward == 1).mean())
    return dict(n=int(len(toward)), p_ks_equals_side=ptoward, side_determinism=max(ptoward, 1 - ptoward), persistence=float(pers.mean()))


def claim_bearing(stems):
    r = bearing_determinism(stems)
    out = dict(id='C6', title='Which way he strafes depends only on where you are relative to him', source='P1',
               quote='the direction in which he\'s strafing only depends on where you are in relation to him.',
               how='Blocks where a victim strafes with the spy 20-160 deg off his view, within 250 u. Determinism = how often his strafe key matches (or opposes) the side the spy is on, vs the plain persistence of his own previous key. 160 sampled demos, decoded keys.')
    if r is None:
        out.update(table=[], effect={}, sweep=[], verdict='NOT MEASURABLE', why='no data', examples=[])
        return out
    out['table'] = [dict(label='strafe key follows the spy\'s side (same or always opposite)', rate=round(r['side_determinism'], 3), n=r['n']), dict(label='strafe key equals his own previous key (persistence)', rate=round(r['persistence'], 3), n=r['n'])]
    out['effect'] = r
    out['sweep'] = []
    out['verdict'] = 'MIXED'
    out['why'] = 'his key matches the spy\'s side %.0f %% of the time (0.5 = no relation) but repeats his own previous key %.0f %%: the side the spy is on explains part of the direction, his own habit explains more.' % (100 * r['side_determinism'], 100 * r['persistence'])
    out['examples'] = []
    return out


def claim_reset(d):
    out = dict(id='C16', title='Turning the strafe resets the stab angle', source='P1',
               quote='he takes a step forwards which allows him to take a step backwards... reset the stab and turn it 90 degrees.',
               how='Reset = the victim holds S for >= 0.18 s after moving and his heading turns >= 60 deg [op, decoded keys]. Swings whose last 1.2 s contain a reset vs swings without one; all victims and level-1 victims; backstab rate, range-stratified.')
    r = d.v_reset == 1
    lv1 = d.lvl == '1'
    out['table'] = [row('reset in the last 1.2 s', d, r), row('no reset', d, ~r), row('reset, level-1 victims', d, r & lv1), row('no reset, level-1 victims', d, ~r & lv1),
                    dict(label='share of swings against level-1 victims that follow a reset', rate=round(float((r & lv1).sum() / max(lv1.sum(), 1)), 3), n=int(lv1.sum()))]
    e = dd(d, r, ~r); e1 = dd(d, r & lv1, ~r & lv1)
    out['effect'] = dict(all=e, level1=e1)
    out['sweep'] = []
    out['verdict'] = verdict_from(e, expect_pos=False)
    out['why'] = 'swings right after a reset backstab %+.1f points (CI %s..%s) vs swings without one; against level-1 victims %+.1f. Negative = the reset really takes the angle away.' % (100 * (e['diff'] or 0), e['lo'], e['hi'], 100 * (e1['diff'] or 0))
    out['examples'] = examples(d, r & (d.stab == 0), 4, prefer_stab=False) + examples(d, r & (d.stab == 1), 2)
    return out


def claim_inside(d):
    out = dict(id='C17', title='Against turners, go for the inside stab (stay in his turning circle, backpedal into him)', source='P1/P3',
               quote='let him get to your side for just a second and go for a split second backpedal stab.',
               how='Among swings that follow a reset: INSIDE = spy within 60 u of him from just before the reset to the swing and holding S; OUTSIDE = spy still >= 90 u away at the reset and not inside (the wide circle). Range-stratified; decoded victim keys.')
    x = d[d.v_reset == 1].reset_index(drop=True)
    ins, outs = x.s_inside == 1, x.s_outside == 1
    oth = ~ins & ~outs
    out['table'] = [row('inside stab attempts', x, ins), row('wide circle attempts', x, outs), row('other attempts after a reset', x, oth)]
    if ins.sum() >= 20 and outs.sum() >= 20:
        e = dd(x, ins, outs)
    else:
        e = dict(diff=None, lo=None, hi=None, n1=int(ins.sum()), n0=int(outs.sum()), raw=None)
    out['effect'] = e
    out['sweep'] = []
    if e['diff'] is None:
        out['verdict'] = 'MIXED'; out['why'] = 'too few inside (%d) or outside (%d) attempts to compare.' % (e['n1'], e['n0'])
    else:
        out['verdict'] = verdict_from(e, expect_pos=True)
        out['why'] = 'after a reset, inside attempts backstab %.1f points %s than the wide circle (CI %s..%s, n %d vs %d). Caution: observational — an attempt ends up inside mostly because the circle already failed, so this compares how attempts end, not what a deliberate inside stab would do.' % (abs(100 * e['diff']), 'more' if e['diff'] >= 0 else 'less', e['lo'], e['hi'], e['n1'], e['n0'])
    out['examples'] = examples(x, ins & (x.stab == 1), 4)
    return out


NOT_MEASURABLE = [
    ('C8', 'Circle strafes take less flame but get hit first by melee', 'P1', 'needs the enemy weapon per damage tick; hurt events carry only the attacker\'s weapon id, with no per-class weapon table and no healing/flame uptime.'),
    ('C9', 'Level-3 victims switch to backing off only at the ends of their oscillation', 'P2', 'needs oscillation segmentation with spot positions; planned but not implemented in this pass.'),
    ('C13', 'Taking the inside of a corner / double corners raise backpedal success', 'P1', 'needs corner topology and static-prop collision; the BSP has walls but no props, so corners are unreliable.'),
    ('C14', '4.3 players cut corners when you turn your back, not when your position is unknown', 'P4', 'needs line-of-sight and the victim\'s knowledge of the spy; neither is in the demo.'),
]


def main():
    df, d = load()
    os.makedirs(OUT, exist_ok=True)
    print(len(df), 'swings;', len(d), 'analysable (<=100 u, real spy keys, decoded victim keys)')
    stems = sorted(df.stem.unique())
    claims = [claim_matador(d), claim_toward(d), claim_adjust(d), claim_backward(d), claim_clutchy(d), claim_bearing(stems), claim_walls(d), level_stability(df), claim_matched(d), claim_lookaway(d), claim_slalom(d), claim_backoff(d), claim_reset(d), claim_inside(d)]
    for cid, title, src, why in NOT_MEASURABLE:
        claims.append(dict(id=cid, title=title, source=src, quote='', how='', table=[], effect={}, sweep=[], verdict='NOT MEASURABLE', why=why, examples=[]))
    lv = d.lvl.value_counts(normalize=True).round(3).to_dict()
    ty = d.typ.value_counts(normalize=True).round(3).to_dict()
    meta = dict(n_swings=int(len(df)), n_analysed=int(len(d)), n_demos=int(df.stem.nunique()), stab_rate=round(float(d.stab.mean()), 4), level_share=lv, stab_type_share=ty,
                level_stab_rate={k: round(float(v), 3) for k, v in d.groupby('lvl').stab.mean().items()}, recorders=df.spy_sid.value_counts().head(5).to_dict(),
                notes=['observational: both players react to each other', 'victim keys are decoded from motion (97 % exact where distinguishable, 65 % overall)', 'thresholds are ours [op]; the tutorial gives none', 'maps lose props: wall features are lower bounds'])
    json.dump(dict(meta=meta, claims=claims), open(os.path.join(OUT, 'cstrafe.json'), 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    md = ['# Circle-strafing study (Phase 2)', '', 'Spec: the five tutorial transcripts in `circlestrafing/` (the "Counter to Counter" file is empty). The author gives no numbers, so every threshold is ours (`[op]`) and swept where it matters.', '',
          '%d swings from %d demos (%d analysable: within 100 u, real spy keys, decoded victim keys). Observational: both players react to each other.' % (meta['n_swings'], meta['n_demos'], meta['n_analysed']), '',
          '| id | claim | verdict | why |', '|---|---|---|---|']
    for c in claims:
        md.append('| %s | %s | **%s** | %s |' % (c['id'], c['title'], c['verdict'], c['why']))
    open(os.path.join(OUT, 'cstrafe.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md[6:]))


if __name__ == '__main__':
    main()
