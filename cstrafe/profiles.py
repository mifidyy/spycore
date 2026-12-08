"""Level profiles per player from ENGAGED windows only (cstrafe/engage.py), following the tutorial's structure:

* families: level 0 (W/S only), level 1 (strafes towards), level 4 family (4, 4.1: strafes away/around), level 3 (side to side; juking = very fast 3).
* a player normally sits in ONE of {0, 1, 4-family}; level 3 may be paired with one of them (3/1, 3/4, 3/4.1) because it is only used while strafing around at a distance.
* a player who keeps using two different non-3 families (second share >= 25 %) is flagged 'switches' = he thinks about it and changes level on purpose (spy MGE).
* level can change with class / weapon: profiles are kept per class.
* verdict needs >= MIN_FIGHTS fights of >= 3 s in which he was really fighting the enemy; otherwise the numbers are shown as 'not enough fights'.
Unclassified windows (the rules fit no level) are reported separately and never hidden.
"""
import json, os
import numpy as np
import pandas as pd
from cstrafe.engage import OUT, LEVEL_CODES
from cstrafe.movement import mirror_read
from cstrafe.levels import PRESCRIBED
from spycore.paths import FINDINGS

MIN_FIGHTS = 5
FAM = {'0': '0', '1': '1', '3': '3', '3j': '3', '4': '4', '4.1': '4', '4.2': '4'}
# 4.3 (cuts the corner) is a habit on top of a level, like juking: a player gets the '4.3/' prefix when he cut the inside of his enemy's curve at least CUT_MIN times
# and his cuts per minute of fighting are in the top CUT_TOP of his class (spies cut ~15x more often than other classes, so one number for all is wrong).
# The per-class rates are set from the whole corpus when load_table() runs (CUT_RATE); levels_summary.json 'cut_rate_per_min' has them.
CUT_MIN, CUT_TOP = 3, 0.20
CUT_RATE = {8: 3.9, None: 1.3}                     # fallback (2026-11-26 corpus, p80); replaced by load_table()
CUT_MED = {8: 2.2, None: 0.15}


def fight_row(stem, k, fi):
    """one row of the level table from one fight of an engage4 file (also used by cstrafe.textbook on synthetic fights)"""
    cnt = [0] * len(LEVEL_CODES)
    for w in fi['windows']:
        if w[1] >= 0:
            cnt[w[1]] += 1
    nonlv = [c for c in LEVEL_CODES if c not in ('mixed', 'still')]
    cl = {c: cnt[LEVEL_CODES.index(c)] for c in nonlv}
    fam = {}
    for c, v in cl.items():
        fam[FAM[c]] = fam.get(FAM[c], 0) + v
    top = None
    if fam and max(fam.values()) >= 2:                               # the family first (0, 1, 3, 4 = 4 / 4.1 / 4.2), then the code inside it: split level-4 windows must not lose to level 1
        tf = max(fam, key=fam.get)
        top = max((c for c in cl if FAM[c] == tf), key=cl.get)
        if tf == '4':
            top = '4'
    n1i = sum(1 for w in fi['windows'] if len(w) > 4 and w[4])            # level-1 windows in which he turned the strafe
    if top == '1' and n1i >= 1 and n1i >= 0.25 * cl['1']:
        top = '1i'                                                   # the tutorial's '1 inside' player: level 1 who turns the strafe
    n4f = cl.get('4', 0) + cl.get('4.1', 0) + cl.get('4.2', 0)
    if top == '4':                                                   # 4.2 (kept widening; rare, the 'amazing' level) or 4.1 (went around and backed off, again and again):
        sub = [c for c in ('4.2', '4.1') if cl.get(c, 0) >= 2 and cl[c] >= 0.3 * n4f]     # >= 30 % of his level-4 windows (back-offs are short, so they rarely win the count)
        if sub:
            top = max(sub, key=cl.get)
    wy = fi.get('why', {})
    exchange = wy.get('exchange')
    retreats = exchange['retreats'] if exchange is not None else []
    if exchange is not None:
        if retreats:
            top = '4.1'
        elif top == '4.1':
            top = '4'
        elif top in ('1', '1i') and not (exchange.get('responses') and mirror_read(exchange['mirror'], exchange['orbit'])):
            top = None
    n_cut = sum(1 for w in fi['windows'] if len(w) > 5 and w[5])
    return dict(stem=stem, fid=k, mode=top, n_1i=n1i, n_cutw=n_cut, w_widen=wy.get('widen', 0), w_cuts=wy.get('cuts', 0), w_cuts_open=wy.get('cuts_open', 0), w_with=wy.get('with_', 0), w_around=wy.get('around', 0), w_rev_own=wy.get('rev_own', 0), w_passed=int(wy.get('passed', False)),
                w_resets=wy.get('resets', 0), w_backoff=len(retreats), retreat=retreats[0] if retreats else None, w_ws=wy.get('ws_only', 0), w_noinfo=wy.get('noinfo', 0), a_name=fi.get('a_name', ''), b_name=fi.get('b_name', ''), t_s=fi.get('t_s', 0.0), a=fi['a'], b=fi['b'], a_sid=fi['a_sid'], b_sid=fi['b_sid'], a_cls=fi['a_cls'], b_cls=fi['b_cls'], s0=fi['s0'], s1=fi['s1'], dur=fi['dur'],
                outcome=fi['outcome'], n_win=len(fi['windows']), real_keys=fi['real_keys'], map=fi['map'], **{'n_' + c: v for c, v in zip(LEVEL_CODES, cnt)})


from demo.blacklist import BLACKLIST_MAPS            # maps whose fights are never used (training maps: tr_walkway, tr_spy_*)


def load_table():
    rows = []
    for f in sorted(os.listdir(OUT)):
        if not f.endswith('.json'):
            continue
        d = json.load(open(os.path.join(OUT, f)))
        for k, fi in enumerate(d['fights']):
            rows.append(fight_row(d['stem'], k, fi))
    df = pd.DataFrame(rows)
    if len(df) and 'map' in df:
        df = df[~df['map'].fillna('').str.lower().str.startswith(BLACKLIST_MAPS)].reset_index(drop=True)
    set_cut_rates(df)
    return df


def set_cut_rates(tab):
    """per class: the cut rate (per minute of fighting) at the top CUT_TOP of player+class rows with >= 2 min of fights, and the median (for the 'most players' sentence)"""
    if 'w_cuts' not in tab or not len(tab):
        return
    g = tab.groupby(['a_sid', 'a_cls']).agg(c=('w_cuts', 'sum'), m=('dur', 'sum'))
    g = g[g.m >= 120]
    r = (g.c / g.m * 60)
    cls = r.index.get_level_values(1)
    for k, rr in ((8, r[cls == 8]), (None, r[cls != 8])):
        if len(rr) >= 20:
            CUT_RATE[k] = round(float(rr.quantile(1 - CUT_TOP)), 2); CUT_MED[k] = round(float(rr.median()), 2)


def label_for(shares):
    """tutorial-style label from window shares among classified windows: '1', '3/1', '4', '1 + 4 (switches)' ..."""
    fam = {'0': shares.get('0', 0.0), '1': shares.get('1', 0.0), '4': shares.get('4', 0.0) + shares.get('4.1', 0.0) + shares.get('4.2', 0.0)}
    three = shares.get('3', 0.0) + shares.get('3j', 0.0)
    tot_non3 = sum(fam.values())
    if tot_non3 < 0.05 and three < 0.3:
        return None, None, False
    order = sorted(fam.items(), key=lambda t: -t[1])
    primary = order[0][0] if order[0][1] > 0 else None
    sec = order[1] if len(order) > 1 else (None, 0)
    switches = bool(primary and tot_non3 > 0 and sec[1] / tot_non3 >= 0.30)
    if three >= 0.3 and (primary is None or order[0][1] < 0.15):
        return '3', None, False
    base = primary or '3'
    if primary == '4' and shares.get('4.1', 0.0) > 0.25 * fam['4']:
        base = '4/4.1'
    label = ('3/' + base) if three >= 0.25 and primary else base
    if switches:
        label += ' + ' + ('4/4.1' if sec[0] == '4' else sec[0])
    return label, primary, switches


FAMS = ('0', '1', '3', '4')
FAM_OF = {'0': '0', '1': '1', '1i': '1', '3': '3', '3j': '3', '4': '4', '4.1': '4', '4.2': '4'}
PRIOR = 0.3                               # weak Dirichlet prior: two consistent fights are enough, one weak fight is not


def top_confidence(c, n_mc=4000, seed=0):
    """P(the leading family is really the most common one) under a weak Dirichlet prior (Monte Carlo)"""
    rng = np.random.default_rng(seed)
    a = np.array([c[f] for f in FAMS], float) + PRIOR
    d = rng.dirichlet(a, n_mc)
    top = int(np.argmax(a))
    return float((d.argmax(1) == top).mean())


def more_needed(c, target=0.9, cap=25):
    """how many more fights like the ones seen so far would make the verdict clear (None = the pattern itself is mixed)"""
    tot = sum(c.values())
    if tot <= 0:
        return None
    for k in range(1, cap + 1):
        if top_confidence({f: c[f] + k * c[f] / tot for f in FAMS}) >= target:
            return k
    return None


def fight_weight(row):
    """a fight whose windows are long and consistent counts double: one long, clean fight is already informative"""
    cl = [row['n_' + k] for k in ('0', '1', '3', '3j', '4', '4.1', '4.2') if 'n_' + k in row]          # '1i' fights are counted inside n_1
    tot = sum(cl)
    return 2.0 if tot >= 8 and max(cl) / max(tot, 1) >= 0.85 else 1.0


def explain(d, label=None):
    """WHY: plain sentences from his fights (rows of load_table), in the order a spy would check them (DIGEST 'Recognising a level')."""
    n = len(d)
    if n == 0:
        return []
    for c in ('w_with', 'w_around', 'w_rev_own', 'w_passed', 'w_resets', 'w_backoff', 'w_ws', 'w_widen', 'w_cuts', 'w_cuts_open'):
        if c not in d:
            d = d.assign(**{c: 0})
    out = []
    vc = d['mode'].dropna().replace({'1i': '1i'}).value_counts()
    NM = {'0': 'level 0/2', '1': 'level 1', '1i': '1 inside', '3': 'level 3', '3j': 'level 3 juking', '4': 'level 4', '4.1': 'level 4.1', '4.2': 'level 4.2'}
    if len(vc):
        out.append(dict(key='votes', text='Fights that showed one level (the verdict counts these): ' + ', '.join('%s ×%d' % (NM.get(k, k), v) for k, v in vc.items()) +
                        ('; %d more fights showed none.' % (n - int(vc.sum())) if n > vc.sum() else '.'), points=None))
    else:
        out.append(dict(key='votes', text='None of his %d fights showed one level clearly yet.' % n, points=None))
    W_, R_ = int(d.w_with.sum()), int(d.w_around.sum())
    if W_ + R_ >= 6:
        ws = W_ / (W_ + R_)
        out.append(dict(key='with', text='When both moved sideways, they moved in the same direction %d %% of the time.' % round(100 * ws), points=None))
    else:
        out.append(dict(key='with', text='His enemies hardly strafed at him, so how he answers a strafe is not visible yet.', points=None))
    np_ = int(d.w_passed.sum())
    if np_:
        out.append(dict(key='passed', text='The opponent reached his side or back in %d of %d fights.' % (np_, n), points=None))
    for key, k, lvl, txt in (('reset', int((d['mode'] == '1i').sum()), '1i', 'Showed mirroring and a turned strafe in %d of %d fights.'),
                              ('points', int((d.w_rev_own >= 2).sum()), '3', 'Changed direction on his own rhythm (between two points) in %d of %d fights.'),
                              ('backoff', int((d.w_backoff > 0).sum()), '4.1', 'Showed sustained circling into an active back-off in %d of %d fights.'),
                              ('widen', int((d.w_widen > 0).sum()), '4.2', 'Went around and kept widening the circle (moving out, never close) in %d of %d fights.'),
                              ('ws', int((d.w_ws > 0).sum()), '0', 'Moved only forwards/backwards, no strafe, in %d of %d fights.')):
        if k >= 1 and (k >= 2 or n <= 3) and k / n >= 0.15:                 # rare things are noise, not a reason
            out.append(dict(key=key, text=txt % (k, n), points=lvl if k / n >= 0.3 else None))
    nc, mins = int(d.w_cuts.sum()), float(d.dur.sum()) / 60
    if nc >= 1:
        no = int(d.w_cuts_open.sum())
        cls = int(d.a_cls.iloc[0]) if d.a_cls.nunique() == 1 else None
        ck = 8 if cls == 8 else None
        out.append(dict(key='cuts', text='Cut the inside of his enemy\'s curve %d times (%s) in %.1f min of fighting: %.1f per minute (most %s: %.1f; top 20 %%: %.1f or more).' %
                        (nc, 'all in the open' if no == nc else 'none in the open' if no == 0 else '%d in the open' % no, mins, nc / max(mins, 1e-6),
                         'spies' if ck == 8 else 'other classes', CUT_MED[ck], CUT_RATE[ck]),
                        points='4.3' if cuts_43(nc, mins, cls) else None))
    return out


def cuts_43(nc, mins, cls=None):
    """enough corner cuts to call him a 4.3 (the '4.3/' prefix): top CUT_TOP of his class"""
    return nc >= CUT_MIN and nc / max(mins, 1e-6) >= CUT_RATE[8 if cls == 8 else None]


def profile(tab, sid, cls=None, vs=None, min_fights=MIN_FIGHTS, stem=None):
    """level of one player (optionally one class, optionally only fights against one opponent). Evidence is judged by confidence, not by a fixed count."""
    d = tab[tab.a_sid == sid]
    if cls is not None:
        d = d[d.a_cls == cls]
    if vs is not None:
        d = d[d.b_sid == vs]
    if stem is not None:
        d = d[d.stem == stem]
    out = dict(n_fights=int(len(d)), seconds=round(float(d.dur.sum()), 1))
    cnt = {c: int(d['n_' + c].sum()) for c in LEVEL_CODES}
    total = sum(cnt.values())
    out['windows'] = total; out['unclassified_share'] = round(cnt['mixed'] / total, 3) if total else None; out['standing_share'] = round(cnt['still'] / total, 3) if total else None
    out['counts'] = cnt
    voters = d.dropna(subset=['mode'])
    w = {f: 0.0 for f in FAMS}
    for _, r in voters.iterrows():
        w[FAM_OF[r['mode']]] += fight_weight(r)
    wt = sum(w.values())
    out['voting_fights'] = int(len(voters))
    shares = {f: (w[f] / wt if wt else 0.0) for f in FAMS}
    # keep 4.1 visible inside the level-4 family when it is a notable part of it
    n41 = int((voters['mode'] == '4.1').sum()); n4 = int((voters['mode'] == '4').sum()); n42 = int((voters['mode'] == '4.2').sum())
    out['shares'] = {f: round(v, 3) for f, v in shares.items()}
    out['shares_detail'] = {c: round(float((voters['mode'] == c).sum() / max(len(voters), 1)), 3) for c in ('0', '1', '1i', '3', '3j', '4', '4.1', '4.2')}
    n1 = int(voters['mode'].isin(['1', '1i']).sum()); n1i = int((voters['mode'] == '1i').sum())
    out['inside'] = dict(fights=n1i, of_level1=n1, share=round(n1i / n1, 3) if n1 else None)        # '1 inside': of his level-1 fights, how many had him turning the strafe
    out['why'] = explain(d)
    if wt == 0:
        out.update(state='none', confidence=0.0, label=None, primary=None, switches=False, needed=None, enough=False)
        return out
    conf = top_confidence(w)
    out['confidence'] = round(conf, 2)
    out['state'] = 'clear' if conf >= 0.9 else ('likely' if conf >= 0.75 else 'unsure')
    if len(voters) >= 12 and conf < 0.75:
        out['state'] = 'mixed'                                   # plenty of fights and no single level: he uses several (the 'thinking' player)
    out['enough'] = out['state'] != 'unsure'
    sh = dict(shares)
    sh['4.1'] = 0.0
    label, primary, switches = label_for({'0': sh['0'], '1': sh['1'], '3': sh['3'], '4': sh['4'], '3j': 0.0, '4.1': 0.0})
    # ONE level per player (user, 2026-11-27): a level is a reflex, so nobody is 'level 1 and level 4'. The only exception is spy v spy: a spy going for the stab moves
    # like a level 4 whatever his level (TODO Direction; top hat: a counter movement). Everywhere else two levels mean the reads were noisy -> the leading one, not sure.
    svs = bool(len(d)) and float((d.a_cls == 8).mean()) >= 0.5 and float((d.b_cls == 8).mean()) >= 0.5
    out['spy_v_spy'] = svs
    if not svs:
        if label and ' + ' in label:
            label = label.split(' + ')[0]
        switches = False
        if out['state'] == 'mixed':
            out['state'] = 'unsure'
        if out['state'] in ('clear', 'likely') and primary and shares.get(primary, 0) < 0.6:
            out['state'] = 'unsure'                              # the leading level has less than 60 % of the fights: not a level yet
    sub = '4.1' if n41 >= n42 else '4.2'                                  # the level-4 family: 4.1 or 4.2 when it is a big part of his level-4 fights
    nsub = max(n41, n42)
    if label and primary == '4' and nsub > 0.4 * (n41 + n42 + n4):
        label = (sub + label[1:]) if label.startswith('4') else label.replace('/4', '/' + sub, 1)
    nc, mins = int(d['w_cuts'].sum()) if 'w_cuts' in d else 0, float(d.dur.sum()) / 60
    out['cuts'] = dict(n=nc, open=int(d['w_cuts_open'].sum()) if 'w_cuts_open' in d else 0, per_min=round(nc / mins, 2) if mins > 0 else None, fights=int((d['w_cuts'] > 0).sum()) if 'w_cuts' in d else 0)
    if label and n1 >= 2 and n1i >= 0.4 * n1 and ('1' in label.split(' + ')[0].split('/')):
        label = label.replace('1', '1 inside', 1)                          # level 1 AND he turns the strafe: the counter changes (inside stab), so it is part of the level
    if label and cuts_43(nc, mins, cls if cls is not None else (int(d.a_cls.iloc[0]) if len(d) and d.a_cls.nunique() == 1 else None)):
        label = ('3/4.3/' + label[2:]) if label.startswith('3/') else '4.3/' + label      # a corner cutter: the habit goes in front, like level 3
    out['primary_detail'] = ('1i' if primary == '1' and n1 >= 2 and n1i >= 0.4 * n1 else primary)
    out['label'], out['primary'], out['switches'] = label, primary, switches
    out['needed'] = None if out['state'] in ('clear', 'mixed') else more_needed(w)
    out['enough'] = out['state'] != 'unsure'
    out['wins'] = int((d.outcome == 'won').sum()); out['losses'] = int((d.outcome == 'lost').sum())
    if len(d) >= 4:
        stems = sorted(d.stem.unique()); par = {s: i % 2 for i, s in enumerate(stems)}; h = d.stem.map(par); res = []
        for k in (0, 1):
            vk = d[h == k]['mode'].dropna().replace({'1i': '1'}); tt = len(vk)
            res.append(label_for({c: float((vk == c).sum() / tt) for c in ('0', '1', '3', '3j', '4', '4.1', '4.2')})[1] if tt >= 3 else None)
        out['halves'] = res
    return out


def corpus_summary(tab):
    """how many players get a verdict, how many classified windows, stability: printed and saved for the app"""
    res = {}
    g = tab.groupby(['a_sid', 'a_cls']).size()
    gv = tab.dropna(subset=['mode']).groupby(['a_sid', 'a_cls']).size()
    enough = gv[gv >= 2]
    res['player_classes_with_fights'] = int(len(g)); res['player_classes_enough'] = int(len(enough))
    agree, n = 0, 0
    labs = {}
    for (sid, cls) in enough.index[:2000]:
        p = profile(tab, sid, cls)
        if p.get('label') and p.get('state') in ('clear', 'likely', 'mixed'):
            lab = p['label'].split(' + ')[0]
            for k in ('4.1', '4.2', '4.3', '1 inside'):
                if k in lab:
                    labs[k] = labs.get(k, 0) + 1
            labs['verdicts'] = labs.get('verdicts', 0) + 1
        h = p.get('halves')
        if h and h[0] and h[1]:
            n += 1; agree += int(h[0] == h[1])
    res['split_half_primary_agreement'] = (agree / n) if n else None; res['split_half_n'] = n
    res['labels_with'] = labs                                            # how many player+class verdicts (clear/likely/mixed) carry 4.1 / 4.2 / 4.3 / 1 inside
    tot = {c: int(tab['n_' + c].sum()) for c in LEVEL_CODES}
    res['fight_modes'] = tab['mode'].value_counts(dropna=False).to_dict()
    res['level_windows'] = tot
    # 4.3: corner cuts per minute of fighting, per player and class (>= 2 min), and how stable it is across demos (split by demo, even/odd)
    if 'w_cuts' in tab:
        g = tab.groupby(['a_sid', 'a_cls']).agg(c=('w_cuts', 'sum'), m=('dur', 'sum'))
        g = g[g.m >= 120]
        r = g.c / g.m * 60
        res['cut_rate_per_min'] = dict(players=int(len(r)), p50=round(float(r.median()), 2), p90=round(float(r.quantile(.9)), 2),
                                       threshold_spy=CUT_RATE[8], threshold_other=CUT_RATE[None], median_spy=CUT_MED[8], median_other=CUT_MED[None])
        par = {s: i % 2 for i, s in enumerate(sorted(tab.stem.unique()))}
        h = tab.assign(h=tab.stem.map(par)).groupby(['a_sid', 'a_cls', 'h']).agg(c=('w_cuts', 'sum'), m=('dur', 'sum')).unstack('h')
        ok = (h['m'][0] >= 90) & (h['m'][1] >= 90)
        if ok.sum() >= 10:
            res['cut_rate_split_half_r'] = round(float(np.corrcoef((h['c'][0] / h['m'][0])[ok], (h['c'][1] / h['m'][1])[ok])[0, 1]), 2); res['cut_rate_split_half_n'] = int(ok.sum())
    res['fights'] = int(len(tab)); res['hours_engaged'] = round(float(tab.dur.sum()) / 3600, 1)
    return res


if __name__ == '__main__':
    tab = load_table()
    s = corpus_summary(tab)
    print(json.dumps(s, indent=1))
    json.dump(s, open(os.path.join(FINDINGS, 'V3', 'levels_summary.json'), 'w'), indent=1)
