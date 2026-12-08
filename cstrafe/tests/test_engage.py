"""Engagement and level profile rules on constructed data."""
import numpy as np
import pandas as pd
from cstrafe import engage as E
from cstrafe import profiles as PF


def kv(kf, ks, vr):
    n = 25
    return np.full(n, float(kf)), np.full(n, float(ks)), np.full(n, float(vr))


def test_standing_is_not_a_level():
    kf, ks, vr = kv(0, 0, 0)
    assert E.level_of_window(kf, ks, vr, 0.06) == 'still'


def test_level_rules_in_engaged_windows():
    kf, ks, vr = kv(1, 0, 120)
    assert E.level_of_window(kf, ks, vr, 0.06) == '0'                    # W only, no strafe: level 0
    kf, ks, vr = kv(1, 1, 120)
    assert E.level_of_window(kf, ks, vr, 0.06) == '1'                    # strafing and closing: level 1
    kf, ks, vr = kv(1, 1, -120)
    assert E.level_of_window(kf, ks, vr, 0.06) == '4'                    # strafing and moving away: level 4
    ks = np.tile([1., 1., 1., -1., -1., -1.], 5)[:25]
    assert E.level_of_window(np.ones(25), ks, np.zeros(25), 0.06) in ('3', '3j')   # side to side at constant distance


def test_pearson_rows():
    x = np.tile(np.arange(10.), (2, 1)); y = np.vstack([np.arange(10.), -np.arange(10.)])
    r = E.pearson_rows(x, y)
    assert r[0] > 0.99 and r[1] < -0.99


def test_label_structure():
    assert PF.label_for({'1': 0.8, '4': 0.1, '3': 0.1})[0] == '1'
    assert PF.label_for({'1': 0.5, '3': 0.3, '4': 0.2})[0] == '3/1'      # level 3 pairs with one other level
    lab, prim, sw = PF.label_for({'1': 0.55, '4': 0.45})
    assert prim == '1' and sw and '4/4.1' in lab                          # two non-3 families in use: he switches


def _tab(n, mode='1'):
    rows = [dict(stem='s%d' % i, fid=0, a_sid='x', b_sid='y', a_cls=8, b_cls=8, dur=4.0, outcome='none', mode=mode, **{('n_' + c): (3 if c == mode else 0) for c in E.LEVEL_CODES}) for i in range(n)]
    return pd.DataFrame(rows)


def test_evidence_is_confidence_not_a_fixed_count():
    one = PF.profile(_tab(1), 'x', 8)
    assert one['state'] == 'unsure' and one['needed'] is not None            # a single weak fight: not enough, and it says how many more
    two = PF.profile(_tab(2), 'x', 8)
    assert two['state'] in ('likely', 'clear') and two['label'] == '1'       # two consistent fights can already tell
    six = PF.profile(_tab(6), 'x', 8)
    assert six['state'] == 'clear' and six['label'] == '1'


def test_a_mixed_player_stays_unsure_longer():
    rows = []
    for i, m in enumerate(['1', '4', '1', '4', '1', '4']):
        rows.append(dict(stem='s%d' % i, fid=0, a_sid='x', b_sid='y', a_cls=8, b_cls=8, dur=4.0, outcome='none', mode=m, **{('n_' + c): (3 if c == m else 0) for c in E.LEVEL_CODES}))
    p = PF.profile(pd.DataFrame(rows), 'x', 8)
    assert p['state'] != 'clear' and p['switches']


def test_one_inside_is_part_of_the_level():
    """a level-1 player who turns the strafe in most of his level-1 fights is labelled '1 inside' (the counter changes to the inside stab)"""
    rows = []
    for i, m in enumerate(['1i', '1i', '1i', '1', '1i', '1i']):
        rows.append(dict(stem='s%d' % i, fid=0, a_sid='x', b_sid='y', a_cls=8, b_cls=8, dur=4.0, outcome='none', mode=m, n_1i=2 if m == '1i' else 0,
                         **{('n_' + c): (3 if c == '1' else 0) for c in E.LEVEL_CODES}))
    p = PF.profile(pd.DataFrame(rows), 'x', 8)
    assert p['label'] == '1 inside' and p['primary_detail'] == '1i'
    assert p['inside']['fights'] == 5 and p['inside']['of_level1'] == 6
    plain = PF.profile(_tab(6), 'x', 8)
    assert plain['label'] == '1' and plain['inside']['fights'] == 0


def test_turns_strafe_detects_a_reset():
    n = 25
    kf = np.r_[np.ones(10), -np.ones(6), np.zeros(9)]; ks = np.r_[np.ones(10), np.zeros(15)]
    ang = np.r_[np.zeros(10), np.linspace(0, np.pi / 2, 6), np.full(9, np.pi / 2)]
    vx, vy = 250 * np.cos(ang), 250 * np.sin(ang)
    assert E.turns_strafe(kf, ks, vx, vy)
    assert not E.turns_strafe(np.ones(n), np.ones(n), np.full(n, 250.0), np.zeros(n))


def test_fight_range_depends_on_the_class_pair():
    """TODO 16: two non-spies fight at mid range (600 u); with a spy in it, knife range (350 u)"""
    from cstrafe.engage import d_max_for, D_MAX, D_MAX_RANGED
    assert d_max_for(8, 1) == d_max_for(3, 8) == D_MAX == 350.0
    assert d_max_for(3, 3) == d_max_for(1, 4) == D_MAX_RANGED == 600.0


def test_one_level_per_player_outside_spy_v_spy():
    """user 2026-11-27: nobody is 'level 1 and level 4'; only spy v spy may show two (a spy going for the stab moves like a level 4)"""
    rows = []
    for i, m in enumerate(['1', '4', '1', '4', '1', '4', '1']):
        rows.append(dict(stem='s%d' % i, fid=0, a_sid='x', b_sid='y', a_cls=3, b_cls=8, dur=4.0, outcome='none', mode=m, **{('n_' + c): (3 if c == m else 0) for c in E.LEVEL_CODES}))
    p = PF.profile(pd.DataFrame(rows), 'x', 3)
    assert ' + ' not in (p['label'] or '') and not p['switches'] and p['state'] == 'unsure' and not p['spy_v_spy']
