"""level v4: with you = level 1, around you = level 4, own rhythm = level 3 (cstrafe/movement.py)"""
import numpy as np
from cstrafe import movement as MV


def _M(lat_a, lat_b, n=25, vr=0.0):
    lat_a = np.asarray(lat_a, float) * np.ones(n); lat_b = np.asarray(lat_b, float) * np.ones(n)
    return dict(lat_a=lat_a, lat_b=lat_b, vr_a=np.full(n, vr), vside_a=lat_a.copy(), speed_a=np.abs(lat_a) + 1, d=np.full(n, 200.0), aim_a=np.zeros(n),
                vx_a=np.zeros(n), vy_a=lat_a.copy())                    # no b velocity: corner_cuts finds nothing


def test_with_you_is_level_1():
    M = _M(250, 250)
    assert MV.level_of(MV.window_feats(M, 0, 25)) == '1'


def test_around_you_is_level_4_and_backing_off_is_41():
    assert MV.level_of(MV.window_feats(_M(-250, 250), 0, 25)) == '4'
    M = _M(-250, 250); M['vr_a'][-8:] = -200                              # around you, then backs off at the end
    assert MV.level_of(MV.window_feats(M, 0, 25)) == '4.1'


def test_41_requires_an_observed_arc_before_retreat():
    n, dt = 26, .06
    radial = np.zeros(n)
    distance = np.full(n, 130.)
    radial[12:18] = -230
    distance[12:18] += np.arange(6) * 13
    lat = np.zeros(n); lat[6:12] = 185
    pair = dict(d=distance, vr_a=radial, vfwd_a=radial, aim_a=np.zeros(n), aim_b=np.zeros(n),
                vt_a=lat, vt_b=lat.copy())
    valid = np.ones(n, dtype=bool)
    _, arcs = MV.exchange_masks(pair, valid, dt)
    assert MV.retreat_spans(pair, valid, dt, arcs) == [(6, 12, 18)]
    valid[9] = False
    _, arcs = MV.exchange_masks(pair, valid, dt)
    assert MV.retreat_spans(pair, valid, dt, arcs) == []
    valid[:] = True
    pair['vt_b'][:] = 0
    pair['vt_b'][12:18] = 185            # turning as he backs away cannot supply the preceding arc
    _, arcs = MV.exchange_masks(pair, valid, dt)
    assert MV.retreat_spans(pair, valid, dt, arcs) == []


def test_same_direction_at_different_speed_is_not_mirroring():
    p = dict(d=np.full(25, 110.), aim_a=np.zeros(25), aim_b=np.zeros(25),
             vt_a=np.full(25, 160.), vt_b=np.full(25, -300.))
    valid = np.ones(25, dtype=bool)
    mirrors, _ = MV.exchange_masks(p, valid, .06)
    assert not mirrors.any()
    p['vt_b'][:] = -185
    mirrors, _ = MV.exchange_masks(p, valid, .06)
    assert mirrors.all()


def test_mirroring_reads_who_reacted_to_the_reversal():
    a = np.full(25, 250.)
    b = a.copy()
    a[14:] = -250
    b[12:] = -250
    p = dict(d=np.full(25, 200.), aim_a=np.zeros(25), aim_b=np.zeros(25), vt_a=a, vt_b=-b)
    mirrors, _ = MV.exchange_masks(p, np.ones(25, dtype=bool), .06)
    assert MV.mirror_responses(p, mirrors, .06) == [14]
    p['vt_a'], p['vt_b'] = b, -a
    assert MV.mirror_responses(p, mirrors, .06) == []


def test_a_swing_cannot_turn_contact_motion_into_a_level_1_read():
    n = 25
    p = dict(d=np.full(n, 85.), vr_a=np.zeros(n), vfwd_a=np.zeros(n),
             aim_a=np.zeros(n), aim_b=np.zeros(n), vt_a=np.full(n, 200.), vt_b=np.full(n, -320.))
    valid = np.ones(n, dtype=bool)
    assert MV.encounter_level('1', p, valid, .06) is None
    assert MV.encounter_level('1', p, valid, .06, stabbed=True) == '1'


def test_own_rhythm_is_level_3():
    la = np.r_[[250] * 6, [-250] * 6, [250] * 6, [-250] * 7]
    M = _M(la, 0)
    assert MV.level_of(MV.window_feats(M, 0, 25)) in ('3', '3j')


def test_answers_to_your_reversals_are_not_level_3():
    lb = np.r_[[250] * 6, [-250] * 6, [250] * 6, [-250] * 7]
    la = np.r_[[250] * 8, [-250] * 6, [250] * 6, [-250] * 5]            # follows you 2 blocks later
    assert MV.level_of(MV.window_feats(_M(la, lb), 0, 25)) == '1'


def test_no_strafe_and_standing():
    M = _M(0, 250); M['speed_a'][:] = 250.0
    assert MV.level_of(MV.window_feats(M, 0, 25)) == '0'
    M = _M(0, 250); M['speed_a'][:] = 0.0
    assert MV.level_of(MV.window_feats(M, 0, 25)) == 'still'


def test_you_not_strafing_gives_no_information():
    assert MV.level_of(MV.window_feats(_M(250, 0), 0, 25)) is None


def test_fill_short_gaps_only():
    x = np.array([0, 1, np.nan, np.nan, 4, np.nan * 0] + [np.nan] * 8 + [10.0])
    y = MV.fill_short(x, 3)
    assert y[2] == 2 and y[3] == 3 and np.isnan(y[8])


def test_around_and_widening_is_42():
    M = _M(-250, 250, vr=-90)                                            # around you, moving outward the whole time (not a late back-off)
    M['d'] = np.linspace(150, 260, 25)
    assert MV.level_of(MV.window_feats(M, 0, 25)) == '4.2'
    M['d'] = np.linspace(150, 60, 25)                                    # came close: an ordinary level 4
    assert MV.level_of(MV.window_feats(M, 0, 25)) == '4'


def _cut_case(a_scale=1.0):
    """you (b) run a wide circle (r 420, 300 u/s, turning left); he (a) runs across from the inside and turns sharply left alongside you"""
    from scipy.ndimage import uniform_filter1d
    dt, n = 0.06, 60
    t = np.arange(n) * dt
    ang = np.radians(-40) + 300 * t / 420
    xb, yb = 420 * np.cos(ang), 420 * np.sin(ang)
    hd = np.where(t < 1.0, 0.0, np.pi / 2)
    xa = -50 + np.cumsum(300 * np.cos(hd) * dt); ya = -150 + np.cumsum(300 * np.sin(hd) * dt)
    xa, ya = uniform_filter1d(xa, 5, mode='nearest') * a_scale, uniform_filter1d(ya, 5, mode='nearest') * a_scale
    pt = type('PT', (), {})(); pt.A = dict(x=np.stack([xa, xb], 1), y=np.stack([ya, yb], 1), yaw=np.zeros((n, 2))); pt.block_s = dt
    return MV.motion(pt, 0, 1)


def test_tight_turn_inside_your_wide_curve_is_a_cut():
    assert len(MV.corner_cuts(_cut_case())) == 1
    assert len(MV.corner_cuts(_cut_case(a_scale=2.5))) == 0              # the same turn outside your curve is not a cut


def test_counter_code_for_42_and_43():
    from cstrafe.levels import counter_code, COUNTER
    assert counter_code('4.2') == '4.2' and counter_code('3/4.2') == '4.2'
    assert counter_code('4.3/4.1') == '4.3' and counter_code('3/4.3/4') == '4.3' and counter_code('4.3/1 inside') == '4.3'
    assert counter_code('4/4.1') == '4.1' and counter_code('1 inside') == '1i'
    assert all(c in COUNTER for c in ('4.2', '4.3'))


def test_more_reversals_than_yours_are_his_own():
    """each of your reversals explains at most one of his (textbook check: a level 3 against a left-right strafer)"""
    assert MV.own_reversals(np.array([10, 14, 30]), np.array([8, 28])).tolist() == [14]
    assert MV.own_reversals(np.array([10, 30]), np.array([])).tolist() == [10, 30]


def test_widening_from_the_start_is_42_not_41():
    M = _M(-250, 250, vr=-150); M['d'] = np.linspace(120, 300, 25)
    assert MV.level_of(MV.window_feats(M, 0, 25)) == '4.2'


def test_textbook_levels_smoke():
    """the textbook simulator through the real pipeline: a level 1 and a level 4 against a circle strafe come out as themselves"""
    from cstrafe import textbook as T
    from cstrafe.profiles import fight_row
    for lv in ('1', '4'):
        fi, _ = T.analyse(T.simulate(lv, seed=0, style='circle'))
        assert fight_row('t', 0, fi)['mode'] == lv


def test_turned_strafe_is_1_inside_not_level_4():
    """textbook '1 inside' (sideways, a step forward, back off on a new angle) reads as 1 inside; a 4.1 backing off after going around has no turned strafe"""
    from cstrafe import textbook as T
    from cstrafe.profiles import fight_row
    fi, _ = T.analyse(T.simulate('1i', seed=0, style='circle'))
    assert fight_row('t', 0, fi)['mode'] == '1i'
    sim = T.simulate('4.1', seed=0, style='circle')
    pt = type('PT', (), {})(); pt.A = dict(x=sim['x'], y=sim['y'], yaw=sim['yaw']); pt.block_s = T.DT
    assert len(MV.strafe_turns(MV.motion(pt, 0, 1))) <= 1
