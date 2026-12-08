"""Unit tests: ported movement vs hand calculations from the SDK constants; collision; strike rule."""
import numpy as np
import pytest
from sim import core
from sim.core import MoveConst as MC

DT = 0.015


def _one(x):
    return np.array([x], float)


def run_moves(v0, yaw, f, s, M, n, dt=DT):
    v = np.array([v0], float)
    out = []
    for _ in range(n):
        v = core.friction_step(v, dt)
        v = core.walk_accel(v, _one(yaw), _one(f), _one(s), _one(M), dt)
        out.append(v[0].copy())
    return np.array(out)


def test_accel_from_rest_hand_calc():
    # Hand calc (see SOURCE_NOTES a): tick1: 10*0.015*300 = 45 ; tick2: friction drop = 100*4*0.015 = 6 -> 39 +45 = 84 ;
    # tick3: 84 -> 78 + 45 = 123 ; tick4: 123 - 123*0.06 = 115.62 + 45 = 160.62
    vs = run_moves([0, 0], 0.0, 1, 0, 300.0, 4)
    assert vs[0, 0] == pytest.approx(45.0)
    assert vs[1, 0] == pytest.approx(84.0)
    assert vs[2, 0] == pytest.approx(123.0)
    assert vs[3, 0] == pytest.approx(160.62)
    assert np.allclose(vs[:, 1], 0)


def test_reaches_max_speed_and_clamps():
    vs = run_moves([0, 0], 0.0, 1, 0, 300.0, 60)
    assert vs[-1, 0] == pytest.approx(300.0)
    assert np.linalg.norm(vs, axis=1).max() <= 300.0 + 1e-9


def test_time_to_max_speed_matches_closed_form():
    # while not capped: v_{n+1} = v_n*(1-0.06) + 45 for v>=100 ; ensure ~ 0.1-0.15 s to reach 300
    vs = run_moves([0, 0], 0.0, 1, 0, 300.0, 60)
    k = np.argmax(vs[:, 0] >= 299.99)
    assert 0.08 <= (k + 1) * DT <= 0.25


def test_diagonal_is_normalised_to_max_speed():
    vs = run_moves([0, 0], 0.0, 1, 1, 300.0, 80)   # forward+right
    assert np.linalg.norm(vs[-1]) == pytest.approx(300.0, rel=1e-3)
    # direction: forward=(1,0), right=(0,-1) at yaw 0 -> velocity at 45deg to the right of forward
    assert vs[-1][0] == pytest.approx(vs[-1][1] * -1, rel=1e-2)


def test_friction_stop_hand_calc():
    v = np.array([[300.0, 0.0]])
    # tick: drop = 300*4*0.015 = 18 -> 282
    v1 = core.friction_step(v, DT)
    assert v1[0, 0] == pytest.approx(282.0)
    # below stopspeed: drop = 100*4*0.015 = 6
    v2 = core.friction_step(np.array([[50.0, 0.0]]), DT)
    assert v2[0, 0] == pytest.approx(44.0)
    v3 = core.friction_step(np.array([[5.0, 0.0]]), DT)
    assert v3[0, 0] == pytest.approx(0.0)  # max(5-6,0)


def test_body_frame_coupling_but_velocity_not_rotated():
    # moving +x at 300, view snaps 90deg left (yaw=pi/2), 'forward' key => wishdir=(0,1) (SOURCE_NOTES a)
    v = np.array([[300.0, 0.0]])
    v = core.friction_step(v, DT)                    # 282
    v = core.walk_accel(v, _one(np.pi / 2), _one(1), _one(0), _one(300.0), DT)
    # cur = v.wishdir = 0 ; addspeed=300; accelspeed = 45 -> v = (282, 45)
    assert v[0, 0] == pytest.approx(282.0)
    assert v[0, 1] == pytest.approx(45.0)
    ang = np.degrees(np.arctan2(v[0, 1], v[0, 0]))
    assert ang == pytest.approx(9.07, abs=0.05)      # velocity direction only turned ~9 degrees in a tick


def test_strafe_key_maps_through_view_frame():
    # yaw = 0 : right = (0,-1). 's=+1' moves toward -y. yaw=90deg: right=(1,0)
    vs = run_moves([0, 0], 0.0, 0, 1, 300.0, 3)
    assert vs[-1, 1] < 0 and abs(vs[-1, 0]) < 1e-9
    vs = run_moves([0, 0], np.pi / 2, 0, 1, 300.0, 3)
    assert vs[-1, 0] > 0 and abs(vs[-1, 1]) < 1e-9


def test_back_speed_clamp_09():
    vs = run_moves([-300.0, 0.0], 0.0, -1, 0, 300.0, 5)
    assert vs[-1, 0] == pytest.approx(-270.0, abs=1e-6)


def test_partial_key_command_not_normalised_up():
    # fm=225 (KeyState 0.5) with M=300: wishspeed 225, no scaling up
    fm, sm = core.move_command(np.array([225.0]), np.array([0.0]), np.array([300.0]))
    assert fm[0] == pytest.approx(225.0)


def test_low_wishspeed_boost_threshold():
    # threshold = 100*4/10 = 40 u/s ; wishspeed 30 gets accel boosted so velocity can rise despite friction
    v = np.array([[20.0, 0.0]])
    for _ in range(40):
        v = core.friction_step(v, DT)
        v = core.walk_accel(v, _one(0.0), _one(1), _one(0), _one(30.0), DT)
    assert v[0, 0] == pytest.approx(30.0, abs=1.0)


def test_collision_enemy_hull_blocks_at_48():
    pos = np.array([[0.0, 0.0]])
    vel = np.array([[300.0, 0.0]])
    opp = core.box_around(np.array([[100.0, 0.0]]), 24.0)[:, None, :]
    p, v, blocked = core.slide_move(pos, vel, 1.0, opp)   # large dt: would travel 300u
    assert blocked[0]
    assert p[0, 0] == pytest.approx(100.0 - 48.0, abs=0.1)
    assert abs(v[0, 0]) < 1e-9


def test_collision_slides_along_face():
    pos = np.array([[0.0, 0.0]])
    vel = np.array([[100.0, 100.0]])
    opp = core.box_around(np.array([[60.0, 0.0]]), 24.0)[:, None, :]
    p, v, blocked = core.slide_move(pos, vel, 1.0, opp)
    assert blocked[0]
    assert v[0, 1] > 50          # kept sliding along +y
    assert v[0, 0] == pytest.approx(0.0, abs=1e-9)
    assert p[0, 0] <= 60 - 48 + 1e-6


def test_start_inside_enemy_passes_through():
    pos = np.array([[0.0, 0.0]])
    vel = np.array([[100.0, 0.0]])
    opp = core.box_around(np.array([[20.0, 0.0]]), 24.0)[:, None, :]   # overlapping (|dx|<48)
    p, v, blocked = core.slide_move(pos, vel, 0.1, opp)
    assert not blocked[0]
    assert p[0, 0] == pytest.approx(10.0)


# ----------------------------------------------------------- strike
FARWALL = np.full((1, 1, 4), 1e9)
FARWALL[..., 2:] += 1


def hit(pB, yawA=0.0, w=1.0):
    return core.hit_check(np.array([[0.0, 0.0]]), np.array([yawA]), np.array([pB], float), FARWALL, width_scale=w)[0]


def test_hit_reach_dead_ahead_is_90():
    assert hit([89.0, 0.0])
    assert not hit([91.0, 0.0])


def test_hit_lateral_tolerance_is_42_when_hull_sweep_used():
    assert hit([60.0, 41.0])
    assert not hit([60.0, 43.0])


def test_line_trace_precedence_with_wall():
    # a wall between A and B on the line blocks the strike
    walls = core.box_around(np.array([[30.0, 0.0]]), 2.0)[:, None, :]
    assert not core.hit_check(np.array([[0.0, 0.0]]), np.array([0.0]), np.array([[70.0, 0.0]]), walls)[0]


def test_hit_box_is_axis_aligned_not_rotated():
    # diagonal view: reach is larger along the diagonal because boxes are axis-aligned
    a = np.pi / 4
    d_axis = 0.0
    for r in np.arange(40, 140, 0.5):
        if core.hit_check(np.array([[0.0, 0.0]]), np.array([a]), np.array([[r * np.cos(a), r * np.sin(a)]]), FARWALL)[0]:
            d_axis = r
    # axis-aligned: max centre dist 90 ; diagonal: sqrt(2)*(48/sqrt2*... ) > 90
    assert d_axis > 95.0


def test_angle_rule_half_plane_threshold_is_90_deg():
    # B at origin facing +x ; A behind at bearing (from B's forward) = 91deg vs 89deg ; A looks at B
    def chk(bearing_deg):
        th = np.radians(bearing_deg)
        pB = np.array([[0.0, 0.0]])
        pA = np.array([[60.0 * np.cos(th), 60.0 * np.sin(th)]])
        yA = np.arctan2(pB[:, 1] - pA[:, 1], pB[:, 0] - pA[:, 0])
        c1, c2, c3, _ = core.angle_checks(pA, yA, pB, np.array([0.0]))
        return bool(c1[0]), bool(c2[0]), bool(c3[0])
    assert chk(91)[0] and not chk(89)[0]
    assert chk(135) == (True, True, True)
    assert chk(0)[0] is False


def test_facing_tests():
    # A looks 70 deg away from direction to B -> fails c2 (needs <60 deg)
    pB = np.array([[0.0, 0.0]]); pA = np.array([[-60.0, 0.0]])
    c1, c2, c3, _ = core.angle_checks(pA, np.array([np.radians(70.0)]), pB, np.array([0.0]))
    assert c1[0] and not c2[0]
    c1, c2, c3, _ = core.angle_checks(pA, np.array([np.radians(50.0)]), pB, np.array([0.0]))
    assert c1[0] and c2[0] and c3[0]
    # c3: view directions differ by 108 deg -> fail ; 106 -> pass
    c1, c2, c3, _ = core.angle_checks(pA, np.array([np.radians(0.0)]), pB, np.array([np.radians(108.0)]))
    assert not c3[0]
    c1, c2, c3, _ = core.angle_checks(pA, np.array([np.radians(0.0)]), pB, np.array([np.radians(106.0)]))
    assert c3[0]
