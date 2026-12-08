import numpy as np, pytest
from sim import core

DT = 0.015
FAR = np.full((1, 1, 4), 1e9); FAR[..., 2:] += 1


def h3(eye_z, bx, by=0.0, bz=0.0, pitch=0.0, yaw=0.0):
    return core.hit_check3d(np.array([[0.0, 0.0, eye_z]]), np.array([yaw]), np.array([pitch]), np.array([[bx, by]]), np.array([bz]), FAR)[0]


def test_level_matches_2d_reach():
    assert h3(75.0, 89.0) and not h3(75.0, 91.0)


def test_vertical_window_eye_must_be_within_hull_plus_swing():
    # victim feet at 0, hull to 82, swing hull 18: eye at z=95 (<100) still hits ; z=105 level shot misses
    assert h3(95.0, 60.0) and not h3(105.0, 60.0)
    assert h3(-10.0, 60.0) and not h3(-25.0, 60.0)


def test_pitch_down_from_above_reaches_but_horizontal_reach_shrinks():
    # attacker eye 140 above victim feet, looking down at the victim's head: reaches at short horizontal distance only
    pitch = np.arctan2(140 - 60, 40)      # aim at z=60 from 40 u away
    assert h3(140.0, 40.0, pitch=pitch)
    assert not h3(140.0, 80.0, pitch=np.arctan2(140 - 60, 80))


def test_air_accel_cap_30_no_friction():
    v = np.array([[300.0, 0.0]])
    # pressing sideways in air at speed 300: adds at most (30 - current component along wishdir) -> tiny; speed preserved (no friction)
    v2 = core.air_accel(v, np.array([0.0]), np.array([0.0]), np.array([1.0]), np.array([300.0]), DT)
    assert np.linalg.norm(v2[0]) == pytest.approx(np.sqrt(300.0 ** 2 + 30.0 ** 2), rel=1e-6)   # accelspeed 10*300*0.015 = 45 > addspeed 30 -> capped at the 30 u/s air cap
    assert abs(v2[0, 1]) == pytest.approx(30.0)
    v3 = core.air_accel(v2, np.array([0.0]), np.array([0.0]), np.array([1.0]), np.array([300.0]), DT)
    assert abs(v3[0, 1]) == pytest.approx(30.0)        # cannot exceed the 30 u/s cap along the wish direction


def test_jump_apex_and_landing_time():
    z = np.array([0.0]); vz = np.array([0.0]); g = np.array([True]); apex = 0.0; t = 0
    z, vz, g = core.vertical_step(z, vz, g, np.array([0.0]), DT, jump=np.array([True]))
    for _ in range(200):
        apex = max(apex, z[0]); z, vz, g = core.vertical_step(z, vz, g, np.array([0.0]), DT)
        t += 1
        if g[0]:
            break
    assert apex == pytest.approx(289.0 ** 2 / (2 * 800.0), abs=1.5)          # 52.2 u
    assert t * DT == pytest.approx(2 * 289.0 / 800.0, abs=2 * DT)            # 0.7225 s


def test_ground_stays_grounded():
    z, vz, g = core.vertical_step(np.array([0.0]), np.array([0.0]), np.array([True]), np.array([0.0]), DT)
    assert z[0] == 0 and g[0]
