"""Sign conventions of the bearing-rate equation (E1) checked on simple cases."""
import numpy as np
from sim import core, env as E, scenarios as SC
from sim.core import wrap


def bearing(pA, pB, yB):
    r = pA - pB
    return wrap(np.arctan2(r[1], r[0]) - yB)


def test_right_key_while_looking_at_B_is_ccw_around_B_and_increases_bearing():
    e = E.Env(1, walls=SC.open_arena(1, 3000.0), L_out=(0, 0), L_in=(0, 0), lerp=(0, 0))
    e.reset(np.array([[-200.0, 0.0]]), [0.0], np.array([[0.0, 0.0]]), [0.0])     # A west of B, B faces +x (toward A? no: B's forward is +x, A is behind-west => bearing 180)
    b0 = bearing(e.pos[0, 0], e.pos[0, 1], e.yaw[0, 1])
    for _ in range(40):
        # A looks at B (yaw 0 -> +x) and presses the right key; B stays still and keeps its yaw
        e.step(dict(f=np.zeros(1), s=np.ones(1), yaw=np.zeros(1), attack=np.zeros(1, bool)),
               dict(f=np.zeros(1), s=np.zeros(1), yaw=np.zeros(1), attack=np.zeros(1, bool)))
    r = e.pos[0, 0] - e.pos[0, 1]
    # right = (sin 0, -cos 0) = (0,-1): A moved to -y ; atan2(-y, -x) goes from +pi to -pi+ε  == increases CCW through the wrap
    lam_change = wrap(np.arctan2(r[1], r[0]) - np.arctan2(0.0, -200.0 + 1e-9))
    assert e.pos[0, 0, 1] < -10
    assert lam_change > 0


def test_B_rotating_ccw_decreases_bearing_of_A():
    pA = np.array([100.0, 0.0]); pB = np.array([0.0, 0.0])
    assert bearing(pA, pB, 0.1) < bearing(pA, pB, 0.0)


def test_translation_contribution_matches_formula():
    # A at (100,0), B at origin facing 0, A moving +y at 300: lam_dot = (r x v)/r^2 = (100*300)/(1e4) = 3 rad/s ; B static
    r = np.array([100.0, 0.0]); v = np.array([0.0, 300.0])
    cross = r[0] * v[1] - r[1] * v[0]
    assert abs(cross / (r @ r) - 3.0) < 1e-12
