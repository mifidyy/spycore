import numpy as np, pandas as pd
from demo.predict_eval import auc, wrap
from demo.natural_experiments import tangential_sign, overshoot_deg
from demo.loader import TICK


def test_auc_perfect_and_random():
    assert auc([0, 1, 2, 3], [0, 0, 1, 1]) == 1.0
    assert abs(auc(np.arange(1000) % 2, np.random.default_rng(0).integers(0, 2, 1000)) - 0.5) < 0.1


def test_wrap():
    assert abs(wrap(3 * np.pi) - np.pi) < 1e-9 or abs(wrap(3 * np.pi) + np.pi) < 1e-9


def _enc(n=30):
    t = np.arange(n)
    # B at origin facing +x ; A orbits CCW at radius 100 with 300 u/s
    w = 3.0
    ang = w * t * TICK
    pA = np.stack([100 * np.cos(ang), 100 * np.sin(ang), np.zeros(n)], 1)
    return dict(pA=pA, pB=np.zeros((n, 3)), yB=np.zeros(n))


def test_tangential_sign_ccw_positive():
    e = _enc()
    s, tang = tangential_sign(e, 20)
    assert s == 1.0 and tang > 200


def test_overshoot_sign():
    e = _enc()
    # victim looks 40 deg beyond the spy in his CCW direction of travel: bearing of A in victim frame is negative of that
    e['yB'] = np.arctan2(e['pA'][:, 1], e['pA'][:, 0]) + np.radians(40)
    assert overshoot_deg(e, 20, 1.0) > 30
    e['yB'] = np.arctan2(e['pA'][:, 1], e['pA'][:, 0]) - np.radians(40)       # victim lags behind A
    assert overshoot_deg(e, 20, 1.0) < -30
