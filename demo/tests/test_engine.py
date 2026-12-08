import numpy as np
from sim import core
from demo.decode_keys import decode_blocks, COMBOS, BLOCK
from demo.fulldata import TICK
from demo.opp_features import make_features, FEATURES
from demo.replay_engine import simulate


def _track(keys, yaw0=0.0, v0=(0.0, 0.0), M=320.0, nblocks=14):
    """positions at block boundaries for a spy holding the given (f, s) key per block, view fixed"""
    p = np.zeros(2); v = np.array(v0, float)[None]; xs = [0.0]; ys = [0.0]
    yaw = np.radians(yaw0)
    for (f, s) in keys:
        for _ in range(BLOCK):
            v = core.friction_step(v, TICK); v = core.walk_accel(v, np.array([yaw]), np.array([float(f)]), np.array([float(s)]), np.array([M]), TICK); p = p + v[0] * TICK
        xs.append(p[0]); ys.append(p[1])
    return np.array(xs), np.array(ys)


def test_decode_recovers_clear_key_changes():
    # strafe left, hold, then strafe right, with a fixed view: strong signal
    keys = [(0, -1)] * 5 + [(0, 1)] * 5 + [(1, 0)] * 4
    x, y = _track(keys)
    best, bc, mg = decode_blocks(x, y, np.zeros(len(x)), 320.0)
    got = [COMBOS[b] for b in best[1:-1]]                      # first/last blocks lack a velocity estimate
    want = keys[1:-1]
    assert np.mean([g == w for g, w in zip(got, want)]) >= 0.7


def test_features_shape_and_range():
    n = 4
    rng = np.random.default_rng(0)
    Bx = np.cumsum(rng.random((n, 6)), 1); By = np.zeros((n, 6)); Byaw = np.zeros((n, 6)); k = np.zeros((n, 6))
    Ax = np.full((n, 3), 100.0); Ay = np.zeros((n, 3)); Ayaw = np.full((n, 3), 180.0)
    X = make_features(Bx, By, Byaw, k, k, np.zeros((n, 6)), Ax, Ay, Ayaw, np.zeros((n, 3)), np.full(n, 8.0), np.full(n, 40.0))
    assert X.shape == (n, len(FEATURES)) and np.isfinite(X).all()
    assert np.allclose(X[:, FEATURES.index('range')], np.abs(100.0 - Bx[:, -1]))


class _Still:
    """policy stub: B stands still and does not turn"""
    def sample(self, X, rng):
        return np.zeros(len(X), int), np.zeros(len(X))


def _scenario(b_yaw):
    nbt = 4
    S = dict(Bh_x=np.full((1, 6), 60.0), Bh_y=np.zeros((1, 6)), Bh_yaw=np.full((1, 6), b_yaw), Bh_kf=np.zeros((1, 6)), Bh_ks=np.zeros((1, 6)), Bz=np.zeros(1), M_B=np.full(1, 320.0), cls_B=np.full(1, 8.0), ping_B=np.full(1, 40.0), v0_B=np.zeros((1, 2)),
             A_x=np.zeros((1, 6 + nbt + 1)), A_y=np.zeros((1, 6 + nbt + 1)), A_yaw=np.zeros((1, 6 + nbt + 1)), Az=np.zeros(1), M_A=np.full(1, 320.0), cls_A=np.full(1, 8.0), ping_A=np.full(1, 40.0),
             Ah_kf=np.zeros((1, 6)), Ah_ks=np.zeros((1, 6)), v0_A=np.zeros((1, 2)))
    return S, nbt


def test_engine_strike_rule_back_vs_front():
    rng = np.random.default_rng(0)
    for b_yaw, expect in ((0.0, True), (180.0, False)):          # B faces away from A (A is at x=0, B at x=60 looking +x) -> backstab; B facing A -> no backstab
        S, nbt = _scenario(b_yaw)
        o = simulate(S, 3, rng, _Still(), a_mode='real', press_tick=np.array([8.0]), rew_ticks=np.array([4.0]), nb_total=nbt)
        assert bool(o['hit'].all()) is True
        assert bool(o['stab'].all()) is expect
