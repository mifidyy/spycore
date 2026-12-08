"""Detectors on constructed trajectories: a matador, a circle commit and a backpedal built by hand must be recognised as such."""
import numpy as np
from cstrafe import episodes as EP
from cstrafe.levels import stab_type, victim_level
from cstrafe.stats import diff_ci
import pandas as pd


class FakePT:
    def __init__(self, n, spy_kf, spy_ks, vic_kf=None, vic_ks=None):
        self.stem = 'fake'; self.block_s = 0.06; self.meta = {'map': None, 'block': 4, 't_lo': 0}
        x = np.zeros((n, 2)); y = np.zeros((n, 2)); z = np.zeros((n, 2)); yaw = np.zeros((n, 2))
        x[:, 0] = np.linspace(-200, -60, n); x[:, 1] = 0.0                 # spy approaches a standing victim
        yaw[:, 1] = 0.0                                                      # victim looks along +x, spy behind him
        nan = np.full((n, 2), np.nan)
        kf = np.zeros((n, 2)); ks = np.zeros((n, 2)); kf[:, 0] = spy_kf; ks[:, 0] = spy_ks
        if vic_kf is not None:
            kf[:, 1] = vic_kf; ks[:, 1] = vic_ks
        self.A = dict(x=x, y=y, z=z, yaw=yaw, kf=kf, ks=ks, rkf=kf.copy(), rks=ks.copy())
        self.A['rkf'][:, 1] = np.nan; self.A['rks'][:, 1] = np.nan
        self.cols = [dict(recorder=True, sid='a', cls=8, n_alive=n), dict(recorder=False, sid='b', cls=8, n_alive=n)]


def row(pt, i):
    return EP.feats(pt, [], dict(block=i, tick=i * 4, target=1, result='miss', kill=0, range=60.0), None, 0)


def test_circle_commit_is_circle():
    n = 60
    pt = FakePT(n, np.zeros(n), np.ones(n))                                  # one strafe key held, no W, no reversal
    r = row(pt, 50)
    assert r['s_commit_s'] >= 0.9 and r['s_rev_12'] == 0
    r['d_close_s'] = 0.0
    assert stab_type(r) == 'circle'


def test_matador_is_reversal_before_swing():
    n = 60
    ks = np.ones(n); ks[45:] = -1                                            # reverses 5 blocks (0.3 s) before the swing at 50
    pt = FakePT(n, np.ones(n), ks)
    r = row(pt, 50)
    assert r['s_rev_07'] >= 1
    r['d_close_s'] = 0.0
    assert stab_type(r) == 'matador'


def test_backpedal_is_s_key_at_the_end():
    n = 60
    kf = np.ones(n); kf[44:] = -1
    pt = FakePT(n, kf, np.ones(n))
    r = row(pt, 50)
    assert r['s_back'] >= 0.5
    assert stab_type(r) == 'backpedal'


def test_victim_levels():
    base = dict(v_obs=17, v_strafe=0.9, v_still=0.0, v_rev=1, v_vr_1s=100.0, v_vr_first=100.0, v_vr_second=100.0)
    assert victim_level({**base, 'v_strafe': 0.1}) == '0'                     # W/S only
    assert victim_level(base) == '1'                                           # strafes toward
    assert victim_level({**base, 'v_vr_1s': -120.0, 'v_vr_first': 60.0, 'v_vr_second': -150.0}) == '4.1'
    assert victim_level({**base, 'v_vr_1s': 0.0, 'v_rev': 4}) == '3'
    assert victim_level({**base, 'v_obs': 3}) is None


def test_stratified_difference_removes_a_pure_range_confound():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(4000):
        near = rng.random() < 0.5
        treated = rng.random() < (0.8 if near else 0.2)                       # treatment is more common at close range ...
        p = 0.4 if near else 0.05                                             # ... and success depends on range ONLY
        rows.append(dict(stem='s%d' % (i % 40), rb='0' if near else '1', t=treated, stab=int(rng.random() < p)))
    d = pd.DataFrame(rows)
    est = diff_ci(d, d.t, ~d.t, 'stab', B=60)
    assert abs(est[0]) < 0.05 and est[5] > 0.15                               # stratified ~ 0, raw difference is large
