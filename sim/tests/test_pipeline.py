"""Smoke/integration tests for the experiment pipeline pieces that are cheap to run."""
import numpy as np
from sim import runner as R, env as E, amodels as AM
from sim.experiments import p4_discovery as P4


def test_param_encoding_roundtrip_and_baselines_inside_family():
    x = P4.second_guess_x()
    p = P4.vec_to_params(x, 3)
    assert p['th_flip'][0] == 20.0 and p['n_feint'][0] >= 1e8 and p['T_feint'][0] >= 1e8 and p['th_commit'][0] >= 1e8
    d = P4.vec_to_params(P4.default_x(), 2)
    assert d['n_feint'][0] == 2.0 and abs(d['T_feint'][0] - 0.4) < 1e-6 and d['th_flip'][0] >= 1e8


def test_run_batch_is_seeded_and_reports_failure_parts():
    a = R.run_batch(150, 5, B_family='gain', A_name='param', A_kw=dict(p_th=0.5), env_kw=dict(T=4.0))
    b = R.run_batch(150, 5, B_family='gain', A_name='param', A_kw=dict(p_th=0.5), env_kw=dict(T=4.0))
    assert (a['outcome'] == b['outcome']).all()
    struck = a['outcome'] > 0
    if struck.any():
        info = a['strike_info'][struck]
        assert info.shape[1] == 8                       # hit_ok, c1, c2, c3, dots, range logged for every strike
        fail = a['outcome'][struck] != E.OUT_SUCCESS
        assert np.isfinite(info[fail]).all()


def test_paired_design_same_b_draws_across_strategies():
    a = R.run_batch(100, 9, B_family='gain', A_name='direct', env_kw=dict(T=2.0))
    b = R.run_batch(100, 9, B_family='gain', A_name='const_lateral', A_kw=dict(p_th=0.5), env_kw=dict(T=2.0))
    assert np.allclose(a['Bp']['tau'], b['Bp']['tau'])


def test_summarize_accounts_all_outcomes():
    res = R.run_batch(200, 3, B_family='pattern', A_name='second_guess', A_kw=dict(p_th=0.5), env_kw=dict(T=5.0))
    s = R.summarize(res)
    assert abs(s['success'] + s['hit_angle_fail'] + s['miss'] + s['timeout'] + s['A_hit'] - 1.0) < 1e-9
