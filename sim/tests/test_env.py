"""Environment tests: command delay line, lag-compensation asymmetry (position rewound, facing current), determinism."""
import numpy as np
import pytest
from sim import env as E, scenarios as SC, core, bmodels as BM, amodels as AM


class Scripted:
    """controller returning fixed or time-dependent commands"""
    def __init__(self, N, fn):
        self.N, self.fn = N, fn

    def act(self, env):
        f, s, yaw, att = self.fn(env.t, env)
        N = self.N
        return dict(f=np.full(N, f, float), s=np.full(N, s, float), yaw=np.full(N, yaw, float), attack=np.full(N, att, bool))


def mk(N=1, **kw):
    e = E.Env(N, walls=SC.open_arena(N, 2000.0), **kw)
    return e


def test_command_delay_line():
    e = mk(L_out=(0.045, 0.0), L_in=(0.0, 0.0), lerp=(0.0, 0.0))     # A's commands take 3 ticks to reach the server
    e.reset(np.array([[0.0, 0.0]]), [0.0], np.array([[1000.0, 0.0]]), [np.pi])
    A = Scripted(1, lambda t, env: (1.0, 0.0, 0.0, False))
    B = Scripted(1, lambda t, env: (0.0, 0.0, np.pi, False))
    xs = []
    for _ in range(6):
        e.step(A.act(e), B.act(e))
        xs.append(e.vel[0, 0, 0])
    assert xs[0] == 0 and xs[1] == 0 and xs[2] == 0       # first 3 ticks: nothing processed yet
    assert xs[3] > 0


def test_rewind_position_but_current_facing():
    # B runs away from A at ~300 u/s. A's rewind = L_in+L_out+lerp = 0.16 s -> position used lags by ~ 48 u.
    e = mk(L_out=(0.03, 0.0), L_in=(0.03, 0.0), lerp=(0.1, 0.0), cooldown=1.0)
    e.reset(np.array([[0.0, 0.0]]), [0.0], np.array([[85.0, 0.0]]), [0.0])
    A = Scripted(1, lambda t, env: (0.0, 0.0, 0.0, t == 40))
    B = Scripted(1, lambda t, env: (1.0, 0.0, 0.0, False))      # runs +x, facing +x (away from A)
    res = e.run(A, B)
    # By the time of the strike B's current position is far beyond reach, but the rewound position is within 90u
    assert res['outcome'][0] == E.OUT_SUCCESS or res['outcome'][0] == E.OUT_MISS
    # now compute explicitly what the rewound position was
    ar = 0
    idx = max(e.strike_t[0] - e.rewind_t[0, 0], 0) % e.H
    p_used = e.hpos[0, idx, 1]
    assert np.linalg.norm(p_used - e.pos[0, 0]) < np.linalg.norm(e.pos[0, 1] - e.pos[0, 0]) - 30.0


def test_facing_not_rewound():
    # B stationary at (70,0), faces away (yaw 0). At tick 20 B turns to face A (yaw pi). A strikes at tick 22.
    # Server facing at the strike = new yaw (pi) even though A's rewound state is older -> c1 fails (no backstab).
    e = mk(L_out=(0.0, 0.0), L_in=(0.06, 0.0), lerp=(0.1, 0.0), cooldown=1.0)
    e.reset(np.array([[0.0, 0.0]]), [0.0], np.array([[70.0, 0.0]]), [0.0])
    A = Scripted(1, lambda t, env: (0.0, 0.0, 0.0, t == 22))
    B = Scripted(1, lambda t, env: (0.0, 0.0, 0.0 if t < 20 else np.pi, False))
    res = e.run(A, B)
    assert res['outcome'][0] == E.OUT_HIT_ANGLE_FAIL
    assert res['strike_info'][0, 1] == 0.0      # c1 false
    # if A had struck before the turn (tick 18) it would succeed
    e = mk(L_out=(0.0, 0.0), L_in=(0.06, 0.0), lerp=(0.1, 0.0), cooldown=1.0)
    e.reset(np.array([[0.0, 0.0]]), [0.0], np.array([[70.0, 0.0]]), [0.0])
    A = Scripted(1, lambda t, env: (0.0, 0.0, 0.0, t == 18))
    res = e.run(A, B)
    assert res['outcome'][0] == E.OUT_SUCCESS


def test_failed_strike_logs_which_part_failed():
    # A attacks target out of reach -> miss (hit check fails) ; angle checks still logged
    e = mk(L_out=(0.0, 0.0), L_in=(0.0, 0.0), lerp=(0.0, 0.0))
    e.reset(np.array([[0.0, 0.0]]), [0.0], np.array([[200.0, 0.0]]), [0.0])
    A = Scripted(1, lambda t, env: (0.0, 0.0, 0.0, t == 3))
    B = Scripted(1, lambda t, env: (0.0, 0.0, 0.0, False))
    res = e.run(A, B)
    assert res['outcome'][0] == E.OUT_MISS
    assert res['strike_info'][0, 0] == 0.0 and res['strike_info'][0, 1] == 1.0


def test_wall_blocks_strike():
    W = SC.arena(1, 2000.0, extra=[(30, -50, 34, 50)])
    e = E.Env(1, walls=W, L_out=(0, 0), L_in=(0, 0), lerp=(0, 0))
    e.reset(np.array([[0.0, 0.0]]), [0.0], np.array([[70.0, 0.0]]), [0.0])
    A = Scripted(1, lambda t, env: (0, 0, 0.0, t == 2))
    B = Scripted(1, lambda t, env: (0, 0, 0.0, False))
    res = e.run(A, B)
    assert res['outcome'][0] == E.OUT_MISS


def test_enemy_hulls_collide_in_env():
    e = mk(L_out=(0, 0), L_in=(0, 0), lerp=(0, 0))
    e.reset(np.array([[0.0, 0.0]]), [0.0], np.array([[200.0, 0.0]]), [np.pi])
    A = Scripted(1, lambda t, env: (1.0, 0.0, 0.0, False))
    B = Scripted(1, lambda t, env: (1.0, 0.0, np.pi, False))
    for _ in range(300):
        e.step(A.act(e), B.act(e))
    d = np.linalg.norm(e.pos[0, 1] - e.pos[0, 0])
    assert 47.9 <= d <= 49.5


def test_determinism_seeded():
    outs = []
    for _ in range(2):
        rng = np.random.default_rng(5)
        N = 200
        e = E.Env(N, walls=SC.open_arena(N), seed=5)
        pA, yA, pB, yB = SC.initial_open(N, rng)
        e.reset(pA, yA, pB, yB)
        r = e.run(AM.ACtrl(AM.make_baseline('param', N), N, rng), BM.BCtrl(BM.sample_B_params(N, rng, 'gain'), N, rng))
        outs.append(r['outcome'])
    assert (outs[0] == outs[1]).all()


def test_oracle_b_blocks_all_backstabs():
    rng = np.random.default_rng(2)
    N = 300
    e = E.Env(N, walls=SC.open_arena(N), seed=2, L_out=(0.0, 0.0), L_in=(0.0, 0.0), lerp=(0.0, 0.0))
    pA, yA, pB, yB = SC.initial_open(N, rng)
    e.reset(pA, yA, pB, yB)
    r = e.run(AM.ACtrl(AM.make_baseline('param', N), N, rng, tau=0.0, aim_sigma_deg=0.0), BM.BCtrl(BM.sample_B_params(N, rng, 'oracle'), N, rng))
    assert (r['outcome'] == E.OUT_SUCCESS).sum() == 0
