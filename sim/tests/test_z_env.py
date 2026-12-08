import numpy as np, pytest
from sim import env as E, scenarios as SC, amodels as AM, bmodels as BM, core


class Scr:
    def __init__(self, N, fn): self.N, self.fn = N, fn
    def act(self, env):
        d = self.fn(env.t)
        base = dict(f=np.zeros(self.N), s=np.zeros(self.N), yaw=np.zeros(self.N), attack=np.zeros(self.N, bool))
        base.update({k: np.full(self.N, v) if not isinstance(v, np.ndarray) else v for k, v in d.items()})
        base['attack'] = base['attack'].astype(bool)
        return base


def mk(**kw):
    return E.Env(1, walls=SC.open_arena(1, 3000.0), L_out=(0, 0), L_in=(0, 0), lerp=(0, 0), use_z=True, **kw)


def test_default_off_is_identical_to_2d():
    rng = np.random.default_rng(3)
    outs = []
    for uz in (False, True):
        N = 200
        e = E.Env(N, walls=SC.open_arena(N), seed=3, use_z=uz)
        pA, yA, pB, yB = SC.initial_open(N, np.random.default_rng(3))
        e.reset(pA, yA, pB, yB)
        r = e.run(AM.ACtrl(AM.make_baseline('param', N), N, np.random.default_rng(4)), BM.BCtrl(BM.sample_B_params(N, np.random.default_rng(5), 'gain'), N, np.random.default_rng(6)))
        outs.append((r['outcome'] == E.OUT_SUCCESS).mean())
    # flat floor, no jumping: z-layer must reproduce the 2-D success rate within a few points (aiming pitch ~0 at equal heights)
    assert abs(outs[0] - outs[1]) < 0.06


def test_air_control_brake_yes_lateral_steering_no():
    # SDK AirAccelerate: wishspeed capped at 30 only for the addspeed test -> you can brake/reverse at full accel but cannot BUILD lateral speed beyond 30 u/s
    e = mk()
    e.reset(np.array([[0.0, 0.0]]), [0.0], np.array([[1000.0, 0.0]]), [np.pi])
    B = Scr(1, lambda t: {})
    A = Scr(1, lambda t: dict(f=1.0, jump=(t == 1)))
    for _ in range(12):
        e.step(A.act(e), B.act(e))
    assert not e.grounded[0, 0]
    # sideways key in the air for 20 ticks: lateral speed stays <= 30 (+ numerical)
    A2 = Scr(1, lambda t: dict(s=1.0))
    for _ in range(20):
        e.step(A2.act(e), B.act(e))
        if e.grounded[0, 0]:
            break
    assert abs(e.vel[0, 0, 1]) <= 30.0 + 1e-6 or e.grounded[0, 0]


def test_stab_from_above_with_pitch_aim():
    # B stands, A drops from above onto B's flank and strikes with automatic pitch aim; z-layer must allow a hit when the vertical gap is within reach
    N = 1
    e = E.Env(N, walls=SC.open_arena(N, 3000.0), L_out=(0, 0), L_in=(0, 0), lerp=(0, 0), use_z=True, floor_z=(60.0, 0.0), cooldown=1.0)
    e.reset(np.array([[-50.0, 0.0]]), [0.0], np.array([[0.0, 0.0]]), [0.0])        # A stands on a 60 u ledge behind B (B faces +x, A at -x)
    pitch = np.arctan2((60 + 75) - 41, 50.0)
    A = Scr(N, lambda t: dict(attack=(t == 3), pitch=pitch))
    B = Scr(N, lambda t: {})
    r = e.run(A, B)
    assert r['outcome'][0] == E.OUT_SUCCESS
    # with no pitch (level shot from 135 above feet) it misses
    e = E.Env(N, walls=SC.open_arena(N, 3000.0), L_out=(0, 0), L_in=(0, 0), lerp=(0, 0), use_z=True, floor_z=(60.0, 0.0), cooldown=1.0)
    e.reset(np.array([[-50.0, 0.0]]), [0.0], np.array([[0.0, 0.0]]), [0.0])
    r = e.run(Scr(N, lambda t: dict(attack=(t == 3))), B)
    assert r['outcome'][0] == E.OUT_MISS


def test_duck_changes_eye_and_hull():
    e = E.Env(1, use_z=True, duck=(True, False), walls=SC.open_arena(1))
    assert e.eye_h[0, 0] == 45.0 and e.eye_h[0, 1] == 75.0 and e.hull_h[0, 0] == 62.0
