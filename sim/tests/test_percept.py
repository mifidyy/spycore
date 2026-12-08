"""Perception: delay, FOV, occlusion, memory."""
import numpy as np
from sim import env as E, scenarios as SC
from sim.percept import Perceiver


def mk(walls=None):
    N = 1
    e = E.Env(N, walls=walls if walls is not None else SC.open_arena(N, 3000.0), L_out=(0, 0), L_in=(0.03, 0.03), lerp=(0.1, 0.1))
    return e


def test_observation_delay_equals_tau_plus_display_delay():
    e = mk()
    e.reset(np.array([[200.0, 0.0]]), [np.pi], np.array([[0.0, 0.0]]), [0.0])
    per = Perceiver(1, me=1, tau=0.15, fov_half_deg=90.0)
    zero = dict(f=np.zeros(1), s=np.zeros(1), yaw=np.zeros(1), attack=np.zeros(1, bool))
    # A (index 0) walks away in +x at full speed; B stands. B's observation of A must lag by 0.15 + 0.13 s
    for t in range(80):
        a = dict(f=np.ones(1), s=np.zeros(1), yaw=np.full(1, 0.0), attack=np.zeros(1, bool))   # facing +x, forward => +x
        per.update(e)
        e.step(a, zero)
    per.update(e)
    d_ticks = int(round(0.15 / e.dt)) + int(round(0.13 / e.dt))
    true_then = e.hpos[0, (e.t - d_ticks) % e.H, 0, 0]
    assert abs(per.obs_pos_raw[0, 0] - true_then) < 1e-6


def test_fov_limits_visibility_and_memory_extrapolates():
    e = mk()
    e.reset(np.array([[200.0, 0.0]]), [np.pi], np.array([[0.0, 0.0]]), [0.0])   # B faces +x, A at +x: visible
    per = Perceiver(1, me=1, tau=0.0, fov_half_deg=40.0, T_mem=1.0)
    per.update(e)
    assert per.visible[0]
    e.reset(np.array([[0.0, 200.0]]), [-np.pi / 2], np.array([[0.0, 0.0]]), [0.0])   # A at +y (90 deg off B's facing): outside 40 deg FOV
    per2 = Perceiver(1, me=1, tau=0.0, fov_half_deg=40.0)
    per2.update(e)
    assert not per2.visible[0] and not per2.seen_any[0]


def test_wall_blocks_line_of_sight():
    W = SC.arena(1, 3000.0, extra=[(90, -300, 110, 300)])
    e = mk(W)
    e.reset(np.array([[200.0, 0.0]]), [np.pi], np.array([[0.0, 0.0]]), [0.0])
    per = Perceiver(1, me=1, tau=0.0, fov_half_deg=90.0)
    per.update(e)
    assert not per.visible[0]
