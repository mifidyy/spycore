"""percept.py — delayed, noisy, FOV/occlusion-limited perception with memory (shared by A and B)."""
import numpy as np
from . import core
from .core import wrap

DEG = np.pi / 180.0


class Perceiver:
    """Observes the other agent from `env` histories with total delay tau_t + display delay (L_in + lerp)."""

    def __init__(self, N, me, tau, fov_half_deg=60.0, T_mem=1.0, pos_noise=0.0, vel_win=4, rng=None, dt=0.015):
        self.N, self.me, self.op = N, me, 1 - me
        self.tau = np.broadcast_to(np.asarray(tau, float), (N,)).copy()
        self.fov_half = np.broadcast_to(np.asarray(fov_half_deg, float), (N,)) * DEG
        self.T_mem = np.broadcast_to(np.asarray(T_mem, float), (N,))
        self.pos_noise = np.broadcast_to(np.asarray(pos_noise, float), (N,))
        self.vel_win = vel_win
        self.rng = rng or np.random.default_rng(0)
        self.seen_any = np.zeros(N, bool)
        self.last_pos = np.zeros((N, 2))
        self.last_vel = np.zeros((N, 2))
        self.last_yaw = np.zeros(N)
        self.last_seen_t = np.full(N, -10**9)
        self.visible = np.zeros(N, bool)
        self.dt = dt

    def update(self, env):
        N, dt = self.N, env.dt
        tau_t = np.maximum(np.rint(self.tau / dt).astype(int), 0)
        d = np.maximum(tau_t + env.net_view_t[:, self.me], 1)
        P = env.hist_at(d, 'pos')            # (N,2,2) positions at delayed tick
        Y = env.hist_at(d, 'yaw')
        P2 = env.hist_at(d + self.vel_win, 'pos')
        Y2 = env.hist_at(d + self.vel_win, 'yaw')
        pop = P[:, self.op]
        pme_d = P[:, self.me]
        vel = (pop - P2[:, self.op]) / (self.vel_win * dt)
        wyaw = wrap(Y[:, self.op] - Y2[:, self.op]) / (self.vel_win * dt)
        # FOV test in the *observer's* frame at the delayed time; LOS test against walls
        v = pop - pme_d
        bearing = wrap(np.arctan2(v[:, 1], v[:, 0]) - Y[:, self.me])
        in_fov = np.abs(bearing) <= self.fov_half
        los = core.los_clear(pme_d, pop, env.walls)
        vis = in_fov & los
        noise = self.rng.normal(size=(N, 2)) * self.pos_noise[:, None]
        pop_n = pop + noise
        upd = vis
        self.last_pos = np.where(upd[:, None], pop_n, self.last_pos)
        self.last_vel = np.where(upd[:, None], vel, self.last_vel)
        self.last_yaw = np.where(upd, Y[:, self.op], self.last_yaw)
        self.last_seen_t = np.where(upd, env.t - d, self.last_seen_t)
        self.seen_any |= upd
        self.visible = vis
        self.d = d
        self.obs_yaw_rate = wyaw
        self.obs_pos_raw = pop_n
        self.obs_yaw_raw = Y[:, self.op]
        self.obs_me_yaw_d = Y[:, self.me]
        self.obs_me_pos_d = pme_d
        # belief (position as of the observation time, extrapolated within memory horizon)
        age = np.maximum((env.t - d - self.last_seen_t) * dt, 0.0)
        age_c = np.minimum(age, self.T_mem)
        belief = np.where(vis[:, None], pop_n, self.last_pos + self.last_vel * age_c[:, None])
        stale = (~vis) & (age > self.T_mem)
        self.belief = belief
        self.belief_vel = np.where(vis[:, None], vel, self.last_vel * (~stale)[:, None])
        self.belief_yaw = np.where(vis, Y[:, self.op], self.last_yaw)
        self.age = age
        return self
