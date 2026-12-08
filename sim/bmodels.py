"""bmodels.py — B controller family (parameterised, not named types).

Families (structurally different; used to judge SIM-SUPPORTED vs SIM-BY-CONSTRUCTION):
  gain   : delayed-gain tracker. rotation gain/dead zone/overshoot/noise + strafe-align + range/path patterns (+optional brake/reset)
  fsm    : same actuators, but with an exclusive 2-mode state machine (strafe <-> brake-and-rotate) with hysteresis and dwell
  mpc    : model-predictive key selection: choose the key state maximising the worst-case predicted rear-margin vs all A key options
  pattern: blind movement pattern (shuttle/orbit/forward-hold) with passive/active facing tracking (facing independent of translation)
  oracle : zero delay, yaw locked on A every tick, no noise (upper bound; true by construction no backstab possible)
Common perception: delayed (tau + display delay), FOV cone, occlusion, memory.
"""
import numpy as np
from . import core
from .core import wrap, DEG
from .percept import Perceiver


def _b(x, N, dt=float):
    return np.broadcast_to(np.asarray(x, dt), (N,)).copy()


_FITTED = None


def _fitted_rows():
    global _FITTED
    if _FITTED is None:
        import os
        from spycore.paths import DATA
        f = os.path.join(DATA, 'fitted_B.npz')
        _FITTED = dict(np.load(f))
    return _FITTED


def sample_B_params(N, rng, family='gain', scale=1.0, tau_range=(0.12, 0.30), fixed=None):
    """Sample a population of B parameter vectors continuously. `fixed` overrides given params with scalars."""
    fam_req = family
    if family == 'fitted':
        family = 'gain'
    P = dict(
        family=family,
        tau=rng.uniform(*tau_range, N),
        kr=rng.uniform(0.5, 1.0, N),
        over=rng.uniform(-0.2, 0.5, N),
        dz=np.degrees(rng.uniform(0, 0.25, N)) * rng.random(N),          # dead zone (deg) mostly small
        sigma=rng.uniform(0.3, 4.0, N),                                    # aim noise (deg) per correction
        kt=rng.uniform(0.0, 1.0, N),
        dzt=rng.uniform(2.0, 20.0, N),                                     # translation dead zone (deg) at kt=1
        H=rng.uniform(0.0, 0.3, N),                                        # look-ahead (s)
        upd=rng.uniform(0.015, 0.06, N),                                   # human correction update period (s)
        brake_edge=rng.uniform(35.0, 70.0, N),
        brake_dist=rng.uniform(0.0, 70.0, N),
        brake_t=rng.uniform(0.1, 0.5, N),
        fpat=rng.integers(0, 4, N),                                        # 0 none 1 forward 2 range-hold 3 back
        spat=rng.integers(0, 4, N),                                        # 0 rotate only 1 align 2 shuttle 3 orbit
        r_hold=rng.uniform(80.0, 220.0, N),
        band=rng.uniform(5.0, 30.0, N),
        shuttle_T=rng.uniform(0.5, 2.0, N),
        fov_half=rng.uniform(37.0, 60.0, N),
        T_mem=rng.uniform(0.3, 1.5, N),
        self_comp=rng.random(N) < 0.7,
        omega_max=np.full(N, np.inf),
        pos_noise=rng.uniform(0.0, 4.0, N),
        brake_on=rng.random(N) < 0.4,
        hyst=rng.uniform(5.0, 20.0, N),
    )
    if family == 'pattern':
        P['spat'] = rng.choice([2, 3], N)
        P['fpat'] = rng.choice([0, 1, 2], N)
        P['dz'] = np.degrees(rng.uniform(0, 0.4, N)) * rng.random(N)       # passive tracker spread
        P['brake_on'] = np.zeros(N, bool)
    if family == 'fsm':
        P['brake_on'] = np.ones(N, bool)
        P['spat'] = np.ones(N, int)
    if family == 'mpc':
        P['spat'] = np.zeros(N, int)
        P['fpat'] = np.zeros(N, int)
        P['brake_on'] = np.zeros(N, bool)
    if family == 'oracle':
        P.update(tau=np.zeros(N), kr=np.ones(N), over=np.zeros(N), dz=np.zeros(N), sigma=np.zeros(N), H=np.zeros(N),
                 upd=np.full(N, 0.0), pos_noise=np.zeros(N), fov_half=np.full(N, 180.0), self_comp=np.ones(N, bool),
                 spat=np.zeros(N, int), fpat=np.zeros(N, int), brake_on=np.zeros(N, bool))
    if fam_req == 'fitted':
        # opponent response parameters resampled from fits to REAL victims (demo/fit_B.py); movement patterns, noise, FOV keep the prior sampler
        F = _fitted_rows()
        idx = rng.integers(0, len(F['d']), N)
        d_total = F['d'][idx] * 0.015
        P['tau'] = np.maximum(d_total - 0.13, 0.0)                      # sim adds 0.13 s display delay (L_in + lerp) on top of tau
        k = F['k'][idx]
        P['kr'] = np.minimum(k, 1.0)
        P['over'] = np.maximum(k / P['kr'] - 1.0, 0.0)
        P['dz'] = np.degrees(F['dz'][idx])
        P['H'] = F['H'][idx]
        P['upd'] = F['upd'][idx] * 0.015
        P['self_comp'] = np.ones(N, bool)
        P['family'] = 'gain'
    if fixed:
        for k, v in fixed.items():
            P[k] = np.broadcast_to(np.asarray(v), (N,)).copy() if not isinstance(v, str) else v
    return P


class BCtrl:
    me, op = 1, 0

    def __init__(self, P, N, rng, dt=0.015):
        self.P = P
        self.N = N
        self.rng = rng
        self.family = P['family']
        self.per = Perceiver(N, 1, P['tau'], fov_half_deg=P['fov_half'], T_mem=P['T_mem'], pos_noise=P['pos_noise'], rng=rng, dt=dt)
        self.yloc = None
        self.next_upd = np.zeros(N, int)
        self.brake_until = np.full(N, -1)
        self.mode = np.zeros(N, int)                 # fsm: 0 strafe 1 brake
        self.orbit_dir = rng.choice([-1.0, 1.0], N)
        self.shuttle_phase = rng.random(N) * 2 * np.pi
        self.f = np.zeros(N)
        self.s = np.zeros(N)
        self.key_next = np.zeros(N, int)
        self.last_corr_t = np.full(N, -999)
        self.n_flicks = np.zeros(N, int)

    def _init(self, env):
        if self.yloc is None:
            self.yloc = env.yaw[:, self.me].copy()

    def act(self, env):
        N, dt, t = self.N, env.dt, env.t
        P = self.P
        self._init(env)
        per = self.per.update(env)
        live = ~env.done
        self.vis_ticks = getattr(self, 'vis_ticks', np.zeros(N)) + (per.visible & live)
        self.live_ticks = getattr(self, 'live_ticks', np.zeros(N)) + live
        pme = env.pos[:, self.me] + env.vel[:, self.me] * (env.Lout_t[:, self.me] * dt)[:, None]
        # tracking target
        aim = per.belief + per.belief_vel * P['H'][:, None]
        v = aim - pme
        r_est = np.linalg.norm(v, axis=1)
        ydes = np.arctan2(v[:, 1], v[:, 0])
        seen = per.seen_any

        # --------- timers / modes
        brake_active = t < self.brake_until
        e_now = wrap(ydes - self.yloc)
        if self.family == 'fsm':
            hi = np.radians(P['brake_edge'])
            lo = hi - np.radians(P['hyst'])
            enter = (self.mode == 0) & (np.abs(e_now) > hi) & seen
            leave = (self.mode == 1) & (np.abs(e_now) < lo) & (t >= self.brake_until)
            self.brake_until = np.where(enter, t + np.rint(P['brake_t'] / dt).astype(int), self.brake_until)
            self.mode = np.where(enter, 1, np.where(leave, 0, self.mode))
            brake_active = self.mode == 1
        elif P['brake_on'].any():
            trig = P['brake_on'] & seen & ((np.abs(e_now) > np.radians(P['brake_edge'])) | (r_est < P['brake_dist'])) & (~brake_active)
            self.brake_until = np.where(trig, t + np.rint(P['brake_t'] / dt).astype(int), self.brake_until)
            brake_active = t < self.brake_until

        # --------- yaw control (mouse): flick/gain update at human rate
        do_upd = (t >= self.next_upd) & seen
        updt = np.maximum(np.rint(P['upd'] / dt).astype(int), 1)
        if self.family == 'oracle':
            self.yloc = np.where(seen, ydes, self.yloc)
        else:
            k = np.where(brake_active, 1.0, P['kr'])
            dz = np.where(brake_active, 0.0, np.radians(P['dz']))
            if self.family != 'oracle':
                e = np.where(P['self_comp'], e_now, 0.0)
                # naive (screen-based) error: bearing of delayed A from delayed own pos minus delayed own yaw (double-counts own corrections)
                vd = per.obs_pos_raw - per.obs_me_pos_d
                e_naive = wrap(np.arctan2(vd[:, 1], vd[:, 0]) - per.obs_me_yaw_d)
                e = np.where(P['self_comp'], e_now, e_naive)
            corr = k * (1.0 + P['over']) * e + self.rng.normal(size=N) * np.radians(P['sigma'])
            act = do_upd & (np.abs(e) > dz)
            lim = np.where(np.isfinite(P['omega_max']), P['omega_max'], 1e9) * updt * dt
            corr = np.clip(corr, -lim, lim)
            self.yloc = np.where(act, wrap(self.yloc + corr), self.yloc)
            self.n_flicks += act & (np.abs(corr) > np.radians(3.0))
        self.next_upd = np.where(do_upd, t + updt, self.next_upd)

        # --------- translation keys
        bearing = wrap(ydes - self.yloc)               # A's bearing in B's frame (belief), +ve = A to B's left
        f = np.zeros(N)
        s = np.zeros(N)
        fp = P['fpat']
        f = np.where(fp == 1, 1.0, f)
        f = np.where(fp == 3, -1.0, f)
        rh = np.where(r_est > P['r_hold'] + P['band'], 1.0, np.where(r_est < P['r_hold'] - P['band'], -1.0, 0.0))
        f = np.where(fp == 2, rh, f)
        sp = P['spat']
        thr = np.radians(P['dzt']) / np.maximum(P['kt'], 1e-3)
        align = (np.abs(bearing) > thr) & (P['kt'] > 0.02)
        s = np.where((sp == 1) & align, -np.sign(bearing), s)
        sh = np.sign(np.sin(2 * np.pi * t * dt / P['shuttle_T'] + self.shuttle_phase))
        s = np.where(sp == 2, sh, s)
        s = np.where(sp == 3, self.orbit_dir, s)
        if self.family == 'mpc':
            if t % 4 == 0 or getattr(self, '_mpc_cache', None) is None:
                self._mpc_cache = self._mpc_keys(env, per, pme, aim)
            f, s = self._mpc_cache
        if self.family == 'oracle':
            f = np.zeros(N); s = np.zeros(N)
        f = np.where(brake_active, 0.0, f)
        s = np.where(brake_active, 0.0, s)
        f = np.where(seen, f, 0.0)
        s = np.where(seen, s, 0.0)
        self.f, self.s = f, s
        return dict(f=f, s=s, yaw=self.yloc.copy(), attack=np.zeros(N, bool))

    # ------------------------------------------------------------------ MPC key choice (minimax over A's key options)
    _KEYS = np.array([[f, s] for f in (-1, 0, 1) for s in (-1, 0, 1)], float)   # 9

    def _mpc_keys(self, env, per, pme, aim):
        N = self.N
        dt_m = 0.06
        steps = 4
        K = self._KEYS
        nk = len(K)
        # rollout state arrays: (N, nkB, nkA)
        pB = np.broadcast_to(pme[:, None, None, :], (N, nk, nk, 2)).reshape(-1, 2).copy()
        vB = np.broadcast_to(env.vel[:, 1][:, None, None, :], (N, nk, nk, 2)).reshape(-1, 2).copy()
        pA = np.broadcast_to(aim[:, None, None, :], (N, nk, nk, 2)).reshape(-1, 2).copy()
        vA = np.broadcast_to(per.belief_vel[:, None, None, :], (N, nk, nk, 2)).reshape(-1, 2).copy()
        yB = np.broadcast_to(self.yloc[:, None, None], (N, nk, nk)).reshape(-1).copy()
        MB = np.broadcast_to(env.M[:, 1][:, None, None], (N, nk, nk)).reshape(-1)
        MA = np.broadcast_to(env.M[:, 0][:, None, None], (N, nk, nk)).reshape(-1)
        kB = np.broadcast_to(K[None, :, None, :], (N, nk, nk, 2)).reshape(-1, 2)
        kA = np.broadcast_to(K[None, None, :, :], (N, nk, nk, 2)).reshape(-1, 2)
        margin = np.full(N * nk * nk, np.inf)
        tau_hold = np.maximum(per.tau, 0.0)
        for i in range(steps):
            tt = (i + 1) * dt_m
            vB = core.friction_step(vB, dt_m)
            vB = core.walk_accel(vB, yB, kB[:, 0], kB[:, 1], MB, dt_m)
            pB = pB + vB * dt_m
            # A's yaw is assumed to look at B (its keys relative to that frame)
            dA = pB - pA
            yA = np.arctan2(dA[:, 1], dA[:, 0])
            vA = core.friction_step(vA, dt_m)
            vA = core.walk_accel(vA, yA, kA[:, 0], kA[:, 1], MA, dt_m)
            pA = pA + vA * dt_m
            # B's yaw is held for tau_hold (it cannot rotate before reacting): only count steps within the hold window
            w = np.repeat(tau_hold, nk * nk)
            rel = pA - pB
            beta = wrap(np.arctan2(rel[:, 1], rel[:, 0]) - yB)
            m = (np.pi / 2) - np.abs(beta)           # >0 : A in B's front half-plane (safe) ; <0 : rear
            m = np.where(tt <= w + dt_m, m, np.inf)
            margin = np.minimum(margin, m)
        margin = margin.reshape(N, nk, nk)
        worst = margin.min(axis=2)                    # worst-case over A's options, per B key
        worst = np.where(np.isfinite(worst), worst, 10.0) + 1e-4 * ((K[:, 0] == 0) & (K[:, 1] == 0))[None, :]   # tie-break: stay
        best = worst.argmax(axis=1)
        return K[best, 0], K[best, 1]
