"""amodels.py — A controllers: an 8-parameter maneuver family + baselines.

A holds its view on B (yaw = bearing to the predicted displayed position of B, + AR(1) aim noise); movement keys are relative to
that view (body-frame coupling applies to A as well). Phases: 0 approach, 1 lateral probe/feint, 2 commit.
Strike rule: predict the state the server will evaluate at execution time and strike when the estimated success probability p_hat >= p_th.

Parameters (<= 8): r_app, r_orb, n_feint, T_feint, th_commit(deg), th_flip(deg), p_th, t_off (ticks of extra yaw lead).
Baselines are the same class with special parameter settings (see make_baseline).
"""
import numpy as np
from math import erf
from . import core
from .core import wrap, DEG
from .percept import Perceiver

_erf = np.vectorize(erf)


def Phi(z):
    return 0.5 * (1.0 + _erf(z / np.sqrt(2.0)))


def _fast_phi(z):
    # Abramowitz-Stegun based approximation of Phi, vectorised
    z = np.asarray(z)
    return 0.5 * (1.0 + np.tanh(0.7978845608 * (z + 0.044715 * z ** 3)))


A_PARAM_NAMES = ['r_app', 'r_orb', 'n_feint', 'T_feint', 'th_commit', 'th_flip', 'p_th', 't_off']
A_BOUNDS = dict(r_app=(100.0, 400.0), r_orb=(55.0, 220.0), n_feint=(0, 8), T_feint=(0.1, 1.2),
                th_commit=(2.0, 80.0), th_flip=(5.0, 90.0), p_th=(0.05, 0.95), t_off=(-4, 8))


def default_A_params(N, **kw):
    P = dict(r_app=250.0, r_orb=90.0, n_feint=2, T_feint=0.4, th_commit=25.0, th_flip=1e9, p_th=0.35, t_off=0)
    P.update(kw)
    return {k: np.broadcast_to(np.asarray(v, float), (N,)).copy() for k, v in P.items()}


def make_baseline(name, N, **kw):
    """direct: approach and strike; const_lateral: orbit one way; alt_feint: periodic flips forever; second_guess: flip when B over-leads.
    Extra keyword arguments override the baseline's defaults (and may add flags such as wait/mirror/radial)."""
    base = {
        'direct': dict(r_app=40.0, n_feint=0, th_commit=1e9, th_flip=1e9),
        'const_lateral': dict(n_feint=0, th_commit=1e9, th_flip=1e9, T_feint=1e9),
        'alt_feint': dict(n_feint=1e9, th_commit=1e9, th_flip=1e9, T_feint=0.4),
        'second_guess': dict(n_feint=1e9, th_commit=1e9, th_flip=20.0, T_feint=1e9),
        'param': dict(),
    }[name]
    d = dict(base)
    d.update(kw)
    return default_A_params(N, **d)


class ACtrl:
    me, op = 0, 1

    def __init__(self, P, N, rng, tau=0.2, aim_sigma_deg=0.5, fov_half_deg=100.0, yaw_extrap=0.5, band=8.0,
                 baseline_direct=False, dt=0.015, omega_max=np.inf, p_noise_pos=0.0, sigma_pos0=8.0, sigma_ang0=4.0,
                 gate=None, ablate_vel=False, log_features=False):
        self.P = P
        self.N = N
        self.rng = rng
        self.tau = np.broadcast_to(np.asarray(tau, float), (N,)).copy()
        self.per = Perceiver(N, 0, self.tau, fov_half_deg=fov_half_deg, T_mem=1.0, pos_noise=p_noise_pos, rng=rng, dt=dt)
        self.aim_sigma = np.broadcast_to(np.asarray(aim_sigma_deg, float), (N,)) * DEG
        self.yaw_extrap = yaw_extrap
        self.band = band
        self.omega_max = omega_max
        self.sigma_pos0 = sigma_pos0
        self.sigma_ang0 = sigma_ang0
        self.phase = np.zeros(N, int)
        self.sigma_dir = rng.choice([-1.0, 1.0], N)
        self.flips = np.zeros(N, int)
        self.last_flip_t = np.zeros(N, int)
        self.yaw_noise = np.zeros(N)
        self.yloc = None
        self.t_commit = np.full(N, -1)
        self.phat = np.zeros(N)
        self.phat_at_strike = np.full(N, np.nan)
        self.attacks = np.zeros(N, int)
        self.gate = gate
        self.ablate_vel = ablate_vel
        self.log_features = log_features

    def act(self, env):
        N, dt, t = self.N, env.dt, env.t
        P = self.P
        if self.yloc is None:
            self.yloc = env.yaw[:, 0].copy()
        per = self.per.update(env)
        me = 0
        pme = env.pos[:, me] + env.vel[:, me] * (env.Lout_t[:, me] * dt)[:, None]
        tauA = self.tau
        # what the server will use: B's position as displayed at command time = observation extrapolated by tau
        vB = per.belief_vel
        p_used = per.belief + (0.0 if self.ablate_vel else 1.0) * vB * tauA[:, None]
        v = p_used - pme
        r = np.linalg.norm(v, axis=1)
        y_to_B = np.arctan2(v[:, 1], v[:, 0])
        # B's facing the server will use: current yaw at exec = observation + extrapolation over (tau + net + Lout + t_off)
        hz = (tauA + (env.net_view_t[:, me] + env.Lout_t[:, me] + P['t_off']) * dt)
        yB_pred = per.belief_yaw + self.yaw_extrap * per.obs_yaw_rate * hz
        seen = per.seen_any
        # prediction-error diagnostic: constant-velocity prediction of B's TRUE position 0.3 s ahead
        K = 20
        if not hasattr(self, 'pred_buf'):
            self.pred_buf = np.zeros((N, K, 2)); self.pe_sum = np.zeros(N); self.pe_n = np.zeros(N)
        if t >= K:
            err = np.linalg.norm(env.pos[:, 1] - self.pred_buf[:, t % K], axis=1)
            live = ~env.done
            self.pe_sum += np.where(live, err, 0.0); self.pe_n += live
        self.pred_buf[:, t % K] = per.belief + vB * (K * dt + per.d * dt)[:, None] if np.ndim(per.d) else per.belief
        # B's bearing of A in B's frame (as observed, extrapolated): +ve = A to B's left
        rel = pme - p_used
        beta = wrap(np.arctan2(rel[:, 1], rel[:, 0]) - yB_pred)
        beta_obs = wrap(np.arctan2((pme - per.belief)[:, 1], (pme - per.belief)[:, 0]) - per.belief_yaw)

        # ---------------- phases
        ph = self.phase
        go_feint = (ph == 0) & (r <= P['r_app'])
        ph = np.where(go_feint, 1, ph)
        self.last_flip_t = np.where(go_feint, t, self.last_flip_t)
        # periodic flips
        flip_due = (ph == 1) & ((t - self.last_flip_t) * dt >= P['T_feint']) & (self.flips < P['n_feint'])
        self.sigma_dir = np.where(flip_due, -self.sigma_dir, self.sigma_dir)
        self.flips = self.flips + flip_due
        self.last_flip_t = np.where(flip_due, t, self.last_flip_t)
        # overlead flip (second-guessing): B's facing already beyond A in the direction of A's motion
        lead = (-beta_obs * self.sigma_dir) > np.radians(P['th_flip'])   # sigma=+1 => beta increasing; B over-leads when beta < -th
        flip_lead = (ph >= 1) & lead & ((t - self.last_flip_t) * dt >= 0.25)
        self.sigma_dir = np.where(flip_lead, -self.sigma_dir, self.sigma_dir)
        self.last_flip_t = np.where(flip_lead, t, self.last_flip_t)
        # commit: B lags in the direction I am moving (beta*sigma > th) or feints exhausted
        lag = (beta_obs * self.sigma_dir) > np.radians(P['th_commit'])
        commit_now = (ph == 1) & (lag | (self.flips >= P['n_feint'])) & (t - self.last_flip_t >= 0)
        ph = np.where(commit_now, 2, ph)
        self.t_commit = np.where(commit_now & (self.t_commit < 0), t, self.t_commit)
        # in commit phase, always move in the direction that grows |beta| (toward B's rear)
        grow = np.where(beta_obs >= 0, 1.0, -1.0)
        self.sigma_dir = np.where(ph == 2, np.where(self.t_commit == t, grow, self.sigma_dir), self.sigma_dir)
        self.phase = ph

        # ---------------- keys (relative to A's view of B)
        f = np.zeros(N)
        s = np.zeros(N)
        approach = ph == 0
        waiting = P.get('wait', np.zeros(N)) > 0.5
        f = np.where(approach, np.where(waiting, 0.0, 1.0), f)
        rh = np.where(r > P['r_orb'] + self.band, 1.0, np.where(r < P['r_orb'] - self.band, -1.0, 0.0))
        f = np.where(~approach, rh, f)
        # mirror option: move laterally in the same tangential direction as B (cancels relative lateral velocity)
        mirror = P.get('mirror', np.zeros(N)) > 0.5
        if mirror.any():
            relv = per.belief_vel - env.vel[:, 0]
            ru = (per.belief - pme) / np.maximum(np.linalg.norm(per.belief - pme, axis=1), 1e-6)[:, None]
            # B's tangential velocity around A, sign relative to A's right-key direction (CCW around B when looking at B)
            tang = per.belief_vel[:, 0] * (-ru[:, 1]) * -1 + per.belief_vel[:, 1] * ru[:, 0] * -1
            right = np.stack([np.sin(y_to_B), -np.cos(y_to_B)], axis=-1)
            tb = np.sum(per.belief_vel * right, axis=1)
            mdir = np.where(np.abs(tb) > 20.0, np.sign(tb), self.sigma_dir)
            self.sigma_dir = np.where(mirror & (ph >= 1), mdir, self.sigma_dir)
        s = np.where(~approach, self.sigma_dir, 0.0)
        s = np.where(approach & waiting, 0.0, s)
        s = np.where(P.get('radial', np.zeros(N)) > 0.5, 0.0, s)       # radial-only variant: no lateral keys, just range holding
        # direct baseline (r_app tiny): keep pushing forward
        direct = P['r_app'] < 50.0
        f = np.where(direct, 1.0, f)
        s = np.where(direct, 0.0, s)
        # ---------------- aim: look at predicted B, AR(1) noise
        self.yaw_noise = 0.9 * self.yaw_noise + np.sqrt(1 - 0.81) * self.rng.normal(size=N) * self.aim_sigma
        ytarget = np.where(seen, y_to_B + self.yaw_noise, self.yloc)
        d = wrap(ytarget - self.yloc)
        lim = (self.omega_max if np.isscalar(self.omega_max) else self.omega_max) * dt
        d = np.clip(d, -lim, lim) if np.isfinite(np.max(lim)) else d
        self.yloc = wrap(self.yloc + d)

        # ---------------- strike decision (predicted exec state)
        gs = env.gs
        pitch_cmd = np.zeros(N)
        if env.use_z:
            zB_est = env.hz[np.arange(N), np.maximum(env.t - per.d, 0) % env.H, 1]            # victim height as last seen (delayed)
            eye_z = env.z[:, 0] + env.eye_h[:, 0]
            pitch_cmd = np.arctan2(eye_z - (zB_est + 0.5 * env.hull_h[:, 1]), np.maximum(r, 1e-6))
            hit_pred = core.hit_check3d(np.concatenate([pme, eye_z[:, None]], axis=1), self.yloc, pitch_cmd, p_used, zB_est, env.walls, hull_B=env.hull, hull_h=env.hull_h[:, 1],
                                        width_scale=env.width_scale, reach=core.SWING_RANGE * gs, swing_hull=core.SWING_HULL * gs)
        else:
            hit_pred = core.hit_check(pme, self.yloc, p_used, env.walls, hull_B=env.hull, width_scale=env.width_scale, reach=core.SWING_RANGE * gs, swing_hull=core.SWING_HULL * gs)
        c1, c2, c3, dots = core.angle_checks(pme, self.yloc, p_used, yB_pred)
        # probability estimate (Gaussian uncertainties; calibration is evaluated, not assumed)
        sp = self.sigma_pos0 + 0.5 * np.linalg.norm(vB, axis=1) * tauA
        sa = np.radians(self.sigma_ang0) + 0.35 * np.abs(per.obs_yaw_rate) * hz
        ang_slack = np.abs(beta) - np.pi / 2
        p_ang = _fast_phi(ang_slack / np.maximum(sa, 1e-3))
        dirv = np.stack([np.cos(self.yloc), np.sin(self.yloc)], axis=-1)
        lat = np.abs(dirv[:, 0] * (p_used - pme)[:, 1] - dirv[:, 1] * (p_used - pme)[:, 0])
        slack_h = 42.0 * gs * env.width_scale - lat
        slack_r = 90.0 * gs * env.width_scale - r
        p_hit = _fast_phi(slack_h / sp) * _fast_phi(slack_r / sp) * _fast_phi((r - 48.0 * gs) / sp)
        phat = p_hit * p_ang * (c2 & c3)
        self.phat = phat
        strike = seen & (phat >= P['p_th']) & hit_pred & c1 & c2 & c3 & (ph >= 1)
        strike = strike | (direct & seen & (r < 85.0 * gs) & hit_pred & c1 & c2 & c3)
        right = np.stack([np.sin(y_to_B), -np.cos(y_to_B)], -1)
        vt = np.sum(env.vel[:, 0] * right, axis=1)
        tb = np.sum(per.belief_vel * right, axis=1)
        cur = np.stack([r, np.degrees(np.abs(beta_obs)), np.degrees(beta_obs * self.sigma_dir), np.degrees(per.obs_yaw_rate * self.sigma_dir),
                        np.linalg.norm(vB, axis=1), vt * self.sigma_dir, tb * self.sigma_dir, (t - np.where(self.t_commit < 0, t, self.t_commit)) * dt,
                        ph.astype(float), lat, phat, np.degrees(np.abs(beta))], axis=1)
        self.cur = cur
        if self.gate is not None:
            strike = strike & self.gate(cur)
        self.phat_at_strike = np.where(strike & np.isnan(self.phat_at_strike), phat, self.phat_at_strike)
        self.attacks += strike
        if self.log_features:
            if not hasattr(self, 'feat'):
                self.feat = np.full((N, 12), np.nan)
            new = strike & np.isnan(self.feat[:, 0])
            self.feat = np.where(new[:, None], cur, self.feat)
        return dict(f=f, s=s, yaw=self.yloc.copy(), attack=strike, pitch=pitch_cmd)

FEAT_NAMES = ['range', 'abs_beta_obs_deg', 'beta_obs_in_motion_dir_deg', 'B_yaw_rate_in_motion_dir_dps', 'B_speed', 'A_tangential_speed',
              'B_tangential_speed_rel_A', 'time_since_commit_s', 'phase', 'lateral_offset_u', 'p_hat', 'abs_beta_pred_deg']
