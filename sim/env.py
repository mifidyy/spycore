"""env.py — batched two-agent environment on one 'server-time' timeline.

Agents: index 0 = A (attacker), 1 = B (target). Commands from controllers are (f,s,yaw,attack) per tick:
f,s in {-1,0,1} (digital keys: 8 directions + none), yaw absolute view angle (radians), attack bool.
Each command is processed by the server L_out ticks after it was issued (command delay line).
The strike (attack) is resolved at processing time with the lag-compensated state:
   position of the target = history at (t_exec - rewind_ticks)   [position rewound to what the attacker's screen showed]
   facing   of the target = current server yaw                  [view angle is NOT rewound; SOURCE_NOTES e4]
"""
import numpy as np
from . import core
from .core import wrap, MoveConst

OUT_RUNNING, OUT_SUCCESS, OUT_HIT_ANGLE_FAIL, OUT_MISS, OUT_A_HIT = 0, 1, 2, 3, 4
OUT_NAMES = {0: "timeout", 1: "success", 2: "hit_angle_fail", 3: "miss", 4: "A_hit_by_B"}


def A_(x, N, dtype=float):
    """broadcast scalar/array to shape (N,)"""
    a = np.asarray(x, dtype=dtype)
    return np.broadcast_to(a, (N,)).copy()


class Env:
    def __init__(self, N, dt=0.015, T=10.0, walls=None, M=(300.0, 300.0), L_out=(0.03, 0.03), L_in=(0.03, 0.03),
                 lerp=(0.1, 0.1), width_scale=1.0, cooldown=0.8, b_attacks=False, b_reach_scale=1.0,
                 key_subsample=False, hist_len=160, seed=0, A_aim_lead_ticks=0, rewind_facing=False, geom_scale=1.0, use_z=False, floor_z=(0.0, 0.0), duck=(False, False)):
        self.N = N
        self.dt = dt
        self.T = int(round(T / dt))
        self.rng = np.random.default_rng(seed)
        self.mc = MoveConst
        self.use_z = use_z                    # z-layer (3-D strike, air movement, gravity/jump, ducking); default OFF: behaviour identical to the 2-D sim
        self.floor_z = np.stack([A_(floor_z[0], N), A_(floor_z[1], N)], axis=1)
        self.duck = np.stack([A_(duck[0], N, bool), A_(duck[1], N, bool)], axis=1)
        self.eye_h = np.where(self.duck, 45.0, core.EYE_H['spy'])          # VEC_DUCK_VIEW 45 / spy eye 75 (tf_gamerules.cpp:1350,1369)
        self.hull_h = np.where(self.duck, 62.0, core.HULL_H)               # VEC_DUCK_HULL_MAX 62 / 82
        self.gs = float(geom_scale)           # Layer-1 device: scale hull/reach/swing-hull together (1.0 = real geometry)
        self.hull = MoveConst.hull * self.gs
        if walls is None:
            walls = np.full((N, 1, 4), 1e9)
            walls[..., 0:2] = 1e9
            walls[..., 2:4] = 1e9 + 1
        self.walls = walls
        self.M = np.stack([A_(M[0], N), A_(M[1], N)], axis=1)                       # (N,2)
        self.Lout_t = np.stack([np.rint(A_(L_out[i], N) / dt) for i in range(2)], axis=1).astype(int)
        self.Lin_t = np.stack([np.rint(A_(L_in[i], N) / dt) for i in range(2)], axis=1).astype(int)
        self.lerp_t = np.stack([np.rint(A_(lerp[i], N) / dt) for i in range(2)], axis=1).astype(int)
        # rewind for the attacker's strike = (L_in + L_out + lerp) in ticks: position of target as displayed at command time
        self.rewind_t = self.Lin_t + self.Lout_t + self.lerp_t                         # (N,2)
        self.net_view_t = self.Lin_t + self.lerp_t                                     # display delay of the other agent
        self.width_scale = A_(width_scale, N)
        self.cool_t = np.rint(A_(cooldown, N) / dt).astype(int)
        self.b_attacks = b_attacks
        self.b_reach_scale = b_reach_scale
        self.key_subsample = key_subsample
        self.rewind_facing = rewind_facing    # counterfactual: also rewind the target's view angle (NOT what the code does)
        self.H = hist_len
        self.Q = int(self.Lout_t.max()) + 2
        self.t = 0
        self.order_A_first = self.rng.random(N) < 0.5
        # state
        self.pos = np.zeros((N, 2, 2))
        self.vel = np.zeros((N, 2, 2))
        self.yaw = np.zeros((N, 2))
        self.z = self.floor_z.copy(); self.vz = np.zeros((N, 2)); self.grounded = np.ones((N, 2), bool); self.pitch = np.zeros((N, 2))
        # histories (post-step state at tick index) ring buffers
        self.hpos = np.zeros((N, self.H, 2, 2))
        self.hyaw = np.zeros((N, self.H, 2))
        self.hvel = np.zeros((N, self.H, 2, 2))
        self.hz = np.zeros((N, self.H, 2))
        # command delay line
        self.qf = np.zeros((N, self.Q, 2))
        self.qs = np.zeros((N, self.Q, 2))
        self.qy = np.zeros((N, self.Q, 2))
        self.qa = np.zeros((N, self.Q, 2), bool)
        self.qp = np.zeros((N, self.Q, 2)); self.qj = np.zeros((N, self.Q, 2), bool)
        # outcomes
        self.done = np.zeros(N, bool)
        self.outcome = np.zeros(N, int)
        self.strike_t = np.full(N, -1)
        self.strike_info = np.zeros((N, 8))     # hit_ok,c1,c2,c3,d1,d2,d3, rangeAB
        self.cd_until = np.zeros((N, 2), int)
        # openings (true instantaneous predicate; A aimed perfectly, no lag)
        self.open_now = np.zeros(N, bool)
        self.first_open = np.full(N, -1)
        self.open_ticks = np.zeros(N, int)
        self.run_len = np.zeros(N, int)
        self.max_run = np.zeros(N, int)
        self.n_runs = np.zeros(N, int)
        self.exposure = np.zeros(N, int)
        self.min_range = np.full(N, np.inf)
        # B-yaw-lag diagnostics
        self.attacks_issued = np.zeros(N, int)

    # ---------------------------------------------------------------- setup
    def reset(self, pA, yA, pB, yB):
        self.pos[:, 0] = pA
        self.pos[:, 1] = pB
        self.yaw[:, 0] = yA
        self.yaw[:, 1] = yB
        self.vel[:] = 0.0
        self.hpos[:] = self.pos[:, None]
        self.hyaw[:] = self.yaw[:, None]
        self.hvel[:] = 0.0
        self.z = self.floor_z.copy(); self.hz[:] = self.z[:, None]
        self.qy[:] = self.yaw[:, None, :]
        self.t = 0

    # ---------------------------------------------------------------- observation helpers
    def hist_at(self, delay_t, what='pos'):
        """state at tick (t - delay) for every episode; delay_t (N,) int>=1 (state after step of that tick)"""
        idx = np.maximum(self.t - delay_t, 0) % self.H
        ar = np.arange(self.N)
        if what == 'pos':
            return self.hpos[ar, idx]       # (N,2,2)
        if what == 'yaw':
            return self.hyaw[ar, idx]       # (N,2)
        if what == 'vel':
            return self.hvel[ar, idx]
        raise ValueError(what)

    # ---------------------------------------------------------------- step
    def step(self, cmdA, cmdB):
        N, dt, t = self.N, self.dt, self.t
        ar = np.arange(N)
        # store commands into the delay line at slot t
        slot = t % self.Q
        for i, cmd in enumerate((cmdA, cmdB)):
            self.qf[:, slot, i] = cmd['f']
            self.qs[:, slot, i] = cmd['s']
            self.qy[:, slot, i] = cmd['yaw']
            self.qa[:, slot, i] = cmd['attack']
            self.qp[:, slot, i] = cmd.get('pitch', 0.0)
            self.qj[:, slot, i] = cmd.get('jump', False)
        # read commands issued Lout ticks ago (server processes them now)
        f = np.zeros((N, 2)); s = np.zeros((N, 2)); yawc = np.zeros((N, 2)); att = np.zeros((N, 2), bool); pitc = np.zeros((N, 2)); jmp = np.zeros((N, 2), bool)
        for i in range(2):
            rd = (t - self.Lout_t[:, i]) % self.Q
            valid = (t - self.Lout_t[:, i]) >= 0
            f[:, i] = np.where(valid, self.qf[ar, rd, i], 0.0)
            s[:, i] = np.where(valid, self.qs[ar, rd, i], 0.0)
            yawc[:, i] = np.where(valid, self.qy[ar, rd, i], self.yaw[:, i])
            att[:, i] = np.where(valid, self.qa[ar, rd, i], False)
            pitc[:, i] = np.where(valid, self.qp[ar, rd, i], 0.0)
            jmp[:, i] = np.where(valid, self.qj[ar, rd, i], False)
        live = ~self.done
        # view angle: instant copy (player_command.cpp:407)
        self.yaw = np.where(live[:, None], yawc, self.yaw)
        self.pitch = np.where(live[:, None], pitc, self.pitch)

        ksf = ksc = 1.0
        # movement in order (first mover, then second); opponent hull is static during the other's move
        first = np.where(self.order_A_first, 0, 1)
        for stage in range(2):
            a = first if stage == 0 else 1 - first
            o = 1 - a
            pa = self.pos[ar, a]; va = self.vel[ar, a]; ya = self.yaw[ar, a]; Ma = self.M[ar, a]
            fa = f[ar, a]; sa = s[ar, a]
            if self.use_z:
                gr = self.grounded[ar, a]
                v_g = core.walk_accel(core.friction_step(va, dt, self.mc), ya, fa, sa, Ma, dt, self.mc)
                v_a = core.air_accel(va, ya, fa, sa, Ma, dt, self.mc)
                va = np.where(gr[:, None], v_g, v_a)
                zn, vzn, grn = core.vertical_step(self.z[ar, a], self.vz[ar, a], gr, self.floor_z[ar, a], dt, jump=jmp[ar, a])
                self.z[ar, a] = np.where(live, zn, self.z[ar, a]); self.vz[ar, a] = np.where(live, vzn, self.vz[ar, a]); self.grounded[ar, a] = np.where(live, grn, gr)
            else:
                va = core.friction_step(va, dt, self.mc)
                va = core.walk_accel(va, ya, fa, sa, Ma, dt, self.mc)
            opp = core.box_around(self.pos[ar, o], self.hull)[:, None, :]
            boxes = np.concatenate([self.walls, opp], axis=1)
            pn, vn, _ = core.slide_move(pa, va, dt, boxes, hull=self.hull)
            pn = np.where(live[:, None], pn, pa)
            vn = np.where(live[:, None], vn, va)
            self.pos[ar, a] = pn
            self.vel[ar, a] = vn
        # record history (post-step state of tick t)
        hi = t % self.H
        self.hpos[:, hi] = self.pos
        self.hyaw[:, hi] = self.yaw
        self.hvel[:, hi] = self.vel
        self.hz[:, hi] = self.z

        # --- strikes (processed this tick), A first
        self._resolve_attack(0, att[:, 0], live)
        if self.b_attacks:
            self._resolve_attack(1, att[:, 1], live)

        # --- openings / exposure diagnostics (true instantaneous state)
        self._diagnostics(live)
        self.t += 1

    def _resolve_attack(self, who, attack, live):
        N, t = self.N, self.t
        ar = np.arange(N)
        tgt = 1 - who
        can = attack & live & (~self.done) & (self.cd_until[:, who] <= t)
        if not can.any():
            return
        self.attacks_issued += can
        rew = self.rewind_t[:, who]
        idx = np.maximum(t - rew, 0) % self.H
        p_tgt_used = self.hpos[ar, idx, tgt]            # rewound position
        y_tgt_used = self.hyaw[ar, idx, tgt] if self.rewind_facing else self.yaw[:, tgt]   # current view angle (NOT rewound, SOURCE_NOTES e4)
        pA = self.pos[:, who]
        yA = self.yaw[:, who]
        walls = self.walls
        if self.use_z:
            z_tgt = self.hz[ar, idx, tgt]
            eye = np.concatenate([pA, (self.z[:, who] + self.eye_h[:, who])[:, None]], axis=1)
            hitok = core.hit_check3d(eye, yA, self.pitch[:, who], p_tgt_used, z_tgt, walls, hull_B=self.hull, hull_h=self.hull_h[:, tgt], width_scale=self.width_scale if who == 0 else 1.0,
                                     reach=core.SWING_RANGE * self.gs * (1.0 if who == 0 else self.b_reach_scale), swing_hull=core.SWING_HULL * self.gs)
        else:
          hitok = core.hit_check(pA, yA, p_tgt_used, walls, hull_B=self.hull,
                               width_scale=self.width_scale if who == 0 else 1.0,
                               reach=core.SWING_RANGE * self.gs * (1.0 if who == 0 else self.b_reach_scale), swing_hull=core.SWING_HULL * self.gs)
        c1, c2, c3, dots = core.angle_checks(pA, yA, p_tgt_used, y_tgt_used)
        if who == 0:
            succ = can & hitok & c1 & c2 & c3
            hit_fail = can & hitok & ~(c1 & c2 & c3)
            miss = can & ~hitok
            self.outcome = np.where(succ, OUT_SUCCESS, self.outcome)
            self.outcome = np.where(hit_fail, OUT_HIT_ANGLE_FAIL, self.outcome)
            self.outcome = np.where(miss, OUT_MISS, self.outcome)
            self.done |= can
            self.strike_t = np.where(can, t, self.strike_t)
            rng = np.linalg.norm(p_tgt_used - pA, axis=1)
            info = np.stack([hitok, c1, c2, c3, dots[0], dots[1], dots[2], rng], axis=1).astype(float)
            self.strike_info = np.where(can[:, None], info, self.strike_info)
        else:
            self.outcome = np.where(can & hitok & (self.outcome == OUT_RUNNING), OUT_A_HIT, self.outcome)
            self.done |= can & hitok
            self.cd_until[:, who] = np.where(can & ~hitok, t + self.cool_t, self.cd_until[:, who])

    def _diagnostics(self, live):
        pA, pB = self.pos[:, 0], self.pos[:, 1]
        v = pB - pA
        r = np.linalg.norm(v, axis=1)
        self.min_range = np.where(live, np.minimum(self.min_range, r), self.min_range)
        yaw_ab = np.arctan2(v[:, 1], v[:, 0])
        if self.use_z:
            eye_z = self.z[:, 0] + self.eye_h[:, 0]
            pit = np.arctan2(eye_z - (self.z[:, 1] + 0.5 * self.hull_h[:, 1]), np.maximum(r, 1e-6))      # perfect pitch aim at the victim's centre (positive = down)
            hitok = core.hit_check3d(np.concatenate([pA, eye_z[:, None]], axis=1), yaw_ab, pit, pB, self.z[:, 1], self.walls, hull_B=self.hull, hull_h=self.hull_h[:, 1],
                                     width_scale=self.width_scale, reach=core.SWING_RANGE * self.gs, swing_hull=core.SWING_HULL * self.gs)
        else:
            hitok = core.hit_check(pA, yaw_ab, pB, self.walls, hull_B=self.hull, width_scale=self.width_scale, reach=core.SWING_RANGE * self.gs, swing_hull=core.SWING_HULL * self.gs)
        c1, c2, c3, _ = core.angle_checks(pA, yaw_ab, pB, self.yaw[:, 1])
        op = hitok & c1 & c2 & c3 & live
        newrun = op & ~self.open_now
        self.n_runs += newrun
        self.first_open = np.where((self.first_open < 0) & op, self.t, self.first_open)
        self.open_ticks += op
        self.run_len = np.where(op, self.run_len + 1, 0)
        self.max_run = np.maximum(self.max_run, self.run_len)
        self.open_now = op
        # exposure: A inside B's front half-plane and within strike reach of B (centre distance <= 90)
        fb = np.stack([np.cos(self.yaw[:, 1]), np.sin(self.yaw[:, 1])], axis=-1)
        in_front = np.sum((pA - pB) * fb, axis=1) > 0
        self.exposure += (in_front & (r <= 90.0 * self.gs) & live)

    # ---------------------------------------------------------------- run
    def run(self, ctrlA, ctrlB):
        for _ in range(self.T):
            if self.done.all():
                break
            cA = ctrlA.act(self)
            cB = ctrlB.act(self)
            self.step(cA, cB)
        return self.results()

    def results(self):
        return dict(outcome=self.outcome.copy(), strike_t=self.strike_t.copy(), strike_info=self.strike_info.copy(),
                    first_open=self.first_open.copy(), open_ticks=self.open_ticks.copy(), max_run=self.max_run.copy(),
                    n_runs=self.n_runs.copy(), exposure=self.exposure.copy(), min_range=self.min_range.copy(),
                    attacks=self.attacks_issued.copy(), ticks=self.t)
