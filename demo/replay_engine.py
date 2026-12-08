"""Replay / counterfactual engine: restart a REAL encounter at block g0, simulate B with the learned policy (and optionally A) on the validated SDK physics,
and resolve a knife press at a chosen tick with the code-verified strike rule (reach hull + angle checks; B position rewound by lag compensation, B yaw current).
A modes: 'real' (A follows its recorded track exactly; use to test what the model predicts for what really happened) or 'sim' (A driven by a policy / forced keys; counterfactuals).
Everything is batched: S scenarios x N Monte-Carlo samples.   Limits: no map geometry (walls), no player-player collision, ground movement only."""
import numpy as np
from sim import core
from demo.fulldata import TICK
from demo.decode_keys import BLOCK, COMBOS
from demo.opp_features import make_features
from demo.opp_rollout import KF, KS

TPB = BLOCK                       # ticks per block


def simulate(S_in, N, rng, polB, polA=None, a_mode='real', a_forced=None, press_tick=None, rew_ticks=None, nb_total=None, resolve=True):
    """S_in: dict of per-scenario arrays (leading dim S):
       Bh_x,y,yaw,kf,ks (S,6)  B history, last col = block g0 ; Bz, M_B, cls_B, ping_B, v0_B (S,2)
       A_x,A_y,A_yaw (S, 6+nb_total+1) real A blocks g0-5 .. ; (A real path; also used as A's initial history in 'sim' mode)
       Ah_kf,Ah_ks (S,6) A history keys (sim mode), Az, M_A, cls_A, ping_A, v0_A (S,2)
       press_tick (S,) ticks after g0 (float ok), rew_ticks (S,) lag-comp rewind in ticks.
       a_forced: optional dict {'k': (S,) first forced block, 'n': (S,) number of forced blocks, 'f': (S,N or S) key f, 's': ... } sim mode only
       Returns dict with B/A state at the press and outcomes (hit, stab) of shape (S, N)."""
    S = len(S_in['Bz']); n = S * N
    rep = lambda a: np.repeat(a, N, axis=0)
    Bx, By, Byaw, Bkf, Bks = (rep(S_in['Bh_' + k]).copy() for k in ['x', 'y', 'yaw', 'kf', 'ks'])
    Bz = rep(S_in['Bz']); MB = rep(S_in['M_B']); clsB = rep(S_in['cls_B']); pingB = rep(S_in['ping_B']); vB = rep(S_in['v0_B']).copy()
    Ablk = {k: rep(S_in['A_' + k]) for k in ['x', 'y', 'yaw']}
    Az = rep(S_in['Az'])
    nbt = nb_total
    # A history (6 cols ending at g0 -> in S_in['A_*'] these are cols 0..5, col 5 = g0)
    Ax, Ay, Ayaw = (Ablk[k][:, :6].copy() for k in ['x', 'y', 'yaw'])
    Akf = rep(S_in['Ah_kf']).copy() if a_mode == 'sim' else None; Aks = rep(S_in['Ah_ks']).copy() if a_mode == 'sim' else None
    vA = rep(S_in['v0_A']).copy() if a_mode == 'sim' else None
    MA = rep(S_in['M_A']); clsA = rep(S_in['cls_A']); pingA = rep(S_in['ping_A'])
    PRE = 6 * TPB
    T = nbt * TPB
    posB = np.zeros((n, PRE + T + 1, 2)); yawB = np.zeros((n, PRE + T + 1)); posA = np.zeros((n, PRE + T + 1, 2)); yawA = np.zeros((n, PRE + T + 1))
    # pre-history ticks from blocks (cols 0..5 -> ticks -20..0); earlier ticks are held constant
    pre_t = np.arange(-PRE, 1)
    # vectorised interpolation of pre-history using np.interp per row is slow; use linear weights
    def pre_interp(hist, is_yaw=False):
        h = np.unwrap(np.radians(hist), axis=1) if is_yaw else hist
        if is_yaw:
            h = np.degrees(h)
        t = np.clip((pre_t + 5 * TPB) / TPB, 0, 4.999)
        i = np.floor(t).astype(int); w = t - i
        out = h[:, i] * (1 - w) + h[:, i + 1] * w
        return out % 360 if is_yaw else out
    posB[:, :PRE + 1, 0] = pre_interp(Bx); posB[:, :PRE + 1, 1] = pre_interp(By); yawB[:, :PRE + 1] = pre_interp(Byaw, True)
    posA[:, :PRE + 1, 0] = pre_interp(Ax); posA[:, :PRE + 1, 1] = pre_interp(Ay); yawA[:, :PRE + 1] = pre_interp(Ayaw, True)
    # real A per-tick path for blocks g0 .. g0+nbt
    if a_mode == 'real':
        ablk_x = Ablk['x'][:, 5:]; ablk_y = Ablk['y'][:, 5:]; ablk_yaw = np.degrees(np.unwrap(np.radians(Ablk['yaw'][:, 5:]), axis=1))
        tti = np.arange(T + 1)
        t = np.clip(tti / TPB, 0, ablk_x.shape[1] - 1.001); i = np.floor(t).astype(int); w = t - i
        posA[:, PRE:, 0] = ablk_x[:, i] * (1 - w) + ablk_x[:, i + 1] * w
        posA[:, PRE:, 1] = ablk_y[:, i] * (1 - w) + ablk_y[:, i + 1] * w
        yawA[:, PRE:] = (ablk_yaw[:, i] * (1 - w) + ablk_yaw[:, i + 1] * w) % 360
    Bz6 = np.repeat(Bz[:, None], 6, 1); Az3 = np.repeat(Az[:, None], 3, 1); Az6 = np.repeat(Az[:, None], 6, 1)
    x_b = Bx[:, -1].copy(); y_b = By[:, -1].copy(); yaw_b = Byaw[:, -1].copy()
    for m in range(nbt):
        # ---- B decides (sees A 2 blocks late)
        XB = make_features(Bx, By, Byaw, Bkf, Bks, Bz6, Ax[:, -5:-2], Ay[:, -5:-2], Ayaw[:, -5:-2], Az3, clsB, pingB)
        kB, dyB = polB.sample(XB, rng)
        fB, sB = KF[kB], KS[kB]
        if a_mode == 'sim':
            XA = make_features(Ax, Ay, Ayaw, Akf, Aks, Az6, Bx[:, -5:-2], By[:, -5:-2], Byaw[:, -5:-2], np.repeat(Bz[:, None], 3, 1), clsA, pingA)
            kA, dyA = polA.sample(XA, rng)
            fA, sA = KF[kA].copy(), KS[kA].copy()
            if a_forced is not None:
                forced = (m >= rep(a_forced['k'])) & (m < rep(a_forced['k']) + rep(a_forced['n']))
                fA = np.where(forced, rep(a_forced['f']) if np.ndim(a_forced['f']) == 1 else a_forced['f'].reshape(n), fA)
                sA = np.where(forced, rep(a_forced['s']) if np.ndim(a_forced['s']) == 1 else a_forced['s'].reshape(n), sA)
                if 'dyaw' in a_forced:
                    dyA = np.where(forced, rep(a_forced['dyaw']), dyA)
            yA0 = Ayaw[:, -1]; pA = np.c_[Ax[:, -1], Ay[:, -1]]
        yB0 = Byaw[:, -1]; pB = np.c_[Bx[:, -1], By[:, -1]]
        for t in range(TPB):
            ywB = np.radians(yB0 + dyB * (t + 1) / TPB)
            vB = core.friction_step(vB, TICK); vB = core.walk_accel(vB, ywB, fB, sB, MB, TICK); pB = pB + vB * TICK
            col = PRE + m * TPB + t + 1
            posB[:, col] = pB; yawB[:, col] = (yB0 + dyB * (t + 1) / TPB) % 360
            if a_mode == 'sim':
                ywA = np.radians(yA0 + dyA * (t + 1) / TPB)
                vA = core.friction_step(vA, TICK); vA = core.walk_accel(vA, ywA, fA, sA, MA, TICK); pA = pA + vA * TICK
                posA[:, col] = pA; yawA[:, col] = (yA0 + dyA * (t + 1) / TPB) % 360
        # ---- push histories
        Bkf[:, -1] = fB; Bks[:, -1] = sB
        for arr in (Bx, By, Byaw, Bkf, Bks):
            arr[:, :-1] = arr[:, 1:]
        Bx[:, -1] = pB[:, 0]; By[:, -1] = pB[:, 1]; Byaw[:, -1] = (yB0 + dyB) % 360; Bkf[:, -1] = 0.0; Bks[:, -1] = 0.0
        if a_mode == 'sim':
            Akf[:, -1] = fA; Aks[:, -1] = sA
            for arr in (Ax, Ay, Ayaw, Akf, Aks):
                arr[:, :-1] = arr[:, 1:]
            Ax[:, -1] = pA[:, 0]; Ay[:, -1] = pA[:, 1]; Ayaw[:, -1] = (yA0 + dyA) % 360; Akf[:, -1] = 0.0; Aks[:, -1] = 0.0
        else:
            for arr, key in ((Ax, 'x'), (Ay, 'y'), (Ayaw, 'yaw')):
                arr[:, :-1] = arr[:, 1:]; arr[:, -1] = Ablk[key][:, 5 + m + 1]
    out = dict(posB=posB.reshape(S, N, -1, 2), yawB=yawB.reshape(S, N, -1), posA=posA.reshape(S, N, -1, 2), yawA=yawA.reshape(S, N, -1), PRE=PRE)
    if resolve and press_tick is not None:
        out.update(resolve_press(out, press_tick, rew_ticks))
    return out


def resolve_press(out, press_tick, rew_ticks):
    """strike rule at tick press_tick (fractional ok, relative to g0): A real/simulated state; B position rewound by rew_ticks, B yaw current. Returns hit (reach) and stab (reach & angle checks)."""
    posB, yawB, posA, yawA, PRE = out['posB'], out['yawB'], out['posA'], out['yawA'], out['PRE']
    S, N, C, _ = posB.shape
    tp = np.clip(PRE + np.asarray(press_tick, float), 1, C - 1.001)
    tr = np.clip(tp - np.asarray(rew_ticks, float), 0, C - 1.001)

    def at(P, t, yaw=False):
        i = np.floor(t).astype(int); w = (t - i)[:, None]
        r = np.arange(S)
        a, b = P[r, :, i], P[r, :, i + 1]
        if yaw:
            return (a + ((b - a + 180) % 360 - 180) * w) % 360
        return a * (1 - w[..., None]) + b * w[..., None]
    pB_rew = at(posB, tr); yB_now = at(yawB, tp, True); pA = at(posA, tp); yA = at(yawA, tp, True)
    n = S * N
    pa = pA.reshape(n, 2); ya = np.radians(yA.reshape(n)); pb = pB_rew.reshape(n, 2); yb = np.radians(yB_now.reshape(n))
    walls = np.full((n, 1, 4), 1e9); walls[..., 2:4] = 1e9 + 1
    hit = core.hit_check(pa, ya, pb, walls)
    c1, c2, c3, _ = core.angle_checks(pa, ya, pb, yb)
    stab = hit & c1 & c2 & c3
    rel = pa - pb
    margin = np.abs((np.degrees(np.arctan2(rel[:, 1], rel[:, 0]) - yb) + 180) % 360 - 180) - 90
    return dict(hit=hit.reshape(S, N), stab=stab.reshape(S, N), margin=margin.reshape(S, N), range=np.hypot(*rel.T).reshape(S, N))
