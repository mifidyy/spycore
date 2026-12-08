"""Infer a player's movement keys (9 digital combos: forward{-1,0,1} x side{-1,0,1}) per 0.06 s block from its recorded track,
by testing each combo through the validated SDK-ported movement (Phase B) and keeping the best displacement match.
Validated against the POV player's real recorded keys (ground truth)."""
import numpy as np
from sim import core
from demo.fulldata import TICK

COMBOS = [(f, s) for f in (0, 1, -1) for s in (0, -1, 1)]      # index 0 = no keys
BLOCK = 4                                                         # ticks per decision block (0.06 s) at 66 tick


def block_for(tick_s):
    """ticks per block so that a block lasts ~0.06 s at any tick rate (66 tick -> 4, 100 -> 6, 200 -> 12). Every model and threshold downstream counts in 0.06 s blocks."""
    return max(1, int(round(0.06 / tick_s)))
CLASS_SPEED = {1: 400., 2: 300., 3: 240., 4: 280., 5: 320., 6: 230., 7: 300., 8: 320., 9: 300.}


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def decode_blocks(x, y, yaw, M, v0_mode='central', switch_pen=0.0, vel_w=0.0, tick=TICK, block=BLOCK):
    """x,y,yaw(deg) sampled every `block` ticks (len n, NaN = missing; ptrack passes block_for(tick) so a block is ~0.06 s at any tick rate). Returns (best combo index per block t->t+1 (len n-1), cost per block, cost margin to 2nd best)."""
    n = len(x)
    h = block * tick
    if v0_mode == 'central':
        vx = np.r_[np.nan, (x[2:] - x[:-2]) / (2 * h), np.nan]; vy = np.r_[np.nan, (y[2:] - y[:-2]) / (2 * h), np.nan]
    else:
        vx = np.r_[np.nan, (x[1:] - x[:-1]) / h]; vy = np.r_[np.nan, (y[1:] - y[:-1]) / h]
    ok = np.isfinite(x[:-1]) & np.isfinite(x[1:]) & np.isfinite(vx[:-1]) & np.isfinite(yaw[:-1]) & np.isfinite(yaw[1:])
    idx = np.flatnonzero(ok)
    cost = np.full((len(COMBOS), len(idx)), np.inf)
    dyaw = wrap_deg(yaw[idx + 1] - yaw[idx])
    for c, (f, s) in enumerate(COMBOS):
        v = np.c_[vx[idx], vy[idx]]; p = np.c_[x[idx], y[idx]]
        for k in range(block):
            yw = np.radians(yaw[idx] + dyaw * (k + 1) / block)
            v = core.friction_step(v, tick)
            v = core.walk_accel(v, yw, np.full(len(idx), float(f)), np.full(len(idx), float(s)), np.full(len(idx), M), tick)
            p = p + v * tick
        cost[c] = np.hypot(p[:, 0] - x[idx + 1], p[:, 1] - y[idx + 1])
        if vel_w > 0:
            vn = np.c_[vx[idx + 1], vy[idx + 1]]
            cost[c] += vel_w * np.where(np.isfinite(vn[:, 0]), np.hypot(v[:, 0] - vn[:, 0], v[:, 1] - vn[:, 1]), 0.0)
    best = np.full(n - 1, -1); bc = np.full(n - 1, np.nan); mg = np.full(n - 1, np.nan)
    order = np.argsort(cost, 0)
    if switch_pen > 0 and len(idx) > 1:
        path = viterbi(cost, idx, switch_pen)
        best[idx] = path
    else:
        best[idx] = order[0]
    bc[idx] = cost[best[idx], np.arange(len(idx))]; mg[idx] = cost[order[1], np.arange(len(idx))] - cost[order[0], np.arange(len(idx))]
    return best, bc, mg


def viterbi(cost, idx, lam):
    """min-cost path through combos; a switch costs lam, only between consecutive blocks (idx step 1); gaps reset"""
    C, N = cost.shape
    out = np.zeros(N, int)
    start = 0
    breaks = np.flatnonzero(np.diff(idx) != 1) + 1
    for seg in np.split(np.arange(N), breaks):
        cs = np.minimum(cost[:, seg], 50.0)
        T = len(seg)
        dp = np.zeros((C, T)); bp = np.zeros((C, T), int)
        dp[:, 0] = cs[:, 0]
        for t in range(1, T):
            prev = dp[:, t - 1]
            stay = prev; sw = prev.min() + lam; arg = int(np.argmin(prev))
            take_stay = stay <= sw
            dp[:, t] = np.where(take_stay, stay, sw) + cs[:, t]
            bp[:, t] = np.where(take_stay, np.arange(C), arg)
        k = int(np.argmin(dp[:, -1]))
        for t in range(T - 1, -1, -1):
            out[seg[t]] = k; k = bp[k, t]
    return out
