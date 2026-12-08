"""Phase B: movement fidelity on the *correct time base*.
Finding: demo ticks are jittery for the recorded entity; `simtime` (mod 100) is the server tick of each update and
the player advances one 0.015 s step per processed usercmd. So: cmd steps between two updates = delta simtime (mod 100).
open_loop(): start at an update, v0 from the previous interval, feed recorded cmds (offset `off` steps), compare the predicted position at later updates.
usage: python -m demo.dynamics_id [--demos N]"""
import argparse, glob, json, os
import numpy as np
from demo.fulldata import FullDemo, FULL, TICK, SPY
from sim import core
from spycore.paths import FINDINGS


def pov_updates(d):
    """alive POV spy updates with consistent cmd-step index K (cumulative delta simtime)"""
    ix = d.ent_rows(d.pov_ent); p = d.p
    ix = ix[p['state'][ix] == 0]
    sm = p['sim'][ix].astype(int)
    ds = np.mod(np.diff(sm), 100); ds = np.where(ds == 0, 100, ds)
    K = np.r_[0, np.cumsum(ds)]
    gap = np.r_[False, ds > 6]                         # break in continuity
    seg = np.cumsum(gap)
    return dict(K=K, x=p['x'][ix].astype(float), y=p['y'][ix].astype(float), z=p['z'][ix].astype(float), cls=p['cls'][ix], seg=seg, tick=p['tick'][ix].astype(int), ds=np.r_[1, ds],
                ping=p['ping'][ix].astype(float), sim=sm)


def cmd_arrays(d):
    """per-command arrays in command order, with command_number-gaps ignored (consecutive rows)"""
    u = d.uc
    return u['fwd'], u['side'], u['yaw'], u['btn'], u['tick'].astype(int), u['pitch']


def windows(U, horizon_steps, stride=20, flat=2.0, zthr=0.5):
    """start indices i0 with contiguous updates covering horizon_steps cmd steps, spy, flat"""
    out = []
    n = len(U['K'])
    j = 2
    while j < n - 2:
        i0 = j
        tgt = U['K'][i0] + horizon_steps
        i1 = np.searchsorted(U['K'], tgt)
        if i1 >= n:
            break
        if U['seg'][i0 - 2] == U['seg'][i1] and (U['cls'][i0:i1 + 1] == SPY).all() and np.ptp(U['z'][i0 - 2:i1 + 1]) < flat:
            out.append(i0)
            j += stride
        else:
            j += 1
    return np.array(out, int)


def anchor_by_tc(d, U, st, o):
    """cmd-stream index whose tick_count == (simtime of the update + o) mod 100, searched near the demo tick (tick_count is the server-synced client tick)"""
    tc = d.uc['tc'].astype(np.int64); T = d.uc['tick'].astype(int)
    a0 = np.searchsorted(T, U['tick'][st])
    out = np.zeros(len(st), int)
    want = (U['sim'][st] + o) % 100
    for w in range(len(st)):
        lo = max(a0[w] - 60, 0); hi = min(a0[w] + 60, len(tc))
        c = np.flatnonzero(tc[lo:hi] % 100 == want[w])
        out[w] = lo + c[np.argmin(np.abs(lo + c - a0[w]))] if len(c) else a0[w]
    return out


def predict(U, F, S, Y, starts, off, horizon_steps, M=320.0, mc=None, key=450.0, v0_mode='avg'):
    """open-loop predicted (x,y) trajectory per window at every cmd step; returns traj (W, horizon+1, 2)"""
    mc = mc or core.MoveConst
    W = len(starts)
    p = np.c_[U['x'][starts], U['y'][starts]]
    dk = (U['K'][starts] - U['K'][starts - 1]).astype(float)
    v = (p - np.c_[U['x'][starts - 1], U['y'][starts - 1]]) / (dk[:, None] * TICK)
    # cmd index of state update: K_i + c0 ; K runs over steps; cmds are indexed by position in recorded stream
    traj = np.zeros((W, horizon_steps + 1, 2)); traj[:, 0] = p
    base = U['K'][starts] + off
    for s in range(horizon_steps):
        k = np.clip(base + s, 0, len(F) - 1).astype(int)
        v = core.friction_step(v, TICK, mc)
        v = core.walk_accel(v, Y[k] * np.pi / 180.0, np.clip(F[k] / key, -1, 1), np.clip(S[k] / key, -1, 1), np.full(W, M), TICK, mc)
        p = p + v * TICK
        traj[:, s + 1] = p
    return traj


def evaluate(d, offs=range(-11, -5), horizon_steps=33, M=320.0, mc=None, max_w=4000):
    U = pov_updates(d)
    F, S, Y, B, T, P = cmd_arrays(d)
    st = windows(U, horizon_steps)
    if len(st) == 0:
        return None
    st = st[:max_w]
    # observed positions at the update indices within the horizon: map via K
    res = {}
    for off in offs:
        # the cmd stream index of the first update must be anchored: anchor with demo ticks (usercmd 'tick' ~ demo tick): cmd index of update i ~= index of first cmd with tick >= tick_i
        anchor = anchor_by_tc(d, U, st, off)
        base_off = 0
        # use per-window anchor + global offset (jitter of tick vs sim is absorbed by 'off')
        traj = np.zeros((len(st), horizon_steps + 1, 2))
        p = np.c_[U['x'][st], U['y'][st]]
        dk = (U['K'][st] - U['K'][st - 1]).astype(float)
        v = (p - np.c_[U['x'][st - 1], U['y'][st - 1]]) / (dk[:, None] * TICK)
        mcc = mc or core.MoveConst
        traj[:, 0] = p
        for s in range(horizon_steps):
            k = np.clip(anchor + s, 0, len(F) - 1).astype(int)
            v = core.friction_step(v, TICK, mcc)
            v = core.walk_accel(v, Y[k] * np.pi / 180.0, np.clip(F[k] / 450, -1, 1), np.clip(S[k] / 450, -1, 1), np.full(len(st), M), TICK, mcc)
            p = p + v * TICK
            traj[:, s + 1] = p
        # compare at observed updates
        errs = []
        for w, i0 in enumerate(st):
            tgt = U['K'][i0] + np.arange(1, horizon_steps + 1)
            jj = np.searchsorted(U['K'], tgt)
            m = (jj < len(U['K'])) & (U['K'][np.clip(jj, 0, len(U['K']) - 1)] == tgt)
            e = np.full(horizon_steps, np.nan)
            e[m] = np.hypot(traj[w, 1:, 0][m] - U['x'][jj[m]], traj[w, 1:, 1][m] - U['y'][jj[m]])
            errs.append(e)
        res[off] = np.array(errs)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--demos', type=int, default=20); a = ap.parse_args()
    stems = sorted(os.path.basename(p) for p in glob.glob(os.path.join(FULL, '*')))[::max(1, 420 // a.demos)]
    agg = {}
    n = 0
    for s in stems:
        d = FullDemo(s)
        if d.pov_ent is None or len(d.uc['tick']) < 1000:
            continue
        r = evaluate(d)
        if r is None:
            continue
        n += 1
        for off, e in r.items():
            agg.setdefault(off, []).append(e)
    print('demos', n)
    out = {}
    for off, lst in agg.items():
        e = np.concatenate(lst)
        out[int(off)] = dict(windows=int(len(e)), med_0p1=float(np.nanmedian(e[:, 6])), med_0p25=float(np.nanmedian(e[:, 16])), med_0p5=float(np.nanmedian(e[:, 32])), p90_0p5=float(np.nanquantile(e[:, 32], .9)), frac_lt15_0p5=float(np.nanmean(e[:, 32] < 15)))
        print('off %3d windows %d  median err @0.1s %.1f  @0.25s %.1f  @0.5s %.1f   frac<15u@0.5s %.2f' % (off, len(e), np.nanmedian(e[:, 6]), np.nanmedian(e[:, 16]), np.nanmedian(e[:, 32]), np.nanmean(e[:, 32] < 15)))
    json.dump(dict(demos=n, by_offset=out), open(os.path.join(FINDINGS, 'DEMO/B_dynamics_open_loop.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
