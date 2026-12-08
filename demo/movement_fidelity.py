"""M6a: (1) class max speeds measured from demos (replaces 'UNKNOWN' in profile_real.yaml); (2) open-loop replay of the POV spy: feed the recorded usercmd keys/aim to the ported movement and compare with the recorded trajectory."""
import glob, os, json
import numpy as np, pandas as pd
from demo.loader import DemoData, WIN, TICK
from sim import core
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from spycore.paths import FINDINGS

CLASSES = {1: 'scout', 2: 'sniper', 3: 'soldier', 4: 'demoman', 5: 'medic', 6: 'heavy', 7: 'pyro', 8: 'spy', 9: 'engineer'}


def class_speeds(stems):
    sp = {c: [] for c in CLASSES}
    for s in stems:
        d = DemoData(s)
        for e, g in d._by_ent.items():
            g = g[(g['state'] == 0)]
            if len(g) < 20:
                continue
            t = g.index.to_numpy(); x = g['x'].to_numpy(); y = g['y'].to_numpy(); z = g['z'].to_numpy(); cl = g['class'].to_numpy()
            k = 2
            dt = (t[k:] - t[:-k]) * TICK
            ok = (dt > 0) & (dt < 0.05)
            v = np.hypot(x[k:] - x[:-k], y[k:] - y[:-k]) / np.where(dt > 0, dt, 1)
            vz = np.abs(z[k:] - z[:-k]) / np.where(dt > 0, dt, 1)
            m = ok & (vz < 25) & (cl[k:] == cl[:-k])          # grounded-ish, same class
            for c in np.unique(cl[k:][m]):
                if int(c) in sp:
                    sp[int(c)].append(v[m & (cl[k:] == c)])
    out = {}
    for c, arrs in sp.items():
        if arrs:
            a = np.concatenate(arrs)
            a = a[(a > 100) & (a < 700)]
            if len(a) > 500:
                h, e = np.histogram(a, bins=np.arange(100, 700, 4))
                j = int(np.argmax(h[: int((450 - 100) / 4)]))                 # first (1x) peak: below 450 u/s (the 2x peak is a 33 Hz update artefact)
                mode = 0.5 * (e[j] + e[j + 1])
                near = a[np.abs(a - mode) < 8]
                out[CLASSES[c]] = dict(n=int(len(a)), mode_u_s=float(np.median(near)), peak_share_within_8u=float(len(near) / len(a)))
    return out


def open_loop(stems, horizon=67, lags=range(0, 9), M=None, max_windows=3000, seed=0, v0_mode='backward', min_other_dist=None):
    rng = np.random.default_rng(seed)
    errs = {L: [] for L in lags}
    nused = 0
    for s in stems:
        d = DemoData(s)
        if d.pov_uid is None:
            continue
        ent = d.uid2ent.get(d.pov_uid)
        if ent not in d._by_ent:
            continue
        g = d._by_ent[ent]
        g = g[~g.index.duplicated()]
        uc = d.usercmds.drop_duplicates('tick', keep='last').set_index('tick')
        ticks = g.index.to_numpy()
        # candidate starts: contiguous stretches of >= horizon+10 ticks, grounded, moving
        full = np.arange(ticks.min(), ticks.max() + 1)
        gg = g.reindex(full)
        ok = gg['x'].notna().to_numpy()
        for st in range(15, len(full) - horizon - 10, 40):
            if not ok[st - 8:st + horizon + 1].all():
                continue
            x = gg['x'].to_numpy(); y = gg['y'].to_numpy(); z = gg['z'].to_numpy()
            if np.abs(z[st - 8:st + horizon + 1] - z[st]).max() > 3.0:      # flat ground only (no ramps/jumps)
                continue
            if gg['state'].iloc[st] != 0:
                continue
            if min_other_dist is not None:
                tt = full[st] + np.arange(0, horizon + 1, 10)
                near = False
                for e2, g2 in d._by_ent.items():
                    if e2 == ent:
                        continue
                    r2 = g2.reindex(tt, method='ffill', tolerance=10)
                    dd = np.hypot(r2['x'].to_numpy() - x[st:st + horizon + 1:10][:len(tt)], r2['y'].to_numpy() - y[st:st + horizon + 1:10][:len(tt)])
                    if np.nanmin(np.where(np.isnan(dd), 1e9, dd)) < min_other_dist:
                        near = True
                        break
                if near:
                    continue
            tk = full[st:st + horizon + 1]
            u = uc.reindex(np.arange(full[st] - 12, full[st] + horizon + 1)).ffill().bfill()
            if u.empty:
                continue
            v0 = (np.array([x[st] - x[st - 2], y[st] - y[st - 2]]) if v0_mode == 'backward' else np.array([x[st + 2] - x[st - 2], y[st + 2] - y[st - 2]]) / 2.0) / (2 * TICK)
            nused += 1
            for L in lags:
                v = v0[None].copy(); p = np.array([[x[st], y[st]]])
                traj = [p[0].copy()]
                for i in range(horizon):
                    uu = u.loc[full[st] + i - L] if (full[st] + i - L) in u.index else u.iloc[0]
                    fk, sk = float(np.clip(uu['fwd'] / 450.0, -1, 1)), float(np.clip(uu['side'] / 450.0, -1, 1))
                    yaw = np.array([uu['yaw'] * np.pi / 180.0])
                    v = core.friction_step(v, TICK)
                    v = core.walk_accel(v, yaw, np.array([fk]), np.array([sk]), np.array([M]), TICK)
                    p = p + v * TICK
                    traj.append(p[0].copy())
                traj = np.array(traj)
                real = np.stack([x[st:st + horizon + 1], y[st:st + horizon + 1]], 1)
                errs[L].append(np.hypot(*(traj - real).T))
            if nused >= max_windows:
                break
        if nused >= max_windows:
            break
    return {L: np.array(v) for L, v in errs.items()}, nused


def main():
    stems = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(WIN, '*'))) if os.path.exists(os.path.join(p, 'players.csv'))]
    sp = class_speeds(stems)
    print(json.dumps(sp, indent=1))
    M = sp['spy']['mode_u_s']
    errs, n = open_loop(stems, M=round(M, 1))
    res = dict(class_speeds=sp, spy_M_used=round(M, 1), n_windows=n, by_lag={})
    for L, e in errs.items():
        res['by_lag'][int(L)] = dict(rmse_0p5s=float(np.sqrt(np.mean(e[:, 33] ** 2))), median_1s=float(np.median(e[:, -1])), p90_1s=float(np.quantile(e[:, -1], .9)), frac_lt10u_1s=float((e[:, -1] < 10).mean()))
    bestL = min(res['by_lag'], key=lambda L: res['by_lag'][L]['rmse_0p5s'])
    res['best_lag_ticks'] = bestL
    json.dump(res, open(os.path.join(FINDINGS, 'DEMO/m6a_movement_fidelity.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'class_speeds'}, indent=1))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = np.arange(errs[bestL].shape[1]) * TICK
    for L in (0, bestL, 8):
        ax[0].plot(t, np.median(errs[L], axis=0), label=f'cmd lag {L} ticks')
    ax[0].set_xlabel('time since start (s)'); ax[0].set_ylabel('median position error (u)'); ax[0].legend(); ax[0].set_title(f'open-loop replay of recorded keys ({n} flat windows)')
    ax[1].plot([L for L in res['by_lag']], [res['by_lag'][L]['rmse_0p5s'] for L in res['by_lag']], 'o-'); ax[1].set_xlabel('command→state lag (ticks)'); ax[1].set_ylabel('RMSE at 0.5 s (u)')
    plt.tight_layout(); plt.savefig(os.path.join(FINDINGS, 'DEMO/m6a_movement_fidelity.png'), dpi=85)


if __name__ == '__main__':
    main()
