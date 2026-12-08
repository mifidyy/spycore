"""Fit the sim's delayed-gain tracker (delay d, effective gain k, dead zone, look-ahead H, update period) to each real victim's yaw trace in the 3 s before the knife hit.
Vectorised random search over (windows x K samples). Output: demo/data/fitted_B.npz (rows = windows with a decent fit) + findings/DEMO/m5_fit_B.json/png"""
import os
import numpy as np, json
from demo.encounters import all_encounters
from demo.loader import TICK
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from spycore.paths import DATA, FINDINGS


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def simulate(pA, pB, yB0, d, k, dz, H, upd, T):
    """pA,pB (W,T,2); params arrays (W,K). returns yaw (W,K,T)"""
    W, K = d.shape
    y = np.repeat(yB0[:, None], K, axis=1).astype(float)
    out = np.zeros((W, K, T))
    ar = np.arange(W)[:, None]
    for t in range(T):
        idx = np.clip(t - d, 4, T - 1)                                  # (W,K)
        pa = pA[ar, idx]                                                   # (W,K,2)
        pa0 = pA[ar, np.clip(idx - 4, 0, T - 1)]
        v = (pa - pa0) / (4 * TICK)
        aim = pa + v * H[..., None]
        rel = aim - pB[:, t][:, None, :]
        ydes = np.arctan2(rel[..., 1], rel[..., 0])
        e = wrap(ydes - y)
        do = (t % upd == 0) & (np.abs(e) > dz)
        y = np.where(do, wrap(y + k * e), y)
        out[:, :, t] = y
    return out


def main(W=1500, K=400, seed=0, pre=210, post=-5):
    enc = all_encounters(pre=pre + 5, post=0)
    rng = np.random.default_rng(seed)
    sel = []
    for e in enc:
        n = len(e['ticks'])
        if n < pre or not e['vic_alive'].all():
            continue
        rg = np.linalg.norm(e['pA'][:, :2] - e['pB'][:, :2], axis=1)
        if np.median(rg) > 450 or np.median(rg) < 30:
            continue
        sel.append(e)
    rng.shuffle(sel)
    sel = sel[:W]
    W = len(sel)
    T = pre
    pA = np.stack([e['pA'][-T:, :2] for e in sel]); pB = np.stack([e['pB'][-T:, :2] for e in sel]); yB = np.stack([e['yB'][-T:] for e in sel])
    d = rng.integers(1, 45, (W, K)); k = rng.uniform(0.15, 1.8, (W, K)); dz = np.radians(rng.uniform(0, 20, (W, K)) * rng.random((W, K)))
    H = rng.uniform(0, 0.45, (W, K)); upd = int(rng.choice([1, 2, 3, 4, 6]))      # one update period per call; loop over several
    best = dict(err=np.full(W, np.inf))
    cols = {n: np.zeros(W) for n in ('d', 'k', 'dz', 'H', 'upd')}
    burn = 30
    for u in (1, 2, 4, 6):
        d = rng.integers(1, 45, (W, K)); k = rng.uniform(0.15, 1.8, (W, K)); dz = np.radians(rng.uniform(0, 20, (W, K)) * rng.random((W, K))); H = rng.uniform(0, 0.45, (W, K))
        ys = simulate(pA, pB, yB[:, 0], d, k, dz, H, u, T)
        err = np.sqrt(np.mean(wrap(ys[:, :, burn:] - yB[:, None, burn:]) ** 2, axis=2))
        j = err.argmin(1); eb = err[np.arange(W), j]
        better = eb < best['err']
        best['err'] = np.where(better, eb, best['err'])
        for n, arr in (('d', d), ('k', k), ('dz', dz), ('H', H)):
            cols[n] = np.where(better, arr[np.arange(W), j], cols[n])
        cols['upd'] = np.where(better, u, cols['upd'])
        print('update period', u, 'done', flush=True)
    # baselines: yaw held constant; instant perfect tracker (d=1,k=1,dz=0,H=0)
    hold = np.sqrt(np.mean(wrap(yB[:, burn:] - yB[:, [burn]]) ** 2, axis=1))
    inst = simulate(pA, pB, yB[:, 0], np.ones((W, 1), int), np.ones((W, 1)), np.zeros((W, 1)), np.zeros((W, 1)), 1, T)[:, 0]
    inst_err = np.sqrt(np.mean(wrap(inst[:, burn:] - yB[:, burn:]) ** 2, axis=1))
    good = best['err'] < np.radians(20)
    res = dict(n_windows=int(W), frac_good_fit_lt20deg=float(good.mean()), rmse_deg=dict(best_median=float(np.degrees(np.median(best['err']))), hold_median=float(np.degrees(np.median(hold))), instant_tracker_median=float(np.degrees(np.median(inst_err)))))
    res['best_beats_instant_frac'] = float((best['err'] < 0.8 * inst_err).mean())
    q = lambda a: [round(float(x), 3) for x in np.quantile(a[good], [.1, .25, .5, .75, .9])]
    res['fitted_param_quantiles_(good fits)'] = dict(delay_total_s=q(cols['d'] * TICK), k_eff=q(cols['k']), dead_zone_deg=q(np.degrees(cols['dz'])), H_s=q(cols['H']), update_ticks=q(cols['upd']))
    res['invented_priors'] = dict(tau_plus_display_s='U(0.12,0.30)+0.13 = 0.25-0.43', k_eff='kr U(0.5,1)*(1+over U(-0.2,0.5))', dead_zone_deg='~U(0,14)*U(0,1)', H_s='U(0,0.3)')
    json.dump(res, open(os.path.join(FINDINGS, 'DEMO/m5_fit_B.json'), 'w'), indent=1)
    np.savez(os.path.join(DATA, 'fitted_B.npz'), d=cols['d'][good], k=cols['k'][good], dz=cols['dz'][good], H=cols['H'][good], upd=cols['upd'][good], err=best['err'][good])
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    ax[0].hist(cols['d'][good] * TICK, bins=30); ax[0].axvspan(0.25, 0.43, color='orange', alpha=.2); ax[0].set_title('fitted total delay (s)\n(orange = my invented prior)')
    ax[1].hist(cols['k'][good], bins=30); ax[1].set_title('effective gain k (1 = exact)')
    ax[2].hist(np.degrees(cols['dz'][good]), bins=30); ax[2].set_title('dead zone (deg)')
    ax[3].hist(cols['H'][good], bins=30); ax[3].axvspan(0, 0.3, color='orange', alpha=.2); ax[3].set_title('look-ahead H (s)')
    plt.tight_layout(); plt.savefig(os.path.join(FINDINGS, 'DEMO/m5_fit_B.png'), dpi=80)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
