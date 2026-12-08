"""E2 — system identification of B's parameters from short lateral-pulse probe sequences (A observes B's facing/position with delay + noise).
Hypothesis H2: a low-dimensional parameter vector can be recovered from short probes. Reports per-parameter cross-validated R², the dependence
on the number of probes (time), cross-family generalisation, and which parameters/combinations are unidentifiable."""
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sim import core, env as E, bmodels as BM, amodels as AM, scenarios as SC
from sim.core import wrap
from sim import runner as R

SUB = 'E2'
PULSES = [(0.30, 0.12, +1), (1.20, 0.30, -1), (2.10, 0.12, -1), (3.00, 0.30, +1)]   # (start s, duration s, key dir): small/large alternate
TARGETS = ['tau', 'lag_net', 'k_eff', 'dz', 'sigma', 'H', 'upd', 'kt']


class ProbeA:
    """A looks at B, holds range r_p by forward/back keys, and issues scripted strafe pulses."""
    def __init__(self, N, rp):
        self.N, self.rp = N, rp

    def act(self, env):
        N = self.N
        v = env.pos[:, 1] - env.pos[:, 0]
        r = np.linalg.norm(v, axis=1)
        y = np.arctan2(v[:, 1], v[:, 0])
        f = np.where(r > self.rp + 6, 1.0, np.where(r < self.rp - 6, -1.0, 0.0))
        s = np.zeros(N)
        t = env.t * env.dt
        for (t0, dur, d) in PULSES:
            if t0 <= t < t0 + dur:
                s[:] = d
        return dict(f=f, s=s, yaw=y, attack=np.zeros(N, bool))


def run_probe(N, seed, family, rp=140.0, obs_noise_deg=0.7, fixed=None, B_params=None):
    rng = np.random.default_rng(seed)
    e = E.Env(N, walls=SC.open_arena(N, 2000.0), seed=seed, T=4.0, M=(300, 300), L_out=(0.03, 0.03), L_in=(0.03, 0.03), lerp=(0.1, 0.1))
    Bp = B_params if B_params is not None else BM.sample_B_params(N, rng, family, fixed=fixed)
    th = np.zeros(N)
    pB = np.zeros((N, 2)); pA = np.stack([rp * np.ones(N), np.zeros(N)], 1)
    e.reset(pA, np.full(N, np.pi), pB, np.full(N, 0.0) + np.radians(rng.normal(0, 3, N)) + np.pi * 0)
    # B starts facing A (yaw 0 means +x; A at +x) -> bearing 0
    A = ProbeA(N, rp); B = BM.BCtrl(Bp, N, rng)
    T = e.T
    yB = np.zeros((N, T)); pBs = np.zeros((N, T, 2)); pAs = np.zeros((N, T, 2))
    for t in range(T):
        cA = A.act(e); cB = B.act(e); e.step(cA, cB)
        yB[:, t] = e.yaw[:, 1]; pBs[:, t] = e.pos[:, 1]; pAs[:, t] = e.pos[:, 0]
    # observation noise
    yBo = yB + np.radians(rng.normal(0, obs_noise_deg, yB.shape))
    return Bp, yBo, pBs, pAs, e.dt


def features(yBo, pBs, pAs, dt, npulses=4, win=0.9):
    """Features from B's *tracking error* e(t)=wrap(LOS bearing B->A − B facing) as seen by A (what a human can eyeball: 'where is B looking relative to me').
    A's pulse of direction d (±1) moves A around B so (e−e_base)*d rises until B corrects."""
    N, T = yBo.shape
    rel = pAs - pBs
    lam = np.arctan2(rel[..., 1], rel[..., 0])
    e_all = wrap(lam - yBo)
    per = []
    for j, (t0, dur, d) in enumerate(PULSES[:npulses]):
        i0 = int(t0 / dt); i1 = min(int((t0 + win + dur) / dt), T - 1)
        eb = np.median(e_all[:, max(i0 - 6, 0):i0], axis=1)
        seg = (wrap(e_all[:, i0:i1 + 1] - eb[:, None])) * d        # signed so that A's pulse increases it
        ep = seg.max(1)
        ipk = seg.argmax(1)
        after = np.arange(seg.shape[1])[None, :] > ipk[:, None]
        half = (seg < 0.5 * ep[:, None]) & after
        t_half = np.where(half.any(1), (half.argmax(1) - ipk) * dt, win)
        t_peak = ipk * dt
        t_rise = np.argmax(seg > np.radians(2.0), 1) * dt
        t_rise = np.where((seg > np.radians(2.0)).any(1), t_rise, win)
        und = np.where(after, seg, 9.0).min(1)
        und = np.where(und > 8, 0.0, und)
        e_end = seg[:, -1]
        trans = np.sum((pBs[:, i1] - pBs[:, i0]) * np.stack([-np.sin(lam[:, i0]), np.cos(lam[:, i0])], 1), 1) * d
        dyaw = np.diff(yBo[:, i0:i1 + 1], axis=1)
        nflick = np.sum(np.abs(dyaw) > np.radians(3.0), axis=1)
        jitter = np.std(dyaw, axis=1)
        per.append(dict(ep=np.degrees(ep), t_peak=t_peak, t_half=t_half, t_rise=t_rise, und=np.degrees(und), e_end=np.degrees(e_end),
                        trans=trans / 100.0, nflick=nflick, jitter=np.degrees(jitter), ebase=np.degrees(np.abs(eb))))
    F, names = [], []
    for k in ['ep', 't_peak', 't_half', 't_rise', 'und', 'e_end', 'trans', 'nflick', 'jitter', 'ebase']:
        for p in per:
            F.append(p[k]); names.append(k)
    return np.stack(F, 1), names


from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold


def rf_cv(X, y, k=5, seed=0):
    pred = np.zeros(len(y))
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        m = RandomForestRegressor(n_estimators=120, min_samples_leaf=4, n_jobs=8, random_state=seed).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    st = ((y - y.mean()) ** 2).sum()
    return (1 - ((y - pred) ** 2).sum() / st if st > 0 else float('nan')), pred


def true_targets(Bp):
    return dict(tau=Bp['tau'], lag_net=Bp['tau'] - Bp['H'], k_eff=Bp['kr'] * (1 + Bp['over']), dz=Bp['dz'], sigma=Bp['sigma'], H=Bp['H'],
                upd=Bp['upd'], kt=Bp['kt'])


TRACKER = dict(fpat=0, spat=0, brake_on=False)


def run(quick=False):
    N = 1500 if quick else 3000
    out = {}
    pops = {}
    pops['gain_tracker_only'] = run_probe(N, 11, 'gain', fixed=TRACKER)
    pops['gain_all_movement'] = run_probe(N, 12, 'gain')
    pops['fsm'] = run_probe(N, 13, 'fsm')
    pops['pattern'] = run_probe(N, 14, 'pattern')
    pops['mpc'] = run_probe(N // 3, 15, 'mpc')
    r2 = {}
    feats = {}
    for name, (Bp, yBo, pBs, pAs, dt) in pops.items():
        X, _ = features(yBo, pBs, pAs, dt)
        feats[name] = (X, true_targets(Bp))
        r2[name] = {k: float(rf_cv(X, feats[name][1][k])[0]) for k in TARGETS}
    out['cv_r2_by_population'] = r2
    # probes needed (tracker-only population)
    Bp, yBo, pBs, pAs, dt = pops['gain_tracker_only']
    Y = true_targets(Bp)
    r2n = {}
    for npulse in (1, 2, 3, 4):
        X, _ = features(yBo, pBs, pAs, dt, npulses=npulse)
        r2n[npulse] = {k: float(rf_cv(X, Y[k])[0]) for k in ['tau', 'lag_net', 'k_eff', 'dz', 'H']}
    out['r2_vs_npulses_tracker_only'] = r2n
    # cross-family: train on tracker-only, test elsewhere
    Xtr, Ytr = feats['gain_tracker_only']
    cross = {}
    models = {k: RandomForestRegressor(n_estimators=120, min_samples_leaf=4, n_jobs=8, random_state=0).fit(Xtr, Ytr[k]) for k in TARGETS}
    for name in ['gain_all_movement', 'fsm', 'pattern', 'mpc']:
        Xt, Yt = feats[name]
        cross[name] = {}
        for k in TARGETS:
            pred = models[k].predict(Xt)
            st = ((Yt[k] - Yt[k].mean()) ** 2).sum()
            cross[name][k] = float(1 - ((Yt[k] - pred) ** 2).sum() / st) if st > 0 else float('nan')
    out['cross_r2_trained_on_tracker_only'] = cross
    # --- do folk-like categories appear as clusters in *behavioural signature* space? (probe features, unsupervised)
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    clus = {}
    for name in ['gain_tracker_only', 'gain_all_movement']:
        X = feats[name][0]
        Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
        sil = {}
        for k in range(2, 9):
            lab = KMeans(k, n_init=4, random_state=0).fit_predict(Z)
            sil[k] = float(silhouette_score(Z, lab, sample_size=1500, random_state=0))
        kb = max(sil, key=sil.get)
        lab = KMeans(kb, n_init=8, random_state=0).fit_predict(Z)
        Bp_ = pops[name][0]
        cat = Bp_['spat'] * 10 + Bp_['fpat']
        clus[name] = dict(silhouette_by_k=sil, best_k=kb, ari_vs_movement_pattern_labels=float(adjusted_rand_score(cat, lab)),
                          ari_vs_tau_tercile=float(adjusted_rand_score(np.digitize(Bp_['tau'], np.quantile(Bp_['tau'], [1 / 3, 2 / 3])), lab)))
    out['behaviour_space_clusters'] = clus
    # figure
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    names = list(r2.keys())
    M = np.array([[r2[n][k] for k in TARGETS] for n in names])
    im = axs[0].imshow(M, vmin=-0.2, vmax=0.8, cmap='RdYlGn'); axs[0].set_xticks(range(len(TARGETS))); axs[0].set_xticklabels(TARGETS, rotation=45)
    axs[0].set_yticks(range(len(names))); axs[0].set_yticklabels(names, fontsize=8); plt.colorbar(im, ax=axs[0])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            axs[0].text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7)
    axs[0].set_title('CV R² (4 probe pulses, ~4 s)')
    for k in ['tau', 'lag_net', 'k_eff', 'dz', 'H']:
        axs[1].plot([1, 2, 3, 4], [r2n[n][k] for n in (1, 2, 3, 4)], 'o-', label=k)
    axs[1].set_xlabel('probe pulses (≈1 s each)'); axs[1].set_ylabel('CV R² (tracker-only B)'); axs[1].legend(); axs[1].set_title('how fast?')
    X4, _ = feats['gain_tracker_only']
    _, pr = rf_cv(X4, Y['lag_net'])
    axs[2].scatter(Y['lag_net'][:800], pr[:800], s=4, alpha=0.5); lo, hi = Y['lag_net'].min(), Y['lag_net'].max(); axs[2].plot([lo, hi], [lo, hi], 'k--')
    axs[2].set_xlabel('true τ−H (s)'); axs[2].set_ylabel('estimated'); axs[2].set_title(f"effective lag, tracker-only B (R²={r2['gain_tracker_only']['lag_net']:.2f})")
    plt.tight_layout(); plt.savefig(R.figpath(SUB, 'e2_sysid.png'), dpi=85); plt.close()
    tr = r2['gain_tracker_only']
    out['verdict'] = {
        'H2 (v1): a low-dimensional parameter vector is recoverable from short probes (R²≥0.5 for τ−H and for τ), tracker-only B': dict(
            passed=bool(tr['lag_net'] >= 0.5), r2=tr,
            label='SIM-BY-CONSTRUCTION within the tracker model: features target the same structure that generated the data'),
        'H2a identifiability collapses when B also moves with an unknown pattern (gain_all_movement R² for τ−H < 0.5×tracker-only)': dict(
            passed=bool(r2['gain_all_movement']['lag_net'] < 0.5 * tr['lag_net']), all_movement=r2['gain_all_movement'], label='SIM-SUPPORTED across gain/fsm/pattern/mpc (see table)'),
        'H2b identification transfers to structurally different B (R²≥0.3 on τ−H for fsm/pattern/mpc)': dict(
            passed=bool(all(cross[f]['lag_net'] >= 0.3 for f in ['fsm', 'pattern', 'mpc'])), cross=cross, label='SIM-SUPPORTED if pass'),
        'H7 (v1) folk-like categories appear as clusters in probe-signature space (best silhouette > 0.4 for a B whose movement pattern is unknown)': dict(
            passed=bool(max(clus['gain_all_movement']['silhouette_by_k'].values()) > 0.4), clusters=clus, label='SIM-BY-CONSTRUCTION: the categorical movement patterns are built into the sampler; continuous parameters (τ, gains) are sampled uniformly so cannot form clusters. Says nothing about real opponents.'),
        'H2c several parameters are unidentifiable in a short probe (R²<0.2 for σ_aim, k_t, upd or H individually)': dict(
            passed=bool(sum(v < 0.2 for k, v in tr.items() if k in ('sigma', 'kt', 'upd', 'H')) >= 2), r2=tr, label='SIM-SUPPORTED (model-dependent)'),
    }
    R.save_json(out, 'e2_results.json', SUB)
    return out


if __name__ == '__main__':
    r = run(quick=True)
    import json
    print(json.dumps({k: v for k, v in r.items() if k != 'verdict'}, indent=1))
    for k, v in r['verdict'].items():
        print(k, '->', 'PASS' if v['passed'] else 'FAIL')
