"""Phase 4 — discovery without deep RL. A = 8-parameter controller; CMA-ES per B region and worst-case across regions; distillation (decision tree,
rule extraction, ablations, trajectory clustering); every distilled rule is tested independently on fresh draws and unseen B structures."""
import numpy as np, json, os, time
from concurrent.futures import ProcessPoolExecutor
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sim import runner as R, env as E, bmodels as BM, amodels as AM

SUB = 'P4'
C_FAIL = 0.25          # cost of a failed attempt relative to a success (swept in reporting: 0.1,0.25,0.5,1.0)
REGIONS = {
    'fast_low_delay': ('gain', lambda P: P['tau'] < 0.17),
    'slow_high_delay': ('gain', lambda P: P['tau'] > 0.24),
    'translation_led': ('gain', lambda P: (P['spat'] == 1) & (P['kt'] > 0.6) & (P['kr'] < 0.75)),
    'rotation_led': ('gain', lambda P: (P['spat'] == 0) & (P['kr'] > 0.75)),
    'pattern_movers': ('pattern', lambda P: np.ones(len(P['tau']), bool)),
}


def sample_region(N, seed, name):
    fam, pred = REGIONS[name]
    rng = np.random.default_rng(seed)
    pool = BM.sample_B_params(N * 40, rng, fam)
    m = pred(pool)
    idx = np.where(m)[0][:N]
    assert len(idx) == N, (name, len(idx))
    P = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in pool.items()}
    return P


DISABLE_AT = dict(n_feint=8.0, T_feint=1.15, th_commit=78.0, th_flip=85.0)     # top end of the range means "rule disabled" (so every baseline is inside the family)


def vec_to_params(x, N):
    b = AM.A_BOUNDS
    out = {}
    for xi, k in zip(x, AM.A_PARAM_NAMES):
        lo, hi = b[k]
        v = lo + np.clip(xi, 0, 1) * (hi - lo)
        if k in ('n_feint', 't_off'):
            v = np.round(v)
        if k in DISABLE_AT and v >= DISABLE_AT[k] - 1e-9:
            v = 1e9
        out[k] = np.full(N, float(v))
    return out


def encode(params):
    """inverse of vec_to_params for a dict of scalar params (baselines)"""
    b = AM.A_BOUNDS
    x = []
    for k in AM.A_PARAM_NAMES:
        v = float(params[k])
        lo, hi = b[k]
        if v >= 1e8:
            v = hi
        x.append((v - lo) / (hi - lo))
    return np.clip(np.array(x), 0, 1)


def second_guess_x():
    return encode(dict(r_app=250.0, r_orb=80.0, n_feint=1e9, T_feint=1e9, th_commit=1e9, th_flip=20.0, p_th=0.5, t_off=0))


def default_x():
    d = AM.default_A_params(1)
    return encode({k: float(d[k][0]) for k in AM.A_PARAM_NAMES})


def evaluate(x, Bp, seed, c=C_FAIL, N=None, T=8.0, fam_ctrl=None, ctrl_kw=None):
    N = len(Bp['tau']) if N is None else N
    Ap = vec_to_params(x, N)
    # th_flip: use the second-guess rule only if th_commit param says so (keep simple: disabled)
    res = R.run_batch(N, seed, B_family=Bp['family'], A_params=Ap, B_params=Bp, env_kw=dict(T=T), A_ctrl_kw=ctrl_kw)
    return res


def value_of(res, c=C_FAIL):
    return R.summarize(res, c)['value']


def optimise_region(args):
    name, seed, N, iters, popsize = args
    import cma
    Bp = sample_region(N, seed, name)
    x0 = second_guess_x()
    es = cma.CMAEvolutionStrategy(x0, 0.25, dict(popsize=popsize, bounds=[0, 1], seed=seed, verbose=-9, maxiter=iters))
    hist = []
    t0 = time.time()
    while not es.stop():
        xs = es.ask()
        fs = [-value_of(evaluate(x, Bp, seed + 1)) for x in xs]
        es.tell(xs, fs)
        hist.append(-min(fs))
    return dict(name=name, x=es.result.xbest.tolist(), best_value=-es.result.fbest, history=hist, evals=es.result.evaluations, secs=time.time() - t0)


def optimise_worst(args):
    seed, N, iters, popsize = args
    import cma
    Bps = {n: sample_region(N, seed + 10 + i, n) for i, n in enumerate(REGIONS)}
    x0 = second_guess_x()
    es = cma.CMAEvolutionStrategy(x0, 0.25, dict(popsize=popsize, bounds=[0, 1], seed=seed, verbose=-9, maxiter=iters))
    hist = []
    t0 = time.time()
    while not es.stop():
        xs = es.ask()
        fs = []
        for x in xs:
            vals = [value_of(evaluate(x, Bp, seed + 1)) for Bp in Bps.values()]
            fs.append(-min(vals))
        es.tell(xs, fs)
        hist.append(-min(fs))
    return dict(name='worst_case', x=es.result.xbest.tolist(), best_value=-es.result.fbest, history=hist, evals=es.result.evaluations, secs=time.time() - t0)


def describe(x):
    p = vec_to_params(x, 1)
    return {k: (float(v[0]) if v[0] < 1e8 else 'disabled') for k, v in p.items()}


def test_all(opt, N=1200, seed=5000):
    """held-out test: fresh B draws per region (new seeds), + unseen family (fsm, mpc), vs baselines with the same strike threshold."""
    rows = {}
    xs = {n: np.array(o['x']) for n, o in opt.items()}
    for name in REGIONS:
        Bp = sample_region(N, seed + hash(name) % 1000, name)
        rows[name] = {}
        for who, x in list(xs.items()) + [('default_param', default_x())]:
            res = evaluate(x, Bp, seed + 7)
            s = {c: R.summarize(res, c)['value'] for c in (0.1, 0.25, 0.5, 1.0)}
            sm = R.summarize(res, 0.25)
            rows[name][who] = dict(success=sm['success'], attempts=sm['attempts'], precision=sm['precision'], value_by_c=s, timeout=sm['timeout'])
        for st in ['direct', 'const_lateral', 'second_guess']:
            res = R.run_batch(N, seed + 7, B_family=Bp['family'], A_name=st, A_kw=dict(p_th=0.5) if st != 'direct' else {}, B_params=Bp, env_kw=dict(T=8.0))
            sm = R.summarize(res, 0.25)
            rows[name]['baseline_' + st] = dict(success=sm['success'], attempts=sm['attempts'], precision=sm['precision'], value_by_c={c: R.summarize(res, c)['value'] for c in (0.1, 0.25, 0.5, 1.0)}, timeout=sm['timeout'])
    # unseen B structures
    for fam, Nn in [('fsm', N), ('mpc', N // 3)]:
        rows['unseen_' + fam] = {}
        rng = np.random.default_rng(seed + 99)
        Bp = BM.sample_B_params(Nn, rng, fam)
        for who, x in list(xs.items()) + [('default_param', default_x())]:
            res = evaluate(x, Bp, seed + 8)
            sm = R.summarize(res, 0.25)
            rows['unseen_' + fam][who] = dict(success=sm['success'], attempts=sm['attempts'], precision=sm['precision'], value_by_c={c: R.summarize(res, c)['value'] for c in (0.1, 0.25, 0.5, 1.0)})
        for st in ['direct', 'const_lateral', 'second_guess']:
            res = R.run_batch(Nn, seed + 8, B_family=fam, A_name=st, A_kw=dict(p_th=0.5) if st != 'direct' else {}, B_params=Bp, env_kw=dict(T=8.0))
            sm = R.summarize(res, 0.25)
            rows['unseen_' + fam]['baseline_' + st] = dict(success=sm['success'], attempts=sm['attempts'], precision=sm['precision'], value_by_c={c: R.summarize(res, c)['value'] for c in (0.1, 0.25, 0.5, 1.0)})
    return rows


def collect_strikes(x, fams, N, seed, p_th=0.05, extra_ctrl=None):
    X, Y, F = [], [], []
    for fam in fams:
        rng = np.random.default_rng(seed)
        Bp = BM.sample_B_params(N, rng, fam)
        Ap = vec_to_params(x, N); Ap['p_th'][:] = p_th
        ck = dict(log_features=True)
        res = R.run_batch(N, seed + 1, B_family=fam, A_params=Ap, B_params=Bp, env_kw=dict(T=8.0), A_ctrl_kw=ck)
        feat = res['feat']
        m = np.isfinite(feat[:, 0]) & (res['outcome'] > 0)
        X.append(feat[m]); Y.append(res['outcome'][m] == E.OUT_SUCCESS); F += [fam] * int(m.sum())
    return np.concatenate(X), np.concatenate(Y), np.array(F)


def run(quick=False):
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, roc_auc_score
    t0 = time.time()
    N = 300 if quick else 500
    iters = 5 if quick else 14
    pop = 8 if quick else 10
    out = {}
    jobs = [('region', (n, 3000 + i * 17, N, iters, pop)) for i, n in enumerate(REGIONS)]
    opt = {}
    with ProcessPoolExecutor(6) as ex:
        futs = [ex.submit(optimise_region, a) for _, a in jobs]
        fw = ex.submit(optimise_worst, (4100, 200 if quick else 260, 4 if quick else 9, 8))
        for f in futs:
            r = f.result(); opt[r['name']] = r
        rw = fw.result(); opt['worst_case'] = rw
    out['optimised'] = {k: dict(params=describe(np.array(v['x'])), best_value=v['best_value'], evals=v['evals'], secs=v['secs'], history=v['history']) for k, v in opt.items()}
    print('optimised', time.time() - t0, flush=True)
    out['test'] = test_all(opt, N=500 if quick else 1200)
    print('tested', time.time() - t0, flush=True)
    xw = np.array(opt['worst_case']['x'])
    # ---- distillation: strike-event dataset (loose p_th), tree
    X, Y, Fm = collect_strikes(xw, ['gain', 'pattern'], 1500 if quick else 5000, 6000)
    names = AM.FEAT_NAMES
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=80, class_weight='balanced', random_state=0).fit(X, Y)
    out['tree_text'] = export_text(tree, feature_names=names)
    out['tree_train_auc'] = float(roc_auc_score(Y, tree.predict_proba(X)[:, 1]))
    out['strike_dataset'] = dict(n=int(len(Y)), base_success=float(Y.mean()))
    # held-out structures
    Xh, Yh, Fh = collect_strikes(xw, ['fsm'], 1500 if quick else 4000, 6100)
    out['tree_heldout_fsm_auc'] = float(roc_auc_score(Yh, tree.predict_proba(Xh)[:, 1])) if Yh.std() > 0 else float('nan')
    # univariate importance (AUC of each single feature) -> which observations matter
    imp = {}
    for j, nme in enumerate(names):
        a = roc_auc_score(Y, X[:, j]) if np.std(X[:, j]) > 0 else 0.5
        imp[nme] = float(max(a, 1 - a))
    out['feature_univariate_auc'] = imp
    # permutation ablation with a forest (which observations matter jointly)
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(150, min_samples_leaf=20, random_state=0, n_jobs=8).fit(X, Y)
    base_auc = roc_auc_score(Yh, rf.predict_proba(Xh)[:, 1]) if Yh.std() > 0 else float('nan')
    perm = {}
    rng = np.random.default_rng(0)
    for j, nme in enumerate(names):
        Xp = Xh.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
        perm[nme] = float(base_auc - roc_auc_score(Yh, rf.predict_proba(Xp)[:, 1]))
    out['forest_heldout_auc'] = float(base_auc); out['permutation_importance_drop_auc'] = perm
    # rule: rounded thresholds from the best leaf, tested independently
    leaf = tree.apply(X); probs = {l: Y[leaf == l].mean() for l in np.unique(leaf)}; sizes = {l: int((leaf == l).sum()) for l in probs}
    out['tree_leaves'] = {int(l): dict(p_success=float(probs[l]), n=sizes[l]) for l in probs}
    # ---- independent test of the gate: tree-as-gate and a hand-rounded rule, on fresh draws and unseen structures
    leaf_p = {l: float(Y[leaf == l].mean()) for l in np.unique(leaf)}

    def gate_tree(cur):
        lv = tree.apply(cur)
        return np.array([leaf_p.get(int(l), 0.0) >= 0.25 for l in lv])

    # explicit, hand-rounded rule from the positive leaves (thresholds rounded to 5 units): independent of the tree object
    tr = tree.tree_
    def paths(node=0, conds=()):
        if tr.children_left[node] == -1:
            return [(node, conds)]
        f, thr = int(tr.feature[node]), float(tr.threshold[node])
        return paths(tr.children_left[node], conds + ((f, '<=', thr),)) + paths(tr.children_right[node], conds + ((f, '>', thr),))
    pos = [(nd, cs) for nd, cs in paths() if leaf_p.get(nd, 0.0) >= 0.25]
    def rnd(v):
        return float(np.round(v / 5.0) * 5.0) if abs(v) >= 10 else float(np.round(v, 1))
    rule_conds = [[(f, op, rnd(t)) for f, op, t in cs] for _, cs in pos]
    out['explicit_rule'] = [' AND '.join(f"{names[f]} {op} {t:g}" for f, op, t in cs) for cs in rule_conds]

    def gate_rule(cur):
        ok = np.zeros(len(cur), bool)
        for cs in rule_conds:
            m = np.ones(len(cur), bool)
            for f, op, t in cs:
                m &= (cur[:, f] <= t) if op == '<=' else (cur[:, f] > t)
            ok |= m
        return ok
    gate_rows = {}
    for fam, Nn in ([('gain', 2500), ('pattern', 2500), ('fsm', 2500), ('mpc', 800)] if not quick else [('gain', 1000), ('fsm', 1000)]):
        rng = np.random.default_rng(7000)
        Bp = BM.sample_B_params(Nn, rng, fam)
        Ap = vec_to_params(xw, Nn); Ap['p_th'][:] = 0.05
        base = R.run_batch(Nn, 7001, B_family=fam, A_params=Ap, B_params=Bp, env_kw=dict(T=8.0))
        gt = R.run_batch(Nn, 7001, B_family=fam, A_params=Ap, B_params=Bp, env_kw=dict(T=8.0), A_ctrl_kw=dict(gate=gate_tree))
        gr = R.run_batch(Nn, 7001, B_family=fam, A_params=Ap, B_params=Bp, env_kw=dict(T=8.0), A_ctrl_kw=dict(gate=gate_rule))
        # p_hat-threshold matched baseline: pick p_th to match attempt rate of gated run
        target = R.summarize(gt)['attempts']
        best = None
        for pth in (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9):
            Ap2 = vec_to_params(xw, Nn); Ap2['p_th'][:] = pth
            r2 = R.run_batch(Nn, 7001, B_family=fam, A_params=Ap2, B_params=Bp, env_kw=dict(T=8.0))
            a = R.summarize(r2)['attempts']
            if best is None or abs(a - target) < abs(best[1] - target):
                best = (pth, a, R.summarize(r2))
        gate_rows[fam] = dict(loose=R.summarize(base), tree_gate=R.summarize(gt), explicit_rule_gate=R.summarize(gr), phat_matched=dict(p_th=best[0], **best[2]))
    out['gate_tests'] = gate_rows
    # ---- ablations of observations on the optimised worst-case A
    abl = {}
    for fam in ['gain', 'pattern']:
        rng = np.random.default_rng(8000)
        Nn = 800 if quick else 2000
        Bp = BM.sample_B_params(Nn, rng, fam)
        Ap = vec_to_params(xw, Nn)
        variants = {'full': {}, 'no_velocity_extrapolation': dict(ablate_vel=True), 'no_yaw_rate_extrapolation': dict(yaw_extrap=0.0), 'delay_x2': dict(tau=0.4),
                    'delay_zero': dict(tau=0.0), 'aim_noise_x4': dict(aim_sigma_deg=2.0)}
        abl[fam] = {}
        for vn, ck in variants.items():
            res = R.run_batch(Nn, 8001, B_family=fam, A_params=Ap, B_params=Bp, env_kw=dict(T=8.0), A_ctrl_kw=ck)
            sm = R.summarize(res, 0.25); abl[fam][vn] = dict(success=sm['success'], value=sm['value'], attempts=sm['attempts'])
        for pn, val in [('no_commit_rule(th_commit=inf)', dict(th_commit=1e9)), ('no_feints(n=0)', dict(n_feint=0)), ('no_phat_gate(p_th=0)', dict(p_th=0.0))]:
            Ap2 = vec_to_params(xw, Nn); Ap2.update({k: np.full(Nn, v) for k, v in val.items()})
            res = R.run_batch(Nn, 8001, B_family=fam, A_params=Ap2, B_params=Bp, env_kw=dict(T=8.0))
            sm = R.summarize(res, 0.25); abl[fam][pn] = dict(success=sm['success'], value=sm['value'], attempts=sm['attempts'])
    out['ablations'] = abl
    # ---- clustering of successful strike situations -> named maneuvers
    Xs = X[Y]
    Z = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-9)
    sil = {}
    for k in (2, 3, 4, 5):
        km = KMeans(k, n_init=5, random_state=0).fit(Z)
        sil[k] = float(silhouette_score(Z, km.labels_))
    kbest = max(sil, key=sil.get)
    km = KMeans(kbest, n_init=10, random_state=0).fit(Z)
    cents = {int(c): {n: float(v) for n, v in zip(names, Xs[km.labels_ == c].mean(0))} | dict(n=int((km.labels_ == c).sum())) for c in range(kbest)}
    out['strike_situation_clusters'] = dict(silhouette_by_k=sil, k=kbest, centroids=cents)
    # ---- best-response map in B space (is the best response categorical or continuous?)
    rng = np.random.default_rng(9000)
    Nn = 3000 if quick else 9000
    Bp = BM.sample_B_params(Nn, rng, 'gain')
    menu = {'direct': dict(A_name='direct'), 'const_lateral': dict(A_name='const_lateral', A_kw=dict(p_th=0.5)), 'alt_feint': dict(A_name='alt_feint', A_kw=dict(p_th=0.5)),
            'second_guess': dict(A_name='second_guess', A_kw=dict(p_th=0.5)), 'optimised': dict(A_params=vec_to_params(xw, Nn))}
    succ = {}
    for nm, kw in menu.items():
        res = R.run_batch(Nn, 9001, B_family='gain', B_params=Bp, env_kw=dict(T=8.0), **kw)
        succ[nm] = (res['outcome'] == E.OUT_SUCCESS).astype(float)
    lag = Bp['tau'] - Bp['H']; dz = Bp['dz']
    qa = np.quantile(lag, np.linspace(0, 1, 5)); qb = np.quantile(dz, np.linspace(0, 1, 4))
    grid = {}
    best_map = np.zeros((4, 3), int)
    for i in range(4):
        for j in range(3):
            m = (lag >= qa[i]) & (lag <= qa[i + 1]) & (dz >= qb[j]) & (dz <= qb[j + 1])
            vals = {nm: float(succ[nm][m].mean()) for nm in menu}
            grid[f'lagnet_q{i}|dz_q{j}'] = dict(vals=vals, n=int(m.sum()))
            best_map[i, j] = int(np.argmax(list(vals.values())))
    out['best_response_map'] = dict(menu=list(menu), grid=grid, best_index=best_map.tolist(), lag_edges=qa.tolist(), dz_edges=qb.tolist())
    R.save_json(out, 'p4_results.json', SUB)
    # figure
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    for n, o in out['optimised'].items():
        axs[0].plot(o['history'], label=n)
    axs[0].set_xlabel('CMA generation'); axs[0].set_ylabel(f'best value (c={C_FAIL})'); axs[0].legend(fontsize=7); axs[0].set_title('CMA-ES progress (train draws)')
    regs = list(REGIONS) + ['unseen_fsm', 'unseen_mpc']
    whos = ['default_param', 'worst_case', 'baseline_direct', 'baseline_const_lateral', 'baseline_second_guess']
    for k, w in enumerate(whos):
        axs[1].bar(np.arange(len(regs)) + (k - 2) * 0.16, [out['test'][r][w]['value_by_c']['0.25' if '0.25' in out['test'][r][w]['value_by_c'] else 0.25] if False else out['test'][r][w]['value_by_c'].get(0.25, out['test'][r][w]['value_by_c'].get('0.25')) for r in regs], 0.16, label=w)
    axs[1].set_xticks(range(len(regs))); axs[1].set_xticklabels(regs, rotation=30, fontsize=7); axs[1].set_ylabel('value (c=0.25), held-out'); axs[1].legend(fontsize=6); axs[1].axhline(0, color='k', lw=.5)
    im = axs[2].imshow(best_map, cmap='tab10', vmin=0, vmax=9)
    for i in range(4):
        for j in range(3):
            axs[2].text(j, i, list(menu)[best_map[i, j]], ha='center', va='center', fontsize=7)
    axs[2].set_xlabel('B dead zone tertile'); axs[2].set_ylabel('B effective lag (τ−H) quartile'); axs[2].set_title('best A response by B region')
    plt.tight_layout(); plt.savefig(R.figpath(SUB, 'p4_discovery.png'), dpi=80); plt.close()
    out['secs'] = time.time() - t0
    return out


if __name__ == '__main__':
    r = run(quick=True)
    print(json.dumps({k: v for k, v in r.items() if k in ('optimised',)}, indent=1, default=float)[:3000])
    print(r['tree_text'])
