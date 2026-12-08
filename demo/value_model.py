"""Phase D: learned two-sided fight value from demo/data/value/*.npz.
V_true(s) (coach view, true state) and V_obs(s) (A's view: B seen 0.3 s late):  P(A stabs B within 1 s), P(B stabs A within 1 s), V = difference.
Q(s,a): same models with A's own next key (9 combos) as extra input -> advice = argmax_a [P(A stabs) - P(B stabs)], reported with its observational caveat.
Held-out by demo (and you-vs-the reference player subset).  usage: python -m demo.value_model"""
from spycore.paths import REFERENCE_PLAYER
import glob, json, os, pickle, zlib
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from demo.value_dataset import NAMES
from demo.predict_eval import auc
from spycore.paths import DATA, FINDINGS

SH = os.path.join(DATA, 'value')
MODELS = os.path.join(DATA, 'value_models.pkl')


def is_test(stem, frac=0.15):
    return (zlib.crc32(stem.encode()) % 100) < frac * 100


def load():
    out = {k: [] for k in ['XT', 'XO', 'y', 'meta', 'name', 'act', 'test']}
    for f in sorted(glob.glob(os.path.join(SH, '*.npz'))):
        z = np.load(f); st = os.path.basename(f)[:-4]
        for k in ['XT', 'XO', 'y', 'meta', 'name', 'act']:
            out[k].append(z[k])
        out['test'].append(np.full(len(z['XT']), is_test(st)))
    return {k: np.concatenate(v) for k, v in out.items()}


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def fit(X, y, it=150):
    m = HistGradientBoostingClassifier(max_iter=it, learning_rate=0.08, max_leaf_nodes=48, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
    return m.fit(X, y)


def main():
    D = load()
    n = len(D['XT']); rng = np.random.default_rng(0)
    te = D['test']; tr = ~te
    y = D['y']
    pov_a = D['meta'][:, 0] == 1
    print('samples', n, 'test', te.mean().round(3), 'A stabs %.4f  B stabs %.4f' % (y[:, 0].mean(), y[:, 1].mean()), flush=True)
    res = {}
    tri = np.flatnonzero(tr)
    if len(tri) > 1500000:
        tri = rng.choice(tri, 1500000, replace=False)
    models = {}
    for feat in ('XT', 'XO'):
        X = D[feat]
        for tgt, name in ((0, 'A_stabs'), (1, 'B_stabs'), (4, 'A_dies'), (5, 'B_dies')):
            m = fit(X[tri], y[tri, tgt]); models[(feat, name)] = m
            p = m.predict_proba(X[te])[:, 1]; yy = y[te, tgt]
            base_rate = y[tri, tgt].mean()
            # baselines: range only logistic ; hand rule (margin>0 & range<=90)
            lr = LogisticRegression(max_iter=300).fit(np.c_[X[tri, 0], X[tri, 0] ** 2, X[tri, 4]], y[tri, tgt])
            pl = lr.predict_proba(np.c_[X[te, 0], X[te, 0] ** 2, X[te, 4]])[:, 1]
            rule = ((X[te, 4] > 0) & (X[te, 0] <= 90)).astype(float) if tgt in (0, 4) else ((X[te, 5] > 0) & (X[te, 0] <= 90)).astype(float)
            res[f'{feat}:{name}'] = dict(n_test=int(te.sum()), base_rate=round(float(yy.mean()), 4), auc=round(auc(p, yy), 4), brier=round(brier(p, yy), 5), brier_const=round(brier(np.full_like(p, base_rate), yy), 5),
                                         auc_range_margin_logit=round(auc(pl, yy), 4), auc_hand_rule=round(auc(rule + 1e-6 * X[te, 0] * -1, yy), 4))
            cal = pd.DataFrame(dict(p=p, y=yy)).assign(b=lambda d: pd.qcut(d.p, 8, duplicates='drop')).groupby('b', observed=True).agg(pred=('p', 'mean'), real=('y', 'mean'))
            res[f'{feat}:{name}']['calibration_deciles'] = [[round(a, 4), round(b, 4)] for a, b in zip(cal.pred, cal.real)]
            print(feat, name, json.dumps({k: v for k, v in res[f'{feat}:{name}'].items() if k != 'calibration_deciles'}), flush=True)
    # advantage V and realised net outcome
    for feat in ('XT', 'XO'):
        v = models[(feat, 'A_stabs')].predict_proba(D[feat][te])[:, 1] - models[(feat, 'B_stabs')].predict_proba(D[feat][te])[:, 1]
        net = y[te, 0].astype(float) - y[te, 1]
        res[f'{feat}:V'] = dict(corr_with_net_outcome=round(float(np.corrcoef(v, net)[0, 1]), 4), sign_agreement_when_decided=round(float(np.mean(np.sign(v[net != 0]) == np.sign(net[net != 0]))), 4), n_decided=int((net != 0).sum()))
    # you vs the reference player subset (is the model equally good on the strongest opponent?)
    aw = np.array([REFERENCE_PLAYER in str(x).lower() for x in D['name']]) & te & pov_a
    if aw.sum() > 200:
        for name, tgt in (('A_stabs', 0), ('B_stabs', 1)):
            m = models[('XT', name)]; p = m.predict_proba(D['XT'][aw])[:, 1]
            res[f'XT:{name}:you_vs_ref'] = dict(n=int(aw.sum()), real_rate=round(float(y[aw, tgt].mean()), 4), pred_mean=round(float(p.mean()), 4), auc=round(auc(p, y[aw, tgt]), 4))
    # ---------- Q(s,a): A's own next key as extra input (observed features) ----------
    act = D['act']; okA = np.isfinite(act[:, :2]).all(1)
    ka = np.where(okA, (np.where(act[:, 0] == 0, 0, np.where(act[:, 0] > 0, 1, 2)) * 3 + np.where(act[:, 1] == 0, 0, np.where(act[:, 1] < 0, 1, 2))), -1)
    XQ = np.c_[D['XO'], ka]
    mq = {}
    trq = tri[okA[tri]]
    for tgt, name in ((0, 'A_stabs'), (1, 'B_stabs')):
        mq[name] = fit(XQ[trq], y[trq, tgt], 120)
    ted = np.flatnonzero(te & okA)
    ted = rng.choice(ted, min(len(ted), 60000), replace=False)
    def qvals(idx):
        Q = np.zeros((len(idx), 9))
        for a in range(9):
            Xa = XQ[idx].copy(); Xa[:, -1] = a
            Q[:, a] = mq['A_stabs'].predict_proba(Xa)[:, 1] - mq['B_stabs'].predict_proba(Xa)[:, 1]
        return Q
    Q = qvals(ted)
    best = Q.argmax(1); actual = ka[ted]
    net = y[ted, 0].astype(float) - y[ted, 1]
    agree = best == actual
    res['Q'] = dict(n=int(len(ted)), frac_actual_equals_argmax=round(float(agree.mean()), 4), realised_net_when_agree=round(float(net[agree].mean()), 4), realised_net_when_disagree=round(float(net[~agree].mean()), 4),
                    model_value_actual=round(float(Q[np.arange(len(ted)), actual].mean()), 4), model_value_argmax=round(float(Q.max(1).mean()), 4),
                    note='OBSERVATIONAL: argmax-Q gains are model-estimated, not interventional; use the replay engine for causal checks')
    # which key does Q prefer, by situation (range band x A exposed?)
    nm = ['none', 'L', 'R', 'W', 'W+L', 'W+R', 'S', 'S+L', 'S+R']
    cts = pd.crosstab(pd.cut(D['XO'][ted, 0], [0, 60, 90, 130, 200, 400]), [pd.Series(np.array(nm)[best], index=range(len(best))).values], normalize='index').round(3)
    res['Q']['preferred_key_share_by_range'] = {str(k): v.to_dict() for k, v in cts.iterrows()}
    pickle.dump(dict(models=models, mq=mq, names=NAMES), open(MODELS, 'wb'))
    json.dump(res, open(os.path.join(FINDINGS, 'DEMO/D_value_model.json'), 'w'), indent=1)
    print('done')


if __name__ == '__main__':
    main()
