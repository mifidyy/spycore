"""Phase C: learned opponent policy pi_B(key combo, yaw change | what B can know) from demo/data/opp/*.npz.
Models: HistGradientBoosting classifiers for (a) 9-way key combo, (b) binned yaw change. Generic (non-POV spies), POV (you), per-player (reference player, ...).
Held-out by demo (15 %) and held-out by player (train without the reference player, test on him).
usage: python -m demo.opp_model [--n-train 1200000] -> demo/data/opp_models/*.pkl, findings/DEMO/C_opp_model.json"""
from spycore.paths import REFERENCE_PLAYER
import argparse, glob, json, os, pickle, time, zlib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from demo.opp_dataset import FEATURES
from spycore.paths import DATA, FINDINGS

SHARDS = os.path.join(DATA, 'opp')
MODELS = os.path.join(DATA, 'opp_models')
DY_EDGES = np.array([-180, -60, -30, -16, -8, -4, -2, -0.5, 0.5, 2, 4, 8, 16, 30, 60, 180], float)
DY_CENT = 0.5 * (DY_EDGES[:-1] + DY_EDGES[1:])


def is_test(stem, frac=0.15):
    return (zlib.crc32(stem.encode()) % 100) < frac * 100


def load(spy_only=True):
    X, key, dy, meta, actor, test, dem = [], [], [], [], [], [], []
    stems = []
    for f in sorted(glob.glob(os.path.join(SHARDS, '*.npz'))):
        stem = os.path.basename(f)[:-4]
        z = np.load(f)
        m = z['X'][:, FEATURES.index('cls')] == 8 if spy_only else np.ones(len(z['X']), bool)
        X.append(z['X'][m]); key.append(z['key'][m]); dy.append(z['dyaw'][m]); meta.append(z['meta'][m]); actor.append(z['actor'][m]); test.append(np.full(m.sum(), is_test(stem)))
        dem.append(np.full(m.sum(), len(stems))); stems.append(stem)
    return np.concatenate(X), np.concatenate(key), np.concatenate(dy), np.concatenate(meta), np.concatenate(actor), np.concatenate(test), np.concatenate(dem), stems


def dy_bin(dy):
    return np.clip(np.digitize(dy, DY_EDGES) - 1, 0, len(DY_CENT) - 1)


def fit(X, y, n_iter=120, seed=0, leaf=63):
    m = HistGradientBoostingClassifier(max_iter=n_iter, learning_rate=0.1, max_leaf_nodes=leaf, min_samples_leaf=100, l2_regularization=1.0, random_state=seed)
    m.fit(X, y)
    return m


def evaluate(models, X, key, dy, mg):
    out = {}
    kp = models['key'].predict_proba(X)
    ycl = models['key'].classes_
    full = np.zeros((len(X), 9)); full[:, ycl] = kp
    acc = float((full.argmax(1) == key).mean())
    ll = float(log_loss(key, np.clip(full, 1e-6, 1), labels=list(range(9))))
    last = (np.where(X[:, FEATURES.index('kf1')] == 0, 0, np.where(X[:, FEATURES.index('kf1')] > 0, 1, 2)) * 3 +
            np.where(X[:, FEATURES.index('ks1')] == 0, 0, np.where(X[:, FEATURES.index('ks1')] < 0, 1, 2)))
    prior = np.bincount(key, minlength=9) / len(key)
    out['key'] = dict(acc=acc, logloss=ll, acc_repeat_last=float((last == key).mean()), acc_majority=float((key == prior.argmax()).mean()), logloss_prior=float(-np.log(prior[key] + 1e-9).mean()),
                      acc_confident=float((full.argmax(1)[mg > 3] == key[mg > 3]).mean()), acc_repeat_last_confident=float((last[mg > 3] == key[mg > 3]).mean()), n=int(len(X)))
    db = dy_bin(dy)
    dp = models['dy'].predict_proba(X); dcl = models['dy'].classes_
    dfull = np.zeros((len(X), len(DY_CENT))); dfull[:, dcl] = dp
    med = DY_CENT[np.argmax(np.cumsum(dfull, 1) >= 0.5, 1)]
    dprior = np.bincount(db, minlength=len(DY_CENT)) / len(db)
    out['dyaw'] = dict(logloss=float(log_loss(db, np.clip(dfull, 1e-6, 1), labels=list(range(len(DY_CENT))))), logloss_prior=float(-np.log(dprior[db] + 1e-9).mean()),
                       mae_model_median=float(np.abs(med - dy).mean()), mae_zero=float(np.abs(dy).mean()), mae_repeat_last=float(np.abs(X[:, FEATURES.index('dyaw1')] - dy).mean()))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n-train', type=int, default=1200000); ap.add_argument('--iters', type=int, default=120); ap.add_argument('--only', default=''); ap.add_argument('--suffix', default=''); ap.add_argument('--leaf', type=int, default=63); a = ap.parse_args()
    os.makedirs(MODELS, exist_ok=True)
    t0 = time.time()
    X, key, dy, meta, actor, test, dem, stems = load()
    test2 = np.array([(zlib.crc32((st + 'p').encode()) % 100) < 30 for st in stems])[dem]       # per-player split (30 % of that player's demos)
    pov = meta[:, 4] == 1; aw = np.array([REFERENCE_PLAYER in str(n).lower() for n in actor])
    mg = meta[:, 6]
    print('loaded', len(X), 'spy samples; pov', pov.sum(), 'aw', aw.sum(), 'test frac', test.mean().round(3), round(time.time() - t0), 's', flush=True)
    rng = np.random.default_rng(0)
    res = json.load(open(os.path.join(FINDINGS, 'DEMO/C_opp_model.json'))) if (a.only and os.path.exists(os.path.join(FINDINGS, 'DEMO/C_opp_model.json'))) else {}

    def run(name, train_mask, test_mask, n_train):
        tr = np.flatnonzero(train_mask)
        if len(tr) > n_train:
            tr = rng.choice(tr, n_train, replace=False)
        te = np.flatnonzero(test_mask)
        if len(te) > 400000:
            te = rng.choice(te, 400000, replace=False)
        t1 = time.time()
        models = dict(key=fit(X[tr], key[tr].astype(int), a.iters, leaf=a.leaf), dy=fit(X[tr], dy_bin(dy[tr]), a.iters, leaf=a.leaf))
        r = evaluate(models, X[te], key[te].astype(int), dy[te], mg[te]); r['n_train'] = int(len(tr)); r['seconds'] = round(time.time() - t1)
        name = name + a.suffix
        res[name] = r
        pickle.dump(dict(models=models, features=FEATURES, dy_cent=DY_CENT), open(os.path.join(MODELS, name + '.pkl'), 'wb'))
        json.dump(res, open(os.path.join(FINDINGS, 'DEMO/C_opp_model.json'), 'w'), indent=1)
        print(name, json.dumps(r), flush=True)

    # generic opponent: all non-POV spies, held-out demos
    only = set(a.only.split(',')) if a.only else None
    if not only or 'generic' in only:
        run('generic', (~test) & (~pov), test & (~pov), a.n_train)
    # held-out player: train without the reference player, test on the reference player (all demos)
    if not only or 'generic_no_aw' in only:
        run('generic_no_aw', (~test) & (~pov) & (~aw), aw & (~pov), a.n_train)
    # the reference player specific (his own training demos) -> his held-out demos
    if not only or 'ref' in only:
        run('ref', (~test2) & aw, test2 & aw, 400000)
    # you
    if not only or 'pov' in only:
        run('pov', (~test) & pov, test & pov, a.n_train)
    print('done', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
