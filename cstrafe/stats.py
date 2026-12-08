"""Small statistics helpers: demo-cluster bootstrap CIs (fights inside a demo are not independent), range-stratified differences."""
import numpy as np, pandas as pd

RB = [0, 40, 55, 70, 85, 101]


def rate_ci(df, mask, y='stab', B=400, seed=0):
    """(rate, lo, hi, n) of binary column y over rows in mask, bootstrap over demos"""
    d = df[mask]
    n = len(d)
    if n == 0:
        return (np.nan, np.nan, np.nan, 0)
    g = d.groupby('stem')[y].agg(['sum', 'count'])
    return _boot_rate(g['sum'].values, g['count'].values, B, seed) + (n,)


def _boot_rate(s, c, B, seed):
    rng = np.random.default_rng(seed)
    k = len(s)
    p = s.sum() / c.sum()
    if k < 3:
        return (p, np.nan, np.nan)
    idx = rng.integers(0, k, (B, k))
    r = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
    return (p, float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)))


def diff_ci(df, m1, m0, y='stab', B=400, seed=0, strat='rb'):
    """range-stratified difference in rate (group1 - group0): weights = group1 counts per stratum. Returns (diff, lo, hi, n1, n0, raw_diff)."""
    d = df[m1 | m0].copy()
    d['_g'] = m1[d.index].astype(int)
    stems = d['stem'].unique()
    by = {s: g for s, g in d.groupby('stem')}

    def est(sample):
        x = pd.concat(sample) if len(sample) else d
        t = x.groupby([strat, '_g'], observed=True)[y].agg(['sum', 'count']).unstack('_g', fill_value=0)
        try:
            s1, c1, s0, c0 = t[('sum', 1)], t[('count', 1)], t[('sum', 0)], t[('count', 0)]
        except KeyError:
            return np.nan
        ok = (c1 > 0) & (c0 > 0)
        if not ok.any():
            return np.nan
        w = c1[ok] / c1[ok].sum()
        return float(((s1[ok] / c1[ok] - s0[ok] / c0[ok]) * w).sum())
    point = est([d])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        pick = rng.choice(stems, len(stems))
        bs.append(est([by[s] for s in pick]))
    bs = np.array([b for b in bs if np.isfinite(b)])
    raw = d.loc[d._g == 1, y].mean() - d.loc[d._g == 0, y].mean()
    if len(bs) < 20:
        return (point, np.nan, np.nan, int(m1.sum()), int(m0.sum()), float(raw))
    return (point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(m1.sum()), int(m0.sum()), float(raw))
