"""Prediction test on real data. Among the POV spy's real knife hits, can the model's *predict-the-state-at-resolution* recipe (with realistic observation delays)
tell backstab from non-backstab, and do the playbook's lead terms (R4: lead position by reaction time, facing by ping+interp+reaction) help?
Variants: obs-as-seen / position lead / facing lead / both, plus an oracle (true state at the instant) and a range-only baseline."""
import numpy as np, pandas as pd, json, os
from demo.encounters import all_encounters
from demo.loader import TICK
from sim import core
from sim.amodels import _fast_phi
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from spycore.paths import DATA, FINDINGS

LERP = 0.1


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def auc(score, y):
    y = np.asarray(y).astype(bool); s = np.asarray(score, float)
    if y.all() or (~y).all():
        return float('nan')
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def predict_at(e, i, tau_A, pos_lead, yaw_lead, rewind_ticks=None, yaw_extrap=1.0):
    """Model score at decision index i. Observation of B is delayed by tau_A + L_in + lerp (+ nothing else); lead terms optional."""
    ping = e['pingA'][i] / 1000.0
    Lin, Lout = ping / 2, ping / 2
    d_obs = int(round((tau_A + Lin + LERP) / TICK))
    j = max(i - d_obs, 5)
    pb = e['pB'][j, :2]
    v = (e['pB'][j, :2] - e['pB'][j - 4, :2]) / (4 * TICK)
    yb = e['yB'][j]
    w = wrap(e['yB'][j] - e['yB'][j - 4]) / (4 * TICK)
    p_used = pb + (v * tau_A if pos_lead else 0.0)
    hz = tau_A + Lin + LERP + Lout                       # facing the server will use is ahead of what A saw by about this much
    yb_pred = yb + (yaw_extrap * w * hz if yaw_lead else 0.0)
    pa, ya = e['pA'][i, :2], e['yA'][i]
    c1, c2, c3, dots = core.angle_checks(pa[None], np.array([ya]), p_used[None], np.array([yb_pred]))
    rel = pa - p_used
    beta = abs(wrap(np.arctan2(rel[1], rel[0]) - yb_pred))
    margin_deg = np.degrees(beta) - 90.0
    return margin_deg, bool(c1[0] and c2[0] and c3[0]), float(np.hypot(*(p_used - pa)))


def oracle_at(e, i, rewind_ticks):
    """true server-state at the instant, with the code's lag-comp: victim position rewound, facing current"""
    pb = e['pB'][max(i - rewind_ticks, 0), :2]
    pa, ya, yb = e['pA'][i, :2], e['yA'][i], e['yB'][i]
    c1, c2, c3, dots = core.angle_checks(pa[None], np.array([ya]), pb[None], np.array([yb]))
    rel = pa - pb
    beta = abs(wrap(np.arctan2(rel[1], rel[0]) - yb))
    return np.degrees(beta) - 90.0, bool(c1[0] and c2[0] and c3[0])


def run():
    enc = all_encounters()
    rows = []
    for e in enc:
        base = int(np.where(e['ticks'] == e['tick'])[0][0]) if (e['ticks'] == e['tick']).any() else None
        for (th, stab) in e['pov_hits']:
            k = int(th - e['ticks'][0])
            if k < 40 or k >= len(e['ticks']):
                continue
            ping_ticks = int(round(e['pingA'][k] / 1000.0 / TICK))
            i = k - (ping_ticks + 1)                              # approximate press time (command leaves ~RTT before the hit event arrives)
            if i < 30:
                continue
            rew = int(round((e['pingA'][k] / 1000.0 + LERP) / TICK))
            rec = dict(demo=e['demo'], victim=e['victim_name'], stab=stab, ping=e['pingA'][k], dz=float(e['pB'][k, 2] - e['pA'][k, 2]))
            rec['oracle_margin'], rec['oracle_pass'] = oracle_at(e, i, rew)
            for tau in (0.12, 0.2, 0.3):
                for name, (pl, yl) in dict(seen=(False, False), pos=(True, False), yaw=(False, True), both=(True, True)).items():
                    m, ps, rg = predict_at(e, i, tau, pl, yl)
                    rec[f'm_{name}_{tau}'] = m; rec[f'pass_{name}_{tau}'] = int(ps)
                    if name == 'seen' and tau == 0.2:
                        rec['range_seen'] = rg
            rows.append(rec)
    df = pd.DataFrame(rows)
    df = df[df.range_seen < 150]
    df.to_csv(os.path.join(DATA, 'predict_eval.csv'), index=False)
    y = df.stab.to_numpy()
    out = dict(n=int(len(df)), stab_rate=float(y.mean()), demos=int(df.demo.nunique()))
    out['auc_oracle_margin'] = auc(df.oracle_margin, y); out['acc_oracle_pass'] = float(((df.oracle_pass == 1) == (y == 1)).mean())
    out['auc_range_only(smaller=stab)'] = auc(-df.range_seen, y)
    for tau in (0.12, 0.2, 0.3):
        for name in ('seen', 'pos', 'yaw', 'both'):
            out[f'auc_margin_{name}_tau{tau}'] = auc(df[f'm_{name}_{tau}'], y)
            out[f'acc_pass_{name}_tau{tau}'] = float(((df[f'pass_{name}_{tau}'] == 1) == (y == 1)).mean())
    # calibration of a logistic mapping margin->P(stab) is NOT fitted: report empirical stab rate per margin bin for the best variant
    bins = [-90, -30, -10, 0, 10, 20, 40, 90]
    for name in ('seen', 'both'):
        cut = pd.cut(df[f'm_{name}_0.2'], bins)
        out[f'stab_rate_by_margin_bin_{name}'] = {str(k): [int(v['n']), float(v['r'])] for k, v in df.groupby(cut, observed=True).stab.agg(n='count', r='mean').iterrows()}
    json.dump(out, open(os.path.join(FINDINGS, 'DEMO/m6_predict_eval.json'), 'w'), indent=1)
    return df, out


if __name__ == '__main__':
    df, out = run()
    for k, v in out.items():
        if not isinstance(v, dict):
            print(k, round(v, 3) if isinstance(v, float) else v)
        else:
            print(k, v)
