"""Trust gate for the replay engine: for every real POV press (hits AND misses; spy victims within 130 u) replay the real encounter (A real, B = learned policy from d_obs earlier)
and compare the engine's P(hit), P(stab) with what really happened. Reports AUC / Brier / calibration for: oracle (true state), stale observer, learned rollouts.
usage: python -m demo.engine_gate [--mc 32] [--policy generic] [--limit 12000] [--tau 0.2]"""
import argparse, json, os, zlib
import numpy as np, pandas as pd
from demo.fulldata import FullDemo, TICK
from demo.decode_keys import BLOCK, CLASS_SPEED
from demo.opp_eval import keys_for, wrap, LERP
from demo.opp_model import is_test
from demo.opp_rollout import Policy
from demo.predict_eval import auc
from demo.replay_engine import simulate, resolve_press
from spycore.paths import DATA, FINDINGS
from sim import core


def build(stem, presses, tau, nbt):
    d = FullDemo(stem)
    t_lo = int(d.p['tick'].min()) + 8; t_hi = int(d.p['tick'].max()) - 8
    A = d.exact_track(d.pov_ent, t_lo, t_hi, BLOCK)
    kfA, ksA = keys_for(A, 320.0)
    cache = {}; out = []
    for _, r in presses.iterrows():
        e = int(r.ent_b)
        if e not in cache:
            B = d.exact_track(e, t_lo, t_hi, BLOCK)
            cl = np.nanmedian(B['cls']) if np.isfinite(B['cls']).any() else 0
            kf, ks = keys_for(B, CLASS_SPEED.get(int(cl), 320.0)) if cl == 8 else (None, None)
            cache[e] = (B, kf, ks, cl)
        B, kf, ks, cl = cache[e]
        if cl != 8 or kf is None:
            continue
        gi = int(np.searchsorted(A['tick'], r.tick))
        if gi >= len(A['tick']):
            continue
        ping = A['ping'][min(gi, len(A['ping']) - 1)]
        ping = 40.0 if not np.isfinite(ping) else ping
        t_exec = r.tick + int(round(ping / 30.0)) + 1
        tf = (t_exec - t_lo) / BLOCK; g = int(np.floor(tf))
        nb = max(2, int(round((tau + ping / 2000.0 + LERP) / (BLOCK * TICK)))); g0 = g - nb
        if g0 < 6 or g + 3 >= len(B['x']) or g0 + nbt + 2 >= len(A['x']):
            continue
        if not (np.isfinite(B['x'][g0 - 5:g + 3]).all() and np.isfinite(A['x'][g0 - 5:g0 + nbt + 1]).all() and np.isfinite(kf[g0 - 3:g0]).all() and np.isfinite(ks[g0 - 5:g0]).all()):
            continue
        hb = np.arange(g0 - 5, g0 + 1); ab = np.arange(g0 - 5, g0 + nbt + 1)
        out.append(dict(demo=stem, test=is_test(stem), tick=int(r.tick), vic=r.name_b, hit=int(r.hit), stab=int(r.stab), range=float(r['range']), ping=float(ping), nb=nb, g0=g0, g=g, tf=tf,
                        Bh_x=B['x'][hb], Bh_y=B['y'][hb], Bh_yaw=B['yaw'][hb], Bh_kf=np.r_[kf[g0 - 5:g0], 0.0], Bh_ks=np.r_[ks[g0 - 5:g0], 0.0], Bz=B['z'][g0], M_B=CLASS_SPEED[8], cls_B=8.0, ping_B=B['ping'][g0],
                        v0_B=np.array([B['x'][g0] - B['x'][g0 - 1], B['y'][g0] - B['y'][g0 - 1]]) / (BLOCK * TICK),
                        A_x=A['x'][ab], A_y=A['y'][ab], A_yaw=A['yaw'][ab], Az=A['z'][g0], M_A=320.0, cls_A=8.0, ping_A=ping,
                        Ah_kf=np.r_[np.nan_to_num(kfA[g0 - 5:g0]), 0.0], Ah_ks=np.r_[np.nan_to_num(ksA[g0 - 5:g0]), 0.0], v0_A=np.array([A['x'][g0] - A['x'][g0 - 1], A['y'][g0] - A['y'][g0 - 1]]) / (BLOCK * TICK),
                        press_tick=(tf - g0) * BLOCK, rew_ticks=(ping / 1000.0 + LERP) / TICK,
                        B_stale=(B['x'][g0], B['y'][g0], B['yaw'][g0]), B_true=(B['x'][g - 6:g + 3], B['y'][g - 6:g + 3], B['yaw'][g - 6:g + 3]),
                        B_vel0=np.array([B['x'][g0] - B['x'][g0 - 2], B['y'][g0] - B['y'][g0 - 2]]) / (2 * BLOCK * TICK),
                        A_at=(np.interp(tf - (g0 - 5), np.arange(len(ab)), A['x'][ab]), np.interp(tf - (g0 - 5), np.arange(len(ab)), A['y'][ab]),
                              np.degrees(np.interp(tf - (g0 - 5), np.arange(len(ab)), np.unwrap(np.radians(A['yaw'][ab])))) % 360)))
    return out


def stack(recs):
    S = {}
    for k in ['Bh_x', 'Bh_y', 'Bh_yaw', 'Bh_kf', 'Bh_ks', 'Bz', 'M_B', 'cls_B', 'ping_B', 'v0_B', 'A_x', 'A_y', 'A_yaw', 'Az', 'M_A', 'cls_A', 'ping_A']:
        S[k] = np.stack([r[k] for r in recs])
    for k in ['Ah_kf', 'Ah_ks', 'v0_A']:
        S[k] = np.stack([r[k] for r in recs])
    S['press_tick'] = np.array([r['press_tick'] for r in recs]); S['rew_ticks'] = np.array([r['rew_ticks'] for r in recs])
    return S


def rule_on_state(pa, ya_deg, pb, yb_deg):
    walls = np.full((len(pa), 1, 4), 1e9); walls[..., 2:4] = 1e9 + 1
    ya = np.radians(ya_deg); yb = np.radians(yb_deg)
    hit = core.hit_check(pa, ya, pb, walls)
    c1, c2, c3, _ = core.angle_checks(pa, ya, pb, yb)
    rel = pa - pb
    margin = np.abs((np.degrees(np.arctan2(rel[:, 1], rel[:, 0]) - yb) + 180) % 360 - 180) - 90
    return hit.astype(float), (hit & c1 & c2 & c3).astype(float), margin


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--mc', type=int, default=32); ap.add_argument('--policy', default='generic'); ap.add_argument('--limit', type=int, default=12000)
    ap.add_argument('--tau', type=float, default=0.2); ap.add_argument('--chunk', type=int, default=2500); ap.add_argument('--tag', default=''); ap.add_argument('--yaw-jit', type=float, default=0.3); ap.add_argument('--temp', type=float, default=1.0); a = ap.parse_args()
    pr = pd.read_csv(os.path.join(DATA, 'press_features.csv.gz'))
    pr = pr[(pr.cls_b == 8) & (pr['range'] <= 130)]
    nbt = 9
    import pickle
    cache_f = os.path.join(DATA, f'engine_gate_recs_{a.limit}_{a.tau}.pkl')
    if os.path.exists(cache_f):
        recs = pickle.load(open(cache_f, 'rb'))
    else:
        recs = []
        for stem, g in pr.groupby('demo'):
            recs += build(stem, g, a.tau, nbt)
            if len(recs) >= a.limit:
                break
        pickle.dump(recs, open(cache_f, 'wb'))
    print('presses with complete histories', len(recs), 'held-out', sum(r['test'] for r in recs), flush=True)
    pol = Policy(a.policy, a.yaw_jit, a.temp); rng = np.random.default_rng(0)
    G = len(recs)
    P_hit = np.zeros(G); P_stab = np.zeros(G); M_mean = np.zeros(G)
    for c0 in range(0, G, a.chunk):
        sub = recs[c0:c0 + a.chunk]
        o = simulate(stack(sub), a.mc, rng, pol, a_mode='real', press_tick=np.array([r['press_tick'] for r in sub]), rew_ticks=np.array([r['rew_ticks'] for r in sub]), nb_total=nbt)
        P_hit[c0:c0 + len(sub)] = o['hit'].mean(1); P_stab[c0:c0 + len(sub)] = o['stab'].mean(1); M_mean[c0:c0 + len(sub)] = o['margin'].mean(1)
        print('chunk', c0, flush=True)
    df = pd.DataFrame(dict(demo=[r['demo'] for r in recs], test=[r['test'] for r in recs], vic=[r['vic'] for r in recs], hit=[r['hit'] for r in recs], stab=[r['stab'] for r in recs], range=[r['range'] for r in recs],
                           ping=[r['ping'] for r in recs], P_hit=P_hit, P_stab=P_stab, margin=M_mean))
    # oracle & stale baselines on the same scenarios
    pa = np.array([[r['A_at'][0], r['A_at'][1]] for r in recs]); ya = np.array([r['A_at'][2] for r in recs])
    rew = np.array([r['rew_ticks'] for r in recs]) / BLOCK; tf = np.array([r['tf'] for r in recs]); g = np.array([r['g'] for r in recs])
    bx = np.stack([r['B_true'][0] for r in recs]); by = np.stack([r['B_true'][1] for r in recs]); byaw = np.stack([r['B_true'][2] for r in recs])
    t = tf - (g - 6)
    def interp(P, tt):
        i = np.floor(np.clip(tt, 0, P.shape[1] - 1.001)).astype(int); w = np.clip(tt, 0, P.shape[1] - 1.001) - i; r_ = np.arange(len(P)); return P[r_, i] * (1 - w) + P[r_, i + 1] * w
    pbx = interp(bx, t - rew); pby = interp(by, t - rew)
    i = np.floor(t).astype(int); w = t - i; r_ = np.arange(len(g)); yb = (byaw[r_, i] + wrap(byaw[r_, i + 1] - byaw[r_, i]) * w) % 360
    h, s_, m_ = rule_on_state(pa, ya, np.c_[pbx, pby], yb); df['oracle_hit'] = h; df['oracle_stab'] = s_; df['oracle_margin'] = m_
    sx = np.array([[r['B_stale'][0], r['B_stale'][1]] for r in recs]); syaw = np.array([r['B_stale'][2] for r in recs])
    h, s_, m_ = rule_on_state(pa, ya, sx, syaw); df['stale_hit'] = h; df['stale_stab'] = s_; df['stale_margin'] = m_
    from sklearn.isotonic import IsotonicRegression
    for raw, cal, tgt in (('P_stab', 'P_stab_cal', 'stab'), ('P_hit', 'P_hit_cal', 'hit')):
        iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(df.loc[~df.test, raw], df.loc[~df.test, tgt])
        df[cal] = iso.predict(df[raw])
    df.to_csv(os.path.join(DATA, f'engine_gate{a.tag}.csv'), index=False)
    out = {}
    for sub, m in (('heldout_demos', df.test), ('all_demos', np.ones(len(df), bool))):
        d = df[m]
        o = dict(n=int(len(d)), p_hit_real=round(float(d.hit.mean()), 3), p_stab_real=round(float(d.stab.mean()), 3))
        for name, ph, ps in (('model', 'P_hit', 'P_stab'), ('oracle', 'oracle_hit', 'oracle_stab'), ('stale', 'stale_hit', 'stale_stab')):
            o[name] = dict(auc_hit=round(auc(d[ph], d.hit), 4), auc_stab=round(auc(d[ps], d.stab), 4), brier_hit=round(brier(d[ph], d.hit), 4), brier_stab=round(brier(d[ps], d.stab), 4),
                           mean_p_hit=round(float(d[ph].mean()), 3), mean_p_stab=round(float(d[ps].mean()), 3))
        o['model_isotonic_calibrated'] = dict(auc_stab=round(auc(d['P_stab_cal'], d.stab), 4), brier_stab=round(brier(d['P_stab_cal'], d.stab), 4), mean_p_stab=round(float(d['P_stab_cal'].mean()), 3),
                                              auc_hit=round(auc(d['P_hit_cal'], d.hit), 4), brier_hit=round(brier(d['P_hit_cal'], d.hit), 4), note='isotonic map fitted on training demos only; in-sample for all_demos')
        o['auc_stab_margin_model'] = round(auc(d['margin'], d.stab), 4); o['auc_stab_margin_oracle'] = round(auc(d['oracle_margin'], d.stab), 4); o['auc_stab_margin_stale'] = round(auc(d['stale_margin'], d.stab), 4)
        cal = d.assign(bin=pd.cut(d.P_stab, [-.01, .02, .05, .1, .2, .4, .6, 1.0])).groupby('bin', observed=True).agg(n=('stab', 'size'), pred=('P_stab', 'mean'), real=('stab', 'mean'))
        o['calibration_stab'] = {str(k): [int(v.n), round(v.pred, 3), round(v.real, 3)] for k, v in cal.iterrows()}
        calh = d.assign(bin=pd.cut(d.P_hit, [-.01, .1, .3, .5, .7, .9, 1.0])).groupby('bin', observed=True).agg(n=('hit', 'size'), pred=('P_hit', 'mean'), real=('hit', 'mean'))
        o['calibration_hit'] = {str(k): [int(v.n), round(v.pred, 3), round(v.real, 3)] for k, v in calh.iterrows()}
        out[sub] = o
    json.dump(out, open(os.path.join(FINDINGS, f'DEMO/C_engine_gate{a.tag}.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
