"""Attempt table for the circle-strafing study: one row per knife swing of a recording spy (hits AND misses), with features of the 1.2 s before it.

Spy side uses the recorder's REAL keys/yaw. Victim side uses decoded keys (flag v_real=1 when the victim is itself a recorder).
Every threshold is an operationalisation ('[op]') of the tutorial's vocabulary; the author gives no numbers. See cstrafe/claims.py for the sweeps.
usage: python -m cstrafe.episodes [--limit N]  -> demo/data/cstrafe_swings.pkl
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import demo.ptrack as P
import demo.pairs as PR
import demo.mapgeo as G
from demo.corpus import events_of
from spycore.paths import DATA

OUT = os.path.join(DATA, 'cstrafe_swings.pkl')
W = 20                                           # window blocks (1.2 s)


def runs_of_sign(k):
    """list of (start, end_exclusive, sign) for maximal runs of the same nonzero sign; zero gaps <= 1 block are bridged"""
    out, i, n = [], 0, len(k)
    while i < n:
        s = k[i]
        if not np.isfinite(s) or s == 0:
            i += 1; continue
        j = i + 1; last = i
        while j < n and (k[j] == s or (k[j] == 0 and j - last <= 1)):
            if k[j] == s:
                last = j
            j += 1
        out.append((i, last + 1, int(s))); i = last + 1
    return out


def reversals(k):
    """number of sign reversals among nonzero entries of k (zero gaps ignored)"""
    nz = k[np.isfinite(k) & (k != 0)]
    return int(np.sum(nz[1:] != nz[:-1])) if len(nz) > 1 else 0


def find_resets(kf, ks, vx, vy, min_run=3, pre=5, rot_min=60.0):
    """'turning the strafe' (tutorial part 1): the victim steps forward/strafes, then HOLDS S for >= 3 blocks and his heading turns >= 60 deg.
    kf, ks, vx, vy: arrays over a window (NaN allowed). Returns [(start_index, end_index, rotation_deg)]"""
    out, n, i = [], len(kf), 0
    while i < n:
        if kf[i] == -1:
            j = i
            while j < n and kf[j] == -1:
                j += 1
            if j - i >= min_run and i >= pre:
                prev = kf[i - pre:i]; pks = ks[i - pre:i]
                moving = np.sum((prev == 1) | (np.abs(pks) == 1)) >= 3
                h0 = np.arctan2(np.nanmean(vy[max(0, i - 3):i]), np.nanmean(vx[max(0, i - 3):i])) if np.isfinite(vx[max(0, i - 3):i]).any() else np.nan
                e = min(n - 1, j + 2)
                h1 = np.arctan2(np.nanmean(vy[j - 1:e + 1]), np.nanmean(vx[j - 1:e + 1])) if np.isfinite(vx[j - 1:e + 1]).any() else np.nan
                if moving and np.isfinite(h0) and np.isfinite(h1):
                    rot = abs((np.degrees(h1 - h0) + 180) % 360 - 180)
                    if rot >= rot_min:
                        out.append((i, j, float(rot)))
            i = j
        else:
            i += 1
    return out


def feats(pt, ev, sw, geo, col):
    """feature dict for one swing"""
    i, t = sw['block'], sw['target']
    A = pt.A
    sl = slice(i - W, i + 1)
    pr = PR.pair(pt, col, t)
    dt = pt.block_s
    skf, sks = A['rkf'][sl, col], A['rks'][sl, col]
    vkf, vks = A['kf'][sl, t], A['ks'][sl, t]
    v_real = bool(pt.cols[t]['recorder'])
    if v_real:
        vkf, vks = A['rkf'][sl, t], A['rks'][sl, t]
    f = dict(stem=pt.stem, block=i, tick=sw['tick'], col=col, target=t, result=sw['result'], kill=sw['kill'], range=sw['range'],
             spy_sid=pt.cols[col]['sid'], vic_sid=pt.cols[t]['sid'], vic_cls=pt.cols[t]['cls'], v_real=int(v_real), map=pt.meta['map'])
    n_ok = np.isfinite(vks).sum()
    f['v_obs'] = int(n_ok)
    # ---- victim movement over the last 1.0 s (17 blocks) and 1.2 s
    last = slice(W - 16, W + 1)
    f['v_strafe'] = np.nanmean(np.abs(vks[last]) == 1) if np.isfinite(vks[last]).any() else np.nan
    f['v_w'] = np.nanmean((vkf[last] == 1) & (vks[last] == 0)) if np.isfinite(vks[last]).any() else np.nan
    f['v_s'] = np.nanmean(vkf[last] == -1) if np.isfinite(vkf[last]).any() else np.nan
    f['v_still'] = np.nanmean((vkf[last] == 0) & (vks[last] == 0)) if np.isfinite(vks[last]).any() else np.nan
    f['v_wstrafe'] = np.nanmean((vkf[last] == 1) & (np.abs(vks[last]) == 1)) if np.isfinite(vks[last]).any() else np.nan
    f['v_rev'] = reversals(vks)
    f['v_rev_period'] = (W * dt) / max(f['v_rev'], 1)
    # ---- spy movement
    f['s_have_keys'] = int(np.isfinite(sks).sum() > W // 2)
    runs = [r for r in runs_of_sign(sks) if r[1] > W - 4]                     # run that is still going on within 0.24 s of the swing
    f['s_commit_s'] = (runs[-1][1] - runs[-1][0]) * dt if runs else 0.0
    f['s_commit_sign'] = runs[-1][2] if runs else 0
    f['s_rev_07'] = reversals(sks[W - 11:])                                    # reversals in the last 0.7 s
    f['s_rev_12'] = reversals(sks)
    f['s_w'] = np.nanmean(skf[W - 16:] == 1)
    f['s_back'] = np.nanmean(skf[W - 4:] == -1)                                # backpedal in the last 0.24 s
    f['s_strafe'] = np.nanmean(np.abs(sks[W - 16:]) == 1)
    # ---- geometry / views
    f['d0'] = pr['d'][i]; f['dz'] = pr['dz'][i]
    f['rear'] = pr['rear_a'][i]                                                # spy position in victim's frame at swing (0 front .. 180 behind)
    f['aim_s'] = pr['aim_a'][i]                                                # spy view error (signed)
    f['aim_s_peak'] = np.nanmax(np.abs(pr["aim_a"][i - 12:i + 1])) if i >= 12 else np.nan
    f['aim_v'] = pr['aim_b'][i]
    f['aim_v_abs'] = np.abs(pr['aim_b'][i])
    f['aim_v_chg'] = np.abs(pr['aim_b'][i]) - np.abs(pr['aim_b'][i - 8])        # victim view moved away (+) / onto (-) the spy over the last 0.5 s
    f['v_fwd_end'] = np.nanmean(pr['vfwd_b'][i - 4:i + 1])                      # victim velocity along its own facing, last 0.24 s (negative = backing)
    f['v_speed_end'] = np.nanmean(pr['speed_b'][i - 4:i + 1])
    f['v_vr_end'] = np.nanmean(pr['vr_b'][i - 4:i + 1])
    f['s_speed_end'] = np.nanmean(pr['speed_a'][i - 4:i + 1])
    f['d_min_1s'] = np.nanmin(pr['d'][i - 16:i + 1]); f['d_max_1s'] = np.nanmax(pr['d'][i - 16:i + 1])
    f['d_close_s'] = float(np.nansum(pr['d'][i - W:i + 1] < 80) * dt)
    f['orb_sign'] = float(np.sign(np.nanmean(pr['orb'][i - 8:i + 1]))) if np.isfinite(pr['orb'][i - 8:i + 1]).any() else 0.0
    # victim's own orbit rate around the spy and radial closing, mean over the last 1.0 s -> level features
    f['v_vr_1s'] = np.nanmean(pr['vr_b'][i - 16:i + 1]); f['v_vt_1s'] = np.nanmean(np.abs(pr['vt_b'][i - 16:i + 1]))
    f['v_vr_first'] = np.nanmean(pr['vr_b'][i - 16:i - 8]); f['v_vr_second'] = np.nanmean(pr['vr_b'][i - 8:i + 1])
    # slalom: victim's view crossed behind the spy (|aim_b| passed 180 -> sign flip with big magnitude) within the last 1 s
    ab = pr['aim_b'][i - 16:i + 1]
    f['slalom'] = int(np.isfinite(ab).all() and np.any((np.abs(ab[1:]) > 135) & (np.abs(ab[:-1]) > 135) & (np.sign(ab[1:]) != np.sign(ab[:-1]))))
    # turning the strafe (reset) and inside vs outside stab (tutorial parts 1/3): did the victim reset in the last 1.2 s, and was the spy inside his turning circle?
    vxv, vyv = PR.vel(A['x'][:, t], A['y'][:, t], dt)
    kfv = (A['rkf'] if v_real else A['kf'])[i - W:i + 1, t]; ksv = (A['rks'] if v_real else A['ks'])[i - W:i + 1, t]
    rs = find_resets(kfv, ksv, vxv[i - W:i + 1], vyv[i - W:i + 1])
    f['v_reset'] = int(len(rs) > 0)
    if rs:
        r0, r1, rot = rs[-1]
        f['v_reset_t'] = float((W - r1) * dt); f['v_reset_rot'] = rot
        dres = pr['d'][i - W + r0]
        near = np.nanmin(pr['d'][i - W + max(0, r0 - 2):i + 1])
        back = float(np.nanmean(A['rkf'][i - 5:i + 1, col] == -1))
        f['s_inside'] = int(near <= 60.0 and back >= 0.3)
        f['s_outside'] = int(dres >= 90.0 and not f['s_inside'])
        f['d_at_reset'] = float(dres)
    else:
        f['v_reset_t'] = np.nan; f['v_reset_rot'] = np.nan; f['s_inside'] = 0; f['s_outside'] = 0; f['d_at_reset'] = np.nan
    # walls
    if geo is not None:
        xs, ys, zs = A['x'][i - W:i + 1, col], A['y'][i - W:i + 1, col], A['z'][i - W:i + 1, col]
        f['s_wall_min'] = float(np.nanmin(geo.wall_dist(xs, ys, zs, 300.0)))
        xv, yv, zv = A['x'][i - W:i + 1, t], A['y'][i - W:i + 1, t], A['z'][i - W:i + 1, t]
        f['v_wall_min'] = float(np.nanmin(geo.wall_dist(xv, yv, zv, 300.0)))
        f['v_wall_end'] = float(geo.wall_dist(xv[-1:], yv[-1:], zv[-1:], 300.0)[0])
    else:
        f['s_wall_min'] = f['v_wall_min'] = f['v_wall_end'] = np.nan
    f['dur_v'] = float((pt.cols[t]['n_alive']) * dt)
    return f


def build_demo(stem):
    try:
        pt = P.PT(stem)
        if pt.rec is None or pt.cols[pt.rec]['cls'] != 8 or len(pt.press_ticks) == 0:
            return stem, []
        ev = events_of(stem, pt)
        sws = PR.swings(pt, ev)
        geo = G.geo(pt.meta['map']) if pt.meta['map'] else None
        rows = []
        for s in sws:
            if s['block'] < W + 2:
                continue
            try:
                rows.append(feats(pt, ev, s, geo, pt.rec))
            except Exception:  # noqa
                continue
        return stem, rows
    except Exception as e:  # noqa
        return stem, []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=7); a = ap.parse_args()
    corp = json.load(open(os.path.join(DATA, 'corpus.json')))
    stems = [r['stem'] for r in corp if r['recorder_cls'] == 'spy']
    if a.limit:
        stems = stems[:a.limit]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (s, r) in enumerate(ex.map(build_demo, stems, chunksize=4)):
            rows += r
            if k % 100 == 0:
                print(k, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_pickle(OUT)
    print(len(df), 'swings;', 'stab rate %.3f' % (df.result == 'stab').mean(), '; by recorder', df.groupby('spy_sid').size().to_dict())


if __name__ == '__main__':
    main()
