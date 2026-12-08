"""Class max speeds re-measured on the server-tick time base (Phase B): all visible players, grounded, mode of the speed histogram.
usage: python -m demo.class_speeds [--demos N] -> findings/DEMO/B_class_speeds.json"""
import argparse, glob, json, os
import numpy as np
from demo.fulldata import FullDemo, FULL, TICK
from spycore.paths import FINDINGS

NAMES = {1: 'scout', 2: 'sniper', 3: 'soldier', 4: 'demoman', 5: 'medic', 6: 'heavy', 7: 'pyro', 8: 'spy', 9: 'engineer'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--demos', type=int, default=60); a = ap.parse_args()
    stems = sorted(os.path.basename(p) for p in glob.glob(os.path.join(FULL, '*')))[::max(1, 420 // a.demos)]
    sp = {c: [] for c in NAMES}
    for s in stems:
        d = FullDemo(s); p = d.p
        for e in d._idx:
            ix = d.ent_rows(e); ix = ix[p['state'][ix] == 0]
            if len(ix) < 50:
                continue
            sm = p['sim'][ix].astype(int); ds = np.mod(np.diff(sm), 100)
            x = p['x'][ix].astype(float); y = p['y'][ix].astype(float); z = p['z'][ix].astype(float); cl = p['cls'][ix]
            ok = (ds >= 1) & (ds <= 3) & (np.abs(np.diff(z)) < 0.3) & (cl[1:] == cl[:-1])
            v = np.hypot(np.diff(x), np.diff(y)) / (np.where(ds > 0, ds, 1) * TICK)
            for c in np.unique(cl[1:][ok]):
                if int(c) in sp:
                    sp[int(c)].append(v[ok & (cl[1:] == c)])
    out = {}
    for c, arrs in sp.items():
        if not arrs:
            continue
        v = np.concatenate(arrs); v = v[(v > 100) & (v < 600)]
        if len(v) < 500:
            continue
        h, e = np.histogram(v, bins=np.arange(100, 600, 2))
        j = int(np.argmax(h)); mode = 0.5 * (e[j] + e[j + 1])
        near = v[np.abs(v - mode) < 4]
        out[NAMES[c]] = dict(n=int(len(v)), mode_u_s=round(float(np.median(near)), 1), share_within_4=round(float(len(near) / len(v)), 3))
    json.dump(out, open(os.path.join(FINDINGS, 'DEMO/B_class_speeds.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
