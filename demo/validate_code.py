"""M3: validate the source-code claims on real data (POV knife hits). For every POV knife hit (weapon_id 7) we know the realised outcome (custom==2: backstab).
We evaluate the 3 rear-arc tests from the recorded states under several lag-compensation hypotheses and compare with the realised outcome."""
import os, sys, glob, json
import numpy as np, pandas as pd
from demo.loader import DemoData, WIN, TICK
from sim import core

D2R = np.pi / 180.0


def tests(pa, ya, pb, yb):
    c1, c2, c3, dots = core.angle_checks(np.array([pa]), np.array([ya * D2R]), np.array([pb]), np.array([yb * D2R]))
    return bool(c1[0]), bool(c2[0]), bool(c3[0]), dots[0][0], dots[1][0], dots[2][0]


def collect(stem, rewinds=(0, 3, 6, 9, 12, 15, 20)):
    d = DemoData(stem)
    if d.pov_uid is None:
        return []
    pov_ent = d.uid2ent.get(d.pov_uid)
    out = []
    for e in d.events:
        if e['type'] != 'hurt' or e['weapon_id'] != 7 or e['attacker_uid'] != d.pov_uid or e['victim_uid'] == d.pov_uid:
            continue
        T = e['tick']
        vic_ent = d.uid2ent.get(e['victim_uid'])
        if vic_ent is None:
            continue
        a = d.row(pov_ent, T)
        b0 = d.row(vic_ent, T)
        if a is None or b0 is None or a['team'] == b0['team']:
            continue
        rec = dict(demo=stem, tick=T, backstab=int(e['custom'] == 2), ping=float(a['ping']), vic_class=int(b0['class']), dz=float(b0['z'] - a['z']),
                   vic_alive=int(b0['state'] == 0))
        pa = (a['x'], a['y'])
        for R in rewinds:
            bR = d.row(vic_ent, T, back=R)
            if bR is None:
                continue
            pbR = (bR['x'], bR['y'])
            # H1 (code claim): victim position rewound by R, victim facing current, attacker current
            c1, c2, c3, d1, d2, d3 = tests(pa, a['yaw'], pbR, b0['yaw'])
            rec[f'h1_R{R}_pass'] = int(c1 and c2 and c3); rec[f'h1_R{R}_c1'] = int(c1); rec[f'h1_R{R}_c2'] = int(c2); rec[f'h1_R{R}_c3'] = int(c3)
            rec[f'h1_R{R}_d1'] = d1
            rec[f'range_R{R}'] = float(np.hypot(pbR[0] - pa[0], pbR[1] - pa[1]))
            ang = np.arctan2(pbR[1] - pa[1], pbR[0] - pa[0])
            rec[f'lat_R{R}'] = float(abs(np.sin(a['yaw'] * D2R - ang)) * rec[f'range_R{R}'])      # perpendicular distance of victim centre to attacker's view ray
            # H2: both position and facing rewound
            c1b, c2b, c3b, _, _, _ = tests(pa, a['yaw'], pbR, bR['yaw'])
            rec[f'h2_R{R}_pass'] = int(c1b and c2b and c3b)
            if R == 0:
                rec['range'] = float(np.hypot(pbR[0] - pa[0], pbR[1] - pa[1])); rec['d2'] = d2; rec['d3'] = d3
        out.append(rec)
    return out


def main():
    stems = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(WIN, '*'))) if os.path.exists(os.path.join(p, 'players.csv'))]
    rows = []
    for s in stems:
        try:
            rows += collect(s)
        except Exception as ex:  # noqa
            print('skip', s, ex, file=sys.stderr)
    df = pd.DataFrame(rows)
    outp = os.path.join(os.path.dirname(WIN), 'validate_knife_hits.csv')
    df.to_csv(outp, index=False)
    print(len(df), 'POV knife hits across', df.demo.nunique(), 'demos;', int(df.backstab.sum()), 'backstabs')
    bs = df[df.backstab == 1]
    print('--- among REAL backstabs: fraction passing all 3 tests, by hypothesis')
    for R in (0, 3, 6, 9, 12, 15, 20):
        print(f"R={R:2d} ticks ({R*TICK*1000:.0f} ms): H1 pos-rewound/facing-current pass={bs[f'h1_R{R}_pass'].mean():.3f}  c1={bs[f'h1_R{R}_c1'].mean():.3f} c2={bs[f'h1_R{R}_c2'].mean():.3f} c3={bs[f'h1_R{R}_c3'].mean():.3f}  | H2 both rewound pass={bs[f'h2_R{R}_pass'].mean():.3f}")
    nb = df[df.backstab == 0]
    print('--- among REAL non-backstab knife hits: fraction passing all 3 tests (should be low)')
    for R in (0, 6, 12):
        print(f"R={R:2d}: pass={nb[f'h1_R{R}_pass'].mean():.3f}")
    print('backstab range quantiles (u):', bs['range'].quantile([0, .05, .5, .95, 1]).round(1).tolist())
    print('backstab |dz| quantiles (u):', bs['dz'].abs().quantile([.5, .95, .99]).round(1).tolist())
    print('backstab bearing-dot d1 quantiles (R=0):', bs['h1_R0_d1'].quantile([0, .01, .05, .5]).round(3).tolist())


if __name__ == '__main__':
    main()
