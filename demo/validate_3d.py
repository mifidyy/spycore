"""M5b validation: every recorded POV knife hit is a case where the server's hit check passed. Does our 3-D hit check (real eye height, pitch, victim z, victim position rewound)
reproduce that, versus the flat 2-D check? Also: the share of hits that need the z-layer."""
import glob, os, sys, json
import numpy as np, pandas as pd
from demo.loader import DemoData, WIN
from sim import core
from spycore.paths import FINDINGS

D2R = np.pi / 180.0
EYE = core.EYE_H['spy']


def collect(stem, R=12):
    d = DemoData(stem)
    if d.pov_uid is None:
        return []
    pov = d.uid2ent.get(d.pov_uid); out = []
    far = np.full((1, 1, 4), 1e9); far[..., 2:] += 1
    for e in d.events:
        if e['type'] != 'hurt' or e['weapon_id'] != 7 or e['attacker_uid'] != d.pov_uid or e['victim_uid'] == d.pov_uid:
            continue
        T = e['tick']; ve = d.uid2ent.get(e['victim_uid'])
        a, b0 = d.row(pov, T), d.row(ve, T) if ve else None
        if a is None or b0 is None or a['team'] == b0['team']:
            continue
        for Rr in (R,):
            b = d.row(ve, T, back=Rr)
            if b is None:
                continue
            eye = np.array([[a['x'], a['y'], a['z'] + EYE]])
            yaw, pit = np.array([a['yaw'] * D2R]), np.array([a['pitch'] * D2R])
            pB, zB = np.array([[b['x'], b['y']]]), np.array([b['z']])
            h3 = bool(core.hit_check3d(eye, yaw, pit, pB, zB, far)[0])
            h2 = bool(core.hit_check(eye[:, :2], yaw, pB, far)[0])
            h2_level = bool(core.hit_check3d(eye, yaw, np.zeros(1), pB, zB, far)[0])       # 3-D geometry but pitch ignored
            rg = float(np.hypot(b['x'] - a['x'], b['y'] - a['y']))
            # duck variants (SDK: duck view 45, duck hull 62) and the rewind scan: pass if ANY variant hits
            anyv = False
            for Rr2 in (6, 9, 12):
                b2 = d.row(ve, T, back=Rr2)
                if b2 is None:
                    continue
                for eye_h, hh in ((75.0, 82.0), (45.0, 82.0), (75.0, 62.0), (45.0, 62.0)):
                    hv = core.hit_check3d(np.array([[a['x'], a['y'], a['z'] + eye_h]]), yaw, pit, np.array([[b2['x'], b2['y']]]), np.array([b2['z']]), far, hull_h=hh)[0]
                    anyv |= bool(hv)
            a4 = d.row(pov, T, back=4); b4 = d.row(ve, T, back=4)
            vza = float(abs(a['z'] - a4['z']) / (4 * 0.015)) if a4 is not None else 0.0
            vzb = float(abs(b['z'] - b4['z']) / (4 * 0.015)) if b4 is not None else 0.0
            if rg < 150:
                out.append(dict(demo=stem, stab=int(e['custom'] == 2), dz=float(b['z'] - a['z']), range=rg, pitch=float(a['pitch']), pass3d=int(h3), pass2d=int(h2), pass3d_level=int(h2_level), pass_any_duck=int(anyv), vz_a=vza, vz_b=vzb))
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
    df['adz'] = df.dz.abs()
    res = dict(n=int(len(df)), pass_2d=float(df.pass2d.mean()), pass_3d=float(df.pass3d.mean()), pass_3d_ignoring_pitch=float(df.pass3d_level.mean()))
    bins = [(0, 18), (18, 40), (40, 70), (70, 200)]
    res['by_abs_dz'] = {f'{lo}-{hi}': dict(n=int(((df.adz >= lo) & (df.adz < hi)).sum()), pass_2d=float(df[(df.adz >= lo) & (df.adz < hi)].pass2d.mean()), pass_3d=float(df[(df.adz >= lo) & (df.adz < hi)].pass3d.mean()),
                                           pass_3d_level=float(df[(df.adz >= lo) & (df.adz < hi)].pass3d_level.mean())) for lo, hi in bins}
    res['pass_3d_any_duck_variant'] = float(df.pass_any_duck.mean())
    res['by_abs_dz_any_duck'] = {f'{lo}-{hi}': float(df[(df.adz >= lo) & (df.adz < hi)].pass_any_duck.mean()) for lo, hi in bins}
    bs = df[df.stab == 1]
    res['backstabs_n'] = int(len(bs)); res['backstab_attacker_airborne_frac(|vz|>60)'] = float((bs.vz_a > 60).mean()); res['backstab_victim_airborne_frac(|vz|>60)'] = float((bs.vz_b > 60).mean())
    res['backstab_either_airborne_frac'] = float(((bs.vz_a > 60) | (bs.vz_b > 60)).mean())
    json.dump(res, open(os.path.join(FINDINGS, 'DEMO/m5b_validate_3d.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
