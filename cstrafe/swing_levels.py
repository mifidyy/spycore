"""v4 level of the victim in the 1.5 s before each knife swing (the same rule as the fights: cstrafe/movement.py, walls included), for the Study page.
Written next to the swing table instead of into it (demo/data is shared): demo/data/cstrafe_swing_lv4.pkl with stem, block, col, target, lvl4.
usage: python -m cstrafe.swing_levels   (after cstrafe.episodes)"""
import os
import numpy as np
import pandas as pd
import demo.ptrack as P
import demo.mapgeo as G
from cstrafe import movement as MV
from cstrafe.engage import W
from cstrafe.episodes import OUT as SW
from spycore.paths import DATA

OUT = os.path.join(DATA, 'cstrafe_swing_lv4.pkl')
FAMILY = {'0': '0', '1': '1', '1i': '1', '3': '3', '3j': '3', '4': '4', '4.2': '4', '4.1': '4.1'}       # the Study table's rows (0, 1, 3, 4, 4.1)


def main():
    df = pd.read_pickle(SW)
    rows = []
    for stem, g in df.groupby('stem'):
        try:
            pt = P.PT(stem)
        except Exception:  # noqa
            continue
        geo = G.geo(pt.meta['map']) if pt.meta['map'] else None
        cache = {}
        for r in g.itertuples():
            key = (int(r.target), int(r.col))
            if key not in cache:
                M = MV.motion(pt, *key)
                if geo is not None:
                    M['wall_a'] = geo.wall_dist(M['x_a'], M['y_a'], MV.fill_short(pt.A['z'][:, key[0]]), 300.0)
                cache[key] = (M, MV.reversals(M['lat_a']), MV.reversals(M['lat_b']), MV.corner_cuts(M))
            M, ra, rb, cu = cache[key]
            s = int(r.block) - W
            code = None
            if s >= 0:
                kf = pt.A['rkf'][:, key[0]] if pt.cols[key[0]]['recorder'] else pt.A['kf'][:, key[0]]
                ks = pt.A['rks'][:, key[0]] if pt.cols[key[0]]['recorder'] else pt.A['ks'][:, key[0]]
                code = MV.level_of(MV.window_feats(M, s, s + W, kf, ks, ra, rb, cu))
            rows.append(dict(stem=stem, block=int(r.block), col=int(r.col), target=int(r.target), lvl4=FAMILY.get(code, 'mixed'), code4=code))
    out = pd.DataFrame(rows)
    out.to_pickle(OUT)
    print(len(out), out.lvl4.value_counts().to_dict())


if __name__ == '__main__':
    main()
