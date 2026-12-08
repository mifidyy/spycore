"""Encounters = windows around the POV spy's knife hits, as dense per-tick arrays (A = POV spy, B = victim)."""
import glob, os
import numpy as np, pandas as pd
from demo.loader import DemoData, WIN, TICK

D2R = np.pi / 180.0
IN_ATTACK = 1


def dense(g, ticks):
    """reindex a per-entity frame to every tick, forward-fill small gaps; returns arrays (x,y,z,yaw,pitch,ping,class,alive) or None"""
    r = g.reindex(ticks, method='ffill', tolerance=6)
    if r['x'].isna().mean() > 0.3:
        return None
    r = r.ffill().bfill()
    return r


def encounters_from_demo(stem, pre=300, post=15):
    d = DemoData(stem)
    if d.pov_uid is None:
        return []
    pov_ent = d.uid2ent.get(d.pov_uid)
    uc = d.usercmds.drop_duplicates('tick', keep='last').set_index('tick')
    out = []
    hits = [e for e in d.events if e['type'] == 'hurt' and e['weapon_id'] == 7 and e['attacker_uid'] == d.pov_uid and e['victim_uid'] != d.pov_uid]
    last_T = -10**9
    for e in hits:
        T = e['tick']
        if T - last_T < 30:                     # same engagement (cooldown): keep first hit only
            continue
        vic_ent = d.uid2ent.get(e['victim_uid'])
        if vic_ent is None or pov_ent not in d._by_ent or vic_ent not in d._by_ent:
            continue
        ticks = np.arange(T - pre, T + post + 1)
        ga, gb = d._by_ent[pov_ent], d._by_ent[vic_ent]
        A, B = dense(ga, ticks), dense(gb, ticks)
        if A is None or B is None or (A['team'].iloc[-1] == B['team'].iloc[-1]):
            continue
        u = uc.reindex(ticks).ffill().bfill() if len(uc) else None
        last_T = T
        win_hits = [(h['tick'], int(h['custom'] == 2)) for h in hits if h['victim_uid'] == e['victim_uid'] and ticks[0] <= h['tick'] <= ticks[-1]]
        out.append(dict(pov_hits=win_hits, demo=stem, tick=T, ticks=ticks, backstab=int(e['custom'] == 2), victim_uid=e['victim_uid'], victim_name=d.uid2name.get(e['victim_uid'], '?'),
                        vic_class=int(B['class'].iloc[-1]),
                        pA=A[['x', 'y', 'z']].to_numpy(float), yA=A['yaw'].to_numpy(float) * D2R, pitchA=A['pitch'].to_numpy(float) * D2R,
                        pB=B[['x', 'y', 'z']].to_numpy(float), yB=B['yaw'].to_numpy(float) * D2R, pingA=A['ping'].to_numpy(float),
                        vic_alive=(B['state'].to_numpy() == 0),
                        attack=(u['buttons'].to_numpy().astype(np.int64) & IN_ATTACK).astype(bool) if u is not None else np.zeros(len(ticks), bool),
                        fwd=u['fwd'].to_numpy(float) if u is not None else np.zeros(len(ticks)), side=u['side'].to_numpy(float) if u is not None else np.zeros(len(ticks))))
    return out


def all_encounters(max_demos=None, **kw):
    stems = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(WIN, '*'))) if os.path.exists(os.path.join(p, 'players.csv'))]
    res = []
    for s in stems[:max_demos]:
        try:
            res += encounters_from_demo(s, **kw)
        except Exception as ex:  # noqa
            print('skip', s, ex)
    return res


if __name__ == '__main__':
    enc = all_encounters()
    print(len(enc), 'encounters;', sum(e['backstab'] for e in enc), 'backstab-ending;', 'demos', len({e['demo'] for e in enc}))
    names = pd.Series([e['victim_name'] for e in enc]).value_counts().head(5); print(names.to_string())
