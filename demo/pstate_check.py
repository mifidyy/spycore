"""Checks of the pstate fields against independent facts (prints, no files):
1. backstab kills: the attacker's knife was out (and the hand raised) in the blocks before the kill
2. Dead Ringer fake deaths (death_flags & 32): the 'victim' has TF_COND_FEIGN_DEATH right after
3. recorder attack presses as a spy: share made with the knife out (the old swing label counted all of them)
usage: python -m demo.pstate_check [--limit 200]"""
import argparse, os
import numpy as np
import demo.ptrack as P
import demo.pstate as S
from demo.corpus import events_of


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=200); a = ap.parse_args()
    stems = sorted(f[:-4] for f in os.listdir(P.OUT) if f.endswith('.npz'))
    stems = [s for s in stems if S.available(s)][:a.limit]
    st = dict(stab=0, stab_knife=0, stab_ready=0, stab_wk=0, fake=0, fake_feign=0, press=0, press_knife=0, press_wk=0, kill_feign=0, kills=0)
    for s in stems:
        pt = P.PT(s); B = S.blocks(pt); ev = events_of(s, pt)
        t_lo, blk = pt.meta['t_lo'], pt.meta['block']
        for e in ev:
            i = int(round((e['tick'] - t_lo) / blk))
            if not (8 <= i < len(pt.grid) - 4):
                continue
            if e['type'] == 'death' and e['stab'] and e['att'] >= 0 and e.get('kill'):
                st['stab'] += 1
                w = slice(i - 3, i + 1); c = e['att']
                if B['wknown'][w, c].max() > 0:
                    st['stab_wk'] += 1; st['stab_knife'] += int(B['knife'][w, c].max() > 0); st['stab_ready'] += int(B['backstab'][i - 8:i + 1, c].max() > 0)
            if e['type'] == 'feign' and e['vic'] >= 0:
                st['fake'] += 1; st['fake_feign'] += int(B['feign'][i:i + 4, e['vic']].max() > 0)
            if e['type'] == 'death' and e['vic'] >= 0 and pt.cols[e['vic']]['cls'] == 8:
                st['kills'] += 1; st['kill_feign'] += int(B['feign'][i:i + 4, e['vic']].max() > 0)
        r = pt.rec
        if r is not None and pt.cols[r]['cls'] == 8 and len(pt.press_ticks):
            j = np.clip(np.round((pt.press_ticks - t_lo) / blk).astype(int), 0, len(pt.grid) - 1)
            ok = np.isfinite(pt.A['x'][j, r]); j = j[ok]
            st['press'] += len(j); st['press_wk'] += int(B['wknown'][j, r].sum()); st['press_knife'] += int(B['knife'][j, r].sum())
    print(len(stems), 'demos')
    print('backstab kills %d; weapon known %d; knife out %.3f; hand raised in the 0.5 s before %.3f' % (st['stab'], st['stab_wk'], st['stab_knife'] / max(st['stab_wk'], 1), st['stab_ready'] / max(st['stab_wk'], 1)))
    print('Dead Ringer fake deaths %d; feign condition right after %.3f   | real spy deaths %d with feign %.3f' % (st['fake'], st['fake_feign'] / max(st['fake'], 1), st['kills'], st['kill_feign'] / max(st['kills'], 1)))
    print('recorder attack presses as spy %d; weapon known %d; knife out %.3f' % (st['press'], st['press_wk'], st['press_knife'] / max(st['press_wk'], 1)))


if __name__ == '__main__':
    main()
