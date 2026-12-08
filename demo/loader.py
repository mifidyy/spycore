"""Load a pass-2 demo directory into pandas objects."""
import json, os
import numpy as np
import pandas as pd
from demo.index_demos import IDX
from spycore.paths import DATA

WIN = os.path.join(DATA, 'win')
TICK = 0.015


class DemoData:
    def __init__(self, stem):
        self.stem = stem
        d = os.path.join(WIN, stem)
        self.meta = json.load(open(os.path.join(d, 'meta.json')))
        self.players = pd.read_csv(os.path.join(d, 'players.csv'))
        uc = pd.read_csv(os.path.join(d, 'usercmds.csv'))
        # usercmd fields are delta-coded against a NULL command: absent = 0 (NOT unchanged; the earlier forward-fill was wrong, CORRECTIONS D4)
        for c in ['pitch', 'yaw', 'roll', 'fwd', 'side', 'up']:
            uc[c] = uc[c].fillna(0.0)
        uc['buttons'] = uc['buttons'].replace(-1, np.nan).fillna(0).astype(np.int64)
        self.usercmds = uc
        self.events = [json.loads(l) for l in open(os.path.join(IDX, stem, 'events.jsonl'))]
        self.pov_uid = next((p['userid'] for p in self.meta['players'] if p['name'] == self.meta['nick']), None)
        self.uid2ent = {p['userid']: p['entity'] for p in self.meta['players']}
        self.uid2name = {p['userid']: p['name'] for p in self.meta['players']}
        self._by_ent = {e: g.set_index('tick') for e, g in self.players.groupby('entity')}

    def row(self, entity, tick, back=0):
        """latest snapshot of `entity` at or before tick-back"""
        g = self._by_ent.get(entity)
        if g is None:
            return None
        t = tick - back
        i = g.index.searchsorted(t, side='right') - 1
        if i < 0:
            return None
        r = g.iloc[i]
        if t - g.index[i] > 15:      # stale (entity not present near that tick)
            return None
        return r
