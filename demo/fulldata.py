"""Loader for the full-demo binary dump (demo/dump_full.py): all visible players for the whole demo + POV usercmds + events."""
import json, os
import numpy as np
from spycore.paths import DATA

FULL = os.path.join(DATA, 'full')
TICK = 0.015
PDT = np.dtype([('tick', '<u4'), ('ent', '<u2'), ('uid', '<i2'), ('team', 'u1'), ('cls', 'u1'), ('hp', '<i2'), ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                ('yaw', '<u2'), ('pitch', '<i2'), ('state', 'u1'), ('ping', 'u1'), ('sim', '<u4')])
UDT = np.dtype([('tick', '<u4'), ('cmd', '<i4'), ('tc', '<i4'), ('pitch', '<f4'), ('yaw', '<f4'), ('roll', '<f4'), ('fwd', '<f4'), ('side', '<f4'), ('up', '<f4'), ('btn', '<u4')])
SPY, IN_ATTACK = 8, 1


class FullDemo:
    def __init__(self, stem):
        self.stem = stem
        d = os.path.join(FULL, stem)
        self.meta = json.load(open(os.path.join(d, 'meta.json')))
        self.p = np.fromfile(os.path.join(d, 'players.bin'), PDT)
        self.yaw_deg = self.p['yaw'].astype(np.float32) * (360.0 / 65536.0)
        self.events = [json.loads(l) for l in open(os.path.join(d, 'events.jsonl'))]
        self.tick_s = float(self.meta.get('interval_per_tick') or TICK)          # 0.015 for most demos, 0.01 for a few (mge/sb)
        self.roster = []                                                           # [(tick, ent, uid, name, steam_id)] identity changes (new dumps only)
        rp = os.path.join(d, 'roster.jsonl')
        if os.path.exists(rp):
            self.roster = [(r['tick'], r['entity'], r['userid'], r['name'], r['steam_id']) for r in map(json.loads, open(rp))]
            # the first roster snapshot is sometimes stamped with the absolute SERVER tick (e.g. 256655 in a demo that ends at 35660: STV and
            # some POV demos, 193 of 827). Taken literally, those players' identity starts after the demo ends and they vanish from the track
            # store (the 'other player is not recognised' bug, TODO 9). Such entries were there from the start: tick 0. (CORRECTIONS D19)
            last = int(self.meta.get('last_tick') or (int(self.p['tick'].max()) if len(self.p) else 0))
            self.roster = [((0 if t > last + 10 else t), e, u, n, s) for (t, e, u, n, s) in self.roster]
        uc = np.fromfile(os.path.join(d, 'usercmds.bin'), UDT)
        self.uc = self._ffill(uc)
        self.pov_uid = next((q['userid'] for q in self.meta['players'] if q['name'] == self.meta['nick']), None)
        # uid -> entity (from the data itself: players can reconnect, entities get reused)
        self.uid_ent = {}
        for uid, ent in set(zip(self.p['uid'].tolist(), self.p['ent'].tolist())):
            self.uid_ent.setdefault(uid, set()).add(ent)
        self.uid_name = {q['userid']: q['name'] for q in self.meta['players']}
        self.pov_ent = None
        if self.pov_uid in self.uid_ent:
            self.pov_ent = sorted(self.uid_ent[self.pov_uid])[0]
        order = np.argsort(self.p['ent'], kind='stable')
        ents, starts = np.unique(self.p['ent'][order], return_index=True)
        self._idx = {int(e): order[s:(starts[i + 1] if i + 1 < len(starts) else len(order))] for i, (e, s) in enumerate(zip(ents, starts))}

    @staticmethod
    def _ffill(uc):
        """usercmd fields in a demo are delta-coded against a NULL command: an absent field means 0 (NOT 'unchanged').
        Verified on 20 demos: absent forward/side never coincides with a pressed key (0 of 322k rows); absent buttons never coincide with movement.
        (An earlier version forward-filled -> invented stuck keys/attack; see CORRECTIONS D4.)"""
        u = {k: np.nan_to_num(uc[k].astype(np.float64), nan=0.0) if uc[k].dtype.kind == 'f' else uc[k].copy() for k in uc.dtype.names}
        b = uc['btn'].astype(np.int64)
        u['btn'] = np.where(uc['btn'] == 0xFFFFFFFF, 0, b)
        return u

    def ent_rows(self, ent):
        return self._idx.get(int(ent), np.zeros(0, int))

    def identity_segments(self, ent):
        """[(tick_from, tick_to, uid, name, steam_id)] for an entity: who occupied the slot when (from the roster; entities are reused by reconnecting players).
        Falls back to the end-of-demo meta roster for old dumps. steam_id is the [U:1:n] string."""
        # the sign-on packet carries the server's absolute tick (e.g. 256655) while demo ticks start at 0: identities logged there are the demo-start roster (pickle2, TODO 9)
        # STV demos: the sign-on tick can also fall INSIDE the demo's range (stv: 62981 of 83910), so: the first roster line in the file is the sign-on snapshot,
        # and every identity logged at that tick is there from the start
        last = int(self.meta.get('last_tick') or self.meta.get('header_ticks') or (1 << 30))
        sign = self.roster[0][0] if self.roster else None
        segs = [((0 if (r[0] > last or r[0] == sign) else r[0]),) + tuple(r[1:]) for r in self.roster if r[1] == int(ent)]
        if not segs:
            q = next((q for q in self.meta['players'] if q['entity'] == int(ent)), None)
            return [(0, 1 << 30, q['userid'], q['name'], q['steam_id'])] if q else []
        segs.sort()
        return [(a[0], (segs[i + 1][0] if i + 1 < len(segs) else 1 << 30), a[2], a[3], a[4]) for i, a in enumerate(segs)]

    def track(self, ent, t0, t1, hz_ticks=2):
        """resample entity to a regular grid of ticks t0..t1 step hz_ticks (last known value, NaN if stale > 6 ticks or not visible).
        returns dict of arrays: x,y,z,yaw(deg),pitch(deg),hp,cls,team,ping,fresh_age(ticks)"""
        ix = self.ent_rows(ent)
        ix = ix[self.p['state'][ix] == 0]                  # dead-state rows keep moving with hp=1: never count them as alive (CORRECTIONS D12)
        grid = np.arange(t0, t1 + 1, hz_ticks)
        out = {k: np.full(len(grid), np.nan) for k in ['x', 'y', 'z', 'yaw', 'pitch', 'hp', 'cls', 'team', 'ping', 'age']}
        out['tick'] = grid
        if len(ix) == 0:
            return out
        tk = self.p['tick'][ix]
        j = np.searchsorted(tk, grid, side='right') - 1
        ok = (j >= 0)
        jj = np.clip(j, 0, len(ix) - 1)
        age = grid - tk[jj]
        ok &= age <= 6
        rows = ix[jj]
        for k, src in [('x', self.p['x']), ('y', self.p['y']), ('z', self.p['z']), ('yaw', self.yaw_deg), ('pitch', self.p['pitch'] / 100.0), ('hp', self.p['hp']),
                       ('cls', self.p['cls']), ('team', self.p['team']), ('ping', self.p['ping'])]:
            out[k][ok] = src[rows][ok]
        out['age'][ok] = age[ok]
        return out

    def knife_hits(self):
        """all knife damage events, deduplicated: list of dict(tick, att_uid, vic_uid, stab, kill)"""
        d = {}
        for e in self.events:
            if e['type'] == 'hurt' and e['weapon_id'] == 7 and e['attacker_uid'] != e['victim_uid']:
                k = (e['tick'], e['attacker_uid'], e['victim_uid'])
                d[k] = dict(tick=e['tick'], att=e['attacker_uid'], vic=e['victim_uid'], stab=int(e['custom'] == 2), kill=int(e['health'] <= 0))
            elif e['type'] == 'death' and e['weapon_id'] == 7 and e['attacker_uid'] != e['victim_uid']:
                k = (e['tick'], e['attacker_uid'], e['victim_uid'])
                r = d.get(k)
                if r is None:
                    k2 = next((kk for kk in d if kk[1] == k[1] and kk[2] == k[2] and abs(kk[0] - k[0]) <= 2), None)
                    r = d.get(k2) if k2 else None
                if r is None:
                    d[k] = dict(tick=e['tick'], att=e['attacker_uid'], vic=e['victim_uid'], stab=int(e['custom_kill'] == 2), kill=1)
                else:
                    r['kill'] = 1; r['stab'] = max(r['stab'], int(e['custom_kill'] == 2))
        return sorted(d.values(), key=lambda r: r['tick'])

    def deaths(self):
        return [e for e in self.events if e['type'] == 'death']


def exact_ticks(tick, sim):
    """absolute server tick of each update row: tick - jitter, where jitter = (tick - sim) mod 100 resolved around its circular median"""
    d = (tick.astype(np.int64) - (sim.astype(np.int64) % 100)) % 100
    ang = d * (2 * np.pi / 100)
    c0 = (np.angle(np.mean(np.exp(1j * ang))) % (2 * np.pi)) * 100 / (2 * np.pi)
    j = ((d - c0 + 50) % 100) - 50 + c0
    return tick.astype(np.float64) - (j - c0)          # re-centred so the average offset to demo ticks is unchanged


def _exact_track(self, ent, t0, t1, step=4, tick_from=None, tick_to=None):
    """entity resampled to a regular grid of absolute server ticks (t0, t0+step, ...) by linear interpolation between updates (gap <= 6 ticks, else NaN)."""
    ix = self.ent_rows(ent)
    ix = ix[self.p['state'][ix] == 0]
    if tick_from is not None:                           # restrict to one identity segment of the slot (see identity_segments)
        tk = self.p['tick'][ix]
        ix = ix[(tk >= tick_from) & (tk < tick_to)]
    grid = np.arange(t0, t1 + 1, step, dtype=np.float64)
    out = {k: np.full(len(grid), np.nan) for k in ['x', 'y', 'z', 'yaw', 'pitch', 'hp', 'cls', 'team', 'ping']}
    out['tick'] = grid
    if len(ix) < 3:
        return out
    S = exact_ticks(self.p['tick'][ix], self.p['sim'][ix])
    order = np.argsort(S, kind='stable'); ix = ix[order]; S = S[order]
    keep = np.r_[True, np.diff(S) > 0]; ix = ix[keep]; S = S[keep]
    j = np.searchsorted(S, grid)
    lo = np.clip(j - 1, 0, len(S) - 1); hi = np.clip(j, 0, len(S) - 1)
    gap = S[hi] - S[lo]
    ok = (j > 0) & (j < len(S)) & (gap <= 6)
    w = np.where(gap > 0, (grid - S[lo]) / np.where(gap > 0, gap, 1), 0.0)
    for k, src in [('x', self.p['x']), ('y', self.p['y']), ('z', self.p['z'])]:
        v = src[ix].astype(np.float64)
        out[k][ok] = (v[lo] * (1 - w) + v[hi] * w)[ok]
    ya = self.yaw_deg[ix].astype(np.float64)
    dy = ((ya[hi] - ya[lo] + 180) % 360) - 180
    out['yaw'][ok] = ((ya[lo] + dy * w) % 360)[ok]
    pi_ = self.p['pitch'][ix].astype(np.float64) / 100.0
    out['pitch'][ok] = (pi_[lo] * (1 - w) + pi_[hi] * w)[ok]
    for k, src in [('hp', self.p['hp']), ('cls', self.p['cls']), ('team', self.p['team']), ('ping', self.p['ping'])]:
        out[k][ok] = src[ix][np.where(w < .5, lo, hi)][ok]
    return out


FullDemo.exact_track = _exact_track
