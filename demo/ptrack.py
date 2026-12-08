"""Canonical per-player track store: the ONE table every analysis, the viewer and the models read.

For one demo: a dense grid of server ticks (step = block_for(tick_s) ticks, ~0.06 s: 4 ticks at 66 tick, 12 at 200 tick) x player columns, with
  x,y,z,yaw,pitch,hp,cls,team,ping          interpolated on true server ticks (alive rows only; dead-state rows are never used, D12)
  kf,ks,kmg                                  movement keys decoded from motion (forward/side in {-1,0,1}, margin = confidence in units)
  rkf,rks,atk,duck,jump                      REAL inputs, only for the recording player (NaN elsewhere)
A column is one (entity slot, identity segment): slots are reused by reconnecting players, so identity comes from the roster, not from the entity id.
Cached to demo/data/ptrack/<stem>.npz.   usage: python -m demo.ptrack [--workers 6] [--limit N] [--force]
"""
import argparse, json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from demo.fulldata import FullDemo, FULL, TICK
from demo.decode_keys import decode_blocks, block_for, CLASS_SPEED, COMBOS
from spycore.paths import DATA

OUT = os.path.join(DATA, 'ptrack')
FIELDS = ['x', 'y', 'z', 'yaw', 'pitch', 'hp', 'cls', 'team', 'ping', 'kf', 'ks', 'kmg', 'rkf', 'rks', 'atk', 'duck', 'jump']
MIN_ALIVE_ROWS = 40                 # a column needs >= ~1 s of alive samples
STEAM_BASE = 76561197960265728


def sid64(s):
    """'[U:1:n]' -> SteamID64 string; '' for bots / unknown"""
    try:
        if s.startswith('[U:1:'):
            return str(int(s[5:-1]) + STEAM_BASE)
        if s.isdigit():
            return s
    except Exception:  # noqa
        pass
    return ''


def _segments(d, ent):
    """identity segments of a slot, adjacent equal identities merged -> [(t_from, t_to, uid, name, sid)]"""
    segs = d.identity_segments(ent)
    out = []
    for a in segs:
        if out and out[-1][2] == a[2] and out[-1][4] == a[4]:
            out[-1] = (out[-1][0], a[1], a[2], a[3], a[4])
        else:
            out.append(a)
    return out


def find_recorder_ent(d):
    """entity of the recording player: by header nick, else the entity whose view yaw follows the usercmd yaw"""
    if len(d.uc['tick']) == 0:
        return None
    if d.pov_ent is not None:
        return d.pov_ent
    ut, uy = d.uc['tick'].astype(float), d.uc['yaw']
    best, be = None, 1e9
    for ent in d._idx:
        ix = d.ent_rows(ent)
        if len(ix) < 200:
            continue
        pt, py = d.p['tick'][ix].astype(float), d.yaw_deg[ix]
        j = np.clip(np.searchsorted(ut, pt), 0, len(ut) - 1)
        dy = np.abs(((py - uy[j] + 180) % 360) - 180)
        dy = dy[np.abs(ut[j] - pt) <= 8]
        if len(dy) > 100 and np.median(dy) < be:
            best, be = ent, float(np.median(dy))
    return best if be < 8 else None


def _real_block_keys(d, grid, off, BLOCK):
    """real recorder inputs per grid block [t+off, t+off+BLOCK) in demo ticks -> kf, ks (sign of mean), atk, duck, jump (any)"""
    u = d.uc
    ut = u['tick'].astype(np.int64)
    n = len(grid)
    j0 = np.searchsorted(ut, grid + off, 'left'); j1 = np.searchsorted(ut, grid + off + BLOCK, 'left')
    sf, ss = np.sign(u['fwd']), np.sign(u['side'])
    cf, cs = np.r_[0, np.cumsum(sf)], np.r_[0, np.cumsum(ss)]
    cnt = (j1 - j0).astype(float)
    ok = cnt > 0
    kf = np.where(ok, np.rint(np.divide(cf[j1] - cf[j0], cnt, out=np.zeros(n), where=ok)), np.nan)
    ks = np.where(ok, np.rint(np.divide(cs[j1] - cs[j0], cnt, out=np.zeros(n), where=ok)), np.nan)
    b = u['btn'].astype(np.int64)
    out = [kf, ks]
    for bit in (0, 2, 1):                                   # attack, duck, jump
        c = np.r_[0, np.cumsum((b >> bit) & 1)]
        out.append(np.where(ok, ((c[j1] - c[j0]) > 0).astype(float), np.nan))
    return out


def build(stem, force=False):
    try:
        return _build(stem, force)
    except Exception as e:  # noqa  one bad demo must not stop the batch
        return stem, 'error: %s: %s' % (type(e).__name__, str(e)[:120])


def _build(stem, force=False):
    path = os.path.join(OUT, stem + '.npz')
    if os.path.exists(path) and not force:
        return stem, 'cached'
    d = FullDemo(stem)
    if len(d.p) < 100:
        return stem, 'empty'
    t_lo, t_hi = int(d.p['tick'].min()) + 8, int(d.p['tick'].max()) - 8
    if t_hi - t_lo < 200:
        return stem, 'short'
    BLOCK = block_for(d.tick_s)
    grid = np.arange(t_lo, t_hi + 1, BLOCK, dtype=np.int64)
    n = len(grid)
    cols, A = [], {k: [] for k in FIELDS}
    rec_ent = find_recorder_ent(d)
    for ent in sorted(d._idx):
        for (a, b, uid, name, st) in (_segments(d, ent) or [(0, 1 << 30, -1, '', '')]):
            T = d.exact_track(ent, t_lo, t_hi, BLOCK, a, b)
            alive = np.isfinite(T['x'])
            if alive.sum() < MIN_ALIVE_ROWS:
                continue
            cl = int(np.nanmedian(T['cls']))
            M = CLASS_SPEED.get(cl, 320.0)
            best, bc, mg = decode_blocks(T['x'], T['y'], T['yaw'], M, tick=d.tick_s, block=BLOCK)
            kf = np.full(n, np.nan, np.float32); ks = np.full(n, np.nan, np.float32); kg = np.full(n, np.nan, np.float32)
            ok = best >= 0
            cf = np.array([c[0] for c in COMBOS], np.float32); cs = np.array([c[1] for c in COMBOS], np.float32)
            kf[:-1][ok] = cf[best[ok]]; ks[:-1][ok] = cs[best[ok]]; kg[:-1][ok] = mg[ok]
            for k in ['x', 'y', 'z', 'yaw', 'pitch', 'hp', 'cls', 'team', 'ping']:
                A[k].append(T[k].astype(np.float32))
            A['kf'].append(kf); A['ks'].append(ks); A['kmg'].append(kg)
            for k in ['rkf', 'rks', 'atk', 'duck', 'jump']:
                A[k].append(np.full(n, np.nan, np.float32))
            cols.append(dict(ent=int(ent), uid=int(uid), name=name, sid=sid64(st), cls=cl, team=int(np.nanmedian(T['team'])),
                             n_alive=int(alive.sum()), t_from=int(a), t_to=int(min(b, t_hi + 1)), recorder=bool(rec_ent is not None and ent == rec_ent)))
    if not cols:
        return stem, 'nocols'
    out = {k: np.stack(v, 1) for k, v in A.items()}
    key_off, agree, agree_hard = None, None, None
    ri = [i for i, c in enumerate(cols) if c['recorder']]
    if ri and len(d.uc['tick']):
        # align real usercmds to the decoded blocks: pick the demo-tick offset with the best agreement on the recorder's own column
        best_o, best_a = 0, -1
        r0 = ri[0]
        for off in range(-10 * BLOCK, 5 * BLOCK + 1):
            rk = _real_block_keys(d, grid, off, BLOCK)
            m = np.isfinite(rk[0]) & np.isfinite(out['kf'][:, r0]) & np.isfinite(rk[1])
            if m.sum() < 100:
                continue
            a = np.mean((rk[0][m] == out['kf'][m, r0]) & (rk[1][m] == out['ks'][m, r0]))
            if a > best_a:
                best_o, best_a = off, a
        rk = _real_block_keys(d, grid, best_o, BLOCK)
        for c in ri:
            for k, v in zip(['rkf', 'rks', 'atk', 'duck', 'jump'], rk):
                seg = np.isfinite(out['x'][:, c])
                out[k][:, c] = np.where(seg, v, np.nan)
        key_off, agree = best_o, float(best_a)
        r = ri[0]
        m = np.isfinite(rk[0]) & np.isfinite(out['kf'][:, r]) & (out['kmg'][:, r] >= 6)
        agree_hard = float(np.mean((rk[0][m] == out['kf'][m, r]) & (rk[1][m] == out['ks'][m, r]))) if m.sum() else None
        # real attack-press edges (grid-time ticks) for the recorder
        u = d.uc; a = (u['btn'].astype(np.int64) & 1).astype(bool)
        edge = np.flatnonzero(a & ~np.r_[False, a[:-1]])
        press_ticks = (u['tick'][edge].astype(np.int64) - best_o)
    else:
        press_ticks = np.zeros(0, np.int64)
    meta = dict(stem=stem, map=d.meta.get('map'), nick=d.meta.get('nick'), tick_s=d.tick_s, block=BLOCK, t_lo=t_lo, t_hi=t_hi, rec_col=(ri[0] if ri else None),
                key_off=key_off, key_agree=agree, key_agree_distinguishable=agree_hard, cols=cols)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(path, grid=grid, press_ticks=press_ticks, meta=np.array(json.dumps(meta)), **{k: v.astype(np.float32) for k, v in out.items()})
    return stem, 'ok'


class PT:
    """loaded track store of one demo. arrays A[field] are (n_blocks, n_cols); `cols` describes the columns."""

    def __init__(self, stem):
        z = np.load(os.path.join(OUT, stem + '.npz'), allow_pickle=False)
        self.stem = stem
        self.meta = json.loads(str(z['meta']))
        self.cols = self.meta['cols']
        self.grid = z['grid']
        self.press_ticks = z['press_ticks']
        self.A = {k: z[k] for k in FIELDS}
        self.block_s = self.meta['block'] * self.meta['tick_s']

    def col(self, sid=None, name=None):
        for i, c in enumerate(self.cols):
            if (sid and c['sid'] == sid) or (name and c['name'] == name):
                return i
        return None

    @property
    def rec(self):
        return self.meta['rec_col']

    def time_s(self):
        return (self.grid - self.grid[0]) * self.meta['tick_s']


def stems():
    return sorted(os.listdir(FULL))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    ss = stems()
    if a.limit:
        ss = ss[:a.limit]
    os.makedirs(OUT, exist_ok=True)
    stats = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (s, st) in enumerate(ex.map(build, ss, [a.force] * len(ss), chunksize=2)):
            stats[st] = stats.get(st, 0) + 1
            if i % 25 == 0:
                print(i, st, flush=True)
    print(stats)


if __name__ == '__main__':
    main()
