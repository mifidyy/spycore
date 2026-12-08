"""Sanity check of the level detector on TEXTBOOK movement (2026-11-26).

Two simulated players on flat ground with TF2's ground movement (friction 4, accelerate 10, stopspeed 100, 66.7 ticks/s, spy 320 u/s):
  'you' (b) tries to stab: circle strafes one way and changes direction now and then, or alternates strafes, closing in
  'him' (a) answers with ONE level's reflex, written straight from the tutorial (DIGEST.md), with a reaction delay:
    0     W at you, S away, never a strafe key
    1     strafes the same world direction as you (he mirrors you: his strafe key is the opposite of yours), keeps you in front
    1i    level 1 who turns the strafe now and then: a few steps sideways, a step forward, then S + the other key (the angle turns)
    3     strafes between two points on his OWN rhythm (direction change every ~0.75 s, not when you change)
    3j    the same, juking (every ~0.35 s)
    4     goes around you: strafes the opposite world direction (his key = yours), W while far so he passes you
    4.1   goes around, then backs off (S) before you can stab, and comes back
    4.2   goes around and keeps widening: S + strafe the whole time, never comes close
    4.3   level 4 who, while you take your circle wide, runs a chord to the inside of it and turns hard alongside you (open 4.3)
Everything after the simulation is the REAL pipeline: cstrafe.engage.pair_engaged (is it a fight?), movement.window_feats / level_of per window,
profiles.fight_row (one level per fight) and profiles.profile (the player's label over several fights). Nothing here is fitted to the detector.

Run: python -m cstrafe.textbook  ->  findings/V4/textbook.json (shown on the Study page, 'Textbook check').
"""
import json, os, zlib
import numpy as np
import pandas as pd
from cstrafe import movement as MV
from cstrafe import engage as E
from cstrafe import profiles as PF
from spycore.paths import FINDINGS

TICK, BLOCK = 0.015, 4
DT = TICK * BLOCK
FRICTION, ACCEL, STOPSPEED = 4.0, 10.0, 100.0
HULL = 48.0                                        # two 24 u half-width hulls touch at 48 u
LEVELS = ['0', '1', '1i', '3', '3j', '4', '4.1', '4.2', '4.3']
EXPECT_FIGHT = {'0': '0', '1': '1', '1i': '1i', '3': '3', '3j': '3j', '4': '4', '4.1': '4.1', '4.2': '4.2', '4.3': '4'}      # 4.3 is a habit: base level 4 plus cuts
EXPECT_LABEL = {'0': '0', '1': '1', '1i': '1 inside', '3': '3', '3j': '3', '4': '4', '4.1': '4.1', '4.2': '4.2', '4.3': '4.3/4'}
OUT = os.path.join(FINDINGS, 'V4', 'textbook.json')


def unit(v):
    n = np.hypot(*v)
    return v / n if n > 1e-9 else np.zeros(2)


def rot(v, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def move(p, v, wish, maxs, fwd=None):
    """one tick of TF2 ground movement (Friction, then CTFGameMovement::WalkMove: Accelerate, |vel| <= maxspeed, backwards <= 0.9 maxspeed; SOURCE_NOTES.md)"""
    sp = np.hypot(*v)
    if sp > 0.1:
        drop = max(sp, STOPSPEED) * FRICTION * TICK
        v = v * max(sp - drop, 0) / sp
    if np.hypot(*wish) > 0:
        cur = float(v @ wish)
        add = maxs - cur
        if add > 0:
            v = v + min(ACCEL * maxs * TICK, add) * wish
    sp = np.hypot(*v)
    if fwd is not None and sp > 100 and v @ fwd < 0 and -(v @ fwd) > 0.9 * maxs:
        v = v + (-(v @ fwd) - 0.9 * maxs) * fwd
    sp = np.hypot(*v)
    if sp > maxs:
        v = v * maxs / sp
    return p + v * TICK, v


class Player:
    def __init__(self, p, maxs):
        self.p, self.v, self.maxs = np.array(p, float), np.zeros(2), maxs
        self.yaw = 0.0
        self.kf = self.ks = 0                      # keys this tick: forward +1 / back -1, left +1 / right -1


def wish_from_keys(yaw, kf, ks):
    f = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))]); l = rot(f, 90)
    return unit(kf * f + ks * l)


class You:
    """the stabber: circle strafes (one key held, W, mouse on him) and changes direction every 1.5-3.5 s, or alternates keys every 0.6-1.4 s"""
    def __init__(self, rng, style):
        self.rng, self.style, self.key, self.t_next = rng, style, rng.choice([-1, 1]), 0.0

    def act(self, t, me, him):
        if t >= self.t_next:
            self.key = -self.key
            self.t_next = t + (self.rng.uniform(1.5, 3.5) if self.style in ('circle', 'wide') else self.rng.uniform(0.6, 1.4))
        d = np.hypot(*(him.p - me.p))
        me.kf = 1 if d > (220 if self.style == 'wide' else 90) else 0           # 'wide': the tutorial's wide circle (stays ~200 u out); otherwise closing in
        me.ks = self.key if d < 280 else 0                 # close in first, then go for the stab


class Him:
    """one level's reflex, reacting to what he saw `delay` seconds ago"""
    def __init__(self, rng, level, delay):
        self.rng, self.lv, self.delay = rng, level, delay
        self.key, self.t_next = rng.choice([-1, 1]), 0.0
        self.phase, self.t_phase, self.t_cycle = None, 0.0, rng.uniform(1.0, 2.0)
        self.chord = None

    def act(self, t, me, you, hist):
        """hist: list of (t, you.p, you.v, his p): he reacts to what he saw `delay` ago (your sideways movement on HIS screen then)"""
        k = max(0, len(hist) - 1 - int(round(self.delay / TICK)))
        _, yp0, yv, mp0 = hist[k]
        lat_you = float(yv @ rot(unit(yp0 - mp0), 90))                                       # t = unit(him -> you) rotated +90 = his LEFT
        yp = yp0 + yv * self.delay                                                          # where he expects you now
        to = yp - me.p; d = float(np.hypot(*to))
        lv = self.lv
        me.kf, me.ks = 0, 0
        me.wish = None
        if lv == '0':
            me.kf = 1 if d > 130 else -1                                                     # always a key: W at you, S away
            return
        if lv in ('3', '3j'):
            if t >= self.t_next:
                self.key = -self.key
                per = 0.75 if lv == '3' else 0.35
                self.t_next = t + per * self.rng.uniform(0.85, 1.15)
            me.ks = self.key
            me.kf = 1 if d > 230 else (-1 if d < 120 else 0)
            return
        # level 1 / 4 family: answer your strafe. He presses left (+1) to move along +t.
        follow = 1 if lv in ('1', '1i') else -1                                             # 1: same world direction as you; 4: the opposite one
        if abs(lat_you) > 60 and not (lv == '1i' and self.phase == 'hold'):
            self.key = follow * int(np.sign(lat_you))
        me.ks = self.key
        if lv in ('1', '1i'):
            me.kf = 1 if d > 220 else (-1 if d < 130 else 0)                                 # strafes towards you, backs off when you get close
            if lv == '1i':
                self._turn_strafe(t, me)
            return
        me.kf = 1 if d > 150 else 0                                                         # level 4: W + strafe until close, so you pass each other
        if lv == '4.1':
            if self.phase is None and t >= self.t_cycle and d < 220:
                self.phase, self.t_phase = 'back', t
            if self.phase == 'back':
                me.kf = -1
                if t - self.t_phase > 0.7:
                    self.phase, self.t_cycle = None, t + self.rng.uniform(0.9, 1.6)
        elif lv == '4.2':
            me.kf = -1 if d < 330 else 0                                                    # S + strafe the whole time: the circle keeps widening
        elif lv == '4.3':
            self._cut(t, me, yp, yv, d)

    def _turn_strafe(self, t, me):
        """turning the strafe (tutorial part 1): sideways, a step forward, then S + the other key: his angle turns ~90 deg"""
        if self.phase is None and t >= self.t_cycle:
            self.phase, self.t_phase = 'turn', t
        if self.phase == 'turn':
            dt = t - self.t_phase
            if dt < 0.12:
                me.kf, me.ks = 1, 0
            elif dt < 0.45:
                me.kf, me.ks = -1, -self.key
            else:
                self.key = -self.key
                self.phase, self.t_phase = 'hold', t
        if self.phase == 'hold':                                                            # keeps strafing at you on the new angle for a moment (2026-11-27: the
            me.kf, me.ks = 0, self.key                                                      # earlier sim snapped straight back to mirroring, so it never looked like level 4)
            if t - self.t_phase > 0.4:
                self.phase, self.t_cycle = None, t + self.rng.uniform(1.2, 2.2)

    def _cut(self, t, me, yp, yv, d):
        """open 4.3: while you circle, run a chord to a point on the inside of your curve, then turn hard to run alongside you"""
        if self.phase is None and t >= self.t_cycle and np.hypot(*yv) > 200 and 130 < d < 330:
            self.phase, self.t_phase = 'chord', t
            self.chord = yp + yv * 0.8                                                      # where you will be: he goes there across the inside
        if self.phase == 'chord':
            me.wish = unit(self.chord - me.p)
            if t - self.t_phase > 0.60:
                self.phase, self.t_phase = 'along', t
        elif self.phase == 'along':
            me.wish = unit(yv)                                                              # the tight turn: alongside you, your way
            if t - self.t_phase > 0.45:
                self.phase, self.t_cycle = None, t + self.rng.uniform(1.6, 2.6)


def simulate(level, seed, delay=0.2, style='circle', secs=12.0, maxs=320.0, aim_lag=0.08, noise=4.0):
    """one fight. Returns block arrays x, y, z, yaw (n, 2) for [him, you] and his keys kf, ks (n,)"""
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi)
    a = Player([0, 0], maxs); b = Player([300 * np.cos(ang), 300 * np.sin(ang)], maxs)
    a.wish = None
    me, him = You(rng, style), Him(rng, level, delay)
    hist = []
    ticks = int(secs / TICK)
    rec = np.full((ticks // BLOCK, 2, 3), np.nan); keys = np.zeros((ticks // BLOCK, 2))
    for i in range(ticks):
        t = i * TICK
        hist.append((t, b.p.copy(), b.v.copy(), a.p.copy()))
        # mouse: each keeps the other in the middle of his screen with a short lag (adjusting)
        for P_, Q_ in ((a, b), (b, a)):
            want = np.degrees(np.arctan2(*(Q_.p - P_.p)[::-1]))
            P_.yaw += ((want - P_.yaw + 180) % 360 - 180) * min(1.0, TICK / aim_lag)
        me.act(t, b, a)
        him.act(t, a, b, hist)
        wa = a.wish if a.wish is not None else wish_from_keys(a.yaw, a.kf, a.ks)
        fa_, fb_ = (np.array([np.cos(np.radians(P_.yaw)), np.sin(np.radians(P_.yaw))]) for P_ in (a, b))
        a.p, a.v = move(a.p, a.v, wa, a.maxs, fa_)
        b.p, b.v = move(b.p, b.v, wish_from_keys(b.yaw, b.kf, b.ks), b.maxs, fb_)
        dd = b.p - a.p; dn = np.hypot(*dd)
        if dn < HULL:                                                                       # bump: push apart, kill the closing speed
            n_ = dd / max(dn, 1e-6); push = (HULL - dn) / 2
            a.p -= n_ * push; b.p += n_ * push
            for P_, s_ in ((a, -1), (b, 1)):
                vn = float(P_.v @ n_) * s_
                if vn < 0:
                    P_.v -= s_ * vn * n_
        if i % BLOCK == 0 and i // BLOCK < len(rec):
            j = i // BLOCK
            for c, P_ in enumerate((a, b)):
                rec[j, c, :2] = P_.p + rng.normal(0, noise, 2)
                rec[j, c, 2] = P_.yaw + rng.normal(0, 1.0)
            if a.wish is not None:                                                          # a free run: write it as keys relative to his facing
                f = np.array([np.cos(np.radians(a.yaw)), np.sin(np.radians(a.yaw))])
                fw, lf = float(a.wish @ f), float(a.wish @ rot(f, 90))
                keys[j] = [np.sign(fw) * (abs(fw) > 0.38), np.sign(lf) * (abs(lf) > 0.38)]
            else:
                keys[j] = [a.kf, a.ks]
    return dict(x=rec[:, :, 0], y=rec[:, :, 1], yaw=rec[:, :, 2], z=np.zeros(rec.shape[:2]), kf=keys[:, 0], ks=keys[:, 1])


def analyse(sim, sid=1, cls=8):
    """the real pipeline on one simulated fight -> engage4-style fight dict (or None if no window counts as a fight)"""
    x, y, z, yaw = sim['x'], sim['y'], sim['z'], sim['yaw']
    r = E.pair_engaged(x[:, 0], y[:, 0], z[:, 0], yaw[:, 0], x[:, 1], y[:, 1], z[:, 1], DT)
    n = len(x)
    starts = np.arange(0, n - E.W + 1, E.STRIDE)
    eng = r[0] if r is not None else np.zeros(len(starts), bool)
    pt = type('PT', (), {})(); pt.A = dict(x=x, y=y, yaw=yaw); pt.block_s = DT
    M = MV.motion(pt, 0, 1)
    ra, rb, cu = MV.reversals(M['lat_a']), MV.reversals(M['lat_b']), MV.corner_cuts(M)
    lv, feats, codes = [], [], []
    for wi, s in enumerate(starts):
        if not eng[wi]:
            codes.append('not a fight')
            continue
        f = MV.window_feats(M, int(s), int(s) + E.W, sim['kf'], sim['ks'], ra, rb, cu)
        c = MV.level_of(f)
        codes.append(c if c is not None else 'no info')
        code = '1' if c == '1i' else c
        lv.append([int(s), E.LEVEL_CODES.index(code) if code in E.LEVEL_CODES else -1, 0.0, 0.0, int(c == '1i'), int(f['cut'] > 0)])
        feats.append(f)
    if not lv:
        return None, codes
    s0, s1 = lv[0][0], lv[-1][0] + E.W
    why = dict(with_=sum(f['with_'] for f in feats), around=sum(f['around'] for f in feats), rev_own=sum(f['rev_own'] for f in feats), passed=bool(any(f['passed'] for f in feats)),
               resets=sum(int(f['reset']) for f in feats), backoff=sum(int(MV.level_of(f) == '4.1') for f in feats), ws_only=sum(int(MV.level_of(f) == '0') for f in feats),
               noinfo=sum(int(MV.level_of(f) is None) for f in feats), widen=sum(int(MV.level_of(f) == '4.2') for f in feats))
    fc = cu[(cu >= s0) & (cu < s1)]
    why['cuts'] = why['cuts_open'] = int(len(fc))
    fi = dict(a=0, b=1, a_name='textbook', b_name='you', t_s=0.0, a_sid=sid, b_sid=0, a_cls=cls, b_cls=8, s0=s0, s1=s1, dur=round((s1 - s0) * DT, 1), windows=lv, outcome='none', real_keys=True, map='', why=why)
    return fi, codes


def run(n_fights=8, delays=(0.12, 0.2, 0.3), styles=('circle', 'wide', 'alternate'), speeds=((320.0, 8), (400.0, 1), (230.0, 6))):
    """every textbook level x reaction delay x your style x class speed; n_fights fights each (one simulated player per cell)"""
    cells, rows = [], []
    sid = 100
    for lv in LEVELS:
        for dl in delays:
            for st in styles:
                for maxs, cls in speeds:
                    sid += 1
                    fights, wins = [], {}
                    for k in range(n_fights):
                        sim = simulate(lv, seed=zlib.crc32(repr((lv, dl, st, maxs, k)).encode()), delay=dl, style=st, maxs=maxs)
                        fi, codes = analyse(sim, sid, cls)
                        for c in codes:
                            wins[str(c)] = wins.get(str(c), 0) + 1
                        if fi is not None:
                            row = PF.fight_row('textbook', k, fi)
                            fights.append(row); rows.append(row)
                    tab = pd.DataFrame(fights)
                    prof = PF.profile(tab, sid, min_fights=1) if len(tab) else dict(label=None, state='none')
                    modes = tab['mode'].fillna('none').value_counts().to_dict() if len(tab) else {}
                    cells.append(dict(level=lv, delay=dl, style=st, speed=maxs, cls=cls, fights=len(fights), modes=modes, windows=wins,
                                      label=prof.get('label'), state=prof.get('state'), cuts=int(tab['w_cuts'].sum()) if len(tab) else 0,
                                      minutes=round(float(tab['dur'].sum()) / 60, 2) if len(tab) else 0.0,
                                      ok_fight=round(sum(v for m, v in modes.items() if m == EXPECT_FIGHT[lv]) / max(len(fights), 1), 2),
                                      ok_label=prof.get('label') == EXPECT_LABEL[lv]))
    return cells


def example_paths(seed=7):
    """one 12 s fight per level for the page: positions every block (rounded) and the window levels"""
    out = {}
    for lv in LEVELS:
        sim = simulate(lv, seed=seed, style='wide' if lv == '4.3' else 'circle')
        fi, codes = analyse(sim)
        out[lv] = dict(a=np.round(np.stack([sim['x'][:, 0], sim['y'][:, 0]], 1)).astype(int).tolist(), b=np.round(np.stack([sim['x'][:, 1], sim['y'][:, 1]], 1)).astype(int).tolist(),
                       codes=codes, stride=E.STRIDE, w=E.W, mode=PF.fight_row('x', 0, fi)['mode'] if fi else None, cuts=fi['why']['cuts'] if fi else 0)
    return out


def summary(cells):
    by = {}
    for c in cells:
        g = by.setdefault(c['level'], dict(cells=0, label_ok=0, fight_ok=0.0, labels={}))
        g['cells'] += 1; g['label_ok'] += int(c['ok_label']); g['fight_ok'] += c['ok_fight']
        g['labels'][str(c['label'])] = g['labels'].get(str(c['label']), 0) + 1
    for g in by.values():
        g['fight_ok'] = round(g['fight_ok'] / g['cells'], 2)
    return by


def main():
    PF.load_table()                                       # sets the per-class 4.3 cut-rate thresholds from the real corpus
    cells = run()
    res = dict(note='simulated textbook movement through the real level pipeline; see cstrafe/textbook.py', cut_rate=dict(PF.CUT_RATE), cells=cells, by_level=summary(cells), examples=example_paths(),
               expect_fight=EXPECT_FIGHT, expect_label=EXPECT_LABEL)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'))
    for lv, g in res['by_level'].items():
        print('%-4s label ok %2d/%2d  fight ok %.2f  labels %s' % (lv, g['label_ok'], g['cells'], g['fight_ok'], g['labels']))


if __name__ == '__main__':
    main()
