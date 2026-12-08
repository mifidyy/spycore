"""ENGAGEMENT: when is a player actually fighting an enemy, and which level is he playing then?   (Definitions: GLOSSARY.md)

A level is a habit of how someone moves when an enemy is coming for him. It can only be read when he REACTS to that enemy: if he has not noticed him, or is busy with someone else,
his movement says nothing about how he handles a circle strafer. So every window of 1.5 s (25 blocks of 0.06 s, stride 0.5 s) is tested per (subject a, enemy b):

  close      both alive, distance < 350 u (a spy in it) or 600 u (two non-spies: any 1v1, TODO 16), |dz| < 150 u for >= 90 % of the window
  tracking   a's view is within 50 deg of b on >= 60 % of blocks, AND a's view turning follows the bearing to b (Pearson r > 0.25 between his turn rate and the bearing rate)
             -- when the bearing hardly moves (< 20 deg/s) the correlation cannot be judged and the aim share alone counts
  => the window is ENGAGED with the enemy he tracks best (so 'fighting someone else' is not counted against you, but is kept for his profile against everyone)

'People sometimes just do weird stuff' -> windows are dropped (and counted) when: hp <= 30 % of the class maximum (afraid), he took damage from SOMEONE ELSE < 1 s before
the window (flinch; damage from the enemy he fights is part of the fight), he is within 32 u of a wall for >= 50 % of the window (touching it: the wall moves him, not his habit),
he jumped (a hump > 30 u above the lowest point before and after; stairs do not count), or it is < 1 s after a real (re)spawn (a gap > 1 s or a teleport; visibility flicker is not a spawn).
A FIGHT = engaged windows against the same enemy with gaps <= 1 s, lasting >= 2 s.
STRICTER (2026-11-27, user: 'rather use less data than trash data'): a window also needs
  mutual     the enemy is aiming at him too (>= MUTUAL_AIM of blocks within AIM_MAX deg): two people fighting each other, not one watching another walk by
  alone      no third player near: no other enemy of his within CROWD_D of him and none of his teammates within CROWD_D of the enemy on >= CROWD_FRAC of the window
and a fight needs to get close (closest distance <= CLOSE_SPY / CLOSE_RANGED) and to show a level in >= READ_MIN of its windows (at least 2).
LEVEL per window (v4): from how he moves relative to the enemy's strafe (cstrafe/movement.py: with you = level 1, around you = level 4, own rhythm = level 3 ...);
each fight keeps the summed features ('why') so the app can say why. v3 (closing speed = level 1, moving away = level 4) is kept as level_of_window for the old bot data.
usage: python -m cstrafe.engage [--workers 7]  -> demo/data/engage4/<stem>.json
"""
from demo.blacklist import blocked
import argparse, json, os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import demo.ptrack as P
import demo.pairs as PR
import demo.mapgeo as G
import demo.pstate as PS
from demo.corpus import events_of
from cstrafe.levels import victim_level
from cstrafe import movement as MV
from spycore.paths import DATA

OUT = os.path.join(DATA, 'engage4')       # v4 (2026-11-26); v3 output stays in demo/data/engage
W, STRIDE = 25, 8
D_MAX, DZ_MAX = 350.0, 150.0
D_MAX_RANGED = 600.0      # TODO 16 (any 1v1): two non-spies circle-strafe each other at mid range (rockets, pipes, scatterguns); a spy is involved -> knife range (D_MAX)


def d_max_for(cls_a, cls_b):
    """how close two players must stay for a window to count as fighting: knife range when a spy is in it, mid range otherwise"""
    return D_MAX if 8 in (int(cls_a), int(cls_b)) else D_MAX_RANGED
AIM_MAX, AIM_FRAC, CORR_MIN, BR_STATIC = 50.0, 0.6, 0.25, 20.0
MAXHP = {1: 125, 2: 125, 3: 200, 4: 175, 5: 150, 6: 300, 7: 175, 8: 125, 9: 125}
LEVEL_CODES = ['0', '1', '3', '3j', '4', '4.1', 'mixed', 'still', '4.2']      # 'still' = standing (>= 60 % of the window without keys): not a level. '4.2' appended last (2026-11-26) so old indices keep their meaning
DROP = ['afraid', 'flinch', 'wall', 'jump', 'spawn', 'charge', 'one-sided', 'crowd']
FIGHT_DROP = ['far', 'no read']
MUTUAL_AIM, CROWD_D, CROWD_FRAC = 0.5, 300.0, 0.3
CLOSE_SPY, CLOSE_RANGED, READ_MIN = 200.0, 350.0, 0.4      # charge: a Demoknight shield charge (forced straight run, no strafe; TODO 5)
CHARGE_FRAC = 0.1
WALL_D, WALL_FRAC = 32.0, 0.5         # v3: 48 u on 40 % (a 128 u hallway counted as 'wall')
JUMP_MIN = 30.0                      # u above the lowest point before AND after (v3: any 60 u height change, so stairs counted)
FIGHT_MIN_S = 2.0                    # v3: 3 s (pub fights with a spy are short)


def sliding(a, w, stride):
    n = len(a)
    if n < w:
        return np.zeros((0, w))
    idx = np.arange(0, n - w + 1, stride)
    return a[idx[:, None] + np.arange(w)[None]]


def pearson_rows(x, y):
    xm = x - x.mean(1, keepdims=True); ym = y - y.mean(1, keepdims=True)
    den = np.sqrt((xm ** 2).sum(1) * (ym ** 2).sum(1))
    return np.where(den > 1e-9, (xm * ym).sum(1) / np.maximum(den, 1e-9), 0.0)


def level_of_window(kf, ks, vr, dt):
    """tutorial level from a's keys and closing speed over the window (same rules as cstrafe.levels.victim_level; features over the last 17 blocks, reversals over the last 21)"""
    k_f, k_s = kf[-17:], ks[-17:]
    ok = np.isfinite(k_f) & np.isfinite(k_s)
    n_obs = int(ok.sum())
    if n_obs < 12:
        return None
    nz = ks[-21:][np.isfinite(ks[-21:]) & (ks[-21:] != 0)]
    r = dict(v_obs=n_obs, v_strafe=float(np.mean(np.abs(k_s[ok]) == 1)), v_still=float(np.mean((k_f[ok] == 0) & (k_s[ok] == 0))),
             v_rev=int(np.sum(nz[1:] != nz[:-1])) if len(nz) > 1 else 0, v_vr_1s=float(np.nanmean(vr[-17:])), v_vr_first=float(np.nanmean(vr[-17:-9])), v_vr_second=float(np.nanmean(vr[-9:])))
    if not np.isfinite(r['v_vr_1s']):
        return None
    if r['v_still'] >= 0.6:
        return 'still'
    return victim_level(r)


def turns_strafe(kf, ks, vx, vy):
    """'turning the strafe' (reset, tutorial part 1) somewhere in the window: the '1 inside' marker"""
    from cstrafe.episodes import find_resets
    return len(find_resets(kf, ks, vx, vy)) > 0


def level_with_inside(kf, ks, vr, vx, vy, dt):
    """level_of_window plus the '1i' variant: level 1 AND he turned the strafe in the window (display only; LEVEL_CODES stay fixed for the bot)"""
    lvl = level_of_window(kf, ks, vr, dt)
    if lvl == '1' and turns_strafe(kf, ks, vx, vy):
        return '1i'
    return lvl


def spawn_counter(x, y, alive):
    """blocks since (re)spawn. Visibility flicker (gaps of <= 1 s without a teleport) does NOT restart it; a gap > 1 s or a jump > 400 u does.
    (v3 restarted it on every NaN block: short gaps are constant in pub demos, so ~50k windows were wrongly dropped as 'spawn'.)"""
    n = len(alive)
    since = np.zeros(n, int); c = 0; gap = 999; lx = ly = np.nan
    for i in range(n):
        if alive[i]:
            if gap > 0 and (gap > 17 or (np.isfinite(lx) and np.hypot(x[i] - lx, y[i] - ly) > 400)):
                c = 0
            c += 1; gap = 0; lx, ly = x[i], y[i]
        else:
            gap += 1
        since[i] = c if alive[i] else 0
    return since


def jump_hump(z):
    """per window row: highest point above BOTH the lowest point before and after it (a jump); stairs and slopes give ~0"""
    zz = np.where(np.isfinite(z), z, np.nan)
    out = np.zeros(len(zz))
    for k, r in enumerate(zz):
        if not np.isfinite(r).any():
            continue
        r = MV.fill_short(r, 25)
        r = np.where(np.isfinite(r), r, np.nanmin(r))
        lo_b = np.minimum.accumulate(r); lo_a = np.minimum.accumulate(r[::-1])[::-1]
        out[k] = float(np.max(r - np.maximum(lo_b, lo_a)))
    return out


def pair_engaged(xa, ya, za, yawa, xb, yb, zb, dt, dmax=D_MAX):
    """which windows (starts 0, STRIDE, ...) a is fighting b in: close (>= 90 % within D_MAX, |dz| < DZ_MAX), aiming at him (>= AIM_FRAC of blocks within AIM_MAX deg)
    and following him with the mouse (yaw rate correlates with the bearing rate, or b hardly moves across his screen). None = never close."""
    dx, dy = xb - xa, yb - ya
    d = np.hypot(dx, dy); dz = zb - za
    if not np.isfinite(d).any() or np.nanmin(d) > dmax:
        return None
    close = (np.isfinite(d) & (d < dmax) & (np.abs(dz) < DZ_MAX)).astype(float)
    fc = sliding(close, W, STRIDE).mean(1)
    if not (fc >= 0.9).any():
        return None
    brg = np.degrees(np.arctan2(dy, dx))
    aim = PR.wrap(yawa - brg)
    aimw = np.abs(sliding(np.where(np.isfinite(aim), aim, 999.0), W, STRIDE))
    frac_aim = (aimw < AIM_MAX).mean(1)
    br = np.r_[np.nan, PR.wrap(np.diff(brg)) / dt]
    yr = np.r_[np.nan, PR.wrap(np.diff(yawa)) / dt]
    fin = np.isfinite(br) & np.isfinite(yr)
    brw = sliding(np.where(fin, br, 0.0), W, STRIDE)[:, 1:]; yrw = sliding(np.where(fin, yr, 0.0), W, STRIDE)[:, 1:]
    corr = pearson_rows(brw, yrw)
    bmov = np.abs(brw).mean(1)
    eng = (fc >= 0.9) & (frac_aim >= AIM_FRAC) & ((corr > CORR_MIN) | (bmov < BR_STATIC))
    return eng, frac_aim, corr, d


def demo_windows(stem):
    """v4 (2026-11-26): guards fixed (spawn = real respawn, flinch = damage from SOMEONE ELSE, jump = a real hump, wall = touching), fights >= 2 s,
    level per window from movement relative to the enemy (cstrafe.movement), with the features kept so the app can say WHY."""
    pt = P.PT(stem)
    A, dt, n = pt.A, pt.block_s, len(pt.grid)
    m = len(pt.cols)
    if n < W + 2 or blocked(pt.meta['map']):
        return dict(stem=stem, fights=[], drops={}, windows=0, version=4)
    ev = events_of(stem, pt)
    geo = G.geo(pt.meta['map']) if pt.meta['map'] else None
    t_lo, step = pt.meta['t_lo'], pt.meta['block']
    dmg = {}                                                  # col -> [(block, attacker)]
    for e in ev:
        if e['type'] == 'hurt' and e['vic'] >= 0:
            dmg.setdefault(e['vic'], []).append((int(round((e['tick'] - t_lo) / step)), e['att']))
    deaths = [(int(round((e['tick'] - t_lo) / step)), e['att'], e['vic'], e['stab']) for e in ev if e['type'] == 'death' and e['vic'] >= 0]
    team = np.array([c['team'] for c in pt.cols])
    drops = {k: 0 for k in DROP + FIGHT_DROP}
    PSB = PS.blocks(pt)
    charging = PSB['charging'] > 0                                # (n, m): TF_COND_SHIELD_CHARGE
    chg_w = {c: sliding(charging[:, c].astype(float), W, STRIDE).mean(1) >= CHARGE_FRAC for c in range(m)}
    wall = {}
    cand = {}
    starts = np.arange(0, n - W + 1, STRIDE)
    if len(starts) == 0:
        return dict(stem=stem, fights=[], drops={}, windows=0, version=4)
    filled = {}
    for a in range(m):
        if pt.cols[a]['cls'] in MAXHP:
            filled[a] = (MV.fill_short(A['x'][:, a]), MV.fill_short(A['y'][:, a]), MV.fill_short(A['z'][:, a]), MV.fill_yaw(A['yaw'][:, a]))
    near_en = {}                                             # col -> per block: how many enemies are within CROWD_D of him
    for a in filled:
        c = np.zeros(n, int)
        for b in filled:
            if b != a and team[b] != team[a]:
                dd = np.hypot(filled[b][0] - filled[a][0], filled[b][1] - filled[a][1])
                c += (np.isfinite(dd) & (dd < CROWD_D)).astype(int)
        near_en[a] = c
    aim_of = {}                                              # (a, b) -> per window: share of blocks a aims within AIM_MAX of b

    def aim_share(a, b):
        if (a, b) not in aim_of:
            xa_, ya_, _, yw_ = filled[a]; xb_, yb_, _, _ = filled[b]
            ai = PR.wrap(yw_ - np.degrees(np.arctan2(yb_ - ya_, xb_ - xa_)))
            aim_of[(a, b)] = (np.abs(sliding(np.where(np.isfinite(ai), ai, 999.0), W, STRIDE)) < AIM_MAX).mean(1)
        return aim_of[(a, b)]
    for a in range(m):
        ca = pt.cols[a]
        if a not in filled:
            continue
        xa, ya, za, yawa = filled[a]
        alive = np.isfinite(xa)
        if alive.sum() < W * 2:
            continue
        hp = A['hp'][:, a]
        hp_ok = np.nanmax(hp) <= 350 if np.isfinite(hp).any() else False
        since = spawn_counter(xa, ya, alive)
        jump = jump_hump(sliding(za, W, STRIDE)) > JUMP_MIN
        if geo is not None:
            wd = geo.wall_dist(xa, ya, za, 300.0)
            wall[a] = wd
            near_wall = (sliding(np.where(np.isfinite(wd), wd, 999.0), W, STRIDE) < WALL_D).mean(1) >= WALL_FRAC
        else:
            near_wall = np.zeros(len(starts), bool)
        with np.errstate(all='ignore'):
            hpf = (np.nanmin(sliding(hp, W, STRIDE), 1) / MAXHP[ca['cls']]) <= 0.3 if hp_ok else np.zeros(len(starts), bool)
        spawn = (since[starts + W - 1] - W) < 17
        for b in range(m):
            if b not in filled or team[b] == ca['team'] or b == a:
                continue
            xb, yb, zb, _ = filled[b]
            r = pair_engaged(xa, ya, za, yawa, xb, yb, zb, dt, d_max_for(ca['cls'], pt.cols[b]['cls']))
            if r is None:
                continue
            eng, frac_aim, corr, d = r
            if not eng.any():
                continue
            mutual = aim_share(b, a) >= MUTUAL_AIM
            dab = np.hypot(xb - xa, yb - ya); cab = (np.isfinite(dab) & (dab < CROWD_D)).astype(int)
            crowd = sliding(((near_en[a] - cab) + (near_en[b] - cab) > 0).astype(float), W, STRIDE).mean(1) >= CROWD_FRAC
            flinch = np.zeros(len(starts), bool)
            for b0, att in dmg.get(a, []):
                if att != b:                                   # damage from the enemy he is fighting is part of the fight
                    flinch |= (starts >= b0) & (starts <= b0 + 17)
            for wi in np.flatnonzero(eng):
                s = int(starts[wi])
                score = frac_aim[wi] + 0.5 * max(corr[wi], 0.0) - np.nanmean(d[s:s + W]) / 1000.0
                if (a, s) not in cand or score > cand[(a, s)][0]:
                    cand[(a, s)] = (score, b, float(frac_aim[wi]), float(corr[wi]), bool(jump[wi]), bool(near_wall[wi]), bool(hpf[wi]), bool(flinch[wi]), bool(spawn[wi]), bool(chg_w[a][wi] or chg_w[b][wi]),
                                    not bool(mutual[wi]), bool(crowd[wi]))
    wins = {}
    for (a, s), (score, b, fa, co, jmp, nw, hpf_, fl, sp, cg, one, crw) in cand.items():
        flags = [('afraid', hpf_), ('flinch', fl), ('wall', nw), ('jump', jmp), ('spawn', sp), ('charge', cg), ('one-sided', one), ('crowd', crw)]
        bad = [k for k, v in flags if v]
        if bad:
            drops[bad[0]] += 1
            continue
        wins.setdefault((a, b), []).append((s, fa, co))
    fights = []
    for (a, b), L in wins.items():
        L.sort()
        runs, cur = [], [L[0]]
        for w_ in L[1:]:
            if w_[0] - cur[-1][0] <= STRIDE * 3:
                cur.append(w_)
            else:
                runs.append(cur); cur = [w_]
        runs.append(cur)
        M = None
        for r in runs:
            s0, s1 = r[0][0], r[-1][0] + W
            if (s1 - s0) * dt < FIGHT_MIN_S:
                continue
            if M is None:
                M = MV.motion(pt, a, b); M['wall_a'] = wall.get(a); ra, rb = MV.reversals(M['lat_a']), MV.reversals(M['lat_b']); cu = MV.corner_cuts(M)
                real = pt.cols[a]['recorder']
                kfa = A['rkf'][:, a] if real else A['kf'][:, a]; ksa = A['rks'][:, a] if real else A['ks'][:, a]
            lv = []; feats = []
            for (s, fa, co) in r:
                f = MV.window_feats(M, s, s + W, kfa, ksa, ra, rb, cu)
                lvl = MV.level_of(f)
                code = '1' if lvl == '1i' else lvl
                # [start, level index (-1 = no information), aim share, turn correlation, turned the strafe (1 inside), cut the corner (4.3)]
                lv.append([s, LEVEL_CODES.index(code) if code in LEVEL_CODES else -1, round(fa, 2), round(co, 2), int(lvl == '1i'), int(f['cut'] > 0)])
                feats.append(f)
            with np.errstate(all='ignore'):
                dmin_f = float(np.nanmin(M['d'][s0:s1])) if np.isfinite(M['d'][s0:s1]).any() else 1e9
            if dmin_f > (CLOSE_SPY if 8 in (int(pt.cols[a]['cls']), int(pt.cols[b]['cls'])) else CLOSE_RANGED):
                drops['far'] += 1                                              # never came close: circling at a distance, not a fight to read
                continue
            nread = sum(1 for w_ in lv if w_[1] >= 0 and LEVEL_CODES[w_[1]] not in ('mixed', 'still'))
            if nread < 2 or nread < READ_MIN * len(lv):
                drops['no read'] += 1                                          # mostly no level to see (standing, nobody strafing, half-half): less data, not trash
                continue
            out = None
            for (db, att, vic, stab) in deaths:
                if s0 - 4 <= db <= s1 + 25:
                    if vic == a and att == b:
                        out = 'lost'
                    elif vic == b and att == a:
                        out = 'won'
                    if out:
                        break
            why = dict(with_=sum(f['with_'] for f in feats), around=sum(f['around'] for f in feats), rev_own=sum(f['rev_own'] for f in feats),
                       passed=bool(any(f['passed'] for f in feats)), resets=sum(int(f['reset']) for f in feats), backoff=sum(int(MV.level_of(f) == '4.1') for f in feats),
                       ws_only=sum(int(MV.level_of(f) == '0') for f in feats), noinfo=sum(int(MV.level_of(f) is None) for f in feats),
                       widen=sum(int(MV.level_of(f) == '4.2') for f in feats))
            fc = cu[(cu >= s0) & (cu < s1)]                                   # 4.3: distinct corner cuts in this fight, and how many were in the open (no wall within 64 u)
            why['cuts'] = int(len(fc))
            if len(fc) and geo is not None:
                wd = geo.wall_dist(M['x_a'][fc], M['y_a'][fc], filled[a][2][fc], 300.0)
                why['cuts_open'] = int(np.sum(~(np.isfinite(wd) & (wd < 64))))
            else:
                why['cuts_open'] = int(len(fc))
            fights.append(dict(a=a, b=b, a_name=pt.cols[a]['name'], b_name=pt.cols[b]['name'], t_s=round(s0 * dt, 1), a_sid=pt.cols[a]['sid'], b_sid=pt.cols[b]['sid'], a_cls=pt.cols[a]['cls'], b_cls=pt.cols[b]['cls'], s0=s0, s1=s1, dur=round((s1 - s0) * dt, 1), windows=lv, outcome=out or 'none',
                               real_keys=bool(pt.cols[a]['recorder']), map=pt.meta['map'], why=why))
    annotate_exchanges(pt, fights, PSB)
    return dict(stem=stem, fights=fights, drops=drops, windows=len(cand), version=4)


def annotate_exchanges(pt, fights, states=None):
    """Evaluate the motion actually visible inside each already admitted fight."""
    if blocked(pt.meta['map']) or not fights:
        return
    dt = pt.block_s
    if states is None and PS.available(pt.stem):
        states = PS.blocks(pt)
    for fight in fights:
        a, b = fight['a'], fight['b']
        s, e = fight['s0'], fight['s1']
        why = fight.setdefault('why', {})
        why.pop('retreat_links', None)
        for side, col in (('a', a), ('b', b)):
            fight[side + '_cls'] = class_in_fight(pt, col, s, e)
        p, valid = MV.pair_exchange(pt, a, b, s, e, states)
        mirrors, arcs = MV.exchange_masks(p, valid, dt)
        evidence = MV.retreat_spans(p, valid, dt, arcs)
        why['exchange'] = dict(mirror=round(float(mirrors.sum() * dt), 4),
                               orbit=round(float(arcs.sum() * dt), 4),
                               responses=len(MV.mirror_responses(p, mirrors, dt)),
                               retreats=[[s + i, s + j, s + k] for i, j, k in evidence])


def class_in_fight(pt, col, start, end):
    cls = pt.A['cls'][start:end, col]
    observed = cls[np.isfinite(cls) & (cls >= 1) & (cls <= 9)]
    return int(np.bincount(observed.astype(int)).argmax()) if len(observed) else pt.cols[col]['cls']


def refresh_exchanges(stem):
    """Upgrade the stored evidence without rerunning encounter admission."""
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    path = Path(OUT) / (stem + '.json')
    data = json.loads(path.read_text())
    if not data['fights']:
        return stem, 0, ''
    try:
        pt = P.PT(stem)
    except FileNotFoundError:
        return stem, len(data['fights']), 'missing tracks'
    if not blocked(pt.meta['map']):
        data['fights'] = [f for f in data['fights'] if not f.get('why', {}).get('retreat_only')]
        annotate_exchanges(pt, data['fights'])
        with NamedTemporaryFile(mode='w', dir=path.parent, suffix='.tmp', delete=False) as out:
            temp = Path(out.name)
            try:
                json.dump(data, out, separators=(',', ':'))
                out.close()
                temp.chmod(path.stat().st_mode & 0o777)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
    return stem, len(data['fights']), ''



def build(stem):
    try:
        r = demo_windows(stem)
        os.makedirs(OUT, exist_ok=True)
        json.dump(r, open(os.path.join(OUT, stem + '.json'), 'w'), separators=(',', ':'))
        return stem, len(r['fights']), ''
    except Exception as e:  # noqa
        import traceback
        return stem, -1, traceback.format_exc()[-300:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=7); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--refresh-41', action='store_true', help='refresh 4.1 evidence for existing fight indexes')
    a = ap.parse_args()
    stems = sorted(f[:-5] for f in os.listdir(OUT) if f.endswith('.json')) if a.refresh_41 else sorted(f[:-4] for f in os.listdir(P.OUT) if f.endswith('.npz'))
    if a.limit:
        stems = stems[:a.limit]
    tot, bad, skipped = 0, 0, 0
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (s, n, err) in enumerate(ex.map(refresh_exchanges if a.refresh_41 else build, stems, chunksize=3)):
            if n < 0:
                bad += 1
                if bad < 4:
                    print('ERR', s, err)
            else:
                tot += n
                skipped += bool(err)
            if k % 100 == 0:
                print(k, tot, flush=True)
    print('fights', tot, 'errors', bad, 'without tracks', skipped)


if __name__ == '__main__':
    main()
