"""How a player moves against ONE enemy, in the tutorial's own terms (level recognition v4, 2026-11-26).

The tutorial defines a level by what he does with YOUR strafe, not by his keys or by whether he comes closer:
  level 1    stays in front of you: when you strafe, he strafes the same world direction (he mirrors you), so the line between you hardly turns
  level 4    goes around you, same rotation as you: he strafes the opposite world direction, you pass each other, he ends up at your side or back
  4.1        goes around you, then backs off
  level 3    strafes between two points on his own rhythm: his changes of direction are not answers to yours
  0 / 2      no sideways movement: W at you, S away
  1 inside   level 1 who turns the strafe: a few steps sideways, a step FORWARD, then backs off at an angle turned >= 60 deg, keeping you in front (strafe_turns, positions;
             also cstrafe.episodes.find_resets from keys). The opposite-direction movement right after such a turn is the turn, not level 4 going around (2026-11-27)
  4.2        goes around you AND keeps widening: moves outward while strafing, the distance grows, never comes close (tutorial part 4; top hat: 'box you in' with a very wide strafe)
  4.3        cuts the corner: while you take a wide curve, he makes a tight turn on the INSIDE of it and closes in (corner_cuts; top hat's open 4.3 tell). A habit on top of a level,
             like juking: it is a flag per window ('cut'), not a window level; the arrows show '4.3' while it happens
Everything else uses positions only, so it works the same for the recorder (real keys) and everyone else (decoded keys, 65 % exact).

lat = velocity perpendicular to the line a->b, on the SAME axis for both players (t = unit(a->b) rotated +90 deg):
same sign = parallel = he keeps you in front (level 1); opposite sign = you rotate around each other (level 4).
The previous rule (levels.victim_level: level 1 = 'closing in', level 4 = 'moving away') is kept only for the old bot data (ai/dataset.py).
"""
import numpy as np
import demo.pairs as PR

LAT_MIN = 90.0          # u/s perpendicular to the line: a real strafe (spy runs 320)
# 4.2 (2026-11-26, chosen on 56k level-4 windows: a per-player share with split-half r 0.43, n 65 players; no ground truth)
OUT_42, DMIN_42 = 70.0, 70.0   # mean outward speed while going around (u/s), closest distance in the window (u; spies bump at ~50)
# 4.3 cut: his heading turns >= CUT_TURN deg within CUT_K blocks (0.36 s) at >= CUT_SP u/s, while yours turns the same way over a curve >= CUT_RATIO times wider (>= CUT_RB u radius);
# he is on the inside of your curve, comes in while turning, the distance does not grow, and he does not break away right after (that is 4.1).
# Per-player cut rate: split-half r 0.51 (n 48); 'Avocado' (the user's open-4.3 example) is in the top 9 % of spies against spies.
CUT_K, CUT_PAD, CUT_TURN, CUT_TURN_B, CUT_SP, CUT_RATIO, CUT_RB, CUT_D0 = 6, 4, 50.0, 30.0, 150.0, 2.0, 80.0, 100.0
CUT_ALONG, CUT_BACK, CUT_PRE, CUT_ZIG = 60.0, 14, 1e9, 120.0   # after the cut his heading is within 60 deg of yours; no zig-zag back (>= 120 deg the other way within 14 blocks: a juke;
                                                                # going back to his level-4 strafe after the cut is fine). CUT_PRE (straight before the turn) is off: it removed ~70 % of real cuts
# turning the strafe (tutorial part 1, 'he takes a step forwards which allows him to take a step backwards and keep strafing at me but in a different angle ... turn it 90 degrees';
# top hat: 'step forwards, turn, strafe, back off to turn it 90'): sideways >= TS_SIDE blocks, a forward step (closing >= TS_FWD u/s) within TS_GAP blocks, then backing off
# (<= -TS_BACK u/s for >= TS_BN blocks) within TS_GAP more, heading turned >= TS_ROT deg, you kept within TS_AIM deg of his view, closer than TS_D, not an answer to your reversal.
TS_SIDE, TS_FWD, TS_GAP, TS_BACK, TS_BN, TS_ROT, TS_AIM, TS_D, TS_AFTER, TS_PRE = 2, 40.0, 4, 80.0, 3, 75.0, 60.0, 320.0, 10, 8
WALL_REV = 48.0         # u: a reversal this close to a wall (hull 24 u + 24) was forced by the wall
REACT = 10              # blocks (0.6 s): a change of direction within this long after yours counts as an answer to yours
WITH_1, WITH_4 = 0.65, 0.35
LAT0 = 0.5              # level 0/2: < 25 % of blocks strafing relative to his own facing, and < LAT0 moving across the line (momentum while W/S makes ~30-45 %; textbook check)
MIN_INFO = 5            # blocks in which you both strafed: fewer = his answer to your strafe cannot be seen


def fill_short(x, maxgap=5):
    """linear interpolation over NaN gaps of <= maxgap samples (visibility flicker); longer gaps stay NaN"""
    x = np.array(x, float)
    bad = ~np.isfinite(x)
    if not bad.any() or bad.all():
        return x
    i = np.arange(len(x))
    good = np.flatnonzero(~bad)
    filled = np.interp(i, good, x[good])
    d = np.diff(np.r_[0, bad.astype(int), 0])
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for s, e in zip(st, en):
        if e - s <= maxgap and s > 0 and e < len(x):
            x[s:e] = filled[s:e]
    return x


def fill_yaw(y, maxgap=5):
    r = np.radians(np.array(y, float))
    c, s = fill_short(np.cos(r), maxgap), fill_short(np.sin(r), maxgap)
    return np.degrees(np.arctan2(s, c))


def motion(pt, a, b):
    """per-block arrays of a's movement relative to b (short visibility gaps filled)"""
    A, dt = pt.A, pt.block_s
    xa, ya = fill_short(A['x'][:, a]), fill_short(A['y'][:, a])
    xb, yb = fill_short(A['x'][:, b]), fill_short(A['y'][:, b])
    vxa, vya = PR.vel(xa, ya, dt); vxb, vyb = PR.vel(xb, yb, dt)
    dx, dy = xb - xa, yb - ya
    d = np.hypot(dx, dy)
    ux, uy = dx / np.maximum(d, 1e-6), dy / np.maximum(d, 1e-6)
    tx, ty = -uy, ux
    yaw = fill_yaw(A['yaw'][:, a])
    fa = np.radians(yaw)
    return dict(dt=dt, vx_b=vxb, vy_b=vyb, d=d, lat_a=vxa * tx + vya * ty, lat_b=vxb * tx + vyb * ty, vr_a=vxa * ux + vya * uy,
                vside_a=vxa * np.sin(fa) - vya * np.cos(fa), speed_a=np.hypot(vxa, vya),
                aim_a=PR.wrap(yaw - np.degrees(np.arctan2(dy, dx))), vx_a=vxa, vy_a=vya, x_a=xa, y_a=ya, xb=xb, yb=yb)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def exchange_masks(p, valid, dt):
    """Sustained mirroring and circling, measured on the line between the players."""
    a, b, d = p['vt_a'], p['vt_b'], p['d']
    # The two tangents in pairs.pair point in opposite directions.
    sideways = valid & (np.minimum(abs(a), abs(b)) > LAT_MIN)
    same = sideways & (a * b < 0) & (abs(a + b) <= .9 * d) & (d < 300) & (abs(p['aim_a']) <= 55)
    around = sideways & (a * b > 0) & (d < 250) & (abs(p['aim_a']) <= 70) & (abs(p['aim_b']) <= 85)
    mirrors, arcs = np.zeros_like(same), np.zeros_like(around)
    for start, end in runs(same):
        if (end - start) * dt >= .24:
            mirrors[start:end] = True
    for direction in (a > 0, a < 0):
        for start, end in runs(around & direction):
            if (end - start) * dt >= .24:
                arcs[start:end] = True
    return mirrors, arcs


def mirror_read(mirror_seconds, orbit_seconds, minimum=.60):
    return mirror_seconds >= minimum and mirror_seconds > 1.25 * orbit_seconds


def mirror_responses(p, mirrors, dt):
    """Locate opponent reversals that the subject follows while holding their line."""
    a, b = p['vt_a'], -p['vt_b']
    own, other = reversals(a), reversals(b)
    lead, lag = max(1, round(.36 / dt)), max(1, round(.30 / dt))
    result = []
    for turn in other:
        j = np.searchsorted(own, turn, side='left')
        if j == len(own) or not 0 < own[j] - turn <= lag:
            continue
        end = own[j]
        if np.sign(a[end]) != np.sign(b[turn]):
            continue
        if mirrors[max(0, turn - lead):turn].any() and mirrors[end:end + lag].any():
            result.append(int(end))
    return result


def retreat_spans(p, valid, dt, arcs):
    """Find a visible orbit followed by an active retreat. Ends are exclusive."""
    def blocks(seconds):
        return max(1, round(seconds / dt))

    d, radial = p['d'], p['vr_a']
    back = valid & (radial < -120) & (p['vfwd_a'] < -85) & (abs(p['aim_a']) < 65)
    turn_rate = (p['vt_a'] + p['vt_b']) / np.maximum(d, 70)
    result = []
    for start, end in runs(back):
        stop = min(end, start + blocks(.52))
        if stop - start < blocks(.20) or d[start] > 190 or d[stop - 1] - d[start] < 32:
            continue
        lo = max(0, start - blocks(.54))
        for offset_a, offset_b in runs(arcs[lo:start]):
            a, b = lo + offset_a, lo + offset_b
            if start - b > blocks(.16) or b - a < blocks(.24):
                continue
            angle = abs(np.degrees(turn_rate[a:b].sum() * dt))
            if angle >= 27 and np.count_nonzero(radial[a:b] > -80) >= blocks(.12) and valid[a:stop].all():
                result.append((int(a), int(start), int(stop)))
                break
    return result


def exchange_valid(p):
    d = p['d']
    return (d >= 46) & (d < 360) & (abs(p['dz']) < 115) & np.isfinite(p['vr_a']) & np.isfinite(p['vr_b'])


def pair_exchange(pt, a, b, start, end, states=None):
    """Pair measurements on a requested interval with adjacent blocks for velocity."""
    from types import SimpleNamespace

    lo, hi = max(0, start - 1), min(len(pt.A['x']), end + 1)
    clip = SimpleNamespace(block_s=pt.block_s, A={k: pt.A[k][lo:hi] for k in ('x', 'y', 'z', 'yaw')})
    p = {k: v[start - lo:end - lo] for k, v in PR.pair(clip, a, b).items()}
    ta, tb = pt.A['team'][start:end, a], pt.A['team'][start:end, b]
    valid = exchange_valid(p) & np.isin(ta, (2, 3)) & (tb == 5 - ta)
    if states is not None:
        for key in ('charging', 'cloaked', 'feign'):
            valid &= ~states[key][start:end, [a, b]].any(axis=1)
    return p, valid


def encounter_level(label, p, valid, dt, *, stabbed=False):
    """Constrain a short read to the movements observed inside that interval."""
    mirrors, arcs = exchange_masks(p, valid, dt)
    if retreat_spans(p, valid, dt, arcs):
        return '4.1'
    if label == '4.1':
        return '4'
    if label not in ('1', '1i'):
        return label
    if mirror_read(mirrors.sum() * dt, arcs.sum() * dt, minimum=.36) and mirror_responses(p, mirrors, dt):
        return label
    if not stabbed:
        return None
    # At contact, small changes in the line between the pair exaggerate its
    # angular speed. A completed stab can test a sustained matched strafe into contact.
    a, b, d = p['vt_a'], p['vt_b'], p['d']
    match = valid & (d <= 120) & (a * b < 0) & (np.minimum(abs(a), abs(b)) > LAT_MIN)
    match &= (abs(p['aim_a']) <= 65) & (p['vr_a'] >= -45)
    if any((end - start) * dt >= .30 and end >= len(d) - 2 for start, end in runs(match)):
        return '1'
    return None


def _heading(vx, vy, k=3):
    """smoothed heading (rad, unwrapped) and speed (NaN where the velocity is unknown)"""
    ker = np.ones(k) / k
    sx = np.convolve(np.nan_to_num(vx), ker, 'same'); sy = np.convolve(np.nan_to_num(vy), ker, 'same')
    sp = np.hypot(sx, sy)
    sp[~(np.isfinite(vx) & np.isfinite(vy))] = np.nan
    return np.unwrap(np.arctan2(sy, sx)), sp


def corner_cuts(M):
    """4.3: block indices where a cuts the inside of b's wider curve (the start of his tight turn). See the CUT_* constants."""
    if 'vx_b' not in M or 'x_a' not in M:
        return np.zeros(0, int)
    dt = M.get('dt', 0.06)
    ha, sa = _heading(M['vx_a'], M['vy_a']); hb, sb = _heading(M['vx_b'], M['vy_b'])
    n, K, P = len(ha), CUT_K, CUT_PAD
    rb_all = reversals(M['lat_b']) if 'lat_b' in M else np.zeros(0, int)
    out, i = [], P
    with np.errstate(all='ignore'):
        while i + K + P < n:
            da = np.degrees(ha[i + K] - ha[i]); seg_a = sa[i:i + K + 1]
            if abs(da) < CUT_TURN or not np.isfinite(seg_a).all() or seg_a.min() < CUT_SP:
                i += 1
                continue
            j0, j1 = i - P, i + K + P
            seg_b = sb[j0:j1 + 1]
            db = np.degrees(hb[j1] - hb[j0])
            ok = np.isfinite(seg_b).all() and seg_b.min() >= CUT_SP and np.sign(db) == np.sign(da) and abs(db) >= CUT_TURN_B
            if ok:
                ra = np.sum(seg_a[:-1]) * dt / np.radians(abs(da)); rb = np.sum(seg_b[:-1]) * dt / np.radians(abs(db))
                m = (j0 + j1) // 2
                rx, ry = M['x_a'][m] - M['xb'][m], M['y_a'][m] - M['yb'][m]
                inside = np.sign(np.cos(hb[m]) * ry - np.sin(hb[m]) * rx) == np.sign(db)
                d0, d1 = M['d'][i], M['d'][j1]
                vin = np.nanmean(M['vr_a'][i:i + K + 1])
                after = M['vr_a'][j1:j1 + 8]
                brk = np.isfinite(after).any() and np.nanmean(after) < -150
                ok = (rb >= CUT_RATIO * ra and rb >= CUT_RB and inside and np.isfinite(d0) and np.isfinite(d1) and d0 >= CUT_D0 and d1 <= d0 and vin >= 0 and not brk)
                if ok:                                                   # the turn ends with him running YOUR way, alongside you, and he does not zig-zag back
                    k2 = min(n - 1, j1 + CUT_BACK)                       # (a juke or a back-off is also a sharp turn; textbook check, 2026-11-26)
                    along = abs(np.degrees(PR.wrap_rad(ha[j1] - hb[j1]))) <= CUT_ALONG
                    back = np.degrees(ha[k2] - ha[j1])
                    pre = abs(np.degrees(ha[i] - ha[i - P]))             # a CORNER, not a curve: straight before the turn (a chase on the inside curves the whole time)
                    ans = np.any((rb_all >= i - REACT) & (rb_all <= i + K))  # and not his answer to your change of direction (a level 1 mirroring you)
                    vs = M['vside_a'][i:j1 + 1] if 'vside_a' in M else np.full(j1 + 1 - i, 999.0)
                    strafe = np.nanmean(np.abs(vs)) >= LAT_MIN if np.isfinite(vs).any() else False   # a turn of his STRAFE (top hat), not a W/S chase on the inside
                    ok = along and strafe and pre <= CUT_PRE and not ans and not (np.sign(back) == -np.sign(da) and abs(back) >= CUT_ZIG)
            if ok:
                out.append(i)
                i += K + P
            else:
                i += 1
    return np.array(out, int)


def strafe_turns(M):
    """'1 inside': block indices where a turns his strafe (sideways -> a step forward -> backing off at a new angle, you kept in front). Positions and view only.
    Cached in M['_turns']."""
    if '_turns' in M:
        return M['_turns']
    la, vr, aim, d = M['lat_a'], M['vr_a'], M['aim_a'], M['d']
    ha, sa = _heading(M['vx_a'], M['vy_a'])
    n = len(la)
    side = np.isfinite(la) & (np.abs(np.nan_to_num(la)) > LAT_MIN)
    fwd = np.nan_to_num(vr) >= TS_FWD
    back = np.nan_to_num(vr, nan=0.0) <= -TS_BACK
    front = np.isfinite(aim) & (np.abs(np.nan_to_num(aim, nan=999.0)) <= TS_AIM)
    rb = reversals(M['lat_b']) if 'lat_b' in M else np.zeros(0, int)
    lb = M['lat_b']
    mov = side & np.isfinite(lb) & (np.abs(np.nan_to_num(lb)) > LAT_MIN)
    withm = mov & (np.sign(np.nan_to_num(la)) == np.sign(np.nan_to_num(lb))); oppm = mov & ~withm
    out, i = [], TS_SIDE
    while i < n - TS_BN:
        if not (fwd[i] and side[i - TS_SIDE:i].all()):
            i += 1
            continue
        j = i + 1
        while j < min(n, i + 1 + TS_GAP) and not back[j]:
            j += 1
        k = j
        while k < n and back[k]:
            k += 1
        ok = j < n and k - j >= TS_BN
        if ok:
            s0, e0 = i - TS_SIDE, min(n - 1, k)
            rot = abs(np.degrees(ha[e0] - ha[s0])) if np.isfinite(sa[s0]) and np.isfinite(sa[e0]) else 0.0
            fr = front[s0:e0 + 1].mean()
            p0 = max(0, i - TS_PRE)
            was_with = withm[p0:i].sum() >= 2 and withm[p0:i].sum() > oppm[p0:i].sum()     # he was strafing WITH you (level 1) before the turn; a 4.1 was going around
            ok = was_with and rot >= TS_ROT and fr >= 0.8 and np.isfinite(d[i]) and d[i] <= TS_D and not np.any((rb >= i - REACT) & (rb <= i))
            w = M.get('wall_a')
            if ok and w is not None and np.isfinite(w[i]) and w[i] < WALL_REV:
                ok = False                                               # the wall turned him (edged out), not his own turn
        if ok:
            out.append(int(i))
            i = k
        else:
            i += 1
    M['_turns'] = np.array(out, int)
    return M['_turns']


def turn_mask(M):
    """blocks whose movement is the result of a turned strafe (the turn and TS_AFTER blocks after it): their 'opposite to you' is not going around"""
    n = len(M['lat_a']); m = np.zeros(n, bool)
    for t in strafe_turns(M):
        m[max(0, t - TS_SIDE):min(n, t + TS_AFTER)] = True
    return m


def reversals(lat, thr=LAT_MIN, min_run=2):
    """block indices where the sideways direction flips (runs of >= min_run blocks above thr; slow blocks in between are ignored)"""
    s = np.where(np.isfinite(lat) & (np.abs(lat) > thr), np.sign(lat), 0).astype(int)
    out, prev, i, n = [], 0, 0, len(s)
    while i < n:
        if s[i] == 0:
            i += 1
            continue
        j = i
        while j < n and s[j] == s[i]:
            j += 1
        if j - i >= min_run:
            if prev and s[i] != prev:
                out.append(i)
            prev = s[i]
        i = j
    return np.array(out, int)


def own_reversals(rev_a, rev_b):
    """his reversals that are NOT answers to yours. One-to-one: each of your reversals can explain at most one of his (the first within REACT blocks after it),
    so a player who changes direction more often than you do shows his own rhythm even when you also strafe left-right (textbook check, 2026-11-26)."""
    used, own = set(), []
    for i in rev_a:
        c = [j for j in rev_b if i - REACT <= j <= i and j not in used]
        if c:
            used.add(c[0])
        else:
            own.append(int(i))
    return np.array(own, int)


def unforced(M, idx):
    """drop reversals made within WALL_REV of a wall: the wall edged his strafe out (tutorial: 'edged out'), so they say nothing about his own rhythm (TODO 14).
    M['wall_a'] = his wall distance per block (demo.mapgeo; None = map unknown -> nothing dropped)"""
    w = M.get('wall_a')
    if w is None or len(idx) == 0:
        return np.asarray(idx, int)
    idx = np.asarray(idx, int)
    wv = np.asarray(w)[np.clip(idx, 0, len(w) - 1)]
    return idx[~(np.isfinite(wv) & (wv < WALL_REV))]


def own_resets(kf, ks, vx, vy, s, rev_b):
    """turning the strafe (cstrafe.episodes.find_resets) in blocks [s, s + len(kf)), without the ones that start within REACT blocks after the enemy changed
    direction: those are answers to his strafe (a level 1 who backs off and mirrors you), not a turn of his own (textbook check, 2026-11-26)"""
    from cstrafe.episodes import find_resets
    out = []
    for (i, j, r) in find_resets(kf, ks, vx, vy):
        g = s + i
        if rev_b is None or not np.any((rev_b <= g) & (rev_b >= g - REACT)):
            out.append((i, j, r))
    return out


def window_feats(M, s, e, kf=None, ks=None, rev_a=None, rev_b=None, cuts=None):
    """features of a over blocks [s, e) against b. rev_a / rev_b: reversal indices over the whole track (so answers to a reversal just before the window count)"""
    la, lb = M['lat_a'][s:e], M['lat_b'][s:e]
    fin = np.isfinite(la) & np.isfinite(lb)
    ma, mb = fin & (np.abs(la) > LAT_MIN), fin & (np.abs(lb) > LAT_MIN)
    both = ma & mb
    same = both & (np.sign(la) == np.sign(lb))
    tm = turn_mask(M)[s:e]
    opp = both & (np.sign(la) != np.sign(lb)) & ~tm                      # moving opposite to you because he turned his strafe is not going around you
    turns = strafe_turns(M); nturn = int(np.sum((turns >= s) & (turns < e)))
    if rev_a is None:
        rev_a = reversals(M['lat_a'])
    if rev_b is None:
        rev_b = reversals(M['lat_b'])
    ra = rev_a[(rev_a >= s) & (rev_a < e)]
    oa = own_reversals(rev_a[(rev_a >= s - 3 * REACT) & (rev_a < e)], rev_b[(rev_b >= s - 4 * REACT) & (rev_b < e)])
    own = [int(i) for i in unforced(M, oa) if s <= i < e]
    sa = M['speed_a'][s:e]; vs = M['vside_a'][s:e]; vr = M['vr_a'][s:e]
    fs = np.isfinite(sa)
    nf = max(int(fs.sum()), 1)
    d = M['d'][s:e]; aim = M['aim_a'][s:e]
    if cuts is None:
        cuts = corner_cuts(M)
    vro = vr[opp]; vre = vr[:(e - s) // 2][opp[:(e - s) // 2]]
    with np.errstate(all='ignore'):
        dmin = float(np.nanmin(d)) if np.isfinite(d).any() else np.nan
        dgrow = float(np.nanmedian(d[-5:]) - np.nanmedian(d[:5]))
    f = dict(n=int(e - s), nobs=int(np.sum(fs & np.isfinite(lb))), with_=int(same.sum()), around=int(opp.sum()), lat=float(ma.sum() / nf), b_lat=float(mb.sum() / nf),
             side=float(np.sum(fs & (np.abs(vs) > LAT_MIN)) / nf), still=float(np.sum(fs & (sa < 60)) / nf),
             rev=int(len(ra)), rev_own=len(own), back_end=float(np.nanmean(vr[-8:])) if np.isfinite(vr[-8:]).any() else 0.0,
             passed=bool(np.any(np.isfinite(d) & (d < 160) & (np.abs(np.nan_to_num(aim)) > 100))), reset=nturn > 0,
             out_opp=float(-np.mean(vro)) if np.isfinite(vro).sum() >= MIN_INFO else 0.0, out_early=float(-np.nanmean(vre)) if np.isfinite(vre).sum() >= 3 else 0.0, dmin=dmin if np.isfinite(dmin) else 0.0, dgrow=dgrow if np.isfinite(dgrow) else 0.0,
             cut=int(np.sum((cuts >= s) & (cuts < e))), turn=nturn, front=float(np.mean(np.abs(np.nan_to_num(aim, nan=999.0)) <= TS_AIM)))
    if kf is not None and ks is not None:
        f['reset'] = len(own_resets(kf[s:e], ks[s:e], M['vx_a'][s:e], M['vy_a'][s:e], s, rev_b)) > 0
    f['reset'] = bool(f['reset'] or nturn > 0)
    return f


def level_of(f):
    """level code from window features: '0' '1' '1i' '3' '3j' '4' '4.1' '4.2' 'mixed' 'still', or None = no information (you were not strafing)"""
    if f.get('nobs', 99) < 12:
        return None                      # not seen long enough (dead, or out of view)
    if f['still'] >= 0.6:
        return 'still'
    if f['side'] < 0.25 and f['lat'] < LAT0:
        return '0'
    if f['rev_own'] >= 2:
        return '3j' if f['rev'] >= 4 else '3'
    inf = f['with_'] + f['around']
    if inf < MIN_INFO:
        return None
    ws = f['with_'] / inf
    if ws >= WITH_1:
        return '1i' if f['reset'] else '1'
    if f.get('turn', 0) and not f.get('passed') and f.get('front', 0.0) >= 0.7 and ws > WITH_4 - 0.15:
        return '1i'                      # half with you, but he turned his strafe and kept you in front, never let you pass: a level 1 turning it, not a level 4
    if ws <= WITH_4:
        out_ok = f.get('out_opp', 0.0) >= OUT_42 and f.get('dmin', 0.0) >= DMIN_42
        if out_ok and (f.get('out_early', 0.0) >= OUT_42 or (f.get('dgrow', -1.0) >= 0 and f['back_end'] >= -120)):
            return '4.2'                 # widening from the start: not a late back-off (textbook check: a 4.2 holding S + strafe read as 4.1)
        if f['back_end'] < -120:
            return '4.1'
        return '4'
    return 'mixed'


def reason_of(f, code):
    """one plain sentence: why this window got this level"""
    inf = f['with_'] + f['around']
    if code == 'still':
        return 'stood still'
    if code == '0':
        return 'hardly moved sideways (W/S only)'
    if code in ('3', '3j'):
        return 'changed direction %d times on his own (not answering yours)' % f['rev_own']
    if code is None:
        return 'you were not strafing, so his answer to a strafe cannot be seen'
    ws = f['with_'] / max(inf, 1)
    cut = '; cut the inside of your curve (4.3)' if f.get('cut') else ''
    if code in ('1', '1i'):
        return 'moved the same way as you %d %% of the time (kept you in front)' % round(100 * ws) + ('; turned the strafe' if code == '1i' else '') + cut
    if code in ('4', '4.1', '4.2'):
        return 'moved the opposite way to you %d %% of the time (went around you)' % round(100 * (1 - ws)) + ('; then backed off' if code == '4.1' else '') + \
            ('; kept widening the circle (%d u/s outward, never closer than %d u)' % (f['out_opp'], f['dmin']) if code == '4.2' else '') + cut
    return 'half with you, half around you (%d %% with)' % round(100 * ws) + cut


def series(M, kf=None, ks=None, w=25, stride=2, fine=True):
    """level code of the window [i, i + w) for i = 0, stride, ... (vectorised window_feats + level_of; used for the viewer's arrows).
    fine=False: the code set the bot v3 was trained on (no 4.2, no 4.3 override)."""
    n = len(M['lat_a'])
    if n < w:
        return []
    la, lb = M['lat_a'], M['lat_b']
    fin = np.isfinite(la) & np.isfinite(lb)
    ma, mb = fin & (np.abs(np.nan_to_num(la)) > LAT_MIN), fin & (np.abs(np.nan_to_num(lb)) > LAT_MIN)
    same = ma & mb & (np.sign(np.nan_to_num(la)) == np.sign(np.nan_to_num(lb))); opp = ma & mb & ~same & ~turn_mask(M)
    turnm = np.zeros(n); turnm[strafe_turns(M)] = 1
    aim = M['aim_a']; frontm = np.abs(np.nan_to_num(aim, nan=999.0)) <= TS_AIM
    passm = np.isfinite(M['d']) & (np.nan_to_num(M['d'], nan=1e9) < 160) & (np.abs(np.nan_to_num(aim)) > 100)
    sa = M['speed_a']; fs = np.isfinite(sa)
    side = fs & (np.abs(np.nan_to_num(M['vside_a'])) > LAT_MIN); still = fs & (np.nan_to_num(sa, nan=1e9) < 60)
    ra, rb = reversals(la), reversals(lb)
    own = np.zeros(n); allr = np.zeros(n)
    allr[ra] = 1
    own[unforced(M, own_reversals(ra, rb))] = 1
    vr = M['vr_a']; vrf = np.isfinite(vr)
    oppv = opp & vrf
    cutm = np.zeros(n)
    cutm[corner_cuts(M)] = 1
    d = M['d']

    def csum(x):
        return np.r_[0, np.cumsum(x.astype(float))]
    C = {k: csum(v) for k, v in dict(fin=fs & np.isfinite(lb), same=same, opp=opp, ma=ma, mb=mb, fs=fs, side=side, still=still, own=own, allr=allr, vr=np.where(vrf, vr, 0.0), vrn=vrf,
                                     vro=np.where(oppv, -np.nan_to_num(vr), 0.0), nvro=oppv, cut=cutm, turn=turnm, front=frontm, passed=passm).items()}
    out = []
    for i in range(0, n - w + 1, stride):
        e = i + w
        g = lambda k, a=i, b=e: C[k][b] - C[k][a]
        nf = max(g('fs'), 1.0); nv = g('vrn', e - 8, e)
        f = dict(nobs=int(g('fin')), with_=int(g('same')), around=int(g('opp')), lat=g('ma') / nf, b_lat=g('mb') / nf, side=g('side') / nf, still=g('still') / nf,
                 rev=int(g('allr')), rev_own=int(g('own')), back_end=(g('vr', e - 8, e) / nv) if nv else 0.0, reset=g('turn') > 0, turn=int(g('turn')), front=g('front') / w, passed=g('passed') > 0,
                 out_opp=(g('vro') / g('nvro')) if g('nvro') >= MIN_INFO else 0.0, out_early=(g('vro', i, i + w // 2) / g('nvro', i, i + w // 2)) if g('nvro', i, i + w // 2) >= 3 else 0.0)
        if f['around'] >= MIN_INFO and f['out_opp'] >= OUT_42:              # only then can it be 4.2: the distance terms are needed
            dw = d[i:e]
            with np.errstate(all='ignore'):
                f['dmin'] = float(np.nanmin(dw)) if np.isfinite(dw).any() else 0.0
                f['dgrow'] = float(np.nanmedian(dw[-5:]) - np.nanmedian(dw[:5]))
            if not np.isfinite(f['dgrow']):
                f['dgrow'] = -1.0
        c = level_of(f)
        if c == '1' and kf is not None:
            if own_resets(kf[i:e], ks[i:e], M['vx_a'][i:e], M['vy_a'][i:e], i, rb):
                c = '1i'
        if not fine and c == '4.2':
            c = '4'
        if fine and g('cut') > 0 and c not in (None, 'still'):
            c = '4.3'                                                       # he is cutting the corner right now: the arrows say so, whatever his base level
        out.append(c)
    return out


def two_point_patterns(pt, subject, opponent, start, end, states=None):
    """Find an A-B-A sequence of lateral turn points in a continuous face-to-face exchange.

    Each candidate uses a fixed lateral axis established at its first turn.
    Advances toward the opponent can shift the two points forward in world space.
    """
    p, valid = pair_exchange(pt, subject, opponent, start, end, states)
    dt = pt.block_s
    facing = valid & (abs(p['aim_a']) <= 65) & (abs(p['aim_b']) <= 85)
    x = pt.A['x'][start:end, subject]
    y = pt.A['y'][start:end, subject]
    found = []
    for lo, hi in runs(facing):
        if (hi - lo) * dt < .4:
            continue
        # Include opponent turns from just before each candidate when deciding
        # who reversed first. Never join turn points across a visibility gap.
        own = reversals(p['vt_a'][lo:hi]) + lo
        other = reversals(p['vt_b'][lo:hi]) + lo
        independent = set(own_reversals(own, other))
        for a, b, c in zip(own, own[1:], own[2:]):
            if (c - a) * dt > 1.5 or sum(i in independent for i in (a,b,c)) < 2:
                continue
            angle = np.radians(p['brg'][a])
            lateral = -np.sin(angle) * (x[[a,b,c]] - x[a]) + np.cos(angle) * (y[[a,b,c]] - y[a])
            width = abs(lateral[1])
            if width < 20 or abs(lateral[2]) > .35 * width:
                continue
            first, last = int(a + start), int(c + start)
            if found and first <= found[-1][1]:
                found[-1] = (found[-1][0], last)
            else:
                found.append((first, last))
    return found
