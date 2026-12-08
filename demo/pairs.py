"""Pair kinematics over a ptrack store. Conventions (all degrees, game frame: yaw 0 = +x, counter-clockwise positive):

  aim_a      = wrap(yaw_a - bearing(a->b))      0 = a looks straight at b, +90 = b is on a's right? (see below)  -> signed view error of a
  rear_b     = |aim_b|                          angle between b's facing and the line b->a: 0 = b faces a, 180 = a is dead behind b   (the backstab geometry; rule needs > 90)
  vr_a       = velocity of a along a->b         >0 closing in
  vt_a       = velocity of a along ccw-tangent  (rotate a->b by +90): sign tells which way a circles
  orb        = d/dt of the angle of the vector b->a (rad/s -> deg/s): how fast a orbits b
Sign convention for aim: positive aim_a means a's view points counter-clockwise (to the left, looking down +z) of the line to b.
"""
import numpy as np
from demo.ptrack import PT

STAB_REACH = 90.0


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def wrap_rad(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def vel(x, y, dt):
    """central-difference velocity (u/s) per block; NaN at gaps"""
    vx = np.full_like(x, np.nan); vy = np.full_like(y, np.nan)
    vx[1:-1] = (x[2:] - x[:-2]) / (2 * dt); vy[1:-1] = (y[2:] - y[:-2]) / (2 * dt)
    bad = np.hypot(vx, vy) > 1100.0                       # respawn / teleport jumps are not movement
    vx[bad] = np.nan; vy[bad] = np.nan
    return vx, vy


def pair(pt: PT, a: int, b: int):
    """kinematic arrays (one value per block) of subject a relative to other b"""
    A, dt = pt.A, pt.block_s
    xa, ya, za, yw_a = A['x'][:, a], A['y'][:, a], A['z'][:, a], A['yaw'][:, a]
    xb, yb, zb, yw_b = A['x'][:, b], A['y'][:, b], A['z'][:, b], A['yaw'][:, b]
    dx, dy = xb - xa, yb - ya
    d = np.hypot(dx, dy)
    brg = np.degrees(np.arctan2(dy, dx))
    ux, uy = dx / np.maximum(d, 1e-6), dy / np.maximum(d, 1e-6)
    vxa, vya = vel(xa, ya, dt); vxb, vyb = vel(xb, yb, dt)
    # orbit angle of a around b: angle of vector b->a
    th = np.unwrap(np.nan_to_num(np.radians(np.degrees(np.arctan2(-dy, -dx))), nan=0.0))
    th = np.where(np.isfinite(d), th, np.nan)
    orb = np.full_like(d, np.nan); orb[1:-1] = np.degrees(th[2:] - th[:-2]) / (2 * dt)
    aim_a = wrap(yw_a - brg)
    aim_b = wrap(yw_b - (brg + 180.0))
    # facing-relative velocity of b (negative = backing up relative to its own facing)
    fa = np.radians(yw_a); fb = np.radians(yw_b)
    vfwd_a = vxa * np.cos(fa) + vya * np.sin(fa); vside_a = vxa * np.sin(fa) - vya * np.cos(fa)
    vfwd_b = vxb * np.cos(fb) + vyb * np.sin(fb); vside_b = vxb * np.sin(fb) - vyb * np.cos(fb)
    return dict(d=d, dz=zb - za, brg=brg, aim_a=aim_a, aim_b=aim_b, rear_a=np.abs(aim_b), rear_b=np.abs(aim_a),   # rear_a: a's position in b's frame
                vr_a=vxa * ux + vya * uy, vt_a=-vxa * uy + vya * ux, vr_b=-(vxb * ux + vyb * uy), vt_b=vxb * uy - vyb * ux,
                speed_a=np.hypot(vxa, vya), speed_b=np.hypot(vxb, vyb), orb=orb,
                vfwd_a=vfwd_a, vside_a=vside_a, vfwd_b=vfwd_b, vside_b=vside_b,
                yawrate_a=np.r_[np.nan, wrap(np.diff(yw_a)) / dt], yawrate_b=np.r_[np.nan, wrap(np.diff(yw_b)) / dt])


def enemies(pt: PT, a: int):
    t = pt.cols[a]['team']
    return [i for i, c in enumerate(pt.cols) if i != a and c['team'] != t]


def swings(pt: PT, ev, col=None, reach=150.0):
    """every knife swing of the recording player: target = nearest living enemy within `reach`. outcome: miss / hit / stab (events matched within [-2, +12] ticks).
    only the recorder's presses are known, so this is the unbiased swing table (hits AND misses). Returns list of dict."""
    col = pt.rec if col is None else col
    if col is None or len(pt.press_ticks) == 0:
        return []
    c = pt.cols[col]
    if c['cls'] != 8:                                     # presses of a non-spy are not knife swings
        return []
    t_lo, step = pt.meta['t_lo'], pt.meta['block']
    hits = [e for e in ev if e['type'] == 'hurt' and e['wid'] == 7 and e['att'] == col]
    ht = np.array([e['tick'] for e in hits]) if hits else np.zeros(0)
    out = []
    en = enemies(pt, col)
    if not en:
        return []
    X, Y = pt.A['x'], pt.A['y']
    try:                                                  # active weapon from the parser (demo/pstate.py): drop presses made with a gun / sapper out
        import demo.pstate as PS
        B = PS.blocks(pt) if PS.available(pt.stem) else None
    except Exception:  # noqa
        B = None
    for pt_tick in pt.press_ticks:
        i = int(round((pt_tick - t_lo) / step))
        if i < 8 or i >= len(pt.grid) - 4 or not np.isfinite(X[i, col]):
            continue
        if B is not None and B['wknown'][i, col] > 0 and B['knife'][i, col] == 0:
            continue
        dd = np.hypot(X[i, en] - X[i, col], Y[i, en] - Y[i, col])
        k = int(np.nanargmin(np.where(np.isfinite(dd), dd, 1e9)))
        if not np.isfinite(dd[k]) or dd[k] > reach:
            continue
        tgt = en[k]
        m = np.flatnonzero((np.abs(ht - pt_tick) <= 12) & (ht - pt_tick >= -2)) if len(ht) else []
        res = 'miss'; kill = 0
        for j in m:
            if hits[j]['vic'] == tgt:
                res = 'stab' if hits[j]['stab'] else 'hit'; kill = hits[j]['kill']
                break
        out.append(dict(block=i, tick=int(pt_tick), target=int(tgt), range=float(dd[k]), result=res, kill=kill))
    return out
