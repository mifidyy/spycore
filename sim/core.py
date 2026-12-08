"""core.py — ported movement, collision, strike resolution (rear-arc rule + hit trace).

Everything is vectorised over N parallel episodes. Units: world units (u), seconds, radians.
Yaw convention: radians CCW from +x; forward=(cos,sin); right=(sin,-cos)   (matches AngleVectors for yaw).
Source refs are to SDK/game/... (see SOURCE_NOTES.md). Simplifications are listed in SOURCE_NOTES §a / ASSUMPTIONS.md.
"""
import numpy as np

TWO_PI = 2.0 * np.pi
DEG = np.pi / 180.0


def wrap(a):
    """wrap angle to (-pi, pi]"""
    return (np.asarray(a) + np.pi) % TWO_PI - np.pi


def fwd_right(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    fwd = np.stack([c, s], axis=-1)
    right = np.stack([s, -c], axis=-1)
    return fwd, right


# --------------------------------------------------------------------------------------------
# Movement (shared/gamemovement.cpp CheckParameters/Friction/Accelerate; tf_gamemovement.cpp WalkMove)
# --------------------------------------------------------------------------------------------
class MoveConst:
    friction = 4.0          # movevars_shared.cpp:86-88
    stopspeed = 100.0       # movevars_shared.cpp:40-42
    accelerate = 10.0       # movevars_shared.cpp:58-67
    back_clamp = 0.9        # tf_gamemovement.cpp:47
    back_clamp_min = 100.0  # tf_gamemovement.cpp:48
    key_mag = 450.0         # client/in_main.cpp:76-79
    hull = 24.0             # tf_gamerules.cpp:1345-1346
    surface_friction = 1.0


def move_command(fm, sm, M):
    """CheckParameters (gamemovement.cpp:992-1025): clamp |(fm,sm)| to the class max speed M."""
    spd2 = fm * fm + sm * sm
    big = (spd2 > M * M) & (spd2 > 0)
    ratio = np.where(big, M / np.sqrt(np.where(spd2 > 0, spd2, 1.0)), 1.0)
    return fm * ratio, sm * ratio


def friction_step(vel, dt, mc=MoveConst):
    """Friction (gamemovement.cpp:1610-1677), ground case."""
    speed = np.linalg.norm(vel, axis=-1)
    ok = speed >= 0.1
    control = np.where(speed < mc.stopspeed, mc.stopspeed, speed)
    drop = control * mc.friction * mc.surface_friction * dt
    newspeed = np.maximum(speed - drop, 0.0)
    scale = np.where(ok, newspeed / np.where(speed > 0, speed, 1.0), 1.0)
    return vel * scale[..., None]


def walk_accel(vel, yaw, f_key, s_key, M, dt, mc=MoveConst, key_scale_f=1.0, key_scale_s=1.0):
    """WalkMove velocity part (tf_gamemovement.cpp:1751-1863), flat ground.
    f_key,s_key in [-1,1] (can be fractional via key_scale for the KeyState sub-sample flag).
    Returns new velocity (before collision)."""
    fm0 = f_key * mc.key_mag * key_scale_f
    sm0 = s_key * mc.key_mag * key_scale_s
    fm, sm = move_command(fm0, sm0, M)
    fwd, right = fwd_right(yaw)
    wishvel = fwd * fm[..., None] + right * sm[..., None]
    wishspeed = np.linalg.norm(wishvel, axis=-1)
    wishdir = wishvel / np.where(wishspeed > 0, wishspeed, 1.0)[..., None]
    wishspeed = np.clip(wishspeed, 0.0, M)

    accel = np.full_like(wishspeed, mc.accelerate)
    thr = 100.0 * mc.friction * mc.surface_friction / mc.accelerate
    low = (wishspeed > 0) & (wishspeed < thr)
    speed = np.linalg.norm(vel, axis=-1)
    control = np.where(speed < mc.stopspeed, mc.stopspeed, speed)
    accel_low = control * mc.friction * mc.surface_friction / np.where(wishspeed > 0, wishspeed, 1.0) + 1.0
    accel = np.where(low, accel_low, accel)

    # Accelerate (gamemovement.cpp:1820-1852)
    cur = np.sum(vel * wishdir, axis=-1)
    addspeed = wishspeed - cur
    accelspeed = np.minimum(accel * dt * wishspeed * mc.surface_friction, addspeed)
    accelspeed = np.where(addspeed > 0, accelspeed, 0.0)
    vel = vel + accelspeed[..., None] * wishdir

    # clamp to max speed (1808-1815)
    ns = np.linalg.norm(vel, axis=-1)
    sc = np.where(ns > M, M / np.where(ns > 0, ns, 1.0), 1.0)
    vel = vel * sc[..., None]

    # backward-speed clamp (1830-1863)
    ns = np.linalg.norm(vel, axis=-1)
    dot = np.sum(vel * fwd, axis=-1)
    active = (mc.back_clamp < 1.0) & (ns > mc.back_clamp_min) & (dot < 0)
    vb = fwd * dot[..., None]
    vr = right * np.sum(vel * right, axis=-1)[..., None]
    bs = np.abs(dot)
    maxb = M * mc.back_clamp
    vb = np.where((bs > maxb)[..., None], vb * (maxb / np.where(bs > 0, bs, 1.0))[..., None], vb)
    vnew = vb + vr
    ns2 = np.linalg.norm(vnew, axis=-1)
    sc2 = np.where(ns2 > M, M / np.where(ns2 > 0, ns2, 1.0), 1.0)
    vnew = vnew * sc2[..., None]
    vel = np.where(active[..., None], vnew, vel)
    # |v|<1 snap (1869-1874)
    tiny = np.linalg.norm(vel, axis=-1) < 1.0
    vel = np.where(tiny[..., None], 0.0, vel)
    return vel


# --------------------------------------------------------------------------------------------
# Collision: swept point vs inflated AABBs (player hull sweep), slide with up to 4 bumps (TryPlayerMove)
# --------------------------------------------------------------------------------------------
INF = 1e18


def _slab(p, d, lo, hi):
    """per-axis slab entry/exit fractions along p + t d. lo,hi broadcast with p (N,K) etc."""
    with np.errstate(divide='ignore', invalid='ignore'):
        small = np.abs(d) < 1e-12
        t1 = (lo - p) / np.where(small, 1.0, d)
        t2 = (hi - p) / np.where(small, 1.0, d)
        tn = np.minimum(t1, t2)
        tf = np.maximum(t1, t2)
        inside = (p > lo) & (p < hi)
        tn = np.where(small, np.where(inside, -INF, INF), tn)
        tf = np.where(small, np.where(inside, INF, -INF), tf)
    return tn, tf


def sweep_boxes(p, d, boxes):
    """p (N,2) start, d (N,2) displacement, boxes (N,K,4)=xmin,ymin,xmax,ymax (ALREADY inflated).
    Returns t_hit (N,K) in [0,1) or INF if not hit; start-inside boxes are ignored (pass-through, CheckStuck L1399-1405);
    normals (N,K,2) pointing out of the box on entry axis."""
    px = p[:, None, 0]
    py = p[:, None, 1]
    dx = d[:, None, 0]
    dy = d[:, None, 1]
    tnx, tfx = _slab(px, dx, boxes[..., 0], boxes[..., 2])
    tny, tfy = _slab(py, dy, boxes[..., 1], boxes[..., 3])
    tn = np.maximum(tnx, tny)
    tf = np.minimum(tfx, tfy)
    started_inside = (tn < 0) & (tf > 0)
    hit = (tn < tf) & (tn >= 0) & (tn < 1.0) & (~started_inside)
    t = np.where(hit, tn, INF)
    use_x = tnx > tny
    nx = np.where(use_x, -np.sign(np.broadcast_to(dx, tn.shape)), 0.0)
    ny = np.where(use_x, 0.0, -np.sign(np.broadcast_to(dy, tn.shape)))
    normals = np.stack([nx, ny], axis=-1)
    return t, normals


def slide_move(pos, vel, dt, boxes, hull=MoveConst.hull, nbump=4, eps=0.03125):
    """Move centre-point of a hull (half-width `hull`) along vel*dt, sliding along impacted planes.
    boxes: (N,K,4) raw obstacle boxes (xmin,ymin,xmax,ymax). Returns (pos, vel, blocked_flag)."""
    N = pos.shape[0]
    infl = boxes + np.array([-hull, -hull, hull, hull])
    p = pos.copy()
    v = vel.copy()
    time_left = np.full(N, dt)
    blocked = np.zeros(N, bool)
    alive = np.ones(N, bool)
    for _ in range(nbump):
        d = v * time_left[:, None]
        t, nrm = sweep_boxes(p, d, infl)
        k = np.argmin(t, axis=1)
        tk = t[np.arange(N), k]
        hit = (tk < INF) & alive
        dist = np.linalg.norm(d, axis=1)
        back = np.where(dist > 0, eps / np.where(dist > 0, dist, 1.0), 0.0)
        frac = np.where(hit, np.maximum(tk - back, 0.0), 1.0)
        p = np.where(alive[:, None], p + d * frac[:, None], p)
        n = nrm[np.arange(N), k]
        blocked |= hit
        # clip velocity (overbounce 1.0)
        vn = np.sum(v * n, axis=1)
        v = np.where(hit[:, None], v - n * vn[:, None], v)
        time_left = np.where(hit, time_left * (1.0 - frac), time_left)
        alive = alive & hit
        if not alive.any():
            break
    return p, v, blocked


# --------------------------------------------------------------------------------------------
# Segment/hull traces for the strike (tf_weaponbase_melee.cpp:392-540) and LOS
# --------------------------------------------------------------------------------------------
def segment_first_hit(p0, d, boxes):
    """first hit fraction along segment p0..p0+d among boxes (N,K,4); start-inside => t=0. returns (t (N,), idx (N,)); t=INF if none."""
    px = p0[:, None, 0]
    py = p0[:, None, 1]
    dx = d[:, None, 0]
    dy = d[:, None, 1]
    tnx, tfx = _slab(px, dx, boxes[..., 0], boxes[..., 2])
    tny, tfy = _slab(py, dy, boxes[..., 1], boxes[..., 3])
    tn = np.maximum(tnx, tny)
    tf = np.minimum(tfx, tfy)
    inside = (tn < 0) & (tf > 0)
    hit = ((tn < tf) & (tn >= 0) & (tn <= 1.0)) | inside
    t = np.where(inside, 0.0, np.where(hit, tn, INF))
    k = np.argmin(t, axis=1)
    return t[np.arange(len(k)), k], k


def box_around(center, half):
    c = np.asarray(center)
    h = np.asarray(half)
    if h.ndim == 0:
        h = np.full(c.shape[0], float(h))
    return np.stack([c[:, 0] - h, c[:, 1] - h, c[:, 0] + h, c[:, 1] + h], axis=-1)


def inflate(boxes, amt):
    return boxes + np.array([-amt, -amt, amt, amt])


SWING_RANGE = 48.0   # tf_weaponbase_melee.cpp:164-181
SWING_HULL = 18.0    # tf_weaponbase_melee.cpp:395-396


def hit_check(pA, yawA, pB, walls, hull_B=MoveConst.hull, width_scale=1.0, reach=SWING_RANGE, swing_hull=SWING_HULL):
    """Hit check: line trace then (if it hit nothing) hull sweep, in 2D (DoSwingTraceInternal L505-538).
    Returns bool (N,) 'the first thing hit is B'."""
    N = pA.shape[0]
    d = np.stack([np.cos(yawA), np.sin(yawA)], axis=-1) * reach
    hb = hull_B * width_scale
    # line trace: boxes = [B hull, walls...]
    boxes = np.concatenate([box_around(pB, hb)[:, None, :], walls], axis=1)
    t1, k1 = segment_first_hit(pA, d, boxes)
    line_hit = t1 < INF
    hit_B_line = line_hit & (k1 == 0)
    # hull sweep: inflate every box by the swing hull half-width, only used if the line trace missed everything
    boxes2 = inflate(boxes, swing_hull)
    t2, k2 = segment_first_hit(pA, d, boxes2)
    hull_hit_B = (t2 < INF) & (k2 == 0)
    return np.where(line_hit, hit_B_line, hull_hit_B)


def angle_checks(pA, yawA, pB, yawB):
    """IsBehindAndFacingTarget (tf_weapon_knife.cpp:447-482) in 2D. Returns (c1,c2,c3) bool and the three dots."""
    v = pB - pA
    n = np.linalg.norm(v, axis=1)
    v = v / np.where(n > 0, n, 1.0)[:, None]
    fa = np.stack([np.cos(yawA), np.sin(yawA)], axis=-1)
    fb = np.stack([np.cos(yawB), np.sin(yawB)], axis=-1)
    d1 = np.sum(v * fb, axis=1)
    d2 = np.sum(v * fa, axis=1)
    d3 = np.sum(fb * fa, axis=1)
    return d1 > 0.0, d2 > 0.5, d3 > -0.3, (d1, d2, d3)


def los_clear(p0, p1, walls):
    """True if the open segment p0->p1 is not blocked by walls (N,K,4)."""
    d = p1 - p0
    t, _ = segment_first_hit(p0, d, walls)
    return ~(t < 1.0)


# --------------------------------------------------------------------------------------------
# z-layer (flag-gated; default off everywhere): 3-D strike, air movement, gravity/jump
# SDK refs: AirAccelerate gamemovement.cpp:1705-1750 (air cap 30: gamemovement.h:104), TF AirMove tf_gamemovement.cpp:2101-,
# gravity 800 (movevars_shared.cpp:20-23), half-step gravity StartGravity/FinishGravity gamemovement.cpp:1246/1682, jump v = 289 (tf_gamemovement.cpp:1315)
# --------------------------------------------------------------------------------------------
GRAVITY = 800.0
JUMP_V = 289.0
AIR_CAP = 30.0
AIR_ACCEL = 10.0          # sv_airaccelerate (movevars_shared.cpp:70/77)
HULL_H = 82.0
EYE_H = {'scout': 65.0, 'sniper': 75.0, 'soldier': 68.0, 'demoman': 68.0, 'medic': 75.0, 'heavy': 75.0, 'pyro': 68.0, 'spy': 75.0, 'engineer': 68.0}


def air_accel(vel, yaw, f_key, s_key, M, dt, mc=MoveConst, cap=AIR_CAP, accel=AIR_ACCEL):
    """AirMove horizontal part: NO friction; wishspeed capped to `cap` only for the addspeed test, accel uses the uncapped wishspeed."""
    fm, sm = move_command(f_key * mc.key_mag, s_key * mc.key_mag, M)
    fwd, right = fwd_right(yaw)
    wishvel = fwd * fm[..., None] + right * sm[..., None]
    wishspeed = np.clip(np.linalg.norm(wishvel, axis=-1), 0.0, M)
    wishdir = wishvel / np.where(wishspeed > 0, wishspeed, 1.0)[..., None]
    wishspd = np.minimum(wishspeed, cap)
    cur = np.sum(vel * wishdir, axis=-1)
    addspeed = wishspd - cur
    accelspeed = np.minimum(accel * wishspeed * dt * mc.surface_friction, addspeed)
    accelspeed = np.where(addspeed > 0, accelspeed, 0.0)
    return vel + accelspeed[..., None] * wishdir


def vertical_step(z, vz, grounded, floor_z, dt, jump=None):
    """Gravity with the engine's half-step scheme and flat-floor landing. Returns (z, vz, grounded)."""
    if jump is not None:
        j = jump & grounded
        vz = np.where(j, JUMP_V, vz)
        grounded = grounded & ~j
    vz = np.where(grounded, 0.0, vz - 0.5 * GRAVITY * dt)          # StartGravity
    znew = z + vz * dt
    vz = np.where(grounded, 0.0, vz - 0.5 * GRAVITY * dt)          # FinishGravity
    land = (~grounded) & (znew <= floor_z) & (vz < 0)
    znew = np.where(land | grounded, floor_z, znew)
    vz = np.where(land, 0.0, vz)
    grounded = grounded | land
    return znew, vz, grounded


def _slab3(p, d, lo, hi):
    return _slab(p, d, lo, hi)


def segment_first_hit_3d(p0, d, boxes):
    """3-D segment vs boxes (N,K,6)=xmin,ymin,zmin,xmax,ymax,zmax; start inside => t=0."""
    tn = None
    tf = None
    for ax in range(3):
        a, b = _slab(p0[:, None, ax], d[:, None, ax], boxes[..., ax], boxes[..., ax + 3])
        tn = a if tn is None else np.maximum(tn, a)
        tf = b if tf is None else np.minimum(tf, b)
    inside = (tn < 0) & (tf > 0)
    hit = ((tn < tf) & (tn >= 0) & (tn <= 1.0)) | inside
    t = np.where(inside, 0.0, np.where(hit, tn, INF))
    k = np.argmin(t, axis=1)
    return t[np.arange(len(k)), k], k


def box3(center_xy, z_feet, half, height, extra=0.0):
    c = np.asarray(center_xy)
    zf = np.asarray(z_feet)
    h = np.broadcast_to(np.asarray(half, float), (c.shape[0],))
    return np.stack([c[:, 0] - h - extra, c[:, 1] - h - extra, zf - extra, c[:, 0] + h + extra, c[:, 1] + h + extra, zf + height + extra], axis=-1)


def walls_to_3d(walls):
    big = 1e9
    z0 = np.full(walls.shape[:-1] + (1,), -big)
    z1 = np.full(walls.shape[:-1] + (1,), big)
    return np.concatenate([walls[..., 0:2], z0, walls[..., 2:4], z1], axis=-1)


def hit_check3d(eye, yaw, pitch, pB, zB_feet, walls, hull_B=MoveConst.hull, hull_h=HULL_H, width_scale=1.0, reach=SWING_RANGE, swing_hull=SWING_HULL):
    """3-D version of hit_check (tf_weaponbase_melee.cpp:423-538): direction includes pitch (positive pitch = looking DOWN, as in the engine/demos);
    line trace vs victim hull [z, z+82], then (if it hit nothing) the ±18 hull sweep (all three axes inflated)."""
    d = np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)], axis=-1) * reach
    hb = hull_B * width_scale
    W3 = walls_to_3d(walls)
    boxes = np.concatenate([box3(pB, zB_feet, hb, hull_h)[:, None, :], W3], axis=1)
    t1, k1 = segment_first_hit_3d(eye, d, boxes)
    line_hit = t1 < INF
    boxes2 = boxes + np.array([-swing_hull, -swing_hull, -swing_hull, swing_hull, swing_hull, swing_hull])
    t2, k2 = segment_first_hit_3d(eye, d, boxes2)
    return np.where(line_hit, line_hit & (k1 == 0), (t2 < INF) & (k2 == 0))
