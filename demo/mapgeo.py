"""Map geometry from the game's own .bsp files (bsp_tool): wall segments + floor polygons for the viewer outline, and wall/corner distance features.

Walls = world faces whose plane normal is near-horizontal (|nz| < 0.5), reduced to a top-down segment with a z range.
Floors = faces with |nz| >= 0.7 (top-down polygons with their height), displacements approximated by their corner quad.
Skybox / nodraw / tool textures are skipped.   Cache: demo/data/maps/<map>.json (+ .npz arrays for distance queries).
usage: python -m demo.mapgeo [--maps a,b] [--all]
"""
import argparse, glob, json, os, sys
import numpy as np
import numba as nb
from spycore.paths import DATA

OUT = os.path.join(DATA, 'maps')
MAPDIRS = [os.path.expanduser('~/.local/share/Steam/steamapps/common/Team Fortress 2/tf/maps'),
           os.path.expanduser('~/.local/share/Steam/steamapps/common/Team Fortress 2/tf/download/maps'),
           os.path.expanduser('~/Downloads')]
SURF_SKIP = 0x2 | 0x4 | 0x80 | 0x40 | 0x8       # sky2d, sky, nodraw, trigger, warp(water)? (0x8 = SURF_WARP)
PLAYER_H = 72.0


def find_bsp(name):
    for d in MAPDIRS:
        p = os.path.join(d, name + '.bsp')
        if os.path.exists(p):
            return p
        g = glob.glob(os.path.join(d, name + '*.bsp'))
        if g:
            return sorted(g)[0]
    return None


def extract(path):
    import bsp_tool
    b = bsp_tool.load_bsp(path)
    V = np.array([[v.x, v.y, v.z] for v in b.VERTICES], np.float32)
    E = np.array([list(e) for e in b.EDGES], np.int64)
    SE = np.array(list(b.SURFEDGES), np.int64)
    P = np.array([list(p.normal) for p in b.PLANES], np.float32)
    flags = []
    for ti in b.TEXTURE_INFO:
        try:
            flags.append(int(ti.flags))
        except Exception:  # noqa
            flags.append(0)
    flags = np.array(flags + [0])
    m0 = b.MODELS[0]
    walls, floors = [], []
    for fi in range(m0.first_face, m0.first_face + m0.num_faces):
        f = b.FACES[fi]
        if f.texture_info >= 0 and flags[f.texture_info] & SURF_SKIP:
            continue
        se = SE[f.first_edge:f.first_edge + f.num_edges]
        vi = np.where(se >= 0, E[np.abs(se), 0], E[np.abs(se), 1])
        pts = V[vi]
        if len(pts) < 3:
            continue
        n = P[f.plane]
        if f.displacement_info >= 0:
            floors.append((float(pts[:, 2].mean()), pts[:, :2].round(0).tolist()))
            continue
        if abs(n[2]) < 0.5:
            h = np.array([-n[1], n[0]]); h = h / (np.linalg.norm(h) + 1e-9)       # horizontal tangent of the wall plane
            s = pts[:, :2] @ h
            a, c = int(np.argmin(s)), int(np.argmax(s))
            walls.append([float(pts[a, 0]), float(pts[a, 1]), float(pts[c, 0]), float(pts[c, 1]), float(pts[:, 2].min()), float(pts[:, 2].max())])
        elif abs(n[2]) >= 0.7:
            floors.append((float(pts[:, 2].mean()), pts[:, :2].round(0).tolist()))
    walls = np.array(walls, np.float32).reshape(-1, 6)
    return walls, floors


def build(name, force=False):
    os.makedirs(OUT, exist_ok=True)
    jp = os.path.join(OUT, name + '.json')
    if os.path.exists(jp) and not force:
        return 'cached'
    p = find_bsp(name)
    if p is None:
        return 'nobsp'
    walls, floors = extract(p)
    # drop tiny / short walls (trim, ledges <24 u tall) from the drawn outline but keep them for distance
    xs = np.r_[walls[:, 0], walls[:, 2]]; ys = np.r_[walls[:, 1], walls[:, 3]]
    b = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if len(xs) else [0, 0, 1, 1]
    fl = [[round(z), [round(c) for xy in poly for c in xy]] for z, poly in floors]
    json.dump(dict(map=name, bounds=b, walls=np.round(walls, 0).astype(int).tolist(), floors=fl), open(jp, 'w'), separators=(',', ':'))
    return 'ok'


def extract_mesh(path):
    """world triangle mesh in game coordinates (z up), unindexed (nt, 3, 3), for the 3D viewer. Sky / nodraw / trigger / water faces are skipped; no textures, props or entities."""
    import bsp_tool
    b = bsp_tool.load_bsp(path)
    V = np.array([[v.x, v.y, v.z] for v in b.VERTICES], np.float32)
    E = np.array([list(e) for e in b.EDGES], np.int64)
    SE = np.array(list(b.SURFEDGES), np.int64)
    flags = []
    for ti in b.TEXTURE_INFO:
        try:
            flags.append(int(ti.flags))
        except Exception:  # noqa
            flags.append(0)
    m0 = b.MODELS[0]
    tris = []
    for fi in range(m0.first_face, m0.first_face + m0.num_faces):
        f = b.FACES[fi]
        if f.texture_info >= 0 and flags[f.texture_info] & SURF_SKIP:
            continue
        if f.displacement_info >= 0:
            try:
                for pl in b.displacement_mesh(fi).polygons:
                    vs = [np.array([q.position.x, q.position.y, q.position.z], np.float32) for q in pl.vertices]
                    for k in range(1, len(vs) - 1):
                        tris.append((vs[0], vs[k], vs[k + 1]))
            except Exception:  # noqa
                pass
            continue
        se = SE[f.first_edge:f.first_edge + f.num_edges]
        vi = np.where(se >= 0, E[np.abs(se), 0], E[np.abs(se), 1])
        pts = V[vi]
        for k in range(1, len(pts) - 1):
            tris.append((pts[0], pts[k], pts[k + 1]))
    return np.array(tris, np.float32).reshape(-1, 3, 3)


def build_mesh(name, force=False):
    import struct, json as _j
    os.makedirs(OUT, exist_ok=True)
    mp = os.path.join(OUT, name + '.mesh')
    if os.path.exists(mp) and not force:
        return 'cached'
    p = find_bsp(name)
    est = None
    if p is None:
        t, est = estimate_mesh(name)                      # no .bsp: floors guessed from where players stood (TODO 11)
        if not len(t):
            return 'nobsp'
    else:
        t = extract_mesh(p)
    head = _j.dumps(dict(nt=int(len(t)), bbox=[t.reshape(-1, 3).min(0).tolist(), t.reshape(-1, 3).max(0).tolist()], estimated=est is not None, demos=est)).encode()
    with open(mp, 'wb') as f:
        f.write(struct.pack('<I', len(head))); f.write(head); f.write(t.tobytes())
    return 'ok'


def estimate_mesh(name, cell=24.0, step=18.0, wall_h=96.0, max_demos=40):
    """no .bsp for this map (TODO 11): guess the floor from where players stood. Lowest feet height per `cell` u cell over every demo of the map
    (>= 3 samples), a flat quad per cell, a vertical face where two neighbouring floors differ by more than a step (a ledge / stairs), and a
    `wall_h` u wall where walked ground meets ground nobody ever stood on. Returns (tris (nt, 3, 3) float32, number of demos used)."""
    import json as _j
    import demo.ptrack as P
    eng = os.path.join(DATA, 'engage4')
    stems = []
    for f in sorted(os.listdir(eng)) if os.path.isdir(eng) else []:
        if not f.endswith('.json'):
            continue
        try:
            d = _j.load(open(os.path.join(eng, f)))
        except Exception:  # noqa
            continue
        if d.get('fights') and d['fights'][0].get('map') == name:
            stems.append(d['stem'])
    xs, ys, zs = [], [], []
    for st in stems[:max_demos]:
        try:
            A = P.PT(st).A
        except Exception:  # noqa
            continue
        x, y, z = A['x'].ravel(), A['y'].ravel(), A['z'].ravel()
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        xs.append(x[ok]); ys.append(y[ok]); zs.append(z[ok])
    if not xs:
        return np.zeros((0, 3, 3), np.float32), 0
    x, y, z = np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)
    ix, iy = np.floor(x / cell).astype(np.int64), np.floor(y / cell).astype(np.int64)
    ox, oy = ix.min(), iy.min(); W = int(iy.max() - oy + 1)
    key = (ix - ox) * W + (iy - oy)
    order = np.lexsort((z, key))
    k_s, z_s = key[order], z[order]
    first = np.r_[True, k_s[1:] != k_s[:-1]]
    cnt = np.diff(np.r_[np.flatnonzero(first), len(k_s)])
    fl = {(int(kk // W + ox), int(kk % W + oy)): float(zz) for kk, zz, c in zip(k_s[first], z_s[first], cnt) if c >= 3}
    tris = []
    for (a, b), zz in fl.items():
        x0, y0, x1, y1 = a * cell, b * cell, (a + 1) * cell, (b + 1) * cell
        tris += [((x0, y0, zz), (x1, y0, zz), (x1, y1, zz)), ((x0, y0, zz), (x1, y1, zz), (x0, y1, zz))]
        for (da, db, ex) in ((1, 0, ((x1, y0), (x1, y1))), (0, 1, ((x0, y1), (x1, y1))), (-1, 0, ((x0, y0), (x0, y1))), (0, -1, ((x0, y0), (x1, y0)))):
            nb = fl.get((a + da, b + db))
            (p0, p1) = ex
            if nb is None:
                lo, hi = zz, zz + wall_h
            elif abs(nb - zz) > step and (da, db) in ((1, 0), (0, 1)):          # each ledge once
                lo, hi = min(zz, nb), max(zz, nb)
            else:
                continue
            tris += [((p0[0], p0[1], lo), (p1[0], p1[1], lo), (p1[0], p1[1], hi)), ((p0[0], p0[1], lo), (p1[0], p1[1], hi), (p0[0], p0[1], hi))]
    return np.array(tris, np.float32).reshape(-1, 3, 3), min(len(stems), max_demos)


# ---- distance queries -------------------------------------------------------------------------------------------------------
class Geo:
    """wall segments in a uniform grid for fast nearest-wall distance"""

    def __init__(self, name):
        d = json.load(open(os.path.join(OUT, name + '.json')))
        self.name, self.bounds = name, d['bounds']
        W = np.array(d['walls'], np.float64).reshape(-1, 6)
        W = W[(W[:, 5] - W[:, 4]) >= 20]                          # ignore very low trim
        self.W = W
        self.cell = 192.0
        gx0, gy0 = self.bounds[0] - 256, self.bounds[1] - 256
        nx = int((self.bounds[2] + 256 - gx0) / self.cell) + 2; ny = int((self.bounds[3] + 256 - gy0) / self.cell) + 2
        lists = [[] for _ in range(nx * ny)]
        for i, w in enumerate(W):
            x0, x1 = sorted([w[0], w[2]]); y0, y1 = sorted([w[1], w[3]])
            for cx in range(int((x0 - gx0) / self.cell), int((x1 - gx0) / self.cell) + 1):
                for cy in range(int((y0 - gy0) / self.cell), int((y1 - gy0) / self.cell) + 1):
                    if 0 <= cx < nx and 0 <= cy < ny:
                        lists[cx * ny + cy].append(i)
        self.ptr = np.r_[0, np.cumsum([len(l) for l in lists])].astype(np.int64)
        self.idx = np.array([i for l in lists for i in l], np.int64)
        self.g = (gx0, gy0, nx, ny)

    def wall_dist(self, x, y, z, maxd=300.0):
        """distance (u) from (x,y) to the nearest wall segment overlapping the body height [z, z+72]; maxd if none. arrays in, array out."""
        return _wall_dist(np.ascontiguousarray(x, np.float64), np.ascontiguousarray(y, np.float64), np.ascontiguousarray(z, np.float64),
                          self.W, self.ptr, self.idx, self.g[0], self.g[1], self.g[2], self.g[3], self.cell, maxd)


    def rays(self, x, y, z, ang, n=8, maxd=300.0):
        """distance to the first wall along n rays at ang + k*360/n (ang in radians, per point), walls overlapping [z+8, z+72]; maxd if none. -> (N, n)"""
        return _rays(np.ascontiguousarray(x, np.float64), np.ascontiguousarray(y, np.float64), np.ascontiguousarray(z, np.float64), np.ascontiguousarray(ang, np.float64),
                     int(n), self.W, self.ptr, self.idx, self.g[0], self.g[1], self.g[2], self.g[3], self.cell, maxd)

    def segments_near(self, x, y, z, r=1000.0):
        """wall segments (x0,y0,x1,y1) within r of (x,y) that overlap the body height at z (for the arena's walls)"""
        W = self.W
        m = (W[:, 5] >= z + 8.0) & (W[:, 4] <= z + 72.0)
        W = W[m]
        dx, dy = W[:, 2] - W[:, 0], W[:, 3] - W[:, 1]
        L2 = np.maximum(dx * dx + dy * dy, 1e-9)
        t = np.clip(((x - W[:, 0]) * dx + (y - W[:, 1]) * dy) / L2, 0, 1)
        d = np.hypot(x - (W[:, 0] + t * dx), y - (W[:, 1] + t * dy))
        return W[d < r, :4]


@nb.njit(cache=True)
def _rays(x, y, z, ang, nr, W, ptr, idx, gx0, gy0, nx, ny, cell, maxd):
    n = len(x)
    out = np.full((n, nr), maxd)
    r = int(maxd / cell) + 1
    for k in range(n):
        if not (np.isfinite(x[k]) and np.isfinite(y[k]) and np.isfinite(z[k])):
            continue
        cx = int((x[k] - gx0) / cell); cy = int((y[k] - gy0) / cell)
        for ax in range(max(cx - r, 0), min(cx + r + 1, nx)):
            for ay in range(max(cy - r, 0), min(cy + r + 1, ny)):
                c = ax * ny + ay
                for q in range(ptr[c], ptr[c + 1]):
                    w = W[idx[q]]
                    if w[5] < z[k] + 8.0 or w[4] > z[k] + 72.0:
                        continue
                    ex = w[2] - w[0]; ey = w[3] - w[1]
                    for j in range(nr):
                        a = ang[k] + j * 2.0 * np.pi / nr
                        dx = np.cos(a); dy = np.sin(a)
                        den = dx * ey - dy * ex
                        if abs(den) < 1e-9:
                            continue
                        qx = w[0] - x[k]; qy = w[1] - y[k]
                        t = (qx * ey - qy * ex) / den          # along the ray
                        u = (qx * dy - qy * dx) / den          # along the segment
                        if t > 0 and 0.0 <= u <= 1.0 and t < out[k, j]:
                            out[k, j] = t
    return out


@nb.njit(cache=True)
def _wall_dist(x, y, z, W, ptr, idx, gx0, gy0, nx, ny, cell, maxd):
    n = len(x)
    out = np.full(n, maxd)
    r = int(maxd / cell) + 1
    for k in range(n):
        if not (np.isfinite(x[k]) and np.isfinite(y[k]) and np.isfinite(z[k])):
            out[k] = np.nan
            continue
        cx = int((x[k] - gx0) / cell); cy = int((y[k] - gy0) / cell)
        best = maxd
        for ax in range(max(cx - r, 0), min(cx + r + 1, nx)):
            for ay in range(max(cy - r, 0), min(cy + r + 1, ny)):
                c = ax * ny + ay
                for q in range(ptr[c], ptr[c + 1]):
                    w = W[idx[q]]
                    if w[5] < z[k] + 8.0 or w[4] > z[k] + 72.0:
                        continue
                    dx = w[2] - w[0]; dy = w[3] - w[1]
                    L2 = dx * dx + dy * dy
                    t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((x[k] - w[0]) * dx + (y[k] - w[1]) * dy) / L2))
                    d = np.hypot(x[k] - (w[0] + t * dx), y[k] - (w[1] + t * dy))
                    if d < best:
                        best = d
        out[k] = best
    return out


_cache = {}


def geo(name):
    if name not in _cache:
        if not os.path.exists(os.path.join(OUT, name + '.json')):
            build(name)
        _cache[name] = Geo(name) if os.path.exists(os.path.join(OUT, name + '.json')) else None
    return _cache[name]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--maps', default=''); ap.add_argument('--all', action='store_true'); ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    names = [m for m in a.maps.split(',') if m]
    if a.all:
        from demo.fulldata import FULL
        ms = set()
        for s in os.listdir(FULL):
            try:
                ms.add(json.load(open(os.path.join(FULL, s, 'meta.json')))['map'])
            except Exception:  # noqa
                pass
        names = sorted(ms)
    st = {}
    for n in names:
        try:
            r = build(n, a.force)
        except Exception as e:  # noqa
            r = 'error: %s' % str(e)[:80]
        st.setdefault(r, []).append(n)
    print({k: (len(v) if k in ('ok', 'cached') else v) for k, v in st.items()})


if __name__ == '__main__':
    main()
