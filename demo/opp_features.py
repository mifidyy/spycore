"""Single definition of the opponent-policy features (used by the dataset builder AND by rollouts, so they cannot diverge).
All inputs are arrays over n rows. B = actor (the model), A = the other player, seen with a delay of DELAY_BLOCKS blocks.
Bh_*: B history, shape (n, 6) = blocks idx-5 .. idx (last column = current block). Ah_*: A at delayed block j=idx-DELAY: shape (n, 3) = j-2, j-1, j."""
import numpy as np
from demo.fulldata import TICK
from demo.decode_keys import BLOCK

DELAY_BLOCKS = 2
FEATURES = ['range', 'sin_beta', 'cos_beta', 'sin_eps', 'cos_eps', 'bvf', 'bvs', 'bspeed', 'avf', 'avs', 'aspeed', 'closing', 'dyaw1', 'dyaw2', 'dyaw4',
            'kf1', 'ks1', 'kf2', 'ks2', 'side_switches', 'since_side_switch', 'dz', 'cls', 'ping', 'a_speed_cmp', 'range_rate_b', 'vrel_tang', 'vrel_rad']


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def make_features(Bx, By, Byaw, Bkf, Bks, Bz, Ax, Ay, Ayaw, Az, cls, ping):
    h = BLOCK * TICK
    xb, yb_, ywb = Bx[:, -1], By[:, -1], Byaw[:, -1]
    yb = np.radians(ywb); ya = np.radians(Ayaw[:, -1])
    dx = Ax[:, -1] - xb; dy = Ay[:, -1] - yb_
    rng = np.hypot(dx, dy)
    beta = np.arctan2(dy, dx) - yb
    eps = ya - np.arctan2(-dy, -dx)
    bv = np.c_[(xb - Bx[:, -3]) / (2 * h), (yb_ - By[:, -3]) / (2 * h)]
    av = np.c_[(Ax[:, -1] - Ax[:, 0]) / (2 * h), (Ay[:, -1] - Ay[:, 0]) / (2 * h)]
    fwdb = np.c_[np.cos(yb), np.sin(yb)]; rtb = np.c_[np.sin(yb), -np.cos(yb)]
    u = np.c_[dx, dy] / np.maximum(rng, 1e-6)[:, None]; tang = np.c_[-u[:, 1], u[:, 0]]
    rel_v = av - bv
    dy1 = wrap(ywb - Byaw[:, -2]); dy2 = wrap(ywb - Byaw[:, -3]); dy4 = wrap(ywb - Byaw[:, -5])
    ks_prev = Bks[:, :-1]                                   # blocks idx-5 .. idx-1 (decoded keys of past blocks)
    n = len(xb)
    ss = np.zeros(n); since = np.full(n, 8.0)
    # side-key switches among nonzero entries of the last 5 past blocks
    nzmask = (ks_prev != 0) & np.isfinite(ks_prev)
    last_val = np.full(n, np.nan); cnt = np.zeros(n); last_switch_pos = np.full(n, -1.0)
    for c in range(ks_prev.shape[1]):
        v = ks_prev[:, c]; m = nzmask[:, c]
        sw = m & np.isfinite(last_val) & (v != last_val)
        cnt += sw; last_switch_pos = np.where(sw, c, last_switch_pos)
        last_val = np.where(m, v, last_val)
    ss = cnt
    since = np.where(last_switch_pos >= 0, ks_prev.shape[1] - last_switch_pos, 8.0)
    bsp = np.hypot(*bv.T); asp = np.hypot(*av.T)
    X = np.c_[rng, np.sin(beta), np.cos(beta), np.sin(eps), np.cos(eps), (bv * fwdb).sum(1), (bv * rtb).sum(1), bsp, (av * fwdb).sum(1), (av * rtb).sum(1), asp,
              (rel_v * u).sum(1), dy1, dy2, dy4, Bkf[:, -2], Bks[:, -2], Bkf[:, -3], Bks[:, -3], ss, since, Az[:, -1] - Bz[:, -1], cls, ping,
              asp / np.maximum(bsp, 1.0), (bv * u).sum(1), (rel_v * tang).sum(1), (rel_v * u).sum(1)]
    return X.astype(np.float32)
