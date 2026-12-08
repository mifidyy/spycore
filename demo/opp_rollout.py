"""Monte-Carlo rollouts of an opponent (B) from a real state, driven by the learned policy (demo/opp_model.py) and the validated SDK physics.
A (the other player) is a given real/scripted path; B reacts to A as the policy was trained to (A seen 0.12 s late)."""
import os, pickle
import numpy as np
from sim import core
from demo.fulldata import TICK
from demo.decode_keys import BLOCK, COMBOS
from demo.opp_features import make_features, DELAY_BLOCKS, FEATURES
from demo.opp_model import MODELS, DY_EDGES

KF = np.array([c[0] for c in COMBOS], float); KS = np.array([c[1] for c in COMBOS], float)


class Policy:
    def __init__(self, name='generic', yaw_jit=1.0, temp=1.0):
        self.yaw_jit = yaw_jit; self.temp = temp          # yaw_jit: 1.0 = uniform inside the sampled bin, 0 = bin centre; temp<1 sharpens the class probabilities
        d = pickle.load(open(os.path.join(MODELS, name + '.pkl'), 'rb'))
        self.mk, self.md = d['models']['key'], d['models']['dy']
        self.name = name

    def _draw(self, model, X, rng, n_cls):
        p = model.predict_proba(X)
        if self.temp != 1.0:
            p = p ** (1.0 / self.temp); p = p / p.sum(1, keepdims=True)
        c = np.cumsum(p, 1); u = rng.random(len(X))[:, None]
        k = (u > c).sum(1).clip(0, p.shape[1] - 1)
        return model.classes_[k]

    def sample(self, X, rng):
        k = self._draw(self.mk, X, rng, 9)
        b = self._draw(self.md, X, rng, len(DY_EDGES) - 1)
        lo, hi = DY_EDGES[b], DY_EDGES[b + 1]
        mid = 0.5 * (lo + hi)
        dy = mid + (hi - lo) * 0.5 * self.yaw_jit * (2 * rng.random(len(X)) - 1)
        dy = np.where(np.abs(dy) > 100, np.sign(dy) * (30 + 20 * rng.random(len(X))), dy)   # outermost bins are open-ended: cap
        return k.astype(int), dy


def rollout(policy, rng, Bh, Ap, n_blocks, M, cls, ping, Bz, Az, v0):
    """Bh: dict of (n,6) arrays x,y,yaw,kf,ks (history incl. current block = last col).
    Ap: dict of (n, n_blocks+2) arrays x,y,yaw,z of A at blocks g0-4 .. g0+n_blocks-2 (A is seen DELAY_BLOCKS late; window of 3 per step).
    Returns B path (n, n_blocks+1) x,y,yaw and chosen keys."""
    n = len(Bh['x'])
    x = Bh['x'].copy(); y = Bh['y'].copy(); yaw = Bh['yaw'].copy(); kf = Bh['kf'].copy(); ks = Bh['ks'].copy()
    px = [x[:, -1].copy()]; py = [y[:, -1].copy()]; pyaw = [yaw[:, -1].copy()]
    v = v0.copy()
    Bz6 = np.repeat(Bz[:, None], 6, 1); Az3 = np.repeat(Az[:, None], 3, 1)
    for m in range(n_blocks):
        W = slice(m, m + 3)
        X = make_features(x, y, yaw, kf, ks, Bz6, Ap['x'][:, W], Ap['y'][:, W], Ap['yaw'][:, W], Az3, cls, ping)
        k, dy = policy.sample(X, rng)
        f, s = KF[k], KS[k]
        y0 = yaw[:, -1]
        pos = np.c_[x[:, -1], y[:, -1]]
        for t in range(BLOCK):
            yw = np.radians(y0 + dy * (t + 1) / BLOCK)
            v = core.friction_step(v, TICK)
            v = core.walk_accel(v, yw, f, s, np.full(n, M), TICK)
            pos = pos + v * TICK
        kf[:, -1] = f; ks[:, -1] = s                      # key of the block just simulated (history convention: col -2 after the shift)
        for arr in (x, y, yaw, kf, ks):
            arr[:, :-1] = arr[:, 1:]
        x[:, -1] = pos[:, 0]; y[:, -1] = pos[:, 1]; yaw[:, -1] = (y0 + dy) % 360; kf[:, -1] = 0.0; ks[:, -1] = 0.0
        px.append(pos[:, 0].copy()); py.append(pos[:, 1].copy()); pyaw.append(yaw[:, -1].copy())
    return np.stack(px, 1), np.stack(py, 1), np.stack(pyaw, 1)
