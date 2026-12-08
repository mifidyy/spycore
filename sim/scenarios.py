"""scenarios.py — wall layouts and initial conditions (2D). All walls are axis-aligned boxes (xmin,ymin,xmax,ymax)."""
import numpy as np

FAR = np.array([1e9, 1e9, 1e9 + 1, 1e9 + 1])


def _pad(boxes_list, N, K):
    W = np.tile(FAR, (N, K, 1))
    for i, b in enumerate(boxes_list):
        W[:, i, :] = b
    return W


def arena(N, half=700.0, thick=100.0, extra=()):
    """closed square arena [-half,half]^2 plus extra boxes (list of (xmin,ymin,xmax,ymax))."""
    h, t = half, thick
    boxes = [(-h - t, -h - t, -h, h + t), (h, -h - t, h + t, h + t), (-h - t, -h - t, h + t, -h), (-h - t, h, h + t, h + t)]
    boxes += list(extra)
    return _pad(boxes, N, len(boxes))


def open_arena(N, half=700.0):
    return arena(N, half)


def corner(N, half=700.0, arm=300.0, thick=40.0):
    """a free-standing wall segment (an 'L' made of two boxes) near the centre to hide behind"""
    return arena(N, half, extra=[(100.0, -arm, 100.0 + thick, arm), (100.0, arm - thick, 100.0 + arm, arm)])


def corridor(N, width=160.0, length=700.0, thick=40.0):
    """long corridor along x with width `width`; A and B inside."""
    w = width / 2
    return _pad([(-length, w, length, w + thick), (-length, -w - thick, length, -w), (-length - thick, -w - thick, -length, w + thick),
                 (length, -w - thick, length + thick, w + thick)], N, 4)


def initial_open(N, rng, R0=350.0, B_yaw_err_deg=10.0, A_bearing_range_deg=60.0, mirror=True):
    """B at origin; A at distance R0, B-frame bearing uniform in +-A_bearing_range (so A starts in B's front arc); B faces A with small error."""
    th = np.radians(rng.uniform(-A_bearing_range_deg, A_bearing_range_deg, N))
    yB0 = rng.uniform(-np.pi, np.pi, N) if False else np.zeros(N)
    pB = np.zeros((N, 2))
    # world: B faces yaw yB0 ; A at bearing th relative to B's forward
    pA = np.stack([R0 * np.cos(yB0 + th), R0 * np.sin(yB0 + th)], axis=1)
    yA = np.arctan2(-pA[:, 1], -pA[:, 0])
    yB = yB0 + np.radians(rng.normal(0, B_yaw_err_deg, N)) + th    # B roughly facing A
    return pA, yA, pB, yB
