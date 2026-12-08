"""Offline family read from observed pair geometry; ends are exclusive."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from cstrafe import movement


MODEL = Path(__file__).with_name("recognizer_weights.json")
FEATURES = ("near", "both_aim", "mutual_lateral", "mirrors", "orbits",
            "longest_mirror", "longest_orbit", "aligned", "rotation",
            "subject_closes", "opponent_closes", "subject_turns", "alone",
            "toward_opponent_view", "toward_own_view", "facing_offset", "free_side",
            "approach_mirror", "approach_orbit")
CLASSES = ("other", "1", "4")


def features(pt, subject, opponent, start, end):
    if end - start < 6:
        return None
    p, valid = movement.pair_exchange(pt, subject, opponent, start, end)
    dt = pt.block_s
    both = valid & (abs(p["aim_a"]) < 65) & (abs(p["aim_b"]) < 80)
    a, b = p["vt_a"], -p["vt_b"]
    lateral = both & (np.minimum(abs(a), abs(b)) > movement.LAT_MIN)
    mirrors, arcs = movement.exchange_masks(p, valid, dt)
    def longest(mask):
        return min(2., max((hi - lo for lo, hi in movement.runs(mask)), default=0) * dt)
    def average(v, mask):
        return float(np.mean(v[mask])) if mask.any() else 0.
    nearby = np.zeros_like(valid)
    for i in (subject, opponent):
        x, y, z = (pt.A[k][start:end] for k in ("x", "y", "z"))
        close = ((x - x[:, i:i+1])**2 + (y - y[:, i:i+1])**2 < 300**2) & (abs(z - z[:, i:i+1]) < 150)
        close[:, [subject, opponent]] = False
        nearby |= close.any(axis=1)
    values = [valid.mean(), both.mean(), lateral.mean(), mirrors.mean(), arcs.mean(),
              longest(mirrors), longest(arcs), average(np.sign(a*b), lateral),
              average(np.clip(abs(p["orb"])/180, 0, 2), both & np.isfinite(p["orb"])),
              average(p["vr_a"] > 50, both), average(p["vr_b"] > 50, both),
              average(abs(p["yawrate_a"]) > 90, both), (both & ~nearby).mean()]
    # Which way does the subject step after leaving the middle of the
    # opponent's screen? The opponent can stand still throughout this cue.
    lag = max(1, round(.18 / dt))
    for field, sign in (("aim_b", -1), ("aim_a", 1)):
        # Relative to the line from the subject to the opponent, the left
        # tangent changes sign when viewed from the opposite endpoint.
        err = p[field][:-lag]
        usable = both[:-lag] & both[lag:] & (abs(err) > 7) & (abs(a[lag:]) > movement.LAT_MIN)
        values.append(average(sign * np.sign(err * a[lag:]), usable))
    values.extend([average(abs(p["aim_b"]) / 90, both),
                   average(abs(p["aim_b"]) > 35, both),
                   average(mirrors, both & (p["vr_b"] > 40)),
                   average(arcs, both & (p["vr_b"] > 40))])
    return np.asarray(values) if valid.any() else None


@lru_cache(maxsize=1)
def weights():
    data = json.loads(MODEL.read_text())
    if tuple(data["features"]) != FEATURES or tuple(data["classes"]) != CLASSES:
        raise ValueError("incompatible movement recognition model")
    return data


def estimate(values, model):
    if values is None:
        return None
    logits = np.asarray(model["coef"]) @ values + model["bias"]
    scores = np.exp(logits - logits.max())
    scores /= scores.sum()
    i = int(scores.argmax())
    if i == 0 or scores[i] < model["minimum_score"]:
        return None
    return CLASSES[i]


def clip_family(pt, subject, opponent, start, end):
    return estimate(features(pt, subject, opponent, start, end), weights())
