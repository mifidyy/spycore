"""Observable defender response to one sustained lateral Spy knife approach."""
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from demo.blacklist import blocked
from demo.mapgeo import Geo, OUT as MAPS
from demo.opp_features import wrap

VERSION = 1
HORIZON_S = 0.30
RESPONSES = ('tracking', 'turns_inward', 'other')


@dataclass(frozen=True)
class Opportunity:
    block: int
    observed: int
    end: int
    context: tuple
    side: int
    toward: np.ndarray
    lateral: np.ndarray
    current_motion: np.ndarray
    defender_yaw: float
    response: int | None


def response_index(motion, yaw_change, toward, lateral, side):
    """Tracking is shared lateral motion. Turning inward needs both view turn and inward motion."""
    if abs(yaw_change) >= 45 and motion @ toward >= 85:
        return 1
    if side * (motion @ lateral) >= 65 and abs(yaw_change) < 45:
        return 0
    return 2


@lru_cache(maxsize=8)
def geometry(map_name):
    return Geo(map_name) if map_name and (Path(MAPS) / (map_name + ".json")).is_file() else None


def opportunities(pt, a, b, states, *, stop=None):
    """One onset per sustained approach, with optional causal truncation at a replay bound.

    Canonical tracks interpolate across up to six corrected ticks. Use only
    samples at least that far behind the decision, and only score a response
    as known after its last sample has cleared the same lag.
    """
    if a == b or blocked(pt.meta['map']):
        return []
    dt = pt.block_s
    lag = math.ceil(6 / pt.meta['block'])
    lookback = max(2, round(0.18 / dt))
    horizon = max(1, round(HORIZON_S / dt))
    cooldown = math.ceil(1.0 / dt)
    cap = min(len(pt.grid), stop if stop is not None else len(pt.grid))
    i = np.arange(lookback + lag, cap) - lag
    if not len(i):
        return []
    A = pt.A
    xyz = np.stack([A[f][:cap, [a, b]] for f in ('x', 'y', 'z')], axis=2)
    past = i - lookback
    velocity = (xyz[i, :, :2] - xyz[past, :, :2]) / (lookback * dt)
    delta = xyz[i, 0, :2] - xyz[i, 1, :2]
    distance = np.linalg.norm(delta, axis=1)
    toward = delta / np.maximum(distance, 1)[:, None]
    lateral = np.c_[-toward[:, 1], toward[:, 0]]
    a_lateral = (lateral * velocity[:, 0]).sum(1)
    a_inward = -(toward * velocity[:, 0]).sum(1)
    b_lateral = (lateral * velocity[:, 1]).sum(1)
    yaw = A['yaw'][i, b]
    bearing = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
    facing = abs(wrap(bearing - yaw))
    live = np.isfinite(xyz).all(axis=2) & (A['hp'][:cap, [a, b]] > 0)
    valid = (live.all(1) & (A['cls'][:cap, a] == 8)
             & np.isin(A['cls'][:cap, b], range(1, 10))
             & np.isin(A['team'][:cap, a], [2, 3]) & np.isin(A['team'][:cap, b], [2, 3])
             & (A['team'][:cap, a] != A['team'][:cap, b]))
    candidate = ((distance >= 70) & (distance <= 240)
                 & (abs(xyz[i, 0, 2] - xyz[i, 1, 2]) <= 40)
                 & (facing <= 75) & (a_inward >= 35)
                 & (abs(a_lateral) >= 85) & (states['knife'][i, a] == 1)
                 & (states['cloaked'][i, a] == 0) & (states['cloaked'][i, b] == 0))
    for offset in range(lookback + 1):
        candidate &= valid[i - offset] & (A['cls'][i - offset, b] == A['cls'][i, b])
    onsets = np.flatnonzero(candidate & ~np.r_[False, candidate[:-1]])
    gg = geometry(pt.meta['map'])
    walls = gg.wall_dist(*xyz[i[onsets], 1].T, maxd=96) if gg and len(onsets) else np.full(len(onsets), np.nan)
    result = []
    last = -cooldown
    for row, wall in zip(onsets, walls):
        observed = int(i[row])
        block = observed + lag
        if block - last < cooldown:
            continue
        last = block
        end = block + horizon
        side = 1 if a_lateral[row] > 0 else -1
        wall_key = 'unknown' if np.isnan(wall) else 'near wall' if wall <= 64 else 'open'
        weapon = ('unknown' if not states['wknown'][observed, b] else
                  'knife' if states['knife'][observed, b] else
                  'other melee' if states['melee'][observed, b] else 'ranged')
        cls = int(A['cls'][observed, b])
        context = (cls, weapon, wall_key, bool(distance[row] < 140),
                   bool(facing[row] >= 40), bool(side * b_lateral[row] >= 65))
        event = None
        if end + lag < cap and valid[observed:end + 1].all() and (A['cls'][block:end + 1, b] == cls).all():
            change = wrap(A['yaw'][end, b] - A['yaw'][block, b])
            if np.isfinite(change):
                motion = (xyz[end, 1, :2] - xyz[block, 1, :2]) / (horizon * dt)
                event = response_index(motion, change, toward[row], lateral[row], side)
        result.append(Opportunity(block, observed, end, context, side, toward[row],
                                  lateral[row], velocity[row, 1], float(yaw[row]), event))
    return result

def keys(context):
    return (tuple(context), tuple(context[i] for i in (0, 1, 2, 5)),
            tuple(context[i] for i in (2, 5)), ())


def population(model, context):
    """Shrink finer buckets to broader populations, also returning exact support."""
    prior = np.full(len(RESPONSES), 1 / len(RESPONSES))
    matched = keys(context)
    for key in reversed(matched):
        count = np.asarray(model.get(key, [0] * len(RESPONSES)))
        prior = (count + 12 * prior) / (count.sum() + 12)
    return prior, model.get(matched[0], [0] * len(RESPONSES))


def personalize(prior, count):
    return (count + 8 * prior) / (count.sum() + 8)


