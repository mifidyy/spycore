"""Operational versions of the tutorial's vocabulary ([op] = our thresholds; the author gives none).

victim_level(row)  -> '0' | '1' | '3' | '3j' | '4' | '4.1' | 'mixed'   from the victim's movement in the 1 s before a swing
stab_type(row)     -> 'backpedal' | 'glue' | 'matador' | 'circle' | 'other'   from the spy's own real keys
PRESCRIBED: the stab the author recommends per level (used by the matched-vs-mismatched test)
"""
import numpy as np

LEVEL_NAMES = {'0': 'level 0/2: W and S only, no strafe', '1': 'level 1: strafes towards you', '1i': 'level 1 inside: strafes towards you and turns the strafe', '3': 'level 3: jukes between two spots',
               '3j': 'level 3 juking (very fast reversals)', '4': 'level 4: goes around you, lets you pass', '4.1': 'level 4.1: attacks from the side, then backs off',
               '4.2': 'level 4.2: goes around you and keeps widening the circle', '4.3': 'level 4.3: cuts the inside of your curve (corners, also in the open)', 'mixed': 'mixed / unclassified'}
# the ONE stab the app shows per level (TODO Direction; mirrored by LV[...].counter in spycoach/app/common.js). PRESCRIBED below is the study's coarser version (claims C10).
COUNTER = {'0': 'matador', '1': 'circle strafe', '1i': 'inside stab', '3': 'level 3 stab', '3j': 'glue', '4': 'level 4 stab', '4.1': 'glue',
           '4.2': 'cut him off early', '4.3': '.3 stab'}           # just the stab's name (UPDATE 2026-11-27); the how-to lives in common.js LV[...].how and the glossary


# User-confirmed class profiles. Fight recognition never uses identities or these labels.
# They are player data, so they live in the local settings file ($TF2SPY_DATA/settings.json, see spycore/paths.py):
# "confirmed_profiles": {"<steamid64>": {"<class id>": "<label>"}}, "confirmed_profile_names": {"<steamid64>": "<name>"}
def _confirmed():
    from spycore.paths import settings
    s = settings()
    profiles = {str(sid): {int(c): lab for c, lab in classes.items()} for sid, classes in s.get('confirmed_profiles', {}).items()}
    return profiles, {str(k): v for k, v in s.get('confirmed_profile_names', {}).items()}


CONFIRMED_PROFILES, CONFIRMED_PROFILE_NAMES = _confirmed()


def confirmed_level(sid, cls=None):
    classes = CONFIRMED_PROFILES.get(sid, {})
    return next(iter(classes.values()), None) if cls is None else classes.get(int(cls))


def counter_code(label):
    """which level's stab applies to a profile label ('1', '3/1', '1 inside', '4/4.1', '3/4 + 1' ...): 3/1 -> the level 3 stab, 3/4 -> the level 4 stab, 3/4.1 -> glue"""
    if not label:
        return None
    base = label.split(' + ')[0].strip()
    if '4.3' in base.split('/'):
        return '4.3'                                                     # the corner cutting decides the stab (.3 stab), whatever level he keeps you in place with
    if base == '1 inside' or base.endswith('/1 inside'):
        return '1i'
    if base.startswith('3/'):
        rest = base[2:]
        return {'1': '3', '4': '4', '4/4.1': '4.1', '4.1': '4.1', '4.2': '4.2', '0': '3'}.get(rest, '3')
    return {'4/4.1': '4.1'}.get(base, base if base in COUNTER else None)


PRESCRIBED = {'0': 'matador', '1': 'circle', '1i': 'inside', '3': 'glue', '3j': 'glue', '4': 'backpedal', '4.1': 'glue'}


def victim_level(r):
    if not np.isfinite(r['v_strafe']) or r['v_obs'] < 12:
        return None
    if r['v_still'] >= 0.6 or r['v_strafe'] < 0.25:
        return '0'
    if r['v_rev'] >= 3 and abs(r['v_vr_1s']) < 50:
        return '3j' if r['v_rev'] >= 6 else '3'
    if r['v_vr_1s'] > 60:
        return '1'
    if r['v_vr_1s'] < -60:
        return '4.1' if (r['v_vr_first'] > 30 and r['v_vr_second'] < -60) else '4'
    return 'mixed'


def stab_type(r):
    if not r['s_have_keys']:
        return None
    if r['s_back'] >= 0.5:
        return 'backpedal'
    if r['s_w'] >= 0.6 and r['d_close_s'] >= 0.5:
        return 'glue'
    if r['s_rev_07'] >= 1:
        return 'matador'
    if r['s_commit_s'] >= 0.9 and r['s_w'] < 0.35 and r['s_rev_12'] == 0:
        return 'circle'
    return 'other'
