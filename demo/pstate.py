"""Player state over time from the parser's pstate.bin (demo/parser_rs/src/pstate.rs): active weapon, cloak, disguise,
Dead Ringer, the knife's 'ready to backstab' (hand raised) flag, demoman shield charge. Built by `python -m demo.dump_pstate`.

blocks(pt) -> dict of (n_blocks, n_cols) arrays on the track-store grid (step function: the last record at or before each block tick).
  known     1 = a pstate record exists for this column at this block (0 = demo not re-parsed, or no record yet -> all other fields 0)
  wknown    1 = the active weapon is known (its entity was networked to the recorder)
  knife     active weapon is a knife (CTFKnife)          melee  active weapon is any melee weapon
  cloaked   TF_COND_STEALTHED (4)                        disguised  TF_COND_DISGUISED (3)      disguising  TF_COND_DISGUISING (2)
  feign     TF_COND_FEIGN_DEATH (13): Dead Ringer triggered (fake death, cloaked)             dr_out   m_bFeignDeathReady: Dead Ringer out
  backstab  the knife's m_bReadyToBackstab (the hand is raised: a backstab is possible right now), any spy whose knife entity is networked
  charging  TF_COND_SHIELD_CHARGE (17)                   shield  m_bShieldEquipped           charge  m_flChargeMeter (0..100)
  cloak     m_flCloakMeter (0..100)                      dclass  disguise class (0 = none)      wdef  item definition index of the active weapon (0 = unknown)
Facts from the SDK (game/shared/tf/tf_shareddefs.h, tf_player_shared.cpp, tf_weapon_knife.cpp); none of these fields are guesses.
"""
import json, os
import numpy as np
from spycore.paths import DATA

FULL = os.path.join(DATA, 'full')
DT = np.dtype([('tick', '<u4'), ('ent', '<u2'), ('cond', '<u4', (5,)), ('wclass', '<u2'), ('wdef', '<u4'), ('dteam', 'u1'), ('dclass', 'u1'),
               ('cloak', 'u1'), ('charge', 'u1'), ('flags', 'u1'), ('active', '<u4')])
MELEE = {'CTFKnife', 'CTFBat', 'CTFBat_Wood', 'CTFBat_Fish', 'CTFBat_Giftwrap', 'CTFShovel', 'CTFFireAxe', 'CTFBottle', 'CTFSword', 'CTFDecapitationMeleeBase',
         'CTFStickBomb', 'CTFFists', 'CTFWrench', 'CTFRobotArm', 'CTFBonesaw', 'CTFClub', 'CTFKatana', 'CTFBreakableMelee', 'CTFSlap', 'CTFBreakableSign'}
FIELDS = ['known', 'wknown', 'knife', 'melee', 'cloaked', 'disguised', 'disguising', 'feign', 'dr_out', 'backstab', 'charging', 'shield', 'charge', 'cloak', 'dclass', 'wdef']


def available(stem):
    return os.path.exists(os.path.join(FULL, stem, 'pstate.bin'))


def load(stem):
    """raw records + server class names, or (None, None) when the demo has not been re-parsed"""
    d = os.path.join(FULL, stem)
    if not available(stem):
        return None, None
    return np.fromfile(os.path.join(d, 'pstate.bin'), DT), json.load(open(os.path.join(d, 'classes.json')))


def per_record(a, names):
    """decoded per-record fields (arrays aligned with a)"""
    c0 = a['cond'][:, 0]
    bit = lambda b: ((c0 >> b) & 1).astype(np.float32)
    wk = ((a['flags'] >> 3) & 1).astype(bool)
    wname = np.array([names[w] if (k and w < len(names)) else '' for w, k in zip(a['wclass'], wk)])
    return dict(known=np.ones(len(a), np.float32), wknown=wk.astype(np.float32),
                knife=(wname == 'CTFKnife').astype(np.float32), melee=np.isin(wname, list(MELEE)).astype(np.float32),
                cloaked=bit(4), disguised=bit(3), disguising=bit(2), feign=bit(13), dr_out=(a['flags'] & 1).astype(np.float32),
                backstab=((a['flags'] >> 1) & 1).astype(np.float32), charging=bit(17), shield=((a['flags'] >> 2) & 1).astype(np.float32),
                charge=a['charge'].astype(np.float32), cloak=a['cloak'].astype(np.float32), dclass=a['dclass'].astype(np.float32),
                wdef=np.where(wk, a['wdef'], 0).astype(np.float32)), wname


def blocks(pt):
    """fields on pt's block grid, (n_blocks, n_cols) float32; all zeros (known = 0) when the demo has no pstate.bin"""
    n, m = len(pt.grid), len(pt.cols)
    out = {k: np.zeros((n, m), np.float32) for k in FIELDS}
    a, names = load(pt.stem)
    if a is None or len(a) == 0:
        return out
    rec, _ = per_record(a, names)
    g = pt.grid.astype(np.int64)
    for c, col in enumerate(pt.cols):
        ix = np.flatnonzero(a['ent'] == col['ent'])
        if len(ix) == 0:
            continue
        tk = a['tick'][ix].astype(np.int64)
        j = np.searchsorted(tk, g, side='right') - 1
        ok = (j >= 0) & (g >= col['t_from']) & (g < col['t_to'])
        jj = ix[np.clip(j, 0, len(ix) - 1)]
        for k in FIELDS:
            out[k][:, c] = np.where(ok, rec[k][jj], 0.0)
    return out
