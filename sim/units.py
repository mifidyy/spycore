"""units.py — conversion between the abstract (dimensionless) cues used in the analysis/playbook and real-game units from profile_real.yaml.
All real numbers here are inputs from the profile (code-verified or swept); nothing in this file is measured gameplay."""
HULL_WIDTH_U = 48.0          # code-verified  (tf_gamerules.cpp:1345-1346 -> 2*24)
STRIKE_REACH_U = 48.0        # code-verified  (tf_weaponbase_melee.cpp:164-181)
SWING_HULL_HALF_U = 18.0     # code-verified  (tf_weaponbase_melee.cpp:395-396)
MAX_CENTRE_DIST_AXIS_U = 48.0 + 18.0 + 24.0   # = 90, dead ahead
CONTACT_DIST_AXIS_U = 48.0   # enemy hulls cannot overlap
TICK_S = 0.015               # engine default (const.h:31)
LERP_S = 0.1                 # cl_interp default (cdll_bounded_cvars.cpp)


def widths(u):
    """range in hull widths"""
    return u / HULL_WIDTH_U


def to_units(w):
    return w * HULL_WIDTH_U


def vtau(speed_u_s, tau_s, one_way_latency_s=0.03, lerp_s=LERP_S):
    """distance a mover covers during B's total information delay (reaction + display)"""
    return speed_u_s * (tau_s + one_way_latency_s + lerp_s)


def rstar_theory(vA_u_s, tau_s, one_way_latency_s=0.03, lerp_s=LERP_S, beta0_deg=10.0):
    """bearing-rate critical range for a delay-only tracker (E4): range at which A's LOS rate x B's total delay reaches (90 deg - beta0)."""
    import math
    return vA_u_s * (tau_s + one_way_latency_s + lerp_s) / (math.pi / 2 - math.radians(beta0_deg))
