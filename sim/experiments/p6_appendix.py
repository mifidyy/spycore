"""Phase 6 — appendix claims. Each testable claim: a matching scripted B (implemented in >=2 structurally different ways where possible) and the claimed
counter vs baselines (direct approach, constant lateral motion). Verdict categories: code-verified, sim-supported, not supported, untestable, unknown.
A claim is SIM-SUPPORTED only if the claimed counter beats constant-lateral (paired, 95% CI > 0) for *both* implementations of the B class; if it holds for one
implementation only it is reported as SIM-BY-CONSTRUCTION / inconclusive."""
import numpy as np, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sim import runner as R, env as E, bmodels as BM, amodels as AM

SUB = 'P6'


def boot(a, b, B=400, seed=0):
    rng = np.random.default_rng(seed)
    d = a.astype(float) - b.astype(float)
    n = len(d)
    bs = [d[rng.integers(0, n, n)].mean() for _ in range(B)]
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


# B classes: (family, fixed params)
CLASSES = {
    'active_tracker': [('gain', dict(dz=0.0, kr=1.0, over=0.2, upd=0.015, spat=0, fpat=0, brake_on=False, sigma=1.0, H=0.0)),
                       ('fsm', dict(dz=0.0, kr=1.0, over=0.2, upd=0.015, brake_on=False, spat=0, fpat=0, sigma=1.0, H=0.0))],
    'passive_tracker': [('gain', dict(dz=12.0, kr=0.7, over=0.0, upd=0.05, spat=0, fpat=0, brake_on=False, sigma=1.5, H=0.0)),
                        ('fsm', dict(dz=12.0, kr=0.7, over=0.0, upd=0.05, spat=0, fpat=0, sigma=1.5, H=0.0, brake_edge=89.0))],
    'strafe_aligner': [('gain', dict(spat=1, fpat=2, kt=1.0, dzt=3.0, kr=0.25, dz=10.0, over=0.0, brake_on=False, r_hold=120.0, band=15.0, H=0.0)),
                       ('fsm', dict(spat=1, fpat=2, kt=1.0, dzt=3.0, kr=0.25, dz=10.0, over=0.0, r_hold=120.0, band=15.0, H=0.0, brake_edge=80.0))],
    'brake_reset': [('fsm', dict(spat=1, fpat=0, kt=1.0, dzt=3.0, kr=0.4, dz=8.0, brake_edge=40.0, brake_t=0.3, hyst=10.0, H=0.0)),
                    ('gain', dict(spat=1, fpat=0, kt=1.0, dzt=3.0, kr=0.4, dz=8.0, brake_on=True, brake_edge=40.0, brake_t=0.3, H=0.0))],
    'forward_holder': [('gain', dict(spat=0, fpat=1, kr=0.9, dz=2.0, over=0.0, brake_on=False, H=0.0)),
                       ('fsm', dict(spat=0, fpat=1, kr=0.9, dz=2.0, over=0.0, brake_on=False, H=0.0, brake_edge=89.0))],
    'two_point_shuttler': [('pattern', dict(spat=2, fpat=0, shuttle_T=1.2, dz=4.0, kr=0.8, H=0.0)),
                           ('gain', dict(spat=2, fpat=0, shuttle_T=1.2, dz=4.0, kr=0.8, H=0.0, brake_on=False))],
    'orbiter': [('pattern', dict(spat=3, fpat=2, r_hold=100.0, band=15.0, dz=2.0, kr=0.9, H=0.0)),
                ('gain', dict(spat=3, fpat=2, r_hold=100.0, band=15.0, dz=2.0, kr=0.9, H=0.0, brake_on=False))],
    'wide_orbiter_lookahead': [('pattern', dict(spat=3, fpat=2, r_hold=210.0, band=20.0, dz=2.0, kr=0.9, H=0.25)),
                               ('gain', dict(spat=3, fpat=2, r_hold=210.0, band=20.0, dz=2.0, kr=0.9, H=0.25, brake_on=False))],
}

# claimed counters: (name, A kwargs)
COUNTERS = {
    'active_tracker': [('small_feints (alt, T=0.25)', dict(A_name='alt_feint', A_kw=dict(p_th=0.5, T_feint=0.25, r_orb=80, r_app=200)))],
    'passive_tracker': [('small_feints_then_hard_commit', dict(A_name='param', A_kw=dict(p_th=0.5, n_feint=2, T_feint=0.3, th_commit=30.0, r_orb=80, r_app=200)))],
    'strafe_aligner': [('let_B_move_into_you (wait)', dict(A_name='param', A_kw=dict(p_th=0.5, wait=1.0, r_app=130, r_orb=70, n_feint=0))),
                       ('move_around_B (const lateral close)', dict(A_name='const_lateral', A_kw=dict(p_th=0.5, r_orb=65, r_app=200)))],
    'brake_reset': [('close+mirror', dict(A_name='param', A_kw=dict(p_th=0.5, mirror=1.0, r_orb=62, r_app=200, n_feint=2, T_feint=1e9, th_commit=1e9)))],
    'forward_holder': [('lateral moves (const lateral)', dict(A_name='const_lateral', A_kw=dict(p_th=0.5, r_orb=80, r_app=200)))],
    'two_point_shuttler': [('intercept (wait at path)', dict(A_name='param', A_kw=dict(p_th=0.5, wait=1.0, r_app=120, r_orb=70, n_feint=0)))],
    'orbiter': [('radial-only (forward/back, no strafing)', dict(A_name='param', A_kw=dict(p_th=0.5, radial=1.0, r_orb=75, r_app=140, n_feint=0)))],
    'wide_orbiter_lookahead': [('commit opposite to B lead (second-guess)', dict(A_name='second_guess', A_kw=dict(p_th=0.5, r_orb=80, r_app=220)))],
}
BASELINES = {'direct': dict(A_name='direct'), 'const_lateral': dict(A_name='const_lateral', A_kw=dict(p_th=0.5, r_orb=80, r_app=200))}


def run_class(cname, impl, n, seed):
    fam, fixed = CLASSES[cname][impl]
    res = {}
    for nm, kw in list(BASELINES.items()) + [(c[0], c[1]) for c in COUNTERS.get(cname, [])]:
        res[nm] = R.run_batch(n, seed, B_family=fam, B_fixed=fixed, env_kw=dict(T=8.0), **kw)
    return res


def run(quick=False):
    n = 700 if quick else 2000
    out = {'classes': {}}
    for cname in CLASSES:
        out['classes'][cname] = {}
        for impl in range(len(CLASSES[cname])):
            res = run_class(cname, impl, n, 12000 + impl)
            cl = {}
            ref = res['const_lateral']['outcome'] == E.OUT_SUCCESS
            refd = res['direct']['outcome'] == E.OUT_SUCCESS
            for nm, r in res.items():
                succ = r['outcome'] == E.OUT_SUCCESS
                sm = R.summarize(r, 0.25)
                cl[nm] = dict(success=sm['success'], value=sm['value'], timeout=sm['timeout'], vs_const_lateral=boot(succ, ref), vs_direct=boot(succ, refd),
                              p_open=float(np.mean(r['first_open'] >= 0)))
            out['classes'][cname][CLASSES[cname][impl][0]] = cl
    # additional themes
    th = {}
    # (d) centred vs oblique approach (FOV edge theme)
    for b in (0, 30, 60):
        r = R.run_batch(n, 13000, B_family='gain', A_name='param', A_kw=dict(p_th=0.5, r_orb=80, r_app=200), A_bearing=b, env_kw=dict(T=8.0))
        th[f'initial_A_bearing_in_B_frame_+-{b}deg'] = dict(success=R.summarize(r, 0.25)['success'], p_open=float(np.mean(r['first_open'] >= 0)))
    out['themes'] = th
    # interpretations
    verdicts = {}
    def decide(cname, counter_name):
        """tiers per B implementation: 2 = beats both direct and const-lateral (paired CI>0); 1 = beats direct only (works, but not better than generic circling); 0 = neither"""
        tiers = []
        for impl, cl in out['classes'][cname].items():
            c = cl[counter_name]
            beats_direct = c['vs_direct'][1] > 0
            beats_const = c['vs_const_lateral'][1] > 0
            tiers.append(2 if (beats_direct and beats_const) else (1 if beats_direct else 0))
        return tiers
    claim_map = {
        'Active tracker -> small feints provoke repeated flicks (success > const lateral)': ('active_tracker', 'small_feints (alt, T=0.25)'),
        'Passive tracker -> small feints then sudden commit': ('passive_tracker', 'small_feints_then_hard_commit'),
        'Strafe-aligner -> let B move into you (wait)': ('strafe_aligner', 'let_B_move_into_you (wait)'),
        'Strafe-aligner -> move around B close': ('strafe_aligner', 'move_around_B (const lateral close)'),
        'Brake/reset -> close + mirror B lateral': ('brake_reset', 'close+mirror'),
        'Two-point shuttler -> intercept (wait on path)': ('two_point_shuttler', 'intercept (wait at path)'),
        'Orbiter -> strike as B passes (radial-only interpretation)': ('orbiter', 'radial-only (forward/back, no strafing)'),
        'Wide orbiter (look-ahead) -> commit opposite to B lead': ('wide_orbiter_lookahead', 'commit opposite to B lead (second-guess)'),
    }
    for claim, (c, cn) in claim_map.items():
        t = decide(c, cn)
        if all(x == 2 for x in t):
            v = 'sim-supported (beats BOTH direct approach and constant lateral motion, paired CI>0, in every B implementation)'
        elif all(x >= 1 for x in t):
            worse = [cl[cn]['vs_const_lateral'][2] < 0 for cl in out['classes'][c].values()]
            if all(worse):
                v = 'partly supported: works against the naive baseline (beats direct approach in every implementation) but is WORSE than plain constant circling (paired CI<0) -> the claimed refinement hurts'
            else:
                v = 'partly supported: works (beats direct approach in every implementation) but not better than generic circling (constant lateral) -> not specific to the claimed mechanism'
        elif any(x >= 1 for x in t):
            v = 'inconclusive / sim-by-construction (works for one B implementation only)'
        else:
            worse = [cl[cn]['vs_const_lateral'][2] < 0 for cl in out['classes'][c].values()]
            v = 'not supported (counter is significantly worse than constant lateral in all implementations)' if all(worse) else 'not supported (no significant advantage over either baseline)'
        verdicts[claim] = dict(verdict=v, tiers=t, per_impl={k: dict(vs_const_lateral=cl[cn]['vs_const_lateral'], vs_direct=cl[cn]['vs_direct']) for k, cl in out['classes'][c].items()})
    # forward-holder vs strafe-aligner interaction claim: const lateral should work better against forward-holder than strafe-aligner
    fh = np.mean([cl['const_lateral']['success'] for cl in out['classes']['forward_holder'].values()])
    sa = np.mean([cl['const_lateral']['success'] for cl in out['classes']['strafe_aligner'].values()])
    verdicts['Forward-holder is more exploitable by lateral motion than strafe-aligners'] = dict(
        verdict='sim-supported' if fh > sa + 0.03 else ('not supported' if fh <= sa else 'inconclusive'), forward_holder=float(fh), strafe_aligner=float(sa))
    # mechanics-based claims (resolved by code earlier)
    verdicts['Rotating turns the strafe direction (commanded direction yes, velocity lags ~0.3 s)'] = dict(verdict='code-verified (with lag caveat; SOURCE_NOTES a, E1)')
    verdicts['Mouse rotation is effectively instantaneous'] = dict(verdict='code-verified (no server turn-rate cap)')
    verdicts['Closing to very short range helps'] = dict(verdict='sim-supported only up to the contact/reach window; see E4 (P(success) peaks near 55-80 u and falls at 100+; no gain below contact)')
    verdicts['Staying centred in B\'s FOV vs leaving its edge'] = dict(verdict='unknown/untestable as a mechanic (no FOV term in rule); sim: see themes', themes=th)
    for u in ['Half-orbiter counter (named maneuver)', 'Corner-cutter (no counter given)', 'Peeker counter (strike during retreat)', 'Wide corner-rounder (treat as orbiter)', 'Level 4 orbiter mechanism (forward/back)']:
        verdicts[u] = dict(verdict='unknown: mechanism not explained in the appendix' if 'Half' in u or 'Level 4' in u or 'Corner-cutter' in u else 'untestable: needs path-planning B around corners, not in the B family (E5 shows corner scenarios degenerate)')
    out['verdicts'] = verdicts
    R.save_json(out, 'p6_results.json', SUB)
    return out


if __name__ == '__main__':
    r = run(quick=True)
    for k, v in r['verdicts'].items():
        print(k, '->', v['verdict'])
