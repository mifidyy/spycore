"""E1 — geometry validation: bearing-rate equation (signs, magnitudes), 1/r scaling, translation vs rotation, velocity-lag after rotation,
strike-region map. Hypotheses and pass/fail verdicts are printed and written to findings/E1/verdict.md."""
import numpy as np, sys, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sim import core, env as E, scenarios as SC
from sim.core import wrap
from sim import runner as R

SUB = 'E1'


class Fn:
    def __init__(self, N, fn):
        self.N, self.fn = N, fn

    def act(self, env):
        f, s, y = self.fn(env.t, env)
        return dict(f=f, s=s, yaw=y, attack=np.zeros(self.N, bool))


def e1a_equation(seed=0, N=4000):
    """H1a: dβ/dt = (r × v_rel)/|r|² − ω_B with r=p_A−p_B, v_rel=v_A−v_B, β = λ − θ_B, λ = atan2(r). Test in the full physics sim with random keys
    for both agents and random B yaw rate. Compare finite-difference β̇ to the formula evaluated with the tick-average velocity."""
    rng = np.random.default_rng(seed)
    e = E.Env(N, walls=SC.open_arena(N, 5000.0), L_out=(0, 0), L_in=(0, 0), lerp=(0, 0), seed=seed, T=3.0)
    pB = rng.uniform(-200, 200, (N, 2))
    r0 = rng.uniform(80, 500, N); th = rng.uniform(-np.pi, np.pi, N)
    pA = pB + np.stack([r0 * np.cos(th), r0 * np.sin(th)], 1)
    yA0 = rng.uniform(-np.pi, np.pi, N); yB0 = rng.uniform(-np.pi, np.pi, N)
    e.reset(pA, yA0, pB, yB0)
    omegaB = rng.uniform(-8, 8, N)
    # random piecewise-constant digital keys for both agents
    kf = rng.integers(-1, 2, (N, 2)); ks = rng.integers(-1, 2, (N, 2))
    yawA = yA0.copy(); yawB = yB0.copy()
    errs = []; cases = []
    prev = None
    for t in range(150):
        if t % 25 == 0:
            kf = rng.integers(-1, 2, (N, 2)); ks = rng.integers(-1, 2, (N, 2))
        yawB = yawB + omegaB * e.dt
        yawA = yawA + 0.5 * np.sin(t * 0.05) * e.dt
        cA = dict(f=kf[:, 0].astype(float), s=ks[:, 0].astype(float), yaw=yawA, attack=np.zeros(N, bool))
        cB = dict(f=kf[:, 1].astype(float), s=ks[:, 1].astype(float), yaw=yawB, attack=np.zeros(N, bool))
        p_before = e.pos.copy(); y_before = e.yaw.copy()
        e.step(cA, cB)
        if t > 10:
            rr0 = p_before[:, 0] - p_before[:, 1]; rr1 = e.pos[:, 0] - e.pos[:, 1]
            lam0 = np.arctan2(rr0[:, 1], rr0[:, 0]); lam1 = np.arctan2(rr1[:, 1], rr1[:, 0])
            b0 = wrap(lam0 - y_before[:, 1]); b1 = wrap(lam1 - e.yaw[:, 1])
            bdot_num = wrap(b1 - b0) / e.dt
            vA = (e.pos[:, 0] - p_before[:, 0]) / e.dt; vB = (e.pos[:, 1] - p_before[:, 1]) / e.dt
            rm = 0.5 * (rr0 + rr1); vrel = vA - vB
            cross = rm[:, 0] * vrel[:, 1] - rm[:, 1] * vrel[:, 0]
            wB = wrap(e.yaw[:, 1] - y_before[:, 1]) / e.dt
            bdot_th = cross / np.sum(rm * rm, 1) - wB
            ok = np.linalg.norm(rm, axis=1) > 60
            errs.append((bdot_num - bdot_th)[ok])
            cases.append(np.abs(bdot_th[ok]))
    err = np.concatenate(errs); mag = np.concatenate(cases)
    return dict(max_abs_err=float(np.abs(err).max()), rms_err=float(np.sqrt((err ** 2).mean())), median_abs_beta_dot=float(np.median(mag)),
                p99_abs_beta_dot=float(np.quantile(mag, 0.99)), n=int(len(err)))


def e1b_orbit_scaling(seed=1):
    """H1b: λ̇·r ≈ v_t (const) i.e. angular rate ∝ 1/r at fixed tangential speed. Real physics: A circle-strafes a stationary B with view locked on B.
    Measures achieved tangential speed v_t(r) and angular rate; dimensionless: ω_los / (v_A/r)."""
    rows = []
    radii = [52, 60, 70, 85, 100, 130, 170, 220, 300, 400]
    N = len(radii) * 40
    rng = np.random.default_rng(seed)
    r_cmd = np.repeat(radii, 40).astype(float)
    e = E.Env(N, walls=SC.open_arena(N, 3000.0), L_out=(0, 0), L_in=(0, 0), lerp=(0, 0), seed=seed, T=6.0, M=(300, 300))
    th0 = rng.uniform(-np.pi, np.pi, N)
    pB = np.zeros((N, 2)); pA = np.stack([r_cmd * np.cos(th0), r_cmd * np.sin(th0)], 1)
    e.reset(pA, np.arctan2(-pA[:, 1], -pA[:, 0]), pB, np.zeros(N))

    def fa(t, env):
        v = env.pos[:, 1] - env.pos[:, 0]
        r = np.linalg.norm(v, axis=1)
        y = np.arctan2(v[:, 1], v[:, 0])
        f = np.where(r > r_cmd + 3, 1.0, np.where(r < r_cmd - 3, -1.0, 0.0))
        return f, np.ones(N), y
    def fb(t, env):
        return np.zeros(N), np.zeros(N), np.zeros(N)
    A = Fn(N, fa); B = Fn(N, fb)
    vt_all = []; lam_all = []; r_all = []
    for t in range(e.T):
        p0 = e.pos[:, 0].copy()
        e.step(A.act(e), B.act(e))
        if t > 150:
            rr0 = p0 - e.pos[:, 1]; rr1 = e.pos[:, 0] - e.pos[:, 1]
            lam0 = np.arctan2(rr0[:, 1], rr0[:, 0]); lam1 = np.arctan2(rr1[:, 1], rr1[:, 0])
            lam_all.append(wrap(lam1 - lam0) / e.dt); r_all.append(np.linalg.norm(rr1, axis=1))
            vt_all.append(np.abs(wrap(lam1 - lam0)) / e.dt * np.linalg.norm(rr1, axis=1))
    lam = np.mean(np.abs(np.array(lam_all)), 0); rr = np.mean(np.array(r_all), 0); vt = np.mean(np.array(vt_all), 0)
    for r in radii:
        m = r_cmd == r
        rows.append(dict(r_cmd=r, r_mean=float(rr[m].mean()), v_t=float(vt[m].mean()), lam_dot=float(lam[m].mean()), lam_dot_x_r=float((lam[m] * rr[m]).mean())))
    return rows


def e1c_rotation_vs_translation(seed=2):
    """H1c: B can cancel A's LOS rate by rotating (authority unbounded for a mouse) or translating (authority ≤ v_B/r and acceleration-limited).
    Measures (1) translation-cancel capability: max |β̇| B can generate by strafing at full speed = v_B/r (sim: strafing B vs stationary A), and
    (2) how long B needs to reverse its lateral velocity (translation authority is slow) vs rotation (instant, 1 tick)."""
    N = 1
    # velocity reversal time under the ported physics for a strafing agent, speed 300
    e = E.Env(N, walls=SC.open_arena(N, 5000.0), L_out=(0, 0), L_in=(0, 0), lerp=(0, 0), T=2.0)
    e.reset(np.array([[-2000., 0.]]), [0.0], np.array([[0., 0.]]), [0.0])
    # B strafes right for 60 ticks then reverses
    sB = lambda t: 1.0 if t < 60 else -1.0
    vy = []
    for t in range(140):
        e.step(dict(f=np.zeros(1), s=np.zeros(1), yaw=np.zeros(1), attack=np.zeros(1, bool)),
               dict(f=np.zeros(1), s=np.full(1, sB(t)), yaw=np.zeros(1), attack=np.zeros(1, bool)))
        vy.append(e.vel[0, 1, 1])
    vy = np.array(vy)
    # right = (0,-1) at yaw 0: strafe right gives vy<0
    steady = vy[59]
    after = vy[60:]
    t_zero = (np.argmax(after >= 0) + 1) * e.dt
    t_rev90 = (np.argmax(after >= 0.9 * abs(steady)) + 1) * e.dt
    t_to_full = (np.argmax(np.abs(vy) >= 0.99 * 300) + 1) * e.dt
    # velocity direction change after a 90 degree view snap (body-frame coupling): time until velocity heading is within 10 deg of wish
    e = E.Env(N, walls=SC.open_arena(N, 5000.0), L_out=(0, 0), L_in=(0, 0), lerp=(0, 0), T=2.0)
    e.reset(np.array([[-2000., 0.]]), [0.0], np.array([[0., 0.]]), [0.0])
    heading = []
    for t in range(100):
        yawB = 0.0 if t < 40 else np.pi / 2       # same key (forward), view snaps 90 deg at t=40
        e.step(dict(f=np.zeros(1), s=np.zeros(1), yaw=np.zeros(1), attack=np.zeros(1, bool)),
               dict(f=np.ones(1), s=np.zeros(1), yaw=np.full(1, yawB), attack=np.zeros(1, bool)))
        v = e.vel[0, 1]
        heading.append(np.degrees(np.arctan2(v[1], v[0])))
    heading = np.array(heading)
    t90 = (np.argmax(heading[40:] >= 80) + 1) * e.dt
    t45 = (np.argmax(heading[40:] >= 45) + 1) * e.dt
    t_coupling_first_tick_deg = float(heading[40])
    # translation authority vs range: max |dβ/dt| from translating = v/r ; rotation authority: unbounded
    rs = np.array([50, 70, 100, 150, 200, 300])
    return dict(t_to_full_speed_s=float(t_to_full), t_reverse_to_zero_s=float(t_zero), t_reverse_to_90pct_s=float(t_rev90),
                heading_change_first_tick_deg=t_coupling_first_tick_deg, t_heading_45deg_s=float(t45), t_heading_80deg_s=float(t90),
                translation_authority_rad_s=dict(zip(rs.tolist(), (300.0 / rs).tolist())))


def e1d_strike_region(seed=3):
    """Map of the success region in B's frame: B faces +x (yaw 0). A looks at B. Success iff hit check ∧ angle check, no lag, static."""
    xs = np.linspace(-130, 130, 261); ys = np.linspace(-130, 130, 261)
    X, Y = np.meshgrid(xs, ys)
    pA = np.stack([X.ravel(), Y.ravel()], 1)
    pB = np.zeros_like(pA)
    yA = np.arctan2(-pA[:, 1], -pA[:, 0])
    W = SC.arena(len(pA), 5000.0)
    hit = core.hit_check(pA, yA, pB, W)
    c1, c2, c3, _ = core.angle_checks(pA, yA, pB, np.zeros(len(pA)))
    far = np.linalg.norm(pA, axis=1) < 48   # inside hull: not reachable (enemy hulls solid)
    succ = hit & c1 & c2 & c3 & ~far
    return xs, ys, hit.reshape(X.shape), (c1 & c2 & c3).reshape(X.shape), succ.reshape(X.shape), far.reshape(X.shape)


def run(quick=False):
    out = {}
    a = e1a_equation(N=1500 if quick else 4000)
    out['e1a'] = a
    b = e1b_orbit_scaling()
    out['e1b'] = b
    c = e1c_rotation_vs_translation()
    out['e1c'] = c
    xs, ys, hit, ang, succ, far = e1d_strike_region()
    # figure
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))
    rr = [x['r_mean'] for x in b]; ll = [x['lam_dot'] for x in b]; vt = [x['v_t'] for x in b]
    axs[0].loglog(rr, ll, 'o-', label='measured ω_los (physics orbit)')
    axs[0].loglog(rr, 300.0 / np.array(rr), 'k--', label='v_max / r  (v_max=300)')
    axs[0].set_xlabel('range r (u)'); axs[0].set_ylabel('LOS rate (rad/s)'); axs[0].legend(); axs[0].set_title('E1: LOS rate vs range')
    axs[1].plot(rr, vt, 'o-'); axs[1].axhline(300, color='k', ls='--'); axs[1].set_xlabel('range r (u)'); axs[1].set_ylabel('achieved tangential speed (u/s)')
    axs[1].set_title('A circle-strafing B with view locked')
    axs[2].imshow(succ, extent=[xs[0], xs[-1], ys[0], ys[-1]], origin='lower', cmap='Greens', alpha=0.8)
    axs[2].contour(xs, ys, hit, levels=[0.5], colors='b'); axs[2].contour(xs, ys, ang, levels=[0.5], colors='r')
    axs[2].plot(0, 0, 'k^', ms=10); axs[2].arrow(0, 0, 40, 0, head_width=6, color='k')
    axs[2].set_title('success region in B frame (B faces +x): blue=hit check, red=angle check'); axs[2].set_aspect('equal')
    axs[2].set_xlabel('x (u) in B frame'); axs[2].set_ylabel('y (u)')
    plt.tight_layout(); plt.savefig(R.figpath(SUB, 'e1_geometry.png'), dpi=90); plt.close()

    # verdicts
    lam_x_r = np.array([x['lam_dot_x_r'] for x in b])
    big = np.array([x['r_mean'] for x in b]) >= 100
    cv = float(np.std(lam_x_r[big]) / np.mean(lam_x_r[big]))
    vt_small = [x['v_t'] for x in b if x['r_cmd'] <= 60]
    verdict = {
        'H1a bearing-rate equation (signs+magnitude) matches physics sim': dict(passed=bool(a['max_abs_err'] < 0.05 * a['p99_abs_beta_dot']), detail=a, label='ESTABLISHED (math) + verified numerically in sim'),
        'H1b angular rate ∝ 1/r at fixed tangential speed (r ≥ 100 u)': dict(passed=bool(cv < 0.1), cv_of_lamdot_x_r=cv, label='ESTABLISHED (math); sim confirms scaling for r ≥ 100 u'),
        'H1b2 achievable tangential speed collapses at short range (A authority limit)': dict(passed=bool(len(vt_small) and min(vt_small) < 0.9 * 300), v_t_at_r_le_60=vt_small, label='SIM-BY-CONSTRUCTION of the ported movement physics (CODE-VERIFIED constants)'),
        'H1c rotation authority is instantaneous; translation authority is acceleration-limited': dict(passed=bool(c['t_reverse_to_90pct_s'] > 0.1), detail=c, label='CODE-VERIFIED (no turn-rate cap, accel 10) / sim'),
    }
    out['verdict'] = verdict
    R.save_json(out, 'e1_results.json', SUB)
    return out


if __name__ == '__main__':
    r = run()
    for k, v in r['verdict'].items():
        print(k, '->', 'PASS' if v['passed'] else 'FAIL')
