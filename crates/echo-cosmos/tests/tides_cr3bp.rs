//! 円制限三体問題（PH-18-036, PH-18-037）の検査。
//!
//! 比較対象：ラグランジュ点の平衡方程式の残差（独立な勾配計算）、共線解の級数、
//! Routh の臨界質量比（特性多項式の判別式）、ヤコビ積分の保存、刻みを細かくした
//! 4 次収束、慣性系と回転系の別々の数値積分の一致、タドポールと馬蹄形の形。

use echo_cosmos::tides::TideError;
use echo_cosmos::tides::cr3bp::{
    OrbitKind, PhaseState, classify_coorbital_orbit, collinear_points_series, effective_potential,
    inertial_acceleration, integrate, integrate_inertial_from_rotating, jacobi_constant,
    l4_eigenvalues, l4_stability, lagrange_points, rk4_step, rotating_derivative,
    routh_critical_mass_ratio, to_inertial, to_rotating,
};

const MU_SUN_EARTH: f64 = 3.003e-6;
const MU_EARTH_MOON: f64 = 0.01215;
const MU_SUN_JUPITER: f64 = 9.538_75e-4;
const AU: f64 = 149_597_870_700.0;
const EARTH_MOON_DISTANCE: f64 = 3.844e8;
const DEG: f64 = std::f64::consts::PI / 180.0;

fn state(position: [f64; 3], velocity: [f64; 3]) -> PhaseState {
    PhaseState { position, velocity }
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// 主天体の周りの円軌道（瞬間的に m₂ の摂動を除いた速度）を初期値にする。
fn coorbital_initial(mu: f64, radius: f64, theta_deg: f64) -> PhaseState {
    let theta = theta_deg * DEG;
    let x = -mu + radius * theta.cos();
    let y = radius * theta.sin();
    let v_circ = ((1.0 - mu) / radius).sqrt();
    let vx = -v_circ * theta.sin() + y;
    let vy = v_circ * theta.cos() - x;
    state([x, y, 0.0], [vx, vy, 0.0])
}

/// 共通の終時刻まで積分し、軌道列と最終状態を返す。
fn trajectory(
    mu: f64,
    initial: &PhaseState,
    dt: f64,
    steps: usize,
) -> (Vec<PhaseState>, PhaseState) {
    let mut states = Vec::with_capacity(steps + 1);
    let mut current = *initial;
    states.push(current);
    for _ in 0..steps {
        current = rk4_step(mu, &current, dt).expect("rk4 step");
        states.push(current);
    }
    (states, current)
}

#[test]
fn lagrange_points_are_equilibria_for_three_mass_ratios() {
    let y_tri = 3.0_f64.sqrt() * 0.5;
    for mu in [MU_SUN_EARTH, MU_EARTH_MOON, MU_SUN_JUPITER] {
        let points = lagrange_points(mu).expect("points");
        let all = [
            ("L1", points.l1),
            ("L2", points.l2),
            ("L3", points.l3),
            ("L4", points.l4),
            ("L5", points.l5),
        ];
        for (name, p) in all {
            assert_eq!(p[2], 0.0, "{name} must lie in the plane");
            // 速度 0 のときの回転系の加速度 = ∂Ω/∂x, ∂Ω/∂y, ∂Ω/∂z。
            let deriv = rotating_derivative(mu, &state(p, [0.0, 0.0, 0.0])).expect("derivative");
            let gradient = deriv.velocity;
            assert!(
                norm(gradient) < 1e-9,
                "mu={mu} {name} gradient {:?}",
                gradient
            );
            // 平衡点での有効ポテンシャルは有限。
            assert!(effective_potential(mu, p).expect("omega").is_finite());
        }
        // 共線点の順序と区間：L3 < -μ < L1 < 1-μ < L2。
        assert!(points.l3[0] < -mu);
        assert!(-mu < points.l1[0] && points.l1[0] < 1.0 - mu);
        assert!(1.0 - mu < points.l2[0]);
        // L4・L5 は正三角形の頂点。
        assert!((points.l4[0] - (0.5 - mu)).abs() < 1e-15);
        assert!((points.l5[0] - (0.5 - mu)).abs() < 1e-15);
        assert!((points.l4[1] - y_tri).abs() < 1e-15);
        assert!((points.l5[1] + y_tri).abs() < 1e-15);
    }
}

#[test]
fn lagrange_distances_match_card_check_values() {
    // 太陽–地球（μ = 3.003e-6）：L1 は地球から約 1.49×10⁶ km。
    let p = lagrange_points(MU_SUN_EARTH).expect("Sun-Earth points");
    let l1_km = (1.0 - MU_SUN_EARTH - p.l1[0]) * AU / 1000.0;
    assert!((1.48e6..1.50e6).contains(&l1_km), "Sun-Earth L1 {l1_km} km");
    assert!((l1_km - 1.4916e6).abs() < 2.0e4, "Sun-Earth L1 {l1_km} km");

    // 地球–月（μ = 0.01215）：L1 は月から約 5.80×10⁴ km。
    let p = lagrange_points(MU_EARTH_MOON).expect("Earth-Moon points");
    let l1_km = (1.0 - MU_EARTH_MOON - p.l1[0]) * (EARTH_MOON_DISTANCE / 1000.0);
    assert!(
        (5.75e4..5.85e4).contains(&l1_km),
        "Earth-Moon L1 {l1_km} km"
    );
    assert!((l1_km - 5.802e4).abs() < 200.0, "Earth-Moon L1 {l1_km} km");
}

#[test]
fn collinear_series_matches_numerical_roots_and_improves_on_hill() {
    for mu in [MU_SUN_EARTH, MU_EARTH_MOON, MU_SUN_JUPITER] {
        let series = collinear_points_series(mu).expect("series");
        let points = lagrange_points(mu).expect("points");
        let exact_x = [points.l1[0], points.l2[0], points.l3[0]];
        let series_x = [series.l1_x, series.l2_x, series.l3_x];
        for k in 0..3 {
            let err = (series_x[k] - exact_x[k]).abs() / exact_x[k].abs().max(1.0);
            assert!(
                err < 1e-5,
                "mu={mu} point {k}: error {err} (series {}, exact {})",
                series_x[k],
                exact_x[k]
            );
        }
        if mu == MU_SUN_EARTH {
            // 小さい μ では β⁶ までの級数が非常に良い（次の β⁷ 項は ~10⁻¹⁴）。
            for k in 0..2 {
                let err = (series_x[k] - exact_x[k]).abs();
                assert!(err < 1e-10, "mu={mu} point {k}: error {err}");
            }
        }
        if mu == MU_SUN_JUPITER {
            // β ≈ 0.07 でも次の β⁷ 項で相対 10⁻⁷ 以下。
            for k in 0..2 {
                let err = (series_x[k] - exact_x[k]).abs() / exact_x[k].abs().max(1.0);
                assert!(err < 1e-6, "mu={mu} point {k}: error {err}");
            }
        }
        // Hill 近似（γ = β）との差は相対で (1/3)β 程度。
        let beta = series.beta;
        let gamma1_exact = 1.0 - mu - points.l1[0];
        let gamma2_exact = points.l2[0] - (1.0 - mu);
        for exact in [gamma1_exact, gamma2_exact] {
            let hill_rel = (beta - exact).abs() / exact;
            let expected = beta / 3.0;
            assert!(
                (hill_rel / expected - 1.0).abs() < 0.15,
                "mu={mu}: Hill relative error {hill_rel} vs beta/3 {expected}"
            );
        }
    }
    // β は (μ/3)^{1/3} に一致。
    let s = collinear_points_series(MU_EARTH_MOON).expect("series");
    assert!((s.beta - (MU_EARTH_MOON / 3.0).cbrt()).abs() < 1e-15);
}

#[test]
fn routh_critical_ratio_and_l4_stability_boundary() {
    let critical = routh_critical_mass_ratio();
    assert!(
        (critical - 0.038_520_896_540).abs() < 1e-9,
        "critical {critical}"
    );
    assert!((critical - 0.5 * (1.0 - (23.0_f64 / 27.0).sqrt())).abs() < 1e-15);

    // 臨界の下では安定、上では不安定。
    for (mu, expected) in [
        (0.01, true),
        (0.03, true),
        (0.038, true),
        (critical - 1e-4, true),
        (critical + 1e-4, false),
        (0.04, false),
        (0.05, false),
        (0.1, false),
        (0.5, false),
    ] {
        let st = l4_stability(mu).expect("stability");
        assert_eq!(st.stable, expected, "mu={mu} stable {}", st.stable);
    }

    // 固有値が特性多項式 λ⁴ + λ² + (27/4)μ(1−μ) = 0 を満たす。
    for mu in [0.01, 0.03, 0.038_5, 0.04, 0.1, 0.5] {
        let roots = l4_eigenvalues(mu).expect("eigenvalues");
        let c = 6.75 * mu * (1.0 - mu);
        for z in roots {
            // z^2 = a+bi, z^4 = z^2^2.
            let (a, b) = (z.re * z.re - z.im * z.im, 2.0 * z.re * z.im);
            let (a2, b2) = (a * a - b * b, 2.0 * a * b);
            let re = a2 + a + c;
            let im = b2 + b;
            let scale = a2.abs() + b2.abs() + a.abs() + b.abs() + c;
            assert!(
                (re * re + im * im).sqrt() < 1e-11 * scale.max(1.0),
                "mu={mu}: root ({},{}) residual ({},{})",
                z.re,
                z.im,
                re,
                im
            );
        }
        let st = l4_stability(mu).expect("stability");
        if st.stable {
            for z in st.eigenvalues {
                assert!(
                    z.re.abs() < 1e-12,
                    "stable eigenvalue has real part {}",
                    z.re
                );
                assert!(z.im.abs() > 1e-6);
            }
        } else {
            let positive_re = st.eigenvalues.iter().filter(|z| z.re > 1e-6).count();
            let negative_re = st.eigenvalues.iter().filter(|z| z.re < -1e-6).count();
            assert_eq!(positive_re, 2, "mu={mu}: unstable pair");
            assert_eq!(negative_re, 2, "mu={mu}: unstable pair");
        }
    }
}

#[test]
fn jacobi_constant_is_conserved_and_integrator_converges_at_fourth_order() {
    let mu = MU_EARTH_MOON;
    let initial = coorbital_initial(mu, 0.98, 60.0);
    let c0 = jacobi_constant(mu, &initial).expect("C0");
    let mut current = initial;
    let mut max_drift = 0.0_f64;
    let dt = 0.01;
    for _ in 0..6000 {
        current = rk4_step(mu, &current, dt).expect("step");
        let c = jacobi_constant(mu, &current).expect("C");
        max_drift = max_drift.max((c - c0).abs() / c0.abs());
    }
    assert!(max_drift < 1e-9, "max relative Jacobi drift {max_drift}");

    // 共通の終時刻 T = 20 で刻みを半分にしたときの差の比が 16 に近い（4 次）。
    let total_time = 20.0;
    let run = |h: f64| -> PhaseState {
        let steps = (total_time / h).round() as usize;
        assert!((steps as f64 * h - total_time).abs() < 1e-9);
        integrate(mu, &initial, h, steps).expect("integrate")
    };
    let reference = run(0.0025);
    let error = |s: &PhaseState| {
        let dp = [
            s.position[0] - reference.position[0],
            s.position[1] - reference.position[1],
            s.position[2] - reference.position[2],
        ];
        let dv = [
            s.velocity[0] - reference.velocity[0],
            s.velocity[1] - reference.velocity[1],
            s.velocity[2] - reference.velocity[2],
        ];
        (norm(dp) * norm(dp) + norm(dv) * norm(dv)).sqrt()
    };
    let e1 = error(&run(0.04));
    let e2 = error(&run(0.02));
    let e3 = error(&run(0.01));
    let r12 = e1 / e2;
    let r23 = e2 / e3;
    assert!(
        (13.0..20.0).contains(&r12),
        "convergence ratio {r12} (e1 {e1}, e2 {e2})"
    );
    assert!(
        (13.0..20.0).contains(&r23),
        "convergence ratio {r23} (e2 {e2}, e3 {e3})"
    );
    assert!(e3 < 1e-7, "error magnitude at dt=0.01: {e3}");
}

#[test]
fn rotating_and_inertial_integrations_agree_with_fourth_order_convergence() {
    let mu = MU_EARTH_MOON;
    let initial = coorbital_initial(mu, 0.98, 60.0);
    let total_time = 20.0;
    let difference = |h: f64| -> f64 {
        let steps = (total_time / h).round() as usize;
        assert!((steps as f64 * h - total_time).abs() < 1e-9);
        let rotating = integrate(mu, &initial, h, steps).expect("rotating");
        let inertial = integrate_inertial_from_rotating(mu, &initial, h, steps).expect("inertial");
        let dp = [
            rotating.position[0] - inertial.position[0],
            rotating.position[1] - inertial.position[1],
            rotating.position[2] - inertial.position[2],
        ];
        let dv = [
            rotating.velocity[0] - inertial.velocity[0],
            rotating.velocity[1] - inertial.velocity[1],
            rotating.velocity[2] - inertial.velocity[2],
        ];
        (norm(dp) * norm(dp) + norm(dv) * norm(dv)).sqrt()
    };
    let d1 = difference(0.04);
    let d2 = difference(0.02);
    let d3 = difference(0.01);
    assert!(
        d2 < 1e-7,
        "rotating vs inertial difference at dt=0.02: {d2}"
    );
    let r12 = d1 / d2;
    let r23 = d2 / d3;
    assert!(
        (12.0..21.0).contains(&r12),
        "ratio {r12} (d1 {d1}, d2 {d2})"
    );
    assert!(
        (12.0..21.0).contains(&r23),
        "ratio {r23} (d2 {d2}, d3 {d3})"
    );
}

#[test]
fn frame_transforms_round_trip_and_preserve_jacobi_constant() {
    let mu = MU_EARTH_MOON;
    let initial = coorbital_initial(mu, 0.98, 60.0);
    let inertial = to_inertial(mu, &initial, 0.0).expect("inertial");
    // 時刻 0 では位置は同じ、速度は回転速度 ẑ×r だけ変わる。
    assert_eq!(inertial.position, initial.position);
    let expected_v = [
        initial.velocity[0] - initial.position[1],
        initial.velocity[1] + initial.position[0],
        initial.velocity[2],
    ];
    for (k, expected) in expected_v.iter().enumerate() {
        assert!((inertial.velocity[k] - expected).abs() < 1e-15);
    }
    for t in [0.0, 0.7, 2.5, 10.0] {
        let in_frame = to_inertial(mu, &initial, t).expect("to inertial");
        let back = to_rotating(mu, &in_frame, t).expect("back");
        for k in 0..3 {
            assert!((back.position[k] - initial.position[k]).abs() < 1e-13);
            assert!((back.velocity[k] - initial.velocity[k]).abs() < 1e-13);
        }
        // ヤコビ定数は座標変換で変わらない。
        let c_original = jacobi_constant(mu, &initial).expect("C");
        let c_back = jacobi_constant(mu, &back).expect("C back");
        assert!((c_back - c_original).abs() < 1e-12);
    }
    // 慣性系の天体位置は角速度 1 で回る（時刻 π/2 で m₂ は (0, 1−μ, 0)）。
    let accel =
        inertial_acceleration(mu, std::f64::consts::FRAC_PI_2, [0.0, 1.0, 0.0]).expect("accel");
    assert!(accel.iter().all(|a| a.is_finite()));
}

#[test]
fn tadpole_and_horseshoe_orbits_are_classified() {
    let mu = MU_EARTH_MOON;
    let dt = 0.01;
    let steps = 6000; // T = 60、L4 振動の約 2.7 周期
    let l4_initial = coorbital_initial(mu, 0.98, 60.0);
    let (trajectory_l4, _) = trajectory(mu, &l4_initial, dt, steps);
    assert_eq!(
        classify_coorbital_orbit(mu, &trajectory_l4).expect("classify L4"),
        OrbitKind::TadpoleL4
    );
    // L4 のタドポールは y > 0 側に留まる。
    assert!(trajectory_l4.iter().all(|s| s.position[1] > 0.0));

    let l5_initial = coorbital_initial(mu, 0.98, -60.0);
    let (trajectory_l5, _) = trajectory(mu, &l5_initial, dt, steps);
    assert_eq!(
        classify_coorbital_orbit(mu, &trajectory_l5).expect("classify L5"),
        OrbitKind::TadpoleL5
    );
    assert!(trajectory_l5.iter().all(|s| s.position[1] < 0.0));

    // 太陽–木星の馬蹄形：主天体から見て L3 側を通り、L4 と L5 の間を大きく往復する。
    let horseshoe_mu = MU_SUN_JUPITER;
    let radius = 0.998;
    let horseshoe_initial = coorbital_initial(horseshoe_mu, radius, 180.0);
    let horseshoe_dt = 0.02;
    let horseshoe_steps = 50_000; // T = 1000、馬蹄形の往復に十分
    let (trajectory_h, _) = trajectory(
        horseshoe_mu,
        &horseshoe_initial,
        horseshoe_dt,
        horseshoe_steps,
    );
    assert_eq!(
        classify_coorbital_orbit(horseshoe_mu, &trajectory_h).expect("classify horseshoe"),
        OrbitKind::Horseshoe
    );
    // 回転系で伴天体の周りを一周せず、遠方（x < −0.9）と上下両側（|y| > 1）に届く。
    let min_x = trajectory_h
        .iter()
        .map(|s| s.position[0])
        .fold(f64::INFINITY, f64::min);
    let max_x = trajectory_h
        .iter()
        .map(|s| s.position[0])
        .fold(f64::NEG_INFINITY, f64::max);
    let min_y = trajectory_h
        .iter()
        .map(|s| s.position[1])
        .fold(f64::INFINITY, f64::min);
    let max_y = trajectory_h
        .iter()
        .map(|s| s.position[1])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(min_x < -0.9, "horseshoe min x {min_x}");
    assert!(max_x < 1.0, "horseshoe max x {max_x}");
    assert!(
        min_y < -1.0 && max_y > 1.0,
        "horseshoe y range [{min_y}, {max_y}]"
    );
}

#[test]
fn invalid_inputs_are_rejected() {
    assert!(matches!(
        lagrange_points(0.0),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        lagrange_points(1.0),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        lagrange_points(f64::NAN),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        effective_potential(0.01, [-0.01, 0.0, 0.0]),
        Err(TideError::ZeroDistance)
    ));
    assert!(matches!(
        classify_coorbital_orbit(0.01, &[]),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        rk4_step(0.01, &state([0.5, 0.8, 0.0], [0.0, 0.0, 0.0]), f64::NAN),
        Err(TideError::InvalidParameter(_))
    ));
}
