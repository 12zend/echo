//! 粘弾性（一般化マクスウェル模型）の試験。
//!
//! 期待値はすべて実装から独立した解析解（畳み込みの積分、Zener 模型のクリープ、
//! 周波数応答の式）による。材料値はすべて「試験用（現実値ではない）」。
//!
//! Terms: PH-04-003 PH-04-004 PH-04-005

use echo_continuum::inelastic::SymTensor;
use echo_continuum::inelastic::viscoelasticity::{PronyBranch, ViscoelasticModel};
use echo_core::units::{Dimensionless, Pressure, Seconds};

// 試験用の材料値（現実値ではない）。
const K_BULK: f64 = 5.0e9; // Pa
const G_INF: f64 = 2.0e6; // Pa
const BRANCHES: [(f64, f64); 3] = [(3.0e6, 1.0), (1.0e6, 0.1), (0.5e6, 10.0)]; // (G_k [Pa], τ_k [s])

fn d(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

fn model() -> ViscoelasticModel {
    ViscoelasticModel::new(
        Pressure::new(K_BULK),
        Pressure::new(G_INF),
        BRANCHES
            .iter()
            .map(|&(g, t)| PronyBranch {
                shear_modulus: Pressure::new(g),
                relaxation_time: Seconds::new(t),
            })
            .collect(),
    )
    .expect("test parameters are physical")
}

/// Pure engineering shear strain γ with ε_xy = γ/2.
fn shear(gamma: f64) -> SymTensor<Dimensionless> {
    let z = d(0.0);
    SymTensor([[z, d(0.5 * gamma), z], [d(0.5 * gamma), z, z], [z, z, z]])
}

fn sxy(s: &SymTensor<Pressure>) -> f64 {
    s.0[0][1].value()
}

/// Linear ramp γ(t) = r t: exact Boltzmann convolution
/// σ(t) = G_∞ r t + Σ G_k r τ_k (1 − e^{−t/τ_k}).
#[test]
fn ramp_shear_matches_convolution_integral() {
    let m = model();
    let mut st = m.initial_state();
    let r = 0.01; // 1/s
    let dt = 0.002;
    let mut max_err: f64 = 0.0;
    let mut scale: f64 = 0.0;
    for n in 1..=1500 {
        let t = n as f64 * dt;
        let s = m
            .step(&mut st, &shear(r * t), Seconds::new(dt))
            .expect("step");
        let analytic = G_INF * r * t
            + BRANCHES
                .iter()
                .map(|&(g, tau)| g * r * tau * (1.0 - (-t / tau).exp()))
                .sum::<f64>();
        max_err = max_err.max((sxy(&s) - analytic).abs());
        scale = scale.max(analytic.abs());
    }
    assert!(
        max_err / scale < 1e-10,
        "relative error {}",
        max_err / scale
    );
}

/// Stress relaxation after a ramp of duration t_r followed by a hold.
/// σ(t) = G_∞ γ0 + Σ G_k r τ_k (1 − e^{−t_r/τ_k}) e^{−(t − t_r)/τ_k}.
#[test]
fn relaxation_after_ramp_matches_analytic() {
    let m = model();
    let mut st = m.initial_state();
    let gamma0 = 0.02;
    let t_r = 0.5;
    let r = gamma0 / t_r;
    let dt = 0.005;
    let mut max_err: f64 = 0.0;
    for n in 1..=1000 {
        let t = n as f64 * dt;
        let gamma = if t <= t_r { r * t } else { gamma0 };
        let s = m
            .step(&mut st, &shear(gamma), Seconds::new(dt))
            .expect("step");
        let analytic = if t <= t_r {
            G_INF * r * t
                + BRANCHES
                    .iter()
                    .map(|&(g, tau)| g * r * tau * (1.0 - (-t / tau).exp()))
                    .sum::<f64>()
        } else {
            G_INF * gamma0
                + BRANCHES
                    .iter()
                    .map(|&(g, tau)| {
                        g * r * tau * (1.0 - (-t_r / tau).exp()) * (-(t - t_r) / tau).exp()
                    })
                    .sum::<f64>()
        };
        max_err = max_err.max((sxy(&s) - analytic).abs());
    }
    let scale = G_INF * gamma0;
    assert!(
        max_err / scale < 1e-10,
        "relative error {}",
        max_err / scale
    );
}

/// Full 3D check with a non-degenerate strain direction D (not diagonal, not isotropic).
/// ε(t) = r t D gives σ = K tr(ε) I + 2 G_∞ dev(ε) + Σ 2 G_k r τ_k (1 − e^{−t/τ_k}) dev(D).
#[test]
fn three_dimensional_ramp_matches_analytic_tensor() {
    let dir: [[f64; 3]; 3] = [[1.0, 0.3, -0.2], [0.3, -0.5, 0.7], [-0.2, 0.7, 0.4]];
    let tr_dir = dir[0][0] + dir[1][1] + dir[2][2];
    let dev_dir: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| dir[i][j] - if i == j { tr_dir / 3.0 } else { 0.0 })
    });
    let m = model();
    let mut st = m.initial_state();
    let r = 0.01;
    let dt = 0.002;
    let mut max_err: f64 = 0.0;
    let mut scale: f64 = 0.0;
    for n in 1..=1000 {
        let t = n as f64 * dt;
        let eps: SymTensor<Dimensionless> = SymTensor(std::array::from_fn(|i| {
            std::array::from_fn(|j| d(r * t * dir[i][j]))
        }));
        let s = m.step(&mut st, &eps, Seconds::new(dt)).expect("step");
        let relax: f64 = BRANCHES
            .iter()
            .map(|&(g, tau)| 2.0 * g * r * tau * (1.0 - (-t / tau).exp()))
            .sum();
        for (i, row) in dev_dir.iter().enumerate() {
            for (j, dv) in row.iter().enumerate() {
                let delta = if i == j { 1.0 } else { 0.0 };
                let analytic =
                    K_BULK * r * t * tr_dir * delta + 2.0 * G_INF * r * t * dv + relax * dv;
                max_err = max_err.max((s.0[i][j].value() - analytic).abs());
                scale = scale.max(analytic.abs());
            }
        }
    }
    assert!(
        max_err / scale < 1e-10,
        "relative error {}",
        max_err / scale
    );
}

/// Hydrostatic strain is purely elastic: σ = 3 K ε0 (no relaxation of the bulk part).
#[test]
fn hydrostatic_strain_is_elastic_with_bulk_modulus() {
    let m = model();
    let mut st = m.initial_state();
    let e0 = 1.0e-3;
    let eps: SymTensor<Dimensionless> = SymTensor(std::array::from_fn(|i| {
        std::array::from_fn(|j| if i == j { d(e0) } else { d(0.0) })
    }));
    let s = m.step(&mut st, &eps, Seconds::new(0.01)).expect("step");
    #[allow(clippy::needless_range_loop)]
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 3.0 * K_BULK * e0 } else { 0.0 };
            assert!((s.0[i][j].value() - expected).abs() < 1e-6 * K_BULK * e0);
        }
    }
}

/// Stability for steps much longer than every relaxation time (dt = 50 τ_max).
/// The update must stay finite and bounded by the instantaneous modulus.
#[test]
fn long_steps_stay_bounded() {
    let m = model();
    let mut st = m.initial_state();
    let gamma = 0.01;
    let dt = 50.0 * 10.0;
    let s = m
        .step(&mut st, &shear(gamma), Seconds::new(dt))
        .expect("step");
    let stress = sxy(&s);
    let g_inst = G_INF + BRANCHES.iter().map(|b| b.0).sum::<f64>();
    assert!(stress.is_finite());
    assert!(stress >= G_INF * gamma * (1.0 - 1e-12));
    assert!(stress <= g_inst * gamma * (1.0 + 1e-12));
    // Repeated long steps with reversal must not blow up.
    for n in 0..200 {
        let g = if n % 2 == 0 { -gamma } else { gamma };
        let s = m.step(&mut st, &shear(g), Seconds::new(dt)).expect("step");
        assert!(sxy(&s).is_finite() && sxy(&s).abs() <= g_inst * gamma * (1.0 + 1e-9));
    }
}

/// Zener (standard linear solid, parallel form) creep under a step shear stress τ0.
/// With G_∞ = 2, G_1 = 3, τ = 1 (試験用、単位は Pa と s と同じ数値)，
/// γ(t) = τ0/G_∞ − τ0 (1/G_∞ − 1/(G_∞+G_1)) e^{−kt}, k = G_∞ / (τ (G_∞+G_1)).
#[test]
fn zener_creep_matches_analytic_and_is_first_order() {
    let g_inf = 2.0;
    let g1 = 3.0;
    let tau = 1.0;
    let tau0 = 1.0;
    let m = ViscoelasticModel::new(
        Pressure::new(1.0e3),
        Pressure::new(g_inf),
        vec![PronyBranch {
            shear_modulus: Pressure::new(g1),
            relaxation_time: Seconds::new(tau),
        }],
    )
    .expect("valid");
    let k = g_inf / (tau * (g_inf + g1));
    let analytic =
        |t: f64| tau0 / g_inf - tau0 * (1.0 / g_inf - 1.0 / (g_inf + g1)) * (-k * t).exp();
    let t_end = 5.0;

    let run = |n: usize| {
        let dt = tau / n as f64;
        let steps = (t_end / dt).round() as usize;
        let mut st = m.initial_state();
        let mut gamma = 0.0;
        for _ in 0..steps {
            gamma = m
                .shear_stress_step(&mut st, Pressure::new(tau0), Seconds::new(dt))
                .expect("step")
                .value();
        }
        let t = steps as f64 * dt;
        (gamma - analytic(t)).abs()
    };
    let e1 = run(50);
    let e2 = run(100);
    let e3 = run(200);
    let order1 = (e1 / e2).log2();
    let order2 = (e2 / e3).log2();
    // Report the measured orders; the step jump in stress makes the start first order.
    println!("creep errors: {e1:.3e} {e2:.3e} {e3:.3e}, orders {order1:.3} {order2:.3}");
    assert!(e3 < 1e-2, "error {e3}");
    assert!(order2 > 0.8, "order {order2}");
}

/// Steady-state sinusoidal shear: γ = γ0 sin ωt.
/// Standard linear solid G′ = G_∞ + G_1 (ωτ)²/(1+(ωτ)²), G″ = G_1 ωτ/(1+(ωτ)²).
/// The stress is σ = γ0 (G′ sin ωt + G″ cos ωt). Also the loop area per cycle is π G″ γ0².
fn sinusoid_moduli(n_per_period: usize) -> (f64, f64, f64) {
    let g1 = BRANCHES[0].0;
    let tau = BRANCHES[0].1;
    let omega = 2.0 / tau; // ωτ = 2
    let period = 2.0 * std::f64::consts::PI / omega;
    let dt = period / n_per_period as f64;
    let gamma0 = 1.0e-3;
    let m = ViscoelasticModel::new(
        Pressure::new(K_BULK),
        Pressure::new(G_INF),
        vec![PronyBranch {
            shear_modulus: Pressure::new(g1),
            relaxation_time: Seconds::new(tau),
        }],
    )
    .expect("valid");
    let mut st = m.initial_state();
    let cycles = 30; // e^{-t/τ} at t = 30 periods is far below the tolerance
    let mut g_prime = 0.0;
    let mut g_second = 0.0;
    let mut loop_area = 0.0;
    let mut prev: Option<(f64, f64)> = None;
    for c in 0..cycles {
        for k in 0..n_per_period {
            let t = (c * n_per_period + k + 1) as f64 * dt;
            let gamma = gamma0 * (omega * t).sin();
            let s = m
                .step(&mut st, &shear(gamma), Seconds::new(dt))
                .expect("step");
            let sig = sxy(&s);
            if c == cycles - 1 {
                g_prime += sig * (omega * t).sin();
                g_second += sig * (omega * t).cos();
                if let Some((pg, _)) = prev {
                    loop_area += 0.5 * (sig + prev.map_or(sig, |p| p.1)) * (gamma - pg);
                }
            }
            prev = Some((gamma, sig));
        }
    }
    let g_prime = 2.0 * g_prime / (n_per_period as f64 * gamma0);
    let g_second = 2.0 * g_second / (n_per_period as f64 * gamma0);
    (g_prime, g_second, loop_area)
}

#[test]
fn dynamic_moduli_match_standard_linear_solid_and_converge() {
    let g1 = BRANCHES[0].0;
    let x = 2.0_f64; // ωτ
    let g_prime_exact = G_INF + g1 * x * x / (1.0 + x * x);
    let g_second_exact = g1 * x / (1.0 + x * x);
    let gamma0 = 1.0e-3;

    let (gp_a, gs_a, _) = sinusoid_moduli(100);
    let (gp_b, gs_b, _) = sinusoid_moduli(200);
    let (gp_c, gs_c, _) = sinusoid_moduli(400);
    let err_a = (gp_a - g_prime_exact)
        .abs()
        .max((gs_a - g_second_exact).abs());
    let err_b = (gp_b - g_prime_exact)
        .abs()
        .max((gs_b - g_second_exact).abs());
    let err_c = (gp_c - g_prime_exact)
        .abs()
        .max((gs_c - g_second_exact).abs());
    let rel_c = err_c / g_prime_exact;
    let order = (err_b / err_c).log2();
    println!(
        "G' = {gp_c:.6e} (exact {g_prime_exact:.6e}), G'' = {gs_c:.6e} (exact {g_second_exact:.6e}), rel err {rel_c:.3e}, order {order:.3}, errs {err_a:.3e} {err_b:.3e} {err_c:.3e}"
    );
    assert!(rel_c < 1e-4, "relative error {rel_c}");
    assert!((order - 2.0).abs() < 0.2, "order {order}");
    // Loop area per cycle: ∮σ dγ = π G″ γ0².
    let (_, _, area) = sinusoid_moduli(400);
    let area_exact = std::f64::consts::PI * g_second_exact * gamma0 * gamma0;
    assert!(
        (area - area_exact).abs() / area_exact < 1e-4,
        "loop area {area} vs {area_exact}"
    );
    assert!(area > 0.0, "dissipation must be positive");
}
