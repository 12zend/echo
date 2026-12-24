//! Model tests for T-0414 numerics_a.
//!
//! Terms: PH-30-001, PH-30-002, PH-30-003, PH-30-004, PH-30-005, PH-30-006,
//! PH-30-007, PH-30-008, PH-30-009, PH-30-010, PH-30-011, PH-30-012, PH-30-013,
//! PH-30-014

use core::f64::consts::TAU;

use echo_core::math::Vec3;
use echo_core::units::{Acceleration, Length, Time, Velocity};
use echo_validate::numerics_a::*;

#[test]
fn diffusion_gaussian_peak_matches_similarity_solution() {
    let run = diffuse_gaussian(
        2.2e-5,
        Length::new(1.0),
        201,
        Time::new(100.0),
        Length::new(0.04),
    )
    .unwrap();
    let sigma_t = (0.04_f64.powi(2) + 2.0 * 2.2e-5 * run.final_time.value()).sqrt();
    let expected = 0.04 / sigma_t;
    assert!((run.final_profile[100] - expected).abs() < 2e-3);
    for (a, b) in run.initial.iter().zip(run.initial.iter().rev()) {
        assert!((a - b).abs() < 1e-15);
    }
}

#[test]
fn sphere_and_mesh_sdf_converge_with_refinement() {
    let radius = 1.0;
    let dir = Vec3::new(1.0, 0.3, 0.2).normalized();
    let point = dir * (1.3 * radius);
    let analytic = sphere_signed_distance(Vec3::zero(), radius, point);
    let mut errors = Vec::new();
    for level in 1..=3 {
        let mesh = TriangleMesh::icosphere(radius, level).unwrap();
        errors.push((mesh.signed_distance(point) - analytic).abs());
    }
    assert!(errors[2] < errors[1] && errors[1] < errors[0]);
    let ratio = errors[1] / errors[2];
    assert!(ratio > 2.5, "ratio {ratio}");
    assert!(sphere_contains(Vec3::zero(), radius, dir * 0.5));
    assert!(!sphere_contains(Vec3::zero(), radius, dir * 1.5));
}

#[test]
fn boundary_conditions_hold_dirichlet_and_conserve_periodic_mass() {
    let uniform = vec![350.0; 51];
    let dir = heat_1d(
        &uniform,
        2.2e-5,
        Length::new(0.02),
        Time::new(7.2727),
        20,
        ThermalBoundary::Dirichlet {
            left: 300.0,
            right: 300.0,
        },
    )
    .unwrap();
    assert!((dir.final_profile[0] - 300.0).abs() < 1e-12);
    assert!((dir.final_profile[50] - 300.0).abs() < 1e-12);
    let per = heat_1d(
        &uniform,
        2.2e-5,
        Length::new(0.02),
        Time::new(7.2727),
        20,
        ThermalBoundary::Periodic,
    )
    .unwrap();
    for &v in &per.final_profile {
        assert!((v - 350.0).abs() < 1e-12);
    }
    assert!(
        heat_1d(
            &uniform,
            2.2e-5,
            Length::new(0.02),
            Time::new(100.0),
            1,
            ThermalBoundary::Periodic
        )
        .is_err()
    );
}

#[test]
fn constitutive_laws_match_analytic_relations() {
    let e = LinearElastic {
        youngs_modulus_pa: 200e9,
    };
    assert!((e.stress_pa(1e-3, 0.0) - 2e8).abs() < 1e-3);
    assert_eq!(e.dissipated_power_w_per_m3(5.0), 0.0);
    let mu = LinearViscous {
        viscosity_pa_s: 1e-3,
    };
    assert!((mu.stress_pa(0.0, 2.0) - 2e-3).abs() < 1e-15);
    assert!((mu.dissipated_power_w_per_m3(2.0) - 4e-3).abs() < 1e-15);
}

#[test]
fn gravity_free_fall_matches_parabola() {
    let field = UniformGravity {
        gravity: Acceleration::new(9.80665),
    };
    let run = integrate_field(&field, Vec3::zero(), Vec3::zero(), Time::new(0.01), 100).unwrap();
    let last = run.positions.last().unwrap();
    let t = 1.0;
    let exact = -0.5 * 9.80665 * t * t;
    assert!((last.y - exact).abs() < 1e-10);
}

#[test]
fn scale_classifier_and_camera_relative_precision() {
    assert_eq!(
        classify_scale(Length::new(1e-9)).unwrap(),
        ScaleClass::Microscopic
    );
    assert_eq!(
        classify_scale(Length::new(1e-3)).unwrap(),
        ScaleClass::Continuum
    );
    assert_eq!(
        classify_scale(Length::new(1e6)).unwrap(),
        ScaleClass::Planetary
    );
    assert!(classify_scale(Length::new(-1.0)).is_err());
    let err = camera_relative_separation_error(Length::new(1e-3)).unwrap();
    assert!(err <= 1e-3, "err {err}");
}

#[test]
fn finite_differences_have_theoretical_orders() {
    let exact = 1.0_f64;
    let hs: [f64; 4] = [0.08, 0.04, 0.02, 0.01];
    let errs: Vec<f64> = hs
        .iter()
        .map(|&h| {
            let v = [(-h).sin(), 0.0, h.sin()];
            (central_difference(&v, 1, h).unwrap() - exact).abs()
        })
        .collect();
    let order = (errs[0] / errs[3]).log2() / (hs[0] / hs[3]).log2();
    assert!((order - 2.0).abs() < 0.01, "order {order}");
    let x0: f64 = 1.0;
    let exact_u = x0.cos();
    let u = [((x0 - 0.01).sin()), x0.sin(), ((x0 + 0.01).sin())];
    let du = upwind_difference_first(&u, 1, 0.01).unwrap();
    assert!((du - exact_u).abs() < 0.01);
}

#[test]
fn euler_grows_and_verlet_conserves_energy() {
    let omega = TAU;
    let euler = oscillator_euler(omega, 1.0, Time::new(0.01), 100).unwrap();
    let verlet = oscillator_verlet(omega, 1.0, Time::new(0.01), 100).unwrap();
    let amp = |r: &OscillatorRun| -> f64 {
        r.positions
            .last()
            .unwrap()
            .hypot(r.velocities.last().unwrap() / omega)
    };
    assert!(amp(&euler) > amp(&verlet));
    let energy = |x: f64, v: f64| 0.5 * v * v + 0.5 * omega * omega * x * x;
    assert!(
        (energy(verlet.positions[100], verlet.velocities[100]) - 0.5 * omega * omega).abs() < 0.01
    );
}

#[test]
fn upwind_and_lax_wendroff_amplitudes_match_von_neumann() {
    let c = 0.5;
    let k_dx = TAU * 2.0 / 64.0;
    let up = upwind_amplitude_factor(c, k_dx);
    let lw = lax_wendroff_amplitude_factor(c, k_dx);
    assert!(up < 1.0 && lw < 1.0 && up < lw);
    let run = advect_sine_upwind(Velocity::new(1.0), c, 2, 64, 20, 20).unwrap();
    assert!((run.amplitudes[1] - up.powi(20)).abs() < 1e-10);
}

#[test]
fn aliasing_folds_and_box_filter_attenuates() {
    let fs = 128.0;
    let samples = sample_cosine(160.0, fs, 128, false).unwrap();
    let f = dominant_frequency(&samples, fs).unwrap();
    assert!((f - 32.0).abs() < 1e-6);
    let filtered = sample_cosine(160.0, fs, 128, true).unwrap();
    let amp = fourier_amplitude(&filtered, fs, 32.0).unwrap();
    let sinc = (core::f64::consts::PI * 160.0 / fs).sin() / (core::f64::consts::PI * 160.0 / fs);
    assert!((amp - sinc.abs()).abs() < 1e-6);
}

#[test]
fn richardson_cancels_second_order_term() {
    let k = 1.0;
    let d1 = central_derivative_h(k, 0.04).unwrap();
    let d2 = central_derivative_h(k, 0.02).unwrap();
    let coarse_err = (d1 - k).abs();
    let rich = richardson_extrapolate(d1, d2, 2.0);
    let rich_err = (rich - k).abs();
    assert!(rich_err < coarse_err * 1e-3, "{coarse_err} {rich_err}");
}
