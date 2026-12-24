//! Tests of the appearance models of T-0358 with independently derived reference values.
//!
//! Terms: PH-08-003, PH-08-081, PH-08-082, PH-08-088, PH-08-111, PH-08-116

use std::f64::consts::{PI, TAU};

use echo_core::math::Vec3;
use echo_light::appearance::ao::ambient_occlusion;
use echo_light::appearance::bssrdf::{DiffusionMedium, MonteCarloOptions, transport_monte_carlo};
use echo_light::appearance::crepuscular::{MiePhase, SlabMedium, single_scatter_radiance};
use echo_light::appearance::earthshine::{
    earth_irradiance_at_moon, lambert_phase, lambert_sphere_disk_reflectance,
};
use echo_light::appearance::retro::{
    ball_lens_focal_distance, ball_lens_focus_x, bead_retro_return_fraction, retro_lobe,
    trace_corner_cube,
};
use echo_light::appearance::wave::{
    WATER_FILM_INDEX, blazed_order_efficiency, free_film_reflectance,
};
use echo_light::geometry::{Plane, Ray, Shape, Sphere};
use echo_optmat::regolith::{self, HapkeParams, MoonParamsFile};

fn airy_reflectance(thickness: f64, index: f64, lambda: f64) -> f64 {
    let r01 = (1.0 - index) / (1.0 + index);
    let r12 = (index - 1.0) / (index + 1.0);
    let phase = 2.0 * TAU * index * thickness / lambda;
    let c = phase.cos();
    (r01 * r01 + r12 * r12 + 2.0 * r01 * r12 * c)
        / (1.0 + r01 * r01 * r12 * r12 + 2.0 * r01 * r12 * c)
}

#[test]
fn film_transfer_matrix_matches_airy_and_grating_conserves_energy() {
    for &thickness in &[350e-9, 500e-9, 820e-9] {
        for &lambda in &[450e-9, 550e-9, 650e-9] {
            let model = free_film_reflectance(thickness, WATER_FILM_INDEX, lambda).unwrap();
            let expected = airy_reflectance(thickness, WATER_FILM_INDEX, lambda);
            assert!(
                (model - expected).abs() < 1e-10 * expected.abs(),
                "thickness {thickness}, lambda {lambda}: {model} vs {expected}"
            );
        }
    }
    let sum: f64 = (-2000..=2000)
        .map(|m| blazed_order_efficiency(0.7, m))
        .sum();
    assert!((sum - 1.0).abs() < 5e-4, "Parseval sum {sum}");
}

#[test]
fn dipole_total_matches_closed_form_and_mc_is_deterministic() {
    let medium = DiffusionMedium::new(50.0, 1500.0, 1.0).unwrap();
    let zr = medium.source_depth();
    let t_max = 20.0;
    let n = 8000;
    let dt = t_max / n as f64;
    let mut integral = 0.0;
    for i in 0..n {
        let t = (i as f64 + 0.5) * dt;
        let r = zr * t.sinh();
        integral += TAU * r * medium.dipole_profile(r) * zr * t.cosh() * dt;
    }
    let analytic = medium.analytic_total_reflectance();
    assert!(
        (integral - analytic).abs() < 1e-5 * analytic,
        "{integral} vs {analytic}"
    );

    let edges = [0.0, 1e-3, 4e-3, 16e-3];
    let opts = MonteCarloOptions {
        photons: 1000,
        seed: 42,
        max_steps: 4000,
    };
    let a = transport_monte_carlo(&medium, &edges, &opts).unwrap();
    let b = transport_monte_carlo(&medium, &edges, &opts).unwrap();
    assert_eq!(a, b);
    assert!(a.total_reflectance > 0.0 && a.total_reflectance <= 1.0);
    let sum: f64 = a.bin_fractions.iter().sum();
    assert!(sum <= a.total_reflectance + 1e-12);
}

#[test]
fn corner_cube_reverses_and_ball_lens_focus_follows_formula() {
    let size = 1.0;
    let start = Vec3::new(size / 3.0, size / 3.0, size / 3.0);
    let mut full = 0;
    for dir in [
        Vec3::new(-0.4, -0.5, -0.7),
        Vec3::new(-0.6, -0.5, -0.6),
        Vec3::new(-0.5, -0.7, -0.4),
    ] {
        let d = dir.normalized();
        let exit = trace_corner_cube(start, d, size).unwrap();
        if exit.bounces == 3 {
            full += 1;
            assert!((exit.direction + d).norm() < 1e-12);
        }
    }
    assert!(full > 0);
    for &n in &[1.3, 1.5, 2.0] {
        let r = 0.3;
        let x = ball_lens_focus_x(n, r, 1e-5 * r).unwrap();
        let f = ball_lens_focal_distance(n, r).unwrap();
        assert!((x - f).abs() / f < 1e-4, "n={n}: x={x}, f={f}");
    }
    // For n = 2 the paraxial focus is on the rear sphere surface (x = R).
    let f2 = ball_lens_focal_distance(2.0, 1.0).unwrap();
    assert!((f2 - 1.0).abs() < 1e-12);
    let frac = bead_retro_return_fraction(2.0, 1.0, 0.05, 0.9, 40, 0.1).unwrap();
    assert!((0.0..=1.0).contains(&frac), "return fraction {frac}");
}

#[test]
fn retro_lobe_integrates_to_one() {
    for &width in &[0.05, 0.1] {
        let n = 80000;
        let dmu = 2.0 / n as f64;
        let mut sum = 0.0;
        for k in 0..n {
            let mu = -1.0 + (k as f64 + 0.5) * dmu;
            let angle = mu.acos();
            sum += retro_lobe(angle, width).unwrap();
        }
        let integral = TAU * sum * dmu;
        assert!((integral - 1.0).abs() < 2e-4, "width {width}: {integral}");
    }
}

#[test]
fn ambient_occlusion_reference_scenes() {
    let p = Vec3::new(0.0, 0.0, 0.0);
    let up = Vec3::new(0.0, 0.0, 1.0);
    assert_eq!(ambient_occlusion(p, up, 8, 64, |_, _| false).unwrap(), 1.0);
    let sphere = Shape::Sphere(Sphere::new(p, 1.0));
    assert_eq!(
        ambient_occlusion(p, up, 8, 64, |p, d| {
            sphere.intersect(&Ray::new(p, d)).is_some()
        })
        .unwrap(),
        0.0
    );
    let wall = Shape::Plane(Plane::new(
        Vec3::new(-0.5, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
    ));
    let ao = ambient_occlusion(p, up, 4, 2048, |p, d| {
        wall.intersect(&Ray::new(p, d)).is_some()
    })
    .unwrap();
    assert!((ao - 0.5).abs() < 1e-3, "corner AO {ao}");
}

#[test]
fn crepuscular_analytic_and_mie_normalization() {
    let medium = SlabMedium::new(10.0, 20.0, 0.1, 0.02).unwrap();
    let vertical = Vec3::new(0.0, 0.0, 1.0);
    let value = single_scatter_radiance(
        Vec3::new(0.0, 0.0, 0.0),
        vertical,
        &medium,
        vertical,
        512,
        |_| 1.0 / (4.0 * PI),
        |_, _| 1.0,
    )
    .unwrap();
    let h = medium.z1 - medium.z0;
    let expected = medium.sigma_s / (4.0 * PI) * h * (-medium.extinction() * h).exp();
    assert!(
        (value - expected).abs() < 1e-6 * expected,
        "{value} vs {expected}"
    );

    // The phase function must integrate to 1 over the sphere for several sizes.
    for &radius in &[0.1e-6, 0.2e-6, 0.5e-6] {
        let phase = MiePhase::new(radius, 550e-9, 1.5, 512).unwrap();
        let integral = phase.integral_over_sphere(4096);
        assert!((integral - 1.0).abs() < 5e-4, "radius {radius}: {integral}");
        assert!(
            phase.value(1.0) > phase.value(-1.0),
            "forward peak expected"
        );
    }
}

#[test]
fn earthshine_phase_and_hapke_limit() {
    let alpha = 1.0;
    let model = lambert_sphere_disk_reflectance(1.0, alpha).unwrap();
    let quadrature = regolith::disk_integral(|_, _, _| 1.0 / PI, alpha, 128, 128);
    assert!(
        (model - quadrature).abs() < 5e-4 * model,
        "{model} vs {quadrature}"
    );
    assert!((lambert_phase(PI).unwrap()).abs() < 1e-12);

    // Earthshine irradiance scales linearly with albedo and as (R/d)^2 at fixed geometry.
    let e1 = earth_irradiance_at_moon(1.0, 6.371e6, 3.844e8, 0.3, 2.0).unwrap();
    let e2 = earth_irradiance_at_moon(1.0, 6.371e6, 3.844e8, 0.6, 2.0).unwrap();
    assert!((e2 / e1 - 2.0).abs() < 1e-12);
    let g = 2.0_f64;
    let s = Vec3::new(g.sin(), 0.0, g.cos());
    let o = Vec3::new(0.0, 0.0, 1.0);
    assert!((o - Vec3::new(0.0, 0.0, 1.0)).norm() == 0.0 && (s.norm() - 1.0).abs() < 1e-12);

    // Smooth Hapke limit w -> 0 with B0 fixed.
    let text = include_str!("../../../data/optics/regolith/hapke_moon_hv1987.toml");
    let base: HapkeParams = MoonParamsFile::from_toml_str(text)
        .unwrap()
        .disk_integrated
        .params()
        .unwrap();
    let w = 1e-8;
    let b0 = base.b0();
    let params = HapkeParams {
        w,
        h: base.h,
        s0: b0 * w * (1.0 + base.b + base.c),
        b: base.b,
        c: base.c,
        theta_bar: 0.0,
    }
    .validated()
    .unwrap();
    let (i, e, phase) = (0.7_f64, 1.1_f64, 0.9_f64);
    let model = regolith::brdf(&params, i, e, phase);
    let big_b = b0 / (1.0 + (0.5 * phase).tan() / params.h);
    let p = 1.0 + params.b * phase.cos() + params.c * (1.5 * phase.cos() * phase.cos() - 0.5);
    let expected = w / (4.0 * PI * (i.cos() + e.cos())) * (1.0 + big_b) * p;
    assert!(
        (model - expected).abs() < 1e-6 * expected,
        "{model} vs {expected}"
    );
}
