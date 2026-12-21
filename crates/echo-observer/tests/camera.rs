//! Thin-lens camera tests. Reference values come from the defining aperture integral
//! (evaluated by deterministic quadrature and by Monte Carlo), from the closed form
//! `π a² / (v² + a²)` of that integral, and from the analytic blur-circle formula. The
//! paraxial camera equation is checked against the exact integral with its analytic
//! relative error, not against itself.
//!
//! Terms: PH-28-001, PH-28-007, PH-08-048, PH-08-047

use core::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Length, Radiance};
use echo_observer::camera::{
    CameraError, ThinLensCamera, camera_equation_irradiance, sample_unit_disk,
};

fn camera(focus_m: f64, n: f64) -> ThinLensCamera {
    ThinLensCamera::new(
        Length::new(50.0e-3),
        n,
        Length::new(focus_m),
        Length::new(36.0e-3),
        Length::new(24.0e-3),
    )
    .expect("valid camera")
}

/// Per-unit-radiance aperture integrand for a sensor point at `(x, y)` (sensor at `z = -v`,
/// lens at `z = 0`): `cos θ_s cos θ_l / r²` with both normals along z gives `d_z² / |d|⁴`.
fn integrand(v: f64, x: f64, y: f64, ox: f64, oy: f64) -> f64 {
    let dx = ox - x;
    let dy = oy - y;
    let r2 = dx * dx + dy * dy + v * v;
    v * v / (r2 * r2)
}

/// Deterministic midpoint quadrature of `∫_A L cos θ_s cos θ_l / r² dA` over the aperture disk.
fn quadrature_irradiance(v: f64, a: f64, x: f64, y: f64) -> f64 {
    const NR: usize = 4000;
    const NPHI: usize = 64;
    let mut sum = 0.0;
    for i in 0..NR {
        let rho = a * (i as f64 + 0.5) / NR as f64;
        for j in 0..NPHI {
            let phi = 2.0 * PI * (j as f64 + 0.5) / NPHI as f64;
            sum += integrand(v, x, y, rho * phi.cos(), rho * phi.sin()) * rho;
        }
    }
    sum * (a / NR as f64) * (2.0 * PI / NPHI as f64)
}

/// Monte Carlo estimate of the aperture integral with uniform lens sampling.
/// Returns `(estimate, standard error)`.
fn mc_irradiance(v: f64, a: f64, x: f64, y: f64, n: u32) -> (f64, f64) {
    let rng = Rng::new(0x5EED_CAFE, 7);
    let area = PI * a * a;
    let (mut mean, mut m2) = (0.0, 0.0);
    for k in 0..n {
        let u1 = rng.uniform_f64(0, k, 0);
        let u2 = rng.uniform_f64(0, k, 1);
        let (u, w) = sample_unit_disk(u1, u2);
        let f = area * integrand(v, x, y, u * a, w * a);
        // Welford update for the sample mean and variance.
        let delta = f - mean;
        mean += delta / (k as f64 + 1.0);
        m2 += delta * (f - mean);
    }
    let var = m2 / (n as f64 - 1.0);
    (mean, (var / n as f64).sqrt())
}

#[test]
fn quadrature_matches_closed_form_on_axis() {
    // E = π L a² / (v² + a²) for an on-axis point with uniform radiance L = 1.
    for &(focus, n) in &[(1.0e6, 8.0), (2.0, 2.8), (2.0, 16.0)] {
        let cam = camera(focus, n);
        let v = cam.sensor_distance().value();
        let a = 0.5 * cam.aperture_diameter().value();
        let exact = PI * a * a / (v * v + a * a);
        let quad = quadrature_irradiance(v, a, 0.0, 0.0);
        assert!(
            (quad - exact).abs() <= 1e-7 * exact,
            "N={n}, s_f={focus}: quadrature {quad} vs closed form {exact}"
        );
    }
}

#[test]
fn monte_carlo_matches_aperture_integral_within_5_sigma() {
    // Off-axis point as well as on-axis, at f/2.8 (large aperture, so the MC error is visible).
    for &(x, y) in &[(0.0, 0.0), (8.0e-3, 0.0), (0.0, 12.0e-3)] {
        let cam = camera(2.0, 2.8);
        let v = cam.sensor_distance().value();
        let a = 0.5 * cam.aperture_diameter().value();
        let quad = quadrature_irradiance(v, a, x, y);
        let (mc, sigma) = mc_irradiance(v, a, x, y, 400_000);
        assert!(
            (mc - quad).abs() <= 5.0 * sigma,
            "sensor ({x}, {y}): MC {mc} vs quadrature {quad}, 5σ = {}",
            5.0 * sigma
        );
    }
}

#[test]
fn paraxial_camera_equation_differs_from_exact_by_a2_over_v2() {
    // exact / paraxial = v² / (v² + a²) = 1 / (1 + ε) with ε = a² / v² = 1/(4 N² (1+m)²).
    for &(focus, n) in &[(1.0e6, 16.0), (2.0, 8.0), (2.0, 22.0)] {
        let cam = camera(focus, n);
        let v = cam.sensor_distance().value();
        let a = 0.5 * cam.aperture_diameter().value();
        let eps = a * a / (v * v);
        let exact = PI * a * a / (v * v + a * a);
        let paraxial =
            camera_equation_irradiance(Radiance::new(1.0), 1.0, n, cam.magnification(), 0.0)
                .value();
        assert!(
            (paraxial - 1.0 / (4.0 * n * n * (1.0 + cam.magnification()).powi(2)) * PI).abs()
                <= 1e-15 * paraxial,
            "camera equation closed form"
        );
        let rel = exact / paraxial - 1.0 / (1.0 + eps);
        assert!(
            rel.abs() <= 1e-9,
            "N={n}, s_f={focus}: relative residual {rel}"
        );
    }
}

#[test]
fn off_axis_falls_as_cos4_within_paraxial_error() {
    // Sensor point at field angle θ: x = v tanθ (chief ray through the lens centre).
    let cam = camera(1.0e6, 8.0);
    let v = cam.sensor_distance().value();
    let a = 0.5 * cam.aperture_diameter().value();
    let eps = a * a / (v * v);
    let on_axis = quadrature_irradiance(v, a, 0.0, 0.0);
    for &theta in &[0.2_f64, 0.5, 0.8] {
        let x = v * theta.tan();
        let e = quadrature_irradiance(v, a, x, 0.0);
        let ratio = e / on_axis;
        let cos4 = theta.cos().powi(4);
        // Deviation from cos⁴θ is O(ε); allow a few ε (measured, not fitted).
        assert!(
            (ratio - cos4).abs() <= 3.0 * eps,
            "θ={theta}: ratio {ratio} vs cos⁴θ {cos4}, ε = {eps}"
        );
    }
}

#[test]
fn blur_circle_matches_analytic_diameter() {
    // f = 50 mm, N = 2.8, focused at 2 m. Object point at 5 m on axis.
    let cam = camera(2.0, 2.8);
    let v_f = cam.sensor_distance().value();
    let a = 0.5 * cam.aperture_diameter().value();
    let s = 5.0;
    let c_analytic = cam.circle_of_confusion(Length::new(s)).value();
    // Rim sample (u, w) = (1, 0) gives the blur-circle radius exactly.
    let (x_rim, _) = cam.sensor_hit(Vec3::new(0.0, 0.0, s), (1.0, 0.0));
    assert!(
        (2.0 * x_rim.value().abs() - c_analytic).abs() <= 1e-9 * c_analytic,
        "blur diameter {} vs analytic {c_analytic}",
        2.0 * x_rim.value().abs()
    );
    // Every lens sample lands inside the blur circle.
    for k in 0..1000u32 {
        let rng = Rng::new(99, 3);
        let (u, w) = sample_unit_disk(rng.uniform_f64(0, k, 0), rng.uniform_f64(0, k, 1));
        let (x, y) = cam.sensor_hit(Vec3::new(0.0, 0.0, s), (u, w));
        assert!(x.value().hypot(y.value()) <= 0.5 * c_analytic * (1.0 + 1e-12));
    }
    // Consistency with the sensor distance: the blur diameter is D |v - v_f| / v.
    let v = echo_observer::camera::image_distance(Length::new(50.0e-3), Length::new(s)).value();
    assert!((2.0 * a * (v - v_f).abs() / v - c_analytic).abs() <= 1e-9 * c_analytic);
}

#[test]
fn in_focus_point_has_no_blur() {
    let cam = camera(2.0, 2.8);
    let (x, y) = cam.sensor_hit(Vec3::new(0.0, 0.0, 2.0), (0.7, -0.3));
    assert!(x.value().abs() < 1e-15 && y.value().abs() < 1e-15);
    assert_eq!(cam.circle_of_confusion(Length::new(2.0)).value(), 0.0);
}

#[test]
fn generated_rays_pass_through_the_conjugate_focus_point() {
    // A ray generated for a sensor point must hit the in-focus object point, and that point
    // must image back onto the same sensor point through the same lens sample.
    let cam = camera(2.0, 2.8);
    let v = cam.sensor_distance().value();
    let s_f = 2.0;
    let (x, y) = (3.0e-3, -7.0e-3);
    for &(u, w) in &[(0.3, 0.1), (-0.6, 0.5), (0.0, -0.9)] {
        let ray = cam
            .generate_ray(Length::new(x), Length::new(y), (u, w))
            .expect("on sensor");
        // Point on the ray at z = s_f.
        let t = (s_f - ray.origin.z) / ray.direction.z;
        let p = Vec3::new(
            ray.origin.x + t * ray.direction.x,
            ray.origin.y + t * ray.direction.y,
            ray.origin.z + t * ray.direction.z,
        );
        assert!((p.x + x * s_f / v).abs() <= 1e-12 && (p.y + y * s_f / v).abs() <= 1e-12);
        assert!((p.z - s_f).abs() <= 1e-12);
        let (hx, hy) = cam.sensor_hit(p, (u, w));
        assert!((hx.value() - x).abs() <= 1e-12 && (hy.value() - y).abs() <= 1e-12);
        let norm = ray
            .direction
            .x
            .hypot(ray.direction.y)
            .hypot(ray.direction.z);
        assert!((norm - 1.0).abs() <= 1e-12);
    }
}

#[test]
fn ray_generation_rejects_points_off_the_sensor() {
    let cam = camera(2.0, 2.8);
    let err = cam
        .generate_ray(Length::new(0.02), Length::new(0.0), (0.0, 0.0))
        .unwrap_err();
    assert_eq!(err, CameraError::OutsideSensor);
}

#[test]
fn invalid_parameters_are_rejected() {
    let sensor = (Length::new(36e-3), Length::new(24e-3));
    let f = Length::new(50e-3);
    assert!(ThinLensCamera::new(f, 2.8, Length::new(0.05), sensor.0, sensor.1).is_err());
    assert!(ThinLensCamera::new(f, 0.0, Length::new(2.0), sensor.0, sensor.1).is_err());
    assert!(ThinLensCamera::new(f, 2.8, Length::new(2.0), Length::new(0.0), sensor.1).is_err());
    assert!(ThinLensCamera::new(f, 2.8, Length::new(2.0), sensor.0, sensor.1).is_ok());
}

#[test]
fn camera_equation_scales_with_cos4_and_transmittance() {
    let cam = camera(2.0, 4.0);
    let l = Radiance::new(10.0);
    let e0 = cam.irradiance_on_sensor(l, 0.9, 0.0).value();
    let e1 = cam.irradiance_on_sensor(l, 0.9, 0.4).value();
    assert!((e1 / e0 - 0.4_f64.cos().powi(4)).abs() <= 1e-15);
    let e_half_t = cam.irradiance_on_sensor(l, 0.45, 0.0).value();
    assert!((e0 / e_half_t - 2.0).abs() <= 1e-15);
}
