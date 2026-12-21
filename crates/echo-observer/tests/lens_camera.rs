//! Lens camera tests (T-0035).
//!
//! Expected values are closed forms, independent of the implementation:
//! the solid angle of a disk seen on axis `π a² / (v² + a²)`, the thin-lens equation with
//! the lensmaker focal length, and the forward trace of a point source through
//! `Lens::trace`. The camera's reverse trace is not used to produce any expected value.
//!
//! Terms: PH-08-047, PH-08-049, PH-28-007

use std::path::PathBuf;

use echo_core::units::Length;
use echo_observer::lens::{Lens, Medium, Surface, TraceOutcome};
use echo_observer::lens_camera::{LensCamera, paraxial_image_distance};
use echo_optmat::dispersion::Glass;

/// d line of helium (metres).
const LAMBDA_D: f64 = 587.5618e-9;

fn glass_dir() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/optics/glass"
    ))
}

fn load_bk7() -> Glass {
    Glass::load(&glass_dir().join("N-BK7.toml")).expect("N-BK7 glass file")
}

/// Biconvex lens with front radius `+0.05`, back radius `-0.05`, thickness `t` (metres),
/// and the given semi-apertures for the front and back surfaces.
fn biconvex(glass: &Glass, t: f64, a_front: f64, a_back: f64) -> Lens {
    let surfaces = vec![
        Surface {
            radius: Length::new(0.05),
            thickness: Length::new(t),
            medium_after: Medium::Glass(glass.clone()),
            semi_aperture: Length::new(a_front),
        },
        Surface {
            radius: Length::new(-0.05),
            thickness: Length::new(0.0),
            medium_after: Medium::Air,
            semi_aperture: Length::new(a_back),
        },
    ];
    Lens::from_parts("test_biconvex", surfaces, 1).expect("valid lens")
}

/// Thin-lens focal length from the lensmaker equation `1/f = (n - 1)(1/R1 - 1/R2)`.
fn thin_focal_length(n: f64) -> f64 {
    1.0 / ((n - 1.0) * (1.0 / 0.05 - 1.0 / -0.05))
}

/// Deterministic midpoint grid over `[0, 1)²` with `nu × nphi` samples.
fn grid(nu: usize, nphi: usize) -> impl Iterator<Item = (f64, f64)> {
    (0..nu).flat_map(move |i| {
        (0..nphi).map(move |j| ((i as f64 + 0.5) / nu as f64, (j as f64 + 0.5) / nphi as f64))
    })
}

/// Irradiance estimate for uniform radiance `L = 1` at a sensor point: the mean of the
/// weights of the samples whose ray is not vignetted.
fn irradiance(cam: &LensCamera, x: f64, y: f64, lambda: f64) -> f64 {
    let mut sum = 0.0;
    let mut count = 0_u32;
    for uv in grid(400, 64) {
        let s = cam
            .sample_ray(Length::new(x), Length::new(y), Length::new(lambda), uv)
            .expect("sensor point inside the sensor");
        sum += s.weight.value();
        count += 1;
    }
    sum / f64::from(count)
}

#[test]
fn on_axis_irradiance_matches_aperture_solid_angle_within_2_percent() {
    // Stop at the last surface (semi-aperture a = 3 mm), so the cap limits every ray.
    // Uniform radiance L = 1 gives E = π a² / (v² + a²), with v the sensor distance from the
    // aperture. The sag of the cap is about 0.09 mm, which is well below the tolerance.
    // Spherical aberration shifts the exit pupil, but the reverse trace accounts for it, so
    // the 2 % tolerance covers the residual.
    let glass = load_bk7();
    let a = 0.003;
    let lens = biconvex(&glass, 0.005, 0.0125, a);
    let d = 0.048;
    let cam = LensCamera::new(
        lens,
        Length::new(d),
        Length::new(36.0e-3),
        Length::new(24.0e-3),
    )
    .expect("camera");

    let expected = std::f64::consts::PI * a * a / (d * d + a * a);
    let e = irradiance(&cam, 0.0, 0.0, LAMBDA_D);
    let rel = (e - expected).abs() / expected;
    assert!(
        rel < 0.02,
        "on-axis E = {e:e}, closed form = {expected:e}, relative error {rel:e}"
    );
}

#[test]
fn off_axis_irradiance_decreases_monotonically() {
    // Vignetting and cos⁴ fall-off together decrease the irradiance with field height.
    let glass = load_bk7();
    let lens = biconvex(&glass, 0.005, 0.0125, 0.003);
    let cam = LensCamera::new(
        lens,
        Length::new(0.048),
        Length::new(36.0e-3),
        Length::new(24.0e-3),
    )
    .expect("camera");

    let mut previous = f64::INFINITY;
    for &x_mm in &[0.0_f64, 4.0, 8.0, 12.0, 16.0] {
        let e = irradiance(&cam, x_mm * 1.0e-3, 0.0, LAMBDA_D);
        assert!(
            e < previous,
            "x = {x_mm} mm: E = {e:e} not below previous {previous:e}"
        );
        previous = e;
    }
}

#[test]
fn central_ray_is_undeviated_on_axis() {
    // The ray through the centre of the back cap and the lens centre stays on the axis, and
    // it leaves toward the object (negative z).
    let glass = load_bk7();
    let lens = biconvex(&glass, 0.005, 0.0125, 0.003);
    let cam = LensCamera::new(
        lens,
        Length::new(0.048),
        Length::new(36.0e-3),
        Length::new(24.0e-3),
    )
    .expect("camera");

    let s = cam
        .sample_ray(
            Length::new(0.0),
            Length::new(0.0),
            Length::new(LAMBDA_D),
            (0.0, 0.25),
        )
        .expect("sample");
    let ray = s.ray.expect("the central ray is not vignetted");
    // The cap sample with u1 = 0 is the vertex, so the ray is on the axis.
    let o = ray.origin.map(|l| l.value());
    assert!(o[0].abs() < 1.0e-12 && o[1].abs() < 1.0e-12, "origin {o:?}");
    let d = ray.direction;
    assert!(
        d[0].abs() < 1.0e-9 && d[1].abs() < 1.0e-9,
        "direction {d:?}"
    );
    assert!(d[2] < 0.0, "ray must point toward the object: {d:?}");
}

#[test]
fn sensor_point_outside_the_sensor_is_rejected() {
    let glass = load_bk7();
    let lens = biconvex(&glass, 0.005, 0.0125, 0.003);
    let cam = LensCamera::new(
        lens,
        Length::new(0.048),
        Length::new(36.0e-3),
        Length::new(24.0e-3),
    )
    .expect("camera");
    let result = cam.sample_ray(
        Length::new(0.019),
        Length::new(0.0),
        Length::new(LAMBDA_D),
        (0.5, 0.5),
    );
    assert!(matches!(
        result,
        Err(echo_observer::lens_camera::LensCameraError::OutsideSensor)
    ));
}

#[test]
fn paraxial_image_distance_matches_thin_lens_equation() {
    // Zero thickness: the lens is thin, so the paraxial image distance must equal the
    // thin-lens equation 1/v = 1/f - 1/s with f from the lensmaker formula (exact in the
    // paraxial limit). The lensmaker formula is evaluated independently here.
    let glass = load_bk7();
    let lens = biconvex(&glass, 0.0, 0.0125, 0.0125);
    let n = glass
        .refractive_index(Length::new(LAMBDA_D))
        .expect("d-line in range");
    let f = thin_focal_length(n);
    let lambda = Length::new(LAMBDA_D);

    for &s in &[0.5_f64, 2.0, 10.0] {
        let v_expected = 1.0 / (1.0 / f - 1.0 / s);
        let v = paraxial_image_distance(&lens, lambda, Length::new(s))
            .expect("image distance")
            .value();
        assert!(
            ((v - v_expected) / v_expected).abs() < 1.0e-9,
            "s = {s}: v = {v}, thin lens = {v_expected}"
        );
    }
    // Infinity gives the focal length.
    let v_inf = paraxial_image_distance(&lens, lambda, Length::new(f64::INFINITY))
        .expect("image distance")
        .value();
    assert!(((v_inf - f) / f).abs() < 1.0e-9, "v_inf = {v_inf}, f = {f}");
}

/// RMS radius (metres) of the spot formed on the plane `z = z_sensor` by a point source on
/// the axis at object distance `s`. Rays go from the point through the first surface's
/// aperture and are traced forward with `Lens::trace`.
fn spot_rms(lens: &Lens, s: f64, z_sensor: f64, lambda: f64) -> f64 {
    let indices = lens
        .refractive_indices(Length::new(lambda))
        .expect("indices");
    let a = lens.surfaces()[0].semi_aperture.value();
    let origin = [Length::new(0.0), Length::new(0.0), Length::new(-s)];
    let mut hits = Vec::new();
    for (u, v) in grid(64, 64) {
        // Aperture point on the front plane: radius a √u, angle 2π v.
        let rho = a * u.sqrt();
        let phi = core::f64::consts::TAU * v;
        let target = [rho * phi.cos(), rho * phi.sin(), 0.0];
        let d = [target[0], target[1], target[2] + s];
        let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let ray = echo_observer::lens::Ray {
            origin,
            direction: [d[0] / norm, d[1] / norm, d[2] / norm],
        };
        if let TraceOutcome::Transmitted(out) = lens.trace(&ray, &indices) {
            let o = out.origin.map(|l| l.value());
            let dz = out.direction[2];
            let t = (z_sensor - o[2]) / dz;
            hits.push((o[0] + t * out.direction[0], o[1] + t * out.direction[1]));
        }
    }
    let n = hits.len() as f64;
    let cx = hits.iter().map(|h| h.0).sum::<f64>() / n;
    let cy = hits.iter().map(|h| h.1).sum::<f64>() / n;
    let ms = hits
        .iter()
        .map(|h| (h.0 - cx).powi(2) + (h.1 - cy).powi(2))
        .sum::<f64>()
        / n;
    ms.sqrt()
}

#[test]
fn focused_spot_is_smaller_than_defocused_and_near_paraxial_image() {
    // A thick lens with f/8 apertures. A zero-thickness biconvex is not a valid solid for
    // rim rays, because the front sag exceeds the back vertex.
    let glass = load_bk7();
    let lens = biconvex(&glass, 0.005, 0.003, 0.003);
    let lambda = LAMBDA_D;
    let s = 0.5;
    let cam = LensCamera::focused(
        lens.clone(),
        Length::new(lambda),
        Length::new(s),
        Length::new(36.0e-3),
        Length::new(24.0e-3),
    )
    .expect("focused camera");
    // Sensor plane in the forward frame: last vertex plus the sensor distance.
    let z_last = lens.surfaces()[0].thickness.value();
    let d_focus = z_last + cam.sensor_distance().value();

    let rms_focus = spot_rms(&lens, s, d_focus, lambda);
    let rms_plus = spot_rms(&lens, s, d_focus + 0.5e-3, lambda);
    let rms_minus = spot_rms(&lens, s, d_focus - 0.5e-3, lambda);
    assert!(
        rms_focus < rms_plus && rms_focus < rms_minus,
        "rms focus {rms_focus:e}, +0.5 mm {rms_plus:e}, -0.5 mm {rms_minus:e}"
    );

    // The best focus (minimum RMS over ±2 mm) lies near the paraxial image.
    let mut best = (f64::INFINITY, 0.0_f64);
    let steps = 200;
    for k in 0..=steps {
        let z = d_focus - 2.0e-3 + 4.0e-3 * k as f64 / steps as f64;
        let r = spot_rms(&lens, s, z, lambda);
        if r < best.0 {
            best = (r, z);
        }
    }
    assert!(
        (best.1 - d_focus).abs() < 0.5e-3,
        "best focus {:e} vs paraxial {d_focus:e}",
        best.1
    );
}
