//! Direction-dependent environment and the Sun's spectral transmittance (T-0080).
//!
//! Reference values are closed forms that do not use the code under test:
//! - Lambertian irradiance under a sky that is 1 above the horizon and 0 below, for a plane
//!   with normal `n`: `E = π (1 + n_z) / 2` (the isotropic sky view factor), so `L_out = (1 + n_z)/2`
//!   for albedo 1.
//! - Sky `L = θ` (zenith angle) and an upward plane: `E = ∫ θ cos θ dω = π²/4`, `L_out = π/4`.
//! - Polarized mirror: the field of a fully polarized sky (Stokes `(I, Q, U, 0)` in the
//!   meridian frame) is propagated in 3D, with the Fresnel amplitudes of a conductor and the
//!   S3 convention of ADR-0005. No frames or Mueller matrices on the reference side.
//! - Sun transmittance `t`: every strategy (NEE, BSDF escape, both) scales by exactly `t`.
//!
//! Terms: PH-08-024, PH-08-106, PH-08-087

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::path::Path;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledWavelengths, Spectrum};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Plane, Ray, Shape, Sphere};
use echo_light::integrator::light::{CameraConnector, LightConfig, Sensor, trace_light_sample};
use echo_light::integrator::polarized::trace_path_polarized;
use echo_light::integrator::{
    EnvironmentMap, Material, PathConfig, Portal, Primitive, Scene, SpectralSurface, SunDisk,
    SunSampling, trace_path,
};
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;
use echo_optmat::fresnel::{ComplexIor, amplitudes};

const SEED: u64 = 0x0080_0001;
/// Samples per estimate. The standard error is reported with every check.
const COUNT: u32 = 200_000;
/// Acceptance in standard errors.
const SIGMA: f64 = 5.0;

type C = (f64, f64);

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn nm(x: f64) -> Length {
    Length::new(x * 1e-9)
}

/// Spectrally flat spectrum over the sampled range.
fn flat(value: f64) -> Spectrum {
    Spectrum::new(&[(nm(360.0), value), (nm(830.0), value)]).expect("flat spectrum")
}

fn lambda_nodes() -> Vec<Length> {
    vec![nm(360.0), nm(830.0)]
}

/// Map on the elevation grid `elevations` and the azimuth grid `azimuths` (radians), with
/// `f(elevation, azimuth) = [I, Q, U]`, the same at both wavelength nodes. Zenith `ẑ`, azimuth
/// reference `x̂`.
fn sky(elevations: &[f64], azimuths: &[f64], f: impl Fn(f64, f64) -> [f64; 3]) -> EnvironmentMap {
    sky_by_index(elevations, azimuths, |ie, ia| {
        f(elevations[ie], azimuths[ia])
    })
}

/// As [`sky`], with the value given by the node indices (needed for repeated nodes).
fn sky_by_index(
    elevations: &[f64],
    azimuths: &[f64],
    f: impl Fn(usize, usize) -> [f64; 3],
) -> EnvironmentMap {
    let mut values = Vec::new();
    for _ in 0..2 {
        for ie in 0..elevations.len() {
            for ia in 0..azimuths.len() {
                let [i, q, u] = f(ie, ia);
                let s = |x: f64| SpectralRadiance::new(x);
                values.push([s(i), s(q), s(u)]);
            }
        }
    }
    EnvironmentMap::new(
        v(0.0, 0.0, 1.0),
        v(1.0, 0.0, 0.0),
        &lambda_nodes(),
        elevations,
        azimuths,
        &values,
    )
}

/// Uniform grid of `n` elevation nodes from −π/2 to π/2 (inclusive) and `m` azimuth nodes.
fn grid(n: usize, m: usize) -> (Vec<f64>, Vec<f64>) {
    let e = (0..n)
        .map(|k| -FRAC_PI_2 + PI * k as f64 / (n - 1) as f64)
        .collect();
    let a = (0..m).map(|k| TAU * k as f64 / m as f64).collect();
    (e, a)
}

/// Sky that is 1 above the horizon and 0 below. The repeated node at the horizon gives the jump.
fn hemisphere_sky() -> EnvironmentMap {
    let elevations = [-FRAC_PI_2, 0.0, 0.0, FRAC_PI_2];
    // Nodes 0 and 1 are the lower side of the horizon (0), nodes 2 and 3 the upper side (1).
    sky_by_index(&elevations, &[0.0], |ie, _| {
        [if ie >= 2 { 1.0 } else { 0.0 }, 0.0, 0.0]
    })
}

fn plate_scene(normal: Vec3<f64>, map: EnvironmentMap, portal: Option<Portal>) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.set_environment_map(map);
    if let Some(p) = portal {
        scene.add_portal(p);
    }
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), normal)),
        Material::lambertian(flat(1.0)),
    ));
    scene
}

/// Mean and standard error of the path estimate of the radiance seen from `origin` along `dir`.
fn estimate(scene: &Scene, origin: Vec3<f64>, dir: Vec3<f64>, config: &PathConfig) -> (f64, f64) {
    let rng = Rng::new(SEED, 6);
    let ray = Ray::new(origin, dir);
    let mut values = Vec::with_capacity(COUNT as usize);
    for i in 0..COUNT {
        let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(i, 0, 0));
        let l = trace_path(scene, ray, &waves, &rng, i, 0, config);
        values.push(l.iter().map(|x| x.value()).sum::<f64>() / 4.0);
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn assert_five_sigma(mean: f64, err: f64, expected: f64, what: &str) {
    eprintln!(
        "REPORT {what}: mean {mean:.6}, expected {expected:.6}, standard error {err:.3e}, \
         |diff| = {:.2} SE, SE/expected = {:.2e}",
        (mean - expected).abs() / err.max(f64::MIN_POSITIVE),
        err / expected.abs().max(f64::MIN_POSITIVE)
    );
    let tol = SIGMA * err + 1e-12;
    assert!(
        (mean - expected).abs() <= tol,
        "{what}: {mean} vs {expected} ({:.2} sigma, standard error {err:.3e}, relative {:.2e})",
        (mean - expected).abs() / err.max(f64::MIN_POSITIVE),
        err / expected.abs().max(f64::MIN_POSITIVE)
    );
}

// ---------------------------------------------------------------------------------------------
// Table semantics.
// ---------------------------------------------------------------------------------------------

/// A uniform table reproduces the uniform environment for every direction, including a grid
/// with a repeated horizon node and non-uniform spacing. The blend of equal values differs from
/// the exact value only by rounding.
#[test]
fn uniform_table_is_the_uniform_environment() {
    let elevations = [-FRAC_PI_2, -0.7, 0.0, 0.0, 0.3, FRAC_PI_2];
    let azimuths = [0.2, 1.5, 4.0, 6.0];
    let map = sky(&elevations, &azimuths, |_, _| [1.0, 0.0, 0.0]);
    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    scene.set_environment_map(map.clone());
    let config = PathConfig::default();
    let rng = Rng::new(SEED, 6);
    let waves = SampledWavelengths::<4>::sample_hero(0.37);
    for &theta in &[0.3_f64, 1.0, 1.5, 2.0, 2.9] {
        for &phi in &[0.1_f64, 1.7, 3.0, 4.4, 5.9] {
            let d = v(
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            );
            let ray = Ray::new(v(0.0, 0.0, 0.0), d);
            let out = trace_path(&scene, ray, &waves, &rng, 0, 0, &config);
            for l in out {
                assert!(
                    (l.value() - 1.0).abs() <= 1e-12,
                    "uniform table at {d:?}: {}",
                    l.value()
                );
            }
        }
    }
}

/// The spectral axis is linear: the value at an intermediate wavelength is the linear blend of
/// the two nodes.
#[test]
fn wavelength_axis_is_linear() {
    // I = 1 at 360 nm and I = 3 at 830 nm, one direction node.
    let values = [
        [
            SpectralRadiance::new(1.0),
            SpectralRadiance::new(0.0),
            SpectralRadiance::new(0.0),
        ],
        [
            SpectralRadiance::new(3.0),
            SpectralRadiance::new(0.0),
            SpectralRadiance::new(0.0),
        ],
    ];
    let map = EnvironmentMap::new(
        v(0.0, 0.0, 1.0),
        v(1.0, 0.0, 0.0),
        &lambda_nodes(),
        &[0.0],
        &[0.0],
        &values,
    );
    let t = (600.0 - 360.0) / (830.0 - 360.0);
    let got = map.radiance(nm(600.0), v(1.0, 0.0, 0.0)).value();
    assert!(
        (got - (1.0 + 2.0 * t)).abs() <= 1e-12,
        "{got} vs {}",
        1.0 + 2.0 * t
    );
}

// ---------------------------------------------------------------------------------------------
// Directional sky under a Lambertian plane (closed forms).
// ---------------------------------------------------------------------------------------------

/// Lambertian plates (albedo 1) with normal at polar angle `β` under the hemispherical sky: the
/// radiance is `(1 + cos β)/2`. β = 0 is always lit, so its variance is zero and only the
/// rounding tolerance applies.
#[test]
fn half_sky_irradiance_of_tilted_plates_matches_the_sky_view_factor() {
    let config = PathConfig::default();
    for beta_deg in [0.0_f64, 60.0, 90.0, 120.0] {
        let beta = beta_deg.to_radians();
        let n = v(beta.sin(), 0.0, beta.cos());
        let scene = plate_scene(n, hemisphere_sky(), None);
        let (mean, err) = estimate(&scene, n, -n, &config);
        let expected = 0.5 * (1.0 + beta.cos());
        assert_five_sigma(mean, err, expected, &format!("beta = {beta_deg} deg"));
    }
}

/// Zenith-angle sky `L = θ` (linear in elevation, so the table is exact) above an upward plate:
/// `L_out = (1/π) ∫ θ cos θ dω = π/4`.
#[test]
fn zenith_angle_sky_irradiance_matches_the_closed_form() {
    let (elevations, _) = grid(5, 1);
    let map = sky(&elevations, &[0.0], |e, _| [FRAC_PI_2 - e, 0.0, 0.0]);
    let scene = plate_scene(v(0.0, 0.0, 1.0), map, None);
    let (mean, err) = estimate(
        &scene,
        v(0.0, 0.0, 1.0),
        v(0.0, 0.0, -1.0),
        &PathConfig::default(),
    );
    assert_five_sigma(mean, err, PI / 4.0, "zenith-angle sky, upward plate");
}

/// Sky lit on one side only: 1 for azimuths within 90° of `c = 2.0 rad`, at every elevation. A
/// vertical plate facing azimuth `a` sees the lit half space rotated by `a − c`, so its radiance
/// is `(1 + cos(a − c))/2`. The values for `a = c ± 60°`, and for the plates facing `±ŷ`, tell a
/// mirrored or shifted azimuth from the right one.
#[test]
fn sky_lit_on_one_side_follows_the_azimuth_of_the_plate() {
    let c = 2.0_f64;
    let (lo, hi) = (c - FRAC_PI_2, c + FRAC_PI_2);
    let map = sky_by_index(&[-FRAC_PI_2, FRAC_PI_2], &[lo, lo, hi, hi], |_, ia| {
        [if ia == 1 || ia == 2 { 1.0 } else { 0.0 }, 0.0, 0.0]
    });
    let config = PathConfig::default();
    for a in [c, c + 1.0, c - 1.0, c + PI, FRAC_PI_2, 1.5 * PI] {
        let n = v(a.cos(), a.sin(), 0.0);
        let scene = plate_scene(n, map.clone(), None);
        let (mean, err) = estimate(&scene, n, -n, &config);
        let expected = 0.5 * (1.0 + (a - c).cos());
        assert_five_sigma(
            mean,
            err,
            expected,
            &format!("one-sided sky, azimuth {a:.3}"),
        );
    }
}

/// A window above the plate changes how the sky is sampled, not its expectation: both strategies
/// agree with the closed form.
#[test]
fn window_sampling_does_not_change_the_expectation() {
    let n = v((PI / 3.0).sin(), 0.0, (PI / 3.0).cos());
    let window = Portal::new(v(-10.0, -10.0, 1.0), v(20.0, 0.0, 0.0), v(0.0, 20.0, 0.0));
    let expected = 0.5 * (1.0 + (PI / 3.0).cos());
    let mut results = Vec::new();
    for portal_sampling in [true, false] {
        let scene = plate_scene(n, hemisphere_sky(), Some(window));
        let config = PathConfig {
            portal_sampling,
            ..PathConfig::default()
        };
        let (mean, err) = estimate(&scene, n, -n, &config);
        assert_five_sigma(
            mean,
            err,
            expected,
            &format!("window sampling {portal_sampling}"),
        );
        results.push((mean, err));
    }
    let (on, off) = (results[0], results[1]);
    let diff_err = (on.1 * on.1 + off.1 * off.1).sqrt();
    assert!(
        (on.0 - off.0).abs() <= SIGMA * diff_err,
        "window on {:?} vs off {:?}",
        on,
        off
    );
}

// ---------------------------------------------------------------------------------------------
// Interpolation of meridian-relative Stokes components.
// ---------------------------------------------------------------------------------------------

/// Node direction of the grid used in the interpolation test (zenith `ẑ`, reference `x̂`).
fn dir_of(e: f64, a: f64) -> Vec3<f64> {
    v(e.cos() * a.cos(), e.cos() * a.sin(), e.sin())
}

/// Global axis `G` of the fixed polarization: the field is linearly polarized along the
/// projection of `G` perpendicular to the sky direction. The projection vanishes at `±G`, so `G`
/// is on the horizon, far from the zenith where the test samples the meridian rotation, and off
/// the grid nodes.
fn global_axis() -> Vec3<f64> {
    dir_of(0.0, 0.7)
}

/// Physically fixed polarization: the field is linearly polarized along the projection of
/// [`global_axis`] perpendicular to the sky direction. Its angle `ψ` from the meridian gives
/// `(Q, U) = (cos 2ψ, sin 2ψ)` in the meridian frame, so the table stores values that vary with
/// the direction. Returns `ψ` for the unit direction `d`.
fn psi_fixed(d: Vec3<f64>) -> f64 {
    let m = meridian_here(d);
    let g = global_axis();
    let p = (g - d * g.dot(d)).normalized();
    // Angle from the meridian to p about the propagation −d: atan2((m × p)·(−d), m·p).
    (m.cross(p).dot(-d)).atan2(m.dot(p))
}

/// The meridian-frame Stokes of the fixed polarization at `d`: `(1, cos 2ψ, sin 2ψ)`.
fn fixed_truth(d: Vec3<f64>) -> [f64; 3] {
    let psi = psi_fixed(d);
    [1.0, (2.0 * psi).cos(), (2.0 * psi).sin()]
}

/// The table is exact at the nodes. Between them the blend of the rotated corners is second
/// order in the grid spacing, so halving the spacing divides the error by about four. The naive
/// blend of the raw meridian-frame values (no rotation) is shown for comparison: near the zenith
/// it is off by an order one, because the corners are on different meridians.
#[test]
fn rotated_blend_error_is_second_order_and_the_naive_blend_is_not() {
    let mut worst_rot = Vec::new();
    let mut worst_naive = Vec::new();
    for &n_nodes in &[13_usize, 25] {
        let m_nodes = 2 * (n_nodes - 1);
        let (elevations, azimuths) = grid(n_nodes, m_nodes);
        let map = sky(&elevations, &azimuths, |e, a| fixed_truth(dir_of(e, a)));
        let h = PI / (n_nodes - 1) as f64;
        let (mut rot_err, mut naive_err) = (0.0_f64, 0.0_f64);
        for k in 0..400 {
            // Off-node directions with elevation in [60°, 89°] (the zenith region) and all azimuths.
            let e = 60.0_f64.to_radians() + 29.0_f64.to_radians() * (k as f64 + 0.37) / 400.0;
            let a = TAU * ((k * 37) % 400) as f64 / 400.0 + 0.01;
            let d = dir_of(e, a);
            let truth = fixed_truth(d);
            let got = map.radiance_stokes(nm(500.0), d).map(|s| s.value());
            assert!(
                got.iter().all(|x| x.is_finite()),
                "non-finite Stokes at {d:?}"
            );
            rot_err = rot_err
                .max((got[1] - truth[1]).abs())
                .max((got[2] - truth[2]).abs());
            // Naive bilinear blend of the raw values on this uniform grid.
            let (fe, fa) = ((e + FRAC_PI_2) / h, a / h);
            let (ie, ia) = (fe.floor() as usize, fa.floor() as usize);
            let (te, ta) = (fe - ie as f64, fa - ia as f64);
            let node = |i: usize, j: usize| {
                let (ee, aa) = (-FRAC_PI_2 + i as f64 * h, j as f64 * h);
                fixed_truth(dir_of(ee, aa))
            };
            let (i1, j1) = ((ie + 1).min(n_nodes - 1), (ia + 1) % m_nodes);
            let mut naive_q = 0.0;
            let mut naive_u = 0.0;
            for (i, wi) in [(ie, 1.0 - te), (i1, te)] {
                for (j, wj) in [(ia, 1.0 - ta), (j1, ta)] {
                    let w = wi * wj;
                    naive_q += w * node(i, j)[1];
                    naive_u += w * node(i, j)[2];
                }
            }
            naive_err = naive_err
                .max((naive_q - truth[1]).abs())
                .max((naive_u - truth[2]).abs());
        }
        worst_rot.push(rot_err);
        worst_naive.push(naive_err);
    }
    eprintln!(
        "interpolation: rotated worst {:.4e} (13 nodes), {:.4e} (25 nodes); naive worst {:.4e}, {:.4e}",
        worst_rot[0], worst_rot[1], worst_naive[0], worst_naive[1]
    );
    let ratio = worst_rot[0] / worst_rot[1];
    assert!(
        (2.5..=6.0).contains(&ratio),
        "rotated blend error ratio {ratio:.2} (errors {worst_rot:?})"
    );
    assert!(
        worst_naive[1] > 10.0 * worst_rot[1],
        "naive blend {:?} should be far worse than rotated {:?}",
        worst_naive,
        worst_rot
    );
}

// ---------------------------------------------------------------------------------------------
// Polarized sky reflected by a conductor mirror: field propagation as the reference.
// ---------------------------------------------------------------------------------------------

fn reflect(k: Vec3<f64>, n: Vec3<f64>) -> Vec3<f64> {
    k - n * (2.0 * k.dot(n))
}

fn cmul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn cconj(a: C) -> C {
    (a.0, -a.1)
}

fn cnorm2(a: C) -> f64 {
    a.0 * a.0 + a.1 * a.1
}

/// Component `w·E` of `E = a u + b v` with complex `a`, `b` and real unit vectors.
fn project(a: C, u: Vec3<f64>, b: C, w_vec: Vec3<f64>, w: Vec3<f64>) -> C {
    let (cu, cv) = (u.dot(w), w_vec.dot(w));
    (a.0 * cu + b.0 * cv, a.1 * cu + b.1 * cv)
}

/// Stokes components from the complex amplitudes of the two basis vectors (ADR-0005 §1).
fn stokes_of(e1: C, e2: C) -> [f64; 4] {
    let c = cmul(e1, cconj(e2));
    [
        cnorm2(e1) + cnorm2(e2),
        cnorm2(e1) - cnorm2(e2),
        2.0 * c.0,
        2.0 * c.1,
    ]
}

/// Meridian at `d` computed here: the zenith projected perpendicular to `d`, with the azimuth
/// reference `x̂` at the zenith (the convention of the map, written out again on this side).
fn meridian_here(d: Vec3<f64>) -> Vec3<f64> {
    let z = v(0.0, 0.0, 1.0);
    let m = z - d * z.dot(d);
    if m.norm() < 1e-9 {
        v(1.0, 0.0, 0.0)
    } else {
        m.normalized()
    }
}

/// A tilted conductor mirror reflects the sky in the node direction `d1` (45° above the horizon,
/// azimuth 60°). The camera ray is the specular partner `d0 = reflect(d1, n)`. The sky is fully
/// polarized with `ψ` relative to the meridian, `(I, Q, U) = (I, I cos 2ψ, I sin 2ψ)`. The
/// plane of incidence is then not the meridian plane, so the frame change from the sky to the
/// incident frame is non-trivial. The tracer output must equal the field propagation.
#[test]
fn polarized_sky_reflected_by_a_conductor_matches_the_field_propagation() {
    let (n_r, n_k) = (0.2, 3.0);
    let (elevations, azimuths) = grid(13, 12); // 15° elevation, 30° azimuth nodes
    let intensity = |e: f64| 1.0 + 0.1 * e.cos();
    let psi = |e: f64, a: f64| 0.3 + 0.4 * e.sin() + 0.25 * a.cos();
    let map = sky(&elevations, &azimuths, |e, a| {
        let i = intensity(e);
        [i, i * (2.0 * psi(e, a)).cos(), i * (2.0 * psi(e, a)).sin()]
    });

    // Tilted mirror (normal 30° from the zenith) and the sky node direction it reflects.
    let (tilt, azimuth_n) = (30.0_f64.to_radians(), 20.0_f64.to_radians());
    let n = v(
        tilt.sin() * azimuth_n.cos(),
        tilt.sin() * azimuth_n.sin(),
        tilt.cos(),
    );
    let (e1, a1) = (45.0_f64.to_radians(), 60.0_f64.to_radians());
    let d1 = dir_of(e1, a1);
    assert!(
        d1.dot(n) > 0.3,
        "the sky node must be on the front side of the mirror"
    );
    let d0 = reflect(d1, n); // camera ray direction, arriving at the mirror
    let theta = d1.dot(n).acos();

    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.set_environment_map(map);
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), n)),
        Material::surface(SpectralSurface::conductor(flat(n_r), flat(n_k), 0.0)),
    ));
    let ray = Ray::new(-d0 * 2.0, d0);
    let reference = v(1.0, 0.0, 0.0);
    let waves = SampledWavelengths::<4>::sample_hero(0.37);
    let rng = Rng::new(SEED, 6);
    let tracer = trace_path_polarized(
        &scene,
        ray,
        &waves,
        &rng,
        0,
        0,
        &PathConfig::default(),
        reference,
    );

    // Field propagation. The sky at d1 has propagation k_in = −d1. The mirror sends it to
    // k_out = −d0.
    let k_in = -d1;
    let k_out = -d0;
    let s = k_in.cross(n).normalized();
    let p_in = k_in.cross(s);
    let p_out = k_out.cross(s);
    // Sky basis at d1: e1 on the meridian, e2 = k̂ × e1. The polarization is ψ in this basis.
    let e1_sky = meridian_here(d1);
    let e2_sky = k_in.cross(e1_sky);
    let (i_sky, psi_sky) = (intensity(elevation(d1)), psi(elevation(d1), azimuth(d1)));
    // Real amplitudes: E = √I (cos ψ e1 + sin ψ e2), so that Stokes = (I, I cos 2ψ, I sin 2ψ, 0).
    let a_sky: C = (i_sky.sqrt() * psi_sky.cos(), 0.0);
    let b_sky: C = (i_sky.sqrt() * psi_sky.sin(), 0.0);
    // Incident components along p_in and s.
    let alpha_in = project(a_sky, e1_sky, b_sky, e2_sky, p_in);
    let beta_in = project(a_sky, e1_sky, b_sky, e2_sky, s);
    let r = amplitudes(ComplexIor::real(1.0), ComplexIor::new(n_r, n_k), theta);
    let rp: C = (r.r_p.re, r.r_p.im);
    let rs: C = (r.r_s.re, r.r_s.im);
    let e_out_p = cmul(rp, alpha_in);
    let e_out_s = cmul(rs, beta_in);
    // Camera basis: reference projected perpendicular to k_out.
    let e1_c = (reference - k_out * reference.dot(k_out)).normalized();
    let e2_c = k_out.cross(e1_c);
    let direct_e1 = project(e_out_p, p_out, e_out_s, s, e1_c);
    let direct_e2 = project(e_out_p, p_out, e_out_s, s, e2_c);
    let expected = stokes_of(direct_e1, direct_e2);

    for (i, out) in tracer.iter().enumerate() {
        for (k, (&got, &want)) in out.s.iter().zip(expected.iter()).enumerate() {
            eprintln!(
                "REPORT mirror λ{i} S{k}: tracer {got:.12}, field {want:.12}, |diff| {:.2e}",
                (got - want).abs()
            );
            assert!(
                (got - want).abs() <= 1e-10,
                "λ{i} S{k}: tracer {got} vs field {want}"
            );
        }
    }
    // The expected S3 is not zero: the sign is tested by the comparison above.
    assert!(
        expected[3].abs() > 1e-3,
        "S3 = {} is too small to test the sign",
        expected[3]
    );
}

fn elevation(d: Vec3<f64>) -> f64 {
    d.z.asin()
}

fn azimuth(d: Vec3<f64>) -> f64 {
    d.y.atan2(d.x).rem_euclid(TAU)
}

// ---------------------------------------------------------------------------------------------
// Sun transmittance.
// ---------------------------------------------------------------------------------------------

fn params() -> &'static echo_params::ParamSet {
    static PARAMS: std::sync::OnceLock<echo_params::ParamSet> = std::sync::OnceLock::new();
    PARAMS.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params");
        echo_params::Registry::load_dir(dir)
            .expect("load params")
            .with_overrides(&echo_params::Overrides::new())
            .expect("default param set")
    })
}

fn sun_at(dir: Vec3<f64>, half_angle: f64, transmittance: Option<f64>) -> SunDisk {
    let constants = PlanckConstants::from_params(params()).expect("constants");
    let model = SunModel::from_params(params()).expect("sun model");
    let sun = SunDisk::new(model, constants, dir, half_angle);
    match transmittance {
        None => sun,
        Some(t) => sun.with_transmittance(flat(t)),
    }
}

/// A Lambertian plate lit only by the Sun (no environment). Every strategy scales exactly by
/// the transmittance: the same random numbers and decisions give the same paths, and only the
/// solar radiance differs.
#[test]
fn sun_transmittance_scales_every_strategy_by_its_value() {
    let sun_dir = v(0.3, 0.2, 0.9).normalized();
    let half_angle = 0.2; // deliberately wide, so the disk is well sampled
    for strategy in [
        SunSampling::NeeOnly,
        SunSampling::BsdfOnly,
        SunSampling::Mis,
    ] {
        let config = PathConfig {
            sun_sampling: strategy,
            ..PathConfig::default()
        };
        let mean_for = |t: Option<f64>| {
            let mut scene = Scene::new(SpectralRadiance::new(0.0));
            scene.set_sun(sun_at(sun_dir, half_angle, t));
            scene.push(Primitive::new(
                Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 0.0, 1.0))),
                Material::lambertian(flat(1.0)),
            ));
            let ray = Ray::new(v(0.0, 0.0, 1.0), v(0.0, 0.0, -1.0));
            let rng = Rng::new(SEED, 6);
            let mut sum = 0.0;
            for i in 0..20_000 {
                let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(i, 0, 0));
                let l = trace_path(&scene, ray, &waves, &rng, i, 0, &config);
                sum += l.iter().map(|x| x.value()).sum::<f64>() / 4.0;
            }
            sum / 20_000.0
        };
        let full = mean_for(None);
        let half = mean_for(Some(0.5));
        assert!(full > 0.0, "{strategy:?}: the Sun must light the plate");
        eprintln!(
            "REPORT sun {strategy:?}: full {full:.6e}, half {half:.6e}, relative error of half - full/2: {:.2e}",
            (half - 0.5 * full).abs() / full
        );
        assert!(
            (half - 0.5 * full).abs() <= 1e-12 * full,
            "{strategy:?}: {half} vs half of {full}"
        );
    }
}

/// The transmittance enters the radiance of the disk, so the light tracer and the sky renderer
/// see the same factor.
#[test]
fn sun_transmittance_scales_the_disk_radiance() {
    let dir = v(0.0, 0.0, 1.0);
    let full = sun_at(dir, 0.05, None);
    let half = sun_at(dir, 0.05, Some(0.5));
    for lambda in [nm(400.0), nm(550.0), nm(700.0)] {
        let a = full.radiance(lambda, dir).value();
        let b = half.radiance(lambda, dir).value();
        assert!(a > 0.0);
        assert!((b - 0.5 * a).abs() <= 1e-12 * a, "{b} vs {}", 0.5 * a);
    }
}

/// Camera that accepts every point, so each light path that reaches the floor deposits.
struct Overhead;

impl CameraConnector for Overhead {
    fn eye(&self, _u: [f64; 2]) -> Vec3<f64> {
        v(4.0, 0.0, 3.0)
    }

    fn sensor(&self, _eye: Vec3<f64>, _point: Vec3<f64>) -> Option<Sensor> {
        Some(Sensor {
            x: 0.5,
            y: 0.5,
            inv_jacobian: 1.0,
        })
    }
}

/// The light tracer (caustic of a glass sphere on a floor) scales by the solar transmittance.
#[test]
fn sun_transmittance_scales_the_light_tracer() {
    let glass = Glass::from_toml_str(
        "name = \"const\"\n[sellmeier]\nB = [1.25, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n",
    )
    .expect("constant glass");
    let total = |t: Option<f64>| {
        let mut scene = Scene::new(SpectralRadiance::new(0.0));
        scene.set_sun(sun_at(v(0.3, 0.2, 0.9).normalized(), 0.01, t));
        scene.push(Primitive::new(
            Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 0.0, 1.0))),
            Material::lambertian(flat(0.5)),
        ));
        scene.push(Primitive::new(
            Shape::Sphere(Sphere::new(v(0.0, 0.0, 1.0), 0.8)),
            Material::surface(SpectralSurface::dielectric(glass.clone(), 0.0).expect("range")),
        ));
        let config = LightConfig {
            center: v(0.0, 0.0, 1.0),
            radius: 1.0,
            max_depth: 32,
        };
        (0..2_000)
            .filter_map(|k| trace_light_sample(&scene, &Overhead, &config, SEED, k))
            .map(|s| s.deposit.iter().sum::<f64>())
            .sum::<f64>()
    };
    let (full, half) = (total(None), total(Some(0.5)));
    assert!(full > 0.0, "no light path reached the camera");
    assert!(
        (half / full - 0.5).abs() < 1e-12,
        "half {half:e}, full {full:e}"
    );
}
