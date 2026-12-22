//! Polarized path tracer and vertex Mueller matrices (T-0052, ADR-0005).
//!
//! Reference values are independent of the code under test:
//! - Fresnel reflectances at the Brewster angle and the closed forms of Born & Wolf §1.5
//!   (`R_s = sin²(θ_i − θ_t)/sin²(θ_i + θ_t)`, `R_p = tan²(θ_i − θ_t)/tan²(θ_i + θ_t)`).
//! - Boundary conditions at normal incidence: tangential E is continuous, and a perfect
//!   conductor cancels it. These fix the sign of r_p and t_p against the p̂ = k̂ × ŝ basis.
//! - Stokes components from complex field amplitudes, with `S3 = 2 Im(E1 E2*)`.
//! - Fresnel rhomb: its phase per reflection from the closed form
//!   `tan(δ/2) = cos θ √(sin²θ − (n₂/n₁)²) / sin²θ`. The field is propagated in 3D with
//!   explicit reflection vectors, without frames or Mueller matrices.
//! - Scalar equality: a path with one vertex has `S0` equal to the scalar tracer's
//!   radiance sample for every sample, because the random numbers and scalar weights are the
//!   same and the first column of a unit-response shape is `1`.
//!
//! Terms: PH-08-033, PH-08-079

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
use std::path::Path;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledWavelengths, Spectrum};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Plane, Ray, Shape, Sphere};
use echo_light::integrator::polarized::trace_path_polarized;
use echo_light::integrator::{
    Material, PathConfig, Primitive, Scene, SpectralSurface, SunDisk, trace_path,
};
use echo_light::polarization::vertex::{
    exitant_frame, frame_change, incident_frame, interface_shape,
};
use echo_light::polarization::{Mueller, Stokes, frame_rotation};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;
use echo_optmat::fresnel::{ComplexIor, amplitudes};

const SEED: u64 = 0x5EED_0052;
const N_WAVES: usize = 4;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn assert_close(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{what}: {a} vs {b} (|diff| = {:e}, tol {tol:e})",
        (a - b).abs()
    );
}

/// Complex number as `(re, im)`.
type C = (f64, f64);

fn cmul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn cconj(a: C) -> C {
    (a.0, -a.1)
}

fn cnorm2(a: C) -> f64 {
    a.0 * a.0 + a.1 * a.1
}

fn c_of(z: echo_optmat::fresnel::Complex) -> C {
    (z.re, z.im)
}

/// Stokes components from complex amplitudes of the two basis vectors: the definitions
/// `S0 = |E1|²+|E2|²`, `S1 = |E1|²−|E2|²`, `S2 = 2Re(E1E2*)`, `S3 = 2Im(E1E2*)`.
fn stokes_of(e1: C, e2: C) -> [f64; 4] {
    let c = cmul(e1, cconj(e2));
    [
        cnorm2(e1) + cnorm2(e2),
        cnorm2(e1) - cnorm2(e2),
        2.0 * c.0,
        2.0 * c.1,
    ]
}

fn reflect(k: Vec3<f64>, n: Vec3<f64>) -> Vec3<f64> {
    k - n * (2.0 * k.dot(n))
}

/// Closed-form Fresnel reflectances from air (`n1 = 1`) to a dielectric of index `n`.
fn closed_form_reflectances(n: f64, theta: f64) -> (f64, f64) {
    let sin_t = theta.sin() / n;
    let theta_t = sin_t.asin();
    let rs = (theta - theta_t).sin().powi(2) / (theta + theta_t).sin().powi(2);
    let rp = (theta - theta_t).tan().powi(2) / (theta + theta_t).tan().powi(2);
    (rs, rp)
}

// ---------------------------------------------------------------------------------------------
// Vertex level: boundary conditions, Jones → Mueller, Brewster, rhomb, mirrors.
// ---------------------------------------------------------------------------------------------

#[test]
fn normal_incidence_boundary_conditions_fix_the_sign_convention() {
    // Incident along −ẑ, ŝ = x̂, so p̂_in = k̂_in × ŝ = −ŷ and p̂_out = k̂_out × ŝ = +ŷ.
    let s_hat = v(1.0, 0.0, 0.0);
    let k_in = v(0.0, 0.0, -1.0);
    let k_out = v(0.0, 0.0, 1.0);
    let p_in = k_in.cross(s_hat);
    let p_out = k_out.cross(s_hat);

    // Perfect conductor: the total tangential field vanishes, E_in + E_r = 0.
    let metal = amplitudes(ComplexIor::real(1.0), ComplexIor::new(1e4, 1e4), 0.0);
    let e_sum_p = p_in + p_out * c_of(metal.r_p).0;
    let e_sum_s = s_hat + s_hat * c_of(metal.r_s).0;
    assert!(
        e_sum_p.norm() < 1e-3,
        "p: tangential E not cancelled ({})",
        e_sum_p.norm()
    );
    assert!(
        e_sum_s.norm() < 1e-3,
        "s: tangential E not cancelled ({})",
        e_sum_s.norm()
    );

    // Glass n = 1.5: continuity of the tangential field across the interface,
    // E_in + E_r = E_t with E_t along k̂_t × ŝ = p̂_in (k̂_t = −ẑ).
    let glass = amplitudes(ComplexIor::real(1.0), ComplexIor::real(1.5), 0.0);
    let p_t = k_in.cross(s_hat); // k̂_t = k̂_in = −ẑ
    let rp = c_of(glass.r_p).0;
    let tp = c_of(glass.t_p).0;
    let lhs_p = p_in + p_out * rp;
    assert!((lhs_p - p_t * tp).norm() < 1e-12, "p: E_in + E_r ≠ E_t");
    let lhs_s = s_hat + s_hat * c_of(glass.r_s).0;
    assert!(
        (lhs_s - s_hat * c_of(glass.t_s).0).norm() < 1e-12,
        "s: E_in + E_r ≠ E_t"
    );
}

#[test]
fn jones_mueller_matches_direct_complex_field_for_all_interfaces() {
    // (n_incident, n_second, θ_i, transmitted) for conductor, dielectric reflection,
    // total internal reflection and transmission.
    let cases = [
        (
            ComplexIor::real(1.0),
            ComplexIor::new(0.2, 3.0),
            60f64.to_radians(),
            false,
        ),
        (
            ComplexIor::real(1.0),
            ComplexIor::real(1.5),
            30f64.to_radians(),
            false,
        ),
        (
            ComplexIor::real(1.5),
            ComplexIor::real(1.0),
            60f64.to_radians(),
            false,
        ),
        (
            ComplexIor::real(1.0),
            ComplexIor::real(1.5),
            30f64.to_radians(),
            true,
        ),
        (
            ComplexIor::real(1.5),
            ComplexIor::real(1.0),
            30f64.to_radians(),
            true,
        ),
    ];
    // Arbitrary polarized input in the (p, s) basis.
    let a: C = (0.6, 0.2);
    let b: C = (-0.3, 0.5);
    let s_in = stokes_of(a, b);

    for (n1, n2, theta, transmitted) in cases {
        let amp = amplitudes(n1, n2, theta);
        let (p, s) = if transmitted {
            (c_of(amp.t_p), c_of(amp.t_s))
        } else {
            (c_of(amp.r_p), c_of(amp.r_s))
        };
        // Direct: the amplitudes multiply the components, then the Stokes definitions apply.
        let direct = stokes_of(cmul(p, a), cmul(s, b));
        // Mueller shape is normalized to unit unpolarized response: scale back by its average.
        let avg = 0.5 * (cnorm2(p) + cnorm2(s));
        let shape = interface_shape(n1, n2, theta.cos(), transmitted);
        let mueller = shape.apply_components(&s_in);
        for k in 0..4 {
            assert_close(
                mueller[k] * avg,
                direct[k],
                1e-12,
                &format!(
                    "S{k} (θ={:.1}°, transmitted={transmitted})",
                    theta.to_degrees()
                ),
            );
        }
    }
}

#[test]
fn brewster_reflection_is_pure_s_and_dop_matches_fresnel() {
    let n: f64 = 1.5;
    let brewster = n.atan();
    // At Brewster the p reflectance vanishes, so the reflected unpolarized light is linear
    // along ŝ, which is the e₂ = −ŝ axis: S1 = −S0, S2 = S3 = 0.
    let shape = interface_shape(
        ComplexIor::real(1.0),
        ComplexIor::real(n),
        brewster.cos(),
        false,
    );
    let out = shape.apply_components(&[1.0, 0.0, 0.0, 0.0]);
    assert_close(out[0], 1.0, 1e-12, "S0 normalized");
    assert_close(out[1], -1.0, 1e-9, "S1 at Brewster (polarized along ŝ)");
    assert_close(out[2], 0.0, 1e-9, "S2 at Brewster");
    assert_close(out[3], 0.0, 1e-12, "S3 at Brewster");

    // DOP of the reflected unpolarized light around Brewster, against the closed form.
    for theta in [brewster - 0.2, brewster + 0.2, 0.9] {
        let (rs, rp) = closed_form_reflectances(n, theta);
        let expected = (rp - rs).abs() / (rp + rs);
        let shape = interface_shape(
            ComplexIor::real(1.0),
            ComplexIor::real(n),
            theta.cos(),
            false,
        );
        let out = shape.apply_components(&[1.0, 0.0, 0.0, 0.0]);
        let dop = (out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).sqrt() / out[0];
        assert_close(dop, expected, 1e-9, &format!("DOP at θ = {theta:.4}"));
    }
}

/// Reflection vector and frames of a two-vertex chain in the (p̂, ŝ) basis, all from 3D
/// vectors. `k_in` is the propagation direction before the vertex, `k_out` after it. The
/// normal of the plane of incidence is `ŝ = k_in × k_out` (normalized).
fn plane_normal(k_in: Vec3<f64>, k_out: Vec3<f64>) -> Vec3<f64> {
    k_in.cross(k_out).normalized()
}

/// Fresnel rhomb (two total internal reflections inside glass n = 1.5) rotates the phase by
/// `2δ`. With δ = π/4 per reflection, 45° linear light becomes circular. The 3D field
/// calculation and the vertex Mueller chain must agree, including the sign of S3.
#[test]
fn fresnel_rhomb_makes_circular_light_and_chain_matches_direct_field() {
    let n = 1.5;
    let nu = 1.0 / n; // n₂/n₁ for glass → air
    // δ(θ) from the closed form of the total-reflection phase.
    let delta = |theta: f64| -> f64 {
        let s2 = theta.sin().powi(2);
        let t = theta.cos() * (s2 - nu * nu).max(0.0).sqrt() / s2;
        2.0 * t.atan()
    };
    // Maximize δ by ternary search on the total-reflection range, then bisect the rising side.
    let theta_c = nu.asin();
    let (mut lo, mut hi) = (theta_c + 1e-9, FRAC_PI_2 - 1e-9);
    for _ in 0..200 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if delta(m1) < delta(m2) {
            lo = m1;
        } else {
            hi = m2;
        }
    }
    let peak = 0.5 * (lo + hi);
    let (mut lo, mut hi) = (theta_c + 1e-9, peak);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if delta(mid) < FRAC_PI_4 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let theta = 0.5 * (lo + hi);
    assert_close(
        delta(theta),
        FRAC_PI_4,
        1e-12,
        "closed-form δ per reflection",
    );

    // Cross-check the closed form against the library's amplitudes: arg(r_p) − arg(r_s).
    let amp = amplitudes(ComplexIor::real(n), ComplexIor::real(1.0), theta);
    let phase = c_of(amp.r_p).1.atan2(c_of(amp.r_p).0) - c_of(amp.r_s).1.atan2(c_of(amp.r_s).0);
    assert_close(phase.abs(), FRAC_PI_4, 1e-9, "library δ per reflection");

    // Geometry: k₀ downwards at θ from the normal ẑ, reflection at the bottom face (normal ẑ),
    // then at a second face whose normal makes θ with −k₁. Both planes of incidence are xz.
    let k0 = v(theta.sin(), 0.0, -theta.cos());
    let n1 = v(0.0, 0.0, 1.0);
    let k1 = reflect(k0, n1);
    let n2 = v(-(2.0 * theta).sin(), 0.0, -(2.0 * theta).cos());
    assert_close(
        (-k1).dot(n2),
        theta.cos(),
        1e-12,
        "second angle of incidence",
    );
    let k2 = reflect(k1, n2);

    // Direct field: E = α p̂ + β ŝ. A reflection maps (α, β) → (r_p α, r_s β) in the
    // reflected p̂ and the common ŝ. The output Stokes use (p̂_out, −ŝ).
    let s_hat = plane_normal(k0, k1);
    assert!(
        (plane_normal(k1, k2) - s_hat).norm() < 1e-12
            || (plane_normal(k1, k2) + s_hat).norm() < 1e-12
    );
    let r_a = c_of(amp.r_p);
    let r_b = c_of(amp.r_s);
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let (alpha0, beta0): (C, C) = ((inv_sqrt2, 0.0), (inv_sqrt2, 0.0));
    let (alpha1, beta1) = (cmul(r_a, alpha0), cmul(r_b, beta0));
    let (alpha2, beta2) = (cmul(r_a, alpha1), cmul(r_b, beta1));
    // Output basis for k2: e₁ = k̂₂ × ŝ, e₂ = −ŝ. The ŝ of k₁ → k₂ equals ±s_hat, so the
    // e₂ axis is −ŝ_out with the sign taken from the frame built below.
    let s_out = plane_normal(k1, k2);
    let sign = if (s_out + s_hat).norm() < 1e-9 {
        -1.0
    } else {
        1.0
    };
    let direct = stokes_of(alpha2, (-sign * beta2.0, -sign * beta2.1));

    // Vertex chain: incident frame of vertex 1 (propagation k₀), vertex 1 and 2 shapes,
    // frame change between them, output frame of vertex 2 (propagation k₂).
    let wo1 = k1;
    let wi1 = -k0;
    let wo2 = k2;
    let wi2 = -k1;
    let exi1 = exitant_frame(wo1, wi1);
    let inc2 = incident_frame(wo2, wi2);
    let m1 = Mueller::jones_diagonal(r_a, r_b);
    let m2 = Mueller::jones_diagonal(r_a, r_b);
    let change = frame_change(&exi1, &inc2);
    // Input in the incident frame of vertex 1: e₁ = k̂₀ × ŝ (E1 = α₀), e₂ = −ŝ (E2 = −β₀).
    let input_components = stokes_of((inv_sqrt2, 0.0), (-inv_sqrt2, 0.0));
    let chain = m2
        .matmul(&change)
        .matmul(&m1)
        .apply_components(&input_components);

    for k in 0..4 {
        assert_close(chain[k], direct[k], 1e-9, &format!("chain vs direct S{k}"));
    }
    // Circular: |S3| = S0, S1 = S2 = 0. The sign is the one of the direct field calculation.
    assert_close(direct[1], 0.0, 1e-9, "rhomb S1");
    assert_close(direct[2], 0.0, 1e-9, "rhomb S2");
    assert_close(direct[3].abs(), direct[0], 1e-9, "rhomb circular");
}

/// Two dielectric mirrors (air → glass n = 1.5, θ = 50°). Unpolarized input has reflectance
/// `½(R_s R_p + R_p R_s) = R_s R_p` when the planes of incidence are perpendicular, and
/// `½(R_s² + R_p²)` when they are parallel. The scalar product `((R_s+R_p)/2)²` differs.
#[test]
fn crossed_and_parallel_mirrors_give_the_polarized_reflectance() {
    let n = 1.5;
    let theta = 50f64.to_radians();
    let (rs, rp) = closed_form_reflectances(n, theta);
    let amp = amplitudes(ComplexIor::real(1.0), ComplexIor::real(n), theta);

    let k0 = v(theta.sin(), 0.0, -theta.cos());
    let n1 = v(0.0, 0.0, 1.0);
    let k1 = reflect(k0, n1);

    // Second mirror: its normal makes θ with −k₁. Perpendicular: the plane spanned by k₁ and ŷ.
    // Parallel: the plane spanned by k₁ and x̂ (the first plane, xz).
    let perp_n2 = (-k1 * theta.cos() + v(0.0, 1.0, 0.0) * theta.sin()).normalized();
    let q = v(theta.cos(), 0.0, -theta.sin());
    let par_n2 = (-k1 * theta.cos() + q * theta.sin()).normalized();

    for (label, n2, expected) in [
        ("perpendicular", perp_n2, rs * rp),
        ("parallel", par_n2, 0.5 * (rs * rs + rp * rp)),
    ] {
        let k2 = reflect(k1, n2);
        let (wo1, wi1) = (k1, -k0);
        let (wo2, wi2) = (k2, -k1);
        let m1 = Mueller::jones_diagonal(c_of(amp.r_p), c_of(amp.r_s));
        let m2 = Mueller::jones_diagonal(c_of(amp.r_p), c_of(amp.r_s));
        let change = frame_change(&exitant_frame(wo1, wi1), &incident_frame(wo2, wi2));
        let out = m2
            .matmul(&change)
            .matmul(&m1)
            .apply_components(&[1.0, 0.0, 0.0, 0.0]);
        assert_close(
            out[0],
            expected,
            1e-12,
            &format!("{label} mirrors reflectance"),
        );
        // The scalar product of the averages is a different number.
        let scalar_product = (0.5 * (rs + rp)).powi(2);
        assert!(
            (expected - scalar_product).abs() > 1e-4,
            "{label}: must differ from scalar product"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Path level.
// ---------------------------------------------------------------------------------------------

fn spectrum(points: &[(f64, f64)]) -> Spectrum {
    let pts: Vec<(Length, f64)> = points
        .iter()
        .map(|&(nm, val)| (Length::new(nm * 1e-9), val))
        .collect();
    Spectrum::new(&pts).unwrap()
}

fn flat(value: f64) -> Spectrum {
    spectrum(&[(360.0, value), (830.0, value)])
}

fn coloured() -> Spectrum {
    spectrum(&[
        (360.0, 0.3),
        (500.0, 0.4),
        (600.0, 0.6),
        (700.0, 0.7),
        (830.0, 0.5),
    ])
}

fn nbk7() -> Glass {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/glass/N-BK7.toml");
    Glass::load(&path).expect("N-BK7 data file")
}

fn env_radiance() -> SpectralRadiance {
    SpectralRadiance::from_w_per_sr_m2_nm(1.0)
}

fn plane_scene(surface: SpectralSurface) -> Scene {
    let mut scene = Scene::new(env_radiance());
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 0.0, 1.0))),
        Material::surface(surface),
    ));
    scene
}

fn sphere_scene(surface: SpectralSurface) -> Scene {
    let mut scene = Scene::new(env_radiance());
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::surface(surface),
    ));
    scene
}

fn down_ray() -> Ray {
    Ray::new(v(0.0, 0.0, 5.0), v(0.0, 0.0, -1.0))
}

/// Component `w·E` of `E = a u + b v` (complex `a`, `b`, real unit vectors `u`, `v`).
fn project(a: C, u: Vec3<f64>, b: C, v_: Vec3<f64>, w: Vec3<f64>) -> C {
    let (cu, cv) = (u.dot(w), v_.dot(w));
    (a.0 * cu + b.0 * cv, a.1 * cu + b.1 * cv)
}

/// Two smooth conductor mirrors (path: camera → mirror A → mirror B → environment). No
/// branching, so the tracer's output is deterministic. It must equal the direct 3D field
/// propagation: the amplitudes multiply the p̂ and ŝ components at each reflection, and the
/// unpolarized input is the average of two orthogonal field inputs. No frames or Mueller
/// matrices are used on the reference side. Checks the frame chain of the tracer, including
/// the order of the matrices and the camera frame.
#[test]
fn two_mirror_path_matches_direct_field_propagation() {
    let theta: f64 = 0.9;
    let n_conductor = ComplexIor::new(0.2, 3.0);
    let flat = |value: f64| spectrum(&[(360.0, value), (830.0, value)]);

    let d0 = v(theta.sin(), 0.0, -theta.cos()); // camera ray direction
    let n_a = v(0.0, 0.0, 1.0);
    let d1 = reflect(d0, n_a);
    // Perpendicular planes of incidence. The ray after mirror B climbs away from mirror A, so
    // the path has exactly two vertices. (For parallel planes the outgoing ray would hit mirror
    // A again; the vertex-level test covers that case.)
    {
        let label = "perpendicular";
        // Mirror B through q = 2 d1 with its normal at angle θ from −d1, facing the ray.
        let q = d1 * 2.0;
        let n_b = (-d1 * theta.cos() + v(0.0, 1.0, 0.0) * theta.sin()).normalized();
        let mut scene = Scene::new(env_radiance());
        scene.push(Primitive::new(
            Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), n_a)),
            Material::surface(SpectralSurface::conductor(flat(0.2), flat(3.0), 0.0)),
        ));
        scene.push(Primitive::new(
            Shape::Plane(Plane::new(q, n_b)),
            Material::surface(SpectralSurface::conductor(flat(0.2), flat(3.0), 0.0)),
        ));
        let origin = -d0 * 2.0;
        let ray = Ray::new(origin, d0);
        let reference = v(1.0, 0.0, 0.0);
        let config = PathConfig::default();
        let rng = Rng::new(SEED, 6);
        let waves = SampledWavelengths::<4>::sample_hero(0.37);
        let tracer = trace_path_polarized(&scene, ray, &waves, &rng, 0, 0, &config, reference);

        // Direct field propagation.
        let r = amplitudes(ComplexIor::real(1.0), n_conductor, theta);
        let (rp, rs) = (c_of(r.r_p), c_of(r.r_s));
        let d2 = reflect(d1, n_b);
        // Light: env → B (propagation −d2) → A (propagation −d1) → camera (propagation −d0).
        let k_in_b = -d2;
        let k_out_b = -d1;
        let k_out_a = -d0;
        let s_b = k_in_b.cross(k_out_b).normalized();
        let s_a = k_out_b.cross(k_out_a).normalized();
        let p_out_b = k_out_b.cross(s_b);
        let p_in_a = k_out_b.cross(s_a);
        let p_out_a = k_out_a.cross(s_a);
        // Camera basis: e₁ = reference ⟂ k̂_out, e₂ = k̂_out × e₁.
        let e1 = (reference - k_out_a * reference.dot(k_out_a)).normalized();
        let e2 = k_out_a.cross(e1);

        let mut direct = [0.0f64; 4];
        for (ia, ib) in [((1.0, 0.0), (0.0, 0.0)), ((0.0, 0.0), (1.0, 0.0))] {
            // Field at B: α p̂_in + β ŝ, after B: r_p α p̂_out + r_s β ŝ.
            let (ab, bb) = (cmul(rp, ia), cmul(rs, ib));
            // Projected onto the A-basis: p̂_in,A and ŝ_A.
            let a_a = project(ab, p_out_b, bb, s_b, p_in_a);
            let b_a = project(ab, p_out_b, bb, s_b, s_a);
            let (aa, ba) = (cmul(rp, a_a), cmul(rs, b_a));
            let e1c = project(aa, p_out_a, ba, s_a, e1);
            let e2c = project(aa, p_out_a, ba, s_a, e2);
            let st = stokes_of(e1c, e2c);
            for k in 0..4 {
                direct[k] += 0.5 * st[k];
            }
        }

        let env = env_radiance().value();
        for (i, t) in tracer.iter().enumerate() {
            for (k, (&tv, &dv)) in t.s.iter().zip(direct.iter()).enumerate() {
                assert_close(tv / env, dv, 1e-10, &format!("{label} mirrors, λ{i} S{k}"));
            }
        }
    }
}

/// Single-vertex paths: `S0` equals the scalar sample exactly, with the same random numbers.
#[test]
fn single_vertex_paths_reproduce_the_scalar_sample() {
    let surfaces = [
        ("lambert", SpectralSurface::lambert(coloured())),
        (
            "smooth dielectric",
            SpectralSurface::dielectric(nbk7(), 0.0).unwrap(),
        ),
        (
            "rough dielectric",
            SpectralSurface::dielectric(nbk7(), 0.3).unwrap(),
        ),
        (
            "smooth conductor",
            SpectralSurface::conductor(flat(0.2), flat(3.0), 0.0),
        ),
        (
            "rough conductor",
            SpectralSurface::conductor(flat(0.2), flat(3.0), 0.2),
        ),
    ];
    let config = PathConfig::default();
    let rng = Rng::new(SEED, 1);
    for (label, surface) in surfaces {
        let scene = plane_scene(surface);
        for s in 0..300 {
            let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(0, s, 2));
            let scalar = trace_path(&scene, down_ray(), &waves, &rng, 0, s, &config);
            let poly = trace_path_polarized(
                &scene,
                down_ray(),
                &waves,
                &rng,
                0,
                s,
                &config,
                v(1.0, 0.0, 0.0),
            );
            for i in 0..4 {
                assert_close(
                    poly[i].s[0],
                    scalar[i].value(),
                    1e-12 * scalar[i].value().abs().max(1.0),
                    &format!("{label}: S0 sample {s} wavelength {i}"),
                );
            }
        }
    }
}

/// White furnace: a dielectric sphere under a uniform unpolarized environment returns
/// `S1 = S2 = S3 = 0` on average (5σ). The smooth sphere is lossless, so `S0 = L`. The rough one
/// loses energy in the single-scattering GGX model (6 % at α = 0.2: light that hits a second
/// microfacet is dropped), so its `S0` is compared with the scalar tracer.
#[test]
fn lossless_dielectric_sphere_is_a_white_furnace_for_polarized_light() {
    let surfaces = [
        ("smooth", SpectralSurface::dielectric(nbk7(), 0.0).unwrap()),
        ("rough", SpectralSurface::dielectric(nbk7(), 0.2).unwrap()),
    ];
    let config = PathConfig::default();
    let rng = Rng::new(SEED, 2);
    let target = env_radiance().value();
    for (label, surface) in surfaces {
        let scene = sphere_scene(surface);
        let m = 6000u32;
        let mut sum = [0.0_f64; 4];
        let mut sum2 = [0.0_f64; 4];
        let mut scalar_sum = 0.0;
        for s in 0..m {
            let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(0, s, 2));
            let out = trace_path_polarized(
                &scene,
                down_ray(),
                &waves,
                &rng,
                0,
                s,
                &config,
                v(1.0, 0.0, 0.0),
            );
            let scalar = trace_path(&scene, down_ray(), &waves, &rng, 0, s, &config);
            scalar_sum += scalar.iter().map(|l| l.value()).sum::<f64>() / N_WAVES as f64;
            // Dispersive paths carry only the hero, with factor N, so the wavelength average
            // (1/N) Σ_i S_i is the unbiased per-sample estimate (as for the XYZ of T-0034).
            for k in 0..4 {
                let avg = out.iter().map(|st| st.s[k]).sum::<f64>() / N_WAVES as f64;
                sum[k] += avg;
                sum2[k] += avg * avg;
            }
        }
        let mf = f64::from(m);
        let mean = sum.map(|x| x / mf);
        let var = |k: usize| (sum2[k] / mf - mean[k] * mean[k]).max(0.0);
        let se = |k: usize| (var(k) / mf).sqrt();
        // The floor only matters when the estimate has no spread (every path exact).
        let floor = 1e-9 * target;
        let reference = if label == "smooth" {
            target
        } else {
            scalar_sum / mf
        };
        assert!(
            (mean[0] - reference).abs() < 5.0 * se(0) + floor,
            "{label}: S0 mean {} vs {reference} (se {})",
            mean[0],
            se(0)
        );
        for (k, &mk) in mean.iter().enumerate().skip(1) {
            assert!(
                mk.abs() < 5.0 * se(k) + floor,
                "{label}: S{k} mean {} is not zero (se {})",
                mean[k],
                se(k)
            );
        }
    }
}

/// Rotating the camera reference by `θ` rotates the output frame: the output components
/// change by `frame_rotation(θ)`, so `(S1, S2)` turn by `2θ` and `(S0, S3)` are unchanged.
#[test]
fn camera_reference_rotation_rotates_the_stokes_frame() {
    let scene = sphere_scene(SpectralSurface::conductor(coloured(), flat(3.0), 0.2));
    let config = PathConfig::default();
    let rng = Rng::new(SEED, 3);
    let theta: f64 = 0.37;
    let prop = -down_ray().dir;
    let ref0 = v(1.0, 0.0, 0.0);
    let ref_rot = ref0 * theta.cos() + prop.cross(ref0) * theta.sin();
    for s in 0..50 {
        let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(0, s, 2));
        let a = trace_path_polarized(&scene, down_ray(), &waves, &rng, 0, s, &config, ref0);
        let b = trace_path_polarized(&scene, down_ray(), &waves, &rng, 0, s, &config, ref_rot);
        for i in 0..4 {
            let expected = frame_rotation(theta).apply_components(&a[i].s);
            // Relative tolerance: the components are SI radiance (around 1e9 for unit input).
            let scale = a[i].s[0].abs().max(1e-300);
            for (k, &ek) in expected.iter().enumerate() {
                assert_close(
                    b[i].s[k],
                    ek,
                    1e-12 * scale,
                    &format!("sample {s} λ{i} S{k}"),
                );
            }
            // Sanity: the rotation is the one of the Stokes frame (S0 and S3 unchanged).
            assert_close(b[i].s[0], a[i].s[0], 1e-12 * scale, "S0 invariant");
            assert_close(b[i].s[3], a[i].s[3], 1e-12 * scale, "S3 invariant");
            let rotated: Stokes = a[i].rotate_frame(theta);
            assert_close(
                rotated.s[1],
                b[i].s[1],
                1e-12 * scale,
                "S1 via Stokes::rotate_frame",
            );
        }
    }
}

/// Multi-bounce conductors and dielectrics: every output satisfies `S0² ≥ S1² + S2² + S3²`.
#[test]
fn output_stokes_are_physical() {
    let scene = {
        let mut scene = Scene::new(env_radiance());
        scene.push(Primitive::new(
            Shape::Sphere(Sphere::new(v(-0.6, 0.0, 0.0), 0.8)),
            Material::surface(SpectralSurface::conductor(
                coloured(),
                spectrum(&[(360.0, 2.5), (830.0, 3.4)]),
                0.15,
            )),
        ));
        scene.push(Primitive::new(
            Shape::Sphere(Sphere::new(v(0.9, 0.0, 0.0), 0.7)),
            Material::surface(SpectralSurface::dielectric(nbk7(), 0.0).unwrap()),
        ));
        scene
    };
    let config = PathConfig::default();
    let rng = Rng::new(SEED, 4);
    for s in 0..400 {
        let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(0, s, 2));
        let ray = Ray::new(v(0.0, 0.3, 5.0), v(0.02, -0.05, -1.0).normalized());
        let out = trace_path_polarized(&scene, ray, &waves, &rng, 0, s, &config, v(1.0, 0.0, 0.0));
        for (i, st) in out.iter().enumerate() {
            let [s0, s1, s2, s3] = st.s;
            assert!(
                st.s.iter().all(|x| x.is_finite()),
                "non-finite at sample {s} λ{i}"
            );
            let lhs = s0 * s0;
            let rhs = s1 * s1 + s2 * s2 + s3 * s3;
            assert!(
                lhs - rhs >= -1e-9 * lhs.max(1e-300),
                "unphysical Stokes {:?} at sample {s} λ{i}",
                st.s
            );
        }
    }
}

#[test]
#[should_panic(expected = "caustic split")]
fn caustic_split_is_rejected() {
    let scene = plane_scene(SpectralSurface::lambert(flat(0.5)));
    let config = PathConfig {
        light_split: true,
        ..PathConfig::default()
    };
    let rng = Rng::new(SEED, 5);
    let waves = SampledWavelengths::<4>::sample_hero(0.5);
    let _ = trace_path_polarized(
        &scene,
        down_ray(),
        &waves,
        &rng,
        0,
        0,
        &config,
        v(1.0, 0.0, 0.0),
    );
}

/// Default parameter set of `params/` (solar constants and Planck constants).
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

fn sun_at(dir: Vec3<f64>, half_angle: f64) -> SunDisk {
    let constants = PlanckConstants::from_params(params()).expect("constants");
    let model = SunModel::from_params(params()).expect("sun model");
    SunDisk::new(model, constants, dir, half_angle)
}

/// One surface vertex lit by the Sun: next-event estimation and the BSDF escape into the disk
/// (power heuristic) give the scalar sample, because the S0 of a single unit-response vertex is
/// its scalar weight. The dispersive glass has no next-event estimation in the scalar tracer
/// either, so for it this checks the BSDF escape into the disk only.
#[test]
fn single_vertex_with_sun_reproduces_scalar_nee_and_mis() {
    let surfaces = [
        ("lambert", SpectralSurface::lambert(coloured())),
        (
            "rough dielectric",
            SpectralSurface::dielectric(nbk7(), 0.3).unwrap(),
        ),
    ];
    let config = PathConfig::default();
    let rng = Rng::new(SEED, 7);
    let sun_dir = v(0.3, 0.0, 1.0).normalized();
    for (label, surface) in surfaces {
        let mut scene = plane_scene(surface);
        scene.set_sun(sun_at(sun_dir, 0.02));
        let mut nonzero = 0u32;
        for s in 0..300 {
            let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(0, s, 2));
            let scalar = trace_path(&scene, down_ray(), &waves, &rng, 0, s, &config);
            let poly = trace_path_polarized(
                &scene,
                down_ray(),
                &waves,
                &rng,
                0,
                s,
                &config,
                v(1.0, 0.0, 0.0),
            );
            for i in 0..4 {
                let reference = scalar[i].value();
                if reference > 0.0 {
                    nonzero += 1;
                }
                assert_close(
                    poly[i].s[0],
                    reference,
                    1e-12 * reference.abs().max(1.0),
                    &format!("{label} with Sun: S0 sample {s} λ{i}"),
                );
            }
        }
        assert!(
            nonzero > 100,
            "{label}: the sun must light the path ({nonzero} nonzero samples)"
        );
    }
}

/// Constant-index glass (Sellmeier `B₁ = n² − 1`, others zero): index `1` gives an index-matched
/// boundary, which the scalar tracer lets shadow rays cross.
fn constant_glass(n: f64) -> Glass {
    let b1 = n * n - 1.0;
    let text = format!(
        "name = \"const\"\n[sellmeier]\nB = [{b1}, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n"
    );
    Glass::from_toml_str(&text).expect("constant glass")
}

/// Participating medium (depolarizing, ADR-0005 §4) inside an index-matched sphere, lit by the
/// Sun. The boundary is a unit-response identity shape, so polarization enters and leaves
/// unchanged. Each scattering event resets the polarization (the depolarizer). Hence the S0 of
/// each sample equals the scalar sample. This covers the free flights, the medium next-event
/// estimation through the boundary, and the medium phase function. The medium is inside the
/// sphere, because the ambient medium is infinite and attenuates every escape to zero.
#[test]
fn medium_inside_index_matched_sphere_with_sun_reproduces_the_scalar_sample() {
    let medium = MediumSpec::new(flat(0.05), flat(0.3), 0.3).expect("medium");
    let boundary =
        Material::surface(SpectralSurface::dielectric(constant_glass(1.0), 0.0).unwrap())
            .with_interior(medium);
    let mut scene = Scene::new(env_radiance());
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        boundary,
    ));
    scene.set_sun(sun_at(v(0.3, 0.0, 1.0).normalized(), 0.02));
    let config = PathConfig::default();
    let rng = Rng::new(SEED, 8);
    let rays = [
        down_ray(),
        Ray::new(v(0.2, 0.1, 5.0), v(-0.05, 0.02, -1.0).normalized()),
    ];
    let mut nonzero = 0u32;
    for ray in rays {
        for s in 0..300 {
            let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(0, s, 2));
            let scalar = trace_path(&scene, ray, &waves, &rng, 0, s, &config);
            let poly =
                trace_path_polarized(&scene, ray, &waves, &rng, 0, s, &config, v(1.0, 0.0, 0.0));
            for i in 0..4 {
                let reference = scalar[i].value();
                if reference > 0.0 {
                    nonzero += 1;
                }
                assert_close(
                    poly[i].s[0],
                    reference,
                    1e-12 * reference.abs().max(1.0),
                    &format!("medium: S0 sample {s} λ{i}"),
                );
            }
        }
    }
    assert!(
        nonzero > 100,
        "the medium test must see light ({nonzero} nonzero samples)"
    );
}

/// Light transmitted obliquely by a parallel glass plate, against the closed form with all
/// internal reflections: `T_{s,p} = (1 − R_{s,p}) / (1 + R_{s,p})` (incoherent sum). The lower half
/// space emits unpolarized light and the upper one is dark, so the reflected light does not
/// cancel the polarization as it does in a uniform environment.
///
/// The path meets the plate's faces from inside, which reflections from outside do not test.
///
/// Terms: PH-08-033, PH-08-078
#[test]
fn oblique_glass_plate_polarizes_transmitted_light() {
    let n = 1.5;
    let glass = || {
        let text = format!(
            "name = \"const\"\n[sellmeier]\nB = [{}, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n",
            n * n - 1.0
        );
        let glass = Glass::from_toml_str(&text).expect("constant glass");
        Material::surface(SpectralSurface::dielectric(glass, 0.0).expect("glass range"))
    };
    let zero = Spectrum::new(&[(Length::new(360e-9), 0.0), (Length::new(830e-9), 0.0)]).unwrap();
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        glass(),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, -0.1, 0.0), v(0.0, -1.0, 0.0))),
        glass(),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, -1.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(zero).with_emission(SpectralRadiance::new(1.0)),
    ));

    let config = PathConfig {
        rr_start_depth: u32::MAX,
        ..PathConfig::default()
    };
    let waves = SampledWavelengths::<N_WAVES>::sample_hero(0.3);
    let rng = Rng::new(SEED, 77);
    for theta in [0.6_f64, 1.0, 1.3] {
        let (rs, rp) = closed_form_reflectances(n, theta);
        let (ts, tp) = ((1.0 - rs) / (1.0 + rs), (1.0 - rp) / (1.0 + rp));
        let dir = v(theta.sin(), -theta.cos(), 0.0);
        // The S1 axis in the plane of incidence (p).
        let reference = v(theta.cos(), theta.sin(), 0.0);
        let samples = 200_000;
        let mut sum = [0.0_f64; 4];
        let mut sum_sq = [0.0_f64; 4];
        for k in 0..samples {
            let ray = Ray::new(v(0.0, 1.0, 0.0), dir);
            let s = trace_path_polarized(&scene, ray, &waves, &rng, 0, k, &config, reference)[0];
            for (j, x) in s.s.iter().enumerate() {
                sum[j] += x;
                sum_sq[j] += x * x;
            }
        }
        let m = f64::from(samples);
        let expected = [0.5 * (tp + ts), 0.5 * (tp - ts), 0.0, 0.0];
        for j in 0..4 {
            let mean = sum[j] / m;
            let error = ((sum_sq[j] / m - mean * mean).max(0.0) / m).sqrt();
            eprintln!(
                "θ = {theta}: S{j} = {mean:.5} ± {error:.1e}, closed form {:.5}",
                expected[j]
            );
            assert_close(
                mean,
                expected[j],
                5.0 * error + 1e-12,
                "plate Stokes component",
            );
        }
    }
}

/// The same oblique plate with a slightly rough surface (α = 0.02) and dispersive glass: the
/// multiple-scattering walk must approach the smooth closed form. This checks what a white furnace
/// cannot: the order of the indices from outside and inside, the hero weight after a dispersive
/// rough vertex, and the polarization of the single events.
///
/// Terms: PH-08-084, PH-08-033, PH-08-038
#[test]
fn slightly_rough_dispersive_plate_approaches_the_smooth_closed_form() {
    let face = || Material::surface(SpectralSurface::dielectric(nbk7(), 0.02).expect("range"));
    let zero = Spectrum::new(&[(Length::new(360e-9), 0.0), (Length::new(830e-9), 0.0)]).unwrap();
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    for (y, up) in [(0.0, 1.0), (-0.1, -1.0)] {
        scene.push(Primitive::new(
            Shape::Plane(Plane::new(v(0.0, y, 0.0), v(0.0, up, 0.0))),
            face(),
        ));
    }
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, -1.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(zero).with_emission(SpectralRadiance::new(1.0)),
    ));
    let config = PathConfig {
        rr_start_depth: u32::MAX,
        ..PathConfig::default()
    };
    let rng = Rng::new(SEED, 78);
    // The index of N-BK7 varies by 1.7 % over the range, so the mean index is close enough.
    let n = 1.518;
    for theta in [0.6_f64, 1.0] {
        let (rs, rp) = closed_form_reflectances(n, theta);
        let (ts, tp) = ((1.0 - rs) / (1.0 + rs), (1.0 - rp) / (1.0 + rp));
        let dir = v(theta.sin(), -theta.cos(), 0.0);
        let reference = v(theta.cos(), theta.sin(), 0.0);
        let samples = 400_000;
        let mut scalar = [0.0_f64; 2];
        let mut sum = [0.0_f64; 4];
        let mut sum_sq = [0.0_f64; 4];
        for k in 0..samples {
            let waves = SampledWavelengths::<N_WAVES>::sample_hero(rng.uniform_f64(1, k, 2));
            let ray = Ray::new(v(0.0, 1.0, 0.0), dir);
            let p = trace_path_polarized(&scene, ray, &waves, &rng, 0, k, &config, reference);
            for j in 0..4 {
                let x = p.iter().map(|st| st.s[j]).sum::<f64>() / N_WAVES as f64;
                sum[j] += x;
                sum_sq[j] += x * x;
            }
            let l = trace_path(&scene, ray, &waves, &rng, 0, k, &config);
            let x = l.iter().map(|l| l.value()).sum::<f64>() / N_WAVES as f64;
            scalar[0] += x;
            scalar[1] += x * x;
        }
        let m = f64::from(samples);
        // The scalar tracer averages R_s and R_p at each interface.
        let r = 0.5 * (rs + rp);
        let expected = [
            (scalar, (1.0 - r) / (1.0 + r), "scalar"),
            ([sum[0], sum_sq[0]], 0.5 * (tp + ts), "S0"),
            ([sum[1], sum_sq[1]], 0.5 * (tp - ts), "S1"),
            ([sum[2], sum_sq[2]], 0.0, "S2"),
            ([sum[3], sum_sq[3]], 0.0, "S3"),
        ];
        for ([s1, s2], reference, what) in expected {
            let mean = s1 / m;
            let error = ((s2 / m - mean * mean).max(0.0) / m).sqrt();
            eprintln!("θ = {theta}: {what} = {mean:.5} ± {error:.1e}, smooth {reference:.5}");
            // Roughness and the mean index change the value at the level of a few α².
            assert_close(mean, reference, 5.0 * error + 3e-3, what);
        }
    }
}
