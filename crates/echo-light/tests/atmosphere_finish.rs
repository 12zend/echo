//! Tests of the finish of the spherical atmosphere (T-0081).
//!
//! Every reference value here is computed in this file without calling the code under test:
//! - tangent rays: composite Simpson on the exact exponential profile;
//! - sun transmittance: closed-form chord lengths of constant media;
//! - single scattering: a direct numerical integral along the observer's ray, with the molecular
//!   dipole field averaged over orientations by a quadrature of the rotation group (`Haar`
//!   measure in ZYZ Euler angles), and the normalization of the phase function from the sphere
//!   average identity `⟨|P⊥(n) v|²⟩_n = (2/3)|v|²`;
//! - flux balance: energy conservation of a conservative atmosphere.
//!
//! Ozone cross sections per node are data from `echo-optmat`'s table. The reference for the
//! single-scattering integral uses the same node-wise log-linear interpolation of `n_O3 σ_O3`
//! as the specification, written out again here.
//!
//! Heavy tests are `#[ignore]`. Run them with `cargo test --release -p echo-light --test
//! atmosphere_finish -- --ignored --nocapture`.
//!
//! Constants (approximate, used only to set a realistic scale, not as pass/fail references):
//! - Earth mean radius 6371 km (IUGG 1980 mean radius).
//! - Sea-level air number density 2.547 × 10²⁵ m⁻³ and scale height 8 km (US Standard
//!   Atmosphere 1976, rounded). Rayleigh cross section 4.5 × 10⁻³¹ m² at 550 nm (order of
//!   magnitude, 要確認 against the cited tables before use in a publication).
//! - Ozone: Gaussian profile with peak 4 × 10¹⁸ m⁻³ at 25 km (about 300 DU), width 8 km (rounded).

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Area, Length, Radiance, Temperature};
use echo_light::atmosphere::frame::{Vec3f, cross, dot, unit};
use echo_light::atmosphere::shell::Walk;
use echo_light::atmosphere::{
    AtmosphereNode, Observer, SkySettings, SphericalAtmosphere, SunBeam, sun_transmittance,
    trace_sky,
};
use echo_optmat::molecular::NumberDensity;
use echo_optmat::molecular::ozone::absorption_cross_section;

const R_EARTH: f64 = 6.371e6;
const H_TOP: f64 = 120_000.0;
const N_AIR_0: f64 = 2.547e25;
const H_AIR: f64 = 8_000.0;
const SIGMA_R: f64 = 4.5e-31;
const LAMBDA_NM: f64 = 550.0;

const GL8_X: [f64; 4] = [
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];
const GL8_W: [f64; 4] = [
    0.362_683_783_378_362,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_5,
    0.101_228_536_290_376_3,
];

fn typed(p: [f64; 3]) -> [Length; 3] {
    [Length::new(p[0]), Length::new(p[1]), Length::new(p[2])]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn add_scaled(p: [f64; 3], d: [f64; 3], s: f64) -> [f64; 3] {
    [p[0] + s * d[0], p[1] + s * d[1], p[2] + s * d[2]]
}

/// Gauss–Legendre 8-point rule on `[a, b]`, written out for the reference integrals.
fn gl8(a: f64, b: f64, f: impl Fn(f64) -> f64) -> f64 {
    let c = 0.5 * (a + b);
    let h = 0.5 * (b - a);
    let mut sum = 0.0;
    for (x, w) in GL8_X.iter().zip(GL8_W.iter()) {
        sum += w * (f(c + h * x) + f(c - h * x));
    }
    sum * h
}

// ---------------------------------------------------------------------------------------------
// Profiles
// ---------------------------------------------------------------------------------------------

fn air_profile(h: f64) -> f64 {
    N_AIR_0 * (-h / H_AIR).exp()
}

fn ozone_profile(h: f64) -> f64 {
    4.0e18 * (-0.5 * ((h - 25_000.0) / 8_000.0).powi(2)).exp()
}

fn temperature_profile(h: f64) -> f64 {
    if h < 11_000.0 {
        288.15 - 6.5e-3 * h
    } else {
        216.65
    }
}

/// Earth-sized shell with 1 km nodes. The ozone cross section at each node is read from the
/// table at that node's temperature.
fn earth_atmosphere(ozone: bool) -> SphericalAtmosphere {
    let lambda = echo_core::units::Length::new(LAMBDA_NM * 1e-9);
    let nodes: Vec<AtmosphereNode> = (0..=120)
        .map(|k| {
            let h = k as f64 * 1000.0;
            AtmosphereNode {
                altitude: Length::new(h),
                air_number_density: NumberDensity::new(air_profile(h)),
                ozone_number_density: NumberDensity::new(if ozone {
                    ozone_profile(h)
                } else {
                    0.0
                }),
                temperature: Temperature::new(temperature_profile(h)),
            }
        })
        .collect();
    let sigma_o3: Vec<Area> = nodes
        .iter()
        .map(|n| {
            if ozone {
                absorption_cross_section(lambda, n.temperature).expect("550 nm is in the table")
            } else {
                Area::new(0.0)
            }
        })
        .collect();
    SphericalAtmosphere::new(Length::new(R_EARTH), &nodes, Area::new(SIGMA_R), &sigma_o3)
        .expect("valid profile")
}

/// Planet with `R = 10⁷ H` and an exponential air profile with `τ = 1` (times `scale`), `σ_R = 1 m²`.
/// It is the plane-parallel case of the Natraj & Hovenier tables. No ozone.
fn planar_atmosphere(scale: f64) -> SphericalAtmosphere {
    let h_scale = 8_000.0;
    let nodes: Vec<AtmosphereNode> = (0..=120)
        .map(|k| {
            let h = k as f64 * 1000.0;
            AtmosphereNode {
                altitude: Length::new(h),
                air_number_density: NumberDensity::new(scale * (-h / h_scale).exp() / h_scale),
                ozone_number_density: NumberDensity::new(0.0),
                temperature: Temperature::new(288.15),
            }
        })
        .collect();
    SphericalAtmosphere::new(
        Length::new(1.0e7 * h_scale),
        &nodes,
        Area::new(1.0),
        &vec![Area::new(0.0); nodes.len()],
    )
    .expect("valid profile")
}

/// Node-wise reference profile (independent of the implementation): the absorption coefficient is
/// `n_O3 σ_O3` at the nodes, interpolated log-linearly between nodes (linearly where a node is 0).
struct Reference {
    absorption_nodes: Vec<f64>,
}

impl Reference {
    fn new(ozone: bool) -> Self {
        let lambda = Length::new(LAMBDA_NM * 1e-9);
        let absorption_nodes = (0..=120)
            .map(|k| {
                let h = k as f64 * 1000.0;
                if !ozone {
                    return 0.0;
                }
                let t = Temperature::new(temperature_profile(h));
                let sigma = absorption_cross_section(lambda, t).expect("550 nm").value();
                ozone_profile(h) * sigma
            })
            .collect();
        Self { absorption_nodes }
    }

    fn air(&self, h: f64) -> f64 {
        if h >= H_TOP { 0.0 } else { air_profile(h) }
    }

    fn absorption(&self, h: f64) -> f64 {
        if h >= H_TOP {
            return 0.0;
        }
        let k = ((h / 1000.0).floor() as usize).min(119);
        let t = (h - 1000.0 * k as f64) / 1000.0;
        let (a, b) = (self.absorption_nodes[k], self.absorption_nodes[k + 1]);
        if a > 0.0 && b > 0.0 {
            ((1.0 - t) * a.ln() + t * b.ln()).exp()
        } else {
            (1.0 - t) * a + t * b
        }
    }

    fn sigma_s(&self, h: f64) -> f64 {
        self.air(h) * SIGMA_R
    }

    fn sigma_t(&self, h: f64) -> f64 {
        self.sigma_s(h) + self.absorption(h)
    }
}

/// Optical depth from `x` to the top of the atmosphere along the unit vector `u`, by composite
/// Gauss–Legendre with 1 km pieces. It assumes `x` is in the atmosphere.
fn tau_to_top_reference(rf: &Reference, x: [f64; 3], u: [f64; 3]) -> f64 {
    let r_top = R_EARTH + H_TOP;
    let b = dot(x, u);
    let c = dot(x, x) - r_top * r_top;
    let len = -b + (b * b - c).max(0.0).sqrt();
    if len <= 0.0 {
        return 0.0;
    }
    let n = (len / 1000.0).ceil().max(1.0) as usize;
    let ds = len / n as f64;
    (0..n)
        .map(|i| {
            gl8(i as f64 * ds, (i + 1) as f64 * ds, |s| {
                rf.sigma_t(norm(add_scaled(x, u, s)) - R_EARTH)
            })
        })
        .sum()
}

/// Sun transmittance by the same rules as the specification: zero when the planet blocks the line
/// to the sun, otherwise `exp(−τ)` with the reference optical depth.
fn sun_transmittance_reference(rf: &Reference, x: [f64; 3], u: [f64; 3]) -> f64 {
    let b = dot(x, u);
    let dist2 = dot(x, x) - b * b;
    if b < 0.0 && dist2 < R_EARTH * R_EARTH {
        return 0.0;
    }
    (-tau_to_top_reference(rf, x, u)).exp()
}

// ---------------------------------------------------------------------------------------------
// Dipole reference for single scattering
// ---------------------------------------------------------------------------------------------

type M3 = [[f64; 3]; 3];

fn rot_z(t: f64) -> M3 {
    let (s, c) = t.sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

fn rot_y(t: f64) -> M3 {
    let (s, c) = t.sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

fn mm(a: &M3, b: &M3) -> M3 {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn tr(a: &M3) -> M3 {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = a[j][i];
        }
    }
    out
}

fn mv(a: &M3, v: Vec3f) -> Vec3f {
    let mut out = [0.0; 3];
    for (i, o) in out.iter_mut().enumerate() {
        *o = (0..3).map(|k| a[i][k] * v[k]).sum();
    }
    out
}

/// Polarizability tensors `R D Rᵀ` for uniformly oriented molecules, with `tr D = 1` and King
/// factor `F = 3 tr(D²)/(tr D)²`. `D = diag(1/3 + x, 1/3 − x/2, 1/3 − x/2)` gives
/// `F = 1 + 9x²/2`.
///
/// The orientation average uses the Haar measure of ZYZ Euler angles, `sin β dα dβ dγ`. Here
/// `cos β` is uniform, so the grid is midpoints in `cos β` (128) and uniform in `α`, `γ` (32 each).
/// The integrand is a trigonometric polynomial of degree at most 4 in each angle, so the uniform
/// grids in `α`, `γ` are exact. The `cos β` grid converges at O(h²) with h = 2/128.
fn orientation_tensors(king: f64) -> Vec<M3> {
    let x = ((king - 1.0) / 4.5).sqrt();
    let d: M3 = [
        [1.0 / 3.0 + x, 0.0, 0.0],
        [0.0, 1.0 / 3.0 - 0.5 * x, 0.0],
        [0.0, 0.0, 1.0 / 3.0 - 0.5 * x],
    ];
    let (nb, na, ng) = (128usize, 32usize, 32usize);
    let mut out = Vec::with_capacity(nb * na * ng);
    for i in 0..nb {
        let c = -1.0 + (2.0 * i as f64 + 1.0) / nb as f64;
        let beta = c.acos();
        for j in 0..na {
            let alpha = 2.0 * PI * (j as f64 + 0.5) / na as f64;
            for k in 0..ng {
                let gamma = 2.0 * PI * (k as f64 + 0.5) / ng as f64;
                let r = mm(&mm(&rot_z(alpha), &rot_y(beta)), &rot_z(gamma));
                out.push(mm(&mm(&r, &d), &tr(&r)));
            }
        }
    }
    out
}

/// Two real probes spanning the plane perpendicular to the incident propagation `p_in`.
fn probes(p_in: Vec3f) -> [Vec3f; 2] {
    let a = unit(cross(p_in, [0.0, 1.0, 0.0]));
    let b = cross(p_in, a);
    [a, b]
}

/// Unpolarized Stokes `(S0, S1, S2)` of the single-scattered light in the frame `(e1, e2 = p × e1)`,
/// unnormalized. The average is over the probes (unpolarized sun) and over the molecular
/// orientations, both incoherent.
fn dipole_stokes(tensors: &[M3], p_in: Vec3f, p_out: Vec3f, e1: Vec3f) -> [f64; 3] {
    let e2 = cross(p_out, e1);
    let pr = probes(p_in);
    let (mut c11, mut c22, mut c12) = (0.0, 0.0, 0.0);
    for a in tensors {
        for e in &pr {
            let v = mv(a, *e);
            let vo = dot(v, p_out);
            let t = [
                v[0] - vo * p_out[0],
                v[1] - vo * p_out[1],
                v[2] - vo * p_out[2],
            ];
            let x = dot(t, e1);
            let y = dot(t, e2);
            c11 += x * x;
            c22 += y * y;
            c12 += x * y;
        }
    }
    let n = (tensors.len() * pr.len()) as f64;
    [(c11 + c22) / n, (c11 - c22) / n, 2.0 * c12 / n]
}

/// Mean of the outgoing intensity over all directions, for the normalization of the phase
/// function (`∫ P11 dΩ / 4π = 1`). The identity `⟨|P⊥(n) v|²⟩_n = (2/3)|v|²` gives it in
/// closed form for each orientation.
fn mean_intensity_over_sphere(tensors: &[M3], p_in: Vec3f) -> f64 {
    let pr = probes(p_in);
    let mut sum = 0.0;
    for a in tensors {
        for e in &pr {
            let v = mv(a, *e);
            sum += dot(v, v);
        }
    }
    (2.0 / 3.0) * sum / (tensors.len() * pr.len()) as f64
}

// ---------------------------------------------------------------------------------------------
// Optical depth along a tangent ray
// ---------------------------------------------------------------------------------------------

/// Exponential air and exponential ozone with exact log-linear nodes, so the reference is exact.
fn exponential_atmosphere_with_ozone() -> SphericalAtmosphere {
    let nodes: Vec<AtmosphereNode> = (0..=120)
        .map(|k| {
            let h = k as f64 * 1000.0;
            AtmosphereNode {
                altitude: Length::new(h),
                air_number_density: NumberDensity::new(2.5e25 * (-h / 8_000.0).exp()),
                ozone_number_density: NumberDensity::new(1.0e18 * (-h / 6_000.0).exp()),
                temperature: Temperature::new(250.0),
            }
        })
        .collect();
    SphericalAtmosphere::new(
        Length::new(R_EARTH),
        &nodes,
        Area::new(SIGMA_R),
        &vec![Area::new(1.0e-22); nodes.len()],
    )
    .expect("valid profile")
}

/// Tangent rays at the ground, 10 km and 50 km. Each is the full chord through the atmosphere,
/// from `s = −L` to `s = L` around the tangent point. The optical depth is compared with a
/// composite Simpson rule on `σ_t(r(s))`, with `r(s) = √(s² + r_t²)` and the exact exponentials.
#[test]
fn tangent_ray_optical_depth_matches_simpson() {
    let atm = exponential_atmosphere_with_ozone();
    let r_top = R_EARTH + H_TOP;
    let sigma_o = 1.0e-22;
    let sigma_t_exact =
        |h: f64| 2.5e25 * (-h / 8_000.0).exp() * SIGMA_R + 1.0e18 * (-h / 6_000.0).exp() * sigma_o;
    for h_t in [0.0, 10_000.0, 50_000.0] {
        let r_t = R_EARTH + h_t;
        let l = (r_top * r_top - r_t * r_t).sqrt();
        let impl_tau = atm.optical_depth(
            typed([-l, 0.0, r_t]),
            [1.0, 0.0, 0.0],
            Length::new(2.0 * l),
            16,
        );
        // Simpson with step 5 m on [−L, L]; the step divides every 1 km node spacing.
        let n = ((2.0 * l / 5.0).ceil() as usize) | 1;
        let ds = 2.0 * l / (n - 1) as f64;
        let mut sum = 0.0;
        for i in 0..n {
            let s = -l + i as f64 * ds;
            let r = (s * s + r_t * r_t).sqrt();
            let w = if i == 0 || i == n - 1 {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += w * sigma_t_exact(r - R_EARTH);
        }
        let ref_tau = sum * ds / 3.0;
        let rel = ((impl_tau - ref_tau) / ref_tau).abs();
        assert!(
            rel < 1e-8,
            "tangent altitude {h_t} m: implementation {impl_tau} simpson {ref_tau} rel {rel:e}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Sun transmittance (closed forms of constant media)
// ---------------------------------------------------------------------------------------------

fn uniform_atmosphere(n_air: f64, n_o3: f64, sigma_o3: f64) -> SphericalAtmosphere {
    let nodes: Vec<AtmosphereNode> = (0..=120)
        .map(|k| AtmosphereNode {
            altitude: Length::new(k as f64 * 1000.0),
            air_number_density: NumberDensity::new(n_air),
            ozone_number_density: NumberDensity::new(n_o3),
            temperature: Temperature::new(250.0),
        })
        .collect();
    SphericalAtmosphere::new(
        Length::new(R_EARTH),
        &nodes,
        Area::new(SIGMA_R),
        &vec![Area::new(sigma_o3); nodes.len()],
    )
    .expect("valid profile")
}

/// Overhead and slanted sun from the ground, with air and ozone absorption. The reference is the
/// chord length in a constant medium, so `T = exp(−σ_t L)` exactly.
#[test]
fn sun_transmittance_matches_chord_in_constant_medium() {
    let (n_air, n_o3, sigma_o3) = (2.5e25, 1.0e18, 1.0e-22);
    let atm = uniform_atmosphere(n_air, n_o3, sigma_o3);
    let sigma_t = n_air * SIGMA_R + n_o3 * sigma_o3;
    let r_top = R_EARTH + H_TOP;
    for theta in [0.0_f64, 60.0, 80.0] {
        let t = theta.to_radians();
        let u = [t.sin(), 0.0, t.cos()];
        let chord = -R_EARTH * t.cos()
            + (R_EARTH * R_EARTH * t.cos().powi(2) + r_top * r_top - R_EARTH * R_EARTH).sqrt();
        let exact = (-sigma_t * chord).exp();
        let got = sun_transmittance(&atm, typed([0.0, 0.0, R_EARTH]), u);
        assert!(
            ((got - exact) / exact).abs() < 1e-10,
            "zenith {theta}: got {got} exact {exact}"
        );
    }
    // From 60 km altitude, the sun is at 84° and the line passes above the planet.
    let h = 60_000.0;
    let x = [0.0, 0.0, R_EARTH + h];
    let u = unit([1.0, 0.0, -0.1]);
    let b = dot(x, u);
    let r_x2 = dot(x, x);
    assert!(
        r_x2 - b * b > R_EARTH * R_EARTH,
        "the line must miss the planet"
    );
    let chord = -b + (b * b - (r_x2 - r_top * r_top)).sqrt();
    let exact = (-sigma_t * chord).exp();
    let got = sun_transmittance(&atm, typed(x), u);
    assert!(
        ((got - exact) / exact).abs() < 1e-10,
        "from 60 km: got {got} exact {exact}"
    );
}

/// The planet shadows points on the night side. A ray that never meets the atmosphere gives 1.
#[test]
fn planet_blocks_the_sun_below_the_horizon() {
    let atm = uniform_atmosphere(2.5e25, 0.0, 0.0);
    let ground = typed([0.0, 0.0, R_EARTH]);
    assert_eq!(sun_transmittance(&atm, ground, [0.0, 0.0, -1.0]), 0.0);
    let grazing = unit([1.0, 0.0, -0.01]);
    assert_eq!(sun_transmittance(&atm, ground, grazing), 0.0);
    // From 200 km straight down, the ray hits the planet: blocked.
    let high = typed([0.0, 0.0, R_EARTH + 200_000.0]);
    assert_eq!(sun_transmittance(&atm, high, [0.0, 0.0, -1.0]), 0.0);
    // Sideways and slightly down, the ray passes about 192 km above the surface and misses the
    // top sphere, so it never meets the atmosphere and T = 1.
    let t_side = sun_transmittance(&atm, high, unit([1.0, 0.0, -0.05]));
    assert_eq!(t_side, 1.0);
}

// ---------------------------------------------------------------------------------------------
// Observer outside the top
// ---------------------------------------------------------------------------------------------

fn observer_at(position: [f64; 3], propagation: Vec3f) -> Observer {
    Observer {
        position: typed(position),
        propagation,
    }
}

fn sun_beam(mu0: f64) -> SunBeam {
    SunBeam {
        propagation: [(1.0 - mu0 * mu0).sqrt(), 0.0, -mu0],
        flux: Radiance::new(PI),
    }
}

fn base_settings(paths: u64, seed: u64, albedo: f64) -> SkySettings {
    SkySettings {
        ground_albedo: albedo,
        king: 1.05,
        polarized: true,
        paths,
        seed,
        max_scatterings: None,
    }
}

/// An observer above the top, looking along a ray that enters the atmosphere, receives the same
/// radiance as an observer on the top at the entry point (the same ray). Compared at 5 standard
/// errors (the two estimates use the same random numbers, so they agree closely).
#[test]
fn outside_observer_matches_observer_on_the_top() {
    let atm = earth_atmosphere(true);
    let r_top = R_EARTH + H_TOP;
    let top = [0.0, 0.0, r_top];
    let p = unit([0.6, 0.0, 0.8]);
    let far = [
        top[0] + 1.0e6 * p[0],
        top[1] + 1.0e6 * p[1],
        top[2] + 1.0e6 * p[2],
    ];
    let sun = sun_beam(0.6);
    let settings = base_settings(20_000, 31, 0.25);
    let on_top = trace_sky(&atm, &sun, &observer_at(top, p), &settings);
    let outside = trace_sky(&atm, &sun, &observer_at(far, p), &settings);
    for c in 0..4 {
        let se = (on_top.std_error[c].powi(2) + outside.std_error[c].powi(2)).sqrt();
        let d = (on_top.stokes[c] - outside.stokes[c]).abs();
        assert!(
            d <= 5.0 * se + 1e-15,
            "component {c}: on top {} outside {} se {se}",
            on_top.stokes[c],
            outside.stokes[c]
        );
    }
    assert!(on_top.stokes[0] > 0.0, "the top observer must see light");
}

/// A ray from above the top that misses the atmosphere carries nothing.
#[test]
fn ray_that_misses_the_atmosphere_is_zero() {
    let atm = earth_atmosphere(true);
    let r = R_EARTH + H_TOP + 1.0e6;
    let obs = observer_at([0.0, 0.0, r], [1.0, 0.0, 0.0]);
    let est = trace_sky(&atm, &sun_beam(0.6), &obs, &base_settings(1_000, 3, 0.25));
    assert_eq!(est.stokes, [0.0; 4]);
}

// ---------------------------------------------------------------------------------------------
// Determinism across chunks
// ---------------------------------------------------------------------------------------------

/// Several parallel blocks: the result is bit-identical for 1 and 4 threads.
#[test]
fn many_blocks_are_bit_identical_across_threads() {
    let atm = earth_atmosphere(true);
    let r_top = R_EARTH + H_TOP;
    let mu: f64 = 0.6;
    let s = (1.0 - mu * mu).sqrt();
    let obs = observer_at([0.0, 0.0, r_top], [s * 1.0, 0.0, mu]);
    let run = || trace_sky(&atm, &sun_beam(0.6), &obs, &base_settings(9_000, 77, 0.25));
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool")
        .install(run);
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("pool")
        .install(run);
    assert_eq!(one, four);
    assert_eq!(one.paths, 9_000);
}

// ---------------------------------------------------------------------------------------------
// Heavy tests (ignored)
// ---------------------------------------------------------------------------------------------

/// Numerical single-scattering integral of the unpolarized sun, along the observer's ray.
///
/// `x0` is the observer, `d` the direction from it into the scene, `to_sun` the direction to the
/// sun. The integrand is `σ_s(h) T_sun(x) e^{−τ_obs}` on a uniform grid with 50 m steps and
/// trapezoid weights. The optical depth to the observer is accumulated along the same grid.
fn single_scattering_integral(rf: &Reference, x0: [f64; 3], d: [f64; 3], to_sun: [f64; 3]) -> f64 {
    let b = dot(x0, d);
    let c = dot(x0, x0) - R_EARTH * R_EARTH;
    let disc = b * b - c;
    assert!(disc > 0.0, "the observer's ray must reach the ground");
    let len = -b - disc.sqrt();
    let n = (len / 50.0).ceil() as usize;
    let ds = len / n as f64;
    let mut tau = 0.0;
    let mut prev_sigma = rf.sigma_t(norm(x0) - R_EARTH);
    let mut sum = 0.0;
    for i in 0..=n {
        let s = i as f64 * ds;
        let x = add_scaled(x0, d, s);
        let h = norm(x) - R_EARTH;
        let sigma = rf.sigma_t(h);
        if i > 0 {
            tau += 0.5 * (prev_sigma + sigma) * ds;
        }
        prev_sigma = sigma;
        let f = rf.sigma_s(h) * sun_transmittance_reference(rf, x, to_sun) * (-tau).exp();
        let w = if i == 0 || i == n { 0.5 } else { 1.0 };
        sum += w * f * ds;
    }
    sum
}

/// Single scattering against the Monte Carlo estimate with `max_scatterings = 1`, for sun
/// elevations 60°, 5° and −3° (twilight: the planet's shadow matters), with King factor 1.05 and
/// ozone absorption. Agreement within 5 standard errors plus 10⁻³ of the value (the quadrature
/// allowance of the numerical integral). Prints the difference in standard errors.
#[test]
#[ignore = "heavy: 3 × 2·10⁶ paths and a numerical integral, run with --release --ignored --nocapture"]
fn single_scattering_matches_independent_integration() {
    let atm = earth_atmosphere(true);
    let rf = Reference::new(true);
    let king = 1.05;
    let tensors = orientation_tensors(king);
    let r_top = R_EARTH + H_TOP;
    let x0 = [0.0, 0.0, r_top];
    let (mu, phi) = (0.6_f64, 60.0_f64.to_radians());
    let s = (1.0 - mu * mu).sqrt();
    let p_obs = [s * phi.cos(), s * phi.sin(), mu];
    let up = unit(x0);
    let e1 = unit([
        up[0] - dot(up, p_obs) * p_obs[0],
        up[1] - dot(up, p_obs) * p_obs[1],
        up[2] - dot(up, p_obs) * p_obs[2],
    ]);
    for elev in [60.0_f64, 5.0, -3.0] {
        let mu0 = elev.to_radians().sin();
        let beam = sun_beam(mu0);
        let p_sun = beam.propagation;
        let to_sun = [-p_sun[0], -p_sun[1], -p_sun[2]];
        let j = single_scattering_integral(&rf, x0, [-p_obs[0], -p_obs[1], -p_obs[2]], to_sun);
        let norm_i = mean_intensity_over_sphere(&tensors, p_sun);
        let s_dip = dipole_stokes(&tensors, p_sun, p_obs, e1);
        // Radiance = σ_s/(4π) · P · F0 · e^{−τ} ds, with F0 = π and P normalized to mean 1.
        let scale = j * PI / (4.0 * PI) / norm_i;
        let reference = [scale * s_dip[0], scale * s_dip[1], scale * s_dip[2]];
        let est = trace_sky(
            &atm,
            &beam,
            &observer_at(x0, p_obs),
            &SkySettings {
                ground_albedo: 0.0,
                king,
                polarized: true,
                paths: 2_000_000,
                seed: 17,
                max_scatterings: Some(1),
            },
        );
        for (c, &ref_c) in reference.iter().enumerate() {
            let d = est.stokes[c] - ref_c;
            let nsig = d / est.std_error[c];
            eprintln!(
                "elev {elev:>5} comp {c}: mc {:+.6e} ref {:+.6e} diff {:+.3} se {:.2e} ({:+.2} se, rel {:+.2e})",
                est.stokes[c],
                reference[c],
                d,
                est.std_error[c],
                nsig,
                d / reference[c].abs().max(1e-300)
            );
            assert!(
                d.abs() <= 5.0 * est.std_error[c] + 1e-3 * reference[c].abs(),
                "elev {elev} comp {c}: mc {} ref {} se {}",
                est.stokes[c],
                reference[c],
                est.std_error[c]
            );
        }
    }
}

/// Energy balance for a conservative atmosphere (no absorption, ground albedo 1). The outgoing
/// flux through the top is `∫ I μ dΩ` over the upward hemisphere. It is quadrature over `μ`
/// (8-point Gauss–Legendre) and `φ` (8 midpoints), with an independent estimate at each node.
/// The incoming flux is `F0 μ0 = π μ0`. The sun at zenith angles 0° and 60° is tested.
#[test]
#[ignore = "heavy: 2 × 64 directions, 2·10⁵ paths each"]
fn conservative_flux_balance() {
    let atm = planar_atmosphere(1.0);
    let r_top = 1.0e7 * 8_000.0 + H_TOP;
    for mu0 in [1.0_f64, 0.5] {
        let mut flux = 0.0;
        let mut var = 0.0;
        for (i, (&x, &w)) in GL8_X
            .iter()
            .chain(GL8_X.iter())
            .zip(GL8_W.iter().chain(GL8_W.iter()))
            .enumerate()
        {
            let sign = if i < 4 { -1.0 } else { 1.0 };
            let mu = 0.5 * (sign * x + 1.0);
            let wm = 0.5 * w;
            let s = (1.0 - mu * mu).sqrt();
            for j in 0..8 {
                let phi = 2.0 * PI * (j as f64 + 0.5) / 8.0;
                let p = [s * phi.cos(), s * phi.sin(), mu];
                let est = trace_sky(
                    &atm,
                    &sun_beam(mu0),
                    &observer_at([0.0, 0.0, r_top], p),
                    &SkySettings {
                        ground_albedo: 1.0,
                        king: 1.0,
                        polarized: true,
                        paths: 200_000,
                        seed: 1_000 + (i * 8 + j) as u64,
                        max_scatterings: None,
                    },
                );
                let weight = wm * mu * (2.0 * PI / 8.0);
                flux += weight * est.stokes[0];
                var += (weight * est.std_error[0]).powi(2);
            }
        }
        let incoming = PI * mu0;
        let se = var.sqrt();
        eprintln!(
            "mu0 {mu0}: outgoing {flux:.6} incoming {incoming:.6} diff {:+.6} se {se:.2e} ({:+.2} se, rel {:+.2e})",
            flux - incoming,
            (flux - incoming) / se,
            (flux - incoming) / incoming
        );
        assert!(
            (flux - incoming).abs() <= 5.0 * se,
            "mu0 {mu0}: outgoing {flux} incoming {incoming} se {se}"
        );
    }
}

/// Polarized and scalar (depolarized after every vertex) intensity at the scattering angle 90°
/// geometry of the Natraj point `UP μ0 = 0.6, μ = 0.6, φ = 60°`, for `τ = 1` and `τ = 0.1`.
/// Prints both values and their relative difference (the sign is reported, not asserted).
#[test]
#[ignore = "heavy: prints polarized and scalar intensities for τ = 1 and τ = 0.1"]
fn polarization_effect_on_intensity() {
    let r = 1.0e7 * 8_000.0 + H_TOP;
    let (mu, phi) = (0.6_f64, 60.0_f64.to_radians());
    let s = (1.0 - mu * mu).sqrt();
    let p_obs = [s * phi.cos(), s * phi.sin(), mu];
    for tau in [1.0, 0.1] {
        let atm = planar_atmosphere(tau);
        let mut out = [0.0; 2];
        for (slot, polarized) in [(0usize, true), (1, false)] {
            let est = trace_sky(
                &atm,
                &sun_beam(0.6),
                &observer_at([0.0, 0.0, r], p_obs),
                &SkySettings {
                    ground_albedo: 0.0,
                    king: 1.0,
                    polarized,
                    paths: 2_000_000,
                    seed: 21,
                    max_scatterings: None,
                },
            );
            out[slot] = est.stokes[0];
            eprintln!(
                "tau {tau} polarized {polarized}: I {:.6e} se {:.2e} Q {:+.4e} U {:+.4e}",
                est.stokes[0], est.std_error[0], est.stokes[1], est.stokes[2]
            );
        }
        eprintln!(
            "tau {tau}: scalar minus polarized, relative to polarized: {:+.4}",
            (out[1] - out[0]) / out[0]
        );
    }
}

/// Time estimate: one geometry with `10⁴` paths on the Earth atmosphere with ozone and albedo
/// 0.25. The time for 40 wavelengths and 400 directions is the product (printed).
#[test]
#[ignore = "timing: prints the time of 10^4 paths"]
fn timing_of_ten_thousand_paths() {
    let atm = earth_atmosphere(true);
    let r_top = R_EARTH + H_TOP;
    let (mu, phi) = (0.6_f64, 60.0_f64.to_radians());
    let s = (1.0 - mu * mu).sqrt();
    let p_obs = [s * phi.cos(), s * phi.sin(), mu];
    let t0 = std::time::Instant::now();
    let est = trace_sky(
        &atm,
        &sun_beam(0.6),
        &observer_at([0.0, 0.0, r_top], p_obs),
        &base_settings(10_000, 5, 0.25),
    );
    let dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "Earth, ozone, A = 0.25, 10^4 paths: {dt:.3} s; I = {:.4e}; 40 × 400 directions ≈ {:.1} s",
        est.stokes[0],
        dt * 40.0 * 400.0
    );
    // Optically thick case (τ = 1 plane-parallel, Natraj geometry), where most paths scatter.
    let thick = planar_atmosphere(1.0);
    let r = 1.0e7 * 8_000.0 + H_TOP;
    let t1 = std::time::Instant::now();
    let est = trace_sky(
        &thick,
        &sun_beam(0.6),
        &observer_at([0.0, 0.0, r], p_obs),
        &base_settings(10_000, 5, 0.25),
    );
    let dt = t1.elapsed().as_secs_f64();
    eprintln!(
        "planar τ = 1, A = 0.25, 10^4 paths: {dt:.3} s; I = {:.4e}; 40 × 400 directions ≈ {:.1} s",
        est.stokes[0],
        dt * 40.0 * 400.0
    );
}

/// A collision point within rounding of a node, or of the ground, continues into the right shell.
/// The start height is computed as zero (or a few ulp off a node) with no node given, as after a
/// collision. Before the fix a downward ray from such a point passed through the planet.
#[test]
fn walk_from_a_point_within_rounding_of_a_node_stays_above_the_ground() {
    let atm = earth_atmosphere(true);
    let ulp = R_EARTH * f64::EPSILON;
    let rng = Rng::new(77, 0);
    for (case, base) in [0.0, 1_000.0, 20_000.0].into_iter().enumerate() {
        for j in -2i32..=2 {
            for i in 0..400u32 {
                let mu = -1.0 + 2.0 * (f64::from(i) + 0.5) / 400.0;
                let s = (1.0 - mu * mu).sqrt();
                let y = R_EARTH + base + f64::from(j) * ulp;
                let mut n = 0;
                let mut uniform = || {
                    n += 1;
                    rng.uniform_f64(i, (case as u32) * 8 + (j + 2) as u32, n)
                };
                let end = atm.walk(
                    [0.0, y, 0.0],
                    [s, mu, 0.0],
                    None,
                    &mut uniform,
                    &mut |u, _, r| u() < r,
                );
                match end {
                    Walk::Collision(p) => {
                        let h = norm(p) - R_EARTH;
                        assert!(h > -1e-6, "base {base} ulp {j} mu {mu}: collision at {h} m");
                    }
                    Walk::Ground(p) => {
                        assert!(
                            mu < 0.0,
                            "base {base} ulp {j} mu {mu}: ground on the way up"
                        );
                        assert!((norm(p) - R_EARTH).abs() < 1e-6);
                    }
                    // Steep downward rays always meet the ground or a molecule.
                    Walk::Escape => assert!(mu > -0.1, "base {base} ulp {j} mu {mu}: escaped"),
                }
            }
        }
    }
}
