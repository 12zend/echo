//! Tests of the spherical atmosphere seen from outside (T-0096).
//!
//! References are independent of the implementation:
//! - the Natraj & Hovenier (2011) Stokes tables for the top-of-atmosphere radiance (`I`, `Q`, `U`,
//!   `data/validation/rayleigh_tables/natraj_points.tsv`; `U` sign as in `atmosphere.rs`);
//! - Helmholtz reciprocity of the bidirectional reflectance `f = L / (F0 μ0)`;
//! - energy conservation with `A = 1` and no absorption (`∫ I μ dω = F0 μ0`), with the hemisphere
//!   integrated by Gauss–Legendre nodes computed here;
//! - a single-scattering quadrature of the limb radiance, with its own sinh substitution, its own
//!   optical depths and the Rayleigh phase function `3/4 (1 + cos²Θ)` written here;
//! - closed-form ray classification for the view geometry.
//!
//! Heavy tests are `#[ignore]`; run them with `--ignored --nocapture`.

use std::f64::consts::PI;

use echo_core::units::{Area, Length, Radiance, Temperature};
use echo_light::atmosphere::space::{ViewPath, space_radiance, view_path};
use echo_light::atmosphere::trace::{
    GroundReflectance, Lambertian, Observer, SkyEstimate, SkySettings, SunBeam, trace_sky,
    trace_sky_with_ground,
};
use echo_light::atmosphere::{AtmosphereNode, SphericalAtmosphere};
use echo_optmat::molecular::NumberDensity;

const SCALE_HEIGHT: f64 = 8000.0;
/// `R / H = 10^7`: flat enough for the plane-parallel tables.
const PLANET_RADIUS: f64 = 1.0e7 * SCALE_HEIGHT;
const TOP_ALTITUDE: f64 = 120_000.0;

type V = [f64; 3];

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: V) -> f64 {
    dot(a, a).sqrt()
}

fn at(v: V) -> [Length; 3] {
    [Length::new(v[0]), Length::new(v[1]), Length::new(v[2])]
}

/// Local frame: vertical `er`, horizontal reference `ex`, and `ey = er × ex` (right-handed).
#[derive(Clone, Copy)]
struct Frame {
    er: V,
    ex: V,
    ey: V,
}

impl Frame {
    fn new(er: V, ex: V) -> Self {
        Self {
            er,
            ex,
            ey: cross(er, ex),
        }
    }

    /// Propagation direction with cosine `mu` to the vertical and azimuth `phi` from `ex`.
    fn dir(&self, mu: f64, phi: f64) -> V {
        let s = (1.0 - mu * mu).sqrt();
        add(
            scale(self.er, mu),
            scale(add(scale(self.ex, phi.cos()), scale(self.ey, phi.sin())), s),
        )
    }

    /// Sun at zenith cosine `mu0` (propagation downward for `mu0 > 0`), azimuth `φ0 = 0`.
    fn sun(&self, mu0: f64) -> SunBeam {
        SunBeam {
            propagation: self.dir(-mu0, 0.0),
            flux: Radiance::new(PI),
        }
    }

    /// Observer above the top, at `x_top + L p`, receiving light propagating along `p`. The ray
    /// passes through the top point `(R + H_top) er` with the cosine `mu` and azimuth `phi`.
    fn up_observer(&self, mu: f64, phi: f64, distance: f64) -> Observer {
        let p = self.dir(mu, phi);
        let top = scale(self.er, PLANET_RADIUS + TOP_ALTITUDE);
        Observer {
            position: at(add(top, scale(p, distance))),
            propagation: p,
        }
    }
}

/// Rayleigh atmosphere with `σ_R = 1 m²` and `n(h) = exp(−h/H)/H`. Its vertical optical depth is 1.
fn rayleigh_atmosphere() -> SphericalAtmosphere {
    let nodes: Vec<AtmosphereNode> = (0..=120)
        .map(|k| {
            let h = k as f64 * 1000.0;
            AtmosphereNode {
                altitude: Length::new(h),
                air_number_density: NumberDensity::new(sigma_s(h)),
                ozone_number_density: NumberDensity::new(0.0),
                temperature: Temperature::new(288.15),
            }
        })
        .collect();
    SphericalAtmosphere::new(
        Length::new(PLANET_RADIUS),
        &nodes,
        Area::new(1.0),
        &vec![Area::new(0.0); nodes.len()],
    )
    .expect("valid profile")
}

/// Scattering coefficient of the atmosphere above, `exp(−h/H)/H` (m⁻¹), for `σ_R = 1 m²`.
fn sigma_s(h: f64) -> f64 {
    (-h / SCALE_HEIGHT).exp() / SCALE_HEIGHT
}

fn settings(albedo: f64, paths: u64, seed: u64, max: Option<u32>) -> SkySettings {
    SkySettings {
        ground_albedo: albedo,
        king: 1.0,
        polarized: true,
        paths,
        seed,
        max_scatterings: max,
    }
}

fn intensity(
    atm: &SphericalAtmosphere,
    sun: &SunBeam,
    observer: &Observer,
    albedo: f64,
    paths: u64,
    seed: u64,
) -> SkyEstimate {
    trace_sky(atm, sun, observer, &settings(albedo, paths, seed, None))
}

/// Points of the Natraj table with the top-of-atmosphere (UP) direction. `U` is negated to the
/// ADR-0005 convention (see `atmosphere.rs`).
fn up_points() -> Vec<(f64, f64, f64, f64, [f64; 3], usize)> {
    let text = include_str!("../../../data/validation/rayleigh_tables/natraj_points.tsv");
    let mut out = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') || line.starts_with("direction") || line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 9, "bad row: {line}");
        if f[0] != "UP" {
            continue;
        }
        let num = |s: &str| -> f64 { s.parse().unwrap() };
        out.push((
            num(f[1]),
            num(f[2]),
            num(f[3]),
            num(f[4]),
            [num(f[5]), num(f[6]), -num(f[7])],
            f[8].parse().unwrap(),
        ));
    }
    out
}

/// Natraj table points at the top of the atmosphere, with the observer outside the top (50 km).
/// Each `I`, `Q`, `U` must agree with the table within 5 standard errors and an absolute 1e-6.
#[test]
fn natraj_up_points_match_tables() {
    let atm = rayleigh_atmosphere();
    let frame = Frame::new([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let points = up_points();
    assert_eq!(points.len(), 15, "the committed table has 15 UP points");
    for (albedo, mu0, mu, phi, reference, line) in points {
        let est = intensity(
            &atm,
            &frame.sun(mu0),
            &frame.up_observer(mu, phi.to_radians(), 5.0e4),
            albedo,
            300_000,
            3,
        );
        for (c, &ref_c) in reference.iter().enumerate() {
            let d = est.stokes[c] - ref_c;
            assert!(
                d.abs() <= 5.0 * est.std_error[c] + 1e-6,
                "UP A={albedo} mu0={mu0} mu={mu} phi={phi} line={line} comp {c}: est {} ref {} se {}",
                est.stokes[c],
                ref_c,
                est.std_error[c]
            );
        }
    }
}

/// Heavy: the 15 UP points with 4 million paths each. Prints the difference in standard errors.
#[test]
#[ignore = "heavy: 15 UP points with 4e6 paths, run with --ignored --nocapture"]
fn natraj_up_points_heavy() {
    let atm = rayleigh_atmosphere();
    let frame = Frame::new([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let mut worst: f64 = 0.0;
    for (albedo, mu0, mu, phi, reference, line) in up_points() {
        let est = intensity(
            &atm,
            &frame.sun(mu0),
            &frame.up_observer(mu, phi.to_radians(), 5.0e4),
            albedo,
            4_000_000,
            7,
        );
        for (c, &ref_c) in reference.iter().enumerate() {
            let d = est.stokes[c] - ref_c;
            worst = worst.max((d / est.std_error[c]).abs());
            eprintln!(
                "UP A={albedo} mu0={mu0} mu={mu} phi={phi} line={line} comp={c} est={:.6} ref={:.6} diff={:+.2} se  rel={:+.2e} se={:.2e}",
                est.stokes[c],
                ref_c,
                d / est.std_error[c],
                d / ref_c,
                est.std_error[c]
            );
        }
    }
    eprintln!("worst |diff| / se = {worst:.2}");
}

/// Helmholtz reciprocity: `f = L / (F0 μ0)` is symmetric, so `μ L(μ0 → μ) = μ0 L(μ → μ0)` for
/// the intensity `I`. The ground is Lambertian with `A = 0.5` and the observer is at latitude 30°,
/// with its own local frame (asymmetric to the table's zenith).
#[test]
fn reciprocity_swapping_sun_and_observer() {
    let atm = rayleigh_atmosphere();
    let lat = 30.0f64.to_radians();
    let frame = Frame::new([lat.cos(), 0.0, lat.sin()], [-lat.sin(), 0.0, lat.cos()]);
    let distance = 5.0e4;
    for (mu0, mu, phi_deg) in [(0.3, 0.7, 110.0), (0.6, 0.2, 60.0), (0.9, 0.45, 150.0)] {
        let phi = f64::to_radians(phi_deg);
        let a = intensity(
            &atm,
            &frame.sun(mu0),
            &frame.up_observer(mu, phi, distance),
            0.5,
            2_000_000,
            11,
        );
        let b = intensity(
            &atm,
            &frame.sun(mu),
            &frame.up_observer(mu0, phi, distance),
            0.5,
            2_000_000,
            12,
        );
        let lhs = mu * a.stokes[0];
        let rhs = mu0 * b.stokes[0];
        let se = (mu * a.std_error[0]).hypot(mu0 * b.std_error[0]);
        eprintln!(
            "reciprocity mu0={mu0} mu={mu} phi={phi_deg}: mu*I={lhs:.6} mu0*I'={rhs:.6} diff={:+.2} se, rel={:+.2e}",
            (lhs - rhs) / se,
            (lhs - rhs) / rhs
        );
        assert!(
            (lhs - rhs).abs() <= 5.0 * se,
            "reciprocity fails at mu0={mu0} mu={mu} phi={phi_deg}: {lhs} vs {rhs}"
        );
    }
}

/// Gauss–Legendre nodes and weights on `[-1, 1]`, by Newton iteration on `P_n`.
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 1.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=n {
                    let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                    p0 = p1;
                    p1 = p2;
                }
                let p = if n == 0 { 1.0 } else { p1 };
                let pm1 = p0;
                dp = n as f64 * (x * p - pm1) / (x * x - 1.0);
                let dx = p / dp;
                x -= dx;
                if dx.abs() < 1e-15 {
                    break;
                }
            }
            (x, 2.0 / ((1.0 - x * x) * dp * dp))
        })
        .collect()
}

/// Heavy: energy balance with `A = 1` and no absorption. The upward flux over the hemisphere,
/// `∫ I μ dω`, must equal the incident flux `F0 μ0 = π μ0` (0.3 %). The hemisphere is integrated
/// with 8 Gauss–Legendre nodes in `μ` and 8 midpoint nodes in `φ`.
#[test]
#[ignore = "heavy: 64 directions with 2e5 paths each, run with --ignored --nocapture"]
fn energy_balance_conservative_full_reflection() {
    let atm = rayleigh_atmosphere();
    let frame = Frame::new([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let mu0 = 0.6;
    let sun = frame.sun(mu0);
    let mut flux = 0.0;
    let n_phi = 8;
    for (k, (x, w)) in gauss_legendre(8).into_iter().enumerate() {
        let mu = 0.5 * (x + 1.0);
        let wmu = 0.5 * w;
        for j in 0..n_phi {
            let phi = (j as f64 + 0.5) * 2.0 * PI / n_phi as f64;
            let est = intensity(
                &atm,
                &sun,
                &frame.up_observer(mu, phi, 5.0e4),
                1.0,
                200_000,
                100 + (k * n_phi + j) as u64,
            );
            flux += wmu * mu * est.stokes[0] * (2.0 * PI / n_phi as f64);
        }
    }
    let incident = PI * mu0;
    let ratio = flux / incident;
    eprintln!(
        "upward flux / incident = {ratio:.6} (difference {:+.2e})",
        ratio - 1.0
    );
    assert!(
        (ratio - 1.0).abs() <= 0.003,
        "energy balance off by {:.4}",
        ratio - 1.0
    );
}

/// Observer far away at `(−L, 0, R + h_t)` looking along `+x`: the ray is tangent at altitude
/// `h_t`. The Stokes `I` is compared with a single-scattering quadrature:
/// `I = (F0/4π) ∫ σ_s(h) e^{−τ_obs} e^{−τ_sun} P11(Θ) ds`, with `F0 = π`.
///
/// The arc is integrated on `s = c sinh u` (trapezoid in `u`), the observer optical depth by a
/// cumulative trapezoid on the same grid, the sun optical depth by a second sinh grid.
fn single_scattering_reference(tangent_altitude: f64, to_sun: V) -> f64 {
    let r_t = PLANET_RADIUS + tangent_altitude;
    let r_top = PLANET_RADIUS + TOP_ALTITUDE;
    let half_chord = (r_top * r_top - r_t * r_t).sqrt();
    let c = 1.0e5;
    let umax = (half_chord / c).asinh();
    let n = 6000;
    let du = 2.0 * umax / n as f64;
    let us: Vec<f64> = (0..=n).map(|i| -umax + i as f64 * du).collect();
    let s_of = |u: f64| c * u.sinh();
    let ds_of = |u: f64| c * u.cosh();
    let sig: Vec<f64> = us
        .iter()
        .map(|&u| {
            let s = s_of(u);
            sigma_s(((s * s + r_t * r_t).sqrt() - PLANET_RADIUS).max(0.0))
        })
        .collect();
    // g_i = σ ds/du at u_i. The observer side of the arc is `s ∈ [s_i, half_chord]`.
    let g: Vec<f64> = us
        .iter()
        .enumerate()
        .map(|(i, &u)| sig[i] * ds_of(u))
        .collect();
    let mut tau_obs = vec![0.0; n + 1];
    for i in (0..n).rev() {
        tau_obs[i] = tau_obs[i + 1] + 0.5 * (g[i] + g[i + 1]) * du;
    }
    let p_sun = scale(to_sun, -1.0);
    let p_out = [-1.0, 0.0, 0.0];
    let cos_theta = dot(p_sun, p_out);
    let p11 = 0.75 * (1.0 + cos_theta * cos_theta);

    let mut total = 0.0;
    for i in 0..=n {
        let s = s_of(us[i]);
        let x = [s, 0.0, r_t];
        let tau_sun = sun_optical_depth(x, to_sun);
        let weight = if i == 0 || i == n { 0.5 } else { 1.0 };
        total += weight * g[i] * (-tau_obs[i]).exp() * tau_sun * p11 * du;
    }
    // (F0 / 4π) with F0 = π.
    total * PI / (4.0 * PI)
}

/// `exp(−τ)` from `x` toward `dir` up to the top sphere, 0 if the planet blocks the ray.
fn sun_optical_depth(x: V, dir: V) -> f64 {
    let r_top = PLANET_RADIUS + TOP_ALTITUDE;
    let b = dot(x, dir);
    let disc_planet = b * b - (dot(x, x) - PLANET_RADIUS * PLANET_RADIUS);
    if disc_planet >= 0.0 && -b - disc_planet.sqrt() > 0.0 {
        return 0.0;
    }
    let t_exit = -b + (b * b - (dot(x, x) - r_top * r_top)).max(0.0).sqrt();
    let c = 1.0e4;
    let vmax = (t_exit / c).asinh();
    let n = 1500;
    let dv = vmax / n as f64;
    let mut tau = 0.0;
    let mut prev = None;
    for i in 0..=n {
        let v = i as f64 * dv;
        let t = c * v.sinh();
        let p = add(x, scale(dir, t));
        let h = (dot(p, p).sqrt() - PLANET_RADIUS).max(0.0);
        let g = sigma_s(h) * c * v.cosh();
        if let Some(gp) = prev {
            tau += 0.5 * (gp + g) * dv;
        }
        prev = Some(g);
    }
    (-tau).exp()
}

/// Single scattering at the limb: `max_scatterings = 1` keeps only the first vertex, which is
/// the single-scattering radiance. Tangent heights 5, 20, 40 and 60 km, with the sun at zenith
/// cosine 0.6 and azimuth 0.7 rad (not in a symmetric configuration).
#[test]
fn limb_single_scattering_matches_quadrature() {
    let atm = rayleigh_atmosphere();
    let mu_sun = 0.6f64;
    let psi = 0.7f64;
    let s_sun = (1.0 - mu_sun * mu_sun).sqrt();
    let to_sun = [s_sun * psi.cos(), s_sun * psi.sin(), mu_sun];
    let sun = SunBeam {
        propagation: scale(to_sun, -1.0),
        flux: Radiance::new(PI),
    };
    let observer_distance = 2.0e8;
    for h_km in [5.0, 20.0, 40.0, 60.0] {
        let h = h_km * 1000.0;
        let observer = Observer {
            position: at([-observer_distance, 0.0, PLANET_RADIUS + h]),
            propagation: [-1.0, 0.0, 0.0],
        };
        let est = trace_sky(&atm, &sun, &observer, &settings(0.0, 1_000_000, 5, Some(1)));
        let reference = single_scattering_reference(h, to_sun);
        let d = est.stokes[0] - reference;
        eprintln!(
            "limb h={h_km} km: MC I={:.6e} se={:.2e} quadrature={:.6e} diff={:+.2} se, rel={:+.2e}",
            est.stokes[0],
            est.std_error[0],
            reference,
            d / est.std_error[0],
            d / reference
        );
        assert!(
            d.abs() <= 5.0 * est.std_error[0],
            "limb h={h_km} km: MC {} reference {} se {}",
            est.stokes[0],
            reference,
            est.std_error[0]
        );
    }
}

/// Earth radius (6371 km) with the same profile: `R / H ≈ 800`. The night side needs this. The
/// sun dips below the horizon of a point at altitude `h` by `arccos(R / (R + h))`, about 10° at
/// 100 km. For the flat-limit radius `R = 10⁷ H` this dip is only 0.1°, so no twilight appears.
fn earth_atmosphere() -> SphericalAtmosphere {
    let nodes: Vec<AtmosphereNode> = (0..=120)
        .map(|k| {
            let h = k as f64 * 1000.0;
            AtmosphereNode {
                altitude: Length::new(h),
                air_number_density: NumberDensity::new(sigma_s(h)),
                ozone_number_density: NumberDensity::new(0.0),
                temperature: Temperature::new(288.15),
            }
        })
        .collect();
    SphericalAtmosphere::new(
        Length::new(EARTH_RADIUS),
        &nodes,
        Area::new(1.0),
        &vec![Area::new(0.0); nodes.len()],
    )
    .expect("valid profile")
}

const EARTH_RADIUS: f64 = 6.371e6;

/// Nadir observer at 400 km over the Earth, looking down at the ground point under the sun at
/// elevation `e` (above the local horizon for `e > 0`). The observer is outside the top.
fn nadir_radiance(
    atm: &SphericalAtmosphere,
    elevation_deg: f64,
    paths: u64,
    seed: u64,
) -> SkyEstimate {
    let frame = Frame::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let e = elevation_deg.to_radians();
    // Direction toward the sun is sin(e) er + cos(e) ex; the propagation is its negative.
    let sun = SunBeam {
        propagation: frame.dir(-e.sin(), PI),
        flux: Radiance::new(PI),
    };
    let observer = Observer {
        position: at(scale(frame.er, EARTH_RADIUS + 400_000.0)),
        propagation: frame.er,
    };
    intensity(atm, &sun, &observer, 0.2, paths, seed)
}

/// Sun well below the horizon: the column under the observer is dark, and the radiance falls
/// toward zero as the sun goes down (the column below 400 km is dark at −30°).
#[test]
fn night_side_nadir_radiance_falls_toward_zero() {
    let atm = earth_atmosphere();
    let day = nadir_radiance(&atm, 30.0, 200_000, 31);
    let mut values = Vec::new();
    for e in [5.0, 0.0, -5.0, -10.0, -30.0] {
        let est = nadir_radiance(&atm, e, 200_000, 32);
        eprintln!(
            "nadir 400 km, sun elevation {e:+.0} deg: I={:.6e} se={:.2e} (day I={:.6e})",
            est.stokes[0], est.std_error[0], day.stokes[0]
        );
        values.push((e, est));
    }
    assert!(day.stokes[0] > 0.0);
    let deep = &values[4].1;
    assert!(
        deep.stokes[0] <= 1e-3 * day.stokes[0] + 5.0 * deep.std_error[0],
        "deep night should be near zero: {} vs day {}",
        deep.stokes[0],
        day.stokes[0]
    );
}

/// The terminator is continuous: the radiance at elevations −1°, 0° and +1° changes by much less
/// than the day value between neighbours.
#[test]
fn terminator_is_continuous() {
    let atm = earth_atmosphere();
    let day = nadir_radiance(&atm, 30.0, 200_000, 41).stokes[0];
    let mut prev: Option<f64> = None;
    for e in [-1.0, 0.0, 1.0] {
        let est = nadir_radiance(&atm, e, 200_000, 42);
        eprintln!(
            "terminator elevation {e:+.0} deg: I={:.6e} se={:.2e}",
            est.stokes[0], est.std_error[0]
        );
        if let Some(p) = prev {
            assert!(
                (est.stokes[0] - p).abs() <= 0.05 * day + 5.0 * est.std_error[0],
                "jump at the terminator: {p} to {}",
                est.stokes[0]
            );
        }
        prev = Some(est.stokes[0]);
    }
}

/// Upper layers are lit below the local horizon: with the sun 5° below the horizon of the ground
/// point, the column above about 30 km is still sunlit (dip 7° at 50 km, 10° at 100 km), and the
/// nadir observer at 400 km receives scattered light from it.
#[test]
fn upper_atmosphere_is_lit_below_the_horizon() {
    let atm = earth_atmosphere();
    let est = nadir_radiance(&atm, -5.0, 1_000_000, 51);
    eprintln!(
        "upper layers, sun at -5 deg: I={:.6e} se={:.2e}",
        est.stokes[0], est.std_error[0]
    );
    assert!(
        est.stokes[0] > 5.0 * est.std_error[0],
        "upper atmosphere should be lit"
    );
}

/// `view_path` classifies the rays of outside observers by closed-form geometry.
#[test]
fn view_path_classifies_rays() {
    let atm = rayleigh_atmosphere();
    let frame = Frame::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    // Nadir at 400 km: the ray reaches the ground.
    let nadir = at(scale(frame.er, PLANET_RADIUS + 400_000.0));
    match view_path(&atm, nadir, frame.er) {
        ViewPath::Ground { ground, .. } => {
            assert!(
                (norm(ground) - PLANET_RADIUS).abs() < 1e-3,
                "ground point off the sphere"
            );
        }
        other => panic!("nadir should hit the ground, got {other:?}"),
    }
    // Tangent at 80 km: the ray leaves through the top.
    let r_t = PLANET_RADIUS + 80_000.0;
    let limb = at([-2.0e8, 0.0, r_t]);
    match view_path(&atm, limb, [-1.0, 0.0, 0.0]) {
        ViewPath::Escape { entry, exit } => {
            assert!((norm(entry) - (PLANET_RADIUS + TOP_ALTITUDE)).abs() < 1e-3);
            assert!((norm(exit) - (PLANET_RADIUS + TOP_ALTITUDE)).abs() < 1e-3);
            assert!(entry[0] < exit[0], "the ray runs in +x");
        }
        other => panic!("tangent ray should escape, got {other:?}"),
    }
    // A horizontal ray at 400 km misses the top sphere.
    let miss = at([-2.0e8, 0.0, PLANET_RADIUS + 400_000.0]);
    assert_eq!(
        view_path(&atm, miss, [-1.0, 0.0, 0.0]),
        ViewPath::MissesAtmosphere
    );
    // A ray that misses the atmosphere gives zero radiance.
    let sun = frame.sun(0.5);
    let observer = Observer {
        position: miss,
        propagation: [-1.0, 0.0, 0.0],
    };
    let est = trace_sky(&atm, &sun, &observer, &settings(0.5, 1000, 1, None));
    assert_eq!(est.stokes, [0.0; 4]);
}

/// `space_radiance` is `trace_sky_with_ground` for a Lambertian surface. Its result matches the
/// same Lambertian ground when the surface is given by a `GroundReflectance` that samples a
/// uniform hemisphere (a different sampler, the same BRDF), within 5 standard errors.
#[test]
fn ground_sampling_contract_is_unbiased() {
    struct UniformHemisphere {
        albedo: f64,
    }
    impl GroundReflectance for UniformHemisphere {
        fn brdf(&self, _point: V, _to_source: V, _to_observer: V) -> f64 {
            self.albedo / PI
        }
        fn continuation_probability(&self, _point: V, _to_observer: V) -> f64 {
            self.albedo
        }
        fn sample(&self, point: V, _to_observer: V, u1: f64, u2: f64) -> (V, f64) {
            // Uniform on the hemisphere about the normal: cos θ = u1, pdf = 1/(2π).
            let n = scale(point, 1.0 / norm(point));
            let a = if n[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let t = cross(n, a);
            let t = scale(t, 1.0 / norm(t));
            let b = cross(n, t);
            let sin = (1.0 - u1 * u1).max(0.0).sqrt();
            let phi = 2.0 * PI * u2;
            let dir = add(
                scale(n, u1),
                add(scale(t, sin * phi.cos()), scale(b, sin * phi.sin())),
            );
            // throughput = f cos / pdf = (A/π) · cos · 2π
            (dir, self.albedo / PI * u1 * 2.0 * PI)
        }
    }
    let atm = rayleigh_atmosphere();
    let frame = Frame::new([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let sun = frame.sun(0.6);
    let observer = frame.up_observer(0.6, 60f64.to_radians(), 5.0e4);
    let set = settings(0.5, 400_000, 61, None);
    let lambert = trace_sky(&atm, &sun, &observer, &set);
    let other = trace_sky_with_ground(
        &atm,
        &sun,
        &observer,
        &set,
        &UniformHemisphere { albedo: 0.5 },
    );
    let lam = Lambertian { albedo: 0.5 };
    let via_space = space_radiance(
        &atm,
        &sun,
        at(observer.position.map(|c| c.value())),
        observer.propagation,
        &set,
        &lam,
    );
    assert_eq!(
        via_space, lambert,
        "space_radiance must match trace_sky for a Lambertian ground"
    );
    for c in 0..4 {
        let se = lambert.std_error[c].hypot(other.std_error[c]);
        let d = lambert.stokes[c] - other.stokes[c];
        eprintln!(
            "sampler comp {c}: lambert={:.6} uniform={:.6} diff={:+.2} se",
            lambert.stokes[c],
            other.stokes[c],
            d / se
        );
        assert!(
            d.abs() <= 5.0 * se + 1e-9,
            "component {c} differs by {d} (se {se})"
        );
    }
}
