//! Tests of the daily insolation on an elliptic orbit with a tilted axis (T-0237).
//!
//! Expected values are analytic and do not reuse the implementation's formula:
//! - the equator at the equinox receives `S₀/π` (daily mean, circular orbit);
//! - the north pole at the northern solstice receives `S₀ sin ε` (circular orbit);
//! - the time mean of `(a/r)²` over the year is `1/√(1 − e²)` (Kepler's law of areas);
//! - the sphere-and-year mean of the daily insolation is `S₀ / (4 √(1 − e²))`
//!   (the intercepted power is `S₀ π R² (a/r)²`, spread over `4 π R²`).
//!
//! The tests use eccentric, tilted and seasonal configurations, not only the degenerate ones.
//!
//! Terms: PH-09-035

use std::f64::consts::{FRAC_PI_2, PI};

use echo_geo::surface_climate::Irradiance;
use echo_geo::surface_climate::orbit::Orbit;

/// Solar constant at 1 AU used in the tests (W m⁻²). The value is the one commonly quoted
/// for the total solar irradiance (Kopp & Lean 2011, about 1361 W m⁻²); the tests hold for any
/// positive value.
const S0: f64 = 1361.0;
/// Obliquity of the Earth's axis (23.44°), a value commonly quoted for J2000 (unverified text).
const EPS: f64 = 0.409_092_6;
/// Longitude of perihelion of the Earth, 102.9° (commonly quoted, unverified text).
const VARPI: f64 = 1.795_8;
/// Earth's eccentricity (commonly quoted, unverified text).
const E_EARTH: f64 = 0.016_7;

fn orbit(e: f64, obliquity: f64, perihelion: f64) -> Orbit {
    Orbit::new(Irradiance::new(S0), e, obliquity, perihelion).expect("valid orbit")
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
}

#[test]
fn equator_at_equinox_gets_s0_over_pi() {
    // Circular orbit with ϖ = 0: at M = 0 the heliocentric longitude is 0, so δ = 0.
    let o = orbit(0.0, EPS, 0.0);
    let s = o.state_at_mean_anomaly(0.0);
    assert!(s.declination_rad.abs() < 1e-15);
    let q = o.daily_mean_insolation_si(0.0, s);
    assert!(rel(q, S0 / PI) < 1e-12, "Q = {q}, S0/π = {}", S0 / PI);
}

#[test]
fn north_pole_at_solstice_gets_s0_sin_obliquity() {
    // M = 3π/2 gives λ = 3π/2 and sin δ = +sin ε (northern summer solstice).
    let o = orbit(0.0, EPS, 0.0);
    let s = o.state_at_mean_anomaly(1.5 * PI);
    assert!(rel(s.declination_rad.sin(), EPS.sin()) < 1e-12);
    let q_north = o.daily_mean_insolation_si(FRAC_PI_2, s);
    assert!(rel(q_north, S0 * EPS.sin()) < 1e-12, "Q = {q_north}");
    // The south pole is in polar night at the same instant.
    assert_eq!(o.daily_mean_insolation_si(-FRAC_PI_2, s), 0.0);
    // Half a year later the north pole is dark and the south pole gets the same amount.
    let s2 = o.state_at_mean_anomaly(0.5 * PI);
    assert_eq!(o.daily_mean_insolation_si(FRAC_PI_2, s2), 0.0);
    assert!(rel(o.daily_mean_insolation_si(-FRAC_PI_2, s2), S0 * EPS.sin()) < 1e-12);
}

#[test]
fn zero_tilt_gives_no_seasons_and_cos_law() {
    // ε = 0: δ = 0 always. At 60° the daily mean is S₀ cos φ / π, at every time of the year.
    let o = orbit(0.0, 0.0, 0.0);
    let lat = PI / 3.0;
    let expected = S0 * lat.cos() / PI;
    for k in 0..12 {
        let f = k as f64 / 12.0;
        let s = o.state_at_year_fraction(f);
        assert!(s.declination_rad.abs() < 1e-15);
        let q = o.daily_mean_insolation_si(lat, s);
        assert!(rel(q, expected) < 1e-12, "f = {f}: {q} vs {expected}");
    }
}

#[test]
fn right_angle_tilt_puts_the_pole_at_s0() {
    // ε = 90°: at the solstice the sun is overhead at the pole, the daily mean is S₀ (h₀ = π).
    let o = orbit(0.0, FRAC_PI_2, 0.0);
    let s = o.state_at_mean_anomaly(1.5 * PI);
    assert!(rel(o.daily_mean_insolation_si(FRAC_PI_2, s), S0) < 1e-12);
    // At the equinox the equator still gets S₀/π.
    let s0 = o.state_at_mean_anomaly(0.0);
    assert!(rel(o.daily_mean_insolation_si(0.0, s0), S0 / PI) < 1e-12);
}

#[test]
fn distance_factor_at_perihelion_and_aphelion() {
    for &e in &[0.0167, 0.5] {
        let o = orbit(e, EPS, VARPI);
        let p = o.state_at_mean_anomaly(0.0).distance_factor;
        let a = o.state_at_mean_anomaly(PI).distance_factor;
        assert!(rel(p, 1.0 / (1.0 - e).powi(2)) < 1e-12, "perihelion {p}");
        assert!(rel(a, 1.0 / (1.0 + e).powi(2)) < 1e-12, "aphelion {a}");
    }
}

#[test]
fn time_mean_of_distance_factor_is_one_over_sqrt_one_minus_e_squared() {
    // Uniform sampling in the mean anomaly is uniform in time; the periodic trapezoid rule
    // converges exponentially. The exact mean is 1/√(1 − e²) (Kepler's second law).
    for &e in &[0.0167, 0.3, 0.7] {
        let o = orbit(e, EPS, VARPI);
        let n = 2000;
        let mean: f64 = (0..n)
            .map(|k| {
                o.state_at_year_fraction(k as f64 / n as f64)
                    .distance_factor
            })
            .sum::<f64>()
            / n as f64;
        let exact = 1.0 / (1.0 - e * e).sqrt();
        assert!(
            rel(mean, exact) < 1e-9,
            "e = {e}: mean {mean}, exact {exact}"
        );
    }
}

#[test]
fn sphere_and_year_mean_is_s0_over_four_sqrt_one_minus_e_squared() {
    // The mean over the sphere is the midpoint rule in x = sin φ (4000 cells); the mean over
    // the year is the periodic trapezoid rule over 1440 instants.
    for &(e, obliquity) in &[(E_EARTH, EPS), (0.5, 0.9), (0.2, 0.1)] {
        let o = orbit(e, obliquity, VARPI);
        let nx = 4000;
        let nt = 1440;
        let mut sum = 0.0;
        for kt in 0..nt {
            let s = o.state_at_year_fraction(kt as f64 / nt as f64);
            for kx in 0..nx {
                let x = -1.0 + (kx as f64 + 0.5) * 2.0 / nx as f64;
                sum += o.daily_mean_insolation_si(x.asin(), s);
            }
        }
        // ∫ over the sphere / (4π) = ∫ dx / 2 over x in [-1, 1]; the midpoint sum gives the mean over x.
        let mean = sum / (nt * nx) as f64;
        let exact = S0 / (4.0 * (1.0 - e * e).sqrt());
        assert!(
            rel(mean, exact) < 1e-6,
            "e = {e}, ε = {obliquity}: mean {mean}, exact {exact}"
        );
    }
}

#[test]
fn southern_summer_is_near_perihelion_for_earth_like_orbit() {
    // With ϖ = 102.9° the perihelion is in early January (northern winter). The southern
    // hemisphere then gets more insolation than the northern one at the same latitude.
    let o = orbit(E_EARTH, EPS, VARPI);
    let s_jan = o.state_at_year_fraction(0.0);
    let south = o.daily_mean_insolation_si(-PI / 4.0, s_jan);
    let north = o.daily_mean_insolation_si(PI / 4.0, s_jan);
    assert!(south > north, "south {south} north {north}");
    // Half a year later the order is reversed.
    let s_jul = o.state_at_year_fraction(0.5);
    assert!(
        o.daily_mean_insolation_si(PI / 4.0, s_jul) > o.daily_mean_insolation_si(-PI / 4.0, s_jul)
    );
    // The declination is negative at perihelion and positive at aphelion, within ±ε.
    assert!(s_jan.declination_rad < 0.0 && s_jan.declination_rad.abs() <= EPS);
    assert!(s_jul.declination_rad > 0.0 && s_jul.declination_rad <= EPS);
}

#[test]
fn invalid_parameters_are_rejected() {
    assert!(Orbit::new(Irradiance::new(0.0), 0.0, 0.0, 0.0).is_err());
    assert!(Orbit::new(Irradiance::new(S0), 1.0, 0.0, 0.0).is_err());
    assert!(Orbit::new(Irradiance::new(S0), -0.1, 0.0, 0.0).is_err());
    assert!(Orbit::new(Irradiance::new(S0), 0.0, f64::NAN, 0.0).is_err());
}
