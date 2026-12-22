//! Tests for the astronomical and planetary parameters of T-0072
//! (`params/astro/sun.toml`, `params/astro/earth.toml`, `params/astro/moon.toml`,
//! `params/env/planet.toml`).
//!
//! The expected values are taken from the cited sources (IAU 2015 B3, JPL pages, USNO Circular 179),
//! not from the implementation. The orbit and rotation checks use physical relations (Kepler's
//! third law, `omega * T = 2 pi`) and independent observed values.
//!
//! Terms: PH-18-002, PH-18-054

use std::f64::consts::PI;
use std::path::PathBuf;

use echo_params::Registry;

const AU_M: f64 = 149_597_870_700.0; // IAU 2012 B2 (defined)
const DAY_S: f64 = 86_400.0;
const JULIAN_YEAR_D: f64 = 365.25;

fn registry() -> Registry {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../params");
    Registry::load_dir(&root).unwrap_or_else(|e| panic!("params/ must load: {e}"))
}

fn value(r: &Registry, id: &str) -> f64 {
    r.def(id)
        .unwrap_or_else(|e| panic!("{id} must be registered: {e}"))
        .default
}

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn required_ids_are_registered_with_units() {
    let r = registry();
    let expected = [
        ("astro.sun.gm", "m^3 s^-2"),
        ("astro.sun.luminosity", "W"),
        ("astro.earth.gm", "m^3 s^-2"),
        ("astro.earth.equatorial_radius", "m"),
        ("astro.earth.mean_radius", "m"),
        ("astro.earth.obliquity", "rad"),
        ("astro.earth.semi_major_axis", "m"),
        ("astro.earth.eccentricity", "1"),
        ("astro.earth.perihelion_longitude", "rad"),
        ("astro.moon.gm", "m^3 s^-2"),
        ("astro.moon.mean_radius", "m"),
        ("astro.moon.semi_major_axis", "m"),
        ("astro.moon.eccentricity", "1"),
        ("astro.moon.inclination", "rad"),
        ("env.planet.gm", "m^3 s^-2"),
        ("env.planet.mean_radius", "m"),
        ("env.planet.equatorial_radius", "m"),
        ("env.planet.surface_gravity", "m s^-2"),
        ("env.planet.axial_tilt", "rad"),
        ("env.planet.angular_velocity", "rad s^-1"),
    ];
    for (id, unit) in expected {
        let def = r.def(id).unwrap_or_else(|e| panic!("{id}: {e}"));
        assert_eq!(def.unit_str, unit, "unit of {id}");
    }
}

#[test]
fn solar_values_match_iau_2015_b3() {
    // IAU 2015 B3 Recommendation 3 (arXiv:1510.07674): (GM)_sun^N = 1.327 124 4e20, L_sun^N = 3.828e26.
    let r = registry();
    assert_eq!(value(&r, "astro.sun.gm"), 1.3271244e20);
    assert_eq!(value(&r, "astro.sun.luminosity"), 3.828e26);
}

#[test]
fn solar_luminosity_matches_irradiance_at_one_au() {
    // Independent check: L = 4 pi (1 au)^2 S with the nominal total solar irradiance
    // S_sun^N = 1361 W m^-2 (IAU 2015 B3). S has 4 significant digits, so allow 5e-4.
    let r = registry();
    let l_from_s = 4.0 * PI * AU_M * AU_M * 1361.0;
    assert!(
        rel(value(&r, "astro.sun.luminosity"), l_from_s) < 5e-4,
        "L = {:e}, 4 pi au^2 S = {:e}",
        value(&r, "astro.sun.luminosity"),
        l_from_s
    );
}

#[test]
fn planet_defaults_equal_earth_values() {
    // params/env/planet.toml has no reference syntax, so the values are duplicated.
    // Bit-equal defaults are required.
    let r = registry();
    for (planet, earth) in [
        ("env.planet.gm", "astro.earth.gm"),
        (
            "env.planet.equatorial_radius",
            "astro.earth.equatorial_radius",
        ),
        ("env.planet.mean_radius", "astro.earth.mean_radius"),
        ("env.planet.axial_tilt", "astro.earth.obliquity"),
    ] {
        assert_eq!(
            value(&r, planet).to_bits(),
            value(&r, earth).to_bits(),
            "{planet} must equal {earth}"
        );
    }
}

#[test]
fn surface_gravity_is_gm_over_r_squared() {
    // Derived quantity: g = GM / R_eq^2 (no rotation term). Relative error 1e-12.
    let r = registry();
    let gm = value(&r, "env.planet.gm");
    let radius = value(&r, "env.planet.equatorial_radius");
    let g = value(&r, "env.planet.surface_gravity");
    assert!(
        rel(g, gm / (radius * radius)) < 1e-12,
        "surface_gravity {g} vs GM/R^2 {}",
        gm / (radius * radius)
    );
}

#[test]
fn obliquity_is_iau_2006_value() {
    // IAU 2006 mean obliquity at J2000.0: 84381.406 arcsec (USNO Circular 179, Table 5.1).
    // The old value 84381.448 arcsec is not used.
    let r = registry();
    let expected = (84_381.406_f64 / 3600.0).to_radians();
    assert!(rel(value(&r, "astro.earth.obliquity"), expected) < 1e-12);
    let old = (84_381.448_f64 / 3600.0).to_radians();
    // The old and new values differ by 0.042 arcsec, which is 5e-7 relative.
    assert!(rel(value(&r, "astro.earth.obliquity"), old) > 1e-7);
}

#[test]
fn angular_velocity_is_two_pi_over_sidereal_day() {
    // Sidereal day from JPL phys_par: 0.99726968 d. omega * T = 2 pi.
    let r = registry();
    let t_sidereal = 0.99726968 * DAY_S;
    let omega = value(&r, "env.planet.angular_velocity");
    assert!(rel(omega * t_sidereal, 2.0 * PI) < 1e-12);
}

/// Two-body period of the Earth-Moon barycentre around the Sun, in days.
fn kepler_year_days(gm_sun: f64, gm_earth: f64, gm_moon: f64, a_m: f64) -> f64 {
    2.0 * PI * (a_m.powi(3) / (gm_sun + gm_earth + gm_moon)).sqrt() / DAY_S
}

#[test]
fn sidereal_year_matches_observation_within_two_body_error() {
    // Observed sidereal year (JPL phys_par): 1.0000174 y, taken as Julian years.
    // The two-body estimate is checked against it. The agreement tolerance is 1e-5 relative:
    // the EMB elements (Standish & Williams 1992) are fitted over 1800-2050 AD and the
    // planetary perturbations of the osculating a are of order 1e-6 or more.
    let r = registry();
    let period = kepler_year_days(
        value(&r, "astro.sun.gm"),
        value(&r, "astro.earth.gm"),
        value(&r, "astro.moon.gm"),
        value(&r, "astro.earth.semi_major_axis"),
    );
    let observed = 1.0000174 * JULIAN_YEAR_D;
    assert!(
        rel(period, observed) < 1e-5,
        "two-body period {period:.6} d vs observed {observed:.6} d (relative {:.2e})",
        rel(period, observed)
    );
}

#[test]
fn sidereal_year_test_is_sensitive_to_sun_gm() {
    // The check above must fail when a factor is broken: doubling GM_sun changes the period by
    // 1 - 1/sqrt(2), about 29%.
    let r = registry();
    let broken = kepler_year_days(
        2.0 * value(&r, "astro.sun.gm"),
        value(&r, "astro.earth.gm"),
        value(&r, "astro.moon.gm"),
        value(&r, "astro.earth.semi_major_axis"),
    );
    let observed = 1.0000174 * JULIAN_YEAR_D;
    assert!(rel(broken, observed) > 0.1);
}

#[test]
fn eccentricity_is_dimensionless_and_gm_is_not() {
    let r = registry();
    assert!(r.get_f64("astro.earth.eccentricity").is_ok());
    assert!(r.get_f64("astro.sun.gm").is_err());
}

/// JPL sats/elem (DE405/LE405) mean-element period of the Moon, in days.
const MOON_PERIOD_JPL_D: f64 = 27.322;

/// Two-body period of the Moon around the Earth-Moon system, in days.
fn moon_period_days(gm_earth: f64, gm_moon: f64, a_m: f64) -> f64 {
    2.0 * PI * (a_m.powi(3) / (gm_earth + gm_moon)).sqrt() / DAY_S
}

#[test]
fn moon_mean_values_match_jpl() {
    // Literal values from the JPL pages (sats/phys_par, sats/elem); the registry must hold them.
    let r = registry();
    assert_eq!(value(&r, "astro.moon.mean_radius"), 1737.4e3);
    assert_eq!(value(&r, "astro.moon.semi_major_axis"), 384_400.0e3);
    assert_eq!(value(&r, "astro.moon.eccentricity"), 0.0554);
    assert!(rel(value(&r, "astro.moon.inclination"), 5.16_f64.to_radians()) < 1e-12);
    // GM 4902.800 +/- 0.001 km^3 s^-2 (JPL sats/phys_par, DE440); the registry holds 4902.800118.
    let gm_km = value(&r, "astro.moon.gm") / 1e9;
    assert!((gm_km - 4902.800).abs() <= 0.001, "GM = {gm_km} km^3 s^-2");
}

#[test]
fn moon_two_body_period_matches_jpl_within_0p2_percent() {
    // Two-body period 2 pi sqrt(a^3 / (GM_E + GM_M)) against 27.322 d (JPL mean-element period).
    // The residual is -0.137 %, from the solar perturbation and the mean-element definition.
    // The tolerance is 0.2 %.
    let r = registry();
    let p = moon_period_days(
        value(&r, "astro.earth.gm"),
        value(&r, "astro.moon.gm"),
        value(&r, "astro.moon.semi_major_axis"),
    );
    assert!(
        rel(p, MOON_PERIOD_JPL_D) < 2e-3,
        "two-body period {p:.4} d vs {MOON_PERIOD_JPL_D} d ({:.3} %)",
        100.0 * (p - MOON_PERIOD_JPL_D) / MOON_PERIOD_JPL_D
    );
}

#[test]
fn moon_period_test_is_sensitive_to_lunar_mass() {
    // With the Earth GM alone (no lunar mass) the period is 27.452 d, +0.475 %, outside the tolerance.
    let r = registry();
    let earth_only = moon_period_days(
        value(&r, "astro.earth.gm"),
        0.0,
        value(&r, "astro.moon.semi_major_axis"),
    );
    assert!(rel(earth_only, MOON_PERIOD_JPL_D) > 2e-3);
}
