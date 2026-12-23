//! Moon image (T-0098): the phase, the bright limb, the magnitude and the hemisphere reversal.
//!
//! Reference values:
//! - JPL Horizons (DE441), observer at the explanatory site 40° N, 0° E, geodetic, quantities
//!   10 (illuminated fraction, %) and 16 (sub-solar position angle, degrees, east of north), at
//!   00:00 UT on 2026 March days, queried on 2026-12-23 with the ICRF reference system. The
//!   Horizons light time and the Moon's topocentric parallax are included there.
//! - ROLO lunar model (Kieffer & Stone 2005, version 311g, Table 4) through
//!   `echo_optmat::regolith::RoloLunarModel`, the reference of the Hapke fit.
//! - The Sun's visual magnitude −26.74 (NASA NSSDC fact sheet), used as the zero point.
//!
//! Terms: PH-18-053

use std::path::Path;
use std::sync::OnceLock;

use echo_cli::atmos;
use echo_cli::moon::{moon_geometry, visual_magnitude};
use echo_core::math::Vec3;
use echo_core::units::{Length, Time};
use echo_cosmos::eclipse::{
    Geodetic, bright_limb_right_component, observer_position_icrs, zenith_icrs,
};
use echo_cosmos::ephemeris::{Body, Ephemeris, j2000_initial_states};
use echo_light::integrator::{SunDisk, angular_radius};
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;
use echo_optmat::regolith::{RoloHapkeTable, RoloLunarModel, phase_function};
use echo_params::ParamSet;

const DAY: f64 = 86_400.0;
/// ΔT used by the explanatory scene (s). A value for the date from the IERS table is an input.
const DELTA_T_S: f64 = 69.2;
/// 1 au (m), IAU 2012.
const AU_M: f64 = 149_597_870_700.0;

/// (day of March 2026, Horizons illuminated fraction in %, Horizons sub-solar PA in degrees).
/// 00:00 UT. Values read from the Horizons output (quantities 10 and 16).
const HORIZONS_MARCH_2026: [(u32, f64, f64); 15] = [
    (1, 92.62318, 289.01),
    (3, 99.74130, 289.38),
    (5, 97.30252, 121.13),
    (7, 86.99098, 116.14),
    (9, 71.47363, 107.80),
    (11, 53.28392, 96.29),
    (13, 34.59515, 83.63),
    (15, 17.61672, 72.78),
    (17, 5.05720, 66.56),
    (20, 1.12214, 236.33),
    (22, 10.97793, 246.17),
    (24, 29.25863, 258.56),
    (26, 51.72727, 273.33),
    (28, 73.37928, 285.41),
    (30, 89.94963, 290.96),
];

fn ephem() -> &'static Ephemeris {
    static EPHEM: OnceLock<Ephemeris> = OnceLock::new();
    EPHEM.get_or_init(|| {
        let states = j2000_initial_states().expect("initial states");
        Ephemeris::integrate(
            &states,
            Time::new(-365.25 * DAY),
            Time::new(28.0 * 365.25 * DAY),
        )
        .expect("integrate")
    })
}

fn params() -> ParamSet {
    let registry = echo_cli::load_registry(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../params"
    )))
    .expect("registry");
    echo_cli::default_params(&registry).expect("defaults")
}

fn site(latitude_deg: f64) -> Geodetic {
    Geodetic {
        latitude_rad: latitude_deg.to_radians(),
        longitude_rad: 0.0,
    }
}

/// TT (s from J2000.0) of 00:00 UT on 2026 March `day`.
fn tt_march_2026(day: u32) -> f64 {
    atmos::j2000_seconds(2026, 3, day, 0, 0, 0.0) + DELTA_T_S
}

/// Solar normal irradiance at 1 au on the sky wavelengths (W m⁻² m⁻¹), from the same Sun model
/// as the moon image.
fn solar_1au(params: &ParamSet) -> Vec<f64> {
    let nm = atmos::sky_wavelengths_nm();
    let model = SunModel::from_params(params).expect("sun model");
    let constants = PlanckConstants::from_params(params).expect("constants");
    let r_sun = params
        .get::<Length>("astro.sun.radius")
        .expect("sun radius");
    let disk = SunDisk::new(
        model,
        constants,
        Vec3::new(0.0, 1.0, 0.0),
        angular_radius(r_sun, Length::new(AU_M)),
    );
    atmos::solar_normal_irradiance(&disk, &nm)
}

/// The illuminated fraction and the bright-limb position angle agree with Horizons on 15 dates
/// of March 2026 (fraction 0.002, position angle 0.5°).
#[test]
fn phase_and_bright_limb_match_horizons_march_2026() {
    let mut worst_k = 0.0_f64;
    let mut worst_pa = 0.0_f64;
    for &(day, illu_pct, pa_deg) in &HORIZONS_MARCH_2026 {
        let geo = moon_geometry(ephem(), site(40.0), 0.0, tt_march_2026(day), DELTA_T_S)
            .expect("geometry");
        let dk = (geo.illuminated_fraction - illu_pct / 100.0).abs();
        worst_k = worst_k.max(dk);
        let mut dpa = (geo.bright_limb_pa_rad.to_degrees() - pa_deg).rem_euclid(360.0);
        if dpa > 180.0 {
            dpa = 360.0 - dpa;
        }
        worst_pa = worst_pa.max(dpa);
        assert!(dk <= 0.002, "March {day}: fraction off by {dk}");
        assert!(dpa <= 0.5, "March {day}: bright-limb PA off by {dpa} deg");
    }
    eprintln!("worst |Δk| = {worst_k:.6}, worst |ΔPA| = {worst_pa:.3} deg");
}

/// Full Moon at the mean distance, phase 0: V ≈ −12.7 outside the atmosphere.
#[test]
fn full_moon_visual_magnitude_near_minus_12_7() {
    let p = params();
    let table = RoloHapkeTable::load().expect("ROLO Hapke table");
    let nm = atmos::sky_wavelengths_nm();
    let e1 = solar_1au(&p);
    let r_moon = p
        .get::<Length>("astro.moon.mean_radius")
        .expect("moon radius")
        .value();
    let a = p
        .get::<Length>("astro.moon.semi_major_axis")
        .expect("moon a")
        .value();
    // g = 0 is outside the ROLO fit range (g >= 1.55 deg): it is an extrapolation, reported only.
    let m0 = visual_magnitude(&table, &nm, &e1, 0.0, a, AU_M, r_moon).expect("magnitude");
    let m2 =
        visual_magnitude(&table, &nm, &e1, 2f64.to_radians(), a, AU_M, r_moon).expect("magnitude");
    eprintln!("mean distance: V(g = 0, extrapolated) = {m0:.3}, V(g = 2 deg) = {m2:.3}");
    assert!((m2 + 12.7).abs() < 0.2, "V at 2 deg = {m2}");
}

/// Quarter Moon: the Hapke disk-integrated reflectance ratio Φ(90°)/Φ(0) at 553.8 nm agrees
/// with the ROLO disk model (within 0.03 mag), and the quarter Moon is 2 to 3.5 mag fainter.
#[test]
fn quarter_moon_ratio_agrees_with_rolo() {
    let table = RoloHapkeTable::load().expect("ROLO Hapke table");
    let rolo = RoloLunarModel::load().expect("ROLO model");
    let band = rolo
        .wavelengths_nm()
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - 553.8).abs().total_cmp(&(b.1 - 553.8).abs()))
        .map(|(i, _)| i)
        .expect("band");
    let p = table.params_at(Length::new(553.8e-9)).expect("params");
    // Reference phase 2 deg: inside the ROLO fit range (g >= 1.55 deg); g = 0 is an extrapolation.
    let phi0 = phase_function(&p, 2f64.to_radians(), 100, 100);
    let phi90 = phase_function(&p, 90f64.to_radians(), 100, 100);
    let dm_hapke = -2.5 * (phi90 / phi0).log10();
    let dm_rolo = -2.5 * (rolo.albedo(band, 90.0) / rolo.albedo(band, 2.0)).log10();
    eprintln!("quarter minus full: Hapke {dm_hapke:.3} mag, ROLO {dm_rolo:.3} mag");
    assert!(
        (dm_hapke - dm_rolo).abs() < 0.03,
        "Hapke {dm_hapke} vs ROLO {dm_rolo}"
    );
    assert!(
        (2.0..3.5).contains(&dm_hapke),
        "quarter minus full = {dm_hapke}"
    );
}

/// The bright limb points to the other side in the northern and the southern hemisphere, at the
/// same instant (the image of the sky seen from the north is upside down from the south).
#[test]
fn bright_limb_side_reverses_between_hemispheres() {
    let t = tt_march_2026(22);
    let sun = ephem()
        .light_time_geocentric_si(Body::Sun, Time::new(t))
        .expect("sun");
    let moon = ephem()
        .light_time_geocentric_si(Body::Moon, Time::new(t))
        .expect("moon");
    let side = |lat: f64| {
        let s = site(lat);
        let o = observer_position_icrs(s, 0.0, Time::new(t), Time::new(DELTA_T_S));
        let z = zenith_icrs(s, Time::new(t), Time::new(DELTA_T_S));
        bright_limb_right_component(sun.map(Length::new), moon.map(Length::new), o, z)
    };
    let north = side(40.0);
    let south = side(-40.0);
    eprintln!("bright-limb right component: north {north:.4}, south {south:.4}");
    assert!(north * south < 0.0, "north {north}, south {south}");
}

/// Earth-light factor at the sub-Earth point with the Earth fully lit from the Moon's side:
/// `G = (2π/3)(R_E/D)²` (Lambert hemisphere, analytic at this geometry).
#[test]
fn earth_light_factor_matches_full_phase_limit() {
    let d = 384_400e3_f64;
    let r_e = 6_371e3_f64;
    let r_m = 1_737.4e3_f64;
    let e_hat = [0.0, 0.0, 1.0];
    let moon = [0.0, 0.0, d];
    // The Sun is behind the Moon as seen from the Earth: the Earth's sunlit side faces the Moon.
    // The normal of the sub-Earth point points towards the Earth, i.e. −e_hat.
    let n_sub_earth = [0.0, 0.0, -1.0];
    let g = echo_cli::moon::earth_light_factor(n_sub_earth, moon, e_hat, r_m, r_e);
    let analytic = 2.0 * std::f64::consts::PI / 3.0 * (r_e / d).powi(2);
    eprintln!("G = {g:.6e}, analytic = {analytic:.6e}");
    // The analytic value ignores the Moon's surface offset (+0.9 %); the midpoint rule with 16 × 32
    // nodes adds about 1 % at the Earth's terminator. The remainder is reported above.
    assert!(
        (g / analytic - 1.0).abs() < 0.03,
        "G = {g}, analytic = {analytic}"
    );
}

/// The air that scatters sunlight is in front of the Moon: a pixel of the unlit disk is as bright
/// as the sky next to it, and never darker (2026-12-23: the disk was drawn as a black hole).
#[test]
fn the_sky_is_in_front_of_the_moon() {
    use echo_cli::moon::composite;
    let sky = 0.37;
    assert_eq!(composite(0.0, 16, 1.0, sky), sky);
    assert_eq!(composite(0.0, 0, 0.0, sky), sky);
    let half = composite(8.0 * 2.0, 8, 0.5, sky);
    assert!((half - (1.0 + sky)).abs() < 1e-15);
}
