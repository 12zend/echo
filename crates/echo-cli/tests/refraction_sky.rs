//! Tests of the refraction of the physical sky (T-0089): the apparent Sun, the refracted direct
//! sunlight, and the disk's direction.
//!
//! References are independent of the code:
//! - the horizon refraction of about 34′ to 36′ (Auer & Standish 2000, Table 2; the value at
//!   apparent altitude 0 is 2189.4″ in the echo-light tests), so a Sun at true altitude −0.5°
//!   has an apparent altitude of about +0.09°;
//! - the geometric horizon: a ray from the ground below the lowest escaping ray cannot reach the
//!   observer, so a Sun at −2° gives no direct light.

use echo_cli::atmos::{
    self, REFRACTION_REFERENCE_NM, SunGeometry, atmosphere_model, ground_transmittance,
    ground_transmittance_refracted, spectral_atmospheres, sun_disk_direction,
};
use echo_cli::{default_params, load_registry};
use echo_core::math::Vec3;
use echo_core::units::Length;

fn repo() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A Sun at true altitude `deg` in the azimuth of the world `+x` axis. Only the altitude and the
/// direction enter the refraction; the other fields are not used by the functions under test.
fn sun_at(deg: f64) -> SunGeometry {
    let h = deg.to_radians();
    SunGeometry {
        altitude_rad: h,
        compass_azimuth_rad: 0.0,
        direction: Vec3::new(h.cos(), h.sin(), 0.0),
        tt_seconds_j2000: 0.0,
        distance: Length::new(1.495_978_707e11),
    }
}

/// Index of the 550 nm node in the sky table's wavelength grid.
fn index_550() -> usize {
    atmos::sky_wavelengths_nm()
        .iter()
        .position(|&nm| (nm - 550.0).abs() < 1e-9)
        .expect("550 nm is on the sky grid")
}

fn model() -> atmos::AtmosphereModel {
    let registry = load_registry(&repo().join("params")).expect("params");
    let params = default_params(&registry).expect("defaults");
    atmosphere_model(&params).expect("atmosphere model")
}

/// A Sun 0.5° below the geometric horizon is seen above it (apparent altitude about +0.09°), so
/// its disk is visible and it sends direct light, which the straight-line model blocks.
#[test]
fn sun_half_degree_below_the_horizon_is_seen_and_transmits() {
    let model = model();
    let sun = sun_at(-0.5);
    let apparent = atmos::apparent_sun_altitude(&model, &sun, REFRACTION_REFERENCE_NM * 1e-9)
        .expect("apparent")
        .expect("a ray escapes");
    let apparent_deg = apparent.to_degrees();
    eprintln!(
        "true −0.5°: apparent {apparent_deg:.4}°, refraction {:.4}°",
        apparent_deg + 0.5
    );
    assert!(
        apparent > 0.0,
        "apparent altitude {apparent_deg}° is not positive"
    );
    // The refraction near the horizon of the standard atmosphere is 33′ to 36.5′ (0.55° to 0.61°):
    // 36.5′ is Auer & Standish (2000) at 0 °C and 760 mmHg; the US1976 column at 15 °C gives about
    // 33′. The refraction at apparent +0.04° is slightly below its value at 0°.
    assert!(
        (0.5..0.61).contains(&(apparent_deg + 0.5)),
        "refraction {:.4}° outside the standard range",
        apparent_deg + 0.5
    );

    let spectral = spectral_atmospheres(&model).expect("spectral");
    let curved = ground_transmittance_refracted(&model, &spectral, &sun).expect("curved");
    let straight = ground_transmittance(&spectral, model.radius_m, sun.direction);
    let i550 = index_550();
    eprintln!(
        "true −0.5°: T(550 nm) curved {:.6e}, straight {:.6e}",
        curved[i550], straight[i550]
    );
    assert_eq!(
        straight[i550], 0.0,
        "the straight-line model blocks the Sun"
    );
    assert!(curved[i550] > 0.0, "the refracted ray reaches the ground");
}

/// A Sun 2° below the horizon has no escaping ray: no apparent position, no direct light, and the
/// disk keeps the true direction (the same as without refraction).
#[test]
fn sun_below_the_escaping_limit_gives_no_direct_light() {
    let model = model();
    let sun = sun_at(-2.0);
    assert!(
        atmos::apparent_sun_altitude(&model, &sun, REFRACTION_REFERENCE_NM * 1e-9)
            .expect("apparent")
            .is_none()
    );
    let spectral = spectral_atmospheres(&model).expect("spectral");
    let curved = ground_transmittance_refracted(&model, &spectral, &sun).expect("curved");
    assert!(curved.iter().all(|&t| t == 0.0));
    let dir = sun_disk_direction(&model, &sun, true).expect("direction");
    assert_eq!(dir, sun.direction);
}

/// Without refraction the disk's direction is the true one, bit for bit.
#[test]
fn disk_direction_without_refraction_is_the_true_direction() {
    let model = model();
    for &deg in &[-0.5, 0.0, 10.0, 60.0] {
        let sun = sun_at(deg);
        let dir = sun_disk_direction(&model, &sun, false).expect("direction");
        assert_eq!(dir.x.to_bits(), sun.direction.x.to_bits(), "x at {deg}°");
        assert_eq!(dir.y.to_bits(), sun.direction.y.to_bits(), "y at {deg}°");
        assert_eq!(dir.z.to_bits(), sun.direction.z.to_bits(), "z at {deg}°");
    }
}

/// With refraction the apparent direction is above the true one by the refraction at 550 nm,
/// and keeps its azimuth. Reference: Auer & Standish (2000) Table 2 gives 34.77″ at true altitude
/// 60° for 0 °C and 760 mmHg. The US1976 column is at 288.15 K and 101 325 Pa. At a fixed shape the
/// refraction at 60° scales with the density, so the reference is 34.77″ × 273.15/288.15 = 32.96″.
/// The residual is the dispersion (550 nm against the 589 nm of the table), printed.
#[test]
fn apparent_direction_keeps_azimuth_and_is_raised_by_the_refraction() {
    let model = model();
    let sun = sun_at(60.0);
    let dir = sun_disk_direction(&model, &sun, true).expect("direction");
    let apparent = dir.y.asin();
    let shift_arcsec = (apparent - sun.altitude_rad).to_degrees() * 3600.0;
    let reference = 34.77 * 273.15 / 288.15;
    eprintln!(
        "60°: apparent direction shift {shift_arcsec:.3}″, density-scaled table {reference:.3}″, diff {:+.3}″",
        shift_arcsec - reference
    );
    assert!(
        (shift_arcsec - reference).abs() < 0.2,
        "shift {shift_arcsec}″ against {reference}″"
    );
    // The azimuth (the ratio z/x) is unchanged.
    assert!(dir.z.abs() < 1e-15, "azimuth changed: z = {}", dir.z);
    assert!(dir.x > 0.0);
}

/// Above the horizon the refracted and the straight-line transmittances differ only by the
/// change of the air mass from the apparent altitude (about 1.7′ at 30°). The difference of ln T
/// at 550 nm is printed and bounded by 10⁻³ (estimate: τ · cot h · δh ≈ 10⁻⁴).
#[test]
fn refracted_transmittance_is_close_to_straight_above_the_horizon() {
    let model = model();
    let spectral = spectral_atmospheres(&model).expect("spectral");
    let i550 = index_550();
    for &deg in &[30.0, 60.0] {
        let sun = sun_at(deg);
        let curved = ground_transmittance_refracted(&model, &spectral, &sun).expect("curved");
        let straight = ground_transmittance(&spectral, model.radius_m, sun.direction);
        let diff = (curved[i550].ln() - straight[i550].ln()).abs();
        eprintln!(
            "{deg}°: ln T(550 nm) curved {:.9}, straight {:.9}, |diff| {diff:.3e}",
            curved[i550].ln(),
            straight[i550].ln()
        );
        assert!(diff < 1e-3, "{deg}°: |Δ ln T| = {diff:e}");
    }
}

/// The scene key `[atmosphere] refraction` defaults to the real atmosphere (`true`) and can be
/// switched off.
#[test]
fn scene_key_defaults_to_the_real_refraction() {
    let base = "model = \"us1976\"\nground_albedo = 0.2\npaths = 10\nseed = 1\n";
    let on: echo_cli::config::AtmosphereSection = toml::from_str(base).expect("default");
    assert!(on.refraction);
    let off: echo_cli::config::AtmosphereSection =
        toml::from_str(&format!("{base}refraction = false\n")).expect("off");
    assert!(!off.refraction);
}
