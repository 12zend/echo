//! Tests for Sellmeier dispersion (`echo_optmat::dispersion`).
//!
//! Reference values are independent of the implementation:
//! - N-BK7 n_d = 1.51680 and v_d = 64.17 from the SCHOTT datasheet (rounded),
//! - fused silica n(589.3 nm) from the Malitson (1965) closed form, evaluated
//!   here with the resonance wavelengths written as printed in the paper.

use std::path::PathBuf;

use echo_core::units::Length;
use echo_optmat::dispersion::{Glass, GlassError};

fn glass_path(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/optics/glass")
        .join(file)
}

fn nm(x: f64) -> Length<f64> {
    Length::new(x * 1.0e-9)
}

#[test]
fn n_bk7_matches_datasheet_nd() {
    let g = Glass::load(&glass_path("N-BK7.toml")).expect("load N-BK7");
    let n_d = g.refractive_index(nm(587.5618)).unwrap();
    assert!(
        (n_d - 1.51680).abs() < 1e-5,
        "n_d = {n_d}, datasheet 1.51680"
    );
}

#[test]
fn n_bk7_matches_datasheet_vd() {
    let g = Glass::load(&glass_path("N-BK7.toml")).expect("load N-BK7");
    let v_d = g.abbe_vd().unwrap();
    // Datasheet value 64.17 is rounded to two decimals.
    assert!((v_d - 64.17).abs() < 0.005, "v_d = {v_d}, datasheet 64.17");
}

#[test]
fn fused_silica_matches_malitson_closed_form() {
    let g = Glass::load(&glass_path("fused_silica.toml")).expect("load fused silica");
    let got = g.refractive_index(nm(589.3)).unwrap();

    // Malitson (1965) closed form, resonance terms as printed (micrometres).
    let l2 = 0.5893_f64 * 0.5893;
    let n2 = 1.0
        + 0.6961663 * l2 / (l2 - 0.0684043_f64.powi(2))
        + 0.4079426 * l2 / (l2 - 0.1162414_f64.powi(2))
        + 0.8974794 * l2 / (l2 - 9.896161_f64.powi(2));
    let expected = n2.sqrt();
    assert!(
        (got - expected).abs() < 1e-12,
        "n = {got}, closed form {expected}"
    );
}

#[test]
fn normal_dispersion_in_visible() {
    for file in ["N-BK7.toml", "fused_silica.toml"] {
        let g = Glass::load(&glass_path(file)).expect("load");
        let mut prev = g.refractive_index(nm(400.0)).unwrap();
        for k in 1..=30 {
            let lambda = 400.0 + 10.0 * f64::from(k);
            let n = g.refractive_index(nm(lambda)).unwrap();
            assert!(n < prev, "{file}: dn/dlambda not negative at {lambda} nm");
            prev = n;
        }
    }
}

#[test]
fn out_of_range_is_error() {
    let bk7 = Glass::load(&glass_path("N-BK7.toml")).expect("load N-BK7");
    assert!(matches!(
        bk7.refractive_index(nm(200.0)),
        Err(GlassError::OutOfRange { .. })
    ));
    assert!(bk7.refractive_index(nm(300.0)).is_ok());

    let fs = Glass::load(&glass_path("fused_silica.toml")).expect("load fused silica");
    assert!(matches!(
        fs.refractive_index(nm(200.0)),
        Err(GlassError::OutOfRange { .. })
    ));
    assert!(fs.refractive_index(nm(210.0)).is_ok());
}

#[test]
fn load_reports_missing_file() {
    let err = Glass::load(&glass_path("does_not_exist.toml")).unwrap_err();
    assert!(matches!(err, GlassError::Io(_)));
}

/// Independent check against a tabulated value (lead, wave 01).
///
/// Reference: SPTS / KLA refractive index database, SiO2 (fused silica), citing
/// I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965): n = 1.45704 at 632.8 nm.
/// https://www.spts.com/products/instruments/refractive-index-database/sio2
/// Tolerance 3e-5: the tabulated value has 5 decimals and the Sellmeier fit's
/// residual against Malitson's measurements is of order 1e-5. The original
/// Malitson table itself has not been checked (wave 01 retrospective).
#[test]
fn fused_silica_matches_tabulated_632nm() {
    let g = Glass::load(&glass_path("fused_silica.toml")).expect("load fused silica");
    let n = g.refractive_index(nm(632.8)).expect("in range");
    assert!((n - 1.45704).abs() < 3e-5, "n(632.8 nm) = {n}");
}

// Materials given by a function of wavelength (T-0064 item 6). The water and ice materials are
// built from the data files; their absolute values are checked in tests/transparent*.rs.

use echo_core::units::{Density, Temperature};
use echo_optmat::dispersion::GlassError as GlassErr;
use echo_optmat::transparent::{IceOptics, WaterOptics};

/// A function-valued material returns exactly the function, and is an error outside its range.
#[test]
fn function_glass_returns_the_function_exactly() {
    let glass = Glass::from_function("linear test", [0.4, 0.8], |l| 1.0 + l.value() * 1.0e6);
    for um in [0.41, 0.5, 0.6123, 0.79] {
        let n = glass
            .refractive_index(Length::new(um * 1.0e-6))
            .expect("in range");
        assert_eq!(
            n,
            1.0 + um,
            "value at {um} um is the function's value exactly"
        );
    }
    let outside = glass.refractive_index(Length::new(0.3e-6));
    assert!(matches!(outside, Err(GlassErr::OutOfRange { .. })));
}

/// Liquid water as a `Glass` gives the IAPWS R9-97 index at every wavelength, exactly (no
/// interpolation). Refraction at a water surface therefore depends on the formula alone.
#[test]
fn water_glass_is_the_iapws_index_at_every_wavelength() {
    let water = WaterOptics::load().expect("water data");
    let t = Temperature::new(293.15);
    let rho = Density::new(998.2);
    let glass = water
        .glass_at(t, rho)
        .expect("20 C, 998.2 kg/m3 is endorsed");
    for nm_value in [400.0, 486.1, 550.0, 589.3, 656.3, 700.0] {
        let lambda = nm(nm_value);
        let direct = water.optical_constants_at(lambda, t, rho).expect("range").n;
        let via_glass = glass.refractive_index(lambda).expect("range");
        assert_eq!(via_glass, direct, "{nm_value} nm");
    }
    // Outside the wavelength range of the formula (0.2 to 1.1 um) it is an error.
    assert!(glass.refractive_index(nm(150.0)).is_err());
    // A state outside the endorsed range (above 500 C) is rejected when the glass is built.
    assert!(water.glass_at(Temperature::new(1000.0), rho).is_err());
}

/// Ice Ih as a `Glass` gives the table's index at every wavelength.
#[test]
fn ice_glass_is_the_table_index() {
    let ice = IceOptics::load().expect("ice data");
    let glass = ice.glass().expect("ice glass");
    for um in [0.5, 0.6, 0.7] {
        let lambda = Length::new(um * 1.0e-6);
        let table = ice.optical_constants_at(lambda).expect("range").n;
        assert_eq!(glass.refractive_index(lambda).expect("range"), table);
    }
}

/// Absorption spectra are the tabulated coefficients on the given wavelengths.
#[test]
fn water_absorption_spectrum_matches_the_table_at_the_nodes() {
    let water = WaterOptics::load().expect("water data");
    let lambdas: Vec<Length<f64>> = (0..=8).map(|i| nm(420.0 + 40.0 * f64::from(i))).collect();
    let spectrum = water.absorption_spectrum(&lambdas).expect("spectrum");
    for &lambda in &lambdas {
        let direct = water
            .optical_constants_at(lambda, Temperature::new(293.15), Density::new(998.2))
            .expect("range")
            .absorption
            .value();
        let interp = spectrum.eval(lambda);
        assert!(
            (interp - direct).abs() <= 1e-12 * direct.abs().max(1.0),
            "absorption at {} nm: {interp} vs {direct}",
            lambda.value() * 1e9
        );
    }
}
