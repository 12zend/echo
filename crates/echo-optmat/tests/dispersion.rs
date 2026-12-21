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
