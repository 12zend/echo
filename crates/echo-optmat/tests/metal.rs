//! Tests for tabulated metal optical constants (`echo_optmat::metal`).
//!
//! Reference values are independent of the implementation: they are the rows of
//! Johnson & Christy (1972) as published in the refractiveindex.info YAML files
//! (CC0 1.0), not values read back from the CSV that the loader parses.

use echo_core::units::Length;
use echo_optmat::fresnel::{self, ComplexIor};
use echo_optmat::metal::{MetalError, MetalIor};

fn um(x: f64) -> Length<f64> {
    Length::new(x * 1.0e-6)
}

fn nm(x: f64) -> Length<f64> {
    Length::new(x * 1.0e-9)
}

/// Normal-incidence unpolarized reflectance from air into the metal.
fn reflectance_from_air(ior: ComplexIor) -> f64 {
    fresnel::energy(ComplexIor::real(1.0), ior, 0.0).reflectance()
}

#[test]
fn table_point_is_reproduced_gold() {
    // Johnson & Christy row: 0.4509 um, n = 1.38, k = 1.914.
    let au = MetalIor::load("Au").expect("load Au");
    let ior = au.ior_at(um(0.4509)).unwrap();
    assert!((ior.n - 1.38).abs() < 1e-12, "n = {}", ior.n);
    assert!((ior.k - 1.914).abs() < 1e-12, "k = {}", ior.k);
}

#[test]
fn table_point_is_reproduced_copper() {
    // Johnson & Christy row: 0.6595 um, n = 0.22, k = 3.747.
    let cu = MetalIor::load("Cu").expect("load Cu");
    let ior = cu.ior_at(um(0.6595)).unwrap();
    assert!((ior.n - 0.22).abs() < 1e-12, "n = {}", ior.n);
    assert!((ior.k - 3.747).abs() < 1e-12, "k = {}", ior.k);
}

#[test]
fn midpoint_is_linear_interpolation_of_table_rows() {
    // Rows 0.4509 (n 1.38, k 1.914) and 0.4714 (n 1.31, k 1.849); midpoint 0.46115 um.
    let au = MetalIor::load("Au").expect("load Au");
    let ior = au.ior_at(um(0.46115)).unwrap();
    assert!((ior.n - 1.345).abs() < 1e-10, "n = {}", ior.n);
    assert!((ior.k - 1.8815).abs() < 1e-10, "k = {}", ior.k);
}

#[test]
fn gold_reflects_less_in_blue_than_red() {
    // Gold's colour comes from the d-band absorption edge near 450 nm.
    let au = MetalIor::load("Au").expect("load Au");
    let r_450 = reflectance_from_air(au.ior_at(nm(450.0)).unwrap());
    let r_650 = reflectance_from_air(au.ior_at(nm(650.0)).unwrap());
    assert!(
        r_450 < r_650,
        "R(450 nm) = {r_450} should be below R(650 nm) = {r_650}"
    );
}

#[test]
fn silver_reflects_at_least_90_percent_across_visible() {
    let ag = MetalIor::load("Ag").expect("load Ag");
    for lambda_nm in (400..=700).step_by(10) {
        let r = reflectance_from_air(ag.ior_at(nm(f64::from(lambda_nm))).unwrap());
        assert!(r >= 0.9, "R({lambda_nm} nm) = {r} < 0.9");
    }
}

#[test]
fn table_range_is_reported_and_enforced() {
    let cu = MetalIor::load("Cu").expect("load Cu");
    let (lo, hi) = cu.range();
    assert!(
        (lo.value() - 0.1879e-6).abs() < 1e-15,
        "lo = {}",
        lo.value()
    );
    assert!((hi.value() - 1.937e-6).abs() < 1e-15, "hi = {}", hi.value());
    // Beyond the tabulated 1.937 um the loader refuses to extrapolate.
    let err = cu.ior_at(um(2.0)).unwrap_err();
    assert!(matches!(err, MetalError::OutOfRange { .. }), "got {err:?}");
}

#[test]
fn invalid_metal_name_is_rejected() {
    let err = MetalIor::load("../Au").unwrap_err();
    assert!(matches!(err, MetalError::InvalidName(_)), "got {err:?}");
}

#[test]
fn malformed_table_is_rejected() {
    let unsorted = "wavelength_um,n,k\n0.5,1.0,1.0\n0.4,1.0,1.0\n";
    let err = MetalIor::from_csv_str("X", unsorted).unwrap_err();
    assert!(
        matches!(err, MetalError::Parse { line: 3, .. }),
        "got {err:?}"
    );
}
