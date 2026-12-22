//! Tests for the IAPWS R9-97 refractive index of water (`echo_optmat::transparent`).
//!
//! Reference values are Table 3 of the release (IAPWS R9-97, 1997): refractive
//! indices printed to six or seven decimals at fixed temperature and pressure.
//! The density of each state is not given in the release (it comes from IAPWS-95),
//! so each state's density is recovered from the printed index at 0.589 um, and the
//! printed indices at the other two wavelengths must then be reproduced to one unit
//! in the last printed digit (1e-6 at most). That checks the wavelength dependence
//! of the formula against the release, independently of the implementation's code.
//!
//! Terms: PH-08-038

use echo_core::units::{Density, Length, Temperature};
use echo_optmat::transparent::{WaterError, WaterIor};

/// Wavelengths of the three Table 3 columns (um).
const LAMBDA_UM: [f64; 3] = [0.22650, 0.58900, 1.01398];

/// Table 3 of R9-97: `(t / C, p / MPa, [n(0.22650 um), n(0.58900 um), n(1.01398 um)])`.
/// Each pressure column (0.1, 1, 10, 100 MPa) of each temperature is one entry.
const TABLE3: [(f64, f64, [f64; 3]); 16] = [
    (0.0, 0.1, [1.394527, 1.334344, 1.326135]),
    (0.0, 1.0, [1.394711, 1.334494, 1.326279]),
    (0.0, 10.0, [1.396526, 1.335969, 1.327710]),
    (0.0, 100.0, [1.412733, 1.349101, 1.340435]),
    (100.0, 0.1, [1.0002168, 1.0001876, 1.0001837]),
    (100.0, 1.0, [1.375622, 1.318725, 1.311257]),
    (100.0, 10.0, [1.377286, 1.320084, 1.312577]),
    (100.0, 100.0, [1.391983, 1.332057, 1.324202]),
    (200.0, 0.1, [1.0001683, 1.0001456, 1.0001427]),
    (200.0, 1.0, [1.0017754, 1.0015359, 1.0015052]),
    (200.0, 10.0, [1.338299, 1.287891, 1.281529]),
    (200.0, 100.0, [1.359330, 1.305191, 1.298369]),
    (500.0, 0.1, [1.0001008, 1.0000871, 1.0000856]),
    (500.0, 1.0, [1.0010155, 1.0008773, 1.0008619]),
    (500.0, 10.0, [1.0109906, 1.0094939, 1.0093267]),
    (500.0, 100.0, [1.198312, 1.170231, 1.167119]),
];

/// Tolerance of one unit in the last printed digit of the release's table.
const LAST_DIGIT_TOL: f64 = 1.0e-6;

fn water() -> WaterIor {
    WaterIor::load().expect("load water_r97.toml")
}

fn lambda_um(x: f64) -> Length<f64> {
    Length::new(x * 1.0e-6)
}

fn kelvin(t_c: f64) -> Temperature<f64> {
    Temperature::new(t_c + 273.15)
}

fn kg_m3(x: f64) -> Density<f64> {
    Density::new(x)
}

/// Density (kg/m^3) at which the formula gives refractive index `target` at `lambda`.
///
/// `n` increases with density over the bracket used here, so bisection applies.
fn density_for_index(ior: &WaterIor, lambda: f64, t_c: f64, target: f64) -> f64 {
    let f = |rho: f64| {
        ior.refractive_index(lambda_um(lambda), kelvin(t_c), kg_m3(rho))
            .expect("density inside range")
            - target
    };
    let (mut lo, mut hi) = (0.1, 1060.0);
    assert!(
        f(lo) < 0.0 && f(hi) > 0.0,
        "target {target} is not bracketed"
    );
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn table3_states_reproduce_other_wavelengths_to_last_digit() {
    let ior = water();
    let mut worst = 0.0_f64;
    for &(t_c, p_mpa, printed) in &TABLE3 {
        let rho = density_for_index(&ior, LAMBDA_UM[1], t_c, printed[1]);
        for i in [0, 2] {
            let n = ior
                .refractive_index(lambda_um(LAMBDA_UM[i]), kelvin(t_c), kg_m3(rho))
                .expect("inside range");
            let diff = (n - printed[i]).abs();
            worst = worst.max(diff);
            assert!(
                diff <= LAST_DIGIT_TOL,
                "t = {t_c} C, p = {p_mpa} MPa, lambda = {} um: n = {n:.9}, printed {:.9}, rho = {rho:.4} kg/m^3",
                LAMBDA_UM[i],
                printed[i]
            );
        }
    }
    // Reported in the work log: largest deviation over all Table 3 entries checked.
    eprintln!("Table 3 worst |n - printed| over 32 entries: {worst:.3e}");
}

#[test]
fn liquid_water_at_zero_celsius_is_denser_than_steam_at_100c() {
    // Densities recovered from Table 3 are about 1000 kg/m^3 at 0 C and below
    // 1 kg/m^3 for steam at 100 C and 0.1 MPa. This checks the solved densities
    // are on the expected scale, independently of the wavelength check above.
    let ior = water();
    let liquid = density_for_index(&ior, LAMBDA_UM[1], 0.0, 1.334344);
    let steam = density_for_index(&ior, LAMBDA_UM[1], 100.0, 1.0001876);
    assert!((liquid - 999.8).abs() < 1.0, "liquid rho = {liquid}");
    assert!(steam < 1.0 && steam > 0.0, "steam rho = {steam}");
}

#[test]
fn zero_density_gives_unit_index() {
    let ior = water();
    let n = ior
        .refractive_index(lambda_um(0.589), kelvin(20.0), kg_m3(0.0))
        .unwrap();
    assert!((n - 1.0).abs() < 1e-15, "n = {n}");
}

#[test]
fn normal_dispersion_in_the_visible() {
    // At 0 C and liquid density, the index falls with wavelength across the
    // visible (no absorption band there; the formula has no resonance between
    // 0.4 and 0.7 um).
    let ior = water();
    let rho = density_for_index(&ior, LAMBDA_UM[1], 0.0, 1.334344);
    let n_blue = ior
        .refractive_index(lambda_um(0.40), kelvin(0.0), kg_m3(rho))
        .unwrap();
    let n_red = ior
        .refractive_index(lambda_um(0.70), kelvin(0.0), kg_m3(rho))
        .unwrap();
    assert!(n_blue > n_red, "n(0.40) = {n_blue}, n(0.70) = {n_red}");
}

#[test]
fn inputs_outside_the_endorsed_range_are_errors() {
    let ior = water();
    let rho = kg_m3(1000.0);
    let is_range_error =
        |r: Result<f64, WaterError>| matches!(r, Err(WaterError::OutOfRange { .. }));

    // Temperature: -12 C to 500 C.
    assert!(is_range_error(ior.refractive_index(
        lambda_um(0.589),
        kelvin(-12.5),
        rho
    )));
    assert!(is_range_error(ior.refractive_index(
        lambda_um(0.589),
        kelvin(500.5),
        rho
    )));
    // Density: 0 to 1060 kg/m^3.
    assert!(is_range_error(ior.refractive_index(
        lambda_um(0.589),
        kelvin(20.0),
        kg_m3(-1.0)
    )));
    assert!(is_range_error(ior.refractive_index(
        lambda_um(0.589),
        kelvin(20.0),
        kg_m3(1060.5)
    )));
    // Wavelength: 0.2 to 1.1 um.
    assert!(is_range_error(ior.refractive_index(
        lambda_um(0.19),
        kelvin(20.0),
        rho
    )));
    assert!(is_range_error(ior.refractive_index(
        lambda_um(1.11),
        kelvin(20.0),
        rho
    )));
}

#[test]
fn range_endpoints_are_accepted() {
    let ior = water();
    assert!(
        ior.refractive_index(lambda_um(0.2), kelvin(-12.0), kg_m3(1060.0))
            .is_ok()
    );
    assert!(
        ior.refractive_index(lambda_um(1.1), kelvin(500.0), kg_m3(0.0))
            .is_ok()
    );
}
