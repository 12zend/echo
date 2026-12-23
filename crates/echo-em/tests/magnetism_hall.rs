//! Tests for the Hall effect and the single-carrier Drude model (PH-07-039).

use echo_core::units::{ElectricCharge, ElectricCurrent, Length, Mass, Time};
use echo_em::magnetism::transport::{DrudeModel, hall_coefficient, hall_voltage};
use echo_em::magnetism::{MagneticFluxDensity, MagnetismError};
use echo_em::plasma::NumberDensity;
use echo_em::plasma::constants::{ELECTRON_MASS, ELEMENTARY_CHARGE};

/// Copper free-electron values from the card: R_H = -7.37e-11 m^3/C and
/// V_H = 73.7 nV for I = 1 A, B = 1 T, t = 1 mm.
#[test]
fn copper_hall_coefficient_and_voltage_match_card_values() {
    let n = NumberDensity::new(8.47e28);
    let q = ElectricCharge::new(-ELEMENTARY_CHARGE);
    let rh = hall_coefficient(n, q).expect("R_H");
    assert!(
        (rh.value() - (-7.37e-11)).abs() / 7.37e-11 < 1e-3,
        "R_H = {}",
        rh.value()
    );
    let vh = hall_voltage(
        ElectricCurrent::new(1.0),
        MagneticFluxDensity::new(1.0),
        Length::new(1.0e-3),
        n,
        q,
    )
    .expect("V_H");
    assert!(
        (vh.value() - 7.37e-8).abs() / 7.37e-8 < 1e-3,
        "V_H = {}",
        vh.value()
    );
    // Hand calculation 1/(n e).
    let expect = 1.0 / (n.value() * ELEMENTARY_CHARGE);
    println!(
        "hall: R_H={:.6e} m^3/C, V_H={:.6e} V",
        rh.value(),
        vh.value()
    );
    assert!((rh.value() + expect).abs() / expect < 1e-12);
}

/// Sign reversal between electrons and holes, and rejection of zero charge/density.
#[test]
fn hall_sign_reverses_and_invalid_inputs_are_rejected() {
    let n = NumberDensity::new(5.0e24);
    let re = hall_coefficient(n, ElectricCharge::new(-ELEMENTARY_CHARGE)).expect("electron");
    let rh = hall_coefficient(n, ElectricCharge::new(ELEMENTARY_CHARGE)).expect("hole");
    assert!(re.value() < 0.0 && rh.value() > 0.0);
    assert!((re.value() + rh.value()).abs() / rh.value() < 1e-15);
    assert!(matches!(
        hall_coefficient(
            NumberDensity::new(0.0),
            ElectricCharge::new(ELEMENTARY_CHARGE)
        ),
        Err(MagnetismError::InvalidParameter(_))
    ));
    assert!(matches!(
        hall_coefficient(n, ElectricCharge::new(0.0)),
        Err(MagnetismError::InvalidParameter(_))
    ));
}

/// Single-carrier Drude tensor: longitudinal resistivity is independent of B,
/// the Hall resistivity is linear in B with rho_yx / B = R_H, and rho * sigma = I.
#[test]
fn drude_tensor_has_zero_magnetoresistance_and_correct_hall_resistivity() {
    let n = NumberDensity::new(8.47e28);
    let q = ElectricCharge::new(-ELEMENTARY_CHARGE);
    let tau = Time::new(2.5e-14);
    let mass = Mass::new(ELECTRON_MASS);
    let drude = DrudeModel::new(n, q, tau, mass).expect("drude");
    let rho0 = drude.resistivity_tensor(MagneticFluxDensity::new(0.0))[0][0].value();
    let sigma0 = drude.zero_field_conductivity().value();
    assert!((rho0 * sigma0 - 1.0).abs() < 1e-12);
    let rh = hall_coefficient(n, q).expect("R_H").value();
    for b in [0.5, 1.0, 5.0, 10.0] {
        let field = MagneticFluxDensity::new(b);
        let rho = drude.resistivity_tensor(field);
        let sigma = drude.conductivity_tensor(field);
        assert!(
            (rho[0][0].value() - rho0).abs() / rho0 < 1e-12,
            "rho_xx changed at B={b}"
        );
        assert!((rho[1][1].value() - rho0).abs() / rho0 < 1e-12);
        // rho_yx / B = R_H (same value as the direct formula, not coincidence of signs).
        let rh_from_tensor = rho[1][0].value() / b;
        assert!(
            (rh_from_tensor - rh).abs() / rh.abs() < 1e-12,
            "B={b}: {rh_from_tensor} vs {rh}"
        );
        // Check matrix product rho * sigma = identity.
        let xx = rho[0][0].value() * sigma[0][0].value() + rho[0][1].value() * sigma[1][0].value();
        let xy = rho[0][0].value() * sigma[0][1].value() + rho[0][1].value() * sigma[1][1].value();
        let yx = rho[1][0].value() * sigma[0][0].value() + rho[1][1].value() * sigma[1][0].value();
        let yy = rho[1][0].value() * sigma[0][1].value() + rho[1][1].value() * sigma[1][1].value();
        assert!((xx - 1.0).abs() < 1e-12);
        assert!((yy - 1.0).abs() < 1e-12);
        assert!(xy.abs() < 1e-12 && yx.abs() < 1e-12);
    }
}
