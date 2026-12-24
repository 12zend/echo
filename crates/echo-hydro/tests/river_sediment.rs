//! Sediment and uniform-flow tests (T-0288): Shields number definition, the
//! Meyer-Peter & Müller threshold and exact values, Exner conservation and sign, and
//! the rectangular-channel discharge against the hand value on the card.
//!
//! Test values (not registered parameters): grain density 2650 kg m^-3 (quartz, typical),
//! water 1000 kg m^-3, g = 9.81 m s^-2, grain diameter D = 1 mm, theta_c = 0.047.
//!
//! Terms: PH-10-019, PH-10-029

use echo_core::units::{Acceleration, Density, Length, Pressure, Time};
use echo_hydro::river::RiverError;
use echo_hydro::river::sediment::{exner_step, meyer_peter_muller, shields_number};
use echo_hydro::river::uniform::uniform_discharge_rectangular;
use echo_hydro::shallow_water::{ManningRoughness, UnitDischarge};

#[test]
fn shields_number_of_a_one_pascal_shear_on_a_millimetre_grain() {
    // theta = 1 / (1650 * 9.81 * 1e-3) = 0.061780...
    let theta = shields_number(
        Pressure::new(1.0),
        Density::new(2650.0),
        Density::new(1000.0),
        Acceleration::new(9.81),
        Length::new(1.0e-3),
    )
    .expect("theta");
    let expected = 1.0 / (1650.0 * 9.81 * 1.0e-3);
    assert!((theta - expected).abs() < 1e-14);
    assert!((theta - 0.061780).abs() < 1e-5);
}

#[test]
fn meyer_peter_muller_is_zero_below_threshold_and_exact_at_twice_threshold() {
    let tc = 0.047;
    assert_eq!(meyer_peter_muller(0.03, tc).unwrap(), 0.0);
    assert_eq!(meyer_peter_muller(tc, tc).unwrap(), 0.0);
    // At theta = 2 theta_c: q* = 8 theta_c^(3/2), an exact closed form.
    let q = meyer_peter_muller(2.0 * tc, tc).unwrap();
    assert!((q - 8.0 * tc.powf(1.5)).abs() < 1e-14, "q* {q}");
    // Monotone above the threshold.
    let a = meyer_peter_muller(0.06, tc).unwrap();
    let b = meyer_peter_muller(0.10, tc).unwrap();
    assert!(b > a && a > 0.0);
}

#[test]
fn exner_conserves_sediment_volume_up_to_boundary_fluxes() {
    let n = 10;
    let dx = Length::new(2.0);
    let dt = Time::new(0.5);
    let p = 0.4;
    let mut bed = vec![Length::new(0.0); n];
    // Arbitrary but fixed face fluxes, inflow and outflow not zero.
    let flux: Vec<UnitDischarge<f64>> = (0..=n)
        .map(|k| UnitDischarge::new(1.0e-4 * (1.0 + (k as f64 * 0.7).sin())))
        .collect();
    exner_step(&mut bed, &flux, dx, dt, p).expect("step");
    let stored: f64 = bed.iter().map(|z| z.value() * dx.value()).sum::<f64>() * (1.0 - p);
    let boundary = dt.value() * (flux[0].value() - flux[n].value());
    assert!(
        (stored - boundary).abs() < 1e-14,
        "stored {stored} vs boundary {boundary}"
    );
}

#[test]
fn exner_gives_exact_erosion_for_a_linear_flux_ramp() {
    // q(x) = a x on the faces gives dz/dt = -a / (1 - p) in every cell, exactly.
    let n = 5;
    let dx = 1.5;
    let p = 0.35;
    let a = 2.0e-5;
    let flux: Vec<UnitDischarge<f64>> = (0..=n)
        .map(|k| UnitDischarge::new(a * k as f64 * dx))
        .collect();
    let dt = 100.0;
    let mut bed = vec![Length::new(0.0); n];
    exner_step(&mut bed, &flux, Length::new(dx), Time::new(dt), p).expect("step");
    let expected = -a * dt / (1.0 - p);
    for z in &bed {
        assert!(
            (z.value() - expected).abs() < 1e-15,
            "dz {} vs {expected}",
            z.value()
        );
    }
    // Reversing the ramp reverses the sign (deposition).
    let rev: Vec<UnitDischarge<f64>> = flux
        .iter()
        .map(|q| UnitDischarge::new(-q.value()))
        .collect();
    let mut bed2 = vec![Length::new(0.0); n];
    exner_step(&mut bed2, &rev, Length::new(dx), Time::new(dt), p).expect("step");
    assert!(bed2.iter().all(|z| z.value() > 0.0));
}

#[test]
fn exner_rejects_mismatched_faces() {
    let mut bed = vec![Length::new(0.0); 3];
    let flux = vec![UnitDischarge::new(0.0); 3];
    assert_eq!(
        exner_step(&mut bed, &flux, Length::new(1.0), Time::new(1.0), 0.4),
        Err(RiverError::InvalidGrid)
    );
}

#[test]
fn uniform_discharge_matches_the_card_hand_value() {
    // B = 20 m, y = 2 m, S = 0.001, n = 0.03. A = 40 m^2, R_h = 40/24 = 1.6667 m.
    // Q = (1/0.03) 40 * 1.6667^(2/3) * sqrt(0.001) = 59.27 m^3/s (card: 59.3).
    let q = uniform_discharge_rectangular(
        Length::new(2.0),
        Length::new(20.0),
        0.001,
        ManningRoughness::new(0.03),
    )
    .expect("flow")
    .value();
    assert!((q - 59.27).abs() < 0.02, "Q {q}");
    // Q is inversely proportional to n.
    let q2 = uniform_discharge_rectangular(
        Length::new(2.0),
        Length::new(20.0),
        0.001,
        ManningRoughness::new(0.06),
    )
    .expect("flow")
    .value();
    assert!((q / q2 - 2.0).abs() < 1e-12);
}
