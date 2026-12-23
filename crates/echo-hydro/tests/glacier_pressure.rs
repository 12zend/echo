//! Sea-ice internal pressure and contact force (PH-10-014).

use echo_core::units::{Acceleration, Area, Density, Dimensionless, Length, Pressure};
use echo_hydro::glacier::pressure::{contact_force, hibler_strength, hydrostatic_pressure};

const P_STAR: f64 = 2.75e4; // N m^-2
const C: f64 = 20.0; // dimensionless

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn strength(h: f64, a: f64) -> f64 {
    hibler_strength(
        Pressure::new(P_STAR),
        Dimensionless::new(C),
        Length::new(h),
        Dimensionless::new(a),
    )
    .unwrap()
    .value()
}

#[test]
fn hibler_strength_card_values_limits_and_monotonicity() {
    // Limits: A -> 1 gives P* h; A = 0 gives 0.
    for h in [0.5, 1.0, 2.5] {
        assert!(rel(strength(h, 1.0), P_STAR * h) < 1e-12);
        assert!(strength(h, 0.0) / (P_STAR * h) < 1e-6);
        // Linear in thickness.
        assert!(rel(strength(2.0 * h, 0.8) / strength(h, 0.8), 2.0) < 1e-12);
    }
    // Card numeric examples (h = 1 m):
    assert!(
        rel(strength(1.0, 0.9), 3.72e3) < 1e-3,
        "P(0.9)={}",
        strength(1.0, 0.9)
    );
    assert!(
        rel(strength(1.0, 0.99), 2.25e4) < 1e-3,
        "P(0.99)={}",
        strength(1.0, 0.99)
    );
    // Ratio P(0.99)/P(0.9) = exp(1.8) = 6.0496...
    let ratio = strength(1.0, 0.99) / strength(1.0, 0.9);
    assert!(rel(ratio, 1.8_f64.exp()) < 1e-10, "ratio={ratio}");
    assert!(rel(ratio, 6.05) < 1e-3);
    // Monotonic increase with A.
    let mut previous = 0.0;
    for k in 0..=10 {
        let a = k as f64 / 10.0;
        let p = strength(1.0, a);
        assert!(p >= previous, "not monotone at A={a}");
        previous = p;
    }
    // Zero sensitivity C = 0 gives P* h independent of A.
    let flat = hibler_strength(
        Pressure::new(P_STAR),
        Dimensionless::new(0.0),
        Length::new(1.0),
        Dimensionless::new(0.3),
    )
    .unwrap()
    .value();
    assert!(rel(flat, P_STAR) < 1e-12);
    // Out of range.
    assert!(
        hibler_strength(
            Pressure::new(P_STAR),
            Dimensionless::new(C),
            Length::new(1.0),
            Dimensionless::new(1.1)
        )
        .is_err()
    );
    assert!(
        hibler_strength(
            Pressure::new(P_STAR),
            Dimensionless::new(C),
            Length::new(-0.1),
            Dimensionless::new(0.5)
        )
        .is_err()
    );
}

#[test]
fn contact_force_and_hydrostatic_pressure() {
    let force = contact_force(Pressure::new(1.0e6), Area::new(2.5))
        .unwrap()
        .value();
    assert!(rel(force, 2.5e6) < 1e-12);
    assert!(contact_force(Pressure::new(-1.0), Area::new(1.0)).is_err());
    assert!(contact_force(Pressure::new(1.0), Area::new(-1.0)).is_err());
    let p = hydrostatic_pressure(
        Density::new(1025.0),
        Acceleration::new(9.80665),
        Length::new(10.0),
    )
    .unwrap()
    .value();
    assert!(rel(p, 1025.0 * 9.80665 * 10.0) < 1e-12);
}
