//! DLVO potential: van der Waals asymptote, electrostatic repulsion, barrier
//! formation and the Fuchs stability ratio limit W(0) = 1.
//!
//! Terms: PH-23-001, PH-23-002

use echo_core::units::{Energy, InverseLength, Length, Temperature};
use echo_soft::colloid::Voltage;
use echo_soft::colloid::dlvo::{
    DlvoParameters, dlvo_potential, electrostatic_repulsion_energy, stability_ratio_dlvo,
    stability_ratio_fuchs, van_der_waals_energy,
};

const EPS_0: f64 = 8.854_187_812_8e-12;
const EPS_R: f64 = 78.5;
const T: f64 = 298.15;

fn temperature() -> Temperature {
    Temperature::new(T)
}

#[test]
fn van_der_waals_matches_derjaguin_small_separation_and_decays_at_large_separation() {
    let a = Length::new(100.0e-9);
    let hamaker = Energy::new(1.0e-20);
    // For h << a: U -> -A a / (12 h).
    for &ratio in &[1.0e-4_f64, 1.0e-3] {
        let h = Length::new(ratio * a.value());
        let u = van_der_waals_energy(h, a, hamaker).expect("valid").value();
        let asymptotic = -hamaker.value() * a.value() / (12.0 * h.value());
        let rel = (u - asymptotic).abs() / asymptotic.abs();
        assert!(
            rel < 2.0e-2,
            "h/a {ratio}: U {u:e} vs {asymptotic:e} rel {rel:e}"
        );
    }
    // At large separation the energy is negative and falls off rapidly.
    let near = van_der_waals_energy(Length::new(10.0 * a.value()), a, hamaker)
        .expect("valid")
        .value();
    let far = van_der_waals_energy(Length::new(20.0 * a.value()), a, hamaker)
        .expect("valid")
        .value();
    assert!(near < 0.0 && far < 0.0);
    assert!(far.abs() < near.abs(), "near {near:e}, far {far:e}");
    // Contact diverges.
    assert!(
        van_der_waals_energy(Length::new(0.0), a, hamaker)
            .expect("valid")
            .value()
            .is_infinite()
    );
}

#[test]
fn electrostatic_repulsion_has_expected_zero_distance_value_and_decay() {
    let a = Length::new(100.0e-9);
    let psi0 = 0.02;
    let kappa = 1.0e8;
    let u0 = electrostatic_repulsion_energy(
        Length::new(0.0),
        a,
        EPS_R,
        Voltage::new(psi0),
        InverseLength::new(kappa),
        temperature(),
    )
    .expect("valid")
    .value();
    let prefactor = 2.0 * std::f64::consts::PI * EPS_R * EPS_0 * a.value() * psi0 * psi0;
    let expected = prefactor * 2.0_f64.ln();
    assert!(((u0 - expected) / expected).abs() < 1.0e-12);

    // Far field: ln(1 + exp(-k h)) ~ exp(-k h); ratio over one Debye length ~ e^-1.
    let h1 = Length::new(8.0 / kappa);
    let h2 = Length::new(9.0 / kappa);
    let u1 = electrostatic_repulsion_energy(
        h1,
        a,
        EPS_R,
        Voltage::new(psi0),
        InverseLength::new(kappa),
        temperature(),
    )
    .expect("valid")
    .value();
    let u2 = electrostatic_repulsion_energy(
        h2,
        a,
        EPS_R,
        Voltage::new(psi0),
        InverseLength::new(kappa),
        temperature(),
    )
    .expect("valid")
    .value();
    let ratio = u2 / u1;
    let expected_ratio = (-1.0_f64).exp();
    assert!(
        ((ratio - expected_ratio) / expected_ratio).abs() < 2.0e-2,
        "ratio {ratio:e} vs {expected_ratio:e}"
    );

    // Large surface potential is outside the linearised range.
    assert!(
        electrostatic_repulsion_energy(
            h1,
            a,
            EPS_R,
            Voltage::new(0.1),
            InverseLength::new(kappa),
            temperature(),
        )
        .is_err()
    );
}

fn barrier_parameters() -> DlvoParameters {
    DlvoParameters {
        particle_radius: Length::new(100.0e-9),
        hamaker_constant: Energy::new(1.0e-20),
        relative_permittivity: EPS_R,
        surface_potential: Voltage::new(0.02),
        inverse_debye_length: InverseLength::new(1.0e8),
        temperature: temperature(),
    }
}

#[test]
fn dlvo_potential_has_attraction_well_and_repulsive_barrier() {
    let p = barrier_parameters();
    let at_contact = dlvo_potential(Length::new(1.0e-10), &p)
        .expect("valid")
        .value();
    let at_barrier = dlvo_potential(Length::new(5.0e-9), &p)
        .expect("valid")
        .value();
    let far = dlvo_potential(Length::new(1.0e-7), &p)
        .expect("valid")
        .value();
    assert!(
        at_contact < 0.0,
        "close separation should be attractive: {at_contact:e}"
    );
    assert!(
        at_barrier > 0.0,
        "barrier should be positive: {at_barrier:e}"
    );
    assert!(far < 0.0, "far separation should be attractive: {far:e}");
    assert!(
        at_barrier > at_contact && at_barrier > far,
        "barrier is the maximum of these three: {at_contact:e}, {at_barrier:e}, {far:e}"
    );
}

#[test]
fn fuchs_stability_ratio_tends_to_one_for_zero_potential() {
    let a = Length::new(100.0e-9);
    let max_h = Length::new(10.0 * a.value());
    let w = stability_ratio_fuchs(a, temperature(), max_h, |_| Ok(Energy::new(0.0)))
        .expect("valid")
        .value();
    assert!((w - 1.0).abs() < 1.0e-7, "W(0) = {w}");

    // A small repulsive barrier gives W > 1, and W grows with the barrier.
    let p_small = DlvoParameters {
        surface_potential: Voltage::new(0.01),
        ..barrier_parameters()
    };
    let p_medium = DlvoParameters {
        surface_potential: Voltage::new(0.015),
        ..barrier_parameters()
    };
    let p_large = barrier_parameters();
    let max_dlvo = Length::new(1.0e-6);
    let w_small = stability_ratio_dlvo(&p_small, max_dlvo)
        .expect("valid")
        .value();
    let w_medium = stability_ratio_dlvo(&p_medium, max_dlvo)
        .expect("valid")
        .value();
    let w_large = stability_ratio_dlvo(&p_large, max_dlvo)
        .expect("valid")
        .value();
    assert!(
        w_small > 1.0 && w_medium > w_small && w_large > w_medium,
        "W values {w_small:e}, {w_medium:e}, {w_large:e}"
    );

    // Lower salt (smaller kappa) widens the barrier and increases W.
    let p_low_salt = DlvoParameters {
        inverse_debye_length: InverseLength::new(3.0e7),
        ..barrier_parameters()
    };
    let w_low_salt = stability_ratio_dlvo(&p_low_salt, Length::new(2.0e-6))
        .expect("valid")
        .value();
    assert!(
        w_low_salt > w_large,
        "low salt W {w_low_salt:e} vs {w_large:e}"
    );
}

#[test]
fn invalid_inputs_return_errors() {
    let a = Length::new(100.0e-9);
    let t = temperature();
    assert!(van_der_waals_energy(Length::new(-1.0e-9), a, Energy::new(1e-20)).is_err());
    assert!(van_der_waals_energy(Length::new(1e-9), Length::new(0.0), Energy::new(1e-20)).is_err());
    assert!(
        stability_ratio_fuchs(a, t, Length::new(1e-6), |_| Ok(Energy::new(0.0)))
            .expect("valid")
            .value()
            .is_finite()
    );
    assert!(
        stability_ratio_fuchs(a, Temperature::new(0.0), Length::new(1e-6), |_| Ok(
            Energy::new(0.0)
        ))
        .is_err()
    );
    assert!(
        electrostatic_repulsion_energy(
            Length::new(1e-9),
            a,
            0.0,
            Voltage::new(0.01),
            InverseLength::new(1e8),
            t,
        )
        .is_err()
    );
}
