//! Double layer: Debye length against the 0.304 nm / sqrt(I) rule, Gouy–Chapman
//! exact profile and surface charge against a Poisson–Boltzmann finite-difference
//! solution, and grid convergence of the numerical solver.
//!
//! Terms: PH-23-015

use echo_core::units::{InverseLength, Length, Temperature};
use echo_soft::colloid::double_layer::{
    debye_huckel_potential, debye_length, gouy_chapman_potential, gouy_chapman_surface_charge,
    ionic_strength, solve_planar_poisson_boltzmann,
};
use echo_soft::colloid::{MolarConcentration, NumberDensity, Voltage};

const EPS_R: f64 = 78.5;
const T: f64 = 298.15;
const K_B: f64 = 1.380_649e-23;
const E: f64 = 1.602_176_634e-19;
const N_A: f64 = 6.022_140_76e23;
const EPS_0: f64 = 8.854_187_812_8e-12;

fn temperature() -> Temperature {
    Temperature::new(T)
}

#[test]
fn ionic_strength_combines_monovalent_and_polyvalent_species() {
    // 10 mol m^-3 = 0.01 mol L^-1 NaCl -> I = 10 mol m^-3.
    let nacl = ionic_strength(&[
        (MolarConcentration::new(10.0), 1),
        (MolarConcentration::new(10.0), -1),
    ])
    .expect("valid");
    assert!((nacl.value() - 10.0).abs() < 1.0e-12);

    // 1 mol m^-3 CaCl2: c_Ca = 1, c_Cl = 2 -> I = 0.5 (4 + 2) = 3 mol m^-3.
    let cacl2 = ionic_strength(&[
        (MolarConcentration::new(1.0), 2),
        (MolarConcentration::new(2.0), -1),
    ])
    .expect("valid");
    assert!((cacl2.value() - 3.0).abs() < 1.0e-12);
}

#[test]
fn debye_length_matches_0_304_nm_over_root_molarity() {
    // Card rule: lambda_D = 0.304 nm / sqrt(I / mol L^-1) for water at 25 C.
    for &molarity in &[1.0e-3_f64, 1.0e-2, 0.1, 1.0] {
        let i = MolarConcentration::new(molarity * 1000.0);
        let lambda = debye_length(EPS_R, temperature(), i)
            .expect("valid")
            .value();
        let empirical = 0.304e-9 / molarity.sqrt();
        let rel = (lambda - empirical).abs() / empirical;
        assert!(
            rel < 1.0e-3,
            "I = {molarity} mol/L: computed {lambda:e} m vs empirical {empirical:e} m (rel {rel:e})"
        );
    }
    // Independent SI evaluation, I = 1 mol m^-3.
    let lambda = debye_length(EPS_R, temperature(), MolarConcentration::new(1.0))
        .expect("valid")
        .value();
    let eps = EPS_R * EPS_0;
    let expected = (eps * K_B * T / (2.0 * N_A * E * E * 1.0)).sqrt();
    assert!(((lambda - expected) / expected).abs() < 1.0e-12);
}

#[test]
fn gouy_chapman_profile_and_charge_match_poisson_boltzmann() {
    // 0.01 mol L^-1 (= 10 mol m^-3) 1:1 electrolyte.
    let c = 10.0;
    let i = MolarConcentration::new(c);
    let lambda = debye_length(EPS_R, temperature(), i).expect("valid");
    let kappa = InverseLength::new(1.0 / lambda.value());
    let n_ion = NumberDensity::new(N_A * c);
    let domain = Length::new(25.0 * lambda.value());
    let n_grid = 1200;
    let kt_e = K_B * T / E;

    for &psi0 in &[0.025_f64, 0.05, -0.1] {
        let profile = solve_planar_poisson_boltzmann(
            EPS_R,
            temperature(),
            Voltage::new(psi0),
            kappa,
            domain,
            n_grid,
        )
        .expect("valid");
        let sigma_gc = gouy_chapman_surface_charge(EPS_R, temperature(), n_ion, Voltage::new(psi0))
            .expect("valid")
            .value();
        let sigma_pb = profile.surface_charge.value();
        assert!(
            sigma_gc.signum() == psi0.signum() && sigma_pb.signum() == psi0.signum(),
            "psi0 {psi0}: GC {sigma_gc} PB {sigma_pb}"
        );
        let rel_sigma = (sigma_pb - sigma_gc).abs() / sigma_gc.abs();
        assert!(
            rel_sigma < 0.02,
            "psi0 {psi0}: GC charge {sigma_gc:e} vs PB {sigma_pb:e} (rel {rel_sigma:e})"
        );

        // Compare the exact profile at a few interior points against the
        // numerical Poisson–Boltzmann solution (same grid spacing).
        for &fraction in &[0.5_f64, 1.0, 2.0, 4.0] {
            let distance = Length::new(fraction * lambda.value());
            let gc = gouy_chapman_potential(Voltage::new(psi0), kappa, distance, temperature())
                .expect("valid")
                .value();
            let index =
                ((fraction * lambda.value() / domain.value()) * n_grid as f64).round() as usize;
            let pb = profile.potential[index].value();
            let scale = kt_e;
            let diff = (gc - pb).abs() / scale;
            assert!(
                diff < 1.0e-3,
                "psi0 {psi0}, x/lambda {fraction}: GC {gc:e} vs PB {pb:e}, diff/kT {}",
                diff
            );
        }
    }
}

#[test]
fn gouy_chapman_far_field_decays_as_amplitude_times_exp_minus_kappa_x() {
    let c = 100.0;
    let lambda = debye_length(EPS_R, temperature(), MolarConcentration::new(c)).expect("valid");
    let kappa = InverseLength::new(1.0 / lambda.value());
    let psi0 = 0.075;
    let kt_e = K_B * T / E;
    let amplitude = 4.0 * kt_e * (psi0 / (4.0 * kt_e)).tanh();
    let x = Length::new(6.0 * lambda.value());
    let psi = gouy_chapman_potential(Voltage::new(psi0), kappa, x, temperature())
        .expect("valid")
        .value();
    let asymptotic = amplitude * (-6.0_f64).exp();
    assert!(
        ((psi - asymptotic) / asymptotic).abs() < 1.0e-4,
        "psi {psi:e} vs asymptotic {asymptotic:e}"
    );
}

#[test]
fn debye_huckel_is_linearized_poisson_boltzmann_limit() {
    // 1 mV surface potential: |e psi / kT| = 0.039, linear regime.
    let c = 10.0;
    let lambda = debye_length(EPS_R, temperature(), MolarConcentration::new(c)).expect("valid");
    let kappa = InverseLength::new(1.0 / lambda.value());
    let psi0 = 0.001;
    let profile = solve_planar_poisson_boltzmann(
        EPS_R,
        temperature(),
        Voltage::new(psi0),
        kappa,
        Length::new(20.0 * lambda.value()),
        400,
    )
    .expect("valid");
    for &fraction in &[1.0_f64, 2.0, 3.0] {
        let distance = Length::new(fraction * lambda.value());
        let dh = debye_huckel_potential(Voltage::new(psi0), kappa, distance)
            .expect("valid")
            .value();
        let index = (fraction * 400.0 / 20.0).round() as usize;
        let pb = profile.potential[index].value();
        let rel = (pb - dh).abs() / dh;
        assert!(
            rel < 1.0e-2,
            "x/lambda {fraction}: DH {dh:e} PB {pb:e} rel {rel:e}"
        );
    }
    // At one Debye length the linearised potential is psi0 / e.
    let at_lambda = debye_huckel_potential(Voltage::new(psi0), kappa, Length::new(lambda.value()))
        .expect("valid")
        .value();
    assert!(((at_lambda - psi0 / std::f64::consts::E) / psi0).abs() < 1.0e-12);
}

#[test]
fn poisson_boltzmann_grid_convergence_is_second_order() {
    let c = 10.0;
    let lambda = debye_length(EPS_R, temperature(), MolarConcentration::new(c)).expect("valid");
    let kappa = InverseLength::new(1.0 / lambda.value());
    let psi0 = 0.05;
    let domain = Length::new(20.0 * lambda.value());
    let sigma_ref = gouy_chapman_surface_charge(
        EPS_R,
        temperature(),
        NumberDensity::new(N_A * c),
        Voltage::new(psi0),
    )
    .expect("valid")
    .value();

    let err = |n: usize| {
        let profile = solve_planar_poisson_boltzmann(
            EPS_R,
            temperature(),
            Voltage::new(psi0),
            kappa,
            domain,
            n,
        )
        .expect("valid");
        (profile.surface_charge.value() - sigma_ref).abs() / sigma_ref.abs()
    };
    let e200 = err(200);
    let e400 = err(400);
    let e800 = err(800);
    let order1 = (e200 / e400).log2();
    let order2 = (e400 / e800).log2();
    assert!(
        order1 > 1.8 && order2 > 1.8,
        "grid convergence orders {order1:.3} and {order2:.3} (errors {e200:e}, {e400:e}, {e800:e})"
    );
}

#[test]
fn invalid_inputs_return_errors() {
    assert!(debye_length(0.0, temperature(), MolarConcentration::new(10.0)).is_err());
    assert!(debye_length(EPS_R, temperature(), MolarConcentration::new(0.0)).is_err());
    assert!(ionic_strength(&[]).is_err());
    assert!(ionic_strength(&[(MolarConcentration::new(1.0), 0)]).is_err());
    assert!(
        debye_huckel_potential(
            Voltage::new(0.01),
            InverseLength::new(0.0),
            Length::new(1e-9)
        )
        .is_err()
    );
    assert!(
        gouy_chapman_potential(
            Voltage::new(0.01),
            InverseLength::new(1e8),
            Length::new(-1e-9),
            temperature(),
        )
        .is_err()
    );
    assert!(
        solve_planar_poisson_boltzmann(
            EPS_R,
            temperature(),
            Voltage::new(0.01),
            InverseLength::new(1e8),
            Length::new(1e-7),
            2,
        )
        .is_err()
    );
}
