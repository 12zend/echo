//! Model tests of T-0332 (quantum mechanics).
//!
//! Terms: PH-02-012, PH-02-013, PH-02-014, PH-02-015, PH-02-016, PH-02-017, PH-02-018,
//! PH-02-019, PH-02-020, PH-02-021, PH-02-035, PH-02-036

use echo_core::units::{AngularMomentum, ElectricCharge, Energy, Length, Mass, Temperature, Time};
use echo_micro::quantum as qm;

const HBAR: f64 = 1.054_571_817_646_156e-34;
const M_E: f64 = 9.109_383_713_9e-31;
const E_CHARGE: f64 = 1.602_176_634e-19;
const K_B: f64 = 1.380_649e-23;
const H: f64 = 6.626_070_15e-34;
const C: f64 = 299_792_458.0;
const SIGMA_SB: f64 = 5.670_374_419_184e-8;

fn hbar() -> AngularMomentum {
    AngularMomentum::new(HBAR)
}
fn me() -> Mass {
    Mass::new(M_E)
}
fn e_charge() -> ElectricCharge {
    ElectricCharge::new(E_CHARGE)
}

#[test]
fn box_levels_follow_the_analytic_formula_and_second_order_convergence() {
    let width = Length::new(1.0e-9);
    let e1 = qm::box_energy_level(1, me(), width, hbar()).value();
    let analytic =
        std::f64::consts::PI.powi(2) * HBAR * HBAR / (2.0 * M_E * width.value() * width.value());
    assert!((e1 - analytic).abs() / analytic < 1e-14);

    let n200 = qm::box_eigenvalue_numeric(1, 200, me(), width, hbar())
        .unwrap()
        .value();
    let n400 = qm::box_eigenvalue_numeric(1, 400, me(), width, hbar())
        .unwrap()
        .value();
    let err200 = (n200 - analytic).abs();
    let err400 = (n400 - analytic).abs();
    assert!(err400 / analytic < 3e-5, "FD error {}", err400 / analytic);
    let ratio = err200 / err400;
    assert!(
        (ratio - 4.0).abs() < 0.3,
        "second-order ratio {ratio} (errors {err200:e}, {err400:e})"
    );
    // Higher levels: E_2 / E_1 = 4.
    let n2 = qm::box_eigenvalue_numeric(2, 400, me(), width, hbar())
        .unwrap()
        .value();
    assert!(((n2 / n400) - 4.0).abs() < 1e-4);
}

#[test]
fn crank_nicolson_preserves_norm_and_matches_analytic_phases() {
    let width = Length::new(1.0e-9);
    let nx = 200usize;
    let dx = Length::new(width.value() / (nx as f64 + 1.0));
    let mut phi1 = Vec::new();
    let mut phi2 = Vec::new();
    for i in 0..nx {
        let x = Length::new((i as f64 + 1.0) * dx.value());
        phi1.push(qm::Complex::new(qm::box_wavefunction(1, x, width), 0.0));
        phi2.push(qm::Complex::new(qm::box_wavefunction(2, x, width), 0.0));
    }
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let mut state: Vec<qm::Complex> = (0..nx).map(|i| (phi1[i] + phi2[i]).scale(s)).collect();
    let norm0 = qm::norm_squared(&state, dx).sqrt();
    for value in &mut state {
        *value = value.scale(1.0 / norm0);
    }
    let e1 = qm::box_energy_level(1, me(), width, hbar()).value();
    let e2 = qm::box_energy_level(2, me(), width, hbar()).value();
    let t = 0.5 * std::f64::consts::PI * HBAR / (e2 - e1);
    let steps = 80usize;
    let dt = Time::new(t / steps as f64);
    let potential = vec![0.0; nx];
    let evolved =
        qm::crank_nicolson_evolve(&state, &potential, me(), dx, dt, hbar(), steps).unwrap();
    assert!((qm::norm_squared(&evolved, dx) - 1.0).abs() < 1e-10);
    let analytic: Vec<qm::Complex> = (0..nx)
        .map(|i| {
            let p1 = qm::Complex::new((-e1 * t / HBAR).cos(), (-e1 * t / HBAR).sin());
            let p2 = qm::Complex::new((-e2 * t / HBAR).cos(), (-e2 * t / HBAR).sin());
            (phi1[i] * p1 + phi2[i] * p2).scale(s / norm0)
        })
        .collect();
    let overlap = qm::inner_product(&analytic, &evolved, dx).norm2();
    assert!(overlap > 0.9999, "overlap {overlap}");
}

#[test]
fn barrier_rk4_matches_exact_and_conserves_probability() {
    let energy = Energy::new(1.0 * E_CHARGE);
    let barrier = Energy::new(2.0 * E_CHARGE);
    let width = Length::new(1.0e-9);
    let result = qm::barrier_scattering_rk4(energy, barrier, width, me(), hbar(), 800).unwrap();
    let exact = qm::barrier_transmission_exact(energy, barrier, width, me(), hbar()).unwrap();
    let t = result.transmission.value();
    let r = result.reflection.value();
    assert!((t - exact).abs() / exact < 1e-6, "T={t:e} exact={exact:e}");
    assert!((t + r - 1.0).abs() < 1e-10);
    assert!((exact - 1.419e-4).abs() / 1.419e-4 < 0.02);
    // Over-barrier case should also approach T = 1.
    let high =
        qm::barrier_transmission_exact(Energy::new(5.0 * E_CHARGE), barrier, width, me(), hbar())
            .unwrap();
    assert!(high > 0.5 && high <= 1.0);
    assert!(
        qm::barrier_transmission_exact(Energy::new(0.0), barrier, width, me(), hbar()).is_err()
    );
}

#[test]
fn uncertainty_product_is_planck_over_two_for_gaussian_and_above_for_box() {
    let h = hbar();
    for sigma in [4.0e-11, 1.0e-10, 4.0e-10] {
        let n = 2048usize;
        let dx = Length::new(128.0 * sigma / n as f64);
        let state: Vec<qm::Complex> = (0..n)
            .map(|i| {
                let x = (i as f64 - n as f64 / 2.0) * dx.value();
                qm::gaussian_wavepacket(x, 0.0, sigma, 0.0)
            })
            .collect();
        let (dx_num, dp_num) = qm::wavefunction_moments(&state, dx, h).unwrap();
        let ratio = dx_num.value() * dp_num.value() / (0.5 * HBAR);
        assert!((ratio - 1.0).abs() < 1e-4, "sigma={sigma}: ratio {ratio}");
    }
    let n = 2048usize;
    let l = 2.0e-9;
    let dx = Length::new(l / n as f64);
    let box_state: Vec<qm::Complex> = (0..n)
        .map(|i| {
            let x = Length::new(l * i as f64 / n as f64);
            qm::Complex::new(qm::box_wavefunction(1, x, Length::new(l)), 0.0)
        })
        .collect();
    let (bx, bp) = qm::wavefunction_moments(&box_state, dx, h).unwrap();
    let ratio = bx.value() * bp.value() / (0.5 * HBAR);
    let pi = std::f64::consts::PI;
    let expected = 2.0 * pi * (1.0 / 12.0 - 1.0 / (2.0 * pi * pi)).sqrt();
    assert!(
        (ratio - expected).abs() / expected < 1e-3,
        "box ratio {ratio} expected {expected}"
    );
    assert!(ratio >= 1.0);
}

#[test]
fn qubit_and_spin_models_agree_with_closed_forms() {
    let phase = std::f64::consts::FRAC_PI_3;
    let state = qm::qubit_plus_phase(phase);
    let basis = qm::qubit_plus_basis();
    let prob = qm::born_probability(&state, &basis);
    assert!((prob - 0.75).abs() < 1e-12);
    assert!((state[0].norm2() + state[1].norm2() - 1.0).abs() < 1e-15);

    let omega = qm::spin_precession_frequency(qm::ELECTRON_G_FACTOR, 1.0, e_charge(), me()).value();
    assert!((omega - 1.760_859e11).abs() / 1.760_859e11 < 1e-4);
    let splitting =
        qm::spin_zeeman_splitting(qm::ELECTRON_G_FACTOR, 1.0, e_charge(), me(), hbar()).value();
    assert!((splitting / E_CHARGE - 1.159e-4).abs() / 1.159e-4 < 1e-3);
    let path = qm::spin_evolve_rk4(
        [qm::Complex::new(1.0, 0.0), qm::Complex::ZERO],
        qm::ELECTRON_G_FACTOR,
        1.0,
        e_charge(),
        me(),
        Time::new(2.0e-14),
        4000,
    )
    .unwrap();
    for s in &path {
        assert!((s[0].norm2() + s[1].norm2() - 1.0).abs() < 1e-10);
    }
    let expected_z = (omega * 4000.0 * 2.0e-14).cos();
    let z = qm::spin_z_expectation(path[4000]);
    assert!((z - expected_z).abs() < 1e-6, "z={z} expected={expected_z}");
}

#[test]
fn singlet_entanglement_probabilities_entropy_and_chsh() {
    let state = qm::singlet_state();
    let probs = qm::joint_probabilities(&state, 0.0, 0.0).unwrap();
    assert!(probs[0][0] < 1e-12 && probs[1][1] < 1e-12);
    assert!((probs[0][1] - 0.5).abs() < 1e-12 && (probs[1][0] - 0.5).abs() < 1e-12);

    let pi = std::f64::consts::PI;
    let a = 0.0;
    let a_p = std::f64::consts::FRAC_PI_2;
    let b = pi / 4.0;
    let b_p = 3.0 * pi / 4.0;
    let corr = |x: f64, y: f64| {
        let p = qm::joint_probabilities(&state, x, y).unwrap();
        p[0][0] - p[0][1] - p[1][0] + p[1][1]
    };
    let chsh = corr(a, b) - corr(a, b_p) + corr(a_p, b) + corr(a_p, b_p);
    assert!((chsh.abs() - 2.0 * 2.0_f64.sqrt()).abs() < 1e-12);
    assert!((corr(0.3, 0.3) + 1.0).abs() < 1e-12);

    let rho_a = qm::reduced_density_a(&state);
    let entropy = qm::von_neumann_entropy_2x2(&rho_a).unwrap();
    assert!((entropy - 2.0_f64.ln()).abs() < 1e-12);
    assert!((qm::purity_2x2(&rho_a) - 0.5).abs() < 1e-12);

    let mixed = qm::pure_plus_density();
    let path = qm::evolve_phase_damping_rk4(&mixed, 1.0e9, Time::new(3.0e-9 / 300.0), 300).unwrap();
    let last = path[300];
    let expected = 0.5 * (-3.0_f64).exp();
    assert!((last.rho[0][1].re - expected).abs() / expected < 1e-6);
    for state in &path {
        assert!((qm::trace_density(state) - 1.0).abs() < 1e-10);
    }
}

#[test]
fn statistics_and_pauli_properties_match_independent_integrals() {
    let n = 8.47e28;
    let m = me();
    let h = hbar();
    let ef_num = qm::fermi_energy_numeric(n, m, h).unwrap().value();
    let ef_analytic = HBAR * HBAR / (2.0 * M_E)
        * (3.0 * std::f64::consts::PI * std::f64::consts::PI * n).powf(2.0 / 3.0);
    assert!((ef_num - ef_analytic).abs() / ef_analytic < 1e-4);
    assert!((ef_analytic / E_CHARGE - 7.04).abs() < 0.1);

    let temp = Temperature::new(300.0);
    let mu = qm::fermi_mu_numeric(n, m, h, temp, K_B).unwrap().value();
    let kt = K_B * 300.0;
    let mu_sommerfeld = ef_analytic - std::f64::consts::PI.powi(2) / 12.0 * kt * kt / ef_analytic;
    assert!(
        (mu - mu_sommerfeld).abs() / E_CHARGE < 1e-3,
        "mu diff {} eV",
        (mu - mu_sommerfeld).abs() / E_CHARGE
    );
    assert!((qm::fermi_dirac(Energy::new(mu), Energy::new(mu), temp, K_B) - 0.5).abs() < 1e-15);
    assert!(qm::fermi_dirac(Energy::new(0.0), Energy::new(mu), temp, K_B) <= 1.0);

    let p_num = qm::fermi_pressure_numeric(n, m, h).unwrap().value();
    let p_analytic = 0.4 * n * ef_analytic;
    assert!((p_num - p_analytic).abs() / p_analytic < 1e-6);

    let t_b = 5000.0;
    let bose = qm::bose_einstein(
        Energy::new(2.0 * E_CHARGE),
        Energy::new(0.0),
        Temperature::new(t_b),
        K_B,
    )
    .unwrap();
    assert!((bose / 9.732e-3 - 1.0).abs() < 1e-3);
    let u = qm::planck_energy_density_numeric(Temperature::new(t_b), K_B, H, C).unwrap();
    let u_expected = 4.0 * SIGMA_SB * t_b.powi(4) / C;
    assert!(
        (u - u_expected).abs() / u_expected < 1e-4,
        "u rel {}",
        (u - u_expected).abs() / u_expected
    );
    assert!(
        qm::bose_einstein(
            Energy::new(0.0),
            Energy::new(0.0),
            Temperature::new(300.0),
            K_B
        )
        .is_err()
    );
}

#[test]
fn exchange_splittings_match_analytic_and_exact_hubbard() {
    let j = Energy::new(0.01 * E_CHARGE);
    let eig = qm::heisenberg_eigenvalues(j).unwrap();
    assert_eq!(eig.len(), 4);
    assert!((eig[3] - eig[0] - 2.0 * j.value()).abs() / (2.0 * j.value()) < 1e-9);
    assert!((eig[0] + 0.005 * E_CHARGE).abs() / (0.005 * E_CHARGE) < 1e-9);
    assert!((eig[3] - 0.015 * E_CHARGE).abs() / (0.015 * E_CHARGE) < 1e-9);

    let hopping = Energy::new(0.1 * E_CHARGE);
    let interaction = Energy::new(10.0 * E_CHARGE);
    let spectra = qm::hubbard_two_site_eigenvalues(hopping, interaction).unwrap();
    assert_eq!(spectra.len(), 6);
    let j_hubbard = qm::hubbard_superexchange_numeric(hopping, interaction)
        .unwrap()
        .value();
    let perturb = 4.0 * hopping.value() * hopping.value() / interaction.value();
    assert!((j_hubbard - perturb).abs() / perturb < 1e-3);
    let ground = spectra[0];
    let triplet = spectra
        .iter()
        .copied()
        .filter(|e| *e > ground + 1e-9 * perturb)
        .fold(f64::INFINITY, f64::min);
    assert!((triplet - 0.0).abs() < 1e-9 * interaction.value());

    let kt = K_B * 300.0;
    let fraction = qm::heisenberg_singlet_fraction(j, Temperature::new(300.0), K_B).unwrap();
    let expected = 1.0 / (1.0 + 3.0 * (2.0 * j.value() / kt).exp());
    assert!((fraction - expected).abs() < 1e-9);
}

#[test]
fn hydrogen_levels_and_balmer_wavelengths_match_rydberg_relations() {
    let alpha = 7.297_352_569_3e-3;
    let mu = qm::reduced_mass(me(), Mass::new(1.672_621_923_69e-27));
    let ha = qm::hydrogen_transition_wavelength(3, 2, 1, mu, alpha, C, H)
        .unwrap()
        .value();
    let hb = qm::hydrogen_transition_wavelength(4, 2, 1, mu, alpha, C, H)
        .unwrap()
        .value();
    let lya = qm::hydrogen_transition_wavelength(2, 1, 1, mu, alpha, C, H)
        .unwrap()
        .value();
    assert!((ha * 1e9 - 656.469).abs() < 0.1, "Hα {} nm", ha * 1e9);
    assert!((hb * 1e9 - 486.27).abs() < 0.1, "Hβ {} nm", hb * 1e9);
    assert!((lya * 1e9 - 121.568).abs() < 0.05, "Lyα {} nm", lya * 1e9);
    assert!((ha / hb - 27.0 / 20.0).abs() < 1e-12);
    assert!(qm::hydrogen_transition_wavelength(2, 3, 1, mu, alpha, C, H).is_err());
}
