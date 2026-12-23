//! Tests for ionization equilibrium and the rate equations (PH-21-001, PH-21-002).
//!
//! Expected values are independent of the solver: a hand-solved quadratic for
//! hydrogen, the analytic solutions of the recombination ODEs, and the
//! convergence order of RK4.

use echo_core::units::{Energy, Temperature, Time};
use echo_em::plasma::NumberDensity;
use echo_em::plasma::constants::ELEMENTARY_CHARGE;
use echo_em::plasma::ionization::{
    ChargeState, RateCoefficient, RateModel, SahaStep, ThreeBodyCoefficient, integrate_rates,
    saha_equilibrium, saha_ratio,
};

/// Hydrogen ionization energy, 13.6 eV (NIST Atomic Spectra Database; version unverified).
fn hydrogen_u() -> Energy {
    Energy::new(13.6 * ELEMENTARY_CHARGE)
}

/// Hydrogen-like Saha ratio at 10 000 K: the quoted value 3.38e20 m^-3 (card PH-21-001, unverified).
#[test]
fn hydrogen_saha_ratio_matches_the_quoted_value() {
    let k = saha_ratio(Temperature::new(1.0e4), hydrogen_u(), 1.0).value();
    assert!(
        (k - 3.38e20).abs() / 3.38e20 < 1e-2,
        "Saha ratio {k} vs 3.38e20"
    );
}

/// Hydrogen equilibrium with total density N: `n_e^2 = K (N - n_e)`, solved by the
/// quadratic formula here and compared with the bisection solver.
///
/// Terms: PH-21-001
#[test]
fn hydrogen_ionization_matches_the_hand_solved_quadratic() {
    let t = Temperature::new(1.0e4);
    let n_total = 1.0e22;
    let k = saha_ratio(t, hydrogen_u(), 1.0).value();
    // Positive root of n^2 + K n - K N = 0.
    let ne_quadratic = (-k + (k * k + 4.0 * k * n_total).sqrt()) / 2.0;
    let steps = [SahaStep {
        ionization_energy: hydrogen_u(),
        weight: 1.0,
    }];
    let sol = saha_equilibrium(NumberDensity::new(n_total), t, &steps);
    let ne = sol.electron_density.value();
    assert!(
        (ne - ne_quadratic).abs() / ne_quadratic < 1e-9,
        "n_e {ne} vs quadratic {ne_quadratic}"
    );
    // Card value: n_e ~ 1.84e21 for N = 1e22 is an upper bound (the card uses n_0 fixed).
    assert!(ne < (k * n_total).sqrt());
    // Charge state fractions add up to the total density.
    let total: f64 = sol.populations.iter().map(|n| n.value()).sum();
    assert!((total - n_total).abs() / n_total < 1e-12);
}

/// Three-stage species with test ionization energies (inputs chosen for the test, not data).
/// Charge balance `sum k n_k = n_e` must hold, and the solver must agree with a
/// brute-force scan over `n_e` on a fine logarithmic grid.
///
/// Terms: PH-21-001
#[test]
fn multistage_saha_conserves_charge_and_matches_a_grid_scan() {
    let t = Temperature::new(2.0e4);
    let n_total = NumberDensity::new(1.0e20);
    let steps = [
        SahaStep {
            ionization_energy: Energy::new(7.6 * ELEMENTARY_CHARGE),
            weight: 1.0,
        },
        SahaStep {
            ionization_energy: Energy::new(15.0 * ELEMENTARY_CHARGE),
            weight: 0.5,
        },
        SahaStep {
            ionization_energy: Energy::new(80.0 * ELEMENTARY_CHARGE),
            weight: 2.0,
        },
    ];
    let sol = saha_equilibrium(n_total, t, &steps);
    let ne = sol.electron_density.value();
    let charge: f64 = sol
        .populations
        .iter()
        .enumerate()
        .map(|(k, n)| k as f64 * n.value())
        .sum();
    assert!(
        (charge - ne).abs() / ne < 1e-9,
        "charge {charge} vs n_e {ne}"
    );
    let total: f64 = sol.populations.iter().map(|n| n.value()).sum();
    assert!((total - n_total.value()).abs() / n_total.value() < 1e-12);

    // Brute-force: the grid point with the smallest |charge - n_e| must match the solver.
    let r: Vec<f64> = steps
        .iter()
        .map(|s| saha_ratio(t, s.ionization_energy, s.weight).value())
        .collect();
    let mut best = (f64::INFINITY, 0.0);
    for i in 0..40_000 {
        let log_ne = (1.0e17f64).ln() + (1.0e21f64 / 1.0e17f64).ln() * i as f64 / 40_000.0;
        let ne_try = log_ne.exp();
        let mut w = vec![1.0];
        let mut acc = 1.0;
        for rr in &r {
            acc *= rr / ne_try;
            w.push(acc);
        }
        let sum: f64 = w.iter().sum();
        let q: f64 = w
            .iter()
            .enumerate()
            .map(|(k, x)| k as f64 * n_total.value() * x / sum)
            .sum();
        let err = (q - ne_try).abs() / ne_try;
        if err < best.0 {
            best = (err, ne_try);
        }
    }
    assert!(
        (best.1 - ne).abs() / ne < 1e-3,
        "grid best {} vs solver {ne}",
        best.1
    );
}

/// Pure radiative recombination: `n(t) = n0 / (1 + alpha n0 t)`.
///
/// Terms: PH-21-002
#[test]
fn radiative_recombination_follows_the_analytic_decay() {
    let alpha = 1.0e-19;
    let n0 = 1.0e18;
    let alpha_fn = move |_t: Temperature| RateCoefficient::new(alpha);
    let zero = |_t: Temperature| RateCoefficient::new(0.0);
    let zero3 = |_t: Temperature| ThreeBodyCoefficient::new(0.0);
    let model = RateModel {
        ionization: &zero,
        radiative: &alpha_fn,
        three_body: &zero3,
        electron_temperature: Temperature::new(1.0e4),
    };
    let init = ChargeState {
        electron_density: NumberDensity::new(n0),
        ion_density: NumberDensity::new(n0),
        neutral_density: NumberDensity::new(0.0),
    };
    let t_end = 10.0;
    let mut errs = Vec::new();
    for steps in [50usize, 100, 200] {
        let out = integrate_rates(init, &model, Time::new(t_end), steps);
        let exact = n0 / (1.0 + alpha * n0 * t_end);
        errs.push((out.electron_density.value() - exact).abs() / exact);
        // Quasi-neutrality: n_e - n_i is conserved.
        assert!(
            (out.electron_density.value() - out.ion_density.value()).abs() < 1e-6 * n0,
            "quasi-neutrality broken"
        );
    }
    assert!(errs[2] < 1e-7, "error {errs:?}");
    // RK4: halving dt cuts the error by about 16.
    let ratio = errs[0] / errs[1];
    assert!(
        (12.0..20.0).contains(&ratio),
        "order ratio {ratio} for {errs:?}"
    );
}

/// Pure three-body recombination: `n(t) = n0 / sqrt(1 + 2 beta n0^2 t)`.
///
/// Terms: PH-21-002
#[test]
fn three_body_recombination_follows_the_analytic_decay() {
    let beta = 1.0e-40;
    let n0 = 1.0e18;
    let zero = |_t: Temperature| RateCoefficient::new(0.0);
    let beta_fn = move |_t: Temperature| ThreeBodyCoefficient::new(beta);
    let model = RateModel {
        ionization: &zero,
        radiative: &zero,
        three_body: &beta_fn,
        electron_temperature: Temperature::new(1.0e4),
    };
    let init = ChargeState {
        electron_density: NumberDensity::new(n0),
        ion_density: NumberDensity::new(n0),
        neutral_density: NumberDensity::new(0.0),
    };
    let t_end = 1.0e4;
    let out = integrate_rates(init, &model, Time::new(t_end), 2000);
    let exact = n0 / (1.0 + 2.0 * beta * n0 * n0 * t_end).sqrt();
    assert!(
        (out.electron_density.value() - exact).abs() / exact < 1e-6,
        "three-body {} vs {exact}",
        out.electron_density.value()
    );
}

/// Detailed balance: with `beta = S / K(T)` the rate equations relax to the Saha state,
/// from both a low and a high initial ionization. The Saha state is the hand-solved quadratic.
///
/// Terms: PH-21-001, PH-21-002
#[test]
fn rate_equations_relax_to_the_saha_equilibrium() {
    let t = Temperature::new(1.0e4);
    let n_total = 1.0e22;
    let k = saha_ratio(t, hydrogen_u(), 1.0).value();
    let s = 1.0e-14; // electron impact ionization, m^3 s^-1 (test value)
    let beta = s / k;
    let ne_quadratic = (-k + (k * k + 4.0 * k * n_total).sqrt()) / 2.0;
    let s_fn = move |_t: Temperature| RateCoefficient::new(s);
    let zero = |_t: Temperature| RateCoefficient::new(0.0);
    let beta_fn = move |_t: Temperature| ThreeBodyCoefficient::new(beta);
    let model = RateModel {
        ionization: &s_fn,
        radiative: &zero,
        three_body: &beta_fn,
        electron_temperature: t,
    };
    for ne0 in [1.0e12, 0.5 * n_total] {
        let init = ChargeState {
            electron_density: NumberDensity::new(ne0),
            ion_density: NumberDensity::new(ne0),
            neutral_density: NumberDensity::new(n_total - ne0),
        };
        let out = integrate_rates(init, &model, Time::new(1.0e-5), 20_000);
        let ne = out.electron_density.value();
        assert!(
            (ne - ne_quadratic).abs() / ne_quadratic < 1e-6,
            "from {ne0}: n_e {ne} vs Saha {ne_quadratic}"
        );
        // Particle conservation: neutrals plus ions stay at the total.
        let total = out.neutral_density.value() + out.ion_density.value();
        assert!((total - n_total).abs() / n_total < 1e-9);
    }
}
