//! Tests for Arrhenius rate constants and the thermodynamic consistency of reversible reactions.
//!
//! Expected values are the analytic Arrhenius ratio (PH-11-035 card example, 17.5), the
//! Gibbs-energy relation `K = exp(−ΔG°/RT)` with `ΔG° = ΔH° − TΔS°` built from the two
//! Arrhenius pairs, and the van 't Hoff relation for the temperature dependence of K.
//!
//! Terms: PH-11-008, PH-11-009, PH-11-033, PH-11-037

use echo_chem::electrochemistry::constants::GAS_CONSTANT;
use echo_chem::electrochemistry::units::{Concentration, MolarEnergy};
use echo_chem::kinetics::mechanism::{Mechanism, RateLaw, Reaction, Species};
use echo_chem::kinetics::ode::StepOptions;
use echo_core::units::{Temperature, Time};

#[test]
fn arrhenius_ratio_matches_the_card_example() {
    // E_a = 50 kJ mol⁻¹: k(350 K)/k(300 K) = exp[(E_a/R)(1/300 − 1/350)] ≈ 17.5 (card PH-11-035).
    let law = RateLaw::Arrhenius {
        pre_exponential: 1.0e12,
        activation_energy: MolarEnergy::new(50_000.0),
    };
    let ratio = law.value(Temperature::new(350.0)) / law.value(Temperature::new(300.0));
    let analytic = (50_000.0 / GAS_CONSTANT.value() * (1.0 / 300.0 - 1.0 / 350.0)).exp();
    assert!(
        (ratio - analytic).abs() / analytic < 1.0e-12,
        "ratio {ratio}"
    );
    assert!((ratio - 17.5).abs() < 0.1, "ratio {ratio}");
}

#[test]
fn arrhenius_constant_at_high_temperature_approaches_the_pre_exponential_factor() {
    // E_a = 0 gives k = A at every temperature; a large T with a small E_a gives k → A.
    let no_barrier = RateLaw::Arrhenius {
        pre_exponential: 3.0,
        activation_energy: MolarEnergy::new(0.0),
    };
    assert_eq!(no_barrier.value(Temperature::new(123.0)), 3.0);
    let weak = RateLaw::Arrhenius {
        pre_exponential: 3.0,
        activation_energy: MolarEnergy::new(1.0),
    };
    assert!((weak.value(Temperature::new(1.0e9)) - 3.0).abs() < 1.0e-6);
}

/// Reversible first-order isomerisation A ⇌ B with Arrhenius constants.
fn isomerisation(ea_forward: f64, ea_backward: f64, a_forward: f64, a_backward: f64) -> Mechanism {
    let species = vec![Species::new("A", &[1]), Species::new("B", &[1])];
    let reactions = vec![
        Reaction::new(
            &[(0, 1)],
            &[(1, 1)],
            RateLaw::Arrhenius {
                pre_exponential: a_forward,
                activation_energy: MolarEnergy::new(ea_forward),
            },
        ),
        Reaction::new(
            &[(1, 1)],
            &[(0, 1)],
            RateLaw::Arrhenius {
                pre_exponential: a_backward,
                activation_energy: MolarEnergy::new(ea_backward),
            },
        ),
    ];
    Mechanism::new(&["N"], species, reactions).expect("機構が正しい")
}

#[test]
fn reversible_equilibrium_matches_the_gibbs_energy_of_the_rate_constants() {
    let (ea_f, ea_b) = (50_000.0_f64, 30_000.0_f64);
    let (a_f, a_b) = (1.0e13_f64, 1.0e12_f64);
    let t = 300.0_f64;
    let mechanism = isomerisation(ea_f, ea_b, a_f, a_b);
    let initial = [Concentration::new(1.0), Concentration::new(0.0)];
    let times: Vec<Time> = [0.0, 1.0].iter().map(|&x| Time::new(x)).collect();
    let options = StepOptions {
        rel_tol: 1.0e-9,
        abs_tol: 1.0e-14,
        ..StepOptions::default()
    };
    let states = mechanism
        .solve(Temperature::new(t), &initial, &times, &options)
        .expect("積分が収束する");
    // Standard reaction quantities from the two Arrhenius pairs:
    // ΔH° = E_f − E_b, ΔS° = R ln(A_f/A_b), K = exp(−ΔG°/(RT)) = k_f/k_b.
    let r = GAS_CONSTANT.value();
    let delta_h = ea_f - ea_b;
    let delta_s = r * (a_f / a_b).ln();
    let k_from_gibbs = (-(delta_h - t * delta_s) / (r * t)).exp();
    let k_ratio = mechanism_k_ratio(a_f, ea_f, a_b, ea_b, t);
    assert!((k_ratio - k_from_gibbs).abs() / k_from_gibbs < 1.0e-12);
    let final_state = &states[1];
    let observed = final_state[1].value() / final_state[0].value();
    assert!(
        (observed - k_from_gibbs).abs() / k_from_gibbs < 1.0e-6,
        "[B]/[A] = {observed}, K = {k_from_gibbs}"
    );
    let total: f64 = final_state.iter().map(|c| c.value()).sum();
    assert!((total - 1.0).abs() < 1.0e-12);
}

#[test]
fn equilibrium_constant_obeys_van_t_hoff_between_two_temperatures() {
    // ln K(T2) − ln K(T1) = −(ΔH°/R)(1/T2 − 1/T1), with ΔH° = E_f − E_b independent of T.
    let (ea_f, ea_b) = (50_000.0_f64, 30_000.0_f64);
    let (a_f, a_b) = (1.0e13_f64, 1.0e12_f64);
    let r = GAS_CONSTANT.value();
    let ln_k = |t: f64| mechanism_k_ratio(a_f, ea_f, a_b, ea_b, t).ln();
    let (t1, t2) = (300.0_f64, 350.0_f64);
    let lhs = ln_k(t2) - ln_k(t1);
    let rhs = -((ea_f - ea_b) / r) * (1.0 / t2 - 1.0 / t1);
    assert!((lhs - rhs).abs() < 1.0e-12, "lhs {lhs}, rhs {rhs}");
}

/// k_f / k_b from the Arrhenius pairs, computed directly (independent of the mechanism code).
fn mechanism_k_ratio(a_f: f64, ea_f: f64, a_b: f64, ea_b: f64, t: f64) -> f64 {
    let r = GAS_CONSTANT.value();
    (a_f / a_b) * (-(ea_f - ea_b) / (r * t)).exp()
}

#[test]
fn eyring_apparent_activation_energy_is_delta_h_plus_rt() {
    // ln k = ln T + c − ΔH‡/(RT), so E_a,app = −R d(ln k)/d(1/T) = ΔH‡ + RT (analytic).
    use echo_chem::kinetics::mechanism::RateLaw as RL;
    let delta_h = MolarEnergy::new(60_000.0);
    let delta_s = echo_chem::kinetics::gibbs::MolarEntropy::new(-20.0);
    let law = RL::Eyring { delta_h, delta_s };
    let r = GAS_CONSTANT.value();
    let t = 320.0_f64;
    let dt = 1.0e-3;
    let ln_k = |t: f64| law.value(Temperature::new(t)).ln();
    // d ln k / d(1/T) by central differences in x = 1/T.
    let x = 1.0 / t;
    let xp = 1.0 / (t + dt);
    let xm = 1.0 / (t - dt);
    let slope = (ln_k(1.0 / xp) - ln_k(1.0 / xm)) / (xp - xm);
    let ea_apparent = -r * slope;
    let expected = delta_h.value() + r * t;
    assert!(
        (ea_apparent - expected).abs() / expected < 1.0e-7,
        "Ea {ea_apparent} vs {expected}"
    );
    let _ = x;
    // The Eyring prefactor k_B T/h gives k ≈ 6e12 s⁻¹ at 300 K for ΔH‡ = 0, ΔS‡ = 0 (k_B T/h).
    let k0 = RL::Eyring {
        delta_h: MolarEnergy::new(0.0),
        delta_s: echo_chem::kinetics::gibbs::MolarEntropy::new(0.0),
    }
    .value(Temperature::new(300.0));
    assert!((k0 / 6.25e12 - 1.0).abs() < 0.01, "k_B T/h = {k0}");
}
