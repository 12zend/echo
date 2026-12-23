//! Tests for Nernst, Butler–Volmer, Tafel and concentration overpotential.
//!
//! Expected values are analytic (limits, decade shifts, the Nernst relation) or
//! cited values. Test-only inputs are marked "試験用". Values not checked against
//! the source text are marked unverified.
//!
//! Terms: PH-24-002, PH-24-003

use echo_chem::electrochemistry::constants::{FARADAY, GAS_CONSTANT, REFERENCE_TEMPERATURE};
use echo_chem::electrochemistry::kinetics::{ButlerVolmer, concentration_overpotential};
use echo_chem::electrochemistry::nernst::{
    h2_o2_reversible_voltage, nernst_potential, reversible_voltage_from_gibbs,
};
use echo_chem::electrochemistry::units::{Concentration, CurrentDensity, MolarEnergy, Voltage};
use echo_core::units::{Pressure, Temperature};

/// 試験用: ΔG_f(H2O, l, 298.15 K) = −237.13 kJ mol⁻¹ (unverified; cards cite NIST/NBS tables).
const DELTA_G_WATER_LIQUID: f64 = -237_130.0;

/// RT/F in volts at 298.15 K, computed from the constants module.
fn thermal_voltage_298() -> f64 {
    GAS_CONSTANT.value() * REFERENCE_TEMPERATURE.value() / FARADAY.value()
}

fn kinetics(alpha_a: f64, alpha_c: f64, n: u32) -> ButlerVolmer {
    ButlerVolmer::new(
        CurrentDensity::new(1.0e-3),
        alpha_a,
        alpha_c,
        n,
        REFERENCE_TEMPERATURE,
    )
    .expect("valid kinetics")
}

/// Reversible H2/O2 voltage: E = −ΔG/(2F) ≈ 1.229 V at standard pressure.
#[test]
fn hydrogen_oxygen_reversible_voltage_is_1_229_v() {
    let dg = MolarEnergy::new(DELTA_G_WATER_LIQUID);
    let e0 = reversible_voltage_from_gibbs(dg, 2).expect("n = 2");
    // Analytic: 237130 / (2 × 96485.33212) = 1.22884 V.
    assert!((e0.value() - 1.2288).abs() < 1.0e-4, "E° = {}", e0.value());

    let p0 = Pressure::new(1.0e5);
    let e = h2_o2_reversible_voltage(dg, REFERENCE_TEMPERATURE, p0, p0).expect("valid");
    assert!(
        (e.value() - e0.value()).abs() < 1.0e-12,
        "E at p° must equal E°"
    );
}

/// Pressure dependence: 10× H2 pressure adds (RT/2F) ln 10; 100× O2 pressure adds (RT/4F) ln 100.
#[test]
fn hydrogen_oxygen_voltage_pressure_dependence_is_nernstian() {
    let dg = MolarEnergy::new(DELTA_G_WATER_LIQUID);
    let p0 = 1.0e5;
    let base = h2_o2_reversible_voltage(
        dg,
        REFERENCE_TEMPERATURE,
        Pressure::new(p0),
        Pressure::new(p0),
    )
    .expect("valid")
    .value();

    let h2_up = h2_o2_reversible_voltage(
        dg,
        REFERENCE_TEMPERATURE,
        Pressure::new(10.0 * p0),
        Pressure::new(p0),
    )
    .expect("valid")
    .value();
    let expected_h2 = thermal_voltage_298() / 2.0 * 10.0_f64.ln();
    assert!((h2_up - base - expected_h2).abs() < 1.0e-12);

    // Oxygen enters with a stoichiometric factor 1/2 in the reaction, so the
    // coefficient of ln p_O2 is RT/(2F) × 1/2.
    let o2_up = h2_o2_reversible_voltage(
        dg,
        REFERENCE_TEMPERATURE,
        Pressure::new(p0),
        Pressure::new(100.0 * p0),
    )
    .expect("valid")
    .value();
    let expected_o2 = thermal_voltage_298() / 2.0 * 0.5 * 100.0_f64.ln();
    assert!((o2_up - base - expected_o2).abs() < 1.0e-12);
}

/// Nernst: a 10× ratio of oxidized to reduced species at n = 1 gives 59.16 mV per decade.
#[test]
fn nernst_decade_shift_scales_as_inverse_n() {
    let t: Temperature = REFERENCE_TEMPERATURE;
    let e0 = Voltage::new(0.3);
    let c_ox = Concentration::new(10.0);
    let c_red = Concentration::new(1.0);
    let e1 = nernst_potential(e0, 1, t, c_ox, c_red)
        .expect("n=1")
        .value();
    let e2 = nernst_potential(e0, 2, t, c_ox, c_red)
        .expect("n=2")
        .value();
    let decade = thermal_voltage_298() * 10.0_f64.ln();
    assert!((e1 - 0.3 - decade).abs() < 1.0e-12);
    assert!((e2 - 0.3 - decade / 2.0).abs() < 1.0e-12);
}

/// Sign convention: above the Nernst potential the anodic (oxidation) current is positive.
#[test]
fn butler_volmer_sign_follows_nernst_potential() {
    let e0 = Voltage::new(0.2);
    let c_ox = Concentration::new(3.0);
    let c_red = Concentration::new(1.5);
    let e_eq = nernst_potential(e0, 1, REFERENCE_TEMPERATURE, c_ox, c_red)
        .expect("valid")
        .value();
    let bv = kinetics(0.3, 0.7, 1);
    // At bulk concentrations the equilibrium is at η = 0, so the current vanishes there.
    assert!(bv.current_density(Voltage::new(0.0)).value().abs() < 1.0e-18);
    let above = bv.current_density(Voltage::new(0.05));
    let below = bv.current_density(Voltage::new(-0.05));
    assert!(
        above.value() > 0.0,
        "oxidation above equilibrium must be positive"
    );
    assert!(
        below.value() < 0.0,
        "reduction below equilibrium must be negative"
    );
    // The equilibrium used in the Nernst relation is the potential where η = 0.
    assert!(e_eq > 0.2);
}

/// Detailed balance with α_a + α_c = 1 (asymmetric, 0.3/0.7): the ratio of the anodic
/// and cathodic partial rates is exp(nFη/RT), independent of i₀.
#[test]
fn detailed_balance_ratio_is_exp_of_nf_eta_over_rt() {
    let bv = kinetics(0.3, 0.7, 2);
    for &eta in &[-0.2_f64, -0.05, 0.03, 0.15] {
        let x =
            2.0 * FARADAY.value() * eta / (GAS_CONSTANT.value() * REFERENCE_TEMPERATURE.value());
        let anodic = (0.3 * x).exp();
        let cathodic = (-0.7 * x).exp();
        assert!((anodic / cathodic - x.exp()).abs() < 1.0e-12 * x.exp().max(1.0));
        // The model current is i0 × (anodic − cathodic), so the sum of the rates
        // reproduces the model exactly.
        let i = bv.current_density(Voltage::new(eta)).value();
        let expected = 1.0e-3 * (anodic - cathodic);
        assert!((i - expected).abs() <= 1.0e-12 * expected.abs().max(1.0e-3 * cathodic));
    }
}

/// Small overpotential limit: di/dη at η = 0 equals i₀ nF (α_a + α_c)/RT (numerical slope).
#[test]
fn linear_limit_slope_uses_sum_of_transfer_coefficients() {
    for &(aa, ac) in &[(0.3_f64, 0.7_f64), (0.3, 0.5), (0.6, 0.2)] {
        let n = 1;
        let bv = kinetics(aa, ac, n);
        let h = 1.0e-7;
        let slope = (bv.current_density(Voltage::new(h)).value()
            - bv.current_density(Voltage::new(-h)).value())
            / (2.0 * h);
        let expected = 1.0e-3 * FARADAY.value() * (aa + ac)
            / (GAS_CONSTANT.value() * REFERENCE_TEMPERATURE.value());
        assert!(
            ((slope - expected) / expected).abs() < 1.0e-6,
            "alpha sum {} slope {slope} expected {expected}",
            aa + ac
        );
        let r = bv.charge_transfer_resistance().value();
        assert!(((1.0 / r) - (expected)).abs() / expected < 1.0e-12);
    }
}

/// Large overpotential limit: the anodic Tafel slope is 2.303 RT/(α_a n F) per decade,
/// and the cathodic slope uses α_c. With α_a = 0.3 and α_c = 0.7 they differ by 7/3.
#[test]
fn tafel_slopes_use_their_own_transfer_coefficient() {
    let bv = kinetics(0.3, 0.7, 1);
    let i = CurrentDensity::new(1.0e-3 * 1.0e6);
    let i_decade = CurrentDensity::new(10.0 * i.value());
    let eta_1 = bv.overpotential(i).expect("in range").value();
    let eta_10 = bv.overpotential(i_decade).expect("in range").value();
    let measured_anodic = eta_10 - eta_1;
    let expected_anodic = std::f64::consts::LN_10 * thermal_voltage_298() / 0.3;
    // The cathodic term exp(−α_c x) is below 1e-3 of the anodic term at these currents.
    assert!(
        ((measured_anodic - expected_anodic) / expected_anodic).abs() < 2.0e-3,
        "anodic Tafel {measured_anodic} vs {expected_anodic}"
    );
    assert!(((bv.tafel_slope_anodic().value() - expected_anodic) / expected_anodic).abs() < 1e-12);

    let cathodic_i = CurrentDensity::new(-i.value());
    let cathodic_i10 = CurrentDensity::new(-10.0 * i.value());
    let eta_c1 = bv.overpotential(cathodic_i).expect("in range").value();
    let eta_c10 = bv.overpotential(cathodic_i10).expect("in range").value();
    let measured_cathodic = eta_c1 - eta_c10;
    let expected_cathodic = std::f64::consts::LN_10 * thermal_voltage_298() / 0.7;
    assert!(
        ((measured_cathodic - expected_cathodic) / expected_cathodic).abs() < 2.0e-3,
        "cathodic Tafel {measured_cathodic} vs {expected_cathodic}"
    );
    assert!(
        ((bv.tafel_slope_cathodic().value() - expected_cathodic) / expected_cathodic).abs() < 1e-12
    );
}

/// Inverse round trip: η → i → η for both signs, asymmetric α, and n = 2.
#[test]
fn overpotential_inverts_current_density() {
    let bv = kinetics(0.35, 0.65, 2);
    for &eta in &[-0.4_f64, -0.05, 0.0, 0.02, 0.3] {
        let i = bv.current_density(Voltage::new(eta));
        let back = bv.overpotential(i).expect("in range").value();
        assert!((back - eta).abs() < 1.0e-9, "eta {eta} back {back}");
    }
}

/// Concentration overpotential at i = 0.5 i_L (n = 1): (RT/F) ln 0.5 = −17.8 mV for the
/// cathodic branch, with the sign convention of the cards.
#[test]
fn concentration_overpotential_matches_card_value_and_sign() {
    let i_l = CurrentDensity::new(10.0);
    let cathodic =
        concentration_overpotential(1, REFERENCE_TEMPERATURE, CurrentDensity::new(-5.0), i_l)
            .expect("valid")
            .value();
    assert!((cathodic - thermal_voltage_298() * 0.5_f64.ln()).abs() < 1.0e-12);
    assert!((cathodic + 0.01781).abs() < 1.0e-4, "cathodic {cathodic}");

    let anodic =
        concentration_overpotential(1, REFERENCE_TEMPERATURE, CurrentDensity::new(5.0), i_l)
            .expect("valid")
            .value();
    assert!((anodic - thermal_voltage_298() * 2.0_f64.ln()).abs() < 1.0e-12);
    assert!(anodic > 0.0);

    let err = concentration_overpotential(1, REFERENCE_TEMPERATURE, CurrentDensity::new(10.0), i_l);
    assert!(err.is_err(), "at the limit the model must refuse");
}

/// The concentration overpotential equals the Nernst shift of the surface concentration,
/// computed with `nernst_potential` at the surface and bulk values (not the closed form).
#[test]
fn concentration_overpotential_equals_nernst_shift_of_surface_concentration() {
    let n = 1;
    let t = REFERENCE_TEMPERATURE;
    let c_ox_b = Concentration::new(2.0);
    let c_red_b = Concentration::new(2.0);
    let e0 = Voltage::new(0.1);
    let i_l = CurrentDensity::new(4.0);
    let i = CurrentDensity::new(3.0); // anodic: consumes Red at the surface
    let c_red_s = Concentration::new(c_red_b.value() * (1.0 - i.value() / i_l.value()));
    let shift = nernst_potential(e0, n, t, c_ox_b, c_red_s)
        .expect("valid")
        .value()
        - nernst_potential(e0, n, t, c_ox_b, c_red_b)
            .expect("valid")
            .value();
    let eta_conc = concentration_overpotential(n, t, i, i_l)
        .expect("valid")
        .value();
    assert!(
        (shift - eta_conc).abs() < 1.0e-12,
        "shift {shift} eta {eta_conc}"
    );
}
