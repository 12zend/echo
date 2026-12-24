//! Tests of the corrosion models (PH-27-017, PH-11-028, PH-11-051).
//!
//! Expected values are either hand-computed from the constants (the arithmetic is in
//! each comment) or analytic limits of the models, and do not reuse the code under test.

use echo_core::units::{Density, Length, Time};
use echo_everyday::ageing::corrosion::{
    TafelBranch, mass_loss_per_area, mixed_potential_oxygen_limited, mixed_potential_tafel,
    oxygen_limiting_current_density, thickness_loss_rate,
};
use echo_everyday::ageing::units::{
    Concentration, CurrentDensity, Diffusivity, MolarMass, Voltage,
};

/// One calendar year as used by the card PH-27-017 §6, s.
const YEAR: f64 = 3.156e7;
/// Molar mass of iron (IUPAC 55.845 g/mol), kg/mol. Test value written here.
const M_FE: f64 = 0.055_845;

fn tafel(i0: f64, e_eq: f64, b: f64) -> TafelBranch {
    TafelBranch {
        exchange_current_density: CurrentDensity::new(i0),
        equilibrium_potential: Voltage::new(e_eq),
        tafel_slope: Voltage::new(b),
    }
}

/// The card's worked example: i = 1 µA/cm² = 0.01 A/m² for one year gives about 91 g/m².
/// Hand value: 0.01 × 3.156e7 × 0.055845 = 17624.68 C·kg/mol·m⁻² and
/// 2 × 96485.33 = 192970.66, so the mass is 17624.68 / 192970.66 = 0.0913335 kg/m²
/// (91.3 g/m²; the card rounds this to "約 91 g/m²").
#[test]
fn faraday_one_year_at_one_microamp_per_cm2_is_91_grams() {
    let i = CurrentDensity::new(0.01);
    let t = Time::new(YEAR);
    let m = mass_loss_per_area(i, t, MolarMass::new(M_FE), 2).unwrap();
    let expected = 0.091_333_5;
    assert!(
        ((m.value() - expected) / expected).abs() < 1e-4,
        "mass loss {} kg/m2, expected {expected}",
        m.value()
    );
}

/// Thickness loss from the mass loss: 0.091318 / 7874 m = 11.60 µm. The card and
/// ASTM G102 (version unverified) give 0.0116 mm/yr for iron at 1 µA/cm².
#[test]
fn thickness_loss_matches_the_astm_g102_value_for_iron() {
    let rate = thickness_loss_rate(
        CurrentDensity::new(0.01),
        MolarMass::new(M_FE),
        2,
        Density::new(7874.0),
    )
    .unwrap();
    let per_year_mm = rate.value() * YEAR * 1e3;
    assert!(
        ((per_year_mm - 0.0116) / 0.0116).abs() < 1e-2,
        "thickness loss {per_year_mm} mm/yr, expected 0.0116"
    );
}

/// The thickness rate times time must equal the mass loss divided by density.
#[test]
fn thickness_rate_times_time_equals_mass_loss_over_density() {
    let i = CurrentDensity::new(0.37);
    let t = Time::new(2.5e6);
    let m = mass_loss_per_area(i, t, MolarMass::new(M_FE), 2).unwrap();
    let v = thickness_loss_rate(i, MolarMass::new(M_FE), 2, Density::new(7874.0)).unwrap();
    let lhs = v.value() * t.value();
    let rhs = m.value() / 7874.0;
    assert!(((lhs - rhs) / rhs).abs() < 1e-12);
}

/// Electron count matters: with one electron per atom the loss doubles (a sabotage
/// check that the factor z = 2 is actually applied).
#[test]
fn electron_count_halves_or_doubles_the_loss() {
    let i = CurrentDensity::new(0.01);
    let t = Time::new(YEAR);
    let z2 = mass_loss_per_area(i, t, MolarMass::new(M_FE), 2)
        .unwrap()
        .value();
    let z1 = mass_loss_per_area(i, t, MolarMass::new(M_FE), 1)
        .unwrap()
        .value();
    assert!(((z1 / z2) - 2.0).abs() < 1e-12);
}

/// Oxygen diffusion limit, hand value: 4 × 96485.33 × 2e-9 × 0.26 / 1e-4 = 2.00689 A/m².
#[test]
fn oxygen_limiting_current_matches_hand_value() {
    let i_lim = oxygen_limiting_current_density(
        Diffusivity::new(2.0e-9),
        Concentration::new(0.26),
        Length::new(1.0e-4),
    )
    .unwrap();
    let expected = 2.006_89;
    assert!(
        ((i_lim.value() - expected) / expected).abs() < 1e-4,
        "{}",
        i_lim.value()
    );
}

/// The limit scales as 1/δ: halving the film thickness doubles the current.
#[test]
fn oxygen_limit_scales_inversely_with_film_thickness() {
    let thick = oxygen_limiting_current_density(
        Diffusivity::new(2.0e-9),
        Concentration::new(0.26),
        Length::new(2.0e-4),
    )
    .unwrap()
    .value();
    let thin = oxygen_limiting_current_density(
        Diffusivity::new(2.0e-9),
        Concentration::new(0.26),
        Length::new(1.0e-4),
    )
    .unwrap()
    .value();
    assert!(((thin / thick) - 2.0).abs() < 1e-12);
}

/// Closed form and bisection agree when the cathode has no diffusion limit (limit huge).
#[test]
fn closed_form_and_bisection_agree_without_a_limit() {
    let a = tafel(1.0e-3, -0.60, 0.060);
    let c = tafel(2.0e-2, 0.10, 0.120);
    let closed = mixed_potential_tafel(&a, &c).unwrap();
    let bisected = mixed_potential_oxygen_limited(&a, &c, CurrentDensity::new(1.0e30)).unwrap();
    let de = (closed.potential.value() - bisected.potential.value()).abs();
    assert!(de < 1e-9, "potential difference {de} V");
}

/// Residual check, independent of the solver: at E_corr the anodic and cathodic
/// currents must be equal. Tolerance is relative to the current.
#[test]
fn mixed_potential_satisfies_current_balance() {
    let a = tafel(1.0e-3, -0.60, 0.060);
    let c = tafel(2.0e-2, 0.10, 0.120);
    let mp = mixed_potential_tafel(&a, &c).unwrap();
    let e = mp.potential.value();
    let ia = a.exchange_current_density.value() * 10f64.powf((e + 0.60) / 0.060);
    let ic = c.exchange_current_density.value() * 10f64.powf(-(e - 0.10) / 0.120);
    assert!(((ia - ic) / ia).abs() < 1e-9, "ia {ia} ic {ic}");
    assert!(((ia - mp.corrosion_current_density.value()) / ia).abs() < 1e-9);
}

/// Analytic limit: with a very fast cathode (exchange current ~1e9 times the limit) the
/// corrosion current is the limit and the potential is E = E_a + b_a log₁₀(i_lim / i_0a).
#[test]
fn fast_cathode_limit_gives_the_diffusion_limited_corrosion_current() {
    let i_lim = 2.0;
    let a = tafel(1.0e-3, -0.60, 0.060);
    let e_star = -0.60 + 0.060 * (i_lim / 1.0e-3_f64).log10();
    // Choose the cathode so its kinetic current at e_star is 1e9 × i_lim.
    let c_b = 0.120;
    let c_e = 0.0;
    let i0c = 1.0e9 * i_lim * 10f64.powf((e_star - c_e) / c_b);
    let c = tafel(i0c, c_e, c_b);
    let mp = mixed_potential_oxygen_limited(&a, &c, CurrentDensity::new(i_lim)).unwrap();
    assert!(
        ((mp.corrosion_current_density.value() - i_lim) / i_lim).abs() < 1e-7,
        "i_corr {}",
        mp.corrosion_current_density.value()
    );
    assert!(
        ((mp.potential.value() - e_star) / e_star).abs() < 1e-7,
        "E {} vs {e_star}",
        mp.potential.value()
    );
}

/// The limited corrosion current never exceeds the limit.
#[test]
fn limited_corrosion_current_is_below_the_oxygen_limit() {
    let a = tafel(1.0e-3, -0.60, 0.060);
    let c = tafel(5.0e-1, 0.10, 0.120);
    let lim = 2.0;
    let mp = mixed_potential_oxygen_limited(&a, &c, CurrentDensity::new(lim)).unwrap();
    assert!(mp.corrosion_current_density.value() < lim);
}

/// Invalid inputs are reported, not silently accepted.
#[test]
fn invalid_inputs_return_errors() {
    assert!(
        mass_loss_per_area(
            CurrentDensity::new(-1.0),
            Time::new(1.0),
            MolarMass::new(M_FE),
            2
        )
        .is_err()
    );
    assert!(
        mass_loss_per_area(
            CurrentDensity::new(1.0),
            Time::new(1.0),
            MolarMass::new(M_FE),
            0
        )
        .is_err()
    );
    let bad = tafel(0.0, 0.0, 0.1);
    let good = tafel(1.0, 0.0, 0.1);
    assert!(mixed_potential_tafel(&bad, &good).is_err());
    assert!(mixed_potential_oxygen_limited(&good, &good, CurrentDensity::new(0.0)).is_err());
}
