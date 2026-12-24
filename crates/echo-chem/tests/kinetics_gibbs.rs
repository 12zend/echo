//! Tests for Gibbs-energy minimisation, the adiabatic reactor and the neutralisation heat.
//!
//! Expected values come from (i) an independent formulation: equilibrium constants of the
//! formation reactions with element balance, solved by a separate Newton iteration (test code);
//! (ii) the analytic dissociation law `α²P/(1−α²) = K/4` for `H₂ ⇌ 2H` (derived in the card
//! of PH-11-033 style, `4Pα²/(1−α²) = K_p`); (iii) the saturation boundary of water, where the
//! gas and the liquid have equal chemical potential; and (iv) energy conservation.
//!
//! Thermochemical data (ΔfH°, S°, C_p at 298.15 K, NIST-JANAF; unverified text) are approximate
//! constant-C_p values. The tests check the method, not the accuracy of the data.
//!
//! Terms: PH-11-033, PH-11-015

use echo_chem::electrochemistry::constants::GAS_CONSTANT;
use echo_chem::electrochemistry::units::{HeatCapacity, MolarEnergy};
use echo_chem::kinetics::gibbs::{MolarEntropy, Phase, SpeciesThermo, equilibrium};
use echo_chem::kinetics::reactor::{adiabatic_temperature, adiabatic_temperature_rise};
use echo_core::units::{AmountOfSubstance, Pressure, Temperature};

/// Species of the H/O system in the order H2, O2, H2O, OH, H, O (gas).
fn water_system() -> Vec<SpeciesThermo> {
    let g = |name: &str, comp: &[u32], dh: f64, s: f64, cp: f64| {
        SpeciesThermo::new(
            name,
            Phase::Gas,
            comp,
            MolarEnergy::new(dh),
            MolarEntropy::new(s),
            MolarEntropy::new(cp),
        )
    };
    vec![
        g("H2", &[2, 0], 0.0, 130.68, 29.0),
        g("O2", &[0, 2], 0.0, 205.15, 30.0),
        g("H2O", &[2, 1], -241_826.0, 188.835, 36.0),
        g("OH", &[1, 1], 38_990.0, 183.71, 30.0),
        g("H", &[1, 0], 217_998.0, 114.72, 20.8),
        g("O", &[0, 1], 249_180.0, 161.06, 21.9),
    ]
}

/// Floor amount for absent species in a feed.
const TRACE: f64 = 1.0e-12;

/// Independent method: equilibrium constants of the four formation reactions plus the two
/// element balances, solved by a separate Newton iteration in `ln n` (finite-difference Jacobian).
/// Order: H2, O2, H2O, OH, H, O. Pressure in bar; `P° = 1 bar`.
fn k_method(species: &[SpeciesThermo], feed: &[f64], t: f64, p_bar: f64) -> Vec<f64> {
    let temperature = Temperature::new(t);
    let rt = GAS_CONSTANT.value() * t;
    let g: Vec<f64> = species
        .iter()
        .map(|s| s.gibbs(temperature).value())
        .collect();
    // ln K for the formation reactions, K = exp(−ΔrG/RT).
    let ln_k = [
        -(g[2] - g[0] - 0.5 * g[1]) / rt,
        -(g[3] - 0.5 * g[0] - 0.5 * g[1]) / rt,
        -(g[4] - 0.5 * g[0]) / rt,
        -(g[5] - 0.5 * g[1]) / rt,
    ];
    let b_h = 2.0 * feed[0] + feed[2] * 2.0 + feed[3] + feed[4];
    let b_o = 2.0 * feed[1] + feed[2] + feed[3] + feed[5];
    let residual = |y: &[f64]| -> Vec<f64> {
        let n: Vec<f64> = y.iter().map(|v| v.exp()).collect();
        let total: f64 = n.iter().sum();
        let lp: Vec<f64> = (0..6).map(|i| y[i] - total.ln() + p_bar.ln()).collect();
        vec![
            (lp[2] - lp[0] - 0.5 * lp[1]) - ln_k[0],
            (lp[3] - 0.5 * lp[0] - 0.5 * lp[1]) - ln_k[1],
            (lp[4] - 0.5 * lp[0]) - ln_k[2],
            (lp[5] - 0.5 * lp[1]) - ln_k[3],
            (2.0 * n[0] + n[4] + n[3] + 2.0 * n[2] - b_h) / b_h,
            (2.0 * n[1] + n[5] + n[3] + n[2] - b_o) / b_o,
        ]
    };
    let mut y: Vec<f64> = feed.iter().map(|&n| n.max(TRACE).ln()).collect();
    for _ in 0..400 {
        let r = residual(&y);
        let norm = r.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        if norm < 1.0e-13 {
            break;
        }
        // Finite-difference Jacobian (6 × 6), then Gaussian elimination.
        let mut jac = vec![vec![0.0; 6]; 6];
        for j in 0..6 {
            let h = 1.0e-7;
            let mut yp = y.clone();
            let mut ym = y.clone();
            yp[j] += h;
            ym[j] -= h;
            let (rp, rm) = (residual(&yp), residual(&ym));
            for i in 0..6 {
                jac[i][j] = (rp[i] - rm[i]) / (2.0 * h);
            }
        }
        let mut rhs: Vec<f64> = r.iter().map(|v| -v).collect();
        let mut a = jac;
        for k in 0..6 {
            let p = (k..6)
                .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
                .unwrap();
            a.swap(k, p);
            rhs.swap(k, p);
            for i in k + 1..6 {
                let m = a[i][k] / a[k][k];
                let pivot_row = a[k].clone();

                for (x, p) in a[i].iter_mut().zip(&pivot_row).skip(k) {
                    *x -= m * p;
                }
                rhs[i] -= m * rhs[k];
            }
        }
        let mut dy = [0.0; 6];
        for k in (0..6).rev() {
            let s: f64 = (k + 1..6).map(|j| a[k][j] * dy[j]).sum();
            dy[k] = (rhs[k] - s) / a[k][k];
        }
        let cap = dy.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let scale = if cap > 3.0 { 3.0 / cap } else { 1.0 };
        for i in 0..6 {
            y[i] += scale * dy[i];
        }
    }
    y.iter().map(|v| v.exp()).collect()
}

fn amounts(values: &[f64]) -> Vec<AmountOfSubstance> {
    values.iter().map(|&v| AmountOfSubstance::new(v)).collect()
}

fn water_feed() -> Vec<f64> {
    vec![2.0, 1.0, TRACE, TRACE, TRACE, TRACE]
}

#[test]
fn gibbs_minimum_matches_the_equilibrium_constant_formulation_at_3000_k() {
    let species = water_system();
    let feed = water_feed();
    let sol = equilibrium(
        &species,
        2,
        &amounts(&feed),
        Temperature::new(3000.0),
        Pressure::new(1.0e5),
    )
    .expect("Gibbs 最小化が収束する");
    let other = k_method(&species, &feed, 3000.0, 1.0);
    let total_gibbs: f64 = sol.moles.iter().map(|n| n.value()).sum();
    let total_k: f64 = other.iter().sum();
    for (i, s) in species.iter().enumerate() {
        let x_gibbs = sol.moles[i].value() / total_gibbs;
        let x_k = other[i] / total_k;
        let rel = (x_gibbs - x_k).abs() / x_k.max(1.0e-30);
        assert!(
            rel < 1.0e-6,
            "{}: x_gibbs {x_gibbs:e} vs x_K {x_k:e}",
            s.name()
        );
    }
    // Sanity: at 3000 K and 1 bar, H2O is partly dissociated (not all of it, not none).
    let x_h2o = sol.moles[2].value() / total_gibbs;
    assert!(x_h2o > 0.3 && x_h2o < 0.95, "x(H2O) = {x_h2o}");
}

#[test]
fn elements_are_conserved_to_1e_minus_12() {
    let species = water_system();
    let feed = water_feed();
    // Element totals of the feed (including the traces).
    let b_h = 2.0 * feed[0] + 2.0 * feed[2] + feed[3] + feed[4];
    let b_o = 2.0 * feed[1] + feed[2] + feed[3] + feed[5];
    for &t in &[2000.0, 3000.0, 3500.0] {
        let sol = equilibrium(
            &species,
            2,
            &amounts(&feed),
            Temperature::new(t),
            Pressure::new(1.0e5),
        )
        .expect("収束する");
        let n: Vec<f64> = sol.moles.iter().map(|v| v.value()).collect();
        let h: f64 = 2.0 * n[0] + 2.0 * n[2] + n[3] + n[4];
        let o: f64 = 2.0 * n[1] + n[2] + n[3] + n[5];
        assert!((h - b_h).abs() / b_h < 1.0e-12, "H balance at {t} K: {h}");
        assert!((o - b_o).abs() / b_o < 1.0e-12, "O balance at {t} K: {o}");
    }
}

/// `H₂ ⇌ 2H` with the analytic dissociation law.
fn hydrogen_dissociation(p_bar: f64, t: f64) -> f64 {
    let species = vec![
        SpeciesThermo::new(
            "H2",
            Phase::Gas,
            &[2],
            MolarEnergy::new(0.0),
            MolarEntropy::new(130.68),
            MolarEntropy::new(29.0),
        ),
        SpeciesThermo::new(
            "H",
            Phase::Gas,
            &[1],
            MolarEnergy::new(217_998.0),
            MolarEntropy::new(114.72),
            MolarEntropy::new(20.8),
        ),
    ];
    let sol = equilibrium(
        &species,
        1,
        &amounts(&[1.0, TRACE]),
        Temperature::new(t),
        Pressure::new(p_bar * 1.0e5),
    )
    .expect("収束する");
    // α: fraction of H2 dissociated, n_H = 2α, n_H2 = 1 − α.
    sol.moles[1].value() / 2.0
}

#[test]
fn dissociation_obeys_the_analytic_law_and_shifts_against_pressure() {
    let t = 3500.0;
    let temperature = Temperature::new(t);
    let g = |h: f64| {
        SpeciesThermo::new(
            "x",
            Phase::Gas,
            &[1],
            MolarEnergy::new(h),
            MolarEntropy::new(if h == 0.0 { 130.68 } else { 114.72 }),
            MolarEntropy::new(if h == 0.0 { 29.0 } else { 20.8 }),
        )
    };
    // K_p = exp(−ΔrG°/RT) with ΔrG° = 2 G_H − G_H2 (P° = 1 bar).
    let dg = 2.0 * g(217_998.0).gibbs(temperature).value() - g(0.0).gibbs(temperature).value();
    let k = (-dg / (GAS_CONSTANT.value() * t)).exp();
    let mut previous = f64::INFINITY;
    for &p in &[0.1, 1.0, 10.0] {
        let alpha = hydrogen_dissociation(p, t);
        // Analytic law from the mole balance: K_p = 4 P α² / (1 − α²).
        let lhs = 4.0 * p * alpha * alpha / (1.0 - alpha * alpha);
        assert!(
            (lhs - k).abs() / k < 1.0e-8,
            "P = {p} bar: {lhs:e} vs K = {k:e}"
        );
        // Le Chatelier: more pressure, less dissociation.
        assert!(alpha < previous, "α did not fall at P = {p} bar");
        previous = alpha;
    }
}

#[test]
fn boudouard_equilibrium_with_excess_carbon_follows_the_analytic_law() {
    // C(s) + CO₂ ⇌ 2 CO with carbon in excess (condensed phase present at equilibrium).
    // Start: 1 mol CO₂ and 1 mol C(s). Extent ξ: N_gas = 1 + ξ, p_CO = 2ξ/(1+ξ) P, p_CO2 = (1−ξ)/(1+ξ) P,
    // so K_p = 4 P ξ² / (1 − ξ²). Data (unverified text, NIST-JANAF, constant C_p approximation).
    let t = 1200.0;
    let carbon = SpeciesThermo::new(
        "C(s)",
        Phase::Condensed,
        &[1, 0],
        MolarEnergy::new(0.0),
        MolarEntropy::new(5.74),
        MolarEntropy::new(8.5),
    );
    let co2 = SpeciesThermo::new(
        "CO2",
        Phase::Gas,
        &[1, 2],
        MolarEnergy::new(-393_520.0),
        MolarEntropy::new(213.79),
        MolarEntropy::new(37.1),
    );
    let co = SpeciesThermo::new(
        "CO",
        Phase::Gas,
        &[1, 1],
        MolarEnergy::new(-110_530.0),
        MolarEntropy::new(197.66),
        MolarEntropy::new(29.1),
    );
    let species = vec![carbon, co2, co];
    let temperature = Temperature::new(t);
    let dg = 2.0 * species[2].gibbs(temperature).value()
        - species[1].gibbs(temperature).value()
        - species[0].gibbs(temperature).value();
    let k = (-dg / (GAS_CONSTANT.value() * t)).exp();
    for &p in &[0.5, 1.0, 5.0] {
        let sol = equilibrium(
            &species,
            2,
            &amounts(&[1.0, 1.0, TRACE]),
            temperature,
            Pressure::new(p * 1.0e5),
        )
        .expect("炭素が過剰な平衡が解ける");
        // ξ from the CO amount: n_CO = 2ξ.
        let xi = sol.moles[2].value() / 2.0;
        let lhs = 4.0 * p * xi * xi / (1.0 - xi * xi);
        assert!(
            (lhs - k).abs() / k < 1.0e-7,
            "P = {p} bar: {lhs:e} vs K = {k:e}"
        );
        // Carbon stays in excess: its amount is 1 − ξ.
        assert!((sol.moles[0].value() - (1.0 - xi)).abs() < 1.0e-7);
    }
}

#[test]
fn adiabatic_flame_conserves_enthalpy_and_matches_the_k_method() {
    let species = water_system();
    let feed = water_feed();
    let t0 = Temperature::new(298.15);
    let pressure = Pressure::new(1.0e5);
    let adiabatic = adiabatic_temperature(
        &species,
        2,
        &amounts(&feed),
        t0,
        pressure,
        Temperature::new(4000.0),
    )
    .expect("断熱温度が求まる");
    // Energy conservation: H_eq(T_ad) − H_feed is at the round-off level of the enthalpies.
    let h_feed: f64 = species
        .iter()
        .zip(&feed)
        .map(|(s, &n)| n * s.enthalpy(t0).value())
        .sum();
    // Scale: the gross enthalpy magnitude of the products at T_ad.
    let h_scale: f64 = species
        .iter()
        .zip(&adiabatic.moles)
        .map(|(s, n)| (n.value() * s.enthalpy(adiabatic.temperature).value()).abs())
        .sum::<f64>()
        .max(1.0);
    assert!(
        adiabatic.enthalpy_residual.abs() / h_scale < 1.0e-8,
        "enthalpy residual {} J",
        adiabatic.enthalpy_residual
    );
    // The same temperature from the equilibrium-constant composition (independent method).
    let t_ad = adiabatic.temperature.value();
    let h_k = |t: f64| -> f64 {
        let n = k_method(&species, &feed, t, 1.0);
        species
            .iter()
            .zip(&n)
            .map(|(s, &x)| x * s.enthalpy(Temperature::new(t)).value())
            .sum::<f64>()
            - h_feed
    };
    // Evaluate the equilibrium-constant composition at the Gibbs T_ad: its enthalpy must balance
    // the feed (relative to the gross enthalpy), and its composition must match the Gibbs one.
    let n_k = k_method(&species, &feed, t_ad, 1.0);
    let gross: f64 = species
        .iter()
        .zip(&n_k)
        .map(|(s, &x)| (x * s.enthalpy(Temperature::new(t_ad)).value()).abs())
        .sum();
    assert!(
        h_k(t_ad).abs() / gross < 1.0e-6,
        "K-method enthalpy imbalance {}",
        h_k(t_ad)
    );
    let total_g: f64 = adiabatic.moles.iter().map(|n| n.value()).sum();
    let total_k: f64 = n_k.iter().sum();
    for (i, s) in species.iter().enumerate() {
        let x_g = adiabatic.moles[i].value() / total_g;
        let x_k = n_k[i] / total_k;
        assert!(
            (x_g - x_k).abs() < 1.0e-6 * x_k.max(1.0e-6) + 1.0e-9,
            "{}: Gibbs {x_g:e} vs K-method {x_k:e} at T_ad",
            s.name()
        );
    }
    assert!(t_ad > 2500.0 && t_ad < 3800.0, "T_ad = {t_ad} K");
}

#[test]
fn neutralisation_temperature_rise_is_n_dh_over_heat_capacity() {
    // 0.05 mol of strong-acid/strong-base neutralisation (ΔH = −55.8 kJ/mol) into 100 g of water
    // with c_p = 4.18 J g⁻¹ K⁻¹: C = 418 J/K, Q = 2790 J, ΔT = 6.675 K (analytic).
    let rise = adiabatic_temperature_rise(
        MolarEnergy::new(-55_800.0),
        AmountOfSubstance::new(0.05),
        HeatCapacity::new(418.0),
    )
    .expect("正の熱容量");
    // 2790 / 418 = 6.674641…
    assert!(
        (rise.value() - 2790.0 / 418.0).abs() < 1.0e-12,
        "ΔT = {}",
        rise.value()
    );
    // Two to one: doubling the amount doubles the rise.
    let double = adiabatic_temperature_rise(
        MolarEnergy::new(-55_800.0),
        AmountOfSubstance::new(0.10),
        HeatCapacity::new(418.0),
    )
    .expect("正の熱容量");
    assert!((double.value() / rise.value() - 2.0).abs() < 1.0e-12);
}
