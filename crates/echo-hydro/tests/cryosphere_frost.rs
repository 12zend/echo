//! Cryosphere tests for frost needles and frost heave (T-0289): closed-system
//! expansion, water and latent-heat budgets, segregation-potential lens growth and
//! capillary supply.
//!
//! Test constants are written at the point of use:
//! - rho_w = 999.8 kg m^-3, rho_i = 917 kg m^-3, L_f = 3.34e5 J kg^-1 are the
//!   card's values (PH-10-036); porosity 0.4, saturation 1.0, h = 1 m are the card's
//!   numerical example.
//! - SP and hydraulic conductivity values are test assumptions (the card leaves
//!   material values unverified).
//!
//! Literature attributions are unverified against the original texts.

use echo_core::units::{Density, Length, Temperature, Time, Velocity};
use echo_hydro::cryosphere::frost::{
    SegregationPotential, WATER_MELTING_K, WaterBudget, can_freeze, capillary_supply_velocity,
    closed_system_heave, freezing_latent_heat, frost_needle_height, ice_expansion_ratio,
    ice_lens_thickness, segregation_lens_growth_rate,
};
use echo_hydro::cryosphere::{SpecificEnergy, TemperatureGradient};

fn rel_err(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        a.abs()
    } else {
        ((a - b) / b).abs()
    }
}

#[test]
fn closed_system_heave_matches_card_example_and_mass_based_derivation() {
    let rho_w = Density::new(999.8);
    let rho_i = Density::new(917.0);
    let ratio = ice_expansion_ratio(rho_w, rho_i).unwrap();
    assert!(rel_err(ratio, 999.8 / 917.0 - 1.0) < 1e-15);
    assert!(rel_err(ratio, 0.0903) < 1e-3);

    let heave = closed_system_heave(0.4, 1.0, Length::new(1.0), rho_w, rho_i)
        .unwrap()
        .value();
    // Independent mass-based derivation: 0.4 m^3 of water in 1 m^2 column has mass
    // 0.4 * 999.8 kg and becomes 0.4*999.8/917 m^3 of ice.
    let water_mass = 0.4 * 999.8;
    let ice_volume = water_mass / 917.0;
    let expansion = ice_volume - 0.4;
    assert!(
        rel_err(heave, expansion) < 1e-12,
        "heave={heave} expansion={expansion}"
    );
    println!(
        "closed heave = {heave:.6} m ({:.4} mm), mass-based expansion = {expansion:.6} m",
        heave * 1e3
    );
    // Card quote: 36.1 mm (three significant figures).
    assert!((heave - 0.0361).abs() < 5e-5);

    // Linear in thickness and in pore water volume fraction.
    let half_sat = closed_system_heave(0.4, 0.5, Length::new(1.0), rho_w, rho_i)
        .unwrap()
        .value();
    assert!(rel_err(half_sat * 2.0, heave) < 1e-14);
    let double_h = closed_system_heave(0.4, 1.0, Length::new(2.0), rho_w, rho_i)
        .unwrap()
        .value();
    assert!(rel_err(double_h, 2.0 * heave) < 1e-14);
    // Zero saturation gives no heave; invalid fractions are rejected.
    assert_eq!(
        closed_system_heave(0.4, 0.0, Length::new(1.0), rho_w, rho_i)
            .unwrap()
            .value(),
        0.0
    );
    assert!(closed_system_heave(1.2, 1.0, Length::new(1.0), rho_w, rho_i).is_err());
    assert!(closed_system_heave(0.4, 1.1, Length::new(1.0), rho_w, rho_i).is_err());
}

#[test]
fn water_budget_conservation_and_latent_heat_balance() {
    let rho_w = Density::new(999.8);
    let rho_i = Density::new(917.0);
    let mut budget = WaterBudget::new(0.4).unwrap();
    let initial = budget.total();
    assert!(rel_err(initial, 0.4) < 1e-15);

    budget.freeze(0.15).unwrap();
    budget.drain(0.05).unwrap();
    budget.freeze(0.1).unwrap();
    assert!(rel_err(budget.total(), initial) < 1e-15);
    assert!(rel_err(budget.liquid, 0.1) < 1e-15);
    assert!(rel_err(budget.ice, 0.25) < 1e-15);
    assert!(rel_err(budget.drained, 0.05) < 1e-15);

    // Heave of the frozen water matches the closed-system formula.
    let heave_budget = budget
        .expansion_heave(Length::new(1.0), rho_w, rho_i)
        .unwrap()
        .value();
    let heave_closed = closed_system_heave(0.25, 1.0, Length::new(1.0), rho_w, rho_i)
        .unwrap()
        .value();
    assert!(rel_err(heave_budget, heave_closed) < 1e-12);

    // Open system: supplied water increases the total by exactly the supply and can
    // later freeze, giving more heave than the closed system.
    budget.supply(0.12).unwrap();
    assert!(rel_err(budget.total(), initial + 0.12) < 1e-15);
    budget.freeze(0.12).unwrap();
    let heave_open = budget
        .expansion_heave(Length::new(1.0), rho_w, rho_i)
        .unwrap()
        .value();
    assert!(heave_open > heave_closed);

    // Overdrawing liquid is an error and leaves the budget unchanged.
    let before = budget.total();
    assert!(budget.freeze(10.0).is_err());
    assert!(budget.drain(-0.1).is_err());
    assert!(budget.freeze(-0.1).is_err());
    assert!(rel_err(budget.total(), before) < 1e-15);

    // Latent heat released by the frozen water: 0.4 m^3 per m^2 = 399.92 kg water.
    let q = freezing_latent_heat(Length::new(0.4), rho_w, SpecificEnergy::new(3.34e5))
        .unwrap()
        .value();
    assert!(rel_err(q, 0.4 * 999.8 * 3.34e5) < 1e-14);
    assert!(rel_err(q, 1.3357e8) < 1e-4, "q={q}");
    println!("freezing latent heat = {q:.6e} J/m2");
    assert_eq!(
        freezing_latent_heat(Length::new(0.0), rho_w, SpecificEnergy::new(3.34e5))
            .unwrap()
            .value(),
        0.0
    );
}

#[test]
fn segregation_lens_growth_and_frost_needle_water_mass() {
    let sp = SegregationPotential::new(1.0e-10);
    let grad = TemperatureGradient::new(10.0);
    let v = segregation_lens_growth_rate(sp, grad).unwrap().value();
    assert!(rel_err(v, 1.0e-9) < 1e-15);

    let t = 10.0 * 86_400.0_f64;
    let lens = ice_lens_thickness(sp, grad, Time::new(t)).unwrap().value();
    assert!(rel_err(lens, 1.0e-9 * t) < 1e-14);
    // Linear growth with time: doubling time doubles the lens.
    let lens2 = ice_lens_thickness(sp, grad, Time::new(2.0 * t))
        .unwrap()
        .value();
    assert!(rel_err(lens2, 2.0 * lens) < 1e-14);
    // Zero SP or zero gradient gives no lens; negative gradient is rejected.
    assert_eq!(
        ice_lens_thickness(SegregationPotential::new(0.0), grad, Time::new(t))
            .unwrap()
            .value(),
        0.0
    );
    assert_eq!(
        ice_lens_thickness(sp, TemperatureGradient::new(0.0), Time::new(t))
            .unwrap()
            .value(),
        0.0
    );
    assert!(segregation_lens_growth_rate(sp, TemperatureGradient::new(-1.0)).is_err());
    assert!(segregation_lens_growth_rate(SegregationPotential::new(-1.0), grad).is_err());

    // Capillary Darcy supply q = K_sat h_cap / L.
    let k_sat = Velocity::new(1.0e-8);
    let head = Length::new(0.5);
    let height = Length::new(0.5);
    let q = capillary_supply_velocity(k_sat, head, height)
        .unwrap()
        .value();
    assert!(rel_err(q, 1.0e-8) < 1e-15);
    assert!(capillary_supply_velocity(k_sat, head, Length::new(0.0)).is_err());
    assert!(capillary_supply_velocity(Velocity::new(-1.0), head, height).is_err());

    // Frost needle: all supplied water freezes into pure ice.
    let rho_w = Density::new(999.8);
    let rho_i = Density::new(917.0);
    let h = frost_needle_height(Velocity::new(q), Time::new(86_400.0), rho_w, rho_i)
        .unwrap()
        .value();
    // Water mass per area rho_w * q * t equals ice mass per area rho_i * h.
    let water_mass = 999.8 * q * 86_400.0;
    let ice_mass = 917.0 * h;
    assert!(
        rel_err(water_mass, ice_mass) < 1e-12,
        "water={water_mass} ice={ice_mass}"
    );
    println!(
        "lens thickness(10 d) = {lens:.6e} m, frost needle h(1 d) = {h:.6e} m, water mass = {water_mass:.6e} = ice mass {ice_mass:.6e}"
    );
    assert!(rel_err(h, q * 86_400.0 * 999.8 / 917.0) < 1e-14);

    // Freezing judgement: cold surface with water freezes; warm or dry does not.
    assert!(can_freeze(
        Temperature::new(WATER_MELTING_K - 1.0),
        Temperature::new(WATER_MELTING_K),
        true
    ));
    assert!(!can_freeze(
        Temperature::new(WATER_MELTING_K + 1.0),
        Temperature::new(WATER_MELTING_K),
        true
    ));
    assert!(!can_freeze(
        Temperature::new(WATER_MELTING_K - 1.0),
        Temperature::new(WATER_MELTING_K),
        false
    ));
}
