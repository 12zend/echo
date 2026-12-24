//! Tests of the battery ageing models (PH-24-004..007).

use echo_chem::battery_ageing::degradation::{
    arrhenius_factor, calendar_capacity_loss, calendar_rate, cycle_capacity_loss,
    degraded_resistance,
};
use echo_chem::battery_ageing::dendrite::{
    dendrite_criterion, limiting_current, plating_favourable, sand_time,
};
use echo_chem::battery_ageing::sei::{
    diffusion_limited_rate, diffusion_limited_thickness, film_charge_per_area, film_resistance,
    reduction_is_favourable, side_reaction_current, thickness_from_rate, thickness_rate,
};
use echo_chem::battery_ageing::thermal::{
    LumpedCell, SideReaction, ThermalState, adiabatic_temperature_rise, cooling_power,
    electrochemical_heat, integrate_lumped, semenov_margin, side_reaction_power,
};
use echo_chem::battery_ageing::{
    Area, BatteryError, Concentration, Conductivity, CurrentDensity, Density, Diffusivity,
    ElectricCharge, ElectricCurrent, Frequency, HeatTransfer, Length, Mass, MolarEnergy, MolarMass,
    Power, Resistance, SpecificEnergy, SpecificHeat, Temperature, Time, Voltage,
};

#[test]
fn sei_follows_mass_balance_and_charge_conservation() {
    let t = Temperature::new(298.15);
    let j = side_reaction_current(
        CurrentDensity::new(1.0e-5),
        0.5,
        1,
        t,
        Voltage::new(0.70),
        Voltage::new(0.80),
    )
    .unwrap();
    assert!(j.value() < 0.0, "reduction current must be negative");
    let m = MolarMass::new(0.07389);
    let rho = Density::new(2100.0);
    let rate = thickness_rate(j, m, rho, 1).unwrap();
    let d = thickness_from_rate(rate, Time::new(86_400.0)).unwrap();
    let expected = 0.07389 * j.value().abs() * 86_400.0 / (96_485.332_12 * 2100.0);
    assert!((d.value() - expected).abs() / expected < 1e-12);
    // Charge stored in the film equals the charge passed.
    let q = film_charge_per_area(d, m, rho, 1).unwrap();
    assert!((q.value() - j.value().abs() * 86_400.0).abs() / q.value() < 1e-12);
    // Above E_SEI the current is essentially zero.
    let j_hi = side_reaction_current(
        CurrentDensity::new(1.0e-5),
        0.5,
        1,
        t,
        Voltage::new(1.2),
        Voltage::new(0.8),
    )
    .unwrap();
    assert!(j_hi.value().abs() / j.value().abs() < 1e-3);
    assert!(reduction_is_favourable(Voltage::new(0.7), Voltage::new(0.8)).unwrap());
    assert!(!reduction_is_favourable(Voltage::new(0.9), Voltage::new(0.8)).unwrap());
}

#[test]
fn sei_diffusion_limited_growth_obeys_sqrt_t() {
    let m = MolarMass::new(0.07389);
    let rho = Density::new(2100.0);
    let d = Diffusivity::new(1.0e-18);
    let c = Concentration::new(500.0);
    let t1 = Time::new(1.0);
    let t4 = Time::new(4.0);
    let x1 = diffusion_limited_thickness(Length::new(0.0), m, rho, d, c, t1)
        .unwrap()
        .value();
    let x4 = diffusion_limited_thickness(Length::new(0.0), m, rho, d, c, t4)
        .unwrap()
        .value();
    assert!((x4 / x1 - 2.0).abs() < 1e-12, "sqrt-t scaling");
    let rate = diffusion_limited_rate(Length::new(x1), m, rho, d, c).unwrap();
    let coef = (0.07389 / 2100.0) * 1e-18 * 500.0;
    assert!((rate.value() - coef / x1).abs() / rate.value() < 1e-12);
    let r = film_resistance(Length::new(x1), Conductivity::new(1e-6), 2.0).unwrap();
    assert!((r.value() - x1 / 2e-6).abs() / r.value() < 1e-12);
}

#[test]
fn sand_time_and_limiting_current_dimensions_and_scaling() {
    let d = Diffusivity::new(1.0e-10);
    let c = Concentration::new(1000.0);
    let j = CurrentDensity::new(10.0);
    let tau = sand_time(d, c, j, 0.4, 1).unwrap();
    // Card numerical example: about 2.03e4 s.
    assert!((tau.value() - 2.0316e4).abs() / tau.value() < 0.01);
    let tau2 = sand_time(d, c, CurrentDensity::new(20.0), 0.4, 1).unwrap();
    assert!((tau.value() / tau2.value() - 4.0).abs() < 1e-12);
    // j_lim for a 50 um gap: F D c0 / ((1 - t+) L) ~ 321.6 A m^-2 (card corrected).
    let jl = limiting_current(d, c, 0.4, Length::new(50.0e-6), 1).unwrap();
    assert!((jl.value() - 321.6).abs() < 0.1, "got {}", jl.value());
    assert!(plating_favourable(Voltage::new(-0.1), Voltage::new(0.0)).unwrap());
    assert!(!plating_favourable(Voltage::new(0.1), Voltage::new(0.0)).unwrap());
    let crit = dendrite_criterion(
        Voltage::new(-0.1),
        Voltage::new(0.0),
        CurrentDensity::new(400.0),
        d,
        c,
        0.4,
        Length::new(50.0e-6),
        1,
        Time::new(1.0e6),
    )
    .unwrap();
    assert!(crit.dendritic());
}

#[test]
fn ageing_rates_follow_arrhenius_and_sqrt_laws() {
    let t_ref = Temperature::new(298.15);
    let ea = MolarEnergy::new(50_000.0);
    let ratio = arrhenius_factor(ea, Temperature::new(318.15), t_ref).unwrap();
    // Card numerical example: about 3.55 between 25 C and 45 C.
    assert!((ratio - 3.55).abs() < 0.05, "got {ratio}");
    let k = calendar_rate(Frequency::new(1e-10), ea, t_ref, t_ref).unwrap();
    assert!((k.value() - 1e-10).abs() < 1e-22);
    let q_cal =
        calendar_capacity_loss(k, 1.0, ElectricCharge::new(7200.0), Time::new(3.15576e7)).unwrap();
    assert!((q_cal.value() - 7200.0 * 1e-10 * 3.15576e7).abs() < 1e-9);
    let q1 = cycle_capacity_loss(0.1, ElectricCharge::new(1e6)).unwrap();
    let q4 = cycle_capacity_loss(0.1, ElectricCharge::new(4e6)).unwrap();
    assert!((q4.value() / q1.value() - 2.0).abs() < 1e-12);
    let r0 = Resistance::new(0.05);
    let r = degraded_resistance(
        r0,
        2.0,
        2.0,
        ElectricCharge::new(720.0),
        ElectricCharge::new(7200.0),
    )
    .unwrap();
    assert!((r.value() - 0.05 * (1.0 + 2.0 * 2.0 * 0.1)).abs() < 1e-15);
}

#[test]
fn thermal_lumped_model_conserves_energy_and_relaxes_to_ambient() {
    let cell = LumpedCell {
        mass: Mass::new(0.05),
        specific_heat: SpecificHeat::new(1000.0),
        area: Area::new(0.012),
        heat_transfer: HeatTransfer::new(10.0),
        ambient: Temperature::new(298.15),
    };
    let reaction = SideReaction {
        reactant_mass: Mass::new(0.0),
        frequency: Frequency::new(1e13),
        activation_energy: MolarEnergy::new(100_000.0),
        reaction_heat: SpecificEnergy::new(5e5),
    };
    let init = ThermalState {
        temperature: Temperature::new(360.0),
        remaining: 0.0,
    };
    let path = integrate_lumped(
        &cell,
        &reaction,
        0.0,
        init,
        Power::new(0.0),
        Time::new(1000.0),
        2000,
    )
    .unwrap();
    let tau: f64 = 0.05 * 1000.0 / (10.0 * 0.012);
    let expected = 298.15 + (360.0 - 298.15) * (-1000.0 / tau).exp();
    let got = path.last().unwrap().1.temperature.value();
    assert!((got - expected).abs() < 1e-8 * expected);

    // Adiabatic rise and heat balance with a side reaction.
    let reactive = SideReaction {
        reactant_mass: Mass::new(0.005),
        ..reaction
    };
    let dt_ad = adiabatic_temperature_rise(&cell, &reactive).unwrap();
    assert!((dt_ad.value() - 0.005 * 5e5 / (0.05 * 1000.0)).abs() < 1e-12);
    let q_ec = electrochemical_heat(
        ElectricCurrent::new(2.0),
        Voltage::new(3.7),
        Voltage::new(3.55),
        -0.0004,
        Temperature::new(350.0),
    )
    .unwrap();
    assert!(q_ec.value() > 0.0);
    let p = side_reaction_power(&reactive, 1.0, Temperature::new(350.0), 0.0).unwrap();
    let cool = cooling_power(&cell, Temperature::new(350.0)).unwrap();
    assert!(p.value() >= 0.0 && cool.value() > 0.0);
    let m = semenov_margin(&cell, &reactive, Temperature::new(400.0), 0.0).unwrap();
    assert!(m > -10.0 && m < 1e6);

    // Energy balance over a reactive run with heat input.
    let path = integrate_lumped(
        &cell,
        &reactive,
        0.0,
        ThermalState {
            temperature: Temperature::new(350.0),
            remaining: 1.0,
        },
        q_ec,
        Time::new(100.0),
        2_000,
    )
    .unwrap();
    let mcp = 0.05 * 1000.0;
    let mut heat_in = 0.0;
    let mut heat_out = 0.0;
    for pair in path.windows(2) {
        let (t0, s0) = pair[0];
        let (t1, s1) = pair[1];
        let dt = t1.value() - t0.value();
        let q0 = q_ec.value()
            + side_reaction_power(&reactive, s0.remaining, s0.temperature, 0.0)
                .unwrap()
                .value();
        let q1 = q_ec.value()
            + side_reaction_power(&reactive, s1.remaining, s1.temperature, 0.0)
                .unwrap()
                .value();
        heat_in += 0.5 * (q0 + q1) * dt;
        let c0 = cooling_power(&cell, s0.temperature).unwrap().value();
        let c1 = cooling_power(&cell, s1.temperature).unwrap().value();
        heat_out += 0.5 * (c0 + c1) * dt;
    }
    let stored = mcp
        * (path.last().unwrap().1.temperature.value()
            - path.first().unwrap().1.temperature.value());
    assert!((heat_in - heat_out - stored).abs() / heat_in < 1e-5);
}

#[test]
fn invalid_inputs_are_rejected() {
    assert!(matches!(
        sand_time(
            Diffusivity::new(0.0),
            Concentration::new(1.0),
            CurrentDensity::new(1.0),
            0.4,
            1
        ),
        Err(BatteryError::InvalidInput(_))
    ));
    assert!(matches!(
        side_reaction_current(
            CurrentDensity::new(1e-5),
            1.0,
            1,
            Temperature::new(300.0),
            Voltage::new(0.7),
            Voltage::new(0.8)
        ),
        Err(BatteryError::InvalidInput(_))
    ));
    assert!(matches!(
        cycle_capacity_loss(-1.0, ElectricCharge::new(1.0)),
        Err(BatteryError::InvalidInput(_))
    ));
}
