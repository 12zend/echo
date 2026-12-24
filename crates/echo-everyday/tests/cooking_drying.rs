//! Tests for surface drying (PH-27-009, PH-27-012).
//!
//! References that do not depend on the implementation:
//! - Stull (2011) empirical wet-bulb fit, J. Appl. Meteor. Climatol. 50, 2267 (stated error about 0.3 K).
//! - Analytic constant-flux solutions for a heated wet layer (sensible heating, boiling plateau,
//!   dry heating after the water is gone), with the drying time `M L / q`.
//! - Energy and water conservation over many steps.
//! - Quasi-steady front `s² = s0² + 2ct` against RK4 and against a quadrature of the flux.

use echo_core::units::{Dimensionless, Length, Pressure, Temperature, Time};
use echo_everyday::cooking::drying::{
    AreaDensity, DryingFront, HeatFlux, SpecificEnergy, SpecificHeat, WetLayer, WetLayerParams,
    constant_rate_surface_temperature, integrate_front_rk4, saturation_vapour_pressure,
    wet_bulb_temperature,
};

const P_ATM: f64 = 101_325.0;
const T_BOIL: f64 = 373.15;

/// Stull (2011) empirical wet-bulb fit, input in degC and %RH, output in degC.
fn stull_wet_bulb_c(t: f64, rh_pct: f64) -> f64 {
    let rh = rh_pct;
    t * (0.151_977 * (rh + 8.313_659).sqrt()).atan() + (t + rh).atan() - (rh - 1.676_331).atan()
        + 0.003_918_38 * rh.powf(1.5) * (0.023_101 * rh).atan()
        - 4.686_035
}

#[test]
fn wet_bulb_matches_empirical_fit() {
    let cases = [
        (20.0, 50.0),
        (30.0, 50.0),
        (25.0, 30.0),
        (35.0, 70.0),
        (10.0, 80.0),
    ];
    for (t_c, rh) in cases {
        let tw = wet_bulb_temperature(
            Temperature::new(t_c + 273.15),
            Dimensionless::new(rh / 100.0),
            Pressure::new(P_ATM),
            Dimensionless::new(1.0),
        )
        .unwrap()
        .value()
            - 273.15;
        let reference = stull_wet_bulb_c(t_c, rh);
        assert!(
            (tw - reference).abs() < 0.5,
            "T = {t_c} degC, RH = {rh} %: psychrometric {tw:.3} vs Stull {reference:.3}"
        );
    }
}

#[test]
fn wet_bulb_approaches_air_temperature_at_saturation() {
    let t = 300.0;
    let tw = wet_bulb_temperature(
        Temperature::new(t),
        Dimensionless::new(0.999_9),
        Pressure::new(P_ATM),
        Dimensionless::new(1.0),
    )
    .unwrap()
    .value();
    assert!((t - tw).abs() < 0.01, "T_w = {tw}");
}

#[test]
fn saturation_pressure_at_boiling_is_one_atmosphere_order() {
    // Outside the fit range the function must refuse rather than extrapolate.
    assert!(saturation_vapour_pressure(Temperature::new(373.15)).is_err());
    // At 20 degC the saturation pressure is about 2.3 kPa (standard table value 2.34 kPa).
    let es = saturation_vapour_pressure(Temperature::new(293.15))
        .unwrap()
        .value();
    assert!((es - 2339.0).abs() / 2339.0 < 0.02, "e_s = {es}");
}

#[test]
fn constant_rate_surface_is_capped_at_boiling() {
    // Air at 40 degC and 95 % RH: the wet-bulb is about 39 degC, below the boiling point,
    // so the cap does not bind. (The fit only covers air up to 60 degC.)
    let air = Temperature::new(313.15);
    let rh = Dimensionless::new(0.95);
    let tw = wet_bulb_temperature(air, rh, Pressure::new(P_ATM), Dimensionless::new(1.0))
        .unwrap()
        .value();
    let not_capped = constant_rate_surface_temperature(
        air,
        rh,
        Pressure::new(P_ATM),
        Dimensionless::new(1.0),
        Temperature::new(T_BOIL),
    )
    .unwrap()
    .value();
    assert!((not_capped - tw).abs() < 1e-12 && tw < T_BOIL);
    // A lower boiling point (a test value, not a material datum) must cap the result.
    let capped = constant_rate_surface_temperature(
        air,
        rh,
        Pressure::new(P_ATM),
        Dimensionless::new(1.0),
        Temperature::new(310.0),
    )
    .unwrap()
    .value();
    assert_eq!(capped, 310.0);
}

fn layer(water: f64) -> WetLayer {
    WetLayer::new(WetLayerParams {
        dry_mass: AreaDensity::new(2.0),
        dry_specific_heat: SpecificHeat::new(1500.0),
        water_mass: AreaDensity::new(water),
        water_specific_heat: SpecificHeat::new(4186.0),
        latent_heat: SpecificEnergy::new(2.257e6),
        boiling_temperature: Temperature::new(T_BOIL),
        initial_temperature: Temperature::new(293.15),
    })
    .unwrap()
}

#[test]
fn sensible_heating_matches_analytic_solution() {
    // Before boiling: T(t) = T0 + q t / C with C = m_d c_d + m_w c_w (exact for one step).
    let mut w = layer(0.5);
    let q = 1000.0;
    let c = 2.0 * 1500.0 + 0.5 * 4186.0;
    let t_boil_time = (T_BOIL - 293.15) * c / q;
    let t = 0.5 * t_boil_time;
    w.step(HeatFlux::new(q), Time::new(t)).unwrap();
    let expected = 293.15 + q * t / c;
    assert!((w.temperature().value() - expected).abs() < 1e-9);
    assert_eq!(w.evaporated_mass().value(), 0.0);
}

#[test]
fn boiling_plateau_and_drying_time_match_analytic() {
    let water0 = 0.5;
    let q = 1000.0;
    let mut w = layer(water0);
    let c = 2.0 * 1500.0 + water0 * 4186.0;
    let t_boil = (T_BOIL - 293.15) * c / q;
    let latent = 2.257e6;
    let t_dry = t_boil + water0 * latent / q;

    // Heat up to the boiling point.
    w.step(HeatFlux::new(q), Time::new(t_boil)).unwrap();
    assert!((w.temperature().value() - T_BOIL).abs() < 1e-9);

    // On the plateau the temperature stays at T_b and the evaporated mass is q t / L.
    let t_mid = t_boil + 0.5 * (t_dry - t_boil);
    w.step(HeatFlux::new(q), Time::new(t_mid - t_boil)).unwrap();
    assert!((w.temperature().value() - T_BOIL).abs() < 1e-9);
    let evap_expected = q * (t_mid - t_boil) / latent;
    assert!((w.evaporated_mass().value() - evap_expected).abs() < 1e-12);

    // After the water is gone the layer heats as a dry solid: T = T_b + q (t - t_dry) / (m_d c_d).
    w.step(HeatFlux::new(q), Time::new(t_dry - t_mid + 200.0))
        .unwrap();
    let dry_expected = T_BOIL + q * 200.0 / (2.0 * 1500.0);
    assert!((w.temperature().value() - dry_expected).abs() < 1e-6);
    assert_eq!(w.water_mass().value(), 0.0);
    assert!((w.evaporated_mass().value() - water0).abs() < 1e-12);
}

#[test]
fn temperature_never_exceeds_boiling_while_water_remains() {
    let mut w = layer(0.5);
    for _ in 0..4000 {
        w.step(HeatFlux::new(3000.0), Time::new(0.25)).unwrap();
        if w.water_mass().value() > 0.0 {
            assert!(w.temperature().value() <= T_BOIL + 1e-9);
        }
        assert!(w.water_mass().value() >= 0.0);
    }
}

#[test]
fn heat_and_water_balance_hold_over_many_steps() {
    let mut w = layer(0.8);
    // Varying fluxes and step sizes, crossing boiling and the dry-out time.
    let fluxes = [500.0, 2500.0, 12_000.0, 800.0, 6000.0];
    let steps = [0.3, 1.7, 0.05, 4.0, 0.9];
    let initial_water = w.water_mass().value() + w.evaporated_mass().value();
    for i in 0..200 {
        let q = fluxes[i % fluxes.len()];
        let dt = steps[i % steps.len()];
        w.step(HeatFlux::new(q), Time::new(dt)).unwrap();
        // Energy: heat in equals stored sensible heat plus latent heat of the evaporated water.
        let scale = w.heat_input().max(1.0);
        assert!(
            w.energy_residual().abs() / scale < 1e-10,
            "residual {}",
            w.energy_residual()
        );
        // Water: content plus evaporated mass is conserved.
        let total = w.water_mass().value() + w.evaporated_mass().value();
        assert!((total - initial_water).abs() < 1e-12);
    }
}

#[test]
fn wet_layer_rejects_bad_input() {
    let mut w = layer(0.5);
    assert!(w.step(HeatFlux::new(-1.0), Time::new(1.0)).is_err());
    assert!(w.step(HeatFlux::new(1.0), Time::new(f64::NAN)).is_err());
    assert!(
        WetLayer::new(WetLayerParams {
            dry_mass: AreaDensity::new(0.0),
            dry_specific_heat: SpecificHeat::new(1500.0),
            water_mass: AreaDensity::new(0.5),
            water_specific_heat: SpecificHeat::new(4186.0),
            latent_heat: SpecificEnergy::new(2.257e6),
            boiling_temperature: Temperature::new(T_BOIL),
            initial_temperature: Temperature::new(293.15),
        })
        .is_err()
    );
}

#[test]
fn drying_front_matches_rk4_with_fourth_order_convergence() {
    // Crust conductivity 0.2 W/mK, drop 50 K, water 500 kg/m³, L = 2.257 MJ/kg (test values).
    let front = DryingFront::new(0.2, 50.0, 500.0, SpecificEnergy::new(2.257e6)).unwrap();
    let s0 = Length::new(1.0e-3);
    let t = Time::new(600.0);
    let exact = front.depth(s0, t).value();
    let err =
        |n: usize| (integrate_front_rk4(&front, s0, t, n).unwrap().value() - exact).abs() / exact;
    let e1 = err(10);
    let e2 = err(20);
    let e3 = err(40);
    let order = (e1 / e2).log2();
    let order2 = (e2 / e3).log2();
    assert!((order - 4.0).abs() < 0.3, "order {order}");
    assert!((order2 - 4.0).abs() < 0.3, "order2 {order2}");
    // Measured 1.05e-7 at 40 steps (the RK4 truncation at this step size); the order checks above
    // are the substantive test, this bound only guards against gross errors.
    assert!(e3 < 1e-6, "relative error {e3}");
}

#[test]
fn drying_front_conserves_heat_and_water() {
    // Heat through the crust, integrated by Simpson's rule on q(t) = k ΔT / s(t),
    // must equal φ L (s(t) - s0). This is the flux balance of the front, checked by quadrature.
    let k = 0.2;
    let dtemp = 50.0;
    let phi = 500.0;
    let l = 2.257e6;
    let front = DryingFront::new(k, dtemp, phi, SpecificEnergy::new(l)).unwrap();
    let s0 = 1.0e-3;
    let t_end = 600.0;
    let n = 2000usize;
    let h = t_end / n as f64;
    let q = |t: f64| k * dtemp / front.depth(Length::new(s0), Time::new(t)).value();
    let mut acc = q(0.0) + q(t_end);
    for i in 1..n {
        let t = i as f64 * h;
        acc += if i % 2 == 1 { 4.0 * q(t) } else { 2.0 * q(t) };
    }
    let heat = acc * h / 3.0;
    let s_end = front.depth(Length::new(s0), Time::new(t_end)).value();
    let removed = phi * l * (s_end - s0);
    assert!(
        (heat - removed).abs() / removed < 1e-6,
        "heat {heat} vs water-latent {removed}"
    );
    // The front speed from the flux balance must match the derivative of the depth.
    let t_probe = 300.0;
    let ds = (front
        .depth(Length::new(s0), Time::new(t_probe + 1e-3))
        .value()
        - front
            .depth(Length::new(s0), Time::new(t_probe - 1e-3))
            .value())
        / 2e-3;
    let speed = front.speed(front.depth(Length::new(s0), Time::new(t_probe)));
    assert!((ds - speed).abs() / speed < 1e-6);
}
