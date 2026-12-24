//! Model tests for the phase-change module of T-0342.
//!
//! Each test checks a physical property that does not come from the implementation
//! itself: limits, scaling laws, conservation, analytic solutions or bounds.

use echo_core::units::{Acceleration, Area, Density, Length, Mass, Pressure, Temperature, Time};
use echo_fluid::phase_change::boiling;
use echo_fluid::phase_change::bubbles;
use echo_fluid::phase_change::evaporation;
use echo_fluid::phase_change::melting::{self, Curvature, EnthalpyMaterial};
use echo_fluid::phase_change::sublimation;
use echo_fluid::phase_change::{
    SpecificEnergy, SpecificHeat, SurfaceTension, ThermalConductivity, WATER_VISCOSITY_20C,
};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn evaporation_flux_limits_and_sign() {
    let t = Temperature::new(293.15);
    let p_sat = boiling::saturation_pressure(t).unwrap().value();
    let zero = evaporation::water_interface_flux(t, Pressure::new(p_sat), 1.0)
        .unwrap()
        .value();
    assert!(zero.abs() < 1e-12);

    let factor =
        evaporation::kinetic_factor(0.018_015_268, Temperature::new(263.15), 8.314_462_618)
            .unwrap();
    assert!(rel(factor, 1.144_75e-3) < 1e-4);

    let evap = evaporation::water_evaporation_flux(t, Pressure::new(0.0), 1.0)
        .unwrap()
        .value();
    let cond = evaporation::water_condensation_flux(t, Pressure::new(3000.0), 1.0)
        .unwrap()
        .value();
    assert!(evap > 0.0 && cond > 0.0);
    assert!(rel(evap, 2.54) < 5e-3);
    // Linearity in the pressure difference and in alpha.
    let half = evaporation::water_interface_flux(t, Pressure::new(p_sat * 0.5), 1.0)
        .unwrap()
        .value();
    assert!(rel(half, evap * 0.5) < 1e-9);
    let quarter = evaporation::water_interface_flux(t, Pressure::new(0.0), 0.25)
        .unwrap()
        .value();
    assert!(rel(quarter, evap * 0.25) < 1e-12);
    assert!(evaporation::water_interface_flux(t, Pressure::new(0.0), 1.5).is_err());
}

#[test]
fn evaporating_layer_conserves_cooling_invariant() {
    let initial = evaporation::LayerState {
        mass: Mass::new(1.0e-4),
        temperature: Temperature::new(293.15),
    };
    let area = Area::new(1.0e-5);
    let cp = SpecificHeat::new(4182.0);
    let l = SpecificEnergy::new(2.45e6);
    let settings = evaporation::LayerSettings {
        area,
        heat_capacity: cp,
        latent_heat: l,
        ambient_vapour_pressure: Pressure::new(1170.0),
        accommodation: 1.0,
        duration: Time::new(1.0e-3),
        steps: 200,
    };
    let history = evaporation::evolve_evaporating_layer(initial, &settings).unwrap();
    let first = history.first().copied().unwrap();
    let last = *history.last().unwrap();
    let i0 = evaporation::cooling_invariant(first, cp, l).unwrap();
    let i1 = evaporation::cooling_invariant(last, cp, l).unwrap();
    assert!((i1 - i0).abs() < 1e-7);
    assert!(last.mass.value() < first.mass.value());
    assert!(last.temperature.value() < first.temperature.value());
}

#[test]
fn boiling_threshold_and_leidenfrost_wavelengths() {
    let t_b = boiling::boiling_temperature(Pressure::new(101_325.0))
        .unwrap()
        .value();
    assert!((t_b - 373.1243).abs() < 0.05);
    assert!(
        boiling::superheat(Temperature::new(360.0), Pressure::new(101_325.0))
            .unwrap()
            .value()
            < 0.0
    );
    assert!(
        boiling::superheat(Temperature::new(380.0), Pressure::new(101_325.0))
            .unwrap()
            .value()
            > 0.0
    );
    assert!(
        boiling::saturation_pressure(Temperature::new(373.15))
            .unwrap()
            .value()
            - 101_325.0
            < 100.0
    );

    let sigma = SurfaceTension::new(0.059);
    let rho_l = Density::new(958.0);
    let rho_v = Density::new(0.6);
    let g = Acceleration::new(9.806_65);
    let lambda_c = boiling::taylor_critical_wavelength(sigma, rho_l, rho_v, g)
        .unwrap()
        .value();
    assert!(rel(lambda_c, 0.015_738) < 1e-3);
    let lambda_m = boiling::taylor_most_unstable_wavelength(sigma, rho_l, rho_v, g)
        .unwrap()
        .value();
    assert!(rel(lambda_m / lambda_c, 3.0_f64.sqrt()) < 1e-12);
    // Scaling: wavelength ~ sqrt(sigma/g).
    let lambda_c_4g = boiling::taylor_critical_wavelength(
        sigma,
        rho_l,
        rho_v,
        Acceleration::new(4.0 * g.value()),
    )
    .unwrap()
    .value();
    assert!(rel(lambda_c_4g, lambda_c * 0.5) < 1e-12);

    // Vapour film conduction q = k dT / delta.
    let q = boiling::vapour_film_heat_flux(
        Temperature::new(473.15),
        Temperature::new(373.15),
        Length::new(5.0e-5),
        ThermalConductivity::new(0.025),
    )
    .unwrap()
    .value();
    assert!(rel(q, 0.025 * 100.0 / 5.0e-5) < 1e-12);
    assert!(
        boiling::vapour_film_heat_flux(
            Temperature::new(350.0),
            Temperature::new(373.15),
            Length::new(5.0e-5),
            ThermalConductivity::new(0.025),
        )
        .is_err()
    );

    let threshold =
        boiling::leidenfrost_temperature(Temperature::new(373.15), Temperature::new(100.0), 1.0)
            .unwrap();
    assert!((threshold.value() - 473.15).abs() < 1e-12);
    assert!(boiling::vapour_film_exists(Temperature::new(480.0), threshold).unwrap());
    assert!(!boiling::vapour_film_exists(Temperature::new(460.0), threshold).unwrap());
}

#[test]
fn stefan_limits_and_gibbs_thomson() {
    let lambda = melting::stefan_lambda(0.01).unwrap();
    assert!(rel(lambda, 0.070_593) < 1e-5);
    let asym = (0.01_f64 / 2.0).sqrt() * (1.0 - 0.01 / 6.0);
    assert!(rel(lambda, asym) < 2e-3);
    assert!(melting::stefan_lambda(0.0).is_err());
    assert!(melting::stefan_lambda(-1.0).is_err());

    let s1 = melting::stefan_front_position(1.0e-7, Time::new(1.0), 0.5)
        .unwrap()
        .value();
    let s4 = melting::stefan_front_position(1.0e-7, Time::new(4.0), 0.5)
        .unwrap()
        .value();
    assert!(rel(s4, 2.0 * s1) < 1e-12);

    let gamma = SurfaceTension::new(0.03);
    let tm = Temperature::new(273.15);
    let rho = Density::new(916.7);
    let lf = SpecificEnergy::new(333_550.0);
    let d_sphere =
        melting::gibbs_thomson_depression(Curvature::new(2.0 / 1.0e-6), gamma, tm, rho, lf)
            .unwrap()
            .value();
    assert!(rel(d_sphere, 0.0536) < 2e-3);
    let d_planar = melting::gibbs_thomson_depression(Curvature::new(0.0), gamma, tm, rho, lf)
        .unwrap()
        .value();
    assert_eq!(d_planar, 0.0);
}

#[test]
fn enthalpy_solver_matches_one_phase_stefan() {
    let tm = 273.15_f64;
    let superheat = 20.0_f64;
    let latent = 333_550.0;
    let liquid = EnthalpyMaterial {
        density: Density::new(999.8),
        specific_heat: SpecificHeat::new(4216.0),
        latent_heat: SpecificEnergy::new(latent),
        conductivity: ThermalConductivity::new(0.561),
        melting_temperature: Temperature::new(tm),
    };
    let ice = EnthalpyMaterial {
        density: Density::new(916.7),
        specific_heat: SpecificHeat::new(2050.0),
        latent_heat: SpecificEnergy::new(latent),
        conductivity: ThermalConductivity::new(2.2),
        melting_temperature: Temperature::new(tm),
    };
    let duration = Time::new(12.0);
    let length = Length::new(0.012);
    let cells = 180;
    let melt = melting::solve_stefan_1d(
        &liquid,
        Temperature::new(tm),
        Temperature::new(tm + superheat),
        length,
        cells,
        duration,
    )
    .unwrap();
    let freeze = melting::solve_stefan_1d(
        &ice,
        Temperature::new(tm),
        Temperature::new(tm - superheat),
        length,
        cells,
        duration,
    )
    .unwrap();
    let ste_l = 4216.0 * superheat / latent;
    let ste_s = 2050.0 * superheat / latent;
    let s_melt_expected = 2.0
        * melting::stefan_lambda(ste_l).unwrap()
        * (liquid.thermal_diffusivity().unwrap() * duration.value()).sqrt();
    let s_freeze_expected = 2.0
        * melting::stefan_lambda(ste_s).unwrap()
        * (ice.thermal_diffusivity().unwrap() * duration.value()).sqrt();
    let s_melt = *melt.fronts.last().unwrap();
    let s_freeze = *freeze.fronts.last().unwrap();
    assert!(
        rel(s_melt, s_melt_expected) < 0.01,
        "melt {s_melt} vs {s_melt_expected}"
    );
    assert!(
        rel(s_freeze, s_freeze_expected) < 0.01,
        "freeze {s_freeze} vs {s_freeze_expected}"
    );
    // The frozen thickness should grow monotonically.
    assert!(freeze.fronts.windows(2).all(|w| w[1] >= w[0] - 1e-12));
}

#[test]
fn sublimation_and_frost_properties() {
    let e_t = sublimation::ice_saturation_pressure(Temperature::new(273.16))
        .unwrap()
        .value();
    assert!(rel(e_t, 611.657) < 1e-4);
    let e263 = sublimation::ice_saturation_pressure(Temperature::new(263.15))
        .unwrap()
        .value();
    let ew263 = sublimation::water_saturation_pressure(Temperature::new(263.15))
        .unwrap()
        .value();
    assert!(rel(e263, 259.9) < 1e-3);
    assert!(rel(ew263 / e263, 1.10) < 5e-3);

    let tf = sublimation::frost_point(Pressure::new(259.9))
        .unwrap()
        .value();
    let td = sublimation::dew_point(Pressure::new(259.9))
        .unwrap()
        .value();
    assert!((tf - 263.15).abs() < 0.01);
    assert!((td - 261.92).abs() < 0.05);
    assert!(tf > td);

    let j0 = sublimation::sublimation_flux(Temperature::new(263.15), Pressure::new(e263), 1.0)
        .unwrap()
        .value();
    assert!(j0.abs() < 1e-12);
    let j_up = sublimation::sublimation_flux(Temperature::new(263.15), Pressure::new(0.0), 1.0)
        .unwrap()
        .value();
    assert!(rel(j_up, 259.9 * 1.145e-3) < 5e-3);

    let j_zero = sublimation::frost_deposition_flux(
        Temperature::new(tf),
        Temperature::new(tf),
        Pressure::new(259.9),
        echo_fluid::phase_change::MassTransferCoefficient::new(0.01),
    )
    .unwrap()
    .value();
    assert!(j_zero.abs() < 1e-10);
    let j_cold = sublimation::frost_deposition_flux(
        Temperature::new(255.0),
        Temperature::new(273.15),
        Pressure::new(259.9),
        echo_fluid::phase_change::MassTransferCoefficient::new(0.01),
    )
    .unwrap()
    .value();
    assert!(j_cold > 0.0);
    assert!(sublimation::ice_saturation_pressure(Temperature::new(300.0)).is_err());
    assert!(sublimation::frost_point(Pressure::new(1.0e9)).is_err());
}

#[test]
fn bubbles_foam_scaling_and_limits() {
    let r = Length::new(1.0e-3);
    let p0 = Pressure::new(101_325.0);
    let rho = Density::new(998.0);
    let sigma = SurfaceTension::new(0.0728);

    let f = bubbles::minnaert_frequency(r, p0, 1.4, rho)
        .unwrap()
        .value();
    assert!(rel(f, 3286.5) < 1e-3);
    let f2 = bubbles::minnaert_frequency(Length::new(2.0e-3), p0, 1.4, rho)
        .unwrap()
        .value();
    assert!(rel(f2, f * 0.5) < 1e-12);

    let rp = bubbles::RayleighPlesset {
        radius: r,
        ambient_pressure: p0,
        surface_tension: sigma,
        liquid_density: rho,
        liquid_viscosity: WATER_VISCOSITY_20C,
        heat_capacity_ratio: 1.4,
    };
    let period = rp.period(1.0e-3, 400).unwrap().value();
    let f_rp = 1.0 / period;
    assert!(rel(f_rp, f) < 2e-3);

    let laplace = bubbles::laplace_pressure(sigma, r).unwrap().value();
    assert!(rel(laplace, 145.6) < 1e-9);
    assert!(bubbles::laplace_pressure(sigma, Length::new(0.0)).is_err());

    let h0 = Length::new(1.0e-6);
    let h1 = Length::new(1.0e-7);
    let a = Length::new(1.0e-3);
    let dp = Pressure::new(100.0);
    let t_analytic = bubbles::reynolds_drainage_time(h0, h1, a, dp, WATER_VISCOSITY_20C)
        .unwrap()
        .value();
    let run = bubbles::simulate_reynolds_drainage(h0, h1, a, dp, WATER_VISCOSITY_20C, 100).unwrap();
    assert!(rel(run.time_to_h1, t_analytic) < 1e-4);
    // Time scales as mu a^2 / dp.
    let t2 = bubbles::reynolds_drainage_time(h0, h1, Length::new(2.0e-3), dp, WATER_VISCOSITY_20C)
        .unwrap()
        .value();
    assert!(rel(t2, 4.0 * t_analytic) < 1e-12);
    let rate0 = bubbles::reynolds_drainage_rate(h0, a, Pressure::new(0.0), WATER_VISCOSITY_20C)
        .unwrap()
        .value();
    assert_eq!(rate0, 0.0);

    let v1 = bubbles::taylor_culick_speed(sigma, rho, Length::new(100.0e-9))
        .unwrap()
        .value();
    let v2 = bubbles::taylor_culick_speed(sigma, rho, Length::new(10.0e-6))
        .unwrap()
        .value();
    assert!(rel(v1, 38.2) < 1e-3);
    assert!(rel(v2, 3.82) < 1e-3);
    let v_one = bubbles::one_sided_retraction_speed(sigma, rho, Length::new(100.0e-9))
        .unwrap()
        .value();
    assert!(rel(v1 / v_one, 2.0_f64.sqrt()) < 1e-12);

    let rn = bubbles::coalesced_radius(r, Length::new(2.0e-3))
        .unwrap()
        .value();
    let vratio = rn.powi(3) / (1.0e-9 + 8.0e-9);
    assert!(rel(vratio, 1.0) < 1e-12);
    let req = bubbles::coalesced_radius(r, r).unwrap().value();
    assert!(rel(req, 2.0_f64.cbrt() * r.value()) < 1e-12);
    assert!(bubbles::film_ruptures(Length::new(1.0e-7), Length::new(1.0e-7)).unwrap());
    assert!(!bubbles::film_ruptures(Length::new(1.1e-7), Length::new(1.0e-7)).unwrap());
}
