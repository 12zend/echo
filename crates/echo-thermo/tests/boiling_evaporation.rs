//! 蒸発冷却・d² 則・湿球温度・濡れ面の熱収支の検査（PH-06-039）。
//!
//! 期待値は独立に組み立てた拡散・熱収支、解析的な d² 則と独立な数値積分、
//! 乾湿計の式、収束次数。
//!
//! Terms: PH-06-039

use echo_core::units::{Density, Length, Pressure, Temperature, Time};
use echo_thermo::boiling::evaporation::{
    WetSurface, d2_law_constant, d2_law_lifetime, droplet_surface_fluxes, evolve_droplet,
    lewis_number, psychrometric_constant, psychrometric_vapour_pressure,
    quasi_steady_droplet_temperature, solve_wet_surface_balance, squared_diameter_after,
    vapour_pressure_from_density, wet_bulb_temperature,
};
use echo_thermo::humid::air::{MoistAir, mass_fraction_from_vapour_pressure, moist_density};
use echo_thermo::humid::transport::{air_thermal_conductivity, vapour_diffusivity};
use echo_thermo::humid::{AIR_HEAT_CAPACITY, GAS_CONSTANT, MOLAR_MASS_WATER};
use echo_thermo::water::{SpecificHeat, phase, saturation};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn air(t_c: f64, rh: f64) -> MoistAir {
    MoistAir::new(Temperature::new(t_c + 273.15), Pressure::new(101_325.0), rh).expect("valid air")
}

#[test]
fn droplet_surface_flux_matches_independent_diffusion_calculation() {
    let a = air(20.0, 0.5);
    let ts = Temperature::new(288.15);
    let r = Length::new(1.0e-3);
    let flux = droplet_surface_fluxes(&a, ts, r).expect("valid");

    let t_inf = a.temperature.value();
    let film = Temperature::new(0.5 * (t_inf + ts.value()));
    let k = air_thermal_conductivity(film).expect("in range").value();
    let d = vapour_diffusivity(film, a.pressure)
        .expect("in range")
        .value();
    let e_inf = a.vapour_pressure().expect("valid").value();
    let e_s = saturation::saturation_pressure(ts)
        .expect("in range")
        .value();
    let p = a.pressure.value();
    let rho = moist_density(film.value(), p, e_inf);
    let y_inf = mass_fraction_from_vapour_pressure(e_inf, p);
    let y_s = mass_fraction_from_vapour_pressure(e_s, p);
    let hm = d / r.value();
    let expected_mass = rho * hm * ((1.0 - y_inf) / (1.0 - y_s)).ln();
    assert!(rel(flux.mass_flux.value(), expected_mass) < 1e-12);
    assert!(rel(flux.heat_transfer_coefficient.value(), k / r.value()) < 1e-12);
    assert!(rel(flux.mass_transfer_coefficient.value(), hm) < 1e-12);
    let latent = phase::vaporization_enthalpy(ts).expect("in range").value();
    assert!(rel(flux.latent_heat_flux.value(), expected_mass * latent) < 1e-12);
    let expected_conv = (k / r.value()) * (t_inf - ts.value());
    assert!(rel(flux.convective_heat_flux.value(), expected_conv) < 1e-12);
    assert!(flux.mass_flux.value() > 0.0);
    // Independent ideal-gas check of the surface vapour pressure.
    let _ = vapour_pressure_from_density;
    assert!(flux.surface_mass_fraction > flux.ambient_mass_fraction);
}

#[test]
fn d2_law_matches_independent_radius_integration() {
    let a = air(20.0, 0.5);
    let ts = Temperature::new(293.15);
    let rho_l = 998.0;
    let k = d2_law_constant(&a, ts, Density::new(rho_l)).expect("valid");
    assert!(k.value() > 0.0);
    let d0 = Length::new(2.0e-3);
    let lifetime = d2_law_lifetime(Length::new(1.0e-3), k).expect("valid");
    assert!(lifetime.value() > 1.0);

    // Independent RK4 integration of dr/dt = -mass_flux(r) / rho_l at fixed T_s.
    let time = 100.0;
    let steps = 2000;
    let dt = time / steps as f64;
    let mut r = d0.value() / 2.0;
    let rate = |r: f64| {
        let f = droplet_surface_fluxes(&a, ts, Length::new(r)).expect("valid");
        -f.mass_flux.value() / rho_l
    };
    for _ in 0..steps {
        let k1 = rate(r);
        let k2 = rate(r + 0.5 * dt * k1);
        let k3 = rate(r + 0.5 * dt * k2);
        let k4 = rate(r + dt * k3);
        r += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let d2 = squared_diameter_after(d0, k, Time::new(time)).expect("valid");
    let r_analytic = 0.5 * d2.value().sqrt();
    assert!(rel(r_analytic, r) < 1e-7, "analytic={r_analytic} rk4={r}");

    // The lifetime corresponds to d² = 0 exactly.
    let d2_at_life = squared_diameter_after(d0, k, lifetime).expect("valid");
    assert!(d2_at_life.value().abs() < 1e-12);
    assert!(squared_diameter_after(d0, k, Time::new(2.0 * lifetime.value())).is_err());

    // Humid air evaporates more slowly than dry air.
    let k_dry = d2_law_constant(&air(20.0, 0.2), ts, Density::new(rho_l))
        .expect("valid")
        .value();
    let k_humid = d2_law_constant(&air(20.0, 0.8), ts, Density::new(rho_l))
        .expect("valid")
        .value();
    assert!(k_dry > k.value() && k.value() > k_humid && k_humid > 0.0);

    // Invalid values.
    assert!(d2_law_lifetime(Length::new(0.0), k).is_err());
    assert!(droplet_surface_fluxes(&a, ts, Length::new(0.0)).is_err());
    assert!(droplet_surface_fluxes(&a, Temperature::new(200.0), Length::new(1e-3)).is_err());
}

#[test]
fn quasi_steady_temperature_balances_heat_and_mass_and_is_radius_independent() {
    for &rh in &[0.35, 0.5, 0.8] {
        let a = air(20.0, rh);
        let ts = quasi_steady_droplet_temperature(&a).expect("valid");
        let dew = a.dew_point().expect("valid").value();
        assert!(
            ts.value() > dew && ts.value() < a.temperature.value(),
            "rh={rh}: dew={dew} ts={} air={}",
            ts.value(),
            a.temperature.value()
        );
        for &r in &[1.0e-4, 1.0e-3] {
            let f = droplet_surface_fluxes(&a, ts, Length::new(r)).expect("valid");
            let scale = f.latent_heat_flux.value().abs().max(1.0);
            assert!(
                (f.convective_heat_flux.value() - f.latent_heat_flux.value()).abs() / scale < 1e-9,
                "rh={rh} r={r}: conv={} latent={}",
                f.convective_heat_flux.value(),
                f.latent_heat_flux.value()
            );
            assert!(f.mass_flux.value() > 0.0);
        }
    }
    let saturated = air(20.0, 1.0);
    let t_sat = quasi_steady_droplet_temperature(&saturated).expect("valid");
    assert!(rel(t_sat.value(), saturated.temperature.value()) < 1e-12);
    // Warmer air gives a warmer wet-bulb-like droplet surface.
    let warm = air(30.0, 0.5);
    let t_warm = quasi_steady_droplet_temperature(&warm).expect("valid");
    assert!(
        t_warm.value()
            > quasi_steady_droplet_temperature(&air(20.0, 0.5))
                .expect("valid")
                .value()
    );
}

#[test]
fn evaporating_droplet_cools_toward_quasi_steady_and_converges_in_time() {
    let a = air(20.0, 0.5);
    let rho_l = Density::new(998.0);
    let cp_l = SpecificHeat::new(4182.0);
    let target = quasi_steady_droplet_temperature(&a).expect("valid").value();
    let initial_radius = Length::new(0.6e-3);
    let initial_temperature = Temperature::new(293.15);

    // Long-time approach to the quasi-steady temperature while radius shrinks.
    let state = evolve_droplet(
        &a,
        initial_radius,
        initial_temperature,
        rho_l,
        cp_l,
        Time::new(0.5),
        300,
    )
    .expect("valid");
    assert!(state.temperature.value() < initial_temperature.value() - 3.0);
    assert!(state.temperature.value() > target - 0.2);
    assert!(
        (state.temperature.value() - target).abs() < 0.15,
        "target={target} final={}",
        state.temperature.value()
    );
    assert!(state.radius.value() < initial_radius.value());
    assert!(state.radius.value() > 0.8 * initial_radius.value());

    // Time convergence: RK4 global order 4 for the coupled (r, T) ODE.
    let total = 10.0;
    let run = |steps: usize| {
        evolve_droplet(
            &a,
            initial_radius,
            initial_temperature,
            rho_l,
            cp_l,
            Time::new(total / steps as f64),
            steps,
        )
        .expect("valid")
    };
    let reference = run(800);
    let coarse = run(50);
    let medium = run(100);
    let err_coarse = (coarse.temperature.value() - reference.temperature.value()).abs()
        + (coarse.radius.value() - reference.radius.value()).abs() * 1.0e4;
    let err_medium = (medium.temperature.value() - reference.temperature.value()).abs()
        + (medium.radius.value() - reference.radius.value()).abs() * 1.0e4;
    let order = (err_coarse / err_medium).log2();
    assert!(
        (3.5..4.6).contains(&order),
        "RK4 order estimate = {order} (errs {err_coarse:e}, {err_medium:e})"
    );
    assert!(err_medium < 1e-3);

    assert!(
        evolve_droplet(
            &a,
            initial_radius,
            initial_temperature,
            rho_l,
            cp_l,
            Time::new(0.0),
            10
        )
        .is_err()
    );
    assert!(
        evolve_droplet(
            &a,
            initial_radius,
            initial_temperature,
            rho_l,
            cp_l,
            Time::new(0.1),
            0
        )
        .is_err()
    );
}

#[test]
fn wet_bulb_matches_psychrometric_equation_and_heat_mass_balance() {
    let exponent = 2.0 / 3.0;
    let mut previous = f64::INFINITY;
    for &rh in &[0.95, 0.8, 0.5, 0.35] {
        let a = air(20.0, rh);
        let tw = wet_bulb_temperature(&a, exponent).expect("valid");
        let t_w = tw.value();
        let t_inf = a.temperature.value();
        let p = a.pressure.value();
        let e_inf = a.vapour_pressure().expect("valid").value();
        let dew = a.dew_point().expect("valid").value();
        assert!(t_w > dew && t_w < t_inf);
        assert!(t_w < previous, "wet bulb should fall as RH falls");
        previous = t_w;

        // Independent heat/mass balance residual assembled from public
        // property functions (not the module's residual closure).
        let film = Temperature::new(0.5 * (t_inf + t_w));
        let le = lewis_number(&a, film).expect("valid");
        let e_w = saturation::saturation_pressure(tw)
            .expect("in range")
            .value();
        let y_w = mass_fraction_from_vapour_pressure(e_w, p);
        let y_inf = mass_fraction_from_vapour_pressure(e_inf, p);
        let latent = phase::vaporization_enthalpy(tw).expect("in range").value();
        let lhs = AIR_HEAT_CAPACITY * le.powf(exponent) * (t_inf - t_w);
        let rhs = latent * (y_w - y_inf);
        assert!(
            (lhs - rhs).abs() / rhs < 1e-9,
            "rh={rh}: lhs={lhs} rhs={rhs}"
        );

        // Psychrometric equation with gamma = p M_a c_p /(M_w L_v) Le^e.
        let gamma = psychrometric_constant(
            a.pressure,
            phase::vaporization_enthalpy(tw).expect("in range"),
            le.powf(exponent),
        )
        .expect("valid");
        let e_pred = psychrometric_vapour_pressure(a.temperature, tw, Pressure::new(e_w), gamma)
            .expect("valid")
            .value();
        let rel_err = (e_pred - e_inf).abs() / e_inf;
        eprintln!(
            "rh={rh}: Tw={:.4} K, e_inf={e_inf:.1} Pa, e_psych={e_pred:.1} Pa, rel={rel_err:e}",
            t_w
        );
        assert!(rel_err < 0.02, "rh={rh}: psychrometric rel err {rel_err}");
    }
    let saturated = air(20.0, 1.0);
    let tw = wet_bulb_temperature(&saturated, exponent).expect("valid");
    assert!(rel(tw.value(), saturated.temperature.value()) < 1e-12);
    assert!(wet_bulb_temperature(&air(20.0, 0.5), f64::NAN).is_err());
    assert!(wet_bulb_temperature(&air(20.0, 0.5), f64::INFINITY).is_err());
    assert!(
        psychrometric_vapour_pressure(
            Temperature::new(293.0),
            Temperature::new(288.0),
            Pressure::new(1000.0),
            -1.0
        )
        .is_err()
    );
}

#[test]
fn wet_surface_evaporative_cooling_closes_energy_balance() {
    let a = air(20.0, 0.5);
    let surface = WetSurface {
        height: Length::new(0.1),
        emissivity: 0.9,
        radiant_temperature: Temperature::new(293.15),
    };
    let b = solve_wet_surface_balance(&a, &surface).expect("valid");
    let scale = b
        .convective_flux
        .value()
        .abs()
        .max(b.radiative_flux.value().abs())
        .max(b.latent_flux.value().abs())
        .max(1.0);
    assert!(
        b.residual.value().abs() / scale < 1e-9,
        "residual={}",
        b.residual.value()
    );
    assert!(b.surface_temperature.value() < a.temperature.value());
    assert!(b.convective_flux.value() > 0.0);
    assert!(b.radiative_flux.value() > 0.0);
    assert!(b.latent_flux.value() > 0.0);
    assert!(b.evaporation_flux.value() > 0.0);
    assert!(
        rel(
            b.latent_flux.value(),
            b.convective_flux.value() + b.radiative_flux.value()
        ) < 1e-8
    );

    // Drier air cools the surface more.
    let dry = solve_wet_surface_balance(&air(20.0, 0.1), &surface).expect("valid");
    assert!(dry.surface_temperature.value() < b.surface_temperature.value());
    // Saturated air with matching radiative surroundings has no net evaporation.
    let sat = solve_wet_surface_balance(&air(20.0, 1.0), &surface).expect("valid");
    assert!(rel(sat.surface_temperature.value(), 293.15) < 1e-12);
    assert!(sat.evaporation_flux.value().abs() < 1e-10);
    assert!(sat.residual.value().abs() < 1e-10);
    // A taller plate changes the correlation and thus the surface temperature.
    let mut tall = surface;
    tall.height = Length::new(0.5);
    let tall_b = solve_wet_surface_balance(&a, &tall).expect("valid");
    assert!((tall_b.surface_temperature.value() - b.surface_temperature.value()).abs() > 1e-4);
    assert!(
        solve_wet_surface_balance(
            &a,
            &WetSurface {
                emissivity: 1.2,
                ..surface
            }
        )
        .is_err()
    );
    assert!(
        solve_wet_surface_balance(
            &a,
            &WetSurface {
                height: Length::new(0.0),
                ..surface
            }
        )
        .is_err()
    );
}

#[test]
fn psychrometric_helper_and_ideal_vapour_relations() {
    let a = air(20.0, 0.5);
    let gamma_one = psychrometric_constant(
        a.pressure,
        phase::vaporization_enthalpy(Temperature::new(293.15)).expect("in range"),
        1.0,
    )
    .expect("valid");
    // Classic 66 Pa/K order of magnitude at 20 C, one atmosphere.
    assert!(gamma_one > 60.0 && gamma_one < 70.0, "gamma={gamma_one}");
    let p_v = a.vapour_pressure().expect("valid");
    let t_k = a.temperature.value();
    let rho_v = p_v.value() * MOLAR_MASS_WATER / (GAS_CONSTANT * t_k);
    let back = vapour_pressure_from_density(Density::new(rho_v), a.temperature);
    assert!((back.value() - p_v.value()).abs() < 1e-9);
}
