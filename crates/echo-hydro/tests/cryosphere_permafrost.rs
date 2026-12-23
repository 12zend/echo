//! Cryosphere tests for permafrost (T-0289): Stefan thaw depth, the seasonal
//! Stefan-Kudryavtsev active layer, and the one-dimensional enthalpy column.
//!
//! Test constants are written at the point of use:
//! - k = 1.5 W m^-1 K^-1, theta_i = 0.3, rho_w = 1000 kg m^-3, rho_ice = 917,
//!   L_f = 3.335e5 J kg^-1 are the card's illustrative values (PH-10-018).
//! - C_v values are test assumptions chosen to scan the Stefan number.
//!
//! Literature attributions are unverified against the original texts.

use echo_core::units::{Density, Length, Temperature, Time};
use echo_hydro::cryosphere::permafrost::{
    EnthalpyColumnConfig, ZERO_CELSIUS_K, kudryavtsev_active_layer, stefan_thaw_depth,
    thaw_column_enthalpy, volumetric_latent_heat,
};
use echo_hydro::cryosphere::{
    SpecificEnergy, ThermalConductivity, VolumetricHeatCapacity, VolumetricLatentHeat,
};

fn rel_err(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        a.abs()
    } else {
        ((a - b) / b).abs()
    }
}

fn card_latent() -> VolumetricLatentHeat {
    volumetric_latent_heat(Density::new(1000.0), SpecificEnergy::new(3.335e5), 0.3).unwrap()
}

#[test]
fn stefan_thaw_depth_card_example_scaling_and_directions() {
    let k = ThermalConductivity::new(1.5);
    let lv = card_latent();
    assert!(rel_err(lv.value(), 1000.0 * 3.335e5 * 0.3) < 1e-14);
    let t30 = Time::new(30.0 * 86_400.0);
    let z = stefan_thaw_depth(k, lv, Temperature::new(5.0), t30)
        .unwrap()
        .value();
    // Card PH-10-018 numeric example: z = 0.623 m (3 significant figures; the
    // unrounded value is 0.62338 m).
    assert!((z - 0.623).abs() < 5e-4, "z={z}");
    // Independent RK4 integration of dz/dt = k dT / (L_v z).
    let t0 = 1000.0_f64;
    let mut z_num = stefan_thaw_depth(k, lv, Temperature::new(5.0), Time::new(t0))
        .unwrap()
        .value();
    let steps = 4000usize;
    let step = (t30.value() - t0) / steps as f64;
    let deriv = |zz: f64| 1.5 * 5.0 / (lv.value() * zz);
    for _ in 0..steps {
        let k1 = deriv(z_num);
        let k2 = deriv(z_num + 0.5 * step * k1);
        let k3 = deriv(z_num + 0.5 * step * k2);
        let k4 = deriv(z_num + step * k3);
        z_num += step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    assert!(rel_err(z_num, z) < 1e-6, "z_num={z_num} z={z}");
    println!(
        "stefan thaw z(30 d, 5 K) = {z:.6} m, RK4 rel err = {:.2e}",
        rel_err(z_num, z)
    );

    // sqrt(t) scaling and sqrt(dT) scaling.
    let z4 = stefan_thaw_depth(
        k,
        lv,
        Temperature::new(5.0),
        Time::new(4.0 * 30.0 * 86_400.0),
    )
    .unwrap()
    .value();
    assert!(rel_err(z4 / z, 2.0) < 1e-14);
    let z_dt4 = stefan_thaw_depth(k, lv, Temperature::new(20.0), t30)
        .unwrap()
        .value();
    assert!(rel_err(z_dt4 / z, 2.0) < 1e-14);

    // Directions: more ice (larger latent heat) slows thaw; larger k speeds it up.
    let lv_more_ice =
        volumetric_latent_heat(Density::new(1000.0), SpecificEnergy::new(3.335e5), 0.6).unwrap();
    let z_more_ice = stefan_thaw_depth(k, lv_more_ice, Temperature::new(5.0), t30)
        .unwrap()
        .value();
    assert!(z_more_ice < z);
    let z_k = stefan_thaw_depth(
        ThermalConductivity::new(3.0),
        lv,
        Temperature::new(5.0),
        t30,
    )
    .unwrap()
    .value();
    assert!(z_k > z);
    // Non-positive surface difference gives no thaw.
    assert_eq!(
        stefan_thaw_depth(k, lv, Temperature::new(0.0), t30)
            .unwrap()
            .value(),
        0.0
    );
    assert_eq!(
        stefan_thaw_depth(k, lv, Temperature::new(-2.0), t30)
            .unwrap()
            .value(),
        0.0
    );
    assert!(
        volumetric_latent_heat(Density::new(1000.0), SpecificEnergy::new(3.335e5), 1.2).is_err()
    );
}

#[test]
fn kudryavtsev_seasonal_active_layer_matches_numerical_quadrature() {
    let k = ThermalConductivity::new(1.5);
    let lv = card_latent();
    let mean = Temperature::new(ZERO_CELSIUS_K - 2.0);
    let amp = Temperature::new(8.0);
    let period_s = 365.0 * 86_400.0;
    let z = kudryavtsev_active_layer(k, lv, mean, amp, Time::new(period_s))
        .unwrap()
        .value();
    assert!(z > 0.5 && z < 3.0, "z={z}");

    // Independent numerical quadrature of max(T_s(t) - T_m, 0) over one period.
    let n = 1_000_000usize;
    let h = period_s / n as f64;
    let omega = 2.0 * std::f64::consts::PI / period_s;
    let f = |t: f64| {
        let temp_c = -2.0 + 8.0 * (omega * t).sin();
        temp_c.max(0.0)
    };
    let mut integral = f(0.0) + f(period_s);
    for i in 1..n {
        let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
        integral += weight * f(i as f64 * h);
    }
    integral *= h / 3.0;
    let z_quad = (2.0 * 1.5 * integral / lv.value()).sqrt();
    assert!(rel_err(z, z_quad) < 1e-5, "z={z} z_quad={z_quad}");
    println!(
        "kudryavtsev z = {z:.6} m, quadrature z = {z_quad:.6} m, rel err = {:.2e}",
        rel_err(z, z_quad)
    );

    // Always-frozen case gives zero; always-positive case reduces to the
    // constant-surface Stefan depth over the whole period.
    let frozen = kudryavtsev_active_layer(
        k,
        lv,
        Temperature::new(ZERO_CELSIUS_K - 10.0),
        Temperature::new(8.0),
        Time::new(period_s),
    )
    .unwrap();
    assert_eq!(frozen.value(), 0.0);
    let warm = kudryavtsev_active_layer(
        k,
        lv,
        Temperature::new(ZERO_CELSIUS_K + 10.0),
        Temperature::new(3.0),
        Time::new(period_s),
    )
    .unwrap();
    let stefan = stefan_thaw_depth(k, lv, Temperature::new(10.0), Time::new(period_s)).unwrap();
    assert!(rel_err(warm.value(), stefan.value()) < 1e-12);

    // Deeper with larger seasonal amplitude.
    let deeper =
        kudryavtsev_active_layer(k, lv, mean, Temperature::new(12.0), Time::new(period_s)).unwrap();
    assert!(deeper.value() > z);
}

#[test]
fn enthalpy_column_converges_to_stefan_limit_and_conserves_energy() {
    let lv = card_latent();
    let k = ThermalConductivity::new(1.5);
    let dt = Temperature::new(5.0);
    let total = Time::new(30.0 * 86_400.0);
    let stefan = stefan_thaw_depth(k, lv, dt, total).unwrap().value();

    let run = |cells: usize, steps: usize, cv: f64| {
        let config = EnthalpyColumnConfig {
            conductivity: k,
            volumetric_heat_capacity: VolumetricHeatCapacity::new(cv),
            volumetric_latent_heat: lv,
            melt_temperature: Temperature::new(ZERO_CELSIUS_K),
            surface_temperature: Temperature::new(ZERO_CELSIUS_K + 5.0),
            initial_temperature: Temperature::new(ZERO_CELSIUS_K),
            depth: Length::new(1.5),
            cells,
            time_step: Time::new(total.value() / steps as f64),
        };
        let res = thaw_column_enthalpy(&config, total).unwrap();
        // Energy conservation of the discrete conservative update.
        let dz = 1.5 / cells as f64;
        let stored: f64 = res.enthalpy.iter().sum::<f64>() * dz;
        // Initial enthalpy is zero (initial temperature equals melt temperature).
        let energy_res = rel_err(stored, res.boundary_heat.value());
        assert!(
            energy_res < 1e-9,
            "stored={stored} boundary={}",
            res.boundary_heat.value()
        );
        println!(
            "enthalpy cells={cells} steps={steps} cv={cv:.1e}: stored={stored:.6e} boundary={:.6e} rel err={energy_res:.2e}",
            res.boundary_heat.value()
        );
        // Liquid fractions are bounded and temperature is not below initial.
        for &phi in &res.liquid_fraction {
            assert!((0.0..=1.0).contains(&phi));
        }
        for &t in &res.temperature {
            assert!((ZERO_CELSIUS_K - 1e-9..=ZERO_CELSIUS_K + 5.0 + 1e-9).contains(&t));
        }
        res.front_depth.value()
    };

    // Small Stefan number (Ste ~ 0.005): approach the Stefan limit.
    let cv_small = 1.0e5;
    let z_coarse = run(60, 150, cv_small);
    let z_medium = run(120, 300, cv_small);
    let z_fine = run(240, 600, cv_small);
    let e_coarse = rel_err(z_coarse, stefan);
    let e_medium = rel_err(z_medium, stefan);
    let e_fine = rel_err(z_fine, stefan);
    assert!(e_coarse < 0.05, "e_coarse={e_coarse}");
    assert!(
        e_fine < 0.02,
        "e_fine={e_fine} z_fine={z_fine} stefan={stefan}"
    );
    assert!(
        e_fine < e_medium && e_medium < e_coarse,
        "errors {e_coarse} {e_medium} {e_fine}"
    );
    let order = (e_coarse / e_fine).log2() / 2.0;
    assert!(order > 0.5, "observed order={order}");
    println!(
        "enthalpy front: coarse={z_coarse:.6} med={z_medium:.6} fine={z_fine:.6} stefan={stefan:.6}"
    );
    println!(
        "enthalpy rel errors: coarse={e_coarse:.4e} med={e_medium:.4e} fine={e_fine:.4e}, order={order:.3}"
    );

    // Larger sensible heat capacity slows the thaw relative to the small-Ste case
    // (energy goes into warming the thawed layer before more ice can melt).
    let z_large_cv = run(120, 300, 1.0e7);
    assert!(
        z_large_cv < z_medium && z_large_cv > 0.0,
        "z_large_cv={z_large_cv} z_medium={z_medium}"
    );
    println!("enthalpy large-Cv front = {z_large_cv:.6} m");
}
