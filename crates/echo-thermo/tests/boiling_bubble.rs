//! 臨界気泡とマイキッチほかの気泡成長の検査（PH-06-024）。
//!
//! 期待値は解析式から独立に計算した値（Laplace 平衡、漸近極限、文献の無次元式）。
//!
//! Terms: PH-06-024

use echo_core::units::{Density, Pressure, Temperature, Time};
use echo_thermo::boiling::bubble::{
    BubbleGrowthModel, critical_bubble, critical_bubble_in_water, inertia_asymptote_radius,
    mikic_coefficients, mikic_dimensionless_radius, mikic_radius, superheat_pressure_difference,
    thermal_asymptote_radius,
};
use echo_thermo::boiling::{BoilingError, correlations::BoilingFluid};
use echo_thermo::water::{
    Conductivity, DynamicViscosity, SpecificEnergy, SpecificHeat, SurfaceTension, saturation,
};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn critical_bubble_matches_laplace_and_barrier() {
    let sigma = 0.0728_f64;
    let sigma_q = SurfaceTension::new(sigma);
    for &dp in &[500.0, 2000.0, 50_000.0] {
        let bubble = critical_bubble(sigma_q, Pressure::new(dp)).expect("valid");
        // Independent Laplace relation: pressure difference = 2 sigma / r.
        let laplace = 2.0 * sigma / bubble.radius.value();
        assert!(rel(laplace, dp) < 1e-12, "dp={dp}: laplace={laplace}");
        // Barrier from the work of forming the critical bubble:
        // W = -4/3 pi r^3 dp + 4 pi r^2 sigma at r* = 2 sigma/dp.
        let r = bubble.radius.value();
        let work = -4.0 / 3.0 * std::f64::consts::PI * r.powi(3) * dp
            + 4.0 * std::f64::consts::PI * r * r * sigma;
        assert!(
            rel(bubble.barrier.value(), work) < 1e-12,
            "dp={dp}: barrier={} work={work}",
            bubble.barrier.value()
        );
    }
}

#[test]
fn critical_bubble_grows_with_superheat_and_errors_outside_range() {
    // Water saturation line: 400 K is above 373.12 K at one atmosphere.
    let dp = superheat_pressure_difference(Temperature::new(400.0), Pressure::new(101_325.0))
        .expect("superheated");
    let p_sat = saturation::saturation_pressure(Temperature::new(400.0))
        .expect("in range")
        .value();
    assert!((dp.value() - (p_sat - 101_325.0)).abs() < 1e-9);
    // Below the boiling point there is no positive superheat.
    assert!(
        superheat_pressure_difference(Temperature::new(370.0), Pressure::new(101_325.0)).is_err()
    );
    let sigma = SurfaceTension::new(0.0589);
    let b1 = critical_bubble_in_water(sigma, Temperature::new(400.0), Pressure::new(101_325.0))
        .expect("valid");
    let b2 = critical_bubble_in_water(sigma, Temperature::new(420.0), Pressure::new(101_325.0))
        .expect("valid");
    assert!(b2.radius.value() < b1.radius.value());
    assert!(b2.barrier.value() < b1.barrier.value());

    assert!(matches!(
        critical_bubble(SurfaceTension::new(0.0), Pressure::new(100.0)),
        Err(BoilingError::OutOfRange { .. })
    ));
    assert!(matches!(
        critical_bubble(SurfaceTension::new(0.07), Pressure::new(0.0)),
        Err(BoilingError::OutOfRange { .. })
    ));
}

#[test]
fn mikic_dimensionless_limits() {
    // Small t+: R+ = t+; large t+: R+ = sqrt(t+).
    for &small in &[1.0e-9, 1.0e-7, 1.0e-5] {
        let f = mikic_dimensionless_radius(small).expect("valid");
        assert!(
            rel(f, small) < 0.05,
            "small t+={small:e}: f={f:e}, ratio={}",
            f / small
        );
    }
    for &large in &[1.0e4, 1.0e6, 1.0e8] {
        let f = mikic_dimensionless_radius(large).expect("valid");
        let asymptote = large.sqrt();
        assert!(
            rel(f, asymptote) < 0.01,
            "large t+={large:e}: f={f:e}, sqrt={asymptote:e}"
        );
    }
    // The exact value at t+ = 1 is (2/3)(2^(3/2) - 2).
    let at_one = mikic_dimensionless_radius(1.0).expect("valid");
    let expected = (2.0 / 3.0) * (2.0_f64.powf(1.5) - 2.0);
    assert!(rel(at_one, expected) < 1e-14);
    assert!(matches!(
        mikic_dimensionless_radius(-1.0),
        Err(BoilingError::OutOfRange { .. })
    ));
}

fn water_bubble_model(shape_factor: f64) -> BubbleGrowthModel {
    BubbleGrowthModel {
        liquid_density: Density::new(957.9),
        vapor_density: Density::new(0.598),
        liquid_specific_heat: SpecificHeat::new(4216.0),
        liquid_thermal_conductivity: Conductivity::new(0.679),
        latent_heat: SpecificEnergy::new(2.257e6),
        saturation_temperature: Temperature::new(373.12),
        shape_factor,
    }
}

#[test]
fn mikic_bubble_matches_both_analytic_limits() {
    let model = water_bubble_model(2.0 / 3.0);
    for &delta_t in &[3.0_f64, 8.0, 15.0] {
        // Independent A and B from the definitions in the module documentation.
        let rho_l = 957.9;
        let rho_v = 0.598;
        let cp = 4216.0;
        let k = 0.679;
        let h_fg = 2.257e6;
        let t_sat = 373.12;
        let alpha = k / (rho_l * cp);
        let ja = rho_l * cp * delta_t / (rho_v * h_fg);
        let a = ((2.0 / 3.0) * delta_t * h_fg * rho_v / (t_sat * rho_l)).sqrt();
        let b = (12.0 / std::f64::consts::PI).sqrt() * ja * alpha.sqrt();
        let t0 = (b / a).powi(2);

        // Inertia limit at t << t0.
        let t_small = t0 * 1.0e-6;
        let r_small = mikic_radius(&model, Temperature::new(delta_t), Time::new(t_small))
            .expect("valid")
            .value();
        let expected_small = a * t_small;
        assert!(
            rel(r_small, expected_small) < 1e-3,
            "dT={delta_t}: small ratio={}",
            r_small / expected_small
        );
        let inertia =
            inertia_asymptote_radius(&model, Temperature::new(delta_t), Time::new(t_small))
                .expect("valid")
                .value();
        assert!(rel(inertia, expected_small) < 1e-12);

        // Thermal limit at t >> t0.
        let t_large = t0 * 1.0e6;
        let r_large = mikic_radius(&model, Temperature::new(delta_t), Time::new(t_large))
            .expect("valid")
            .value();
        let expected_large = b * t_large.sqrt();
        assert!(
            rel(r_large, expected_large) < 1e-2,
            "dT={delta_t}: large ratio={}",
            r_large / expected_large
        );
        let thermal =
            thermal_asymptote_radius(&model, Temperature::new(delta_t), Time::new(t_large))
                .expect("valid")
                .value();
        assert!(rel(thermal, expected_large) < 1e-12);

        // At the crossover the exact curve is below both asymptotes at t+ = 1.
        let r_mid = mikic_radius(&model, Temperature::new(delta_t), Time::new(t0))
            .expect("valid")
            .value();
        assert!(r_mid < a * t0, "inertia asymptote exceeded at crossover");
        assert!(
            r_mid < b * t0.sqrt(),
            "thermal asymptote exceeded at crossover"
        );
        // (2/3)(2^(3/2) - 2) * b^2/a at t+ = 1.
        let expected_mid = (b * b / a) * ((2.0 / 3.0) * (2.0_f64.powf(1.5) - 2.0));
        assert!(rel(r_mid, expected_mid) < 1e-12);
    }
}

#[test]
fn mikic_surface_shape_factor_changes_inertia_limit_only_as_sqrt_b() {
    let volume = water_bubble_model(2.0 / 3.0);
    let surface = water_bubble_model(std::f64::consts::PI / 7.0);
    let dt = Temperature::new(10.0);
    let (a_v, b_v) = mikic_coefficients(&volume, dt).expect("valid");
    let (a_s, b_s) = mikic_coefficients(&surface, dt).expect("valid");
    let expected_ratio = ((std::f64::consts::PI / 7.0) / (2.0 / 3.0)).sqrt();
    assert!(rel(a_s / a_v, expected_ratio) < 1e-12);
    assert!(rel(b_s, b_v) < 1e-12);
    let t = Time::new(1.0e-5);
    let r_v = mikic_radius(&volume, dt, t).expect("valid").value();
    let r_s = mikic_radius(&surface, dt, t).expect("valid").value();
    assert!(r_s < r_v);
    assert!(matches!(
        mikic_coefficients(&volume, Temperature::new(0.0)),
        Err(BoilingError::OutOfRange { .. })
    ));
    assert!(matches!(
        mikic_radius(&volume, dt, Time::new(-1.0)),
        Err(BoilingError::OutOfRange { .. })
    ));
}

#[test]
fn critical_bubble_from_boiling_fluid_uses_its_surface_tension() {
    let fluid = BoilingFluid {
        liquid_density: Density::new(958.0),
        vapor_density: Density::new(0.6),
        liquid_thermal_conductivity: Conductivity::new(0.68),
        vapor_thermal_conductivity: Conductivity::new(0.025),
        liquid_viscosity: DynamicViscosity::new(2.82e-4),
        vapor_viscosity: DynamicViscosity::new(1.23e-5),
        liquid_specific_heat: SpecificHeat::new(4216.0),
        vapor_specific_heat: SpecificHeat::new(2080.0),
        latent_heat: SpecificEnergy::new(2.257e6),
        surface_tension: SurfaceTension::new(0.0589),
        thermal_expansion: echo_thermo::boiling::ExpansionCoefficient::new(7.5e-4),
        saturation_temperature: Temperature::new(373.12),
    };
    let b = echo_thermo::boiling::bubble::critical_bubble_from_fluid(&fluid, Pressure::new(1500.0))
        .expect("valid");
    assert!((b.radius.value() - 2.0 * 0.0589 / 1500.0).abs() < 1e-15);
}
