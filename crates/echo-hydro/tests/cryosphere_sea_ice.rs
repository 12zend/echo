//! Cryosphere tests for sea ice and brine (T-0289): Stefan growth, snow-covered
//! quasi-steady growth, freezing point and brine salt conservation.
//!
//! Test constants are written at the point of use:
//! - ice density 917 kg m^-3 and latent heat 3.335e5 J kg^-1 are the card's values
//!   (PH-10-012); k_ice = 2.2 W m^-1 K^-1 is the card's illustrative value.
//! - k_snow = 0.3 W m^-1 K^-1 and h_snow = 0.2 m are test assumptions.
//! - rho_water = 999.8 kg m^-3 and rho_sw = 1025 kg m^-3 are representative values.
//!
//! Primary literature attributions are unverified against the original texts.

use echo_core::units::{Density, Length, Temperature, Time};
use echo_hydro::cryosphere::sea_ice::{
    Salinity, SnowCoveredIce, ZERO_CELSIUS_K, freezing_point, freezing_point_linear,
    ice_volume_fraction_from_mass_fraction, residual_brine_salinity,
    residual_brine_salinity_by_steps, stefan_ice_thickness,
};
use echo_hydro::cryosphere::{SpecificEnergy, ThermalConductivity};

fn rel_err(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        a.abs()
    } else {
        ((a - b) / b).abs()
    }
}

#[test]
fn stefan_matches_card_example_square_root_scaling_and_independent_ode() {
    let k = ThermalConductivity::new(2.2);
    let rho = Density::new(917.0);
    let l = SpecificEnergy::new(3.335e5);
    let dt = Temperature::new(10.0);
    let day = Time::new(86_400.0);
    let t_start = 1000.0_f64;

    let h = stefan_ice_thickness(k, rho, l, dt, day).unwrap().value();
    // Card PH-10-012 gives h = 0.1115 m for one day.
    assert!(rel_err(h, 0.1115) < 1e-4, "h={h}");
    println!("stefan h(1 day) = {h:.6} m (card 0.1115)");

    // h proportional to sqrt(t): four times the time gives twice the thickness.
    let h4 = stefan_ice_thickness(k, rho, l, dt, Time::new(4.0 * 86_400.0))
        .unwrap()
        .value();
    assert!(rel_err(h4 / h, 2.0) < 1e-14);

    // Independent numerical integration of dh/dt = k dT / (rho L h).
    let mut h_num = stefan_ice_thickness(k, rho, l, dt, Time::new(t_start))
        .unwrap()
        .value();
    let step = (86_400.0 - t_start) / 4000.0;
    let derivative = |hh: f64| 2.2 * 10.0 / (917.0 * 3.335e5 * hh);
    for _ in 0..4000 {
        let k1 = derivative(h_num);
        let k2 = derivative(h_num + 0.5 * step * k1);
        let k3 = derivative(h_num + 0.5 * step * k2);
        let k4 = derivative(h_num + step * k3);
        h_num += step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    assert!(rel_err(h_num, h) < 1e-6, "h_num={h_num} h={h}");
    println!(
        "stefan RK4 h = {h_num:.8} m, rel err = {:.2e}",
        rel_err(h_num, h)
    );

    // No growth for non-positive temperature difference or zero time.
    assert_eq!(
        stefan_ice_thickness(k, rho, l, Temperature::new(0.0), day)
            .unwrap()
            .value(),
        0.0
    );
    assert_eq!(
        stefan_ice_thickness(k, rho, l, Temperature::new(-3.0), day)
            .unwrap()
            .value(),
        0.0
    );
    assert_eq!(
        stefan_ice_thickness(k, rho, l, dt, Time::new(0.0))
            .unwrap()
            .value(),
        0.0
    );
}

#[test]
fn snow_covered_quasi_steady_solution_matches_ode_and_limits() {
    let bare = SnowCoveredIce {
        ice_conductivity: ThermalConductivity::new(2.2),
        snow_conductivity: ThermalConductivity::new(0.3),
        ice_density: Density::new(917.0),
        latent_heat: SpecificEnergy::new(3.335e5),
        snow_thickness: Length::new(0.0),
    };
    let snow = SnowCoveredIce {
        snow_thickness: Length::new(0.2),
        ..bare
    };
    let dt = Temperature::new(10.0);
    let day = Time::new(86_400.0);

    // Zero snow reduces to the Stefan solution exactly.
    let h_bare = bare.ice_thickness(dt, day).unwrap().value();
    let h_stefan = stefan_ice_thickness(
        ThermalConductivity::new(2.2),
        Density::new(917.0),
        SpecificEnergy::new(3.335e5),
        dt,
        day,
    )
    .unwrap()
    .value();
    assert!(rel_err(h_bare, h_stefan) < 1e-14);

    // Snow insulates: thickness is smaller than bare ice at the same time.
    let h_snow = snow.ice_thickness(dt, day).unwrap().value();
    assert!(h_snow < h_bare && h_snow > 0.0);
    println!("snow-covered h(1 day) = {h_snow:.6} m vs bare {h_bare:.6} m");

    // Independent RK4 integration of growth_rate from t0 to one day.
    let t0 = 1000.0_f64;
    let mut h_num = snow.ice_thickness(dt, Time::new(t0)).unwrap().value();
    let step = (86_400.0 - t0) / 4000.0;
    let f = |h: f64| snow.growth_rate(Length::new(h), dt).unwrap().value();
    for _ in 0..4000 {
        let k1 = f(h_num);
        let k2 = f(h_num + 0.5 * step * k1);
        let k3 = f(h_num + 0.5 * step * k2);
        let k4 = f(h_num + step * k3);
        h_num += step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    assert!(rel_err(h_num, h_snow) < 1e-6, "h_num={h_num} h={h_snow}");

    // Heat flux equals latent heat consumption and the series-resistance formula.
    let q = snow.heat_flux(Length::new(h_snow), dt).unwrap().value();
    let rate = snow.growth_rate(Length::new(h_snow), dt).unwrap().value();
    assert!(rel_err(q, 917.0 * 3.335e5 * rate) < 1e-12);
    let expected_q = 10.0 / (h_snow / 2.2 + 0.2 / 0.3);
    assert!(rel_err(q, expected_q) < 1e-12);
    println!(
        "snow-covered q = {q:.6} W/m2, rho L rate = {:.6}",
        917.0 * 3.335e5 * rate
    );

    // Non-positive temperature difference gives no flux and no growth.
    assert_eq!(
        snow.heat_flux(Length::new(0.1), Temperature::new(-1.0))
            .unwrap()
            .value(),
        0.0
    );
    assert_eq!(
        snow.growth_rate(Length::new(0.1), Temperature::new(0.0))
            .unwrap()
            .value(),
        0.0
    );
}

#[test]
fn brine_rejection_conserves_salt_and_reproduces_card_example() {
    let s0 = Salinity::new(35.0);
    let si = Salinity::new(5.0);
    let f = 0.10;
    let sb = residual_brine_salinity(s0, si, f).unwrap();
    // (35 - 0.1 * 5) / 0.9 = 38.3333...
    assert!(rel_err(sb.value(), 38.333333333333336) < 1e-12);
    println!(
        "brine Sb(f=0.1) = {:.6} g/kg, salt total = {:.6}",
        sb.value(),
        f * si.value() + (1.0 - f) * sb.value()
    );
    // Salt mass is conserved: f S_i + (1 - f) S_b = S_0.
    let total = f * si.value() + (1.0 - f) * sb.value();
    assert!(rel_err(total, s0.value()) < 1e-12);

    // Sequential freezing in many small steps gives the same residual salinity.
    for steps in [1usize, 7, 100, 1000] {
        let sequential = residual_brine_salinity_by_steps(s0, si, f, steps).unwrap();
        assert!(
            rel_err(sequential.value(), sb.value()) < 1e-9,
            "steps={steps} sequential={} single={}",
            sequential.value(),
            sb.value()
        );
    }

    // Limits: f -> 0 leaves the salinity at S_0, and S_b increases with f.
    let near_zero = residual_brine_salinity(s0, si, 1e-12).unwrap();
    assert!(rel_err(near_zero.value(), 35.0) < 1e-9);
    let larger = residual_brine_salinity(s0, si, 0.2).unwrap();
    assert!(larger.value() > sb.value());

    // Mass and volume fractions are distinct: using the volume fraction in the
    // mass-fraction formula gives a visibly different brine salinity.
    let rho_i = Density::new(917.0);
    let rho_sw = Density::new(1025.0);
    let fv = ice_volume_fraction_from_mass_fraction(f, rho_i, rho_sw).unwrap();
    assert!(fv > f + 0.01, "fv={fv}");
    println!("mass fraction f = {f}, volume fraction fv = {fv:.6}");
    let wrong = (35.0 - fv * 5.0) / (1.0 - fv);
    assert!((wrong - sb.value()).abs() > 0.2, "wrong={wrong}");

    // Invalid mass fraction is rejected.
    assert!(residual_brine_salinity(s0, si, 1.0).is_err());
    assert!(residual_brine_salinity(s0, si, 1.2).is_err());
    assert!(residual_brine_salinity(s0, si, -0.1).is_err());
}

#[test]
fn freezing_point_formula_range_monotonicity_and_linear_comparison() {
    let pure = freezing_point(Salinity::new(0.0)).unwrap();
    assert!(rel_err(pure.value(), ZERO_CELSIUS_K) < 1e-14);

    let sea = freezing_point(Salinity::new(35.0)).unwrap();
    // Card PH-10-012 quotes about -1.92 °C at S = 35.
    assert!(
        (sea.value() - ZERO_CELSIUS_K + 1.9223).abs() < 0.002,
        "Tf={}",
        sea.value() - ZERO_CELSIUS_K
    );
    // Monotone decrease with salinity.
    let mut prev = pure.value();
    for s in [5.0, 10.0, 20.0, 30.0, 35.0, 40.0] {
        let tf = freezing_point(Salinity::new(s)).unwrap().value();
        assert!(tf < prev, "s={s} tf={tf} prev={prev}");
        prev = tf;
    }
    let linear = freezing_point_linear(Salinity::new(35.0), 0.054).unwrap();
    assert!((linear.value() - ZERO_CELSIUS_K + 1.89).abs() < 1e-9);
    // Linear approximation differs from the nonlinear formula by a few hundredths K.
    let diff = (sea.value() - linear.value()).abs();
    assert!(diff > 0.01 && diff < 0.05, "diff={diff}");

    assert!(freezing_point(Salinity::new(41.0)).is_err());
    assert!(freezing_point(Salinity::new(-1.0)).is_err());
}
