//! Glacier surface melt: degree-day and energy balance (PH-10-016).

use echo_core::units::{Density, Temperature, Time, Velocity};
use echo_hydro::glacier::melt::{
    DegreeDayFactor, HeatFlux, MassFlux, SpecificLatentHeat, SurfaceEnergyFluxes, degree_day_melt,
    energy_balance_melt, surface_mass_balance, water_equivalent_depth, water_equivalent_rate,
};

const DDF_MM: f64 = 5.0; // mm w.e. K^-1 d^-1 (card example value)
const T_MELT: f64 = 273.15;

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn degree_day_threshold_and_card_example() {
    let ddf = DegreeDayFactor::from_mm_per_kelvin_day(DDF_MM).unwrap();
    assert!((ddf.value_mm_per_kelvin_day() - DDF_MM).abs() < 1e-12);
    let at = |t: f64| {
        degree_day_melt(ddf, Temperature::new(t), Temperature::new(T_MELT))
            .unwrap()
            .value()
    };
    assert_eq!(at(T_MELT), 0.0);
    assert_eq!(at(T_MELT - 3.0), 0.0);
    // T_air = 5 C above threshold: 25 mm w.e. d^-1 = 25/86400 kg m^-2 s^-1.
    let five = at(T_MELT + 5.0);
    let expected = 25.0 / 86_400.0;
    assert!(
        rel(five, expected) < 1e-12,
        "melt={five} expected={expected}"
    );
    // Linearity above the threshold.
    let two = at(T_MELT + 2.0);
    assert!(rel(five / two, 2.5) < 1e-12);
    // Water equivalent over one day with rho_w = 1000 is 25 mm.
    let depth = water_equivalent_depth(
        MassFlux::new(five),
        Density::new(1000.0),
        Time::new(86_400.0),
    )
    .unwrap();
    assert!(rel(depth.value(), 0.025) < 1e-12, "depth={}", depth.value());
    let rate = water_equivalent_rate(MassFlux::new(five), Density::new(1000.0)).unwrap();
    assert!((rate.value() * 86_400.0 / 0.025 - 1.0).abs() < 1e-12);
    assert!(DegreeDayFactor::from_mm_per_kelvin_day(-1.0).is_err());
    assert!(DegreeDayFactor::from_mm_per_kelvin_day(f64::NAN).is_err());
}

#[test]
fn energy_balance_melt_matches_card_heat_flux_example() {
    let lf = SpecificLatentHeat::new(3.335e5);
    // 25 kg m^-2 d^-1 * 3.335e5 J kg^-1 / 86400 s = 96.494 W m^-2.
    let q = 25.0 * 3.335e5 / 86_400.0;
    let fluxes = SurfaceEnergyFluxes {
        net_shortwave: HeatFlux::new(q * 1.2),
        net_longwave: HeatFlux::new(-0.3 * q),
        sensible: HeatFlux::new(0.1 * q),
        latent: HeatFlux::new(-0.05 * q),
        ground: HeatFlux::new(0.05 * q),
    };
    assert!(rel(fluxes.net_heat().value(), q) < 1e-12);
    let melt = energy_balance_melt(&fluxes, lf).unwrap();
    assert!(
        rel(melt.value(), 25.0 / 86_400.0) < 1e-3,
        "melt={}",
        melt.value()
    );
    // Energy conservation: melt * L_f equals the net heat flux exactly.
    assert!(rel(melt.value() * lf.value(), q) < 1e-12);
    // Negative net heat flux gives zero melt (no refreezing in T1).
    let cooling = SurfaceEnergyFluxes {
        net_shortwave: HeatFlux::new(10.0),
        net_longwave: HeatFlux::new(-40.0),
        sensible: HeatFlux::new(0.0),
        latent: HeatFlux::new(0.0),
        ground: HeatFlux::new(0.0),
    };
    assert_eq!(energy_balance_melt(&cooling, lf).unwrap().value(), 0.0);
    assert!(rel(cooling.net_heat().value(), -30.0) < 1e-12);
    assert!(energy_balance_melt(&fluxes, SpecificLatentHeat::new(0.0)).is_err());
}

#[test]
fn surface_mass_balance_combines_accumulation_and_melt() {
    let accumulation = Velocity::new(0.15 / 31_557_600.0); // 0.15 m ice yr^-1
    let melt = MassFlux::new(25.0 / 86_400.0);
    let rho_i = Density::new(917.0);
    let balance = surface_mass_balance(accumulation, melt, rho_i).unwrap();
    let expected = accumulation.value() - melt.value() / 917.0;
    assert!(rel(balance.value(), expected) < 1e-12);
    assert!(
        balance.value() < 0.0,
        "strong melt should be negative balance"
    );
    assert!(surface_mass_balance(accumulation, melt, Density::new(0.0)).is_err());
}
