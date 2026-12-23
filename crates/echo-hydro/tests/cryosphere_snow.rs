//! Cryosphere tests for snow (T-0289): degree-day and energy-balance snowmelt,
//! isothermal grain growth and specific surface area, and steady compaction.
//!
//! Test constants are written at the point of use:
//! - rho_w = 999.8 kg m^-3 and L_f = 3.34e5 J kg^-1 are the card's values
//!   (PH-10-033); DDF = 4.0 mm K^-1 day^-1 is the card's illustrative value.
//! - Arrhenius parameters n, k0, Ea are test assumptions because the card leaves
//!   them unverified.
//! - Compaction viscosity eta = 1e10 Pa s, accumulation speed 3e-8 m s^-1, surface
//!   density 300 kg m^-3 and g = 9.81 m s^-2 are test assumptions for the derived
//!   constant-viscosity model.
//!
//! Literature attributions are unverified against the original texts.

use echo_core::units::{Acceleration, Density, Length, Temperature, Time};
use echo_hydro::cryosphere::snow::{
    DegreeDayFactor, MOLAR_GAS_CONSTANT, SnowCompaction, SnowEnergyBalance,
    arrhenius_rate_constant, degree_day_melt, grain_growth_radius, melt_depth_from_flux,
    melt_snowpack, specific_surface_area, water_depth_latent_heat,
};
use echo_hydro::cryosphere::{DynamicViscosity, HeatFlux, MassFlux, SpecificEnergy};

fn rel_err(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        a.abs()
    } else {
        ((a - b) / b).abs()
    }
}

#[test]
fn snowmelt_energy_balance_and_mass_conservation() {
    let rho_w = Density::new(999.8);
    let lf = SpecificEnergy::new(3.34e5);

    // Degree-day example: 5 K above melting at DDF = 4 mm K^-1 day^-1 gives
    // 20 mm of water equivalent per day = 0.020 m/day.
    let melt = degree_day_melt(
        Temperature::new(278.15),
        Temperature::new(273.15),
        DegreeDayFactor::new(4.0),
    )
    .unwrap();
    assert!(rel_err(melt.value(), 0.020) < 1e-12);
    // Below the melt temperature no melt.
    assert_eq!(
        degree_day_melt(
            Temperature::new(272.15),
            Temperature::new(273.15),
            DegreeDayFactor::new(4.0)
        )
        .unwrap()
        .value(),
        0.0
    );

    let balance = SnowEnergyBalance {
        net_shortwave: HeatFlux::new(120.0),
        net_longwave: HeatFlux::new(-30.0),
        sensible: HeatFlux::new(15.0),
        latent: HeatFlux::new(-5.0),
        ground: HeatFlux::new(2.0),
        rain: HeatFlux::new(3.0),
    };
    let q = balance.net_flux().value();
    assert!(rel_err(q, 105.0) < 1e-12);

    let dt = 3600.0_f64;
    let depth = balance.melt_over(rho_w, lf, Time::new(dt)).unwrap();
    // Energy closure: latent heat of the melted water equals net flux * time.
    let latent = water_depth_latent_heat(depth, rho_w, lf).unwrap();
    assert!(rel_err(latent.value(), q * dt) < 1e-12);
    // Hand value: 105 W m^-2 * 3600 s / (999.8 * 3.34e5 J m^-3) = 1.1318e-3 m.
    assert!(
        rel_err(depth.value(), 1.1318e-3) < 1e-3,
        "depth={}",
        depth.value()
    );
    println!(
        "melt depth(1 h, Q=105 W/m2) = {:.6} m, latent closure rel err = {:.2e}",
        depth.value(),
        rel_err(latent.value(), q * dt)
    );

    // Negative net flux gives no melt (melt is clamped at zero).
    let cold = SnowEnergyBalance {
        net_shortwave: HeatFlux::new(5.0),
        net_longwave: HeatFlux::new(-40.0),
        sensible: HeatFlux::new(1.0),
        latent: HeatFlux::new(0.0),
        ground: HeatFlux::new(1.0),
        rain: HeatFlux::new(0.0),
    };
    assert!(cold.net_flux().value() < 0.0);
    assert_eq!(cold.melt_rate(rho_w, lf).unwrap().value(), 0.0);
    assert_eq!(
        cold.melt_over(rho_w, lf, Time::new(dt)).unwrap().value(),
        0.0
    );

    // Unit conversion hand check: 1 mm/day of water = rho_w * 1e-3 * L_f / 86400.
    let q_for_1mm_day = 999.8 * 1e-3 * 3.34e5 / 86_400.0;
    let d =
        melt_depth_from_flux(HeatFlux::new(q_for_1mm_day), rho_w, lf, Time::new(86_400.0)).unwrap();
    assert!(rel_err(d.value(), 1e-3) < 1e-12);

    // Snowpack mass conservation: remaining SWE + runoff equals initial SWE.
    let (remaining, runoff) = melt_snowpack(Length::new(0.05), Length::new(0.02)).unwrap();
    assert!(rel_err(remaining.value() + runoff.value(), 0.05) < 1e-15);
    assert!(rel_err(runoff.value(), 0.02) < 1e-15);
    // Potential melt larger than the snowpack is capped at the available SWE.
    let (remaining, runoff) = melt_snowpack(Length::new(0.03), Length::new(0.08)).unwrap();
    assert_eq!(remaining.value(), 0.0);
    assert!(rel_err(runoff.value(), 0.03) < 1e-15);
}

#[test]
fn isothermal_grain_growth_matches_analytic_ode_and_ssa() {
    let r0 = Length::new(5.0e-4);
    let n = 2.0;
    let k = 1.0e-12;
    let tf = 86_400.0;
    let r = grain_growth_radius(r0, Time::new(tf), n, k)
        .unwrap()
        .value();
    // r^2 - r0^2 = k t.
    assert!(rel_err(r * r - r0.value() * r0.value(), k * tf) < 1e-12);

    // Independent RK4 integration of dr/dt = k / (n r^{n-1}).
    let mut r_num = r0.value();
    let step = tf / 2000.0;
    let f = |rr: f64| k / (n * rr.powf(n - 1.0));
    for _ in 0..2000 {
        let k1 = f(r_num);
        let k2 = f(r_num + 0.5 * step * k1);
        let k3 = f(r_num + 0.5 * step * k2);
        let k4 = f(r_num + step * k3);
        r_num += step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    assert!(rel_err(r_num, r) < 1e-6, "r_num={r_num} r={r}");
    println!(
        "grain radius = {r:.6e} m, RK4 rel err = {:.2e}, SSA = {:.4} m2/kg",
        rel_err(r_num, r),
        3.0 / (917.0 * r)
    );

    // Different exponent n = 3 also satisfies r^n - r0^n = k t.
    let n3 = 3.0;
    let r3 = grain_growth_radius(r0, Time::new(tf), n3, k * 1e-4)
        .unwrap()
        .value();
    assert!(rel_err(r3.powi(3) - r0.value().powi(3), k * 1e-4 * tf) < 1e-12);
    // Zero rate leaves the grain unchanged, and growth is monotone in time.
    assert!(
        rel_err(
            grain_growth_radius(r0, Time::new(tf), n, 0.0)
                .unwrap()
                .value(),
            r0.value()
        ) < 1e-15
    );
    assert!(r > r0.value() && r3 > r0.value());

    // SSA = 3 / (rho_ice r); hand value for r = 0.5 mm and rho_ice = 917 kg m^-3.
    let rho_ice = Density::new(917.0);
    let ssa = specific_surface_area(r0, rho_ice).unwrap().value();
    let hand = 3.0 / (917.0 * 5.0e-4);
    assert!(rel_err(ssa, hand) < 1e-14);
    let ssa_later = specific_surface_area(Length::new(r), rho_ice)
        .unwrap()
        .value();
    assert!(ssa_later < ssa, "SSA must decrease as grains grow");

    // Arrhenius rate increases with temperature.
    let k_cold = arrhenius_rate_constant(
        Temperature::new(263.15),
        1.0e10,
        50_000.0,
        MOLAR_GAS_CONSTANT,
    )
    .unwrap();
    let k_warm = arrhenius_rate_constant(
        Temperature::new(273.15),
        1.0e10,
        50_000.0,
        MOLAR_GAS_CONSTANT,
    )
    .unwrap();
    let manual_ratio = (-50_000.0 / MOLAR_GAS_CONSTANT * (1.0 / 273.15 - 1.0 / 263.15)).exp();
    assert!(rel_err(k_warm / k_cold, manual_ratio) < 1e-12);
    assert!(k_warm > k_cold);
}

#[test]
fn steady_snow_compaction_matches_ode_profile_and_limits() {
    let model = SnowCompaction {
        accumulation_flux: MassFlux::new(300.0 * 3.0e-8), // m = rho0 * b = 9e-6 kg m^-2 s^-1
        viscosity: DynamicViscosity::new(1.0e10),
        surface_density: Density::new(300.0),
        ice_density: Density::new(917.0),
        gravity: Acceleration::new(9.81),
    };

    // Independent RK4 integration of the steady ODEs:
    // d rho/dz = rho^2 p / (eta m),  dp/dz = rho g.
    let eta_m = 1.0e10 * 9.0e-6;
    let z_target = 0.2_f64;
    let steps = 2000usize;
    let dz = z_target / steps as f64;
    let mut rho = 300.0_f64;
    let mut p = 0.0_f64;
    let deriv = |r: f64, pp: f64| (r * r * pp / eta_m, r * 9.81);
    for _ in 0..steps {
        let (k1r, k1p) = deriv(rho, p);
        let (k2r, k2p) = deriv(rho + 0.5 * dz * k1r, p + 0.5 * dz * k1p);
        let (k3r, k3p) = deriv(rho + 0.5 * dz * k2r, p + 0.5 * dz * k2p);
        let (k4r, k4p) = deriv(rho + dz * k3r, p + dz * k3p);
        rho += dz / 6.0 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r);
        p += dz / 6.0 * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
    }
    let rho_at = model
        .density_at_depth(Length::new(z_target))
        .unwrap()
        .value();
    assert!(rel_err(rho_at, rho) < 1e-6, "rho_at={rho_at} ode={rho}");
    println!(
        "compaction rho(0.2 m) = {rho_at:.4} kg/m3, RK4 rho = {rho:.4}, rel err = {:.2e}",
        rel_err(rho_at, rho)
    );
    let p_at = model
        .pressure_at_density(Density::new(rho))
        .unwrap()
        .value();
    assert!(rel_err(p_at, p) < 1e-6, "p_at={p_at} ode={p}");

    // depth_for_density is the inverse of density_at_depth.
    let z_round = model
        .depth_for_density(Density::new(rho_at))
        .unwrap()
        .value();
    assert!((z_round - z_target).abs() < 1e-4, "z_round={z_round}");

    // Density increases with depth and reaches ice_density only at the limit depth.
    let rho_shallow = model.density_at_depth(Length::new(0.05)).unwrap().value();
    let rho_deep = model.density_at_depth(Length::new(0.30)).unwrap().value();
    assert!(300.0 < rho_shallow && rho_shallow < rho_at && rho_at < rho_deep);
    let z_limit = model
        .depth_for_density(Density::new(917.0))
        .unwrap()
        .value();
    assert!((z_limit - 0.346).abs() < 0.01, "z_limit={z_limit}");
    println!("compaction depth to 917 kg/m3 = {z_limit:.5} m, pressure at 0.2 m = {p_at:.2} Pa");
    let rho_limit = model
        .density_at_depth(Length::new(z_limit * 0.999))
        .unwrap()
        .value();
    assert!(
        rho_limit > 900.0 && rho_limit < 917.0,
        "rho_limit={rho_limit}"
    );
    let rho_exact = model
        .density_at_depth(Length::new(z_limit))
        .unwrap()
        .value();
    assert!(rel_err(rho_exact, 917.0) < 1e-6, "rho_exact={rho_exact}");
    assert!(model.density_at_depth(Length::new(z_limit * 1.01)).is_err());
    assert!(model.depth_for_density(Density::new(299.0)).is_err());
    assert!(model.depth_for_density(Density::new(918.0)).is_err());

    // Sign of accumulation: faster burial means less time to compact at fixed depth.
    let faster = SnowCompaction {
        accumulation_flux: MassFlux::new(2.0 * 9.0e-6),
        ..model
    };
    let rho_faster = faster
        .density_at_depth(Length::new(z_target))
        .unwrap()
        .value();
    assert!(
        rho_faster < rho_at,
        "rho_faster={rho_faster} rho_at={rho_at}"
    );

    // A sampled profile is monotone and stays within the model range.
    let profile = model.density_profile(Length::new(0.2), 10).unwrap();
    for pair in profile.windows(2) {
        assert!(pair[1].value() > pair[0].value());
    }
    assert!(profile[0].value() > 300.0 && profile[9].value() < 917.0);

    // Zero accumulation is not a steady compacting column (no finite profile).
    let no_accumulation = SnowCompaction {
        accumulation_flux: MassFlux::new(0.0),
        ..model
    };
    assert!(no_accumulation.density_at_depth(Length::new(0.1)).is_err());
}
