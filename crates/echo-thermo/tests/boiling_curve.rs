//! 沸騰曲線・相関式・ヒステリシスと経路の検査（PH-06-020・043）。
//!
//! 期待値は解析的なスケーリング、独立に計算した相関式、境界の連続性、
//! 熱流束制御と温度制御の経路の差。
//!
//! Terms: PH-06-020, PH-06-043

use echo_core::units::{Acceleration, Density, Length, Pressure, Temperature};
use echo_thermo::boiling::HeatFlux;
use echo_thermo::boiling::correlations::{
    BoilingConstants, BoilingFluid, HeatedSurface, bromley_film_heat_flux, leidenfrost_superheat,
    natural_convection_heat_flux, rohsenow_heat_flux, rohsenow_superheat, water_boiling_point,
    zuber_chf, zuber_minimum_flux,
};
use echo_thermo::boiling::curve::{
    BoilingCurve, BoilingModel, BoilingRegime, StableBranch, flux_controlled_path,
    temperature_controlled_path,
};
use echo_thermo::water::{
    Conductivity, DynamicViscosity, SpecificEnergy, SpecificHeat, SurfaceTension, saturation,
};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn water_fluid() -> BoilingFluid {
    BoilingFluid {
        liquid_density: Density::new(957.9),
        vapor_density: Density::new(0.598),
        liquid_thermal_conductivity: Conductivity::new(0.679),
        vapor_thermal_conductivity: Conductivity::new(0.025),
        liquid_viscosity: DynamicViscosity::new(2.82e-4),
        vapor_viscosity: DynamicViscosity::new(1.23e-5),
        liquid_specific_heat: SpecificHeat::new(4216.0),
        vapor_specific_heat: SpecificHeat::new(2080.0),
        latent_heat: SpecificEnergy::new(2.257e6),
        surface_tension: SurfaceTension::new(0.0589),
        thermal_expansion: echo_thermo::boiling::ExpansionCoefficient::new(7.5e-4),
        saturation_temperature: Temperature::new(373.12),
    }
}

fn surface() -> HeatedSurface {
    HeatedSurface {
        characteristic_length: Length::new(0.1),
        emissivity: 0.9,
        natural_convection_coefficient: 0.54,
        natural_convection_exponent: 0.25,
        rohsenow_csf: 0.013,
        rohsenow_pr_exponent: 1.0,
        bromley_coefficient: 0.62,
        bromley_vapor_heat_fraction: 0.4,
        radiation_factor: 0.75,
    }
}

fn constants() -> BoilingConstants {
    BoilingConstants {
        gravity: Acceleration::new(9.80665),
        zuber_chf_coefficient: std::f64::consts::PI / 24.0,
        zuber_min_coefficient: 0.09,
        stefan_boltzmann: 5.670_374_419e-8,
    }
}

fn model() -> BoilingModel {
    BoilingModel {
        fluid: water_fluid(),
        surface: surface(),
        constants: constants(),
    }
}

#[test]
fn boiling_point_wrapper_matches_saturation_line() {
    for &p in &[50_000.0, 101_325.0, 200_000.0] {
        let t = water_boiling_point(Pressure::new(p)).expect("in range");
        let expected = saturation::saturation_temperature(Pressure::new(p)).expect("in range");
        assert!(rel(t.value(), expected.value()) < 1e-14);
    }
    assert!(water_boiling_point(Pressure::new(1.0e9)).is_err());
}

#[test]
fn correlation_scaling_and_limits() {
    let fluid = water_fluid();
    let surface = surface();
    let constants = constants();

    // Zuber CHF: linear in h_fg and sqrt(rho_v), quarter power of g and sigma.
    let base = zuber_chf(&fluid, &constants).expect("valid").value();
    let mut doubled_latent = fluid;
    doubled_latent.latent_heat = SpecificEnergy::new(2.0 * fluid.latent_heat.value());
    assert!(
        rel(
            zuber_chf(&doubled_latent, &constants)
                .expect("valid")
                .value(),
            2.0 * base
        ) < 1e-12
    );
    let mut quadrupled_g = constants;
    quadrupled_g.gravity = Acceleration::new(16.0 * constants.gravity.value());
    assert!(
        rel(
            zuber_chf(&fluid, &quadrupled_g).expect("valid").value(),
            2.0 * base
        ) < 1e-12
    );
    let mut quadrupled_sigma = fluid;
    quadrupled_sigma.surface_tension = SurfaceTension::new(16.0 * fluid.surface_tension.value());
    assert!(
        rel(
            zuber_chf(&quadrupled_sigma, &constants)
                .expect("valid")
                .value(),
            2.0 * base
        ) < 1e-12
    );

    // Rohsenow is cubic in superheat, and its inverse recovers the superheat.
    let q10 = rohsenow_heat_flux(&fluid, &surface, &constants, Temperature::new(10.0))
        .expect("valid")
        .value();
    let q20 = rohsenow_heat_flux(&fluid, &surface, &constants, Temperature::new(20.0))
        .expect("valid")
        .value();
    assert!(rel(q20, 8.0 * q10) < 1e-12);
    for &dt in &[4.0, 12.0, 25.0] {
        let q =
            rohsenow_heat_flux(&fluid, &surface, &constants, Temperature::new(dt)).expect("valid");
        let back = rohsenow_superheat(&fluid, &surface, &constants, q).expect("valid");
        assert!(
            rel(back.value(), dt) < 1e-10,
            "dt={dt}: back={}",
            back.value()
        );
    }
    assert!(matches!(
        rohsenow_heat_flux(&fluid, &surface, &constants, Temperature::new(-1.0)),
        Err(echo_thermo::boiling::BoilingError::OutOfRange { .. })
    ));

    // Natural convection: Nu ~ Ra^n so q ~ L^(3n - 1) at fixed superheat.
    let q_small = natural_convection_heat_flux(&fluid, &surface, &constants, Temperature::new(5.0))
        .expect("valid")
        .value();
    let mut longer = surface;
    longer.characteristic_length = Length::new(0.2);
    let q_long = natural_convection_heat_flux(&fluid, &longer, &constants, Temperature::new(5.0))
        .expect("valid")
        .value();
    let expected_ratio = 2.0_f64.powf(3.0 * surface.natural_convection_exponent - 1.0);
    assert!(rel(q_long / q_small, expected_ratio) < 1e-12);

    // Bromley film: radiation difference between eps=0.9 and eps=0 matches
    // factor * eps * sigma_SB * (T_w^4 - T_sat^4).
    let dt = Temperature::new(200.0);
    let q_rad_total = bromley_film_heat_flux(&fluid, &surface, &constants, dt)
        .expect("valid")
        .value();
    let mut no_rad = surface;
    no_rad.emissivity = 0.0;
    let q_no_rad = bromley_film_heat_flux(&fluid, &no_rad, &constants, dt)
        .expect("valid")
        .value();
    let t_w = fluid.saturation_temperature.value() + 200.0;
    let t_sat = fluid.saturation_temperature.value();
    let expected_rad = surface.radiation_factor
        * surface.emissivity
        * constants.stefan_boltzmann
        * (t_w.powi(4) - t_sat.powi(4));
    assert!(rel(q_rad_total - q_no_rad, expected_rad) < 1e-12);
    assert!(q_no_rad > 0.0);
}

#[test]
fn leidenfrost_point_matches_minimum_flux() {
    let fluid = water_fluid();
    let surface = surface();
    let constants = constants();
    let q_min = zuber_minimum_flux(&fluid, &constants).expect("valid");
    let leid = leidenfrost_superheat(&fluid, &surface, &constants).expect("valid");
    let q_film = bromley_film_heat_flux(&fluid, &surface, &constants, leid).expect("valid");
    assert!(rel(q_film.value(), q_min.value()) < 1e-9);
    assert!(
        leid.value() > 50.0 && leid.value() < 1000.0,
        "Leid={}",
        leid.value()
    );
    // Increasing the minimum-flux coefficient increases the Leidenfrost superheat.
    let mut higher_min = constants;
    higher_min.zuber_min_coefficient = 1.5 * constants.zuber_min_coefficient;
    let leid_high = leidenfrost_superheat(&fluid, &surface, &higher_min).expect("valid");
    assert!(leid_high.value() > leid.value());
}

#[test]
fn boiling_curve_regimes_are_ordered_and_continuous() {
    let curve = BoilingCurve::new(model()).expect("curve");
    let onset = curve.onset_superheat().value();
    let chf_t = curve.chf_superheat().value();
    let leid_t = curve.leidenfrost_superheat().value();
    eprintln!(
        "curve: onset={onset:.3} K q={:.4e} W/m2; CHF dT={chf_t:.3} K q={:.4e} W/m2; Leidenfrost dT={leid_t:.3} K q_min={:.4e} W/m2",
        curve.onset_flux().value(),
        curve.chf_flux().value(),
        curve.minimum_flux().value()
    );
    assert!(
        onset > 0.0 && onset < chf_t && chf_t < leid_t,
        "{onset} {chf_t} {leid_t}"
    );

    let ambient_fluid = curve.model().fluid;
    let surf = curve.model().surface;
    let consts = curve.model().constants;
    let q_nat =
        natural_convection_heat_flux(&ambient_fluid, &surf, &consts, Temperature::new(onset))
            .expect("valid")
            .value();
    let q_nuc = rohsenow_heat_flux(&ambient_fluid, &surf, &consts, Temperature::new(onset))
        .expect("valid")
        .value();
    assert!(rel(q_nat, q_nuc) < 1e-9, "q_nat={q_nat} q_nuc={q_nuc}");

    let s_onb = curve
        .state_at_superheat(Temperature::new(onset * 1.001))
        .expect("state");
    assert_eq!(s_onb.regime, BoilingRegime::Nucleate);
    let s_pre = curve
        .state_at_superheat(Temperature::new(onset * 0.999))
        .expect("state");
    assert_eq!(s_pre.regime, BoilingRegime::NaturalConvection);

    let s_chf = curve
        .state_at_superheat(curve.chf_superheat())
        .expect("state");
    assert_eq!(s_chf.regime, BoilingRegime::Nucleate);
    assert!(rel(s_chf.heat_flux.value(), curve.chf_flux().value()) < 1e-10);
    let s_trans = curve
        .state_at_superheat(Temperature::new(0.5 * (chf_t + leid_t)))
        .expect("state");
    assert_eq!(s_trans.regime, BoilingRegime::Transition);
    let q_trans_low = curve
        .state_at_superheat(Temperature::new(chf_t + 0.1 * (leid_t - chf_t)))
        .expect("state")
        .heat_flux
        .value();
    let q_trans_high = curve
        .state_at_superheat(Temperature::new(chf_t + 0.2 * (leid_t - chf_t)))
        .expect("state")
        .heat_flux
        .value();
    assert!(q_trans_high < q_trans_low, "transition must decrease");

    let s_leid = curve
        .state_at_superheat(curve.leidenfrost_superheat())
        .expect("state");
    assert_eq!(s_leid.regime, BoilingRegime::Transition);
    assert!(rel(s_leid.heat_flux.value(), curve.minimum_flux().value()) < 1e-9);
    let s_film = curve
        .state_at_superheat(Temperature::new(leid_t * 1.01))
        .expect("state");
    assert_eq!(s_film.regime, BoilingRegime::Film);
    assert!(s_film.heat_flux.value() > s_leid.heat_flux.value());

    // Effective coefficient is q / dT.
    let s_mid = curve
        .state_at_superheat(Temperature::new(0.5 * onset))
        .expect("state");
    assert!(
        rel(
            s_mid.heat_transfer_coefficient.value(),
            s_mid.heat_flux.value() / s_mid.superheat.value()
        ) < 1e-12
    );
    assert!(matches!(
        curve.state_at_superheat(Temperature::new(-1.0)),
        Err(echo_thermo::boiling::BoilingError::OutOfRange { .. })
    ));
}

#[test]
fn heat_flux_control_jumps_while_temperature_control_is_continuous() {
    let curve = BoilingCurve::new(model()).expect("curve");
    let chf = curve.chf_flux();
    let q_min = curve.minimum_flux();
    let mid_flux = HeatFlux::new(0.5 * (chf.value() + q_min.value()));

    // Heating up: nucleate branch holds until CHF, then jumps to the film branch.
    let up = flux_controlled_path(
        &curve,
        &[
            HeatFlux::new(0.5 * q_min.value()),
            HeatFlux::new(0.9 * chf.value()),
            HeatFlux::new(1.1 * chf.value()),
            HeatFlux::new(2.0 * chf.value()),
        ],
        StableBranch::Nucleate,
    )
    .expect("path");
    assert_eq!(up[0].branch, StableBranch::Nucleate);
    assert_eq!(up[1].branch, StableBranch::Nucleate);
    assert_eq!(up[2].branch, StableBranch::Film);
    assert_eq!(up[3].branch, StableBranch::Film);
    assert!(up[2].state.superheat.value() > curve.chf_superheat().value());

    // Cooling down: film branch holds until below q_min, then jumps back.
    let down_film = flux_controlled_path(
        &curve,
        &[
            HeatFlux::new(2.0 * chf.value()),
            mid_flux,
            HeatFlux::new(1.1 * q_min.value()),
            HeatFlux::new(0.9 * q_min.value()),
            HeatFlux::new(0.5 * q_min.value()),
        ],
        StableBranch::Film,
    )
    .expect("path");
    assert_eq!(down_film[0].branch, StableBranch::Film);
    assert_eq!(down_film[1].branch, StableBranch::Film);
    assert_eq!(down_film[2].branch, StableBranch::Film);
    assert_eq!(down_film[3].branch, StableBranch::Nucleate);
    assert_eq!(down_film[4].branch, StableBranch::Nucleate);

    // At the intermediate flux both branches give different temperatures.
    let lower = curve
        .equilibrium_at_flux(mid_flux, StableBranch::Nucleate)
        .expect("nucleate");
    let upper = curve
        .equilibrium_at_flux(mid_flux, StableBranch::Film)
        .expect("film");
    assert_eq!(lower.branch, StableBranch::Nucleate);
    assert_eq!(upper.branch, StableBranch::Film);
    assert!(
        upper.state.superheat.value() > 2.0 * lower.state.superheat.value(),
        "lower={} upper={}",
        lower.state.superheat.value(),
        upper.state.superheat.value()
    );
    // Same flux is delivered on both branches.
    assert!(rel(lower.state.heat_flux.value(), mid_flux.value()) < 1e-6);
    assert!(rel(upper.state.heat_flux.value(), mid_flux.value()) < 1e-6);

    // Temperature control: a monotone superheat ramp passes through transition
    // continuously and never changes branch; check continuity at the boundaries.
    let ramp: Vec<Temperature> = (0..=24)
        .map(|i| Temperature::new(curve.leidenfrost_superheat().value() * i as f64 / 4.0))
        .collect();
    let temp_path = temperature_controlled_path(&curve, &ramp).expect("path");
    assert!(
        temp_path
            .iter()
            .any(|s| s.regime == BoilingRegime::Transition)
    );
    let chf_t = curve.chf_superheat().value();
    let leid_t = curve.leidenfrost_superheat().value();
    for &boundary in &[chf_t, leid_t] {
        let eps = boundary * 1.0e-7;
        let below = curve
            .state_at_superheat(Temperature::new(boundary - eps))
            .expect("state")
            .heat_flux
            .value();
        let above = curve
            .state_at_superheat(Temperature::new(boundary + eps))
            .expect("state")
            .heat_flux
            .value();
        assert!(
            rel(above, below) < 1.0e-4,
            "temperature-controlled jump at {boundary}: {below} -> {above}"
        );
    }
    // Meanwhile the flux-controlled path jumps by a large superheat at CHF.
    let jump = up[2].state.superheat.value() - up[1].state.superheat.value();
    assert!(jump > curve.chf_superheat().value());
}

#[test]
fn invalid_parameters_return_errors() {
    let mut bad = model();
    bad.fluid.latent_heat = SpecificEnergy::new(0.0);
    assert!(BoilingCurve::new(bad).is_err());

    let mut bad_fluid = water_fluid();
    bad_fluid.vapor_density = Density::new(2000.0);
    assert!(zuber_chf(&bad_fluid, &constants()).is_err());

    let curve = BoilingCurve::new(model()).expect("curve");
    assert!(matches!(
        curve.equilibrium_at_flux(HeatFlux::new(-1.0), StableBranch::Nucleate),
        Err(echo_thermo::boiling::BoilingError::OutOfRange { .. })
    ));
}
