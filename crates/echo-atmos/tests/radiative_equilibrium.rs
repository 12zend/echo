//! Tests for radiative equilibrium, radiative-convective equilibrium, energy
//! balance, time evolution and grey/windowed-grey greenhouse behaviour.
//!
//! Terms: PH-09-034, PH-09-035, PH-09-038

use echo_atmos::radiative::{
    ArealHeatCapacity, Flux, LapseRate, LongwaveBand, OpticalDepth, RadiativeColumn,
    RadiativeError, ShortwaveLayer, SolarForcing, StefanBoltzmann, Temperature, ThermalState,
    TwoStreamScheme, eddington_surface_temperature, eddington_temperature_profile,
    effective_temperature, evolve_radiative_equilibrium, exponential_integral,
    logarithmic_radiative_forcing, longwave_exact, planetary_effective_temperature,
    radiative_convective_equilibrium, radiative_equilibrium, radiative_heating,
    single_layer_surface_temperature,
};
use echo_core::units::{Dimensionless, InverseLength, Length, Time};

// Stefan-Boltzmann constant from `params/core/constants.toml` (`const.sigma_SB`,
// CODATA 2022 derived value; original source not opened here, unverified).
const SIGMA: f64 = 5.670_374_419_184e-8;

fn sigma() -> StefanBoltzmann {
    StefanBoltzmann::new(SIGMA)
}

fn dim(v: f64) -> Dimensionless {
    Dimensionless::new(v)
}

fn flux(v: f64) -> Flux {
    Flux::new(v)
}

fn temp(v: f64) -> Temperature {
    Temperature::new(v)
}

fn len(v: f64) -> Length {
    Length::new(v)
}

fn inv_len(v: f64) -> InverseLength {
    InverseLength::new(v)
}

fn optical_depth(v: f64) -> OpticalDepth {
    OpticalDepth::new(v)
}

fn lapse(v: f64) -> LapseRate {
    Temperature::new(v) / Length::new(1.0)
}

fn shortwave_transparent() -> ShortwaveLayer {
    ShortwaveLayer {
        extinction: inv_len(0.0),
        single_scattering_albedo: dim(0.0),
        asymmetry: dim(0.0),
    }
}

fn gray_column(
    thicknesses: Vec<f64>,
    absorption: Vec<f64>,
    surface_albedo: f64,
) -> RadiativeColumn {
    let n = thicknesses.len();
    RadiativeColumn {
        layer_thicknesses: thicknesses.into_iter().map(len).collect(),
        longwave_bands: vec![LongwaveBand {
            weight: dim(1.0),
            absorption: absorption.into_iter().map(inv_len).collect(),
        }],
        shortwave_layers: vec![shortwave_transparent(); n],
        surface_shortwave_albedo: dim(surface_albedo),
        surface_longwave_emissivity: dim(1.0),
    }
}

#[test]
fn effective_temperature_and_sensitivity_match_analytic() {
    let s = 1361.0;
    let te = planetary_effective_temperature(flux(s), dim(0.30), sigma()).unwrap();
    // Externally computed: [1361 * 0.70 / (4 * 5.670374419184e-8)]^(1/4).
    let expected = 254.578_140_114_506_45;
    assert!(
        ((te.value() - expected) / expected).abs() < 1.0e-9,
        "T_e = {}, expected {expected}",
        te.value()
    );
    let te0 = planetary_effective_temperature(flux(s), dim(0.0), sigma()).unwrap();
    let expected0 = 278.321_399_356_142_6;
    assert!((te0.value() - expected0).abs() / expected0 < 1.0e-9);
    let te_alt = planetary_effective_temperature(flux(1361.17), dim(0.30), sigma()).unwrap();
    assert!(((te_alt.value() - 254.586_089_463_659_3) / 254.586_089_463_659_3).abs() < 1.0e-9);

    let absorbed = flux(s * (1.0 - 0.30) / 4.0);
    let te2 = effective_temperature(absorbed, sigma()).unwrap();
    assert!((te2.value() - expected).abs() / expected < 1.0e-12);

    // Finite-difference sensitivity against dT/dS = T/(4S) and
    // dT/dA = -T/(4(1-A)).
    let h = 1.0e-5;
    let te_s_hi = planetary_effective_temperature(flux(s * (1.0 + h)), dim(0.30), sigma()).unwrap();
    let te_s_lo = planetary_effective_temperature(flux(s * (1.0 - h)), dim(0.30), sigma()).unwrap();
    let dtds = (te_s_hi.value() - te_s_lo.value()) / (2.0 * h * s);
    let dtds_expected = te.value() / (4.0 * s);
    assert!(
        ((dtds - dtds_expected) / dtds_expected).abs() < 2.0e-7,
        "dT/dS {dtds} vs {dtds_expected}"
    );
    let te_a_hi = planetary_effective_temperature(flux(s), dim(0.30 + h), sigma()).unwrap();
    let te_a_lo = planetary_effective_temperature(flux(s), dim(0.30 - h), sigma()).unwrap();
    let dtda = (te_a_hi.value() - te_a_lo.value()) / (2.0 * h);
    let dtda_expected = -te.value() / (4.0 * (1.0 - 0.30));
    assert!(
        ((dtda - dtda_expected) / dtda_expected).abs() < 2.0e-7,
        "dT/dA {dtda} vs {dtda_expected}"
    );
    assert!(effective_temperature(flux(-1.0), sigma()).is_err());
    assert!(planetary_effective_temperature(flux(s), dim(1.1), sigma()).is_err());
    assert!(planetary_effective_temperature(flux(s), dim(0.3), StefanBoltzmann::new(0.0)).is_err());
}

#[test]
fn eddington_grey_analytic_solution_satisfies_residual_and_jump() {
    let t_eff = temp(254.586_09);
    let tau_s = optical_depth(2.0);
    let surface = eddington_surface_temperature(tau_s, t_eff).unwrap().value();
    let adjacent = eddington_temperature_profile(tau_s, t_eff).unwrap().value();
    let sigma_te4 = t_eff.value().powi(4);
    // Jump: sigma (T_s^4 - T_a(tau_s)^4) = F/2.
    let jump = surface.powi(4) - adjacent.powi(4);
    assert!(
        ((jump - 0.5 * sigma_te4) / (0.5 * sigma_te4)).abs() < 1.0e-12,
        "jump {jump} vs {}",
        0.5 * sigma_te4
    );
    // Top boundary: sigma T(0)^4 = F/2.
    let top = eddington_temperature_profile(optical_depth(0.0), t_eff)
        .unwrap()
        .value();
    assert!(((top.powi(4) - 0.5 * sigma_te4) / sigma_te4).abs() < 1.0e-12);

    // ODE residual: d(T^4)/dtau = (3/4) T_e^4.
    let h = 1.0e-4;
    for &t in &[0.2, 0.8, 1.7, 3.0] {
        let hi = eddington_temperature_profile(optical_depth(t + h), t_eff)
            .unwrap()
            .value();
        let lo = eddington_temperature_profile(optical_depth(t - h), t_eff)
            .unwrap()
            .value();
        let slope = (hi.powi(4) - lo.powi(4)) / (2.0 * h);
        let expected = 0.75 * sigma_te4;
        assert!(
            ((slope - expected) / expected).abs() < 1.0e-7,
            "slope {slope} vs {expected}"
        );
    }

    let eps_formula = |eps: f64, te: f64| -> f64 { te * (2.0 / (2.0 - eps)).powf(0.25) };
    for &eps in &[0.0, 0.25, 0.5, 1.0] {
        let got = single_layer_surface_temperature(dim(eps), t_eff)
            .unwrap()
            .value();
        assert!((got - eps_formula(eps, t_eff.value())).abs() < 1.0e-12);
    }
    assert!(eddington_temperature_profile(optical_depth(-0.1), t_eff).is_err());
    assert!(eddington_surface_temperature(optical_depth(-0.1), t_eff).is_err());
    assert!(single_layer_surface_temperature(dim(2.0), t_eff).is_err());
}

#[test]
fn single_isothermal_layer_equilibrium_matches_analytic_emissivity() {
    let thickness = 1000.0;
    let tau_layer = 0.8;
    let column = gray_column(vec![thickness], vec![tau_layer / thickness], 0.30);
    let incoming = flux(1361.0 / 4.0);
    let forcing = SolarForcing {
        incoming_flux: incoming,
        solar_zenith_cosine: dim(1.0),
        shortwave_scheme: TwoStreamScheme::Eddington,
    };
    let eq = radiative_equilibrium(&column, forcing, sigma()).unwrap();
    let absorbed = incoming.value() * (1.0 - 0.30);
    let te = effective_temperature(flux(absorbed), sigma()).unwrap();
    let e3 = exponential_integral(3, optical_depth(tau_layer))
        .unwrap()
        .value();
    let eps = 1.0 - 2.0 * e3;
    let expected_ts = te.value() * (2.0 / (2.0 - eps)).powf(0.25);
    assert!(
        ((eq.surface_temperature.value() - expected_ts) / expected_ts).abs() < 1.0e-11,
        "Ts {}, expected {expected_ts}",
        eq.surface_temperature.value()
    );
    let expected_layer = expected_ts / 2.0_f64.powf(0.25);
    assert!(((eq.layer_temperatures[0].value() - expected_layer) / expected_layer).abs() < 1.0e-11);
    assert!(eq.layer_radiative_heating[0].value().abs() < 1.0e-8);
    assert!(eq.surface_radiative_heating.value().abs() < 1.0e-8);
    assert!(eq.toa_net_downward.value().abs() < 1.0e-8);

    // Scaling with solar constant and surface albedo in this transparent-SW
    // single-layer model: all temperatures scale with [S(1-A)]^(1/4).
    let forcing_s2 = SolarForcing {
        incoming_flux: flux(incoming.value() * 1.01),
        ..forcing
    };
    let eq_s2 = radiative_equilibrium(&column, forcing_s2, sigma()).unwrap();
    let ratio = eq_s2.surface_temperature.value() / eq.surface_temperature.value();
    let expected_ratio = 1.01_f64.powf(0.25);
    assert!(
        (ratio - expected_ratio).abs() < 1.0e-9,
        "S scaling {ratio} vs {expected_ratio}"
    );

    let albedo_column = gray_column(vec![thickness], vec![tau_layer / thickness], 0.40);
    let eq_a2 = radiative_equilibrium(&albedo_column, forcing, sigma()).unwrap();
    let ratio_a = eq_a2.surface_temperature.value() / eq.surface_temperature.value();
    let expected_ratio_a = ((1.0_f64 - 0.4) / (1.0 - 0.3)).powf(0.25);
    assert!(
        (ratio_a - expected_ratio_a).abs() < 1.0e-9,
        "A scaling {ratio_a} vs {expected_ratio_a}"
    );

    // Thin and thick layer limits of the emissivity formula.
    let thin_column = gray_column(vec![thickness], vec![1.0e-8 / thickness], 0.30);
    let eq_thin = radiative_equilibrium(&thin_column, forcing, sigma()).unwrap();
    let te_value = te.value();
    assert!(
        ((eq_thin.surface_temperature.value() - te_value) / te_value).abs() < 1.0e-4,
        "thin Ts {} vs Te {te_value}",
        eq_thin.surface_temperature.value()
    );
    let thick_column = gray_column(vec![thickness], vec![20.0 / thickness], 0.30);
    let eq_thick = radiative_equilibrium(&thick_column, forcing, sigma()).unwrap();
    let expected_thick = te_value * 2.0_f64.powf(0.25);
    assert!(
        ((eq_thick.surface_temperature.value() - expected_thick) / expected_thick).abs() < 1.0e-8
    );
}

#[test]
fn height_varying_grey_equilibrium_converges_and_closes_budget() {
    let z_top = 15_000.0_f64;
    let h_scale = 5_000.0_f64;
    let kappa0 = 2.0e-4_f64;
    let incoming = flux(1361.0 * 0.7 / 4.0);
    let forcing = SolarForcing {
        incoming_flux: incoming,
        solar_zenith_cosine: dim(1.0),
        shortwave_scheme: TwoStreamScheme::Eddington,
    };
    let mut surface_temps = Vec::new();
    let mut overlaps = Vec::new();
    for &n in &[16usize, 32, 64, 128] {
        let dz = z_top / n as f64;
        let mut thicknesses = Vec::with_capacity(n);
        let mut absorption = Vec::with_capacity(n);
        for i in 0..n {
            let z_center = z_top - (i as f64 + 0.5) * dz;
            thicknesses.push(dz);
            absorption.push(kappa0 * (-z_center / h_scale).exp());
        }
        let column = gray_column(thicknesses, absorption, 0.30);
        let eq = radiative_equilibrium(&column, forcing, sigma()).unwrap();
        surface_temps.push(eq.surface_temperature.value());
        let max_layer = eq
            .layer_radiative_heating
            .iter()
            .map(|f| f.value().abs())
            .fold(0.0_f64, f64::max);
        overlaps.push((
            n,
            max_layer,
            eq.toa_net_downward.value(),
            eq.surface_radiative_heating.value(),
        ));
        assert!(
            eq.toa_net_downward.value().abs() < 1.0e-8,
            "TOA residual {:?}",
            overlaps.last()
        );
        assert!(eq.surface_radiative_heating.value().abs() < 1.0e-8);
        assert!(max_layer < 1.0e-8, "layer residual at n={n}: {max_layer}");
    }
    // Estimate the limit with Richardson extrapolation between N=64 and N=128
    // and check second-order convergence of the surface temperature.
    let t1 = surface_temps[surface_temps.len() - 2];
    let t2 = surface_temps[surface_temps.len() - 1];
    let limit = t2 + (t2 - t1) / 3.0;
    for (idx, &t) in surface_temps.iter().enumerate() {
        let n = 16usize << idx;
        let err = (t - limit).abs();
        assert!(
            err < 0.2,
            "N={n} surface temperature error {err} K (values {surface_temps:?})"
        );
    }
    let order = ((surface_temps[2] - surface_temps[1]).abs()
        / (surface_temps[3] - surface_temps[2]).abs())
    .log2();
    assert!(
        order > 1.4,
        "convergence order {order}, T_s {surface_temps:?}"
    );
}

#[test]
fn time_evolution_approaches_direct_equilibrium() {
    let n = 6usize;
    let thickness = 2000.0;
    let thicknesses = vec![thickness; n];
    // Height-varying absorption increasing downward, plus shortwave absorption
    // in two layers.
    let absorption: Vec<f64> = (0..n)
        .map(|i| 0.3e-4 + 0.7e-4 * (i as f64) / (n as f64 - 1.0))
        .collect();
    let mut shortwave_layers = vec![shortwave_transparent(); n];
    shortwave_layers[4] = ShortwaveLayer {
        extinction: inv_len(1.0e-4),
        single_scattering_albedo: dim(0.5),
        asymmetry: dim(0.1),
    };
    shortwave_layers[5] = ShortwaveLayer {
        extinction: inv_len(2.0e-4),
        single_scattering_albedo: dim(0.3),
        asymmetry: dim(0.0),
    };
    let column = RadiativeColumn {
        layer_thicknesses: thicknesses.into_iter().map(len).collect(),
        longwave_bands: vec![LongwaveBand {
            weight: dim(1.0),
            absorption: absorption.into_iter().map(inv_len).collect(),
        }],
        shortwave_layers,
        surface_shortwave_albedo: dim(0.25),
        surface_longwave_emissivity: dim(1.0),
    };
    let forcing = SolarForcing {
        incoming_flux: flux(1361.0 / 4.0),
        solar_zenith_cosine: dim(0.6),
        shortwave_scheme: TwoStreamScheme::Eddington,
    };
    let eq = radiative_equilibrium(&column, forcing, sigma()).unwrap();
    let initial = ThermalState {
        layer_temperatures: vec![temp(250.0); n],
        surface_temperature: temp(285.0),
    };
    let layer_caps = vec![ArealHeatCapacity::new(2.0e5); n];
    let surface_cap = ArealHeatCapacity::new(1.0e6);
    let result = evolve_radiative_equilibrium(
        &column,
        &initial,
        forcing,
        sigma(),
        &layer_caps,
        surface_cap,
        Time::new(2000.0),
        10_000,
    )
    .unwrap();
    for i in 0..n {
        let diff =
            (result.state.layer_temperatures[i].value() - eq.layer_temperatures[i].value()).abs();
        assert!(
            diff < 1.0e-4,
            "layer {i}: evolved {}, equilibrium {}, diff {diff}",
            result.state.layer_temperatures[i].value(),
            eq.layer_temperatures[i].value()
        );
    }
    let diff_s = (result.state.surface_temperature.value() - eq.surface_temperature.value()).abs();
    assert!(
        diff_s < 1.0e-4,
        "surface evolved {}, equilibrium {}, diff {diff_s}",
        result.state.surface_temperature.value(),
        eq.surface_temperature.value()
    );
    let final_max = result
        .final_heating
        .layers
        .iter()
        .map(|f| f.value().abs())
        .fold(0.0_f64, f64::max);
    assert!(final_max < 1.0e-5, "final layer heating {final_max}");
    assert!(result.final_heating.surface.value().abs() < 1.0e-5);
    assert_eq!(result.steps, 10_000);
    assert!((result.elapsed.value() - 2.0e7).abs() < 1.0e-6);

    // The direct radiative heating at the equilibrium state is zero.
    let h = radiative_heating(
        &column,
        &eq.layer_temperatures,
        eq.surface_temperature,
        forcing,
        sigma(),
    )
    .unwrap();
    assert!(h.layers.iter().all(|f| f.value().abs() < 1.0e-8));
    assert!(h.surface.value().abs() < 1.0e-8);
}

#[test]
fn windowed_grey_warms_surface_and_cools_upper_levels_with_more_absorber() {
    let n = 24usize;
    let thickness = 1000.0;
    let build = |scale: f64| -> RadiativeColumn {
        let thicknesses = vec![thickness; n];
        let absorption: Vec<InverseLength> = (0..n)
            .map(|i| {
                // Absorbing band concentrated in the lower atmosphere, as a
                // height-varying grey absorber; the window band is transparent.
                let z = (n as f64 - i as f64 - 0.5) * thickness;
                inv_len(scale * 1.5e-4 * (-z / 5000.0_f64).exp())
            })
            .collect();
        RadiativeColumn {
            layer_thicknesses: thicknesses.into_iter().map(len).collect(),
            longwave_bands: vec![
                LongwaveBand {
                    weight: dim(0.8),
                    absorption,
                },
                LongwaveBand {
                    weight: dim(0.2),
                    absorption: vec![inv_len(0.0); n],
                },
            ],
            shortwave_layers: vec![shortwave_transparent(); n],
            surface_shortwave_albedo: dim(0.30),
            surface_longwave_emissivity: dim(1.0),
        }
    };
    let forcing = SolarForcing {
        incoming_flux: flux(1361.0 / 4.0),
        solar_zenith_cosine: dim(1.0),
        shortwave_scheme: TwoStreamScheme::Eddington,
    };
    let gamma = lapse(6.5e-3);
    let low = radiative_convective_equilibrium(&build(1.0), forcing, gamma, sigma()).unwrap();
    let high = radiative_convective_equilibrium(&build(3.0), forcing, gamma, sigma()).unwrap();
    assert!(
        high.surface_temperature.value() > low.surface_temperature.value() + 1.0,
        "surface: low {}, high {}",
        low.surface_temperature.value(),
        high.surface_temperature.value()
    );
    assert!(
        high.layer_temperatures[0].value() < low.layer_temperatures[0].value() - 0.05,
        "top layer: low {}, high {}",
        low.layer_temperatures[0].value(),
        high.layer_temperatures[0].value()
    );
    for sol in [&low, &high] {
        assert!(sol.toa_net_downward.value().abs() < 1.0e-8);
        let column_sum = sol
            .layer_radiative_heating
            .iter()
            .map(|f| f.value())
            .sum::<f64>()
            + sol.surface_radiative_heating.value();
        assert!(column_sum.abs() < 1.0e-8, "column sum {column_sum}");
        assert!(sol.surface_radiative_heating.value() > 0.0);
        assert!(sol.convective_top_layer.is_some());
        let caps = sol.convective_top_layer.unwrap();
        // In the convective region T_i = T_s - Gamma z_i.
        let heights = build(1.0).layer_center_heights();
        for (i, (&t_layer, height)) in sol
            .layer_temperatures
            .iter()
            .zip(&heights)
            .enumerate()
            .skip(caps)
        {
            let expected = sol.surface_temperature.value() - 6.5e-3 * height.value();
            assert!(
                (t_layer.value() - expected).abs() < 1.0e-9,
                "layer {i} T {} vs {expected}",
                t_layer.value()
            );
        }
        // Stratospheric layers are in radiative equilibrium.
        #[allow(clippy::needless_range_loop)]
        for i in 0..caps {
            assert!(
                sol.layer_radiative_heating[i].value().abs() < 1.0e-7,
                "stratospheric heating at {i}: {}",
                sol.layer_radiative_heating[i].value()
            );
        }
    }
}

#[test]
fn radiative_convective_equilibrium_honours_lapse_rate_and_limits() {
    let n = 16usize;
    let thickness = 1000.0;
    let thicknesses = vec![thickness; n];
    let absorption: Vec<InverseLength> = (0..n)
        .map(|i| {
            let z = (n as f64 - i as f64 - 0.5) * thickness;
            inv_len(2.0e-4 * (-z / 6000.0_f64).exp())
        })
        .collect();
    let column = RadiativeColumn {
        layer_thicknesses: thicknesses.into_iter().map(len).collect(),
        longwave_bands: vec![LongwaveBand {
            weight: dim(1.0),
            absorption,
        }],
        shortwave_layers: vec![shortwave_transparent(); n],
        surface_shortwave_albedo: dim(0.3),
        surface_longwave_emissivity: dim(1.0),
    };
    let forcing = SolarForcing {
        incoming_flux: flux(1361.0 * 0.7 / 4.0),
        solar_zenith_cosine: dim(1.0),
        shortwave_scheme: TwoStreamScheme::Eddington,
    };
    let gamma = lapse(6.5e-3);
    let rce = radiative_convective_equilibrium(&column, forcing, gamma, sigma()).unwrap();
    let pure = radiative_equilibrium(&column, forcing, sigma()).unwrap();
    // Convective adjustment carries heat upward from the surface and warms the
    // lower atmosphere relative to the purely radiative profile, cooling the
    // surface (as in a grey radiative-convective column).
    assert!(
        (rce.surface_temperature.value() - pure.surface_temperature.value()).abs() > 1.0,
        "RCE Ts {} vs pure {}",
        rce.surface_temperature.value(),
        pure.surface_temperature.value()
    );
    assert!(
        rce.layer_temperatures[n - 1].value() > pure.layer_temperatures[n - 1].value(),
        "lowest layer RCE {} vs pure {}",
        rce.layer_temperatures[n - 1].value(),
        pure.layer_temperatures[n - 1].value()
    );
    assert!(rce.convective_top_layer.is_some());
    let sum_heating = rce
        .layer_radiative_heating
        .iter()
        .map(|f| f.value())
        .sum::<f64>()
        + rce.surface_radiative_heating.value();
    assert!(
        sum_heating.abs() < 1.0e-8,
        "column heating sum {sum_heating}"
    );
    let k = rce.convective_top_layer.unwrap();
    let heights = column.layer_center_heights();
    for (&t_layer, height) in rce.layer_temperatures.iter().zip(&heights).skip(k) {
        let expected = rce.surface_temperature.value() - 6.5e-3 * height.value();
        assert!((t_layer.value() - expected).abs() < 1.0e-9);
    }
    // No layer above the convective top is superadiabatic relative to Gamma.
    for i in 0..k {
        if i + 1 < n {
            let dz = heights[i].value() - heights[i + 1].value();
            let actual =
                (rce.layer_temperatures[i + 1].value() - rce.layer_temperatures[i].value()) / dz;
            assert!(actual <= 6.5e-3 + 1.0e-8, "layer {i} lapse {actual}");
        }
    }

    // A very large critical lapse rate makes the radiative profile stable, so
    // no convection is applied and the pure radiative solution is returned.
    let stable_gamma = lapse(1.0);
    let no_conv =
        radiative_convective_equilibrium(&column, forcing, stable_gamma, sigma()).unwrap();
    assert!(no_conv.convective_top_layer.is_none());
    assert!(
        (no_conv.surface_temperature.value() - pure.surface_temperature.value()).abs() < 1.0e-9
    );
    assert!(radiative_convective_equilibrium(&column, forcing, lapse(-1.0), sigma()).is_err());
    assert!(radiative_convective_equilibrium(&column, forcing, lapse(0.0), sigma()).is_err());
}

#[test]
fn equilibrium_and_evolution_errors_are_reported() {
    let column = gray_column(vec![1000.0], vec![1.0e-4], 0.3);
    let forcing = SolarForcing {
        incoming_flux: flux(340.0),
        solar_zenith_cosine: dim(1.0),
        shortwave_scheme: TwoStreamScheme::Eddington,
    };
    // Transparent atmosphere has an undetermined atmospheric temperature.
    let transparent = gray_column(vec![1000.0], vec![0.0], 0.3);
    let e: Result<_, RadiativeError> = radiative_equilibrium(&transparent, forcing, sigma());
    assert!(e.is_err());

    let bad_weights = RadiativeColumn {
        longwave_bands: vec![LongwaveBand {
            weight: dim(0.9),
            absorption: vec![inv_len(1.0e-4)],
        }],
        ..column.clone()
    };
    assert!(radiative_equilibrium(&bad_weights, forcing, sigma()).is_err());
    let bad_thickness = RadiativeColumn {
        layer_thicknesses: vec![len(0.0)],
        ..column.clone()
    };
    assert!(radiative_equilibrium(&bad_thickness, forcing, sigma()).is_err());
    let bad_albedo = RadiativeColumn {
        surface_shortwave_albedo: dim(1.1),
        ..column.clone()
    };
    assert!(radiative_equilibrium(&bad_albedo, forcing, sigma()).is_err());
    assert!(radiative_equilibrium(&column, forcing, StefanBoltzmann::new(0.0)).is_err());
    let bad_mu = SolarForcing {
        solar_zenith_cosine: dim(0.0),
        ..forcing
    };
    assert!(radiative_equilibrium(&column, bad_mu, sigma()).is_err());

    let initial = ThermalState {
        layer_temperatures: vec![temp(280.0)],
        surface_temperature: temp(290.0),
    };
    let caps = vec![ArealHeatCapacity::new(1.0e6)];
    let scap = ArealHeatCapacity::new(1.0e6);
    assert!(
        evolve_radiative_equilibrium(
            &column,
            &initial,
            forcing,
            sigma(),
            &caps,
            scap,
            Time::new(0.0),
            10
        )
        .is_err()
    );
    assert!(
        evolve_radiative_equilibrium(
            &column,
            &initial,
            forcing,
            sigma(),
            &caps,
            scap,
            Time::new(100.0),
            0
        )
        .is_err()
    );
    assert!(
        evolve_radiative_equilibrium(
            &column,
            &initial,
            forcing,
            sigma(),
            &[ArealHeatCapacity::new(0.0)],
            scap,
            Time::new(100.0),
            10
        )
        .is_err()
    );
    assert!(
        evolve_radiative_equilibrium(
            &column,
            &initial,
            forcing,
            sigma(),
            &caps,
            scap,
            Time::new(1.0e9),
            10
        )
        .is_err()
    );
}

#[test]
fn k_distribution_band_sum_matches_single_band_fluxes() {
    let n = 10usize;
    let thickness = 1000.0;
    let z_top = n as f64 * thickness;
    let weights = [0.5, 0.3, 0.2];
    let band_kappas: [Box<dyn Fn(f64) -> f64>; 3] = [
        Box::new(|z: f64| 3.0e-4 * (1.0 - 0.5 * z / 10_000.0)),
        Box::new(|z: f64| 1.2e-4 * (-z / 4000.0).exp()),
        Box::new(|_z: f64| 2.0e-5),
    ];
    let mut longwave_bands = Vec::new();
    for (weight, kappa) in weights.iter().zip(&band_kappas) {
        let mut absorption = Vec::with_capacity(n);
        for i in 0..n {
            let z_center = z_top - (i as f64 + 0.5) * thickness;
            absorption.push(inv_len(kappa(z_center)));
        }
        longwave_bands.push(LongwaveBand {
            weight: dim(*weight),
            absorption,
        });
    }
    let column = RadiativeColumn {
        layer_thicknesses: (0..n).map(|_| len(thickness)).collect(),
        longwave_bands,
        shortwave_layers: vec![shortwave_transparent(); n],
        surface_shortwave_albedo: dim(0.3),
        surface_longwave_emissivity: dim(1.0),
    };
    let forcing = SolarForcing {
        incoming_flux: flux(1361.0 * 0.7 / 4.0),
        solar_zenith_cosine: dim(1.0),
        shortwave_scheme: TwoStreamScheme::Eddington,
    };
    let eq = radiative_equilibrium(&column, forcing, sigma()).unwrap();
    assert!(eq.toa_net_downward.value().abs() < 1.0e-8);
    let sum_heating = eq
        .layer_radiative_heating
        .iter()
        .map(|f| f.value())
        .sum::<f64>()
        + eq.surface_radiative_heating.value();
    assert!(sum_heating.abs() < 1.0e-8);

    let taus_all = column.longwave_optical_depths();
    let mut upward = vec![0.0; n + 1];
    let mut downward = vec![0.0; n + 1];
    for (weight, taus) in weights.iter().zip(&taus_all) {
        let band = longwave_exact(
            taus,
            &eq.layer_temperatures,
            eq.surface_temperature,
            dim(1.0),
            sigma(),
        )
        .unwrap();
        for i in 0..=n {
            upward[i] += weight * band.upward[i].value();
            downward[i] += weight * band.downward[i].value();
        }
    }
    for i in 0..=n {
        let scale = eq.longwave.olr().value().max(1.0);
        assert!(
            (eq.longwave.upward[i].value() - upward[i]).abs() < 1.0e-9 * scale,
            "interface {i}: upward {} vs {}",
            eq.longwave.upward[i].value(),
            upward[i]
        );
        assert!(
            (eq.longwave.downward[i].value() - downward[i]).abs() < 1.0e-9 * scale,
            "interface {i}: downward {} vs {}",
            eq.longwave.downward[i].value(),
            downward[i]
        );
    }
}

#[test]
fn effective_emission_height_matches_single_layer_and_tracks_opacity() {
    use echo_atmos::radiative::effective_emission_height;

    // Single isothermal layer: derive the weighted height directly from the
    // exact layer flux formula.
    let thickness = 1000.0;
    let tau_layer = 0.8;
    let t_s = 300.0;
    let t_a = 250.0;
    let column = gray_column(vec![thickness], vec![tau_layer / thickness], 0.3);
    let h = effective_emission_height(&column, &[temp(t_a)], temp(t_s), sigma())
        .unwrap()
        .value();
    let e3 = exponential_integral(3, optical_depth(tau_layer))
        .unwrap()
        .value();
    let olr = 2.0 * e3 * SIGMA * t_s.powi(4) + (1.0 - 2.0 * e3) * SIGMA * t_a.powi(4);
    let atm_contribution = (1.0 - 2.0 * e3) * SIGMA * t_a.powi(4);
    let expected = 0.5 * thickness * atm_contribution / olr;
    assert!(
        (h - expected).abs() < 1.0e-10,
        "single layer height {h}, expected {expected}"
    );
    // Also check that this single-layer OLR matches the public longwave solver.
    let lw = longwave_exact(
        &[optical_depth(tau_layer)],
        &[temp(t_a)],
        temp(t_s),
        dim(1.0),
        sigma(),
    )
    .unwrap();
    assert!((lw.olr().value() - olr).abs() < 1.0e-10);

    // Uniform-temperature layers: more opacity shifts the effective emission
    // height upward toward the top layer centre (7.5 km for 8 x 1 km).
    let n = 8usize;
    let mut heights = Vec::new();
    for &kappa in &[0.0, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2] {
        let col = gray_column(vec![1000.0; n], vec![kappa; n], 0.3);
        let h = effective_emission_height(&col, &vec![temp(250.0); n], temp(300.0), sigma())
            .unwrap()
            .value();
        heights.push(h);
    }
    assert!(
        (heights[0]).abs() < 1.0e-12,
        "transparent height {}",
        heights[0]
    );
    for w in heights.windows(2) {
        assert!(w[1] > w[0], "heights not increasing: {heights:?}");
    }
    assert!(
        heights[4] > 7000.0 && heights[4] <= 7500.0,
        "thick height {}",
        heights[4]
    );

    // No emission at all cannot define an effective height.
    let zero_column = gray_column(vec![1000.0], vec![1.0e-4], 0.3);
    assert!(effective_emission_height(&zero_column, &[temp(0.0)], temp(0.0), sigma()).is_err());
}

#[test]
fn transparent_atmosphere_has_effective_temperature() {
    let column = gray_column(vec![1000.0, 2000.0], vec![0.0, 0.0], 0.30);
    let forcing = SolarForcing {
        incoming_flux: flux(1361.0 / 4.0),
        solar_zenith_cosine: dim(1.0),
        shortwave_scheme: TwoStreamScheme::Eddington,
    };
    let sw = column
        .shortwave_fluxes(
            forcing.incoming_flux,
            forcing.solar_zenith_cosine,
            forcing.shortwave_scheme,
        )
        .unwrap();
    let absorbed = sw.surface_absorption;
    let te = effective_temperature(absorbed, sigma()).unwrap();
    // No longwave absorber: the atmosphere is irrelevant to the surface
    // balance and OLR = sigma T_s^4 at T_s = T_e.
    let lw = column
        .longwave_fluxes(&[temp(180.0), temp(220.0)], te, sigma())
        .unwrap();
    assert!(
        (lw.olr().value() - absorbed.value()).abs() < 1.0e-10 * absorbed.value(),
        "OLR {} vs absorbed {}",
        lw.olr().value(),
        absorbed.value()
    );
    let net = forcing.incoming_flux.value() - sw.reflected.value() - lw.olr().value();
    assert!(net.abs() < 1.0e-10 * forcing.incoming_flux.value());
    assert!(lw.downward.iter().all(|f| f.value() == 0.0));
    // Matches the global-mean formula S(1-A)/4 = sigma T_e^4.
    let direct = planetary_effective_temperature(flux(1361.0), dim(0.30), sigma()).unwrap();
    assert!((te.value() - direct.value()).abs() < 1.0e-12);
}

#[test]
fn logarithmic_radiative_forcing_matches_card_formula() {
    let doubled = logarithmic_radiative_forcing(dim(2.0), flux(5.35))
        .unwrap()
        .value();
    let expected = 3.708_337_415_995_707;
    assert!((doubled - expected).abs() < 1.0e-12, "forcing {doubled}");
    let unchanged = logarithmic_radiative_forcing(dim(1.0), flux(5.35))
        .unwrap()
        .value();
    assert!(unchanged.abs() < 1.0e-15);
    assert!(logarithmic_radiative_forcing(dim(0.0), flux(5.35)).is_err());
    assert!(logarithmic_radiative_forcing(dim(2.0), flux(0.0)).is_err());
    assert!(logarithmic_radiative_forcing(dim(-1.0), flux(5.35)).is_err());
}
