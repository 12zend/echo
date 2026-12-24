//! Model tests of T-0359 (local winds, waves, turbulence, moisture, urban heat).

use std::f64::consts::PI;

use echo_atmos::local_winds::dew;
use echo_atmos::local_winds::dust_devil::{self, RankineVortex};
use echo_atmos::local_winds::fog;
use echo_atmos::local_winds::inversion::{self, Layer};
use echo_atmos::local_winds::mountain_wave::{self, MountainWaveSettings};
use echo_atmos::local_winds::sea_breeze::{self, SeaBreezeSettings};
use echo_atmos::local_winds::slope_wind::{self, SlopeWindSettings};
use echo_atmos::local_winds::terrain_wind;
use echo_atmos::local_winds::turbulence::{self, GustSettings};
use echo_atmos::local_winds::urban_heat::{self, SurfaceSettings, UrbanHeatSettings};
use echo_atmos::local_winds::{
    Circulation, HeatFlux, HeatTransferCoefficient, LapseRate, SurfaceHeatCapacity,
};
use echo_atmos::moist::thermo::SpecificHeat;
use echo_core::units::{
    Acceleration, Dimensionless, Frequency, Length, Temperature, Time, Velocity,
};

const G: f64 = 9.80665;

#[test]
fn log_law_matches_the_card_example_and_bounds() {
    let u = terrain_wind::log_wind_speed(
        Velocity::new(0.3),
        Length::new(0.1),
        Length::new(10.0),
        Dimensionless::new(0.4),
    )
    .unwrap();
    assert!((u.value() - 3.453_877_639_491_069).abs() < 1e-12);
    let below = terrain_wind::log_wind_speed(
        Velocity::new(0.3),
        Length::new(0.1),
        Length::new(0.05),
        Dimensionless::new(0.4),
    )
    .unwrap();
    assert_eq!(below.value(), 0.0);
    let shear = terrain_wind::log_wind_shear(
        Velocity::new(0.3),
        Length::new(10.0),
        Dimensionless::new(0.4),
    )
    .unwrap();
    assert!((shear.value() - 0.3 / 4.0).abs() < 1e-15);
    assert!(
        terrain_wind::log_wind_speed(
            Velocity::new(0.3),
            Length::new(0.0),
            Length::new(10.0),
            Dimensionless::new(0.4)
        )
        .is_err()
    );
}

fn sea_settings() -> SeaBreezeSettings {
    SeaBreezeSettings {
        land_heat_capacity: SurfaceHeatCapacity::new(1.0e6),
        sea_heat_capacity: SurfaceHeatCapacity::new(2.095e8),
        relaxation: HeatTransferCoefficient::new(20.0),
        solar_flux_amplitude: HeatFlux::new(300.0),
        gravity: Acceleration::new(G),
        air_temperature: Temperature::new(290.0),
        coriolis: Frequency::new(1.0e-4),
        drag_rate: Frequency::new(2.0e-4),
        period: Time::new(86400.0),
        time_step: Time::new(600.0),
    }
}

#[test]
fn sea_breeze_zero_equal_capacities_and_mirror_symmetry() {
    let s = sea_settings();
    let equal = SeaBreezeSettings {
        sea_heat_capacity: s.land_heat_capacity,
        ..s
    };
    let z = sea_breeze::sea_breeze(&equal, 3).unwrap();
    assert!(
        z.iter()
            .all(|p| p.wind_onshore.value() == 0.0 && p.wind_alongshore.value() == 0.0)
    );

    let mirror = SeaBreezeSettings {
        land_heat_capacity: s.sea_heat_capacity,
        sea_heat_capacity: s.land_heat_capacity,
        coriolis: Frequency::new(-s.coriolis.value()),
        ..s
    };
    let a = sea_breeze::sea_breeze(&s, 5).unwrap();
    let b = sea_breeze::sea_breeze(&mirror, 5).unwrap();
    for (pa, pb) in a.iter().zip(b.iter()) {
        assert!((pa.wind_onshore.value() + pb.wind_onshore.value()).abs() < 1e-12);
        assert!((pa.wind_alongshore.value() - pb.wind_alongshore.value()).abs() < 1e-12);
    }
}

fn slope_settings() -> SlopeWindSettings {
    SlopeWindSettings {
        slope_angle: Dimensionless::new(0.2),
        aspect: Dimensionless::new(0.0),
        solar_flux: HeatFlux::new(800.0),
        longwave_cooling: HeatFlux::new(80.0),
        heat_capacity: SurfaceHeatCapacity::new(3.0e5),
        relaxation: HeatTransferCoefficient::new(20.0),
        drag_rate: Frequency::new(0.005),
        air_temperature: Temperature::new(290.0),
        gravity: Acceleration::new(G),
        period: Time::new(86400.0),
        time_step: Time::new(300.0),
        latitude: Dimensionless::new(PI / 4.0),
    }
}

#[test]
fn slope_wind_reverses_and_vanishes_on_flat_ground() {
    let s = slope_settings();
    let samples = slope_wind::slope_wind(&s, 10).unwrap();
    let max = samples
        .iter()
        .map(|p| p.wind.value())
        .fold(f64::NEG_INFINITY, f64::max);
    let min = samples
        .iter()
        .map(|p| p.wind.value())
        .fold(f64::INFINITY, f64::min);
    assert!(max > 0.0 && min < 0.0, "max={max}, min={min}");
    let flat = SlopeWindSettings {
        slope_angle: Dimensionless::new(0.0),
        ..s
    };
    let flat_samples = slope_wind::slope_wind(&flat, 3).unwrap();
    assert!(flat_samples.iter().all(|p| p.wind.value() == 0.0));
    let north = SlopeWindSettings {
        aspect: Dimensionless::new(PI),
        ..s
    };
    let south_peak = samples
        .iter()
        .map(|p| p.wind.value())
        .fold(f64::NEG_INFINITY, f64::max);
    let north_samples = slope_wind::slope_wind(&north, 10).unwrap();
    let north_peak = north_samples
        .iter()
        .map(|p| p.wind.value())
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(south_peak > north_peak);
    assert!(
        slope_wind::slope_wind(
            &SlopeWindSettings {
                slope_angle: Dimensionless::new(PI / 2.0),
                ..s
            },
            1
        )
        .is_err()
    );
}

#[test]
fn richardson_number_matches_card_example_and_rejects_zero_shear() {
    let ri = turbulence::richardson_number(
        Acceleration::new(9.81),
        Temperature::new(290.0),
        LapseRate::new(0.01),
        Frequency::new(0.04),
    )
    .unwrap();
    let expected = (9.81 * 0.01 / 290.0) / (0.04 * 0.04);
    assert!((ri.value() - expected).abs() < 1e-12);
    assert!((ri.value() - 0.211_422_413_793_103_4).abs() < 1e-9);
    assert!(
        turbulence::richardson_number(
            Acceleration::new(9.81),
            Temperature::new(290.0),
            LapseRate::new(0.01),
            Frequency::new(0.0)
        )
        .is_err()
    );
}

#[test]
fn kolmogorov_and_kaimal_spectra_have_the_documented_shape() {
    let e1 = turbulence::kolmogorov_spectrum(1.0, 0.001, Dimensionless::new(1.5)).unwrap();
    let e10 = turbulence::kolmogorov_spectrum(10.0, 0.001, Dimensionless::new(1.5)).unwrap();
    let slope = (e10 / e1).ln() / 10.0_f64.ln();
    assert!((slope + 5.0 / 3.0).abs() < 1e-12);
    let peak_f = 1.0 / 22.0;
    let v_peak = turbulence::kaimal_dimensionless(peak_f).unwrap();
    assert!(v_peak > turbulence::kaimal_dimensionless(peak_f * 0.9).unwrap());
    assert!(v_peak > turbulence::kaimal_dimensionless(peak_f * 1.1).unwrap());
    let s = turbulence::kaimal_spectrum(
        Frequency::new(0.01),
        Velocity::new(0.3),
        Length::new(10.0),
        Velocity::new(5.0),
    )
    .unwrap();
    let denom: f64 = 1.0 + 33.0 * 0.01 * 2.0;
    let expected = 0.3_f64 * 0.3 * 105.0 * 2.0 / denom.powf(5.0_f64 / 3.0);
    assert!((s - expected).abs() < 1e-12);
}

#[test]
fn gust_synthesis_is_deterministic_and_direction_invariant() {
    let g = GustSettings {
        mean_wind: Velocity::new(5.0),
        friction_velocity: Velocity::new(0.3),
        height: Length::new(10.0),
        sample_rate: Frequency::new(1.0),
        samples: 512,
        band_low: Frequency::new(0.002),
        band_high: Frequency::new(0.4),
        modes: 64,
        seed: 7,
        direction: Dimensionless::new(0.3),
    };
    let a = turbulence::synthesize_gusts(&g).unwrap();
    let b = turbulence::synthesize_gusts(&g).unwrap();
    assert_eq!(a, b);
    let rotated = GustSettings {
        direction: Dimensionless::new(0.3 + PI / 2.0),
        ..g
    };
    let c = turbulence::synthesize_gusts(&rotated).unwrap();
    for j in 0..a.time.len() {
        let ma = (a.wind_east[j].value().powi(2) + a.wind_north[j].value().powi(2)).sqrt();
        let mc = (c.wind_east[j].value().powi(2) + c.wind_north[j].value().powi(2)).sqrt();
        assert!((ma - mc).abs() < 1e-12);
    }
}

#[test]
fn hydrostatic_pressure_matches_the_analytic_layer_formulas() {
    let rd = 287.05;
    let p0 = 101325.0;
    let t0 = 288.15;
    let iso = inversion::hydrostatic_layer_pressure(
        echo_core::units::Pressure::new(p0),
        Temperature::new(t0),
        LapseRate::new(0.0),
        Length::new(1000.0),
        Acceleration::new(G),
        SpecificHeat::new(rd),
    )
    .unwrap();
    let expected_iso = p0 * (-G * 1000.0 / (rd * t0)).exp();
    assert!((iso.value() - expected_iso).abs() / expected_iso < 1e-12);

    let a = 0.01;
    let inv = inversion::hydrostatic_layer_pressure(
        echo_core::units::Pressure::new(p0),
        Temperature::new(t0),
        LapseRate::new(a),
        Length::new(1000.0),
        Acceleration::new(G),
        SpecificHeat::new(rd),
    )
    .unwrap();
    let expected_inv = p0 * ((t0 + a * 1000.0) / t0).powf(-G / (rd * a));
    assert!((inv.value() - expected_inv).abs() / expected_inv < 1e-12);

    let profile = inversion::hydrostatic_profile(
        Temperature::new(t0),
        echo_core::units::Pressure::new(p0),
        &[
            Layer {
                thickness: Length::new(100.0),
                lapse: LapseRate::new(0.03),
            },
            Layer {
                thickness: Length::new(900.0),
                lapse: LapseRate::new(-0.0065),
            },
        ],
        Acceleration::new(G),
        SpecificHeat::new(rd),
    )
    .unwrap();
    assert_eq!(profile.len(), 3);
    assert!(profile[1].temperature.value() > t0);
    assert!(profile[1].pressure.value() < p0);
}

#[test]
fn fog_visibility_extinction_and_kohler_checks() {
    let beta = echo_core::units::InverseLength::new((0.02_f64).ln().abs() / 50.0);
    let v = fog::koschmieder_visibility(beta, Dimensionless::new(0.02)).unwrap();
    assert!((v.value() - 50.0).abs() < 1e-12);

    let lwc = echo_atmos::local_winds::LiquidWaterContent::new(1.0e-4);
    let b =
        fog::extinction_from_lwc(lwc, Length::new(1.0e-5), 997.0, Dimensionless::new(2.0)).unwrap();
    let n = 1.0e-4 / (997.0 * 4.0 / 3.0 * PI * 1.0e-15);
    assert!((b.value() - n * PI * 1.0e-10 * 2.0).abs() / b.value() < 1e-12);

    let a = fog::kohler_a(Temperature::new(293.15)).unwrap();
    assert!((a.value() - 1.07e-9).abs() / 1.07e-9 < 5e-3);
    let crit = fog::kohler_critical(a, 1.0e-21).unwrap().unwrap();
    let rc = (3.0e-21 / a.value()).sqrt();
    assert!((crit.radius.value() - rc).abs() / rc < 1e-12);
    let ln_s = fog::kohler_log_saturation(crit.radius, a, 1.0e-21).unwrap();
    assert!((ln_s - crit.log_saturation).abs() < 1e-12);
    assert!(fog::kohler_critical(a, 0.0).unwrap().is_none());
    assert!(fog::kohler_log_saturation(Length::new(0.0), a, 1.0e-21).is_err());
}

#[test]
fn dew_point_matches_the_card_and_cooling_forms_dew() {
    let td = dew::dew_point_magnus(Temperature::new(293.15), Dimensionless::new(0.5)).unwrap();
    assert!((td.value() - (273.15 + 9.3)).abs() < 0.1);
    assert!(dew::dew_point_magnus(Temperature::new(293.15), Dimensionless::new(0.0)).is_err());
    assert!(dew::dew_point_magnus(Temperature::new(293.15), Dimensionless::new(1.5)).is_err());

    let settings = dew::DewSettings {
        surface_heat_capacity: SurfaceHeatCapacity::new(2.0e5),
        emissivity: Dimensionless::new(0.95),
        heat_transfer: HeatTransferCoefficient::new(10.0),
        air_temperature: Temperature::new(293.15),
        sky_temperature: Temperature::new(270.0),
        relative_humidity: Dimensionless::new(0.7),
        initial_surface_temperature: Temperature::new(293.15),
        duration: Time::new(8.0 * 3600.0),
        time_step: Time::new(60.0),
    };
    let samples = dew::simulate_dew(&settings).unwrap();
    let last = samples.last().unwrap();
    assert!(last.dew_mass.value() > 0.0);
    assert!(last.surface_temperature.value() >= last.dew_point.value() - 1e-12);
    let micro = dew::surface_cooling_flux(
        Temperature::new(293.15),
        Temperature::new(293.15),
        Temperature::new(270.0),
        Dimensionless::new(0.95),
        HeatTransferCoefficient::new(10.0),
    )
    .unwrap();
    assert!(micro.value() > 0.0);
}

#[test]
fn rankine_vortex_matches_the_card_example() {
    let v_r = 20.0;
    let r = 10.0;
    let gamma = 2.0 * PI * r * v_r;
    let vortex = RankineVortex {
        circulation: Circulation::new(gamma),
        core_radius: Length::new(r),
        density: echo_core::units::Density::new(1.2),
    };
    let center = vortex.pressure_deficit(Length::new(0.0)).unwrap();
    assert!((center.value() - 480.0).abs() < 1e-9);
    let edge = vortex.pressure_deficit(Length::new(r)).unwrap();
    assert!((edge.value() - 240.0).abs() < 1e-9);
    let outer = vortex.pressure_deficit(Length::new(2.0 * r)).unwrap();
    assert!((outer.value() - 60.0).abs() < 1e-9);
    let v2 = vortex.tangential_velocity(Length::new(2.0 * r)).unwrap();
    assert!((v2.value() - 10.0).abs() < 1e-12);
    let reversed = RankineVortex {
        circulation: Circulation::new(-gamma),
        ..vortex
    };
    let vr = reversed.tangential_velocity(Length::new(r)).unwrap();
    assert!((vr.value() + v_r).abs() < 1e-12);
    let c = dust_devil::dust_concentration(
        &vortex,
        Length::new(0.0),
        Length::new(0.0),
        1.0e-3,
        Length::new(100.0),
    )
    .unwrap();
    assert!((c - 1.0e-3).abs() < 1e-15);
    assert!(vortex.tangential_velocity(Length::new(-1.0)).is_err());
}

#[test]
fn mountain_wave_has_the_scorer_wavelength_and_lcl() {
    let wavelength =
        mountain_wave::vertical_wavelength(Velocity::new(10.0), Frequency::new(0.01)).unwrap();
    assert!((wavelength.value() - 2.0 * PI * 10.0 / 0.01).abs() < 1e-9);

    let g = 9.80665_f64;
    let cp = 1004.0_f64;
    let lcl = mountain_wave::lcl_height(
        Temperature::new(288.15),
        Temperature::new(283.15),
        LapseRate::new(g / cp),
        LapseRate::new(1.8e-3),
    )
    .unwrap();
    let expected = 5.0 / (g / cp - 1.8e-3);
    assert!((lcl.value() - expected).abs() < 1e-12);

    let settings = MountainWaveSettings {
        wind: Velocity::new(10.0),
        brunt_vaisala: Frequency::new(0.01),
        height: Length::new(400.0),
        half_width: Length::new(2000.0),
        domain_length: Length::new(32000.0),
        nx: 64,
    };
    let field = mountain_wave::mountain_wave(&settings, Length::new(9000.0), 33).unwrap();
    let ix0 = 32;
    let crest = field.eta_at(ix0, 0);
    assert!(crest > 300.0);
    let cloud = mountain_wave::lenticular_cloud(&field, Length::new(200.0)).unwrap();
    assert!(cloud.cloud.iter().any(|v| *v > 0.0));
    assert!(
        mountain_wave::lcl_height(
            Temperature::new(280.0),
            Temperature::new(285.0),
            LapseRate::new(0.01),
            LapseRate::new(0.002)
        )
        .is_err()
    );
}

#[test]
fn urban_budget_closes_and_single_layer_matches_exponential() {
    let urban = SurfaceSettings {
        albedo: Dimensionless::new(0.15),
        sky_view_factor: urban_heat::street_canyon_sky_view_factor(
            Length::new(20.0),
            Length::new(20.0),
        )
        .unwrap(),
        evaporative_fraction: Dimensionless::new(0.1),
        storage_capacity: SurfaceHeatCapacity::new(5.0e5),
        anthropogenic_heat: HeatFlux::new(20.0),
        emissivity: Dimensionless::new(0.9),
        heat_transfer: HeatTransferCoefficient::new(15.0),
    };
    let rural = SurfaceSettings {
        albedo: Dimensionless::new(0.25),
        sky_view_factor: Dimensionless::new(1.0),
        evaporative_fraction: Dimensionless::new(0.5),
        storage_capacity: SurfaceHeatCapacity::new(3.0e5),
        anthropogenic_heat: HeatFlux::new(0.0),
        emissivity: Dimensionless::new(0.95),
        heat_transfer: HeatTransferCoefficient::new(15.0),
    };
    let settings = UrbanHeatSettings {
        solar_flux: HeatFlux::new(600.0),
        air_temperature: Temperature::new(290.0),
        sky_temperature: Temperature::new(265.0),
        period: Time::new(86400.0),
        time_step: Time::new(300.0),
        urban,
        rural,
    };
    let samples = urban_heat::simulate_urban_heat(&settings, 10).unwrap();
    let max = samples
        .iter()
        .map(|s| s.urban_temperature.value() - s.rural_temperature.value())
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(max > 0.0);

    let flux = urban_heat::canopy_fluxes(
        &urban,
        HeatFlux::new(600.0),
        Temperature::new(290.0),
        Temperature::new(265.0),
        1.0,
        Temperature::new(295.0),
    )
    .unwrap();
    let closure = flux.net_radiation.value() + flux.anthropogenic.value()
        - flux.sensible.value()
        - flux.latent.value()
        - flux.storage.value();
    assert!(closure.abs() < 1e-12);

    let response = urban_heat::single_layer_response(
        Temperature::new(290.0),
        HeatFlux::new(100.0),
        SurfaceHeatCapacity::new(5.0e5),
        HeatTransferCoefficient::new(10.0),
        Temperature::new(290.0),
        Time::new(30.0),
        100,
    )
    .unwrap();
    let last = response.last().unwrap();
    let expected_rise = 10.0 * (1.0 - (-10.0_f64 * 3000.0 / 5.0e5).exp());
    assert!((last.temperature.value() - 290.0 - expected_rise).abs() < 1e-9);
    let svf =
        urban_heat::street_canyon_sky_view_factor(Length::new(20.0), Length::new(20.0)).unwrap();
    assert!((svf.value() - 1.0 / 2.0_f64.sqrt()).abs() < 1e-12);
}
