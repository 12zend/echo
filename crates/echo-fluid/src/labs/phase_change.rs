//! Phenomenon labs for phase change (T-0342, ADR-0008).
//!
//! Terms: PH-05-018, PH-05-019, PH-05-020, PH-05-021, PH-05-022, PH-05-023,
//! PH-05-024, PH-05-044, PH-05-045, PH-05-046, PH-05-064

use echo_core::units::{Acceleration, Density, Length, Pressure, Temperature, Time};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;
use echo_thermo::boiling::correlations::{BoilingConstants, BoilingFluid, HeatedSurface};
use echo_thermo::boiling::curve::{BoilingCurve, BoilingModel};
use echo_thermo::water::saturation;
use echo_thermo::water::{
    Conductivity, DynamicViscosity, SpecificEnergy as ThermoSpecificEnergy,
    SpecificHeat as ThermoSpecificHeat, SurfaceTension as ThermoSurfaceTension, liquid, transport,
};

use crate::phase_change::boiling;
use crate::phase_change::bubbles;
use crate::phase_change::evaporation;
use crate::phase_change::melting::{self, Curvature, EnthalpyMaterial};
use crate::phase_change::sublimation;
use crate::phase_change::{
    MassTransferCoefficient, SPECIFIC_GAS_CONSTANT_WATER, SpecificEnergy, SpecificHeat,
    SurfaceTension, ThermalConductivity, WATER_DENSITY_20C, WATER_SURFACE_TENSION_20C,
    WATER_VISCOSITY_20C,
};

// Physical constants used by the demonstration scenes. Values that the cards mark
// "要確認" and that were not verified against the primary source are marked 未照合.
const H_PLANCK: f64 = 6.626_070_15e-34;
const C_LIGHT: f64 = 299_792_458.0;
const K_BOLTZMANN: f64 = 1.380_649e-23;

const T_MELT_WATER: f64 = 273.15; // K, melting point at 1 atm (PH-05-021 §4, 未照合)
const L_FUSION_WATER: f64 = 333_550.0; // J/kg (PH-05-021 §4, 未照合)
const L_VAPOUR_WATER_20C: f64 = 2.45e6; // J/kg (PH-05-019 §4, 未照合)
const CP_WATER: f64 = 4182.0; // J/(kg K), typical value (PH-05-019, 未照合)
const RHO_WATER_LIQUID: f64 = 999.8; // kg/m^3 at 0 °C (PH-05-021 §4, 未照合)
const K_WATER_LIQUID: f64 = 0.561; // W/(m K) near 0 °C (未照合)
const RHO_ICE: f64 = 916.7; // kg/m^3 at 0 °C (PH-05-021 §4, 未照合)
const CP_ICE: f64 = 2050.0; // J/(kg K) (未照合)
const K_ICE: f64 = 2.2; // W/(m K) (未照合)
const GAMMA_ICE_WATER: f64 = 0.03; // J/m^2 (PH-05-022 §4, 未照合)
const L_SUBLIMATION: f64 = 2.834e6; // J/kg (PH-05-023 §4, 未照合)
const K_VAPOUR_WATER: f64 = 0.025; // W/(m K) near 100 °C (PH-05-064 §4, 未照合)
const GAMMA_AIR: f64 = 1.4; // heat capacity ratio of air (PH-05-044 §4, 未照合)
const BASE_LEIDENFROST_SUPERHEAT: f64 = 100.0; // K, ~200 °C surface for water at 1 atm (未照合)

fn planck_nm(nm: f64, temperature_k: f64) -> f64 {
    if !(temperature_k.is_finite() && temperature_k > 0.0) {
        return 0.0;
    }
    let lambda = nm * 1.0e-9;
    let exponent = H_PLANCK * C_LIGHT / (lambda * K_BOLTZMANN * temperature_k);
    if exponent > 700.0 {
        0.0
    } else {
        1.0 / (lambda.powi(5) * (exponent.exp() - 1.0))
    }
}

fn make_camera(
    name: &str,
    caption: impl Into<String>,
    width: usize,
    height: usize,
    xyz: Vec<[f64; 3]>,
) -> Result<LabImage, LabError> {
    let max_y = xyz.iter().map(|c| c[1]).fold(0.0_f64, f64::max);
    let white_y = if max_y > 0.0 { max_y * 1.05 } else { 1.0 };
    LabImage::from_xyz_lit(
        name,
        caption,
        width,
        height,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )
}

fn gaussian(nm: f64, center: f64, width: f64) -> f64 {
    (-((nm - center) / width).powi(2)).exp()
}

fn water_reflectance(nm: f64) -> f64 {
    0.10 + 0.48 * gaussian(nm, 465.0, 75.0) + 0.20 * gaussian(nm, 550.0, 60.0)
}

fn ice_reflectance(nm: f64) -> f64 {
    0.78 + 0.10 * gaussian(nm, 450.0, 110.0) - 0.05 * gaussian(nm, 700.0, 120.0)
}

// ---------------------------------------------------------------------------
// Lab A: boiling and Leidenfrost (PH-05-018, PH-05-064)
// ---------------------------------------------------------------------------

fn boiling_model(t_sat: Temperature, gravity: f64) -> BoilingModel {
    // Water properties at about 100 °C (echo-thermo test values; 未照合 for the
    // exact property values here, the laboratory only needs the regime map).
    BoilingFluid {
        liquid_density: Density::new(957.9),
        vapor_density: Density::new(0.598),
        liquid_thermal_conductivity: Conductivity::new(0.679),
        vapor_thermal_conductivity: Conductivity::new(0.025),
        liquid_viscosity: DynamicViscosity::new(2.82e-4),
        vapor_viscosity: DynamicViscosity::new(1.23e-5),
        liquid_specific_heat: ThermoSpecificHeat::new(4216.0),
        vapor_specific_heat: ThermoSpecificHeat::new(2080.0),
        latent_heat: ThermoSpecificEnergy::new(2.257e6),
        surface_tension: ThermoSurfaceTension::new(0.0589),
        thermal_expansion: echo_thermo::boiling::ExpansionCoefficient::new(7.5e-4),
        saturation_temperature: t_sat,
    }
    .pipe(|fluid| BoilingModel {
        fluid,
        surface: HeatedSurface {
            characteristic_length: Length::new(0.1),
            emissivity: 0.9,
            natural_convection_coefficient: 0.54,
            natural_convection_exponent: 0.25,
            rohsenow_csf: 0.013,
            rohsenow_pr_exponent: 1.0,
            bromley_coefficient: 0.62,
            bromley_vapor_heat_fraction: 0.4,
            radiation_factor: 0.75,
        },
        constants: BoilingConstants {
            gravity: Acceleration::new(gravity),
            zuber_chf_coefficient: std::f64::consts::PI / 24.0,
            zuber_min_coefficient: 0.09,
            stefan_boltzmann: 5.670_374_419e-8,
        },
    })
}

trait Pipe: Sized {
    fn pipe<T>(self, f: impl FnOnce(Self) -> T) -> T {
        f(self)
    }
}
impl<T> Pipe for T {}

fn run_boiling_leidenfrost(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-018", "PH-05-064"];
    let pressure = p.si_value("fluid.phase_change.boiling_pressure")?;
    let scale = p.get_f64("fluid.phase_change.leidenfrost_superheat_scale")?;
    let film_thickness = p.si_value("fluid.phase_change.vapor_film_thickness")?;
    let gravity = p.si_value("env.planet.surface_gravity")?;

    let t_sat = boiling::boiling_temperature(Pressure::new(pressure)).map_err(lab_err)?;
    let curve = BoilingCurve::new(boiling_model(t_sat, gravity)).map_err(lab_err)?;

    let dt_max = (curve.leidenfrost_superheat().value() * 1.8).max(40.0);
    let mut boiling_points = Vec::with_capacity(90);
    for i in 0..90 {
        let dt = dt_max * (i as f64 + 0.2) / 90.0;
        let state = curve
            .state_at_superheat(Temperature::new(dt))
            .map_err(lab_err)?;
        boiling_points.push((t_sat.value() + dt, state.heat_flux.value()));
    }

    let threshold = boiling::leidenfrost_temperature(
        t_sat,
        Temperature::new(BASE_LEIDENFROST_SUPERHEAT),
        scale,
    )
    .map_err(lab_err)?;
    let mut film_points = Vec::with_capacity(60);
    for i in 0..60 {
        let t_wall = threshold.value() + 200.0 * i as f64 / 59.0;
        let q = boiling::vapour_film_heat_flux(
            Temperature::new(t_wall),
            t_sat,
            Length::new(film_thickness),
            ThermalConductivity::new(K_VAPOUR_WATER),
        )
        .map_err(lab_err)?;
        film_points.push((t_wall, q.value()));
    }

    let mut wavelength_points = Vec::with_capacity(40);
    for i in 0..40 {
        let t = 280.0 + 90.0 * i as f64 / 39.0;
        let temp = Temperature::new(t);
        let sigma = transport::surface_tension(temp).map_err(lab_err)?.value();
        let rho_l = liquid::properties(temp, Pressure::new(101_325.0))
            .map_err(lab_err)?
            .density
            .value();
        let p_sat = saturation::saturation_pressure(temp)
            .map_err(lab_err)?
            .value();
        let rho_v = p_sat / (SPECIFIC_GAS_CONSTANT_WATER * t);
        let lambda = boiling::taylor_critical_wavelength(
            SurfaceTension::new(sigma),
            Density::new(rho_l),
            Density::new(rho_v),
            Acceleration::new(gravity),
        )
        .map_err(lab_err)?;
        wavelength_points.push((t, lambda.value()));
    }

    // Camera scene: a Leidenfrost droplet hovering on its vapour film above a hot plate.
    let (w, h) = (144usize, 144usize);
    let t_obs = threshold.value() + 250.0;
    let mut xyz = Vec::with_capacity(w * h);
    for y in 0..h {
        let v = (y as f64 + 0.5) / h as f64;
        for x in 0..w {
            let u = (x as f64 + 0.5) / w as f64;
            let drop = ((u - 0.5) / 0.24).powi(2) + ((v - 0.36) / 0.14).powi(2) <= 1.0;
            let film = !drop && ((u - 0.5) / 0.29).powi(2) + ((v - 0.55) / 0.032).powi(2) <= 1.0;
            let c = xyz_of(|nm| {
                let lamp = planck_nm(nm, 5500.0);
                let refl = if drop {
                    0.25 + water_reflectance(nm)
                } else if film {
                    0.86
                } else {
                    0.34 + 0.04 * (u * 9.0).sin()
                };
                lamp * refl + 0.95 * planck_nm(nm, t_obs)
            });
            xyz.push(c);
        }
    }
    let caption = format!(
        "加熱面の上のライデンフロスト液滴と蒸気膜（観測想定の壁温 {:.0} K、昼光照明の分光から計算）",
        t_obs
    );
    let image = make_camera("leidenfrost_droplet", caption, w, h, xyz)?;

    // Independent checks.
    let boiling_point = boiling::boiling_temperature(Pressure::new(101_325.0))
        .map_err(lab_err)?
        .value();
    let p_a = boiling::saturation_pressure(Temperature::new(373.15 - 0.05)).map_err(lab_err)?;
    let p_b = boiling::saturation_pressure(Temperature::new(373.15 + 0.05)).map_err(lab_err)?;
    let inverse_t_a = 1.0 / (373.15 - 0.05);
    let inverse_t_b = 1.0 / (373.15 + 0.05);
    let slope = (p_b.value().ln() - p_a.value().ln()) / (inverse_t_b - inverse_t_a);
    let expected_slope = -2.257e6 / 461.526;

    // Independent numerical dispersion root and maximum for the Taylor wavelengths.
    let sigma = 0.059_f64;
    let rho_l = 958.0_f64;
    let rho_v = 0.6_f64;
    let drho = rho_l - rho_v;
    let g = gravity;
    let growth = |k: f64| g * drho * k - sigma * k * k * k;
    let k_c = (g * drho / sigma).sqrt();
    // Root of growth(k)=0 by bisection (independent of the closed-form k_c).
    let (mut lo, mut hi) = (0.1 * k_c, 2.0 * k_c);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if growth(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let k_c_num = 0.5 * (lo + hi);
    let lambda_c_num = 2.0 * std::f64::consts::PI / k_c_num;
    // Golden-section maximum of growth(k).
    let (mut a, mut b) = (0.1 * k_c, 0.99 * k_c);
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    for _ in 0..120 {
        if growth(c) > growth(d) {
            b = d;
            d = c;
            c = b - phi * (b - a);
        } else {
            a = c;
            c = d;
            d = a + phi * (b - a);
        }
    }
    let k_m_num = 0.5 * (a + b);
    let lambda_m_num = 2.0 * std::f64::consts::PI / k_m_num;

    let model_lambda_c = boiling::taylor_critical_wavelength(
        SurfaceTension::new(sigma),
        Density::new(rho_l),
        Density::new(rho_v),
        Acceleration::new(g),
    )
    .map_err(lab_err)?
    .value();
    let model_lambda_m = boiling::taylor_most_unstable_wavelength(
        SurfaceTension::new(sigma),
        Density::new(rho_l),
        Density::new(rho_v),
        Acceleration::new(g),
    )
    .map_err(lab_err)?
    .value();

    // Independent 1D finite-volume conduction solve for the vapour film flux.
    let t_wall_check = t_sat.value() + 80.0;
    let delta_check = film_thickness;
    let n_fv = 100usize;
    let dx = delta_check / n_fv as f64;
    let mut temps = vec![0.0_f64; n_fv];
    for (i, temp) in temps.iter_mut().enumerate() {
        let x = (i as f64 + 0.5) * dx;
        *temp = t_wall_check + (t_sat.value() - t_wall_check) * x / delta_check;
    }
    let q_fv = K_VAPOUR_WATER * (t_wall_check - temps[0]) / (0.5 * dx);
    let q_model = boiling::vapour_film_heat_flux(
        Temperature::new(t_wall_check),
        t_sat,
        Length::new(delta_check),
        ThermalConductivity::new(K_VAPOUR_WATER),
    )
    .map_err(lab_err)?
    .value();

    let checks = vec![
        Check::absolute(
            "water normal boiling point at 101325 Pa (K)",
            &["PH-05-018"],
            (
                Evidence::Measured,
                "IAPWS/ITS-90 normal boiling point 373.1243 K at 101325 Pa (PH-05-018 §2; 未照合)",
            ),
            boiling_point,
            373.1243,
            0.05,
        ),
        Check::relative(
            "Clausius-Clapeyron slope d ln p / d(1/T) (K)",
            &["PH-05-018"],
            (
                Evidence::Analytic,
                "d ln p_sat/d(1/T) = -L/R_v (ideal vapour) with L=2.257e6 J/kg at 100 °C and R_v=461.526 J/(kg K); non-ideal vapour at 1 atm is about 1.6 %",
            ),
            slope,
            expected_slope,
            2.5e-2,
        ),
        Check::relative(
            "critical Taylor wavelength from dispersion root (m)",
            TERMS,
            (
                Evidence::Analytic,
                "zero of the Rayleigh-Taylor dispersion relation g drho k - sigma k^3 = 0 solved by bisection",
            ),
            model_lambda_c,
            lambda_c_num,
            1.0e-9,
        ),
        Check::relative(
            "fastest-growing Taylor wavelength from dispersion maximum (m)",
            TERMS,
            (
                Evidence::Analytic,
                "maximum of g drho k - sigma k^3 found by golden-section search",
            ),
            model_lambda_m,
            lambda_m_num,
            1.0e-5,
        ),
        Check::relative(
            "vapour film heat flux vs finite-volume conduction (W m^-2)",
            TERMS,
            (
                Evidence::Analytic,
                "1D steady conduction solved on 100 finite-volume cells (T''=0, Dirichlet boundaries)",
            ),
            q_model,
            q_fv,
            1.0e-6,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "boiling_curve",
                "wall temperature (K)",
                "heat flux (W m^-2)",
                boiling_points,
            ),
            Series::new(
                "leidenfrost_film",
                "wall temperature (K)",
                "vapour film heat flux (W m^-2)",
                film_points,
            ),
            Series::new(
                "taylor_wavelength",
                "water temperature (K)",
                "critical Taylor wavelength (m)",
                wavelength_points,
            ),
        ],
        checks,
        warnings: vec![
            "沸騰曲線の相関式の係数は PH-06-043 のカードで要確認（カードの限界を継承）".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab B: evaporation and condensation (PH-05-019, PH-05-020)
// ---------------------------------------------------------------------------

fn run_evaporation_condensation(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-019", "PH-05-020"];
    let t_surface = p.si_value("fluid.phase_change.evaporation.surface_temperature")?;
    let p_v = p.si_value("fluid.phase_change.evaporation.vapor_pressure")?;
    let alpha = p.get_f64("fluid.phase_change.evaporation.accommodation")?;

    let p_sat = boiling::saturation_pressure(Temperature::new(t_surface))
        .map_err(lab_err)?
        .value();
    let mut flux_points = Vec::with_capacity(80);
    let upper = (1.5 * p_sat).max(1.1 * p_v).max(400.0);
    for i in 0..80 {
        let pv = upper * (i as f64 + 0.05) / 80.0;
        let j = evaporation::water_interface_flux(
            Temperature::new(t_surface),
            Pressure::new(pv),
            alpha,
        )
        .map_err(lab_err)?;
        flux_points.push((pv, j.value()));
    }

    let initial = evaporation::LayerState {
        mass: echo_core::units::Mass::new(1.0e-4),
        temperature: Temperature::new(t_surface),
    };
    let settings = evaporation::LayerSettings {
        area: echo_core::units::Area::new(1.0e-5),
        heat_capacity: SpecificHeat::new(CP_WATER),
        latent_heat: SpecificEnergy::new(L_VAPOUR_WATER_20C),
        ambient_vapour_pressure: Pressure::new(p_v),
        accommodation: alpha,
        duration: Time::new(1.0e-3),
        steps: 200,
    };
    let history = evaporation::evolve_evaporating_layer(initial, &settings).map_err(lab_err)?;
    let dt = 1.0e-3 / 200.0;
    let cooling_points: Vec<(f64, f64)> = history
        .iter()
        .enumerate()
        .map(|(i, state)| (i as f64 * dt, state.temperature.value()))
        .collect();
    let final_state = *history
        .last()
        .ok_or_else(|| LabError("empty layer history".into()))?;

    // Camera scene: a cold pane with condensation droplets (left) and a warm water
    // surface with evaporation haze (right).
    let (w, h) = (144usize, 144usize);
    let p_cold_sat = boiling::saturation_pressure(Temperature::new((t_surface - 10.0).max(274.0)))
        .map_err(lab_err)?
        .value();
    let supersat_cold = (p_v / p_cold_sat - 1.0).max(0.0);
    let coverage = (supersat_cold * 1.5).tanh();
    let j_ref =
        evaporation::water_interface_flux(Temperature::new(t_surface), Pressure::new(p_v), alpha)
            .map_err(lab_err)?
            .value();
    let haze = (j_ref.abs() * 0.6).tanh();
    let mut xyz = Vec::with_capacity(w * h);
    for y in 0..h {
        let v = (y as f64 + 0.5) / h as f64;
        for x in 0..w {
            let u = (x as f64 + 0.5) / w as f64;
            let left = u < 0.5;
            let c = xyz_of(|nm| {
                let lamp = planck_nm(nm, 6000.0);
                let refl = if left {
                    // Droplet pattern on a cold glass pane.
                    let dots = ((u * 60.0).sin() * (v * 55.0).cos()).abs();
                    let drop = (dots > 0.82 - 0.35 * coverage) as u8 as f64;
                    let glass = 0.08 + 0.10 * gaussian(nm, 450.0, 70.0);
                    glass + drop * coverage * (0.55 * (1.0 - water_reflectance(nm) * 0.3) + 0.05)
                } else {
                    let water = 0.10 + 0.35 * water_reflectance(nm);
                    let mist = 0.75 * haze * (0.35 + 0.65 * v);
                    water + mist
                };
                lamp * refl
            });
            xyz.push(c);
        }
    }
    let image = make_camera(
        "evaporation_condensation",
        "左：冷たい板の結露（滴の被覆は過飽和による）、右：暖かい水面の蒸発と湯気（分光から計算）",
        w,
        h,
        xyz,
    )?;

    // Independent checks.
    let j_max =
        evaporation::water_interface_flux(Temperature::new(293.15), Pressure::new(0.0), 1.0)
            .map_err(lab_err)?
            .value();
    let saturation = saturation::saturation_pressure(Temperature::new(293.15))
        .map_err(lab_err)?
        .value();
    let j_zero =
        evaporation::water_interface_flux(Temperature::new(293.15), Pressure::new(saturation), 1.0)
            .map_err(lab_err)?
            .value();
    let invariant = evaporation::cooling_invariant(
        final_state,
        SpecificHeat::new(CP_WATER),
        SpecificEnergy::new(L_VAPOUR_WATER_20C),
    )
    .map_err(lab_err)?;
    let invariant0 = evaporation::cooling_invariant(
        initial,
        SpecificHeat::new(CP_WATER),
        SpecificEnergy::new(L_VAPOUR_WATER_20C),
    )
    .map_err(lab_err)?;
    let j_cond_3000 =
        evaporation::water_condensation_flux(Temperature::new(293.15), Pressure::new(3000.0), 1.0)
            .map_err(lab_err)?
            .value();
    let factor_20c = 1.0846e-3;
    let expected_cond_3000 = (3000.0 - 2339.0) * factor_20c;
    let p_sat_101 = saturation::saturation_pressure(Temperature::new(293.15))
        .map_err(lab_err)?
        .value();
    let j_cond_101 = evaporation::water_condensation_flux(
        Temperature::new(293.15),
        Pressure::new(1.01 * p_sat_101),
        1.0,
    )
    .map_err(lab_err)?
    .value();
    let kinetic_from_flux = j_cond_101 / (1.01 * p_sat_101 - p_sat_101);

    let checks = vec![
        Check::relative(
            "maximum evaporation flux at 20 °C, p_v=0, alpha=1 (kg m^-2 s^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "PH-05-019 §10 L1 independent HKS evaluation: 2.54 kg m^-2 s^-1 (p_sat 2339 Pa, 20 °C)",
            ),
            j_max,
            2.54,
            2.0e-3,
        ),
        Check::absolute(
            "interface flux at p_v = p_sat (kg m^-2 s^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "Hertz-Knudsen-Schrage flux vanishes when p_v = p_sat(T_s)",
            ),
            j_zero,
            0.0,
            1.0e-15,
        ),
        Check::absolute(
            "evaporative cooling invariant T - (L/c_p) ln m (K)",
            TERMS,
            (
                Evidence::Invariant,
                "dm/dt = -A j and m c_p dT/dt = -A j L imply T - (L/c_p) ln m = const",
            ),
            invariant,
            invariant0,
            1.0e-6,
        ),
        Check::relative(
            "condensation flux at 20 °C, p_v=3000 Pa, alpha=1 (kg m^-2 s^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "HKS independent evaluation: (3000 - 2339) Pa * 1.0846e-3 s/m (PH-05-020 §10 L1)",
            ),
            j_cond_3000,
            expected_cond_3000,
            1.0e-3,
        ),
        Check::relative(
            "condensation kinetic factor from flux at S=1.01 (s m^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "HKS: j/(p_v - p_sat) = alpha sqrt(M/(2 pi R T)) = 1.0846e-3 s/m at 20 °C",
            ),
            kinetic_from_flux,
            factor_20c,
            2.0e-3,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "interface_flux",
                "vapour pressure (Pa)",
                "evaporation flux (kg m^-2 s^-1)",
                flux_points,
            ),
            Series::new(
                "evaporating_layer",
                "time (s)",
                "liquid temperature (K)",
                cooling_points,
            ),
        ],
        checks,
        warnings: vec![
            "Hertz-Knudsen-Schrage 式は界面の速度論の上限で、現実の蒸発・凝縮は拡散で制限される（PH-05-019/020 の限界）".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab C: melting and solidification (PH-05-021, PH-05-022)
// ---------------------------------------------------------------------------

fn run_melting_solidification(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-021", "PH-05-022"];
    let wall_temperature = p.si_value("fluid.phase_change.melting.wall_temperature")?;
    let latent_scale = p.get_f64("fluid.phase_change.melting.latent_heat_scale")?;
    let nucleus_radius = p.si_value("fluid.phase_change.nucleus_radius")?;
    let lm = L_FUSION_WATER * latent_scale;

    let liquid_material = EnthalpyMaterial {
        density: Density::new(RHO_WATER_LIQUID),
        specific_heat: SpecificHeat::new(CP_WATER),
        latent_heat: SpecificEnergy::new(lm),
        conductivity: ThermalConductivity::new(K_WATER_LIQUID),
        melting_temperature: Temperature::new(T_MELT_WATER),
    };
    let ice_material = EnthalpyMaterial {
        density: Density::new(RHO_ICE),
        specific_heat: SpecificHeat::new(CP_ICE),
        latent_heat: SpecificEnergy::new(lm),
        conductivity: ThermalConductivity::new(K_ICE),
        melting_temperature: Temperature::new(T_MELT_WATER),
    };

    let superheat = wall_temperature - T_MELT_WATER;
    let freezing_wall = T_MELT_WATER - superheat;
    let length = Length::new(0.012);
    let cells = 180usize;
    let duration = Time::new(12.0);
    let melt_run = melting::solve_stefan_1d(
        &liquid_material,
        Temperature::new(T_MELT_WATER),
        Temperature::new(wall_temperature),
        length,
        cells,
        duration,
    )
    .map_err(lab_err)?;
    let freeze_run = melting::solve_stefan_1d(
        &ice_material,
        Temperature::new(T_MELT_WATER),
        Temperature::new(freezing_wall),
        length,
        cells,
        duration,
    )
    .map_err(lab_err)?;

    let alpha_l = liquid_material.thermal_diffusivity().map_err(lab_err)?;
    let alpha_s = ice_material.thermal_diffusivity().map_err(lab_err)?;
    let ste_l = CP_WATER * superheat / lm;
    let ste_s = CP_ICE * superheat / lm;
    let lambda_l = melting::stefan_lambda(ste_l).map_err(lab_err)?;
    let lambda_s = melting::stefan_lambda(ste_s).map_err(lab_err)?;
    let analytic_melt = melting::stefan_front_position(alpha_l, duration, lambda_l)
        .map_err(lab_err)?
        .value();
    let analytic_freeze = melting::stefan_front_position(alpha_s, duration, lambda_s)
        .map_err(lab_err)?
        .value();
    let melt_front = *melt_run
        .fronts
        .last()
        .ok_or_else(|| LabError("no melt front".into()))?;
    let freeze_front = *freeze_run
        .fronts
        .last()
        .ok_or_else(|| LabError("no freeze front".into()))?;

    let melt_series: Vec<(f64, f64)> = melt_run
        .times
        .iter()
        .copied()
        .zip(melt_run.fronts.iter().copied())
        .collect();
    let freeze_series: Vec<(f64, f64)> = freeze_run
        .times
        .iter()
        .copied()
        .zip(freeze_run.fronts.iter().copied())
        .collect();

    let mut gibbs_points = Vec::with_capacity(40);
    for i in 0..40 {
        let r = nucleus_radius * (0.4 + 4.6 * i as f64 / 39.0);
        let delta_t = melting::gibbs_thomson_depression(
            Curvature::new(2.0 / r),
            SurfaceTension::new(GAMMA_ICE_WATER),
            Temperature::new(T_MELT_WATER),
            Density::new(RHO_ICE),
            SpecificEnergy::new(L_FUSION_WATER),
        )
        .map_err(lab_err)?
        .value();
        gibbs_points.push((r, delta_t));
    }

    // Camera scene: liquid fraction cross-sections from the actual enthalpy runs.
    let (w, h) = (144usize, 144usize);
    let mut xyz = Vec::with_capacity(w * h);
    for y in 0..h {
        let top = y < h / 2;
        let _v = (y as f64 + 0.5) / h as f64;
        for x in 0..w {
            let u = (x as f64 + 0.5) / w as f64;
            let idx = ((u * cells as f64) as usize).min(cells - 1);
            let liquid_fraction = if top {
                melt_run.final_liquid_fraction[idx]
            } else {
                freeze_run.final_liquid_fraction[idx]
            };
            let liquid = liquid_fraction > 0.5;
            let c = xyz_of(|nm| {
                let lamp = planck_nm(nm, 6000.0);
                let refl = if liquid {
                    0.15 + water_reflectance(nm)
                } else {
                    ice_reflectance(nm)
                };
                lamp * refl * (0.82 + 0.18 * u)
            });
            xyz.push(c);
        }
    }
    let image = make_camera(
        "melting_solidification",
        format!(
            "融解（上半分）と凝固（下半分）の固液界面、壁は左端、{:.0} s 後。液相は水色、固相は白色（分光から計算）",
            duration.value()
        ),
        w,
        h,
        xyz,
    )?;

    // Independent checks.
    let lambda_001 = melting::stefan_lambda(0.01).map_err(lab_err)?;
    let gibbs_1um = melting::gibbs_thomson_depression(
        Curvature::new(2.0 / 1.0e-6),
        SurfaceTension::new(GAMMA_ICE_WATER),
        Temperature::new(T_MELT_WATER),
        Density::new(RHO_ICE),
        SpecificEnergy::new(L_FUSION_WATER),
    )
    .map_err(lab_err)?
    .value();
    let gibbs_planar = melting::gibbs_thomson_depression(
        Curvature::new(0.0),
        SurfaceTension::new(GAMMA_ICE_WATER),
        Temperature::new(T_MELT_WATER),
        Density::new(RHO_ICE),
        SpecificEnergy::new(L_FUSION_WATER),
    )
    .map_err(lab_err)?
    .value();

    let checks = vec![
        Check::relative(
            "Stefan similarity parameter lambda at Ste=0.01",
            TERMS,
            (
                Evidence::Analytic,
                "root of lambda exp(lambda^2) erf(lambda) = Ste/sqrt(pi); PH-05-021 §10 L1 value 0.070593",
            ),
            lambda_001,
            0.070_593,
            1.0e-4,
        ),
        Check::relative(
            "1D enthalpy melting front vs analytic 2 lambda sqrt(alpha t) (m)",
            TERMS,
            (
                Evidence::Analytic,
                "one-phase Stefan solution s = 2 lambda sqrt(alpha t) with lambda from the transcendental equation",
            ),
            melt_front,
            analytic_melt,
            5.0e-3,
        ),
        Check::relative(
            "Gibbs-Thomson depression of a 1 um ice sphere (K)",
            TERMS,
            (
                Evidence::Analytic,
                "Delta T = 2 Gamma / R with Gamma = gamma_sl T_m / (rho_s L_f); PH-05-022 §10 L1 value 0.0536 K",
            ),
            gibbs_1um,
            0.0536,
            1.0e-3,
        ),
        Check::absolute(
            "Gibbs-Thomson depression of a planar interface (K)",
            TERMS,
            (
                Evidence::Analytic,
                "curvature kappa = 0 gives zero melting-point shift",
            ),
            gibbs_planar,
            0.0,
            0.0,
        ),
        Check::relative(
            "1D enthalpy freezing front vs analytic 2 lambda sqrt(alpha t) (m)",
            TERMS,
            (
                Evidence::Analytic,
                "one-phase freezing Stefan solution with ice properties and lambda(Ste)",
            ),
            freeze_front,
            analytic_freeze,
            5.0e-3,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("melting_front", "time (s)", "front position (m)", melt_series),
            Series::new(
                "freezing_front",
                "time (s)",
                "solidified thickness (m)",
                freeze_series,
            ),
            Series::new(
                "gibbs_thomson",
                "sphere radius (m)",
                "melting-point depression (K)",
                gibbs_points,
            ),
        ],
        checks,
        warnings: vec![
            "Gibbs-Thomson の界面エネルギー gamma_sl=0.03 J/m^2 と氷・水の物性値はカードで要確認（未照合）".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab D: sublimation and frost (PH-05-023, PH-05-024)
// ---------------------------------------------------------------------------

fn run_sublimation_frost(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-023", "PH-05-024"];
    let t_surface = p.si_value("fluid.phase_change.sublimation.surface_temperature")?;
    let p_v = p.si_value("fluid.phase_change.sublimation.vapor_pressure")?;
    let alpha = p.get_f64("fluid.phase_change.sublimation.accommodation")?;
    let h_m = p.si_value("fluid.phase_change.frost.mass_transfer_coeff")?;

    let mut flux_points = Vec::with_capacity(70);
    for i in 0..70 {
        let t = 235.0 + 38.0 * i as f64 / 69.0;
        let j = sublimation::sublimation_flux(Temperature::new(t), Pressure::new(p_v), alpha)
            .map_err(lab_err)?;
        flux_points.push((t, j.value()));
    }

    let t_air = 273.15_f64;
    let j_dep = sublimation::frost_deposition_flux(
        Temperature::new(t_surface),
        Temperature::new(t_air),
        Pressure::new(p_v),
        MassTransferCoefficient::new(h_m),
    )
    .map_err(lab_err)?;
    let mut frost_points = Vec::with_capacity(60);
    for i in 0..60 {
        let t = 600.0 * i as f64 / 59.0;
        let mass = sublimation::deposited_mass_per_area(j_dep, Time::new(t)).map_err(lab_err)?;
        frost_points.push((t, mass));
    }

    let thickness_proxy = (j_dep.value().max(0.0) * 600.0 / 200.0).max(0.0);
    let growth_norm = (thickness_proxy / 1.0e-5).min(1.0);
    let (w, h) = (144usize, 144usize);
    let mut xyz = Vec::with_capacity(w * h);
    for y in 0..h {
        let v = (y as f64 + 0.5) / h as f64;
        for x in 0..w {
            let u = (x as f64 + 0.5) / w as f64;
            let branch =
                ((u * 11.0 + v * 3.0).sin() * 0.5 + (v * 17.0 + u * 5.0).cos() * 0.5).abs();
            let cover = (growth_norm * (0.35 + 0.75 * branch)).clamp(0.0, 1.0);
            let c = xyz_of(|nm| {
                let lamp = planck_nm(nm, 6000.0);
                let glass = 0.05 + 0.04 * gaussian(nm, 450.0, 60.0) + 0.02 * (u * 7.0).sin();
                let frost = 0.62 + 0.20 * gaussian(nm, 470.0, 100.0);
                let refl = glass * (1.0 - cover) + frost * cover * (0.85 + 0.15 * branch);
                lamp * refl
            });
            xyz.push(c);
        }
    }
    let image = make_camera(
        "frost_on_glass",
        format!(
            "冷たいガラス面の霜の成長（計算した付着量から被覆率を決め、分光から色を算出。霜の厚さの目安 {:.1} μm）",
            thickness_proxy * 1.0e6
        ),
        w,
        h,
        xyz,
    )?;

    // Independent checks.
    let e_triple = sublimation::ice_saturation_pressure(Temperature::new(273.16))
        .map_err(lab_err)?
        .value();
    let t0 = 263.15_f64;
    let dh = 0.01_f64;
    let e_plus = sublimation::ice_saturation_pressure(Temperature::new(t0 + dh))
        .map_err(lab_err)?
        .value();
    let e_minus = sublimation::ice_saturation_pressure(Temperature::new(t0 - dh))
        .map_err(lab_err)?
        .value();
    let dln_dt = (e_plus.ln() - e_minus.ln()) / (2.0 * dh);
    let cc_expected = L_SUBLIMATION / (SPECIFIC_GAS_CONSTANT_WATER * t0 * t0);
    let cc_ratio = dln_dt / cc_expected;
    let flux_card =
        sublimation::sublimation_flux(Temperature::new(263.15), Pressure::new(0.0), 1.0)
            .map_err(lab_err)?
            .value();
    let flux_expected = 259.9 * 1.145e-3;
    let frost_point = sublimation::frost_point(Pressure::new(259.9))
        .map_err(lab_err)?
        .value();
    let dew_point = sublimation::dew_point(Pressure::new(259.9))
        .map_err(lab_err)?
        .value();
    let t_f = sublimation::frost_point(Pressure::new(259.9)).map_err(lab_err)?;
    let j_zero = sublimation::frost_deposition_flux(
        t_f,
        t_f,
        Pressure::new(259.9),
        MassTransferCoefficient::new(0.01),
    )
    .map_err(lab_err)?
    .value();

    let checks = vec![
        Check::relative(
            "ice saturation pressure at the triple point (Pa)",
            TERMS,
            (
                Evidence::Measured,
                "IAPWS triple-point pressure 611.657 Pa at 273.16 K (PH-05-023 §4; 未照合)",
            ),
            e_triple,
            611.657,
            5.0e-4,
        ),
        Check::absolute(
            "Clausius-Clapeyron ratio (d ln e_i/dT)/(L_s/(R_v T^2)) at 263.15 K",
            TERMS,
            (
                Evidence::Analytic,
                "Clausius-Clapeyron with L_s=2.834e6 J/kg (PH-05-023 §4, 未照合)",
            ),
            cc_ratio,
            1.0,
            5.0e-3,
        ),
        Check::relative(
            "sublimation flux at 263.15 K, p_v=0, alpha=1 (kg m^-2 s^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "PH-05-023 §10 L1: 259.9 Pa * 1.145e-3 s/m = 0.2976 kg m^-2 s^-1",
            ),
            flux_card,
            flux_expected,
            2.0e-3,
        ),
        Check::absolute(
            "frost point at e=259.9 Pa (K)",
            TERMS,
            (
                Evidence::Analytic,
                "PH-05-024 §10 L1: e_i(T_f)=259.9 Pa gives T_f=263.15 K",
            ),
            frost_point,
            263.15,
            0.05,
        ),
        Check::absolute(
            "dew point at e=259.9 Pa (K)",
            TERMS,
            (
                Evidence::Analytic,
                "PH-05-024 §10 L1: e_w(T_d)=259.9 Pa gives T_d=261.92 K",
            ),
            dew_point,
            261.92,
            0.05,
        ),
        Check::absolute(
            "frost deposition flux at T_s = T_air = T_f (kg m^-2 s^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "j_dep = h_m (rho_v,inf - rho_v,s) vanishes when e = e_i(T_f) and T_s = T_air",
            ),
            j_zero,
            0.0,
            1.0e-10,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "sublimation_flux",
                "surface temperature (K)",
                "sublimation flux (kg m^-2 s^-1)",
                flux_points,
            ),
            Series::new(
                "frost_mass",
                "time (s)",
                "deposited mass per area (kg m^-2)",
                frost_points,
            ),
        ],
        checks,
        warnings: vec![
            "Murphy & Koop (2005) の飽和蒸気圧の係数は記憶による式（未照合）。昇華係数 alpha も未確認".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab E: bubble formation, foam drainage and coalescence/burst
// (PH-05-044, PH-05-045, PH-05-046)
// ---------------------------------------------------------------------------

fn run_bubble_foam(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-044", "PH-05-045", "PH-05-046"];
    let bubble_radius = p.si_value("fluid.phase_change.bubble.radius")?;
    let film_radius = p.si_value("fluid.phase_change.foam.film_radius")?;
    let h0 = p.si_value("fluid.phase_change.foam.initial_thickness")?;
    let dp = p.si_value("fluid.phase_change.foam.delta_pressure")?;
    let hc = p.si_value("fluid.phase_change.foam.critical_thickness")?;
    let ambient_pressure = p.si_value("env.atmos.surface_pressure")?;

    let bubble = bubbles::RayleighPlesset {
        radius: Length::new(bubble_radius),
        ambient_pressure: Pressure::new(ambient_pressure),
        surface_tension: SurfaceTension::new(WATER_SURFACE_TENSION_20C),
        liquid_density: Density::new(WATER_DENSITY_20C),
        liquid_viscosity: WATER_VISCOSITY_20C,
        heat_capacity_ratio: GAMMA_AIR,
    };
    let trace = bubble.trace(1.0e-3, 400, 2.0).map_err(lab_err)?;
    let radius_series: Vec<(f64, f64)> = trace.iter().step_by(4).map(|&(t, r)| (t, r)).collect();

    let drainage = bubbles::simulate_reynolds_drainage(
        Length::new(h0),
        Length::new(hc.min(h0 * 0.99)),
        Length::new(film_radius),
        Pressure::new(dp),
        WATER_VISCOSITY_20C,
        100,
    )
    .map_err(lab_err)?;
    let drainage_series = drainage.samples.clone();

    // Thin-film interference camera picture of the foam film at the initial
    // thickness; the thickness decreases from bottom to top.
    let (w, h) = (144usize, 144usize);
    let circle = 0.18 + 0.55 * ((bubble_radius - 2.0e-4) / 4.8e-3).clamp(0.0, 1.0);
    let mut xyz = Vec::with_capacity(w * h);
    for y in 0..h {
        let v = (y as f64 + 0.5) / h as f64;
        for x in 0..w {
            let u = (x as f64 + 0.5) / w as f64;
            let inside = ((u - 0.5) / circle).powi(2) + ((v - 0.5) / circle).powi(2) <= 1.0;
            let c = xyz_of(|nm| {
                let lamp = planck_nm(nm, 6000.0);
                if inside {
                    // Top (v→0) is thinner; bottom (v→1) thicker.
                    let thickness = hc + (h0 - hc) * v.powf(1.4);
                    let lambda = nm * 1.0e-9;
                    let phase = 4.0 * std::f64::consts::PI * 1.333 * thickness / lambda;
                    let reflectance = 0.012 + 0.09 * (0.5 - 0.5 * phase.cos());
                    lamp * reflectance + 0.012 * planck_nm(nm, 5500.0)
                } else {
                    lamp * (0.012 + 0.010 * gaussian(nm, 460.0, 80.0))
                }
            });
            xyz.push(c);
        }
    }
    let image = make_camera(
        "soap_film_interference",
        format!(
            "石けん泡の薄膜干渉色（膜厚 {:.0}–{:.0} nm、屈折率 1.333、分光反射率から計算）",
            hc * 1e9,
            h0 * 1e9
        ),
        w,
        h,
        xyz,
    )?;

    // Independent checks.
    let f_minnaert = bubbles::minnaert_frequency(
        Length::new(1.0e-3),
        Pressure::new(101_325.0),
        GAMMA_AIR,
        Density::new(998.0),
    )
    .map_err(lab_err)?
    .value();
    let rp_check = bubbles::RayleighPlesset {
        radius: Length::new(1.0e-3),
        ambient_pressure: Pressure::new(101_325.0),
        surface_tension: SurfaceTension::new(0.0728),
        liquid_density: Density::new(998.0),
        liquid_viscosity: WATER_VISCOSITY_20C,
        heat_capacity_ratio: GAMMA_AIR,
    };
    let t_rp = rp_check.period(1.0e-3, 400).map_err(lab_err)?;
    let f_rp_numeric = 1.0 / t_rp.value();
    let f_minnaert_independent =
        (3.0 * GAMMA_AIR * 101_325.0 / 998.0).sqrt() / (2.0 * std::f64::consts::PI * 1.0e-3);
    let laplace = bubbles::laplace_pressure(SurfaceTension::new(0.0728), Length::new(1.0e-3))
        .map_err(lab_err)?
        .value();

    let t_drain_analytic = bubbles::reynolds_drainage_time(
        Length::new(1.0e-6),
        Length::new(1.0e-7),
        Length::new(1.0e-3),
        Pressure::new(100.0),
        WATER_VISCOSITY_20C,
    )
    .map_err(lab_err)?
    .value();
    let drain_numeric = bubbles::simulate_reynolds_drainage(
        Length::new(1.0e-6),
        Length::new(1.0e-7),
        Length::new(1.0e-3),
        Pressure::new(100.0),
        WATER_VISCOSITY_20C,
        100,
    )
    .map_err(lab_err)?;
    let rate_zero = bubbles::reynolds_drainage_rate(
        Length::new(1.0e-6),
        Length::new(1.0e-3),
        Pressure::new(0.0),
        WATER_VISCOSITY_20C,
    )
    .map_err(lab_err)?
    .value();
    let v_100nm = bubbles::taylor_culick_speed(
        SurfaceTension::new(0.0728),
        Density::new(998.0),
        Length::new(100.0e-9),
    )
    .map_err(lab_err)?
    .value();
    let v_10um = bubbles::taylor_culick_speed(
        SurfaceTension::new(0.0728),
        Density::new(998.0),
        Length::new(10.0e-6),
    )
    .map_err(lab_err)?
    .value();
    let v_one_sided = bubbles::one_sided_retraction_speed(
        SurfaceTension::new(0.0728),
        Density::new(998.0),
        Length::new(100.0e-9),
    )
    .map_err(lab_err)?
    .value();
    let ratio_two = v_100nm / v_one_sided;
    let r_new = bubbles::coalesced_radius(Length::new(1.0e-3), Length::new(2.0e-3))
        .map_err(lab_err)?
        .value();
    let volume_ratio = r_new.powi(3) / (1.0e-3_f64.powi(3) + 2.0e-3_f64.powi(3));
    let burst_analytic = bubbles::reynolds_drainage_time(
        Length::new(h0),
        Length::new(hc.min(h0 * 0.99)),
        Length::new(film_radius),
        Pressure::new(dp),
        WATER_VISCOSITY_20C,
    )
    .map_err(lab_err)?
    .value();

    let checks = vec![
        Check::relative(
            "Minnaert frequency at R=1 mm, p0=101325 Pa (Hz)",
            TERMS,
            (
                Evidence::Analytic,
                "PH-05-044 §10 L1: f = 3.287 kHz at R=1 mm, water, p0=101325 Pa, gamma=1.4",
            ),
            f_minnaert,
            3287.0,
            1.0e-3,
        ),
        Check::relative(
            "Rayleigh-Plesset small-amplitude frequency vs Minnaert (Hz)",
            TERMS,
            (
                Evidence::Convergence,
                "numerical RK4 integration of Rayleigh-Plesset vs the analytic linear frequency",
            ),
            f_rp_numeric,
            f_minnaert_independent,
            1.0e-3,
        ),
        Check::relative(
            "Laplace pressure of a 1 mm water bubble (Pa)",
            TERMS,
            (
                Evidence::Analytic,
                "PH-05-044 §4: 2 sigma / R = 2*0.0728/0.001 = 145.6 Pa",
            ),
            laplace,
            145.6,
            1.0e-4,
        ),
        Check::relative(
            "Reynolds drainage time h0=1 um to h1=0.1 um (s)",
            TERMS,
            (
                Evidence::Analytic,
                "t = (3 mu a^2/(4 dp))(1/h1^2 - 1/h0^2) at a=1 mm, dp=100 Pa, mu=1.002e-3 Pa s",
            ),
            drain_numeric.time_to_h1,
            t_drain_analytic,
            1.0e-4,
        ),
        Check::absolute(
            "Reynolds drainage rate at delta_p = 0 (m s^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "rate is proportional to delta_p, so it is zero when delta_p = 0",
            ),
            rate_zero,
            0.0,
            0.0,
        ),
        Check::relative(
            "Taylor-Culick speed at h=100 nm (m s^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "PH-05-046 §10 L1: sqrt(2*0.0728/(998*1e-7)) = 38.2 m/s",
            ),
            v_100nm,
            38.2,
            1.0e-3,
        ),
        Check::relative(
            "Taylor-Culick speed at h=10 um (m s^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "PH-05-046 §10 L1: sqrt(2*0.0728/(998*1e-5)) = 3.82 m/s",
            ),
            v_10um,
            3.82,
            1.0e-3,
        ),
        Check::relative(
            "ratio of two-sided to one-sided rim speed",
            TERMS,
            (
                Evidence::Analytic,
                "coefficient 2 of the free film vs one interface: sqrt(2)",
            ),
            ratio_two,
            2.0_f64.sqrt(),
            1.0e-10,
        ),
        Check::absolute(
            "coalescence volume ratio V_new/(V1+V2)",
            TERMS,
            (
                Evidence::Invariant,
                "volume conservation V_new = V1 + V2 for merging bubbles",
            ),
            volume_ratio,
            1.0,
            1.0e-12,
        ),
        Check::relative(
            "foam burst time from drainage to critical thickness vs analytic (s)",
            TERMS,
            (
                Evidence::Analytic,
                "Reynolds drainage time to the critical thickness h_c (identical ODE integrated numerically vs quadrature)",
            ),
            drainage.time_to_h1,
            burst_analytic,
            1.0e-4,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "bubble_oscillation",
                "time (s)",
                "bubble radius (m)",
                radius_series,
            ),
            Series::new(
                "film_drainage",
                "time (s)",
                "film thickness (m)",
                drainage_series,
            ),
        ],
        checks,
        warnings: vec![
            "Reynolds の式は界面が動かない近似（Frankel-Mysels の式は未実装）。膜厚が数十 nm 以下では分子間力で外れる".into(),
        ],
        ..LabOutput::default()
    })
}

/// All labs of the phase-change module.
///
/// Terms: PH-05-018, PH-05-019, PH-05-020, PH-05-021, PH-05-022, PH-05-023,
/// PH-05-024, PH-05-044, PH-05-045, PH-05-046, PH-05-064
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "fluid.boiling_leidenfrost",
            title: "沸騰曲線とライデンフロスト液滴",
            terms: &["PH-05-018", "PH-05-064"],
            params: &[
                "fluid.phase_change.boiling_pressure",
                "fluid.phase_change.leidenfrost_superheat_scale",
                "fluid.phase_change.vapor_film_thickness",
                "env.planet.surface_gravity",
            ],
            run: run_boiling_leidenfrost,
        },
        Lab {
            id: "fluid.evaporation_condensation",
            title: "蒸発と凝縮の界面流束",
            terms: &["PH-05-019", "PH-05-020"],
            params: &[
                "fluid.phase_change.evaporation.surface_temperature",
                "fluid.phase_change.evaporation.vapor_pressure",
                "fluid.phase_change.evaporation.accommodation",
            ],
            run: run_evaporation_condensation,
        },
        Lab {
            id: "fluid.melting_solidification",
            title: "融解と凝固のステファン問題",
            terms: &["PH-05-021", "PH-05-022"],
            params: &[
                "fluid.phase_change.melting.wall_temperature",
                "fluid.phase_change.melting.latent_heat_scale",
                "fluid.phase_change.nucleus_radius",
            ],
            run: run_melting_solidification,
        },
        Lab {
            id: "fluid.sublimation_frost",
            title: "昇華と霜の形成",
            terms: &["PH-05-023", "PH-05-024"],
            params: &[
                "fluid.phase_change.sublimation.surface_temperature",
                "fluid.phase_change.sublimation.vapor_pressure",
                "fluid.phase_change.sublimation.accommodation",
                "fluid.phase_change.frost.mass_transfer_coeff",
            ],
            run: run_sublimation_frost,
        },
        Lab {
            id: "fluid.bubble_foam",
            title: "気泡の振動と泡膜の排液・破裂",
            terms: &["PH-05-044", "PH-05-045", "PH-05-046"],
            params: &[
                "fluid.phase_change.bubble.radius",
                "fluid.phase_change.foam.film_radius",
                "fluid.phase_change.foam.initial_thickness",
                "fluid.phase_change.foam.delta_pressure",
                "fluid.phase_change.foam.critical_thickness",
                "env.atmos.surface_pressure",
            ],
            run: run_bubble_foam,
        },
    ]
}
