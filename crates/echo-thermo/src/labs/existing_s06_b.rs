//! Labs of T-0427: gas kinetics, contact/evaporation/condensation cooling,
//! adiabatic and Joule–Thomson processes, boiling transition, microstructure,
//! water density anomaly, radiative cooling and the fluctuation theorem.
//!
//! Terms: PH-06-035, PH-06-036, PH-06-037, PH-06-038, PH-06-039, PH-06-040,
//! PH-06-041, PH-06-042, PH-06-043, PH-06-044, PH-06-045, PH-06-048, PH-06-049,
//! PH-06-051, PH-06-052, PH-06-054, PH-06-056, PH-06-061

use std::sync::OnceLock;

use echo_core::rng::Rng;
use echo_core::units::{
    Acceleration, Area, Density, ElectricCurrent, Length, Mass, Pressure, Temperature, Time, Volume,
};
use echo_lab::color::false_color;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::boiling::correlations::{BoilingConstants, BoilingFluid, HeatedSurface, zuber_chf};
use crate::boiling::curve::BoilingCurve;
use crate::boiling::evaporation::{
    d2_law_constant, d2_law_lifetime, droplet_surface_fluxes, quasi_steady_droplet_temperature,
    squared_diameter_after,
};
use crate::contact::Conductivity as ContactConductivity;
use crate::contact::resistance::{ContactModel, contact_conductance, harmonic_mean_conductivity};
use crate::contact::transient::{Slab, steady_contact_slabs};
use crate::humid::air::MoistAir;
use crate::humid::condensation::{CondensingWall, solve_surface_balance};
use crate::kinetic::adiabatic::{ideal_gas_adiabatic_temperature, ideal_gas_adiabatic_work_by_gas};
use crate::kinetic::distribution::{mean_speed, sample_speed, speed_pdf};
use crate::kinetic::fluctuation::{
    HarmonicTrap, OverdampedHarmonic, harmonic_free_energy_difference, jarzynski_estimate,
};
use crate::kinetic::joule_thomson::VanDerWaals;
use crate::kinetic::mean_free_path::{
    collision_time, ideal_gas_number_density, mean_free_path, mean_free_path_from_number_density,
};
use crate::kinetic::{
    BOLTZMANN, DragCoefficient, GAS_CONSTANT, MolarCohesion, MolarHeatCapacity, MolarVolume,
    Stiffness,
};
use crate::phase_field::cahn_hilliard::{CahnHilliard, CahnHilliardParams};
use crate::phase_field::coarsening::RipeningEnsemble;
use crate::phase_field::ivantsov::{peclet_from_undercooling, undercooling};
use crate::phase_field::segregation::{scheil_solid, scheil_solid_numerical};
use crate::thermoelectric::element::{ElementGeometry, ThermoelectricElement};
use crate::thermoelectric::transport::{Properties, peltier_coefficient, transport_fluxes};
use crate::thermoelectric::{
    ElectricField as TeElectricField, ElectricalConductivity, SeebeckCoefficient,
    TemperatureGradient, ThermalConductivity,
};
use crate::water::{
    Conductivity, DynamicViscosity, SpecificEnergy as WaterSpecificEnergy,
    SpecificHeat as WaterSpecificHeat, SurfaceTension, liquid, saturation,
};
use echo_core::units::Dimensionless;

const PI: f64 = std::f64::consts::PI;
const N_PIX: usize = 128;

fn f64_of(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.si_value(id)?)
}

fn temp_of(p: &ParamSet, id: &str) -> Result<Temperature, LabError> {
    Ok(Temperature::new(p.si_value(id)?))
}

fn len_of(p: &ParamSet, id: &str) -> Result<Length, LabError> {
    Ok(Length::new(p.si_value(id)?))
}

fn decode_false(rgb: [f32; 3]) -> f64 {
    static LUT: OnceLock<Vec<[f32; 3]>> = OnceLock::new();
    let lut = LUT.get_or_init(|| (0..=4096).map(|i| false_color(i as f64 / 4096.0)).collect());
    let mut best = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, c) in lut.iter().enumerate() {
        let d = (0..3)
            .map(|k| {
                let diff = rgb[k] as f64 - c[k] as f64;
                diff * diff
            })
            .sum::<f64>();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best as f64 / 4096.0
}

fn decode_pixel(image: &LabImage, ix: usize, iy: usize) -> f64 {
    decode_false(image.pixels[iy * image.width + ix])
}

fn decode_bilinear(image: &LabImage, fx: f64, fy: f64) -> f64 {
    let x = fx.clamp(0.0, 1.0) * (image.width - 1) as f64;
    let y = fy.clamp(0.0, 1.0) * (image.height - 1) as f64;
    let x0 = (x.floor() as usize).min(image.width - 2);
    let y0 = (y.floor() as usize).min(image.height - 2);
    let tx = x - x0 as f64;
    let ty = y - y0 as f64;
    let p = |ix: usize, iy: usize| decode_pixel(image, ix, iy);
    let v00 = p(x0, y0);
    let v10 = p(x0 + 1, y0);
    let v01 = p(x0, y0 + 1);
    let v11 = p(x0 + 1, y0 + 1);
    (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty
}

fn false_image(
    name: &str,
    caption: &str,
    field: Vec<f64>,
    range: (f64, f64),
) -> Result<LabImage, LabError> {
    LabImage::false_color(name, caption, N_PIX, N_PIX, &field, range)
}

/// Independent erfc by direct Simpson integration of the Gaussian tail.
fn erfc_numeric(x: f64) -> f64 {
    let top = x.max(0.0) + 6.0;
    let n = 6000usize;
    let h = (top - x) / n as f64;
    let g = |t: f64| (-t * t).exp();
    let mut s = g(x) + g(top);
    for i in 1..n {
        let t = x + i as f64 * h;
        let w = if i % 2 == 0 { 2.0 } else { 4.0 };
        s += w * g(t);
    }
    (2.0 / PI.sqrt()) * s * h / 3.0
}

/// Net radiative power of a surface, W (T0 of PH-06-056).
fn radiative_net(emissivity: f64, area: f64, t_surface: f64, t_sky: f64, sigma: f64) -> f64 {
    emissivity * sigma * area * (t_surface.powi(4) - t_sky.powi(4))
}

// ---------------------------------------------------------------------------
// PH-06-036 / 037 Maxwell-Boltzmann and mean free path
// ---------------------------------------------------------------------------

fn gas_transport_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let temp = temp_of(p, "thermo.gas.temperature")?;
    let pressure = Pressure::new(f64_of(p, "thermo.gas.pressure")?);
    let diameter = len_of(p, "thermo.gas.diameter")?;
    let molar = f64_of(p, "thermo.gas.molar_mass")?;
    let na = f64_of(p, "const.N_A")?;
    let mass = Mass::new(molar / na);

    let rms = (3.0 * BOLTZMANN * temp.value() / mass.value()).sqrt();
    let mut pdf_points = Vec::new();
    for i in 1..=120 {
        let v = 4.0 * rms * i as f64 / 120.0;
        let f =
            speed_pdf(echo_core::units::Velocity::new(v), temp, mass).map_err(echo_lab::lab_err)?;
        pdf_points.push((v, f.value()));
    }

    let mut mfp_points = Vec::new();
    let p_scale = pressure.value();
    for i in 0..=60 {
        let logp = (0.1 * p_scale).log10() + 2.0 * i as f64 / 60.0;
        let pr = Pressure::new(10.0_f64.powf(logp));
        let lam = mean_free_path(temp, pr, diameter).map_err(echo_lab::lab_err)?;
        mfp_points.push((pr.value(), lam.value() * 1.0e9));
    }

    // Diagnostic map log10(lambda / nm) over (log P, T).
    let log_p_min = 3.0_f64;
    let log_p_max = 6.0_f64;
    let t_min = 200.0_f64;
    let t_max = 600.0_f64;
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        let t = t_min + (t_max - t_min) * iy as f64 / (N_PIX - 1) as f64;
        for ix in 0..N_PIX {
            let logp = log_p_min + (log_p_max - log_p_min) * ix as f64 / (N_PIX - 1) as f64;
            let lam = mean_free_path(
                Temperature::new(t),
                Pressure::new(10.0_f64.powf(logp)),
                diameter,
            )
            .map_err(echo_lab::lab_err)?;
            field[iy * N_PIX + ix] = (lam.value() / 1.0e-9).log10();
        }
    }
    let image = false_image(
        "mean_free_path_map",
        "平均自由行程 log10(λ/nm)（横軸 log10 P 3..6 Pa、縦軸 T 200..600 K、範囲 -0.5..5、暗→明）",
        field,
        (-0.5, 5.0),
    )?;

    // Pixel read-back at the operating point.
    let fx = (pressure.value().log10() - log_p_min) / (log_p_max - log_p_min);
    let fy = (temp.value() - t_min) / (t_max - t_min);
    let log_lam_pixel = -0.5 + 5.5 * decode_bilinear(&image, fx, fy);
    let lam_expected = BOLTZMANN * temp.value()
        / (2.0_f64.sqrt() * PI * diameter.value().powi(2) * pressure.value());
    let log_lam_expected = (lam_expected / 1.0e-9).log10();

    // Check: pdf normalisation by Simpson.
    let vmax = 8.0 * rms;
    let n = 2000usize;
    let dv = vmax / n as f64;
    let mut integral = 0.0;
    for i in 0..=n {
        let v = i as f64 * dv;
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        let f =
            speed_pdf(echo_core::units::Velocity::new(v), temp, mass).map_err(echo_lab::lab_err)?;
        integral += w * f.value();
    }
    let pdf_norm = integral * dv / 3.0;

    // Sample mean speed vs analytic.
    let rng = Rng::new(0x5eed_0427, 0);
    let n_samp = 12_000u32;
    let mut sum_v = 0.0;
    for i in 0..n_samp {
        let v = sample_speed(&rng, i, 0, temp, mass).map_err(echo_lab::lab_err)?;
        sum_v += v.value();
    }
    let mean_sampled = sum_v / n_samp as f64;
    let mean_theory = mean_speed(temp, mass).map_err(echo_lab::lab_err)?.value();

    // Invariant hard-sphere identity lambda * n * sqrt2 * pi d^2 = 1.
    let density = ideal_gas_number_density(temp, pressure).map_err(echo_lab::lab_err)?;
    let lam_model = mean_free_path(temp, pressure, diameter).map_err(echo_lab::lab_err)?;
    let lam_from_n =
        mean_free_path_from_number_density(density, diameter).map_err(echo_lab::lab_err)?;
    let identity =
        lam_from_n.value() * density.value() * 2.0_f64.sqrt() * PI * diameter.value().powi(2);
    let tau = collision_time(lam_model, temp, mass).map_err(echo_lab::lab_err)?;
    let tau_expected = lam_model.value() / mean_theory;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("speed_pdf", "speed (m s^-1)", "f(v) (s m^-1)", pdf_points),
            Series::new("mean_free_path", "pressure (Pa)", "lambda (nm)", mfp_points),
        ],
        checks: vec![
            Check::relative(
                "speed pdf integral over 0..8 rms",
                &["PH-06-036"],
                (
                    Evidence::Analytic,
                    "Simpson integration of the Maxwell-Boltzmann speed density equals 1",
                ),
                pdf_norm,
                1.0,
                1.0e-5,
            ),
            Check::relative(
                "sampled mean speed vs sqrt(8 k_B T/(pi m))",
                &["PH-06-036"],
                (
                    Evidence::Convergence,
                    "12,000 samples from the counter-based RNG compared with the analytic mean speed",
                ),
                mean_sampled,
                mean_theory,
                0.01,
            ),
            Check::relative(
                "hard-sphere identity lambda n sqrt(2) pi d^2",
                &["PH-06-037"],
                (
                    Evidence::Invariant,
                    "lambda = 1/(sqrt2 n pi d^2) using n from the ideal gas law",
                ),
                identity,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "collision time lambda / mean speed",
                &["PH-06-037"],
                (
                    Evidence::Analytic,
                    "tau_c = lambda / <v> with <v> from the Maxwell-Boltzmann mean speed",
                ),
                tau.value(),
                tau_expected,
                1.0e-10,
            ),
            Check::absolute(
                "log10(lambda/nm) read from decoded mean-free-path image",
                &["PH-06-037"],
                (
                    Evidence::Analytic,
                    "lambda = k_B T/(sqrt2 pi d^2 p) at the operating (P, T)",
                ),
                log_lam_pixel,
                log_lam_expected,
                0.08,
            ),
        ],
        warnings: vec!["空気の分子直径と平均モル質量は代表値（原典未照合）".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-038 contact thermal resistance
// ---------------------------------------------------------------------------

fn contact_resistance_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let pressure = f64_of(p, "thermo.contact.pressure")?;
    let roughness = f64_of(p, "thermo.contact.roughness")?;
    let slope = f64_of(p, "thermo.contact.slope")?;
    let hardness = f64_of(p, "thermo.contact.hardness")?;
    let delta_t = f64_of(p, "thermo.contact.delta_t")?;

    let model = ContactModel {
        rms_roughness: Length::new(roughness),
        slope,
        hardness: Pressure::new(hardness),
        coefficient: 1.25,
        pressure_exponent: 0.95,
    };
    let k_mean = harmonic_mean_conductivity(
        ContactConductivity::new(20.0),
        ContactConductivity::new(5.0),
    )
    .map_err(echo_lab::lab_err)?;
    let h_op =
        contact_conductance(k_mean, Pressure::new(pressure), &model).map_err(echo_lab::lab_err)?;

    let left = Slab {
        thickness: Length::new(0.01),
        conductivity: ContactConductivity::new(20.0),
        density: Density::new(1000.0),
        specific_heat: crate::contact::SpecificHeat::new(500.0),
    };
    let right = Slab {
        thickness: Length::new(0.01),
        conductivity: ContactConductivity::new(5.0),
        density: Density::new(2000.0),
        specific_heat: crate::contact::SpecificHeat::new(800.0),
    };
    let steady = steady_contact_slabs(
        &left,
        &right,
        h_op,
        Temperature::new(300.0),
        Temperature::new(300.0 + delta_t),
    )
    .map_err(echo_lab::lab_err)?;

    let mut h_curve = Vec::new();
    let mut jump_curve = Vec::new();
    let p_lo = (0.1 * pressure).max(1.0);
    let p_hi = (10.0 * pressure).min(hardness * 0.95);
    for i in 0..=60 {
        let frac = i as f64 / 60.0;
        let pr = p_lo * (p_hi / p_lo).powf(frac);
        let h =
            contact_conductance(k_mean, Pressure::new(pr), &model).map_err(echo_lab::lab_err)?;
        let res = steady_contact_slabs(
            &left,
            &right,
            h,
            Temperature::new(300.0),
            Temperature::new(300.0 + delta_t),
        )
        .map_err(echo_lab::lab_err)?;
        h_curve.push((pr, h.value()));
        jump_curve.push((pr, res.temperature_jump.value()));
    }

    // Diagnostic image: piecewise linear temperature across both slabs with face jump.
    let t_left = 300.0_f64;
    let t_right = 300.0 + delta_t;
    let lf = steady.left_interface_temperature.value();
    let rf = steady.right_interface_temperature.value();
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let value = if ix < N_PIX / 2 {
                let frac = ix as f64 / (N_PIX / 2 - 1) as f64;
                t_left + (lf - t_left) * frac
            } else {
                let frac = (ix - N_PIX / 2) as f64 / (N_PIX / 2 - 1) as f64;
                rf + (t_right - rf) * frac
            };
            field[iy * N_PIX + ix] = value;
        }
    }
    let image = false_image(
        "contact_profile",
        "接触界面を含む 2 平板の定常温度分布 T(x)（範囲 300..300+ΔT K、中央の不連続が界面温度跳び、暗→明）",
        field,
        (t_left, t_right),
    )?;

    // Pixel read-back of the interface jump between the two face columns.
    let row = N_PIX / 2;
    let t_left_face_pixel = t_left + (t_right - t_left) * decode_pixel(&image, N_PIX / 2 - 1, row);
    let t_right_face_pixel = t_left + (t_right - t_left) * decode_pixel(&image, N_PIX / 2, row);
    let jump_pixel = (t_left_face_pixel - t_right_face_pixel).abs();

    // Checks.
    let resistance = 0.01 / 20.0 + 1.0 / h_op.value() + 0.01 / 5.0;
    let q_expected = -delta_t / resistance;
    let jump_expected = steady.heat_flux.value() / h_op.value();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "contact_conductance",
                "pressure (Pa)",
                "h_c (W m^-2 K^-1)",
                h_curve,
            ),
            Series::new(
                "interface_jump",
                "pressure (Pa)",
                "T_left_face - T_right_face (K)",
                jump_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "steady contact heat flux vs series resistance",
                &["PH-06-038"],
                (
                    Evidence::Analytic,
                    "q = (T_l - T_r)/(L1/k1 + 1/h_c + L2/k2) with T_r - T_l = delta_t",
                ),
                steady.heat_flux.value(),
                q_expected,
                1.0e-10,
            ),
            Check::relative(
                "interface temperature jump vs q / h_c",
                &["PH-06-038"],
                (Evidence::Analytic, "T_left_face - T_right_face = q / h_c"),
                steady.temperature_jump.value(),
                jump_expected,
                1.0e-10,
            ),
            Check::relative(
                "interface jump read from decoded temperature image",
                &["PH-06-038"],
                (
                    Evidence::Analytic,
                    "absolute difference between the decoded face pixel temperatures in the temperature map",
                ),
                jump_pixel,
                steady.temperature_jump.value().abs(),
                0.05,
            ),
        ],
        warnings: vec!["CMY の係数 C=1.25, n=0.95 と平板物性は代表値（原典未照合）".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-039 evaporative cooling
// ---------------------------------------------------------------------------

fn evaporative_cooling_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let t_air = temp_of(p, "thermo.evap.air_temperature")?;
    let rh = f64_of(p, "thermo.evap.relative_humidity")?;
    let pressure = Pressure::new(f64_of(p, "thermo.evap.pressure")?);
    let radius = len_of(p, "thermo.evap.droplet_radius")?;
    let air = MoistAir::new(t_air, pressure, rh).map_err(echo_lab::lab_err)?;
    let ts = quasi_steady_droplet_temperature(&air).map_err(echo_lab::lab_err)?;
    let fluxes = droplet_surface_fluxes(&air, ts, radius).map_err(echo_lab::lab_err)?;
    let density_l = Density::new(997.0);
    let k = d2_law_constant(&air, ts, density_l).map_err(echo_lab::lab_err)?;
    let life = d2_law_lifetime(radius, k).map_err(echo_lab::lab_err)?;

    let mut radius_curve = Vec::new();
    for i in 0..=60 {
        let tm = 0.999 * life.value() * i as f64 / 60.0;
        let d2 = squared_diameter_after(Length::new(2.0 * radius.value()), k, Time::new(tm))
            .map_err(echo_lab::lab_err)?;
        radius_curve.push((tm, 0.5 * d2.value().sqrt() * 1.0e6));
    }

    let mut field = vec![0.0; N_PIX * N_PIX];
    let r0 = radius.value();
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let frac = ix as f64 / (N_PIX - 1) as f64;
            let r = r0 * (1.0 - frac).max(0.0).sqrt();
            field[iy * N_PIX + ix] = r;
        }
    }
    let image = false_image(
        "droplet_evaporation",
        "d² 則に従う液滴半径 r/r0 = sqrt(1 - t/t_life)（横軸 正規化時間 0..1、範囲 0..r0、暗→明）",
        field,
        (0.0, r0),
    )?;

    // Pixel read-back at half lifetime: r = r0 / sqrt(2).
    let r_half_pixel = decode_bilinear(&image, 0.5, 0.5) * r0;
    let r_half_expected = r0 / 2.0_f64.sqrt();

    let t_life_check = life.value();
    let lifetime_invariant = k.value() * t_life_check / (4.0 * radius.value() * radius.value());
    let latent_ratio =
        fluxes.latent_heat_flux.value() / (fluxes.mass_flux.value() * fluxes.latent_heat.value());
    // Quasi-steady balance: convective heat into the droplet equals latent heat out.
    let qs_fluxes = droplet_surface_fluxes(&air, ts, radius).map_err(echo_lab::lab_err)?;
    let balance = qs_fluxes.convective_heat_flux.value() - qs_fluxes.latent_heat_flux.value();

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "droplet_radius",
            "time (s)",
            "radius (um)",
            radius_curve,
        )],
        checks: vec![
            Check::relative(
                "d^2-law lifetime invariant K t_life / (4 r0^2)",
                &["PH-06-039"],
                (
                    Evidence::Analytic,
                    "d(t)^2 = d0^2 - K t vanishes at t = 4 r0^2 / K",
                ),
                lifetime_invariant,
                1.0,
                1.0e-9,
            ),
            Check::relative(
                "latent heat flux / (mass flux * latent heat)",
                &["PH-06-039"],
                (
                    Evidence::Analytic,
                    "latent heat flux equals mass flux times the vaporisation enthalpy at T_s",
                ),
                latent_ratio,
                1.0,
                1.0e-9,
            ),
            Check::absolute(
                "quasi-steady surface energy balance residual",
                &["PH-06-039"],
                (
                    Evidence::Invariant,
                    "h(T_inf - T_s) = m_dot'' L_v from the quasi-steady temperature solve",
                ),
                balance.abs(),
                0.0,
                1.0e-6,
            ),
            Check::relative(
                "droplet radius at half lifetime read from decoded image",
                &["PH-06-039"],
                (
                    Evidence::Analytic,
                    "r(t_life/2) = r0 / sqrt(2) from d^2 = d0^2(1 - t/t_life)",
                ),
                r_half_pixel,
                r_half_expected,
                0.02,
            ),
        ],
        warnings: vec!["水の密度 997 kg/m3 は代表値（未照合）".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-040 / 041 / 042 adiabatic expansion/compression and Joule-Thomson
// ---------------------------------------------------------------------------

fn adiabatic_joule_thomson_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let gamma = f64_of(p, "thermo.adiabatic.gamma")?;
    let t1 = temp_of(p, "thermo.adiabatic.t1")?;
    let ratio = f64_of(p, "thermo.adiabatic.volume_ratio")?;
    let jt_a = f64_of(p, "thermo.jt.a")?;
    let jt_b = f64_of(p, "thermo.jt.b")?;
    let cp = f64_of(p, "thermo.jt.cp")?;
    let jt_t = temp_of(p, "thermo.jt.temperature")?;
    let p1 = f64_of(p, "thermo.jt.pressure_in")?;
    let p2 = f64_of(p, "thermo.jt.pressure_out")?;

    let mut ad_curve = Vec::new();
    let r_lo = 1.0 / ratio;
    let r_hi = ratio;
    for i in 0..=60 {
        let frac = i as f64 / 60.0;
        let r = r_lo * (r_hi / r_lo).powf(frac);
        let t2 = ideal_gas_adiabatic_temperature(t1, Volume::new(1.0), Volume::new(r), gamma)
            .map_err(echo_lab::lab_err)?;
        ad_curve.push((r, t2.value()));
    }

    let vdw = VanDerWaals::new(MolarCohesion::new(jt_a), MolarVolume::new(jt_b))
        .map_err(echo_lab::lab_err)?;
    let cp_t = MolarHeatCapacity::new(cp);
    let mut mu_low_curve = Vec::new();
    let mut mu_exact_curve = Vec::new();
    for i in 0..=60 {
        let t_k = 150.0 + 450.0 * i as f64 / 60.0;
        let t = Temperature::new(t_k);
        let mu_l = vdw
            .joule_thomson_low_density(t, cp_t)
            .map_err(echo_lab::lab_err)?;
        mu_low_curve.push((t_k, mu_l.value()));
        let mu_e = vdw
            .joule_thomson(t, Pressure::new(p2), cp_t)
            .map_err(echo_lab::lab_err)?;
        mu_exact_curve.push((t_k, mu_e.value()));
    }
    let t_out = vdw
        .isenthalpic_outlet_temperature(jt_t, Pressure::new(p1), Pressure::new(p2), cp_t)
        .map_err(echo_lab::lab_err)?;
    let outlet_points = vec![(p1, jt_t.value()), (p2, t_out.value())];
    let t_inv = vdw
        .inversion_temperature_low_density()
        .map_err(echo_lab::lab_err)?;

    // Image: T2/T1 map over volume ratio log(0.2..5) and gamma(1.1..1.7).
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        let g = 1.1 + 0.6 * iy as f64 / (N_PIX - 1) as f64;
        for ix in 0..N_PIX {
            let r = (0.2_f64.ln() + (5.0_f64.ln() - 0.2_f64.ln()) * ix as f64 / (N_PIX - 1) as f64)
                .exp();
            let t2 = ideal_gas_adiabatic_temperature(
                Temperature::new(300.0),
                Volume::new(1.0),
                Volume::new(r),
                g,
            )
            .map_err(echo_lab::lab_err)?;
            field[iy * N_PIX + ix] = t2.value() / 300.0;
        }
    }
    let image = false_image(
        "adiabatic_temperature_map",
        "断熱温度比 T2/T1（横軸 log 体積比 0.2..5、縦軸 γ 1.1..1.7、範囲 0..4、暗→明）",
        field,
        (0.0, 4.0),
    )?;

    // Pixel read-back at r = 2, gamma = 1.4.
    let fx = (2.0_f64.ln() - 0.2_f64.ln()) / (5.0_f64.ln() - 0.2_f64.ln());
    let fy = (1.4 - 1.1) / 0.6;
    let ratio_pixel = 4.0 * decode_bilinear(&image, fx, fy);
    let ratio_expected = 2.0_f64.powf(-(1.4 - 1.0));

    // Checks.
    let t_exp = ideal_gas_adiabatic_temperature(t1, Volume::new(1.0), Volume::new(2.0), gamma)
        .map_err(echo_lab::lab_err)?;
    let t_exp_expected = t1.value() * 2.0_f64.powf(-(gamma - 1.0));
    let t_comp = ideal_gas_adiabatic_temperature(t1, Volume::new(1.0), Volume::new(0.5), gamma)
        .map_err(echo_lab::lab_err)?;
    let t_comp_expected = t1.value() * 0.5_f64.powf(-(gamma - 1.0));
    let work = ideal_gas_adiabatic_work_by_gas(
        Pressure::new(101_325.0),
        Volume::new(1.0),
        Volume::new(2.0),
        gamma,
    )
    .map_err(echo_lab::lab_err)?;
    let p_start = 101_325.0_f64;
    let p_end = p_start * 2.0_f64.powf(-gamma);
    let work_expected = (p_start * 1.0 - p_end * 2.0) / (gamma - 1.0);

    let mu_exact_low_p = vdw
        .joule_thomson(jt_t, Pressure::new(1.0), cp_t)
        .map_err(echo_lab::lab_err)?;
    let mu_low_op = vdw
        .joule_thomson_low_density(jt_t, cp_t)
        .map_err(echo_lab::lab_err)?;
    let h1 = vdw
        .molar_enthalpy(jt_t, Pressure::new(p1), cp_t)
        .map_err(echo_lab::lab_err)?;
    let h2 = vdw
        .molar_enthalpy(t_out, Pressure::new(p2), cp_t)
        .map_err(echo_lab::lab_err)?;
    let h_diff = (h2.value() - h1.value()).abs();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("adiabatic_temperature", "V2 / V1", "T2 (K)", ad_curve),
            Series::new(
                "mu_jt_low_density",
                "temperature (K)",
                "mu_JT (K Pa^-1)",
                mu_low_curve,
            ),
            Series::new(
                "mu_jt_exact",
                "temperature (K)",
                "mu_JT (K Pa^-1)",
                mu_exact_curve,
            ),
            Series::new(
                "throttling_outlet",
                "pressure (Pa)",
                "temperature (K)",
                outlet_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "adiabatic expansion T2 via (V1/V2)^(gamma-1)",
                &["PH-06-040"],
                (
                    Evidence::Analytic,
                    "T2 = T1 (V1/V2)^(gamma-1) for an ideal gas",
                ),
                t_exp.value(),
                t_exp_expected,
                1.0e-12,
            ),
            Check::relative(
                "adiabatic compression T2 via (V1/V2)^(gamma-1)",
                &["PH-06-041"],
                (
                    Evidence::Analytic,
                    "T2 = T1 (V1/V2)^(gamma-1) for an ideal gas",
                ),
                t_comp.value(),
                t_comp_expected,
                1.0e-12,
            ),
            Check::relative(
                "adiabatic work from pV integral",
                &["PH-06-040", "PH-06-041"],
                (
                    Evidence::Analytic,
                    "W = (p1V1 - p2V2)/(gamma-1) with p2V2 = p1V1 (V1/V2)^(gamma-1)",
                ),
                work.value(),
                work_expected,
                1.0e-12,
            ),
            Check::relative(
                "low-density Joule-Thomson coefficient limit at 1 Pa",
                &["PH-06-042"],
                (
                    Evidence::Analytic,
                    "exact van der Waals mu_JT approaches (2a/(RT)-b)/Cp at p -> 0",
                ),
                mu_exact_low_p.value(),
                mu_low_op.value(),
                0.05,
            ),
            Check::relative(
                "low-density inversion temperature 2a/(Rb)",
                &["PH-06-042"],
                (Evidence::Analytic, "T_inv = 2a/(R b)"),
                t_inv.value(),
                2.0 * jt_a / (GAS_CONSTANT * jt_b),
                1.0e-12,
            ),
            Check::absolute(
                "isenthalpic throttle enthalpy difference",
                &["PH-06-042"],
                (
                    Evidence::Invariant,
                    "H_m(T2,p2) = H_m(T1,p1) for throttling",
                ),
                h_diff,
                0.0,
                1.0e-6,
            ),
            Check::relative(
                "adiabatic temperature ratio read from decoded map at V2/V1 = 2, gamma = 1.4",
                &["PH-06-040", "PH-06-041"],
                (Evidence::Analytic, "T2/T1 = 2^(-(gamma-1)) = 2^-0.4"),
                ratio_pixel,
                ratio_expected,
                0.02,
            ),
        ],
        warnings: vec!["窒素の vdW 定数と C_p の既定値は代表値（原典未照合）".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-035 Peltier effect
// ---------------------------------------------------------------------------

fn peltier_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let seebeck = f64_of(p, "thermo.peltier.seebeck")?;
    let sigma = f64_of(p, "thermo.peltier.sigma")?;
    let kappa = f64_of(p, "thermo.peltier.kappa")?;
    let current = f64_of(p, "thermo.peltier.current")?;
    let cold = f64_of(p, "thermo.peltier.cold_temperature")?;
    let delta_t = f64_of(p, "thermo.peltier.delta_t")?;
    let area = f64_of(p, "thermo.peltier.area")?;
    let length = f64_of(p, "thermo.peltier.length")?;

    let props = Properties {
        seebeck: SeebeckCoefficient::new(seebeck),
        electrical_conductivity: ElectricalConductivity::new(sigma),
        thermal_conductivity: ThermalConductivity::new(kappa),
    };
    let element = ThermoelectricElement {
        properties: props,
        geometry: ElementGeometry {
            length: Length::new(length),
            area: Area::new(area),
        },
    };
    let t_c = Temperature::new(cold);
    let t_h = Temperature::new(cold + delta_t);

    let mut pi_curve = Vec::new();
    for i in 0..=40 {
        let t = 250.0 + 250.0 * i as f64 / 40.0;
        let pi = peltier_coefficient(SeebeckCoefficient::new(seebeck), Temperature::new(t))
            .map_err(echo_lab::lab_err)?;
        pi_curve.push((t, pi.value()));
    }
    let perf = element
        .cooler_performance(ElectricCurrent::new(current), t_h, t_c)
        .map_err(echo_lab::lab_err)?;
    let i_max = 2.0 * current.max(0.1);
    let mut cooler_curve = Vec::new();
    for i in 0..=60 {
        let ii = i_max * i as f64 / 60.0;
        let p = element
            .cooler_performance(ElectricCurrent::new(ii), t_h, t_c)
            .map_err(echo_lab::lab_err)?;
        cooler_curve.push((ii, p.cold_heat_rate.value()));
    }

    // Image: cold heat rate vs current curve replicated in 2D.
    let q_min = cooler_curve
        .iter()
        .map(|v| v.1)
        .fold(f64::INFINITY, f64::min);
    let q_max = cooler_curve
        .iter()
        .map(|v| v.1)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let ii = i_max * ix as f64 / (N_PIX - 1) as f64;
            let p = element
                .cooler_performance(ElectricCurrent::new(ii), t_h, t_c)
                .map_err(echo_lab::lab_err)?;
            field[iy * N_PIX + ix] = p.cold_heat_rate.value();
        }
    }
    let image = false_image(
        "cooler_cold_heat",
        "ペルチェ素子の冷端吸熱量 Q_c(I)（横軸 電流 0..2I、範囲 Qmin..Qmax W、暗→明）",
        field,
        (q_min, q_max),
    )?;

    let q_pixel =
        q_min + (q_max - q_min) * decode_bilinear(&image, (current / i_max).clamp(0.0, 1.0), 0.5);
    let q_expected = perf.cold_heat_rate.value();

    let mu_flux = transport_fluxes(
        &props,
        t_h,
        TemperatureGradient::new(0.0),
        TeElectricField::new(1.0),
    )
    .map_err(echo_lab::lab_err)?;
    let pi =
        peltier_coefficient(SeebeckCoefficient::new(seebeck), t_h).map_err(echo_lab::lab_err)?;
    let r_elec = length / (sigma * area);
    let g_therm = kappa * area / length;
    let q_c_formula =
        seebeck * current * cold - 0.5 * current * current * r_elec - g_therm * delta_t;
    let q_balance =
        perf.hot_heat_rate.value() - perf.cold_heat_rate.value() - perf.electrical_power.value();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "peltier_coefficient",
                "temperature (K)",
                "Pi = S T (V)",
                pi_curve,
            ),
            Series::new("cold_heat_rate", "current (A)", "Q_c (W)", cooler_curve),
        ],
        checks: vec![
            Check::relative(
                "Kelvin relation Pi = S T",
                &["PH-06-035"],
                (
                    Evidence::Analytic,
                    "Peltier coefficient equals Seebeck coefficient times absolute temperature",
                ),
                pi.value(),
                seebeck * t_h.value(),
                1.0e-12,
            ),
            Check::absolute(
                "open-circuit heat flux relation q = Pi J",
                &["PH-06-035"],
                (
                    Evidence::Invariant,
                    "with E = S grad T the heat flux equals Pi J (pure Peltier)",
                ),
                mu_flux.heat_flux.value() - pi.value() * mu_flux.current_density.value(),
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "cooler cold heat rate vs analytic formula",
                &["PH-06-035"],
                (
                    Evidence::Analytic,
                    "Q_c = S I T_c - I^2 R/2 - K(T_h - T_c) with R = L/(sigma A), K = kappa A/L",
                ),
                perf.cold_heat_rate.value(),
                q_c_formula,
                1.0e-10,
            ),
            Check::absolute(
                "cooler energy balance P = Q_h - Q_c",
                &["PH-06-035"],
                (
                    Evidence::Invariant,
                    "electrical power equals hot heat rate minus cold heat rate",
                ),
                q_balance,
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "cold heat rate at operating current read from decoded image",
                &["PH-06-035"],
                (
                    Evidence::Analytic,
                    "bilinear decoded Q_c(I) compared with the element model",
                ),
                q_pixel,
                q_expected,
                0.05,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-043 boiling regime transition
// ---------------------------------------------------------------------------

fn boiling_regime_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let superheat = f64_of(p, "thermo.boiling.superheat")?;
    let latent = f64_of(p, "thermo.boiling.latent_heat")?;
    let sigma = f64_of(p, "thermo.boiling.surface_tension")?;
    let csf = f64_of(p, "thermo.boiling.rohsenow_csf")?;
    let emiss = f64_of(p, "thermo.boiling.emissivity")?;

    let fluid = BoilingFluid {
        liquid_density: Density::new(957.9),
        vapor_density: Density::new(0.598),
        liquid_thermal_conductivity: Conductivity::new(0.679),
        vapor_thermal_conductivity: Conductivity::new(0.025),
        liquid_viscosity: DynamicViscosity::new(2.82e-4),
        vapor_viscosity: DynamicViscosity::new(1.23e-5),
        liquid_specific_heat: WaterSpecificHeat::new(4216.0),
        vapor_specific_heat: WaterSpecificHeat::new(2080.0),
        latent_heat: WaterSpecificEnergy::new(latent),
        surface_tension: SurfaceTension::new(sigma),
        thermal_expansion: crate::boiling::ExpansionCoefficient::new(7.5e-4),
        saturation_temperature: Temperature::new(373.12),
    };
    let surface = HeatedSurface {
        characteristic_length: Length::new(0.1),
        emissivity: emiss,
        natural_convection_coefficient: 0.54,
        natural_convection_exponent: 0.25,
        rohsenow_csf: csf,
        rohsenow_pr_exponent: 1.0,
        bromley_coefficient: 0.62,
        bromley_vapor_heat_fraction: 0.4,
        radiation_factor: 0.75,
    };
    let constants = BoilingConstants {
        gravity: Acceleration::new(9.80665),
        zuber_chf_coefficient: PI / 24.0,
        zuber_min_coefficient: 0.09,
        stefan_boltzmann: 5.670_374_419e-8,
    };
    let model = crate::boiling::curve::BoilingModel {
        fluid,
        surface,
        constants,
    };
    let curve = BoilingCurve::new(model).map_err(echo_lab::lab_err)?;
    let leid = curve.leidenfrost_superheat().value().max(1.0);
    let dt_max = 1.15 * leid;

    let mut q_curve = Vec::new();
    for i in 0..=60 {
        let dt = dt_max * i as f64 / 60.0;
        let state = curve
            .state_at_superheat(Temperature::new(dt))
            .map_err(echo_lab::lab_err)?;
        q_curve.push((dt, state.heat_flux.value()));
    }
    let mut operating = Vec::new();
    for i in 0..=10 {
        let dt = superheat * (0.5 + i as f64 / 20.0);
        let state = curve
            .state_at_superheat(Temperature::new(dt))
            .map_err(echo_lab::lab_err)?;
        operating.push((dt, state.heat_flux.value()));
    }

    let log_q: Vec<f64> = q_curve.iter().map(|v| v.1.max(1.0).log10()).collect();
    let lo = log_q.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let hi = log_q.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let idx = ((ix as f64 / (N_PIX - 1) as f64) * 60.0).round() as usize;
            field[iy * N_PIX + ix] = log_q[idx];
        }
    }
    let image = false_image(
        "boiling_curve",
        "沸騰曲線 log10(q/W m^-2)（横軸 過熱度 0..1.15ΔT_leid、範囲 log q min..max、暗→明）",
        field,
        (lo, hi),
    )?;

    // Pixel read-back of the CHF superheat (maximum of q).
    let row = N_PIX / 2;
    let mut best_col = 0usize;
    let mut best_v = -1.0_f64;
    for ix in 0..N_PIX {
        let v = decode_pixel(&image, ix, row);
        if v > best_v {
            best_v = v;
            best_col = ix;
        }
    }
    let chf_dt_pixel = dt_max * best_col as f64 / (N_PIX - 1) as f64;

    let chf_formula =
        (PI / 24.0) * latent * (sigma * 9.80665 * (957.9 - 0.598)).powf(0.25) * 0.598_f64.sqrt();
    let chf_model = zuber_chf(&fluid, &constants).map_err(echo_lab::lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("boiling_curve", "superheat (K)", "q (W m^-2)", q_curve),
            Series::new("operating_path", "superheat (K)", "q (W m^-2)", operating),
        ],
        checks: vec![
            Check::relative(
                "Zuber CHF from correlation functions vs manual formula",
                &["PH-06-043"],
                (
                    Evidence::Analytic,
                    "q_chf = (pi/24) h_fg [sigma g (rho_l-rho_v)]^(1/4) rho_v^(1/2)",
                ),
                chf_model.value(),
                chf_formula,
                1.0e-12,
            ),
            Check::relative(
                "CHF superheat read from decoded boiling-curve image",
                &["PH-06-043"],
                (
                    Evidence::Analytic,
                    "maximum heat flux of the temperature-controlled Nukiyama curve",
                ),
                chf_dt_pixel,
                curve.chf_superheat().value(),
                0.06,
            ),
        ],
        warnings: vec!["沸騰相関式の係数と水の物性は代表値（原典未照合）".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-044 / 045 supersaturation and condensation
// ---------------------------------------------------------------------------

fn humid_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let t_air = temp_of(p, "thermo.humid.air_temperature")?;
    let rh = f64_of(p, "thermo.humid.relative_humidity")?;
    let pressure = Pressure::new(f64_of(p, "thermo.humid.pressure")?);
    let t_inner = temp_of(p, "thermo.humid.inner_temperature")?;
    let thickness = len_of(p, "thermo.humid.wall_thickness")?;
    let k_wall = f64_of(p, "thermo.humid.wall_conductivity")?;
    let height = len_of(p, "thermo.humid.height")?;
    let t_rad = temp_of(p, "thermo.humid.radiant_temperature")?;
    let wall_eps = f64_of(p, "thermo.humid.emissivity")?;

    let air = MoistAir::new(t_air, pressure, rh).map_err(echo_lab::lab_err)?;
    let e = air.vapour_pressure().map_err(echo_lab::lab_err)?;
    let dew = air.dew_point().map_err(echo_lab::lab_err)?;

    let t_lo = (t_air.value() - 40.0).max(273.16);
    let t_hi = (t_air.value() + 10.0).min(640.0);
    let mut s_curve = Vec::new();
    for i in 0..=60 {
        let t = t_lo + (t_hi - t_lo) * i as f64 / 60.0;
        let ps = saturation::saturation_pressure(Temperature::new(t))
            .map_err(echo_lab::lab_err)?
            .value();
        s_curve.push((t, e.value() / ps));
    }

    let field: Vec<f64> = (0..N_PIX * N_PIX)
        .map(|idx| {
            let ix = idx % N_PIX;
            let t = t_lo + (t_hi - t_lo) * ix as f64 / (N_PIX - 1) as f64;
            e.value()
                / saturation::saturation_pressure(Temperature::new(t))
                    .map_err(echo_lab::lab_err)
                    .map(|p| p.value())
                    .unwrap_or(1.0e30)
        })
        .collect();
    let s_max = field.iter().copied().fold(1.0_f64, f64::max);
    let image = false_image(
        "supersaturation_map",
        "過飽和度 S = e / p_sat(T)（横軸 T 273..T_air+10 K、範囲 0..Smax、暗→明）",
        field,
        (0.0, s_max),
    )?;

    // Pixel read-back: crossing S = 1 gives the dew point.
    let target = 1.0 / s_max;
    let row = N_PIX / 2;
    let mut t_dew_pixel = t_hi;
    for ix in 1..N_PIX {
        let a = decode_pixel(&image, ix - 1, row);
        let b = decode_pixel(&image, ix, row);
        if a >= target && b < target {
            let frac = (a - target) / (a - b);
            let col = ix as f64 - 1.0 + frac.clamp(0.0, 1.0);
            t_dew_pixel = t_lo + (t_hi - t_lo) * col / (N_PIX - 1) as f64;
            break;
        }
    }
    let s_at_dew = e.value()
        / saturation::saturation_pressure(dew)
            .map_err(echo_lab::lab_err)?
            .value();

    let wall = CondensingWall {
        height,
        thickness,
        conductivity: Conductivity::new(k_wall),
        emissivity: wall_eps,
        inner_temperature: t_inner,
        radiant_temperature: t_rad,
    };
    let balance = solve_surface_balance(&air, &wall).map_err(echo_lab::lab_err)?;
    let mut cond_curve = Vec::new();
    let lo = (t_inner.value() - 5.0).max(274.0);
    let hi = (t_inner.value() + 5.0)
        .min(t_air.value() - 1.0)
        .max(lo + 0.5);
    for i in 0..=12 {
        let t = lo + (hi - lo) * i as f64 / 12.0;
        let w = CondensingWall {
            inner_temperature: Temperature::new(t),
            ..wall
        };
        if let Ok(b) = solve_surface_balance(&air, &w) {
            cond_curve.push((t, b.condensation_rate.value()));
        }
    }
    let h_fg = crate::water::phase::vaporization_enthalpy(balance.surface_temperature)
        .map_err(echo_lab::lab_err)?
        .value();
    let latent_expected = balance.condensation_rate.value() * h_fg;
    let latent_ratio = balance.latent_flux.value() / latent_expected;
    let residual = balance.residual.value().abs();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "supersaturation",
                "temperature (K)",
                "S = e / p_sat(T)",
                s_curve,
            ),
            Series::new(
                "condensation_rate",
                "inner temperature (K)",
                "m_dot'' (kg m^-2 s^-1)",
                cond_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "supersaturation at the dew point is 1",
                &["PH-06-044"],
                (
                    Evidence::Analytic,
                    "dew point solves p_sat(T_d) = e, so S(T_d) = 1",
                ),
                s_at_dew,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "dew point read from decoded supersaturation crossing S=1",
                &["PH-06-044"],
                (
                    Evidence::Analytic,
                    "temperature where e/p_sat(T) crosses 1 in the decoded map",
                ),
                t_dew_pixel,
                dew.value(),
                0.005,
            ),
            Check::absolute(
                "wall surface energy balance residual",
                &["PH-06-045"],
                (
                    Evidence::Invariant,
                    "sensible + radiative + latent - conducted = 0 at the solved surface temperature",
                ),
                residual,
                0.0,
                1.0e-5,
            ),
            Check::relative(
                "latent heat flux / (condensation rate * h_fg(T_s))",
                &["PH-06-045"],
                (
                    Evidence::Analytic,
                    "latent_flux = condensation_rate * vaporization_enthalpy(T_s)",
                ),
                latent_ratio,
                1.0,
                1.0e-9,
            ),
        ],
        warnings: vec!["湿り空気の物性と相関式は文献の代表値（原典未照合）".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-048 / 049 / 051 / 052 microstructure
// ---------------------------------------------------------------------------

fn microstructure_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let omega = f64_of(p, "thermo.micro.undercooling")?;
    let partition = f64_of(p, "thermo.micro.partition")?;
    let c0 = f64_of(p, "thermo.micro.initial_composition")?;
    let mobility = f64_of(p, "thermo.micro.ch_mobility")?;
    let kappa = f64_of(p, "thermo.micro.ch_kappa")?;
    let ripen_rate = f64_of(p, "thermo.micro.ripen_rate")?;

    let mut iv_curve = Vec::new();
    for i in 0..=60 {
        let pval = 0.01 * 100.0_f64.powf(3.0 * i as f64 / 60.0);
        let u = undercooling(Dimensionless::new(pval));
        iv_curve.push((pval, u.value()));
    }
    let op_small = (0.9 * omega).clamp(0.05, 0.95);
    let p_small = peclet_from_undercooling(Dimensionless::new(op_small))
        .map_err(|e| LabError(format!("Ivantsov: {e:?}")))?;
    let p_op = peclet_from_undercooling(Dimensionless::new(omega))
        .map_err(|e| LabError(format!("Ivantsov: {e:?}")))?;
    let iv_op = vec![(op_small, p_small.value()), (omega, p_op.value())];

    let mut seg_curve = Vec::new();
    for i in 0..=50 {
        let f_s = 0.01 + 0.94 * i as f64 / 50.0;
        let lever = crate::phase_field::segregation::lever_rule_solid(
            Dimensionless::new(partition),
            Dimensionless::new(c0),
            Dimensionless::new(f_s),
        )
        .map_err(|e| LabError(format!("segregation: {e:?}")))?;
        let scheil = scheil_solid(
            Dimensionless::new(partition),
            Dimensionless::new(c0),
            Dimensionless::new(f_s),
        )
        .map_err(|e| LabError(format!("segregation: {e:?}")))?;
        seg_curve.push((f_s, scheil.value()));
        seg_curve.push((f_s + 0.005, lever.value()));
    }
    let scheil_num = scheil_solid_numerical(
        Dimensionless::new(partition),
        Dimensionless::new(c0),
        Dimensionless::new(0.7),
        400,
    )
    .map_err(|e| LabError(format!("segregation: {e:?}")))?;
    let scheil_closed = scheil_solid(
        Dimensionless::new(partition),
        Dimensionless::new(c0),
        Dimensionless::new(0.7),
    )
    .map_err(|e| LabError(format!("segregation: {e:?}")))?;

    // Cahn–Hilliard single mode on 64 cells.
    let n = 64usize;
    let dx = 2.0 * PI / n as f64;
    let ch_params = CahnHilliardParams {
        dx: Length::new(dx),
        mobility: Dimensionless::new(mobility),
        kappa: Dimensionless::new(kappa),
        barrier_height: Dimensionless::new(1.0),
    };
    let initial: Vec<f64> = (0..n).map(|i| 0.02 * (5.0 * i as f64 * dx).cos()).collect();
    let mut ch = CahnHilliard::new(n, 1, ch_params, initial)
        .map_err(|e| LabError(format!("Cahn-Hilliard: {e:?}")))?;
    let mass0 = ch.total_mass();
    let fe0 = ch.free_energy();
    // Semi-implicit steps with stabilization 2h; keep a moderate number of steps.
    for _ in 0..6 {
        ch.step_semi_implicit(Time::new(0.01), 2.0)
            .map_err(|e| LabError(format!("Cahn-Hilliard: {e:?}")))?;
    }
    let mass_drift = (ch.total_mass() - mass0).abs();
    let fe1 = ch.free_energy();
    if fe1 > fe0 + 1.0e-12 {
        return Err(LabError(format!(
            "Cahn-Hilliard free energy increased: {fe0} -> {fe1}"
        )));
    }
    let comp = ch.composition();
    let cmax = comp.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0e-6);
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let ci = ix * n / N_PIX;
            field[iy * N_PIX + ix] = comp[ci];
        }
    }
    let image = false_image(
        "spinodal_pattern",
        "Cahn–Hilliard 組成場 c（青=低、黄=高、範囲 ±max|c|、モード m=5）",
        field,
        (-cmax, cmax),
    )?;

    // Pixel read-back: count positive lobes along a row (expected 5).
    let row = N_PIX / 2;
    let mut prev_pos = decode_pixel(&image, N_PIX - 1, row) > 0.5;
    let mut lobes = 0usize;
    for ix in 0..N_PIX {
        let pos = decode_pixel(&image, ix, row) > 0.5;
        if pos && !prev_pos {
            lobes += 1;
        }
        prev_pos = pos;
    }

    // Ostwald ripening ensemble.
    let radii: Vec<f64> = (0..80)
        .map(|i| 1.0 + 0.02 * (i as f64 * 0.7).sin())
        .collect();
    let mut ens = RipeningEnsemble::new(radii, ripen_rate)
        .map_err(|e| LabError(format!("ripening: {e:?}")))?;
    let volume0 = ens.initial_volume();
    let mean0 = ens.mean_radius();
    let mut rip_curve = vec![(0.0, mean0)];
    for _ in 0..200 {
        let dt = 10.0 * ens.stable_step();
        ens.step(dt);
        rip_curve.push((ens.time(), ens.mean_radius()));
    }
    let volume1 = ens.total_volume();

    // Checks.
    let iv_model = undercooling(Dimensionless::new(1.0));
    let iv_expected = PI.sqrt() * 1.0_f64.exp() * erfc_numeric(1.0);

    // Scheil mass balance integral: integral_0^fs C_s df + (1-fs) C_l = C0.
    let f_end = 0.7_f64;
    let n_int = 4000usize;
    let df = f_end / n_int as f64;
    let cs_at = |f: f64| -> Result<f64, LabError> {
        scheil_solid(
            Dimensionless::new(partition),
            Dimensionless::new(c0),
            Dimensionless::new(f),
        )
        .map(|q| q.value())
        .map_err(|e| LabError(format!("segregation: {e:?}")))
    };
    let mut integ = cs_at(0.0)? + cs_at(f_end)?;
    for i in 1..n_int {
        let f = i as f64 * df;
        let w = if i % 2 == 0 { 2.0 } else { 4.0 };
        integ += w * cs_at(f)?;
    }
    let solid_total = integ * df / 3.0;
    let scheil_end = cs_at(f_end)?;
    let liquid_comp = scheil_end / partition;
    let solute_total = solid_total + (1.0 - f_end) * liquid_comp;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("ivantsov", "Peclet P", "Omega(P)", iv_curve),
            Series::new("operating_peclet", "undercooling Omega", "Peclet P", iv_op),
            Series::new("solid_composition", "solid fraction", "C_s", seg_curve),
            Series::new("ripening_mean_radius", "time", "mean radius", rip_curve),
        ],
        checks: vec![
            Check::relative(
                "Ivantsov Omega(1) vs numerical erfc integral",
                &["PH-06-048"],
                (
                    Evidence::Convergence,
                    "Omega(P) = sqrt(pi P) e^P erfc(sqrt(P)); erfc by Simpson integration of the Gaussian tail",
                ),
                iv_model.value(),
                iv_expected,
                1.0e-4,
            ),
            Check::absolute(
                "Scheil closed-form vs RK4 liquid balance",
                &["PH-06-049"],
                (
                    Evidence::Convergence,
                    "scheil_solid_numerical integrates dC_l/df = -(k-1) C_l/(1-f) by RK4",
                ),
                scheil_num.value(),
                scheil_closed.value(),
                1.0e-6,
            ),
            Check::relative(
                "Scheil solute mass balance integral C_s df + (1-f) C_l",
                &["PH-06-049"],
                (
                    Evidence::Invariant,
                    "total solute equals C0 when C_s = k C_l and C_l = C0 (1-f)^(k-1)",
                ),
                solute_total,
                c0,
                1.0e-4,
            ),
            Check::absolute(
                "Cahn-Hilliard total mass drift",
                &["PH-06-051"],
                (
                    Evidence::Invariant,
                    "flux-form periodic Cahn-Hilliard conserves total composition",
                ),
                mass_drift,
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "Cahn-Hilliard mode wavelength read from decoded image lobes",
                &["PH-06-051"],
                (
                    Evidence::Analytic,
                    "initial mode m=5 gives 5 positive lobes and wavelength 2 pi / 5",
                ),
                if lobes > 0 {
                    2.0 * PI / lobes as f64
                } else {
                    0.0
                },
                2.0 * PI / 5.0,
                0.02,
            ),
            Check::relative(
                "Ostwald ripening total volume conservation",
                &["PH-06-052"],
                (
                    Evidence::Invariant,
                    "LSW total particle volume sum R^3 is conserved",
                ),
                volume1,
                volume0,
                0.05,
            ),
        ],
        warnings: vec![
            "微細組織の材料値は代表例（原典未照合）、オストワルド熟成の後期指数は既知のずれあり"
                .into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-054 water density anomaly
// ---------------------------------------------------------------------------

fn water_anomaly_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let pressure = Pressure::new(f64_of(p, "thermo.water_anomaly.pressure")?);
    let t_ref = temp_of(p, "thermo.water_anomaly.temperature")?;
    let lo = (t_ref.value() - 5.0).max(273.16);
    let hi = (t_ref.value() + 5.0).min(283.15);
    let mut rho_curve = Vec::new();
    for i in 0..=60 {
        let t = lo + (hi - lo) * i as f64 / 60.0;
        let rho = liquid::properties(Temperature::new(t), pressure)
            .map_err(echo_lab::lab_err)?
            .density
            .value();
        rho_curve.push((t, rho));
    }
    let t_low = 273.16_f64;
    let t_high = 283.15_f64;
    let mut field_vals = Vec::with_capacity(N_PIX);
    for ix in 0..N_PIX {
        let t = t_low + (t_high - t_low) * ix as f64 / (N_PIX - 1) as f64;
        let rho = liquid::properties(Temperature::new(t), pressure)
            .map_err(echo_lab::lab_err)?
            .density
            .value();
        field_vals.push(rho);
    }
    let rho_min = field_vals.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let rho_max = field_vals.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            field[iy * N_PIX + ix] = field_vals[ix];
        }
    }
    let image = false_image(
        "water_density_curve",
        "水の密度 ρ(T)（横軸 273.16..283.15 K、範囲 ρmin..ρmax、暗→明。明るさ最大が密度最大）",
        field,
        (rho_min - 1.0, rho_max + 1.0),
    )?;

    let row = N_PIX / 2;
    let mut best_col = 0usize;
    let mut best_v = -1.0_f64;
    for ix in 0..N_PIX {
        let v = decode_pixel(&image, ix, row);
        if v > best_v {
            best_v = v;
            best_col = ix;
        }
    }
    let t_max_pixel = t_low + (t_high - t_low) * best_col as f64 / (N_PIX - 1) as f64;
    let t_max_model =
        crate::water::phase::density_maximum_temperature(pressure).map_err(echo_lab::lab_err)?;
    let rho_max_model = liquid::properties(t_max_model, pressure)
        .map_err(echo_lab::lab_err)?
        .density
        .value();

    let t_melt = Temperature::new(273.15);
    let rho_w = liquid::properties(t_melt, pressure)
        .map_err(echo_lab::lab_err)?
        .density
        .value();
    let rho_i = crate::water::ice::properties(t_melt, pressure)
        .map_err(echo_lab::lab_err)?
        .density
        .value();
    let float_fraction = 1.0 - rho_i / rho_w;

    let mut tmax_curve = Vec::new();
    for i in 0..=20 {
        let pr = 50_000.0 + 150_000.0 * i as f64 / 20.0;
        let tm = crate::water::phase::density_maximum_temperature(Pressure::new(pr))
            .map_err(echo_lab::lab_err)?;
        tmax_curve.push((pr, tm.value()));
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "density_vs_temperature",
                "temperature (K)",
                "density (kg m^-3)",
                rho_curve,
            ),
            Series::new(
                "max_density_temperature",
                "pressure (Pa)",
                "T_max (K)",
                tmax_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "temperature of maximum density at 1 atm vs 277.13 K",
                &["PH-06-054"],
                (
                    Evidence::Measured,
                    "IAPWS-95 maximum density near 3.98 C = 277.13 K (original table unverified)",
                ),
                t_max_model.value(),
                277.13,
                0.001,
            ),
            Check::relative(
                "maximum density at 1 atm vs 999.97 kg/m^3",
                &["PH-06-054"],
                (
                    Evidence::Measured,
                    "IAPWS-95 maximum density about 999.97 kg/m^3 (original table unverified)",
                ),
                rho_max_model,
                999.97,
                0.001,
            ),
            Check::absolute(
                "floating ice fraction 1 - rho_ice / rho_water",
                &["PH-06-054"],
                (
                    Evidence::Measured,
                    "ice and water density ratio gives about 8.3 % above water (unverified)",
                ),
                float_fraction,
                0.083,
                0.01,
            ),
            Check::absolute(
                "temperature of maximum density read from decoded image",
                &["PH-06-054"],
                (
                    Evidence::Analytic,
                    "peak column of the decoded density curve on 273.16..283.15 K",
                ),
                t_max_pixel,
                t_max_model.value(),
                0.15,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-056 radiative cooling
// ---------------------------------------------------------------------------

fn radiative_cooling_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let eps = f64_of(p, "thermo.radcool.emissivity")?;
    let t_surface = f64_of(p, "thermo.radcool.surface_temperature")?;
    let t_sky = f64_of(p, "thermo.radcool.sky_temperature")?;
    let heat_cap = f64_of(p, "thermo.radcool.heat_capacity")?;
    let sigma = f64_of(p, "const.sigma_SB")?;
    let area = 1.0_f64;

    let tau = heat_cap / (4.0 * eps * sigma * t_sky.max(1.0).powi(3));
    let t_max = 5.0 * tau;
    let steps = 400usize;
    let h = t_max / steps as f64;
    let mut ts = t_surface;
    let mut dense = Vec::with_capacity(steps + 1);
    dense.push((0.0, ts));
    for i in 0..steps {
        let f = |t: f64| -radiative_net(eps, area, t, t_sky, sigma) / heat_cap;
        let k1 = f(ts);
        let k2 = f(ts + 0.5 * h * k1);
        let k3 = f(ts + 0.5 * h * k2);
        let k4 = f(ts + h * k3);
        ts += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        dense.push(((i + 1) as f64 * h, ts));
    }
    let stride = (dense.len() / 80).max(1);
    let series_points: Vec<(f64, f64)> =
        dense.iter().step_by(stride).map(|&(t, v)| (t, v)).collect();

    let t_min_field = t_sky - 1.0;
    let t_max_field = t_surface + 1.0;
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let frac = ix as f64 / (N_PIX - 1) as f64;
            let idx_f = frac * steps as f64;
            let i0 = (idx_f.floor() as usize).min(steps - 1);
            let f = idx_f - i0 as f64;
            let t = dense[i0].1 * (1.0 - f) + dense[i0 + 1].1 * f;
            field[iy * N_PIX + ix] = t;
        }
    }
    let image = false_image(
        "radiative_cooling_curve",
        "放射冷却の表面温度 T(t)（横軸 0..5τ、範囲 T_sky-1..T_s+1 K、暗→明）",
        field,
        (t_min_field, t_max_field),
    )?;

    let t_end_pixel = t_min_field + (t_max_field - t_min_field) * decode_bilinear(&image, 1.0, 0.5);

    // Independent energy balance: C (T_end - T_start) = - integral P_rad dt.
    let mut integ = 0.0;
    let p_at = |t: f64| radiative_net(eps, area, t, t_sky, sigma);
    integ += p_at(dense[0].1) + p_at(dense[steps].1);
    for (i, &(_, t)) in dense.iter().enumerate().skip(1).take(steps - 1) {
        let w = if i % 2 == 0 { 2.0 } else { 4.0 };
        integ += w * p_at(t);
    }
    let energy_released = integ * h / 3.0;
    let capacity_change = -heat_cap * (dense[steps].1 - t_surface);

    let zero_flux = radiative_net(eps, area, t_sky, t_sky, sigma);
    let derivative = {
        let t = 0.5 * (t_surface + t_sky);
        let dt = 1.0e-3;
        (p_at(t + dt) - p_at(t - dt)) / (2.0 * dt)
    };
    let derivative_expected = 4.0 * eps * sigma * area * (0.5 * (t_surface + t_sky)).powi(3);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "cooling_curve",
            "time (s)",
            "surface temperature (K)",
            series_points,
        )],
        checks: vec![
            Check::absolute(
                "net radiative power when T_surface = T_sky",
                &["PH-06-056"],
                (
                    Evidence::Invariant,
                    "P_rad = eps sigma A (T_s^4 - T_sky^4) vanishes at equilibrium",
                ),
                zero_flux,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "radiative cooling energy balance C Delta T vs -integral P dt",
                &["PH-06-056"],
                (
                    Evidence::Convergence,
                    "Simpson integral of P_rad(t) over the RK4 cooling curve equals the heat capacity loss",
                ),
                energy_released,
                capacity_change,
                1.0e-4,
            ),
            Check::relative(
                "radiative conductance dP/dT = 4 eps sigma A T^3",
                &["PH-06-056"],
                (
                    Evidence::Analytic,
                    "central difference of the radiative power compared with 4 eps sigma A T^3",
                ),
                derivative,
                derivative_expected,
                1.0e-8,
            ),
            Check::relative(
                "surface temperature at 5 tau read from decoded cooling image vs T_sky",
                &["PH-06-056"],
                (
                    Evidence::Analytic,
                    "T(t) approaches T_sky; at t = 5 tau it is within about 1 K for these parameters",
                ),
                t_end_pixel,
                t_sky,
                0.02,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-061 fluctuation theorem
// ---------------------------------------------------------------------------

fn fluctuation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let temp = temp_of(p, "thermo.fluct.temperature")?;
    let ki = f64_of(p, "thermo.fluct.stiffness_initial")?;
    let kf = f64_of(p, "thermo.fluct.stiffness_final")?;
    let n_traj = (f64_of(p, "thermo.fluct.trajectories")? as u32).clamp(100, 60000);

    let trap_i =
        HarmonicTrap::new(Stiffness::new(ki), Length::new(0.0)).map_err(echo_lab::lab_err)?;
    let trap_f =
        HarmonicTrap::new(Stiffness::new(kf), Length::new(0.0)).map_err(echo_lab::lab_err)?;
    let dynamics =
        OverdampedHarmonic::new(temp, DragCoefficient::new(1.0e-8)).map_err(echo_lab::lab_err)?;
    let works = dynamics
        .simulate_forward_work(&[trap_i, trap_f], Time::new(1.0e-6), n_traj, 0x5eed_0061)
        .map_err(echo_lab::lab_err)?;
    let estimate = jarzynski_estimate(&works, temp).map_err(echo_lab::lab_err)?;
    let df_model = harmonic_free_energy_difference(Stiffness::new(ki), Stiffness::new(kf), temp)
        .map_err(echo_lab::lab_err)?;

    let beta = 1.0 / (BOLTZMANN * temp.value());
    let u_vals: Vec<f64> = works.iter().map(|w| beta * w.value()).collect();
    let u_mean = u_vals.iter().sum::<f64>() / u_vals.len() as f64;
    let u_max = u_vals.iter().copied().fold(0.0_f64, f64::max).max(1.0e-6) * 1.05;
    let n_bins = N_PIX;
    let mut counts = vec![0.0_f64; n_bins];
    for &u in &u_vals {
        let bin = ((u / u_max) * (n_bins - 1) as f64).round() as usize;
        counts[bin.min(n_bins - 1)] += 1.0;
    }
    let max_count = counts.iter().copied().fold(1.0_f64, f64::max);
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            field[iy * N_PIX + ix] = counts[ix];
        }
    }
    let image = false_image(
        "work_histogram",
        "無次元仕事 u = beta W のヒストグラム（横軸 0..umax、縦軸同値、範囲 0..max count、暗→明）",
        field,
        (0.0, max_count),
    )?;

    // Pixel read-back: mean u from the decoded histogram.
    let row = N_PIX / 2;
    let mut sum_w = 0.0;
    let mut sum = 0.0;
    for ix in 0..N_PIX {
        let c = decode_pixel(&image, ix, row);
        let u_center = (ix as f64 + 0.5) / n_bins as f64 * u_max;
        sum_w += c * u_center;
        sum += c;
    }
    let u_mean_pixel = if sum > 0.0 { sum_w / sum } else { 0.0 };

    let df_expected = 0.5 * BOLTZMANN * temp.value() * (kf / ki).ln();

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "work_histogram",
            "dimensionless work beta W",
            "counts",
            u_vals.iter().map(|&u| (u, 1.0)).collect::<Vec<_>>(),
        )],
        checks: vec![
            Check::relative(
                "harmonic free-energy difference vs (1/2) k_B T ln(kf/ki)",
                &["PH-06-061"],
                (
                    Evidence::Analytic,
                    "harmonic partition function gives Delta F = (1/2) k_B T ln(kf/ki)",
                ),
                df_model.value(),
                df_expected,
                1.0e-12,
            ),
            Check::relative(
                "Jarzynski free-energy estimate vs analytic Delta F",
                &["PH-06-061"],
                (
                    Evidence::Convergence,
                    "sample mean of exp(-beta W) over equilibrium work trajectories compared with exp(-beta Delta F)",
                ),
                estimate.free_energy.value(),
                df_expected,
                0.05,
            ),
            Check::absolute(
                "mean dimensionless work read from decoded histogram",
                &["PH-06-061"],
                (
                    Evidence::Convergence,
                    "count-weighted bin centre mean of the decoded work histogram",
                ),
                u_mean_pixel,
                u_mean,
                0.05,
            ),
        ],
        warnings: vec!["トラップ剛性と軌道数は実験室の設定（未照合）".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "thermo.gas_transport",
            title: "マクスウェル・ボルツマン分布と平均自由行程",
            terms: &["PH-06-036", "PH-06-037"],
            params: &[
                "thermo.gas.temperature",
                "thermo.gas.pressure",
                "thermo.gas.diameter",
                "thermo.gas.molar_mass",
            ],
            run: gas_transport_lab,
        },
        Lab {
            id: "thermo.contact_resistance",
            title: "接触熱抵抗と界面温度跳び",
            terms: &["PH-06-038"],
            params: &[
                "thermo.contact.pressure",
                "thermo.contact.roughness",
                "thermo.contact.slope",
                "thermo.contact.hardness",
                "thermo.contact.delta_t",
            ],
            run: contact_resistance_lab,
        },
        Lab {
            id: "thermo.evaporative_cooling",
            title: "液滴の蒸発冷却と d² 則",
            terms: &["PH-06-039"],
            params: &[
                "thermo.evap.air_temperature",
                "thermo.evap.relative_humidity",
                "thermo.evap.pressure",
                "thermo.evap.droplet_radius",
            ],
            run: evaporative_cooling_lab,
        },
        Lab {
            id: "thermo.adiabatic_joule_thomson",
            title: "断熱膨張・圧縮とジュール・トムソン効果",
            terms: &["PH-06-040", "PH-06-041", "PH-06-042"],
            params: &[
                "thermo.adiabatic.gamma",
                "thermo.adiabatic.t1",
                "thermo.adiabatic.volume_ratio",
                "thermo.jt.a",
                "thermo.jt.b",
                "thermo.jt.cp",
                "thermo.jt.temperature",
                "thermo.jt.pressure_in",
                "thermo.jt.pressure_out",
            ],
            run: adiabatic_joule_thomson_lab,
        },
        Lab {
            id: "thermo.peltier_effect",
            title: "ペルチェ効果と冷却性能",
            terms: &["PH-06-035"],
            params: &[
                "thermo.peltier.seebeck",
                "thermo.peltier.sigma",
                "thermo.peltier.kappa",
                "thermo.peltier.current",
                "thermo.peltier.cold_temperature",
                "thermo.peltier.delta_t",
                "thermo.peltier.area",
                "thermo.peltier.length",
            ],
            run: peltier_lab,
        },
        Lab {
            id: "thermo.boiling_regime",
            title: "沸騰様式の遷移と沸騰曲線",
            terms: &["PH-06-043"],
            params: &[
                "thermo.boiling.superheat",
                "thermo.boiling.latent_heat",
                "thermo.boiling.surface_tension",
                "thermo.boiling.rohsenow_csf",
                "thermo.boiling.emissivity",
            ],
            run: boiling_regime_lab,
        },
        Lab {
            id: "thermo.humid_condensation",
            title: "過飽和と壁面結露",
            terms: &["PH-06-044", "PH-06-045"],
            params: &[
                "thermo.humid.air_temperature",
                "thermo.humid.relative_humidity",
                "thermo.humid.pressure",
                "thermo.humid.inner_temperature",
                "thermo.humid.wall_thickness",
                "thermo.humid.wall_conductivity",
                "thermo.humid.height",
                "thermo.humid.radiant_temperature",
                "thermo.humid.emissivity",
            ],
            run: humid_lab,
        },
        Lab {
            id: "thermo.microstructure",
            title: "デンドライト・偏析・スピノーダル分解・オストワルド熟成",
            terms: &["PH-06-048", "PH-06-049", "PH-06-051", "PH-06-052"],
            params: &[
                "thermo.micro.undercooling",
                "thermo.micro.partition",
                "thermo.micro.initial_composition",
                "thermo.micro.ch_mobility",
                "thermo.micro.ch_kappa",
                "thermo.micro.ripen_rate",
            ],
            run: microstructure_lab,
        },
        Lab {
            id: "thermo.water_density_anomaly",
            title: "水の密度異常と氷の浮力",
            terms: &["PH-06-054"],
            params: &[
                "thermo.water_anomaly.pressure",
                "thermo.water_anomaly.temperature",
            ],
            run: water_anomaly_lab,
        },
        Lab {
            id: "thermo.radiative_cooling",
            title: "晴天夜間の放射冷却",
            terms: &["PH-06-056"],
            params: &[
                "thermo.radcool.emissivity",
                "thermo.radcool.surface_temperature",
                "thermo.radcool.sky_temperature",
                "thermo.radcool.heat_capacity",
            ],
            run: radiative_cooling_lab,
        },
        Lab {
            id: "thermo.fluctuation_theorem",
            title: "調和トラップの Jarzynski 等式",
            terms: &["PH-06-061"],
            params: &[
                "thermo.fluct.temperature",
                "thermo.fluct.stiffness_initial",
                "thermo.fluct.stiffness_final",
                "thermo.fluct.trajectories",
            ],
            run: fluctuation_lab,
        },
    ]
}
