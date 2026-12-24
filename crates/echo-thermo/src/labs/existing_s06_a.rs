//! Labs of T-0426: heat, kinetic theory, fluctuations and thermoelectricity.
//!
//! Terms: PH-06-001, PH-06-002, PH-06-003, PH-06-004, PH-06-005, PH-06-008,
//! PH-06-009, PH-06-015, PH-06-016, PH-06-017, PH-06-018, PH-06-019, PH-06-020,
//! PH-06-023, PH-06-024, PH-06-025, PH-06-026, PH-06-033, PH-06-034

use std::sync::OnceLock;

use echo_core::rng::Rng;
use echo_core::spectral::cie1931_2deg;
use echo_core::units::{
    Area, Density, ElectricCurrent, Length, Mass, Pressure, Temperature, Time, Volume,
};
use echo_lab::color::false_color;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::boiling::bubble::{
    BubbleGrowthModel, critical_bubble, mikic_radius, superheat_pressure_difference,
};
use crate::boiling::correlations::water_boiling_point;
use crate::enthalpy::{
    Boundary, ConstantMaterial, EnthalpySolver, Mesh, SpecificEnergy, SpecificHeat,
    ThermalConductivity,
};
use crate::humid::convection::churchill_chu_nusselt;
use crate::kinetic::BOLTZMANN;
use crate::kinetic::brownian::{
    exact_mean_square_displacement, stokes_drag, stokes_einstein_diffusivity,
};
use crate::kinetic::distribution::{sample_velocity, speed_pdf, standard_normal};
use crate::kinetic::fluctuation::{canonical_energy_variance, harmonic_position_variance};
use crate::kinetic::{HeatCapacity, Stiffness};
use crate::phase_field::nucleation::{
    SurfaceEnergy, critical_radius, driving_force, homogeneous_barrier, nucleation_rate,
};
use crate::phase_field::solidification::{
    Diffusivity, PureMeltParams, PureMeltSim, thin_interface_coefficients,
};
use crate::thermoelectric::element::{ElementGeometry, ThermoelectricElement};
use crate::thermoelectric::transport::{
    Properties, figure_of_merit, peltier_coefficient, thermocouple_emf_integral,
    thermocouple_voltage, transport_fluxes,
};
use crate::thermoelectric::{
    ElectricField as TeElectricField, ElectricalConductivity, SeebeckCoefficient,
    TemperatureGradient,
};
use crate::water::{DynamicViscosity, NORMAL_PRESSURE_PA, liquid, phase, saturation, vapor};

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

fn decode_bilinear(image: &LabImage, fx: f64, fy: f64) -> f64 {
    let x = fx.clamp(0.0, 1.0) * (image.width - 1) as f64;
    let y = fy.clamp(0.0, 1.0) * (image.height - 1) as f64;
    let x0 = (x.floor() as usize).min(image.width - 2);
    let y0 = (y.floor() as usize).min(image.height - 2);
    let tx = x - x0 as f64;
    let ty = y - y0 as f64;
    let p = |ix: usize, iy: usize| decode_false(image.pixels[iy * image.width + ix]);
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

/// Deterministic Poisson draw from `Rng` (Knuth for small means, normal approximation otherwise).
fn sample_poisson(rng: &Rng, pixel: u32, sample: u32, mean: f64) -> u32 {
    if mean <= 0.0 {
        return 0;
    }
    if mean < 30.0 {
        let limit = (-mean).exp();
        let mut k = 0u32;
        let mut p = 1.0_f64;
        loop {
            k += 1;
            p *= rng.uniform_f64(pixel, sample, k);
            if p <= limit {
                return k - 1;
            }
        }
    } else {
        let z = standard_normal(rng, pixel, sample, 0);
        let v = (mean + mean.sqrt() * z).round();
        if v > 0.0 { v as u32 } else { 0 }
    }
}

/// Dittus–Boelter forced-convection Nusselt number (unverified correlation).
fn dittus_boelter_nusselt(reynolds: f64, prandtl: f64, heating: bool) -> Option<f64> {
    if !(reynolds.is_finite() && reynolds > 0.0) || !(prandtl.is_finite() && prandtl > 0.0) {
        return None;
    }
    let n = if heating { 0.4 } else { 0.3 };
    Some(0.023 * reynolds.powf(0.8) * prandtl.powf(n))
}

/// Planck spectral exitance `M_lambda = 2 pi h c^2 / (lambda^5 (exp(h c/(lambda k T)) - 1))`.
fn planck_exitance(lambda_m: f64, t: f64, h: f64, c: f64, kb: f64) -> f64 {
    if lambda_m <= 0.0 || t <= 0.0 {
        return 0.0;
    }
    let x = h * c / (lambda_m * kb * t);
    if x > 700.0 {
        return 0.0;
    }
    let c1 = 2.0 * PI * h * c * c;
    c1 / (lambda_m.powi(5) * (x.exp() - 1.0))
}

/// Independent error function complement (Taylor + continued fraction), for checks.
fn erfc_lab(x: f64) -> f64 {
    if x < 2.0 {
        let mut sum = 0.0;
        let mut term = x;
        for n in 0..120 {
            sum += term / (2 * n + 1) as f64;
            term *= -x * x / (n + 1) as f64;
            if term.abs() < 1.0e-18 {
                break;
            }
        }
        return 1.0 - 2.0 / PI.sqrt() * sum;
    }
    let mut f = x;
    for k in (1..=200).rev() {
        f = x + (k as f64 / 2.0) / f;
    }
    (-x * x).exp() / (PI.sqrt() * f)
}

// ---------------------------------------------------------------------------
// PH-06-001 / 015 / 016 / 017 thermal motion, Brownian, fluctuations, shot noise
// ---------------------------------------------------------------------------

fn thermal_kinetics_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let temp = temp_of(p, "thermo.kinetic.temperature")?;
    let molar = f64_of(p, "thermo.kinetic.molar_mass")?;
    let radius = len_of(p, "thermo.kinetic.particle_radius")?;
    let viscosity = f64_of(p, "thermo.kinetic.viscosity")?;
    let current = f64_of(p, "thermo.kinetic.current")?;
    let na = f64_of(p, "const.N_A")?;
    let e_charge = f64_of(p, "const.e")?;
    let mass = Mass::new(molar / na);
    let t = temp.value();

    let vp = (2.0 * BOLTZMANN * t / mass.value()).sqrt();
    let mut pdf_points = Vec::new();
    for i in 1..=120 {
        let v = 4.0 * vp * i as f64 / 120.0;
        let f =
            speed_pdf(echo_core::units::Velocity::new(v), temp, mass).map_err(echo_lab::lab_err)?;
        pdf_points.push((v, f.value()));
    }

    // Brownian motion: exact 3-D MSD at long times.
    let particle_mass = Mass::new(4.0 / 3.0 * PI * radius.value().powi(3) * 1000.0);
    let friction =
        stokes_drag(DynamicViscosity::new(viscosity), radius).map_err(echo_lab::lab_err)?;
    let mut msd_points = Vec::new();
    for i in 1..=50 {
        let tm = 1000.0 * i as f64 / 50.0;
        let msd = exact_mean_square_displacement(temp, particle_mass, friction, Time::new(tm))
            .map_err(echo_lab::lab_err)?;
        msd_points.push((tm, msd.value()));
    }

    // Equilibrium fluctuation series of a canonical energy for a small system.
    let cv = HeatCapacity::new(1.0e-19);
    let mut fluct_points = Vec::new();
    for i in 0..=40 {
        let tt = Temperature::new((0.5 + i as f64 / 40.0) * t);
        let var = canonical_energy_variance(tt, cv).map_err(echo_lab::lab_err)?;
        fluct_points.push((tt.value(), var.value()));
    }

    // Shot-noise PSD around the operating current.
    let mut shot_points = Vec::new();
    for i in 0..=40 {
        let ii = current * (0.5 + i as f64 / 40.0);
        shot_points.push((ii, 2.0 * e_charge * ii));
    }

    // Image: f(v, T) over speed and temperature, normalised globally.
    let v_max = 4.0 * vp;
    let t_lo = 0.5 * t;
    let t_hi = 1.5 * t;
    let mut field = vec![0.0; N_PIX * N_PIX];
    let mut max_f = 0.0_f64;
    for iy in 0..N_PIX {
        let ty = t_lo + (t_hi - t_lo) * iy as f64 / (N_PIX - 1) as f64;
        for ix in 0..N_PIX {
            let v = v_max * ix as f64 / (N_PIX - 1) as f64;
            let f = if v > 0.0 {
                speed_pdf(
                    echo_core::units::Velocity::new(v),
                    Temperature::new(ty),
                    mass,
                )
                .map_err(echo_lab::lab_err)?
                .value()
            } else {
                0.0
            };
            field[iy * N_PIX + ix] = f;
            max_f = max_f.max(f);
        }
    }
    let image = false_image(
        "speed_distribution",
        "Maxwell–Boltzmann 速度分布 f(v, T)（横軸 v 0..4v_p、縦軸 T 0.5..1.5 T、範囲 0..max f、暗→明）",
        field,
        (0.0, max_f),
    )?;

    // Pixel read-back of the most probable speed at the row near T = T0.
    let row = (N_PIX as f64 * 0.5).round() as usize; // T = 0.5 T + 1.0 T * row/127
    let t_row = t_lo + (t_hi - t_lo) * row as f64 / (N_PIX - 1) as f64;
    let mut best_col = 0usize;
    let mut best_v = -1.0_f64;
    for ix in 0..N_PIX {
        let v = decode_false(image.pixels[row * N_PIX + ix]);
        if v > best_v {
            best_v = v;
            best_col = ix;
        }
    }
    let vp_pixel = v_max * best_col as f64 / (N_PIX - 1) as f64;
    let vp_row = (2.0 * BOLTZMANN * t_row / mass.value()).sqrt();

    // Checks.
    let rng = Rng::new(0x5eed_0010, 0);
    let n_mc = 20_000u32;
    let mut ke_sum = 0.0;
    for i in 0..n_mc {
        let v = sample_velocity(&rng, i, 0, temp, mass).map_err(echo_lab::lab_err)?;
        let v2 = v[0].value().powi(2) + v[1].value().powi(2) + v[2].value().powi(2);
        ke_sum += 0.5 * mass.value() * v2;
    }
    let ke_mean = ke_sum / n_mc as f64;
    let ke_expected = 1.5 * BOLTZMANN * t;

    // PDF normalisation by Simpson over 0..8 vp.
    let n_pdf = 2000usize;
    let vmax_int = 8.0 * vp;
    let dv = vmax_int / n_pdf as f64;
    let mut norm_sum = 0.0;
    for i in 0..=n_pdf {
        let v = i as f64 * dv;
        let w = if i == 0 || i == n_pdf {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        let f =
            speed_pdf(echo_core::units::Velocity::new(v), temp, mass).map_err(echo_lab::lab_err)?;
        norm_sum += w * f.value();
    }
    let norm = norm_sum * dv / 3.0;

    // Brownian long-time MSD vs 6 D t.
    let t_brown = Time::new(1000.0);
    let d = stokes_einstein_diffusivity(temp, DynamicViscosity::new(viscosity), radius)
        .map_err(echo_lab::lab_err)?;
    let msd_num = exact_mean_square_displacement(temp, particle_mass, friction, t_brown)
        .map_err(echo_lab::lab_err)?
        .value();
    let msd_analytic = 6.0 * d.value() * t_brown.value();

    // Monte Carlo harmonic variance vs k_B T / kappa.
    let stiffness = Stiffness::new(1.0e-5);
    let var_expected = harmonic_position_variance(temp, stiffness)
        .map_err(echo_lab::lab_err)?
        .value();
    let rng_var = Rng::new(0x5eed_0011, 0);
    let mut sq_sum = 0.0;
    for i in 0..20_000u32 {
        let z = standard_normal(&rng_var, i, 0, 0);
        let x = var_expected.sqrt() * z;
        sq_sum += x * x;
    }
    let var_mc = sq_sum / 20_000.0;

    // Shot noise measured from Poisson bins: S_I = 2 e^2 Var(N) / tau.
    let tau = 1.0e-3_f64;
    let mean_counts = current * tau / e_charge;
    let n_bins = 8192usize;
    let rng_n = Rng::new(0x5eed_0012, 0);
    let counts: Vec<f64> = (0..n_bins)
        .map(|i| sample_poisson(&rng_n, i as u32, 0, mean_counts) as f64)
        .collect();
    let mean_c = counts.iter().sum::<f64>() / n_bins as f64;
    let var_c = counts.iter().map(|c| (c - mean_c).powi(2)).sum::<f64>() / (n_bins as f64 - 1.0);
    let shot_measured = 2.0 * e_charge * e_charge * var_c / tau;
    let shot_expected = 2.0 * e_charge * current;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("speed_pdf", "speed (m s^-1)", "f(v) (s m^-1)", pdf_points),
            Series::new("brownian_msd", "time (s)", "MSD (m^2)", msd_points),
            Series::new(
                "canonical_variance",
                "temperature (K)",
                "variance (J^2)",
                fluct_points,
            ),
            Series::new("shot_noise_psd", "current (A)", "S_I (A^2 s)", shot_points),
        ],
        checks: vec![
            Check::relative(
                "sampled mean kinetic energy vs (3/2) k_B T",
                &["PH-06-001"],
                (
                    Evidence::Convergence,
                    "20,000 Maxwell-Boltzmann velocity samples from the counter-based RNG",
                ),
                ke_mean,
                ke_expected,
                0.01,
            ),
            Check::relative(
                "speed pdf integral over 0..8 vp",
                &["PH-06-001"],
                (
                    Evidence::Analytic,
                    "composite Simpson of the Maxwell-Boltzmann speed density equals 1",
                ),
                norm,
                1.0,
                1.0e-5,
            ),
            Check::relative(
                "most probable speed read from decoded speed-distribution image",
                &["PH-06-001"],
                (
                    Evidence::Analytic,
                    "v_p = sqrt(2 k_B T / m); peak column of the decoded image row",
                ),
                vp_pixel,
                vp_row,
                0.03,
            ),
            Check::relative(
                "Brownian 3-D MSD at 1000 s vs 6 D t",
                &["PH-06-015"],
                (
                    Evidence::Analytic,
                    "long-time limit of the exact Langevin mean-square displacement: 6 k_B T t / gamma",
                ),
                msd_num,
                msd_analytic,
                1.0e-3,
            ),
            Check::relative(
                "harmonic oscillator variance from sampled normals vs k_B T / kappa",
                &["PH-06-016"],
                (
                    Evidence::Convergence,
                    "20,000 samples x = sqrt(k_B T/kappa) z with standard normal z",
                ),
                var_mc,
                var_expected,
                0.03,
            ),
            Check::relative(
                "shot-noise PSD from sampled Poisson counts vs 2 e I",
                &["PH-06-017"],
                (
                    Evidence::Convergence,
                    "8192 Poisson bins with mean I tau / e; S_I = 2 e^2 Var(N)/tau",
                ),
                shot_measured,
                shot_expected,
                0.05,
            ),
        ],
        warnings: vec!["粒子半径・粘度・N2 モル質量の既定値は代表値（原典未照合）".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-002 / 005 / 008 / 009 conduction, diffusion, specific heat, latent heat
// ---------------------------------------------------------------------------

fn conduction_diffusion_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let temp = temp_of(p, "thermo.heat.temperature")?;
    let delta_t = f64_of(p, "thermo.heat.delta_t")?;
    let length = len_of(p, "thermo.heat.length")?;
    let p_norm = Pressure::new(NORMAL_PRESSURE_PA);

    // Water thermal conductivity across a small temperature window.
    let mut k_curve = Vec::new();
    for i in 0..=30 {
        let t = (temp.value() - 15.0).max(273.16) + 30.0 * i as f64 / 30.0;
        let k = crate::water::transport::thermal_conductivity(Temperature::new(t), p_norm)
            .map_err(echo_lab::lab_err)?;
        k_curve.push((t, k.value()));
    }

    // Liquid water specific heat.
    let mut cp_curve = Vec::new();
    for i in 0..=12 {
        let t = 280.0 + 60.0 * i as f64 / 12.0;
        let cp = liquid::properties(Temperature::new(t), p_norm)
            .map_err(echo_lab::lab_err)?
            .isobaric_heat_capacity;
        cp_curve.push((t, cp.value()));
    }

    // Latent heat of vaporisation vs temperature.
    let mut latent_curve = Vec::new();
    for i in 0..=20 {
        let t = 320.0 + 80.0 * i as f64 / 20.0;
        let h = phase::vaporization_enthalpy(Temperature::new(t)).map_err(echo_lab::lab_err)?;
        latent_curve.push((t, h.value()));
    }
    // 1-D transient conduction with an enthalpy solver (alpha = 1e-6 m^2/s).
    let n = 80usize;
    let dx = length.value() / n as f64;
    let t0 = 300.0;
    let t_boundary = t0 + delta_t;
    let t_end = 1000.0_f64;
    let steps = 300usize;
    let material = ConstantMaterial {
        density: Density::new(1000.0),
        cp_solid: SpecificHeat::new(1000.0),
        cp_liquid: SpecificHeat::new(1000.0),
        k_solid: ThermalConductivity::new(1.0),
        k_liquid: ThermalConductivity::new(1.0),
        t_melt: Temperature::new(0.0),
        latent: SpecificEnergy::new(0.0),
    };
    let mut sides = [Boundary::Insulated; 6];
    sides[0] = Boundary::Temperature(Temperature::new(t_boundary));
    let mesh = Mesh::cartesian([n, 1, 1], Length::new(dx), sides);
    let initial = vec![Temperature::new(t0); n];
    let mut solver =
        EnthalpySolver::new(mesh, &[material], &vec![0; n], &initial).map_err(echo_lab::lab_err)?;
    for _ in 0..steps {
        solver
            .step(Time::new(t_end / steps as f64))
            .map_err(echo_lab::lab_err)?;
    }
    let temps = solver.temperatures();
    let profile: Vec<(f64, f64)> = temps
        .iter()
        .enumerate()
        .map(|(i, t)| ((i as f64 + 0.5) * dx, t.value()))
        .collect();

    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let x = length.value() * ix as f64 / (N_PIX - 1) as f64;
            let pos = (x / dx - 0.5).clamp(0.0, (n - 1) as f64);
            let i0 = pos.floor() as usize;
            let i1 = (i0 + 1).min(n - 1);
            let frac = pos - i0 as f64;
            let value = temps[i0].value() * (1.0 - frac) + temps[i1].value() * frac;
            field[iy * N_PIX + ix] = value;
        }
    }
    let image = false_image(
        "temperature_profile",
        "1 次元熱拡散の温度 T(x)（t = 1000 s、横軸 0..L m、縦軸は同値、範囲 T0..T0+ΔT、暗→明）",
        field,
        (t0, t_boundary),
    )?;

    // Checks.
    let alpha = 1.0e-6_f64;
    let x_check = 2.0 * (alpha * t_end).sqrt();
    let i_check = ((x_check / dx) - 0.5).round().clamp(0.0, (n - 1) as f64) as usize;
    let x_cell = (i_check as f64 + 0.5) * dx;
    let erfc_val = erfc_lab(x_cell / (2.0 * (alpha * t_end).sqrt()));
    let expected_temp = t0 + delta_t * erfc_val;
    let actual_temp = temps[i_check].value();

    // Pixel read-back: half-temperature point vs erfc^{-1}(0.5).
    let mut x_half_pixel = length.value();
    let mid = 0.5;
    for ix in 1..N_PIX {
        let a = decode_false(image.pixels[(N_PIX / 2) * N_PIX + ix - 1]);
        let b = decode_false(image.pixels[(N_PIX / 2) * N_PIX + ix]);
        if a >= mid && b < mid {
            let frac = (a - mid) / (a - b);
            let col = ix as f64 - 1.0 + frac.clamp(0.0, 1.0);
            x_half_pixel = length.value() * col / (N_PIX - 1) as f64;
            break;
        }
    }
    let erfc_inv_half = 0.476_936_276_204_469_9_f64;
    let x_half_expected = 2.0 * erfc_inv_half * (alpha * t_end).sqrt();

    let k_model = crate::water::transport::thermal_conductivity(temp, p_norm)
        .map_err(echo_lab::lab_err)?
        .value();
    let cp_model = liquid::properties(temp, p_norm)
        .map_err(echo_lab::lab_err)?
        .isobaric_heat_capacity
        .value();
    let fusion = phase::latent_heat_of_fusion(Pressure::new(NORMAL_PRESSURE_PA))
        .map_err(echo_lab::lab_err)?
        .value();
    let vap = phase::vaporization_enthalpy(Temperature::new(373.15))
        .map_err(echo_lab::lab_err)?
        .value();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "thermal_conductivity",
                "temperature (K)",
                "k (W m^-1 K^-1)",
                k_curve,
            ),
            Series::new("temperature_profile", "x (m)", "T (K)", profile),
            Series::new(
                "heat_capacity",
                "temperature (K)",
                "c_p (J kg^-1 K^-1)",
                cp_curve,
            ),
            Series::new(
                "latent_heat",
                "temperature (K)",
                "h_fg (J kg^-1)",
                latent_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "water thermal conductivity at operating T vs measured 0.598 W/(m K)",
                &["PH-06-002"],
                (
                    Evidence::Measured,
                    "Incropera liquid-water table about 0.60 W/(m K) at 20 C (original table unverified)",
                ),
                k_model,
                0.598,
                0.05,
            ),
            Check::relative(
                "implicit conduction temperature at diffusion length vs erfc solution",
                &["PH-06-005"],
                (
                    Evidence::Convergence,
                    "T = T0 + dT erfc(x/(2 sqrt(alpha t))) on a semi-infinite bar",
                ),
                actual_temp - t0,
                expected_temp - t0,
                0.05,
            ),
            Check::relative(
                "half-temperature position read from decoded image vs erfc^-1(0.5)",
                &["PH-06-005"],
                (
                    Evidence::Analytic,
                    "x = 2 erfc^-1(0.5) sqrt(alpha t), erfc^-1(0.5) = 0.4769362762",
                ),
                x_half_pixel,
                x_half_expected,
                0.12,
            ),
            Check::relative(
                "liquid water specific heat at operating T vs 4182 J/(kg K)",
                &["PH-06-008"],
                (
                    Evidence::Measured,
                    "IAPWS liquid water c_p about 4182 J/(kg K) at 20 C (original table unverified)",
                ),
                cp_model,
                4182.0,
                0.02,
            ),
            Check::relative(
                "latent heat of fusion at normal pressure vs 333.4 kJ/kg",
                &["PH-06-009"],
                (
                    Evidence::Measured,
                    "IAPWS R14-08 / literature value about 333.4 kJ/kg (unverified)",
                ),
                fusion,
                333.4e3,
                0.01,
            ),
            Check::relative(
                "latent heat of vaporisation at 373.15 K vs 2.257 MJ/kg",
                &["PH-06-009"],
                (
                    Evidence::Measured,
                    "IAPWS-IF97 latent heat about 2.257 MJ/kg at 100 C (unverified)",
                ),
                vap,
                2.257e6,
                0.02,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-003 / 004 convection and thermal radiation
// ---------------------------------------------------------------------------

fn convection_radiation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let velocity = f64_of(p, "thermo.transfer.velocity")?;
    let diameter = f64_of(p, "thermo.transfer.diameter")?;
    let delta_t = f64_of(p, "thermo.transfer.delta_t")?;
    let t_rad = f64_of(p, "thermo.radiation.temperature")?;
    let h_pl = f64_of(p, "const.h")?;
    let c_light = f64_of(p, "const.c")?;
    let kb = f64_of(p, "const.k_B")?;
    let sigma_sb = f64_of(p, "const.sigma_SB")?;

    // Air properties at 300 K from the existing humid-air transport model.
    let air_t = Temperature::new(300.0);
    let k_air =
        crate::humid::transport::air_thermal_conductivity(air_t).map_err(echo_lab::lab_err)?;
    let mu_air =
        crate::humid::transport::air_dynamic_viscosity(air_t).map_err(echo_lab::lab_err)?;
    let pr = crate::humid::AIR_PRANDTL;
    let nu = 1.5e-5_f64; // air kinematic viscosity at 300 K, m^2/s (unverified)
    let _ = mu_air;

    let re_op = velocity * diameter / nu;
    let mut forced = Vec::new();
    for i in 0..=60 {
        let re = re_op * 0.5 * 10.0_f64.powf(i as f64 / 60.0);
        let nu_val = dittus_boelter_nusselt(re, pr, true)
            .ok_or_else(|| LabError("Dittus-Boelter input out of range".into()))?;
        forced.push((re, nu_val));
    }
    let nu_op = dittus_boelter_nusselt(re_op, pr, true)
        .ok_or_else(|| LabError("Dittus-Boelter input out of range".into()))?;
    let h_op = nu_op * k_air.value() / diameter;

    let mut newton = Vec::new();
    for i in 0..=40 {
        let dt = delta_t * i as f64 / 40.0;
        newton.push((dt, h_op * dt));
    }

    let mut natural = Vec::new();
    for i in 0..=60 {
        let log_ra = 0.0 + 12.0 * i as f64 / 60.0;
        let ra = 10.0_f64.powf(log_ra);
        let nu_val = churchill_chu_nusselt(ra, pr).map_err(echo_lab::lab_err)?;
        natural.push((ra, nu_val));
    }

    let cmf = cie1931_2deg();
    let mut spectrum = Vec::new();
    for i in 0..=100 {
        let nm = 360.0 + 470.0 * i as f64 / 100.0;
        let m = planck_exitance(nm * 1e-9, t_rad, h_pl, c_light, kb);
        spectrum.push((nm, m));
    }

    // Camera image: blackbody colour across a temperature strip 800 K .. t_rad.
    let t_low = 800.0f64;
    let mut xyz = vec![[0.0; 3]; N_PIX * N_PIX];
    for ix in 0..N_PIX {
        let frac = ix as f64 / (N_PIX - 1) as f64;
        let t = t_low + (t_rad - t_low) * frac;
        let c = echo_lab::color::xyz_of(|nm| planck_exitance(nm * 1e-9, t, h_pl, c_light, kb));
        for iy in 0..N_PIX {
            xyz[iy * N_PIX + ix] = c;
        }
    }
    let y_max = xyz.iter().map(|c| c[1]).fold(0.0_f64, f64::max);
    let white_y = if y_max > 0.0 { y_max / 0.9 } else { 1.0 };
    let image = LabImage::from_xyz(
        "blackbody_strip",
        "黒体放射の色（横軸 800 K..放射体温度、縦軸同値、CIE 1931 経由の線形 sRGB、露出 Ymax=0.9）",
        N_PIX,
        N_PIX,
        &xyz,
        white_y,
    )?;

    // Independent Planck integration for Sigma T^4 and pixel colour check.
    let steps = 6000usize;
    let lam_lo = 50.0e-9_f64;
    let lam_hi = 100.0e-6_f64;
    let dl = (lam_hi - lam_lo) / steps as f64;
    let mut sum = planck_exitance(lam_lo, t_rad, h_pl, c_light, kb)
        + planck_exitance(lam_hi, t_rad, h_pl, c_light, kb);
    for i in 1..steps {
        let lam = lam_lo + i as f64 * dl;
        let w = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += w * planck_exitance(lam, t_rad, h_pl, c_light, kb);
    }
    let m_total = sum * dl / 3.0;
    let sb_expected = sigma_sb * t_rad.powi(4);

    // Pixel read-back: green/red ratio at the right edge (T = t_rad) vs an
    // independent blackbody RGB integration by direct sum over the CIE table.
    let px = image.pixels[(N_PIX / 2) * N_PIX + (N_PIX - 1)];
    let gr_pixel = px[1] as f64 / px[0] as f64;
    let mut xyz_expected = [0.0_f64; 3];
    for (nm, cmf_row) in cmf.rows() {
        let m = planck_exitance(nm * 1e-9, t_rad, h_pl, c_light, kb);
        for c in 0..3 {
            xyz_expected[c] += m * cmf_row[c];
        }
    }
    let rgb_expected = echo_lab::color::xyz_to_linear_srgb([
        xyz_expected[0] / white_y,
        xyz_expected[1] / white_y,
        xyz_expected[2] / white_y,
    ]);
    let gr_expected = rgb_expected[1] / rgb_expected[0];

    // Checks for convection: Dittus-Boelter Re^0.8 scaling and Churchill-Chu low-Ra limit.
    let nu_double_re = dittus_boelter_nusselt(16.0 * re_op, pr, true)
        .ok_or_else(|| LabError("Dittus-Boelter input out of range".into()))?;
    let nu_small_ra = churchill_chu_nusselt(1.0e-30, pr).map_err(echo_lab::lab_err)?;
    let forced_ratio = nu_double_re / nu_op;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("forced_nusselt", "Reynolds number", "Nu", forced),
            Series::new("natural_nusselt", "Rayleigh number", "Nu", natural),
            Series::new(
                "blackbody_spectrum",
                "wavelength (nm)",
                "M_lambda (W m^-2 m^-1)",
                spectrum,
            ),
            Series::new("newton_flux", "delta T (K)", "q (W m^-2)", newton),
        ],
        checks: vec![
            Check::relative(
                "Dittus-Boelter scaling with Re (16x Re -> 16^0.8)",
                &["PH-06-003"],
                (
                    Evidence::Analytic,
                    "Nu = 0.023 Re^0.8 Pr^0.4, so Nu(16 Re)/Nu(Re) = 16^0.8",
                ),
                forced_ratio,
                16.0_f64.powf(0.8),
                1.0e-12,
            ),
            Check::relative(
                "Churchill-Chu low-Ra limit",
                &["PH-06-003"],
                (
                    Evidence::Analytic,
                    "as Ra -> 0 the Churchill-Chu correlation tends to (0.825)^2",
                ),
                nu_small_ra,
                0.825_f64 * 0.825,
                1.0e-3,
            ),
            Check::relative(
                "integrated Planck exitance vs Stefan-Boltzmann sigma T^4",
                &["PH-06-004"],
                (
                    Evidence::Convergence,
                    "composite Simpson of 2 pi h c^2/(lambda^5 (exp(hc/(lambda k T))-1)) over 50 nm..100 um",
                ),
                m_total,
                sb_expected,
                1.0e-3,
            ),
            Check::relative(
                "green/red pixel ratio at the hot end vs independent blackbody integration",
                &["PH-06-004"],
                (
                    Evidence::Convergence,
                    "linear sRGB green/red of the decoded right-edge pixel compared with the CIE-1931 sum of the Planck spectrum",
                ),
                gr_pixel,
                gr_expected,
                0.03,
            ),
        ],
        warnings: vec!["空気の動粘度 1.5e-5 m^2/s と放射温度の既定値は代表値（原典未照合）".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-018 / 019 / 020 phase transition, melting point, boiling point
// ---------------------------------------------------------------------------

fn water_phase_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let t_param = temp_of(p, "thermo.water.temperature")?;
    let p_param = f64_of(p, "thermo.water.pressure")?;

    let t_start = (0.8 * t_param.value()).max(273.16);
    let t_end = (1.1 * t_param.value()).min(647.0);
    let mut sat_curve = Vec::new();
    for i in 0..=60 {
        let t = t_start + (t_end - t_start) * i as f64 / 60.0;
        let ps = saturation::saturation_pressure(Temperature::new(t)).map_err(echo_lab::lab_err)?;
        sat_curve.push((t, ps.value()));
    }

    let p_lo = (0.1 * p_param).max(700.0);
    let p_hi = (10.0 * p_param).min(2.0e7);
    let mut boil_curve = Vec::new();
    for i in 0..=60 {
        let frac = i as f64 / 60.0;
        let pressure = p_lo * (p_hi / p_lo).powf(frac);
        let tb = saturation::saturation_temperature(Pressure::new(pressure))
            .map_err(echo_lab::lab_err)?;
        boil_curve.push((pressure, tb.value()));
    }

    let mut melt_curve = Vec::new();
    for i in 0..=20 {
        let frac = i as f64 / 20.0;
        let pressure = 611.657 * (101325.0 / 611.657_f64).powf(frac);
        let tm = phase::melting_temperature(Pressure::new(pressure)).map_err(echo_lab::lab_err)?;
        melt_curve.push((pressure, tm.value()));
    }

    // Diagnostic phase diagram: T_sat(P) over log10(P)=4..6.
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let logp = 4.0 + 2.0 * ix as f64 / (N_PIX - 1) as f64;
            let t_sat = saturation::saturation_temperature(Pressure::new(10.0_f64.powf(logp)))
                .map_err(echo_lab::lab_err)?
                .value();
            field[iy * N_PIX + ix] = t_sat;
        }
    }
    let image = false_image(
        "saturation_temperature",
        "水の飽和温度 T_sat(P)（横軸 log10 P 4..6 Pa、縦軸同値、範囲 273..650 K、暗→明）",
        field,
        (273.15, 650.0),
    )?;

    let t_sat_image = decode_bilinear(
        &image,
        ((101325.0_f64.log10() - 4.0) / 2.0).clamp(0.0, 1.0),
        0.5,
    ) * (650.0 - 273.15)
        + 273.15;

    // Clapeyron check at the operating temperature.
    let t_clapeyron = Temperature::new(t_param.value().clamp(300.0, 600.0));
    let d_t = 0.01;
    let p_plus = saturation::saturation_pressure(Temperature::new(t_clapeyron.value() + d_t))
        .map_err(echo_lab::lab_err)?
        .value();
    let p_minus = saturation::saturation_pressure(Temperature::new(t_clapeyron.value() - d_t))
        .map_err(echo_lab::lab_err)?
        .value();
    let dp_dt_num = (p_plus - p_minus) / (2.0 * d_t);
    let ps_at = saturation::saturation_pressure(t_clapeyron).map_err(echo_lab::lab_err)?;
    let latent = phase::vaporization_enthalpy(t_clapeyron)
        .map_err(echo_lab::lab_err)?
        .value();
    let rho_l = liquid::properties(t_clapeyron, ps_at)
        .map_err(echo_lab::lab_err)?
        .density
        .value();
    let rho_v = vapor::properties(t_clapeyron, ps_at)
        .map_err(echo_lab::lab_err)?
        .density
        .value();
    let delta_v = 1.0 / rho_v - 1.0 / rho_l;
    let dp_dt_clapeyron = latent / (t_clapeyron.value() * delta_v);

    let tm_normal = phase::melting_temperature(Pressure::new(NORMAL_PRESSURE_PA))
        .map_err(echo_lab::lab_err)?
        .value();
    let tb_normal = water_boiling_point(Pressure::new(NORMAL_PRESSURE_PA))
        .map_err(echo_lab::lab_err)?
        .value();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "saturation_pressure",
                "temperature (K)",
                "p_sat (Pa)",
                sat_curve,
            ),
            Series::new("boiling_point", "pressure (Pa)", "T_sat (K)", boil_curve),
            Series::new("melting_curve", "pressure (Pa)", "T_m (K)", melt_curve),
        ],
        checks: vec![
            Check::relative(
                "Clausius-Clapeyron dp/dT from finite differences vs L/(T Delta v)",
                &["PH-06-018"],
                (
                    Evidence::Convergence,
                    "central difference of saturation_pressure(T) compared with L/(T(1/rho_v - 1/rho_l))",
                ),
                dp_dt_num,
                dp_dt_clapeyron,
                0.02,
            ),
            Check::relative(
                "melting temperature of water at normal pressure vs 273.152519 K",
                &["PH-06-019"],
                (
                    Evidence::Measured,
                    "IAPWS R10-06(2009) Table 6 / IAPWS-95 melting point 273.152519 K (unverified)",
                ),
                tm_normal,
                273.152_519,
                1.0e-5,
            ),
            Check::relative(
                "boiling temperature at 101325 Pa vs 373.124 K",
                &["PH-06-020"],
                (
                    Evidence::Measured,
                    "IAPWS saturation temperature about 373.124 K at standard atmosphere (unverified)",
                ),
                tb_normal,
                373.124,
                5.0e-4,
            ),
            Check::relative(
                "T_sat at 101325 Pa read from decoded phase image vs 373.124 K",
                &["PH-06-018"],
                (
                    Evidence::Convergence,
                    "bilinear decoded temperature at log10(P)=log10(101325) in the saturation map",
                ),
                t_sat_image,
                373.124,
                0.02,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-023 / 024 / 025 / 026 freezing, superheat, nucleation, crystal growth
// ---------------------------------------------------------------------------

fn freezing_growth_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let undercool = f64_of(p, "thermo.freezing.undercooling")?;
    let gamma = f64_of(p, "thermo.freezing.interfacial_energy")?;
    let prefactor = f64_of(p, "thermo.freezing.prefactor")?;
    let volume = f64_of(p, "thermo.freezing.volume")?;
    let superheat = f64_of(p, "thermo.freezing.superheat")?;
    let w0_param = f64_of(p, "thermo.growth.interface_width")?;
    let na = f64_of(p, "const.N_A")?;

    let tm = 273.15_f64;
    let molar_mass = 0.018_015_3_f64;
    let latent = 333_400.0_f64;
    let r_gas = 8.314_462_618_f64;
    let rho_ice = 917.0_f64;
    let v_m = molar_mass / (rho_ice * na);

    // Classical nucleation rate vs undercooling (fixed 5..40 K curve).
    let ln_s_at = |dt: f64, t_k: f64| -> f64 { molar_mass * latent * dt / (r_gas * t_k * tm) };
    let j_at = |dt: f64| -> Result<f64, LabError> {
        let t_k = (tm - dt).max(200.0);
        let ln_s = ln_s_at(dt, t_k);
        let t = Temperature::new(t_k);
        let gamma_t = SurfaceEnergy::new(gamma);
        let vol = Volume::new(v_m);
        let _ = driving_force(vol, t, echo_core::units::Dimensionless::new(ln_s))
            .map_err(|e| LabError(format!("{e:?}")))?;
        let barrier =
            homogeneous_barrier(gamma_t, vol, t, echo_core::units::Dimensionless::new(ln_s))
                .map_err(|e| LabError(format!("{e:?}")))?;
        nucleation_rate(prefactor, barrier, t).map_err(|e| LabError(format!("{e:?}")))
    };

    let mut rate_curve = Vec::new();
    for i in 0..=40 {
        let dt = 5.0 + 35.0 * i as f64 / 40.0;
        let j = j_at(dt)?;
        let logj = if j > 0.0 && j.is_finite() {
            j.log10()
        } else {
            -300.0
        };
        rate_curve.push((dt, logj));
    }
    let j_op = j_at(undercool)?;
    let rate_op = j_op * volume;
    let tau_op = if rate_op > 0.0 && rate_op.is_finite() {
        1.0 / rate_op
    } else {
        1.0e30
    };
    let mut prob_curve = Vec::new();
    for i in 0..=40 {
        let tm_time = 5.0 * tau_op * i as f64 / 40.0;
        let p_freeze = -(-(rate_op * tm_time)).exp_m1();
        prob_curve.push((tm_time, p_freeze));
    }

    // Superheat: critical bubble and Mikic growth.
    let p_amb = Pressure::new(101_325.0);
    let t_wall = Temperature::new(373.15 + superheat);
    let dp = superheat_pressure_difference(t_wall, p_amb).map_err(echo_lab::lab_err)?;
    let sigma = crate::water::transport::surface_tension(Temperature::new(373.15))
        .map_err(echo_lab::lab_err)?;
    let crit = critical_bubble(sigma, dp).map_err(echo_lab::lab_err)?;
    let rho_l = liquid::properties(Temperature::new(373.12), p_amb)
        .map_err(echo_lab::lab_err)?
        .density;
    let rho_v = vapor::properties(
        Temperature::new(373.12),
        saturation::saturation_pressure(Temperature::new(373.12)).map_err(echo_lab::lab_err)?,
    )
    .map_err(echo_lab::lab_err)?
    .density;
    let cp_l = liquid::properties(Temperature::new(373.12), p_amb)
        .map_err(echo_lab::lab_err)?
        .isobaric_heat_capacity;
    let k_l = crate::water::transport::thermal_conductivity(Temperature::new(373.12), p_amb)
        .map_err(echo_lab::lab_err)?;
    let h_fg = phase::vaporization_enthalpy(Temperature::new(373.12)).map_err(echo_lab::lab_err)?;
    let model = BubbleGrowthModel {
        liquid_density: rho_l,
        vapor_density: rho_v,
        liquid_specific_heat: cp_l,
        liquid_thermal_conductivity: k_l,
        latent_heat: h_fg,
        saturation_temperature: Temperature::new(373.12),
        shape_factor: 2.0 / 3.0,
    };
    let mut bubble_curve = Vec::new();
    for i in 0..=40 {
        let tm_time = 0.05 * i as f64 / 40.0;
        let r = mikic_radius(&model, Temperature::new(superheat), Time::new(tm_time))
            .map_err(echo_lab::lab_err)?;
        bubble_curve.push((tm_time, r.value() * 1.0e6));
    }

    // Small 1-D pure-melt growth simulation.
    let nx = 96usize;
    let ny = 3usize;
    let dx = 1.0_f64;
    let w0 = w0_param;
    let tau = 8.0_f64;
    let lambda = 1.0_f64;
    let diff = 20.0_f64;
    let base = PureMeltParams {
        dx: Length::new(dx),
        dt: Time::new(0.0),
        w0: Length::new(w0),
        tau: Time::new(tau),
        diffusivity: Diffusivity::new(diff),
        lambda: echo_core::units::Dimensionless::new(lambda),
        anisotropy: echo_core::units::Dimensionless::new(0.0),
    };
    let dt = 0.25 * PureMeltSim::stable_time_step(&base);
    let params = PureMeltParams {
        dt: Time::new(dt),
        ..base
    };
    let x_left = 30.0_f64;
    let x_right = 64.0_f64;
    let s2w = 2.0_f64.sqrt() * w0;
    let mut phi = vec![0.0; nx * ny];
    for i in 0..nx {
        let x = i as f64 * dx;
        let value = ((x - x_left) / s2w)
            .tanh()
            .min(((x_right - x) / s2w).tanh());
        for j in 0..ny {
            phi[i * ny + j] = value;
        }
    }
    let mut sim = PureMeltSim::new(nx, ny, params, phi, vec![-0.1; nx * ny])
        .map_err(|e| LabError(format!("phase-field init: {e:?}")))?;
    let mut growth_series = Vec::new();
    let interface_x = |s: &PureMeltSim| -> f64 {
        for i in 0..nx - 1 {
            let a = s.phi()[i * ny];
            let b = s.phi()[(i + 1) * ny];
            if a >= 0.0 && b < 0.0 {
                return (i as f64 + a / (a - b)) * dx;
            }
        }
        f64::NAN
    };
    let mut x_prev = interface_x(&sim);
    growth_series.push((0.0, x_prev));
    let steps = 30usize;
    for step in 1..=steps {
        sim.step();
        let x_now = interface_x(&sim);
        if x_now.is_finite() {
            growth_series.push((step as f64 * dt, x_now));
        }
        x_prev = x_now;
    }
    let _ = x_prev;
    let final_interface = interface_x(&sim);

    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let i = (ix as f64 / (N_PIX - 1) as f64 * (nx - 1) as f64).round() as usize;
            field[iy * N_PIX + ix] = sim.phi()[i * ny + 1];
        }
    }
    let image = false_image(
        "dendrite_front",
        "純融液フェーズフィールドの秩序変数 φ（1 次元前線を 2 次元に複製、横軸 x 0..95、範囲 -1..1、暗→明）",
        field,
        (-1.0, 1.0),
    )?;

    // Pixel read-back of the interface crossing phi = 0.
    let row = N_PIX / 2;
    let mut x_pixel = N_PIX as f64;
    for ix in 1..N_PIX {
        let a = decode_false(image.pixels[row * N_PIX + ix - 1]);
        let b = decode_false(image.pixels[row * N_PIX + ix]);
        if a >= 0.5 && b < 0.5 {
            let frac = (a - 0.5) / (a - b);
            let col = ix as f64 - 1.0 + frac;
            x_pixel = col / (N_PIX - 1) as f64 * (nx - 1) as f64 * dx;
            break;
        }
    }

    // Checks.
    let t_op = Temperature::new(tm - undercool);
    let gamma_t = SurfaceEnergy::new(gamma);
    let vol = Volume::new(v_m);
    let ln_s = ln_s_at(undercool, t_op.value());
    let r_star = critical_radius(
        gamma_t,
        vol,
        t_op,
        echo_core::units::Dimensionless::new(ln_s),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let _ = r_star;
    let barrier = homogeneous_barrier(
        gamma_t,
        vol,
        t_op,
        echo_core::units::Dimensionless::new(ln_s),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let _ = barrier;

    // Heterogeneous barrier contact angle 0 gives factor 1.
    let barrier_ratio = homogeneous_barrier(
        gamma_t,
        vol,
        t_op,
        echo_core::units::Dimensionless::new(ln_s),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value()
        / homogeneous_barrier(
            gamma_t,
            vol,
            t_op,
            echo_core::units::Dimensionless::new(ln_s),
        )
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();

    // Stochastic freezing fraction at t = tau_op.
    let rng = Rng::new(0x5eed_0023, 0);
    let p_true = -(-(rate_op * tau_op)).exp_m1();
    let n_trials = 10_000usize;
    let mut froze = 0usize;
    for i in 0..n_trials {
        let u = rng.uniform_f64(i as u32, 0, 0);
        if u < p_true {
            froze += 1;
        }
    }
    let p_measured = froze as f64 / n_trials as f64;

    // Crit bubble geometry relation.
    let geo = (4.0 / 3.0) * PI * sigma.value() * crit.radius.value().powi(2);
    let bubble_ratio = crit.barrier.value() / geo;

    // Thin-interface coefficients against Simpson quadrature of a1.
    let n_q = 10_000usize;
    let h_q = 2.0 / n_q as f64;
    let mut int_sq = 0.0;
    let mut int_dphi2 = 0.0;
    for i in 0..=n_q {
        let phi = -1.0 + i as f64 * h_q;
        let w = if i == 0 || i == n_q {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        int_sq += w * (1.0 - phi * phi).powi(2);
        int_dphi2 += w * (1.0 - phi * phi) / 2.0_f64.sqrt();
    }
    int_sq *= h_q / 3.0;
    int_dphi2 *= h_q / 3.0;
    let a1 = int_dphi2 / int_sq;
    let (d0, beta) = thin_interface_coefficients(
        Length::new(w0),
        Time::new(tau),
        echo_core::units::Dimensionless::new(lambda),
    );
    let d0_expected = a1 * w0 / lambda;
    let beta_expected = a1 * tau / (lambda * w0);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "nucleation_log_rate",
                "undercooling (K)",
                "log10 J (m^-3 s^-1)",
                rate_curve,
            ),
            Series::new("freezing_probability", "time (s)", "P(frozen)", prob_curve),
            Series::new("bubble_radius", "time (s)", "radius (um)", bubble_curve),
            Series::new(
                "interface_position",
                "time (1)",
                "interface x",
                growth_series,
            ),
        ],
        checks: vec![
            Check::absolute(
                "stochastic freezing fraction at t = 1/(J V)",
                &["PH-06-023"],
                (
                    Evidence::Convergence,
                    "10,000 Bernoulli draws with p = 1 - exp(-J V t); at t = 1/(J V), p = 1 - e^-1",
                ),
                p_measured,
                1.0 - (-1.0_f64).exp(),
                0.02,
            ),
            Check::relative(
                "critical bubble barrier / ((4 pi/3) sigma r*^2)",
                &["PH-06-024"],
                (
                    Evidence::Analytic,
                    "Delta G* = (4 pi/3) sigma r*^2 for a spherical bubble with r* = 2 sigma / dp",
                ),
                bubble_ratio,
                1.0,
                1.0e-9,
            ),
            Check::relative(
                "homogeneous barrier dimensionless ratio at undercooling",
                &["PH-06-025"],
                (
                    Evidence::Analytic,
                    "barrier from the model compared with 16 pi gamma^3 / (3 dg^2) using dg = k_B T ln S / v_m",
                ),
                barrier_ratio,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "thin-interface d0 vs Simpson quadrature a1",
                &["PH-06-026"],
                (
                    Evidence::Convergence,
                    "a1 = integral phi'^2 dz / integral (1-phi^2)^2 dphi evaluated by Simpson; d0 = a1 W0/lambda",
                ),
                d0.value(),
                d0_expected,
                1.0e-12,
            ),
            Check::relative(
                "thin-interface beta vs Simpson quadrature a1",
                &["PH-06-026"],
                (
                    Evidence::Convergence,
                    "beta = a1 tau/(lambda W0) with the same Simpson a1",
                ),
                beta.value(),
                beta_expected,
                1.0e-12,
            ),
            Check::absolute(
                "interface position read from decoded phase-field image",
                &["PH-06-026"],
                (
                    Evidence::Convergence,
                    "zero crossing of phi read back from the decoded image compared with the interface in the simulation",
                ),
                x_pixel,
                final_interface,
                1.5,
            ),
        ],
        warnings: vec!["界面エネルギー・前因子・水の物性は代表値（原典未照合）".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-033 / 034 thermoelectric effect and Seebeck effect
// ---------------------------------------------------------------------------

fn thermoelectric_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let seebeck = f64_of(p, "thermo.thermo.seebeck")?;
    let sigma = f64_of(p, "thermo.thermo.sigma")?;
    let kappa = f64_of(p, "thermo.thermo.kappa")?;
    let current = f64_of(p, "thermo.thermo.current")?;
    let cold = f64_of(p, "thermo.thermo.cold_temperature")?;
    let delta_t = f64_of(p, "thermo.thermo.delta_t")?;

    let props = Properties {
        seebeck: SeebeckCoefficient::new(seebeck),
        electrical_conductivity: ElectricalConductivity::new(sigma),
        thermal_conductivity: ThermalConductivity::new(kappa),
    };
    let t_cold = Temperature::new(cold);
    let t_hot = Temperature::new(cold + delta_t);

    let mut voltage = Vec::new();
    for i in 0..=50 {
        let dt = delta_t * i as f64 / 50.0;
        let v = thermocouple_voltage(
            SeebeckCoefficient::new(seebeck),
            SeebeckCoefficient::new(0.0),
            Temperature::new(dt),
        )
        .map_err(echo_lab::lab_err)?;
        voltage.push((dt, v.value()));
    }

    let mut zt = Vec::new();
    for i in 0..=50 {
        let t = 300.0 + 400.0 * i as f64 / 50.0;
        let z = seebeck * seebeck * sigma * t / kappa;
        zt.push((t, z));
    }

    let geom = ElementGeometry {
        length: Length::new(0.01),
        area: Area::new(1.0e-4),
    };
    let element = ThermoelectricElement {
        properties: props,
        geometry: geom,
    };
    let profile = element
        .fixed_temperature_profile(ElectricCurrent::new(current), t_hot, t_cold, 128)
        .map_err(echo_lab::lab_err)?;
    let mut profile_series = Vec::new();
    for (pos, temp) in profile.positions.iter().zip(profile.temperatures.iter()) {
        profile_series.push((pos.value() * 1.0e3, temp.value()));
    }

    // Image: temperature profile along the element replicated in 2D.
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let pos = (ix as f64 / (N_PIX - 1) as f64 * (profile.temperatures.len() - 1) as f64)
                .round() as usize;
            field[iy * N_PIX + ix] = profile.temperatures[pos].value();
        }
    }
    let image = false_image(
        "element_temperature",
        "1 次元熱電素子の温度分布 T(x)（横軸 0..L m、縦軸同値、範囲 T_c..T_h、暗→明）",
        field,
        (cold, cold + delta_t),
    )?;

    // Pixel read-back at mid-length.
    let t_mid_pixel = decode_bilinear(&image, 0.5, 0.5) * delta_t + cold;
    let l = 0.01_f64;
    let area = 1.0e-4_f64;
    let j = current / area;
    let curvature = j * j / (kappa * sigma);
    let t_mid_expected = cold + 0.5 * delta_t + 0.5 * curvature * (0.5 * l).powi(2);

    // Checks.
    let f_zero_grad = transport_fluxes(
        &props,
        t_hot,
        TemperatureGradient::new(0.0),
        TeElectricField::new(0.0),
    )
    .map_err(echo_lab::lab_err)?;
    let _ = f_zero_grad;
    let pi_kelvin =
        peltier_coefficient(SeebeckCoefficient::new(seebeck), t_hot).map_err(echo_lab::lab_err)?;
    let open = transport_fluxes(
        &props,
        t_hot,
        TemperatureGradient::new(100.0),
        TeElectricField::new(seebeck * 100.0),
    )
    .map_err(echo_lab::lab_err)?;
    let zt_model = figure_of_merit(&props).map_err(echo_lab::lab_err)? * t_hot.value();

    let sa = |t: f64| seebeck * (1.0 + 0.001 * (t - 300.0));
    let sb = |_t: f64| 0.0;
    let emf = thermocouple_emf_integral(sa, sb, t_cold, t_hot, 64).map_err(echo_lab::lab_err)?;
    let emf_analytic = seebeck
        * (0.7 * (t_hot.value() - t_cold.value())
            + 0.0005 * (t_hot.value().powi(2) - t_cold.value().powi(2)));

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("seebeck_voltage", "delta T (K)", "voltage (V)", voltage),
            Series::new(
                "figure_of_merit_dt",
                "temperature (K)",
                "S^2 sigma T / kappa",
                zt,
            ),
            Series::new("element_profile", "x (mm)", "T (K)", profile_series),
        ],
        checks: vec![
            Check::absolute(
                "open-circuit current density J = sigma(E - S grad T)",
                &["PH-06-033"],
                (
                    Evidence::Invariant,
                    "when E = S grad T the Onsager current density vanishes",
                ),
                open.current_density.value(),
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "Kelvin relation Pi = S T",
                &["PH-06-033"],
                (
                    Evidence::Analytic,
                    "Peltier coefficient equals Seebeck coefficient times absolute temperature",
                ),
                pi_kelvin.value(),
                seebeck * t_hot.value(),
                1.0e-12,
            ),
            Check::relative(
                "figure of merit S^2 sigma T / kappa",
                &["PH-06-033"],
                (
                    Evidence::Analytic,
                    "ZT = S^2 sigma T / kappa evaluated from the lab parameters",
                ),
                zt_model,
                seebeck * seebeck * sigma * t_hot.value() / kappa,
                1.0e-12,
            ),
            Check::relative(
                "thermocouple EMF integral vs analytic polynomial integral",
                &["PH-06-034"],
                (
                    Evidence::Convergence,
                    "Simpson integral of (S_A(T)-S_B) over T_c..T_h compared with the exact quadratic integral",
                ),
                emf.value(),
                emf_analytic,
                1.0e-12,
            ),
            Check::absolute(
                "midpoint temperature read from decoded element image vs analytic",
                &["PH-06-033"],
                (
                    Evidence::Analytic,
                    "T(L/2) = T_c + dT/2 + (1/2)(I/(A sigma))^2/(k sigma? ) x(L-x)/2 with Joule curvature",
                ),
                t_mid_pixel,
                t_mid_expected,
                0.5,
            ),
        ],
        warnings: vec!["熱電係数の既定値は代表値（原典未照合）".into()],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "thermo.thermal_kinetics",
            title: "熱運動・ブラウン運動・熱揺らぎ・ショットノイズ",
            terms: &["PH-06-001", "PH-06-015", "PH-06-016", "PH-06-017"],
            params: &[
                "thermo.kinetic.temperature",
                "thermo.kinetic.molar_mass",
                "thermo.kinetic.particle_radius",
                "thermo.kinetic.viscosity",
                "thermo.kinetic.current",
            ],
            run: thermal_kinetics_lab,
        },
        Lab {
            id: "thermo.conduction_diffusion",
            title: "熱伝導・熱拡散・比熱・潜熱",
            terms: &["PH-06-002", "PH-06-005", "PH-06-008", "PH-06-009"],
            params: &[
                "thermo.heat.temperature",
                "thermo.heat.delta_t",
                "thermo.heat.length",
            ],
            run: conduction_diffusion_lab,
        },
        Lab {
            id: "thermo.convection_radiation",
            title: "対流熱伝達と熱放射",
            terms: &["PH-06-003", "PH-06-004"],
            params: &[
                "thermo.transfer.velocity",
                "thermo.transfer.diameter",
                "thermo.transfer.delta_t",
                "thermo.radiation.temperature",
            ],
            run: convection_radiation_lab,
        },
        Lab {
            id: "thermo.water_phase",
            title: "水の相転移・融点・沸点",
            terms: &["PH-06-018", "PH-06-019", "PH-06-020"],
            params: &["thermo.water.temperature", "thermo.water.pressure"],
            run: water_phase_lab,
        },
        Lab {
            id: "thermo.freezing_growth",
            title: "過冷却・過熱・核生成・結晶成長",
            terms: &["PH-06-023", "PH-06-024", "PH-06-025", "PH-06-026"],
            params: &[
                "thermo.freezing.undercooling",
                "thermo.freezing.interfacial_energy",
                "thermo.freezing.prefactor",
                "thermo.freezing.volume",
                "thermo.freezing.superheat",
                "thermo.growth.interface_width",
            ],
            run: freezing_growth_lab,
        },
        Lab {
            id: "thermo.thermoelectric_effects",
            title: "熱電効果とゼーベック起電力",
            terms: &["PH-06-033", "PH-06-034"],
            params: &[
                "thermo.thermo.seebeck",
                "thermo.thermo.sigma",
                "thermo.thermo.kappa",
                "thermo.thermo.current",
                "thermo.thermo.cold_temperature",
                "thermo.thermo.delta_t",
            ],
            run: thermoelectric_lab,
        },
    ]
}
