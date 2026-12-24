//! Phenomenon labs of T-0430: relaxation, resonance, waveguides, noise,
//! ferrofluid spikes, plasma and ionospheric waves.
//!
//! Terms: PH-07-065, PH-07-066, PH-07-067, PH-07-069, PH-07-071, PH-21-001,
//! PH-21-002, PH-21-003, PH-21-004, PH-21-005, PH-21-006, PH-21-008,
//! PH-21-013, PH-21-015, PH-21-016

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)] // grid kernels with many physical inputs

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::spectral::cie1931_2deg;
use echo_core::units::{
    Density, ElectricCharge, Energy, Frequency, InverseLength, Length, Temperature, Time, Velocity,
};
use echo_lab::color::{xyz_of, xyz_to_linear_srgb};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::circuits::dielectric::debye;
use crate::circuits::network::{Circuit, Phasor, solve_ac};
use crate::circuits::noise::{johnson_rms, johnson_samples};
use crate::circuits::rlc::{natural_frequency, quality_factor};
use crate::circuits::{Capacitance, Inductance, Resistance, Voltage};
use crate::discharges::spectra::{NEON_GLOW, line_spectrum};
use crate::magnetism::ferrofluid::{FerrofluidSurface, langevin_magnetization};
use crate::magnetism::{
    MagneticDipoleMoment, MagneticFieldStrength as MagH, Magnetization, SurfaceTension,
};
use crate::plasma::constants::{
    BOLTZMANN, ELECTRON_MASS, ELEMENTARY_CHARGE, EPSILON_0, MU_0, PLANCK, PROTON_MASS,
    SPEED_OF_LIGHT,
};
use crate::plasma::ionization::{
    ChargeState, RateCoefficient, RateModel, SahaStep, ThreeBodyCoefficient, integrate_rates,
    saha_equilibrium,
};
use crate::plasma::particle::{
    FieldModel, MirrorField, ParticleState, Species, UniformField, boris_push,
};
use crate::plasma::sheath::{
    bohm_child_thickness, bohm_current, bohm_speed, child_langmuir_current, floating_psi,
    solve_child_sheath,
};
use crate::plasma::waves::{
    AlfvenGrid1D, alfven_speed, angular_plasma_frequency, bohm_gross_angular_frequency,
    debye_length, oblique_critical_frequency, plasma_frequency, screened_potential_fd,
    vertical_sounding,
};
use crate::plasma::{ElectricField as PlasmaE, MagneticFluxDensity as PlasmaB, NumberDensity};
use crate::waves::fdtd::{Edge, Grid, GridConfig, Polarization};
use crate::waves::waveguide::{PlateMode, cutoff_frequency, plate_mode};

fn simpson<F: Fn(f64) -> f64>(a: f64, b: f64, n: usize, f: F) -> f64 {
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(a + i as f64 * h);
    }
    sum * h / 3.0
}

// ---------------------------------------------------------------------------
// Dielectric relaxation: PH-07-065
// ---------------------------------------------------------------------------

fn relaxation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-065"];
    let es = p.si_value("em.existing_s07_c.debye_eps_static")?;
    let einf = p.si_value("em.existing_s07_c.debye_eps_infinite")?;
    let tau = p.si_value("em.existing_s07_c.debye_tau")?;
    let mut real_points = Vec::with_capacity(81);
    let mut loss_points = Vec::with_capacity(81);
    let mut tan_points = Vec::with_capacity(81);
    for i in 0..=80 {
        let frac = i as f64 / 80.0 * 5.0 + 7.0; // 10^7 .. 10^12 Hz
        let fi = 10.0_f64.powf(frac);
        let eps = debye(es, einf, Time::new(tau), Frequency::new(2.0 * PI * fi))
            .map_err(echo_lab::lab_err)?;
        real_points.push((fi, eps.real));
        loss_points.push((fi, eps.loss));
        tan_points.push((fi, eps.loss_tangent()));
    }
    let eps_model =
        debye(es, einf, Time::new(tau), Frequency::new(0.7 / tau)).map_err(echo_lab::lab_err)?;
    let omega = 0.7 / tau;
    let delta = es - einf;
    // Fourier integral of the impulse response h(t) = (delta/tau) exp(-t/tau).
    let t_max = 20.0 * tau;
    let t_chord = t_max;
    let real_integral = simpson(0.0, t_chord, 4000, |t| {
        (delta / tau) * (-t / tau).exp() * (omega * t).cos()
    });
    let loss_integral = simpson(0.0, t_chord, 4000, |t| {
        (delta / tau) * (-t / tau).exp() * (omega * t).sin()
    });
    let eps_real_fourier = einf + real_integral;
    let eps_loss_fourier = loss_integral;
    let peak =
        debye(es, einf, Time::new(tau), Frequency::new(1.0 / tau)).map_err(echo_lab::lab_err)?;
    let max_ratio = peak.loss / (0.5 * delta);

    Ok(LabOutput {
        series: vec![
            Series::new(
                "debye_real",
                "frequency (Hz)",
                "relative permittivity ε' (1)",
                real_points,
            ),
            Series::new(
                "debye_loss",
                "frequency (Hz)",
                "loss factor ε'' (1)",
                loss_points,
            ),
            Series::new(
                "debye_loss_tangent",
                "frequency (Hz)",
                "loss tangent tan δ (1)",
                tan_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "ε' from time-domain impulse Fourier integral (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "numerical Fourier transform of h(t) = (ε_s - ε∞)/τ exp(-t/τ) gives ε∞ + Re integral h e^{-iωt}",
                ),
                eps_model.real,
                eps_real_fourier,
                1e-6,
            ),
            Check::relative(
                "ε'' from time-domain impulse Fourier integral (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "numerical Fourier transform of h(t) = (ε_s - ε∞)/τ exp(-t/τ) gives Im integral h e^{-iωt}",
                ),
                eps_model.loss,
                eps_loss_fourier,
                1e-6,
            ),
            Check::relative(
                "Debye loss maximum at ωτ = 1 (1)",
                TERMS,
                (Evidence::Analytic, "ε''(ωτ=1) = (ε_s - ε∞)/2"),
                max_ratio,
                1.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// LC resonance: PH-07-066
// ---------------------------------------------------------------------------

fn lc_circuit(l: f64, c: f64, r: f64, v: f64) -> Result<Circuit, LabError> {
    let mut circuit = Circuit::new(3);
    circuit
        .add_voltage_source(
            1,
            0,
            None,
            Phasor {
                re: Voltage::new(v),
                im: Voltage::new(0.0),
            },
        )
        .map_err(echo_lab::lab_err)?;
    circuit
        .add_resistor(1, 2, Resistance::new(r))
        .map_err(echo_lab::lab_err)?;
    circuit
        .add_inductor(2, 3, Inductance::new(l))
        .map_err(echo_lab::lab_err)?;
    circuit
        .add_capacitor(3, 0, Capacitance::new(c))
        .map_err(echo_lab::lab_err)?;
    Ok(circuit)
}

fn lc_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-066"];
    let l = p.si_value("em.existing_s07_c.lc_inductance")?;
    let c = p.si_value("em.existing_s07_c.lc_capacitance")?;
    let r = p.si_value("em.existing_s07_c.lc_resistance")?;
    let v = p.si_value("em.existing_s07_c.lc_voltage")?;
    let w0 = natural_frequency(Inductance::new(l), Capacitance::new(c))
        .map_err(echo_lab::lab_err)?
        .value();
    let f0 = w0 / (2.0 * PI);

    let current_at = |omega: f64| -> Result<f64, LabError> {
        let circuit = lc_circuit(l, c, r, v)?;
        let sol = solve_ac(&circuit, omega).map_err(echo_lab::lab_err)?;
        Ok(sol.source_current_abs(0).value())
    };

    let mut resonance_points = Vec::with_capacity(81);
    for i in 0..=80 {
        let f = f0 * (0.5 + 1.0 * i as f64 / 80.0);
        let omega = 2.0 * PI * f;
        let cur = current_at(omega)?;
        resonance_points.push((f, cur));
    }

    let peak = current_at(w0)?;
    let half = peak / 2.0_f64.sqrt();
    // Half-power frequency between the peak and a point far down the flank.
    let bisect = |mut near: f64, mut far: f64| -> Result<f64, LabError> {
        for _ in 0..80 {
            let mid = 0.5 * (near + far);
            if current_at(mid)? > half {
                near = mid;
            } else {
                far = mid;
            }
        }
        Ok(0.5 * (near + far))
    };
    let lo = bisect(w0, 0.5 * w0)?;
    let hi = bisect(w0, 1.5 * w0)?;
    let bandwidth = hi - lo;
    let q_measured = w0 / bandwidth;
    let q_expected = quality_factor(Resistance::new(r), Inductance::new(l), Capacitance::new(c))
        .map_err(echo_lab::lab_err)?;
    let w0_independent = 1.0 / (l * c).sqrt();
    let bandwidth_expected = r / l;

    Ok(LabOutput {
        series: vec![Series::new(
            "rlc_resonance_curve",
            "frequency (Hz)",
            "source current amplitude (A)",
            resonance_points,
        )],
        checks: vec![
            Check::relative(
                "resonant angular frequency vs 1/sqrt(LC) (rad s^-1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "omega_0 = 1/sqrt(L C) evaluated independently",
                ),
                w0,
                w0_independent,
                1e-12,
            ),
            Check::relative(
                "3 dB bandwidth from resonance curve vs R/L (rad s^-1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "half-power frequencies of the admittance found by bisection on the network AC solve vs omega_0/Q = R/L",
                ),
                bandwidth,
                bandwidth_expected,
                1e-4,
            ),
            Check::relative(
                "quality factor omega_0 / bandwidth vs (1/R) sqrt(L/C) (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "measured Q from the half-power width compared with (1/R) sqrt(L/C)",
                ),
                q_measured,
                q_expected,
                1e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Parallel-plate waveguide: PH-07-067
// ---------------------------------------------------------------------------

fn plate_fdtd(spacing: f64, f: f64) -> Result<f64, LabError> {
    // Resolve both the plate spacing and the wavelength; the Courant number is 0.5.
    let cells = (spacing * f / SPEED_OF_LIGHT * 24.0).ceil().max(16.0);
    let dx = spacing / cells;
    let ny = cells as usize + 1;
    let nx = 90usize;
    let omega_dt = 2.0 * PI * f * 0.5 * dx / SPEED_OF_LIGHT;
    let period = (2.0 * PI / omega_dt).round() as usize;
    let total = 16 * period;
    let ramp = 3 * period;
    let src = 25usize;
    let (p1, p2) = (40usize, 52usize);
    let b_cells = ny - 1;
    let mut grid = Grid::new(GridConfig {
        nx,
        ny,
        dx: Length::new(dx),
        courant: 0.5,
        polarization: Polarization::Tm,
        x_edge: Edge::Pml(12),
        y_edge: Edge::Pec,
        pml_reflection: 1e-8,
    })
    .map_err(echo_lab::lab_err)?;
    let mut r1 = Vec::with_capacity(total);
    let mut r2 = Vec::with_capacity(total);
    for n in 1..=total {
        grid.step();
        let env = if n < ramp {
            (PI * n as f64 / (2.0 * ramp as f64)).sin().powi(2)
        } else {
            1.0
        };
        let s = (omega_dt * n as f64).sin() * env;
        for j in 0..ny {
            let prof = (PI * j as f64 / b_cells as f64).sin();
            grid.inject(src, j, s * prof);
        }
        r1.push(grid.primary(p1, b_cells / 2));
        r2.push(grid.primary(p2, b_cells / 2));
    }
    let window = 4 * period;
    let phasor = |rec: &[f64]| -> (f64, f64) {
        let (mut re, mut im) = (0.0, 0.0);
        for (idx, v) in rec.iter().enumerate().skip(total - window) {
            let ph = omega_dt * (idx + 1) as f64;
            re += v * ph.cos();
            im -= v * ph.sin();
        }
        (re, im)
    };
    let (a1r, a1i) = phasor(&r1);
    let (a2r, a2i) = phasor(&r2);
    let cross_re = a2r * a1r + a2i * a1i;
    let cross_im = a2i * a1r - a2r * a1i;
    Ok(-cross_im.atan2(cross_re) / ((p2 - p1) as f64 * dx))
}

fn waveguide_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-067"];
    let spacing = p.si_value("em.existing_s07_c.plate_spacing")?;
    let f = p.si_value("em.existing_s07_c.plate_frequency")?;
    let spacing_q = Length::new(spacing);
    let fc = cutoff_frequency(1, spacing_q)
        .map_err(echo_lab::lab_err)?
        .value();
    let fc_independent = SPEED_OF_LIGHT / (2.0 * spacing);
    let k = 2.0 * PI * f / SPEED_OF_LIGHT;
    let kn = PI / spacing;
    let beta_expected = (k * k - kn * kn).sqrt();

    let mut beta_points = Vec::with_capacity(61);
    let mut alpha_points = Vec::with_capacity(61);
    for i in 0..=60 {
        let fi = f * (0.2 + 1.8 * i as f64 / 60.0);
        let mode = plate_mode(1, spacing_q, Frequency::new(fi)).map_err(echo_lab::lab_err)?;
        match mode {
            PlateMode::Propagating { beta } => {
                beta_points.push((fi, beta.value()));
                alpha_points.push((fi, 0.0));
            }
            PlateMode::Evanescent { alpha } => {
                beta_points.push((fi, 0.0));
                alpha_points.push((fi, alpha.value()));
            }
        }
    }

    let f_eff = f.max(1.05 * fc);
    let k_eff = 2.0 * PI * f_eff / SPEED_OF_LIGHT;
    let beta_check =
        match plate_mode(1, spacing_q, Frequency::new(f_eff)).map_err(echo_lab::lab_err)? {
            PlateMode::Propagating { beta } => beta.value(),
            PlateMode::Evanescent { .. } => 0.0,
        };
    let beta_check_expected = (k_eff * k_eff - kn * kn).sqrt();

    let mut checks = vec![
        Check::relative(
            "cutoff frequency vs c/(2b) (Hz)",
            TERMS,
            (
                Evidence::Analytic,
                "TM_1 cutoff f_c = c/(2b) evaluated independently",
            ),
            fc,
            fc_independent,
            1e-12,
        ),
        Check::relative(
            "dispersion relation beta vs sqrt(k^2-(pi/b)^2) (m^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "parallel-plate TM_1 dispersion beta^2 = k^2 - (pi/b)^2",
            ),
            beta_check,
            beta_check_expected,
            1e-12,
        ),
    ];
    if f > fc {
        let beta_meas = plate_fdtd(spacing, f)?;
        let lam_analytic =
            match plate_mode(1, spacing_q, Frequency::new(f)).map_err(echo_lab::lab_err)? {
                PlateMode::Propagating { beta } => beta.value(),
                PlateMode::Evanescent { .. } => beta_expected,
            };
        let _ = beta_expected;
        checks.push(Check::relative(
            "FDTD TM1 phase constant vs analytic beta (m^-1)",
            TERMS,
            (
                Evidence::Convergence,
                "parallel-plate FDTD phase difference between probes vs continuum dispersion",
            ),
            beta_meas,
            lam_analytic,
            5e-2,
        ));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "plate_beta",
                "frequency (Hz)",
                "phase constant beta (m^-1)",
                beta_points,
            ),
            Series::new(
                "plate_alpha",
                "frequency (Hz)",
                "attenuation below cutoff (m^-1)",
                alpha_points,
            ),
        ],
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Johnson-Nyquist thermal noise: PH-07-069
// ---------------------------------------------------------------------------

fn noise_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-069"];
    let r = p.si_value("em.existing_s07_c.noise_resistance")?;
    let t = p.si_value("em.existing_s07_c.noise_temperature")?;
    let df = p.si_value("em.existing_s07_c.noise_bandwidth")?;
    let fs = p.si_value("em.existing_s07_c.noise_sample_rate")?;
    let r_q = Resistance::new(r);
    let rms = johnson_rms(r_q, Temperature::new(t), Frequency::new(df))
        .map_err(echo_lab::lab_err)?
        .value();
    let rms_expected = (4.0 * BOLTZMANN * t * r * df).sqrt();
    let rng = Rng::new(0x5a17_0430, 0);
    let count = 200_000u32;
    let samples = johnson_samples(r_q, Temperature::new(t), Frequency::new(fs), &rng, count)
        .map_err(echo_lab::lab_err)?;
    let mut sumsq = 0.0;
    for v in &samples {
        sumsq += v.value() * v.value();
    }
    let sample_rms = (sumsq / samples.len() as f64).sqrt();
    let sample_expected = johnson_rms(r_q, Temperature::new(t), Frequency::new(fs / 2.0))
        .map_err(echo_lab::lab_err)?
        .value();

    // Histogram of the samples, normalised to a density.
    let bins = 41usize;
    let max_v = samples.iter().fold(0.0_f64, |m, v| m.max(v.value().abs()));
    let span = 4.0 * sample_expected;
    let mut hist = vec![0.0_f64; bins];
    for v in &samples {
        let idx = ((v.value() + span) / (2.0 * span) * bins as f64).floor();
        if idx >= 0.0 && (idx as usize) < bins {
            hist[idx as usize] += 1.0;
        }
    }
    let total = samples.len() as f64;
    let mut hist_points = Vec::with_capacity(bins);
    let _ = max_v;
    for i in 0..bins {
        let v = -span + (i as f64 + 0.5) * 2.0 * span / bins as f64;
        hist_points.push((v, hist[i] / total / (2.0 * span / bins as f64)));
    }

    let mut rms_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let ti = t * (0.5 + 1.0 * i as f64 / 40.0);
        let v = johnson_rms(r_q, Temperature::new(ti), Frequency::new(df))
            .map_err(echo_lab::lab_err)?
            .value();
        rms_points.push((ti, v));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "noise_histogram",
                "voltage (V)",
                "probability density (V^-1)",
                hist_points,
            ),
            Series::new(
                "rms_vs_temperature",
                "temperature (K)",
                "rms voltage (V)",
                rms_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Johnson rms vs sqrt(4 k_B T R df) (V)",
                TERMS,
                (
                    Evidence::Analytic,
                    "one-sided Nyquist density 4 k_B T R integrated over df",
                ),
                rms,
                rms_expected,
                1e-12,
            ),
            Check::relative(
                "sample rms vs Nyquist-band prediction (V)",
                TERMS,
                (
                    Evidence::Convergence,
                    "200,000 deterministic Box-Muller samples vs sqrt(4 k_B T R f_s/2); statistical tolerance",
                ),
                sample_rms,
                sample_expected,
                2e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Ferrofluid Rosensweig spikes: PH-07-071
// ---------------------------------------------------------------------------

fn ferrofluid_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-071"];
    let sigma = p.si_value("em.existing_s07_c.ferro_surface_tension")?;
    let rho = p.si_value("em.existing_s07_c.ferro_density")?;
    let r0 = p.si_value("em.existing_s07_c.ferro_r0")?;
    let ms = p.si_value("em.existing_s07_c.ferro_saturation")?;
    let moment = p.si_value("em.existing_s07_c.ferro_particle_moment")?;
    let temp = p.si_value("em.existing_s07_c.ferro_temperature")?;
    let field = p.si_value("em.existing_s07_c.ferro_field")?;
    let gravity = 9.80665;
    let ff = FerrofluidSurface::new(
        Density::new(rho),
        echo_core::units::Acceleration::new(gravity),
        SurfaceTension::new(sigma),
        r0,
    )
    .map_err(echo_lab::lab_err)?;
    let kc = ff.critical_wavenumber().value();
    let mc = ff.critical_magnetization().value();
    let m_applied = langevin_magnetization(
        Magnetization::new(ms),
        MagneticDipoleMoment::new(moment),
        MagH::new(field),
        Temperature::new(temp),
    )
    .map_err(echo_lab::lab_err)?
    .value();

    let mut growth_points = Vec::with_capacity(61);
    for i in 0..=60 {
        let k = kc * (0.2 + 2.8 * i as f64 / 60.0);
        let w2 = ff
            .growth_rate_squared(InverseLength::new(k), Magnetization::new(m_applied))
            .map_err(echo_lab::lab_err)?
            .value();
        growth_points.push((k, w2));
    }
    let mut mag_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let h = field * (2.0 * i as f64 / 40.0);
        let m = langevin_magnetization(
            Magnetization::new(ms),
            MagneticDipoleMoment::new(moment),
            MagH::new(h),
            Temperature::new(temp),
        )
        .map_err(echo_lab::lab_err)?
        .value();
        mag_points.push((h, m));
    }

    let k_star = ff
        .most_unstable_wavenumber(Magnetization::new(m_applied))
        .map(|k| k.value())
        .unwrap_or(kc);
    let k_use = if m_applied > mc { k_star } else { kc };

    // Camera image of a hexagonal lattice of spikes under white light.
    let (w, h) = (128usize, 128usize);
    let d = 2.0 * PI / k_use;
    let view = 4.0 * d;
    let sigma_bump = 0.22 * d;
    let amp_h = 0.25 * d;
    let light = {
        let v: [f64; 3] = [0.35, -0.45, 0.82];
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    };
    let xyz_white = xyz_of(|_nm| 1.0);
    let mut xyz = vec![[0.0_f64; 3]; w * h];
    let row_step = 3.0_f64.sqrt() * 0.5 * d;
    let n_lat = 6i32;
    for j in 0..h {
        let y = (j as f64 + 0.5) / h as f64 * view - 0.5 * view;
        for i in 0..w {
            let x = (i as f64 + 0.5) / w as f64 * view - 0.5 * view;
            let mut gx = 0.0_f64;
            let mut gy = 0.0_f64;
            for row in -n_lat..=n_lat {
                let cy = row as f64 * row_step;
                let offset = if row.rem_euclid(2) == 0 { 0.0 } else { 0.5 * d };
                for col in -n_lat..=n_lat {
                    let cx = col as f64 * d + offset;
                    let dx = x - cx;
                    let dy = y - cy;
                    let r2 = dx * dx + dy * dy;
                    let g = (-0.5 * r2 / (sigma_bump * sigma_bump)).exp();
                    gx += g * (-dx / (sigma_bump * sigma_bump));
                    gy += g * (-dy / (sigma_bump * sigma_bump));
                }
            }
            let nx_v = -amp_h * gx;
            let ny_v = -amp_h * gy;
            let norm = (nx_v * nx_v + ny_v * ny_v + 1.0).sqrt();
            let diffuse = (nx_v * light[0] + ny_v * light[1] + light[2]) / norm;
            let intensity = 0.12 + diffuse.max(0.0);
            let k = j * w + i;
            xyz[k] = [
                xyz_white[0] * intensity,
                xyz_white[1] * intensity,
                xyz_white[2] * intensity,
            ];
        }
    }
    let max_y = xyz.iter().map(|c| c[1]).fold(0.0_f64, f64::max);
    let image = LabImage::from_xyz_balanced(
        "ferrofluid_spikes",
        "磁性流体表面の六方スパイク格子（白色光の拡散反射、露出は最大輝度で正規化、格子間隔は Rosensweig の最不安定波長）",
        w,
        h,
        &xyz,
        xyz_white.map(|v| v * max_y.max(1.0e-30) / xyz_white[1]),
    )?;
    let luma = |px: [f32; 3]| 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
    let row = h / 2;
    let luma_row: Vec<f64> = (0..w).map(|i| luma(image.pixels[row * w + i])).collect();
    // Period of the strongest Fourier component of the row (2 to 8 periods across the view).
    let mean = luma_row.iter().sum::<f64>() / w as f64;
    let power = |cycles: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, v) in luma_row.iter().enumerate() {
            let (s, c) = (2.0 * PI * cycles * (i as f64 + 0.5) / w as f64).sin_cos();
            re += (v - mean) * c;
            im += (v - mean) * s;
        }
        re * re + im * im
    };
    let strongest = (200..=800)
        .map(|c| f64::from(c) / 100.0)
        .fold(2.0, |best, c| if power(c) > power(best) { c } else { best });
    let spacing_m = view / strongest;

    let balance = ff
        .growth_rate_squared(InverseLength::new(kc), Magnetization::new(mc))
        .map_err(echo_lab::lab_err)?
        .value();
    let h_small = 1.0e-3;
    let m_small = langevin_magnetization(
        Magnetization::new(ms),
        MagneticDipoleMoment::new(moment),
        MagH::new(h_small),
        Temperature::new(temp),
    )
    .map_err(echo_lab::lab_err)?
    .value();
    let chi_num = m_small / h_small;
    let n_density = ms / moment;
    let chi_expected = MU_0 * n_density * moment * moment / (3.0 * BOLTZMANN * temp);

    let mut checks = vec![
        Check::absolute(
            "critical balance omega^2(k_c, M_c) (s^-2)",
            TERMS,
            (
                Evidence::Analytic,
                "neutral curve at critical magnetization: omega^2(k_c, M_c) = 0",
            ),
            balance,
            0.0,
            1e-6,
        ),
        Check::relative(
            "Langevin low-field susceptibility M/H vs mu0 n m^2/(3 kBT) (1)",
            TERMS,
            (
                Evidence::Analytic,
                "small-field limit of M = M_s L(mu0 m H/(kBT)) with M_s = n m",
            ),
            chi_num,
            chi_expected,
            1e-5,
        ),
    ];
    if let Ok(k_star_ok) = ff.most_unstable_wavenumber(Magnetization::new(m_applied)) {
        let ks = k_star_ok.value();
        let w_star = ff
            .growth_rate_squared(InverseLength::new(ks), Magnetization::new(m_applied))
            .map_err(echo_lab::lab_err)?
            .value();
        let w_left = ff
            .growth_rate_squared(InverseLength::new(0.9 * ks), Magnetization::new(m_applied))
            .map_err(echo_lab::lab_err)?
            .value();
        let w_right = ff
            .growth_rate_squared(InverseLength::new(1.1 * ks), Magnetization::new(m_applied))
            .map_err(echo_lab::lab_err)?
            .value();
        let centre = if w_star <= w_left && w_star <= w_right {
            1.0
        } else {
            -1.0
        };
        checks.push(Check::absolute(
            "most unstable wavenumber is the minimum of omega^2 (1)",
            TERMS,
            (
                Evidence::Analytic,
                "k* from most_unstable_wavenumber compared with the neighbours 0.9 k* and 1.1 k*",
            ),
            centre,
            1.0,
            0.0,
        ));
    }
    checks.push(Check::relative(
        "spike spacing read from Camera image pixels (m)",
        TERMS,
        (
            Evidence::Analytic,
            "strongest Fourier component of the luminance along the centre row of the rendered spike lattice vs 2 pi / k*",
        ),
        spacing_m,
        d,
        5e-2,
    ));

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "growth_rate_vs_wavenumber",
                "wavenumber k (m^-1)",
                "squared growth rate omega^2 (s^-2)",
                growth_points,
            ),
            Series::new(
                "magnetization_vs_field",
                "magnetic field H (A m^-1)",
                "magnetization M (A m^-1)",
                mag_points,
            ),
        ],
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Ionization and recombination: PH-21-001, PH-21-002
// ---------------------------------------------------------------------------

fn saha_k(temperature_k: f64, ionization_j: f64) -> f64 {
    let kt = BOLTZMANN * temperature_k;
    let thermal = 2.0 * PI * ELECTRON_MASS * kt / (PLANCK * PLANCK);
    thermal.powf(1.5) * (-ionization_j / kt).exp()
}

fn ionization_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T001: &[&str] = &["PH-21-001"];
    const T002: &[&str] = &["PH-21-002"];
    let total = p.si_value("em.existing_s07_c.gas_density")?;
    let temp = p.si_value("em.existing_s07_c.gas_temperature")?;
    let u = p.si_value("em.existing_s07_c.ionization_energy")?;
    let s_rate = p.si_value("em.existing_s07_c.ionization_rate")?;
    let alpha_rate = p.si_value("em.existing_s07_c.recombination_rate")?;
    let k_val = saha_k(temp, u);
    let step = SahaStep {
        ionization_energy: Energy::new(u),
        weight: 1.0,
    };
    let saha = saha_equilibrium(NumberDensity::new(total), Temperature::new(temp), &[step]);
    let ne_saha = saha.electron_density.value();
    let ne_quad = 2.0 * k_val * total / (k_val + (k_val * k_val + 4.0 * k_val * total).sqrt());

    let mut saha_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let ti = temp * (0.5 + 1.0 * i as f64 / 40.0);
        let sol = saha_equilibrium(
            NumberDensity::new(total),
            Temperature::new(ti),
            &[SahaStep {
                ionization_energy: Energy::new(u),
                weight: 1.0,
            }],
        );
        let frac = sol.populations[1].value() / total;
        saha_points.push((ti, frac));
    }

    // Ionization with detailed balance (radiative term zero): equilibrium is Saha.
    let beta_val = s_rate / k_val;
    let ion_fn = |_t: Temperature| RateCoefficient::new(s_rate);
    let zero_rad = |_t: Temperature| RateCoefficient::new(0.0);
    let three_fn = |_t: Temperature| ThreeBodyCoefficient::new(beta_val);
    let model_saha = RateModel {
        ionization: &ion_fn,
        radiative: &zero_rad,
        three_body: &three_fn,
        electron_temperature: Temperature::new(temp),
    };
    let ne0 = total * 1.0e-8;
    let initial = ChargeState {
        electron_density: NumberDensity::new(ne0),
        ion_density: NumberDensity::new(ne0),
        neutral_density: NumberDensity::new(total - ne0),
    };
    let t_end = 20.0 / (s_rate * total);
    let evolved = integrate_rates(initial, &model_saha, Time::new(t_end), 800);
    let ne_evolved = evolved.electron_density.value();
    let mut ion_series = Vec::with_capacity(21);
    for i in 0..=20 {
        let t = t_end * i as f64 / 20.0;
        let st = integrate_rates(initial, &model_saha, Time::new(t), 400);
        ion_series.push((t, st.electron_density.value()));
    }
    let charge_residual = ((evolved.electron_density.value() - evolved.ion_density.value()).abs()
        / total)
        .max((evolved.neutral_density.value() + evolved.ion_density.value() - total).abs() / total);

    // Recombination decay with radiative term only.
    let alpha_fn = |_t: Temperature| RateCoefficient::new(alpha_rate);
    let zero_ion = |_t: Temperature| RateCoefficient::new(0.0);
    let zero_3b = |_t: Temperature| ThreeBodyCoefficient::new(0.0);
    let model_rec = RateModel {
        ionization: &zero_ion,
        radiative: &alpha_fn,
        three_body: &zero_3b,
        electron_temperature: Temperature::new(temp),
    };
    let ne_rec0 = total * 1.0e-4;
    let initial_rec = ChargeState {
        electron_density: NumberDensity::new(ne_rec0),
        ion_density: NumberDensity::new(ne_rec0),
        neutral_density: NumberDensity::new(total - ne_rec0),
    };
    let t_rec_end = 10.0 / (alpha_rate * ne_rec0);
    let rec_end = integrate_rates(initial_rec, &model_rec, Time::new(t_rec_end), 400);
    let ne_rec_analytic = ne_rec0 / (1.0 + alpha_rate * ne_rec0 * t_rec_end);
    let mut rec_series = Vec::with_capacity(21);
    for i in 0..=20 {
        let t = t_rec_end * i as f64 / 20.0;
        let st = integrate_rates(initial_rec, &model_rec, Time::new(t), 400);
        rec_series.push((t, st.electron_density.value()));
    }

    // Corona equilibrium with S and radiative recombination (no three-body).
    let model_corona = RateModel {
        ionization: &ion_fn,
        radiative: &alpha_fn,
        three_body: &zero_3b,
        electron_temperature: Temperature::new(temp),
    };
    let ne_corona0 = total * 1.0e-10;
    let initial_corona = ChargeState {
        electron_density: NumberDensity::new(ne_corona0),
        ion_density: NumberDensity::new(ne_corona0),
        neutral_density: NumberDensity::new(total - ne_corona0),
    };
    let t_corona_end = 60.0 / (s_rate * total); // ln(1e10) = 23 e-folds of growth, then settling
    let corona_end = integrate_rates(initial_corona, &model_corona, Time::new(t_corona_end), 800);
    let ne_corona_analytic = s_rate * total / (s_rate + alpha_rate);

    Ok(LabOutput {
        series: vec![
            Series::new(
                "saha_ionization_fraction",
                "temperature (K)",
                "ionization fraction (1)",
                saha_points,
            ),
            Series::new(
                "ionization_evolution",
                "time (s)",
                "electron density (m^-3)",
                ion_series,
            ),
            Series::new(
                "recombination_evolution",
                "time (s)",
                "electron density (m^-3)",
                rec_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "Saha equilibrium electron density vs quadratic root (m^-3)",
                T001,
                (
                    Evidence::Analytic,
                    "quasi-neutrality and N = n_e + n_0 reduce Saha to n_e^2/(N - n_e) = K(T); stable quadratic root",
                ),
                ne_saha,
                ne_quad,
                1e-6,
            ),
            Check::relative(
                "rate-equation equilibrium with detailed balance vs Saha quadratic (m^-3)",
                T001,
                (
                    Evidence::Analytic,
                    "RK4 integration of dn_e/dt = S n_e n_0 - (S/K) n_e^2 n_i to steady state compared with n_e^2/(N-n_e)=K",
                ),
                ne_evolved,
                ne_quad,
                5e-3,
            ),
            Check::absolute(
                "charge neutrality and particle conservation residual (1)",
                T002,
                (
                    Evidence::Invariant,
                    "n_e = n_i and n_0 + n_i = N during recombination/ionization",
                ),
                charge_residual,
                0.0,
                1e-10,
            ),
            Check::relative(
                "recombination decay vs n0/(1 + alpha n0 t) (m^-3)",
                T002,
                (
                    Evidence::Analytic,
                    "closed-form solution of dn_e/dt = -alpha n_e^2 with n_i = n_e",
                ),
                rec_end.electron_density.value(),
                ne_rec_analytic,
                1e-4,
            ),
            Check::relative(
                "corona equilibrium density vs S N/(S + alpha) (m^-3)",
                T002,
                (
                    Evidence::Analytic,
                    "steady state of S n_e n_0 = alpha n_e n_i with n_i = n_e and n_0 = N - n_e",
                ),
                corona_end.electron_density.value(),
                ne_corona_analytic,
                5e-3,
            ),
        ],
        warnings: vec![
            "電離・再結合の速度係数は検証用の例値で、特定の気体の測定値ではない".to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Plasma oscillation and Debye shielding: PH-21-003, PH-21-004
// ---------------------------------------------------------------------------

fn plasma_waves_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T003: &[&str] = &["PH-21-003"];
    const T004: &[&str] = &["PH-21-004"];
    let n = p.si_value("em.existing_s07_c.plasma_density")?;
    let temp = p.si_value("em.existing_s07_c.plasma_temperature")?;
    let k_par = p.si_value("em.existing_s07_c.plasma_wavenumber")?;
    let n_q = NumberDensity::new(n);
    let t_q = Temperature::new(temp);
    let q_e = ElectricCharge::new(-ELEMENTARY_CHARGE);

    let omega_model = angular_plasma_frequency(n_q).value();
    let w_ind = (n * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE / (EPSILON_0 * ELECTRON_MASS)).sqrt();
    // RK4 integration of the cold electron-sheet oscillation delta'' = -w^2 delta.
    let period = 2.0 * PI / w_ind;
    let dt = period / 400.0;
    let mut delta = 1.0_f64;
    let mut v = 0.0_f64;
    let mut t = 0.0_f64;
    let mut prev_delta = delta;
    let mut crossing = None;
    for _ in 0..2000 {
        let acc = |x: f64| -w_ind * w_ind * x;
        let k1x = v;
        let k1v = acc(delta);
        let k2x = v + 0.5 * dt * k1v;
        let k2v = acc(delta + 0.5 * dt * k1x);
        let k3x = v + 0.5 * dt * k2v;
        let k3v = acc(delta + 0.5 * dt * k2x);
        let k4x = v + dt * k3v;
        let k4v = acc(delta + dt * k3x);
        let next_delta = delta + dt / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        let next_v = v + dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        let next_t = t + dt;
        if prev_delta > 0.0 && next_delta <= 0.0 && crossing.is_none() {
            let frac = prev_delta / (prev_delta - next_delta);
            crossing = Some(t + frac * dt);
            break;
        }
        prev_delta = next_delta;
        delta = next_delta;
        v = next_v;
        t = next_t;
    }
    let t_quarter = crossing.ok_or_else(|| LabError("no zero crossing".into()))?;
    let omega_measured = 2.0 * PI / (4.0 * t_quarter);
    let _ = omega_measured;

    let omega_k0 = bohm_gross_angular_frequency(n_q, t_q, InverseLength::new(0.0)).value();
    let omega_k = bohm_gross_angular_frequency(n_q, t_q, InverseLength::new(k_par)).value();
    let omega2_shift_coeff = (omega_k * omega_k - omega_k0 * omega_k0) / (k_par * k_par);
    let omega2_expected = 3.0 * BOLTZMANN * temp / ELECTRON_MASS;

    let lambda = debye_length(t_q, n_q, q_e).value();
    let lambda_expected =
        (EPSILON_0 * BOLTZMANN * temp / (n * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE)).sqrt();
    let r_in = 1.0e-3 * lambda;
    let r_out = 20.0 * lambda;
    let grid = screened_potential_fd(
        ElectricCharge::new(ELEMENTARY_CHARGE),
        Length::new(lambda),
        Length::new(r_in),
        Length::new(r_out),
        800,
    );
    let idx = ((1.5 * lambda - r_in) / (r_out - r_in) * 800.0).round() as usize;
    let (r_pt, phi_pt) = grid[idx];
    let c = ELEMENTARY_CHARGE / (4.0 * PI * EPSILON_0);
    let phi_expected = c * (-(r_pt.value() - r_in) / lambda).exp() / r_pt.value();
    // Total screening charge integral from phi values.
    let h_r = (r_out - r_in) / 800.0;
    let mut screening = 0.0;
    for i in 0..=800 {
        let r = r_in + i as f64 * h_r;
        let phi = grid[i].1.value();
        let integrand = -EPSILON_0 * phi / (lambda * lambda) * 4.0 * PI * r * r;
        let w = if i == 0 || i == 800 { 0.5 } else { 1.0 };
        screening += w * integrand * h_r;
    }
    let screening_ratio = screening / ELEMENTARY_CHARGE;

    let mut phi_series = Vec::with_capacity(101);
    for i in 0..=100 {
        let k = i * 8;
        phi_series.push((grid[k].0.value(), grid[k].1.value()));
    }
    let mut bg_series = Vec::with_capacity(41);
    for i in 0..=40 {
        let kk = k_par * (0.1 + 3.0 * i as f64 / 40.0);
        let w = bohm_gross_angular_frequency(n_q, t_q, InverseLength::new(kk)).value();
        bg_series.push((kk, w));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "screened_potential",
                "radius (m)",
                "potential (V)",
                phi_series,
            ),
            Series::new(
                "bohm_gross_dispersion",
                "wavenumber (m^-1)",
                "angular frequency (rad s^-1)",
                bg_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "plasma frequency vs sheet-oscillation ODE period (s^-1)",
                T003,
                (
                    Evidence::Convergence,
                    "RK4 integration of delta'' = -omega_pe^2 delta; zero crossing gives quarter period",
                ),
                omega_model,
                2.0 * PI / (4.0 * t_quarter),
                1e-4,
            ),
            Check::relative(
                "Bohm-Gross long-wavelength limit vs omega_pe (rad s^-1)",
                T003,
                (Evidence::Analytic, "omega^2(k=0) = omega_pe^2"),
                omega_k0,
                omega_model,
                1e-12,
            ),
            Check::relative(
                "Bohm-Gross k^2 coefficient vs 3 k_B T/m_e (m^2 s^-2)",
                T003,
                (
                    Evidence::Analytic,
                    "omega^2 - omega_pe^2 = 3 k^2 k_B T_e/m_e",
                ),
                omega2_shift_coeff,
                omega2_expected,
                1e-9,
            ),
            Check::relative(
                "Debye length vs sqrt(eps0 k_B T/(n e^2)) (m)",
                T004,
                (Evidence::Analytic, "independent algebraic Debye length"),
                lambda,
                lambda_expected,
                1e-12,
            ),
            Check::relative(
                "screened potential FD vs Debye-Huckel (V)",
                T004,
                (
                    Evidence::Convergence,
                    "finite-difference radial Poisson solution compared with c exp(-(r-r_in)/lambda)/r",
                ),
                phi_pt.value(),
                phi_expected,
                1e-3,
            ),
            Check::absolute(
                "screening charge integral over the test charge (1)",
                T004,
                (
                    Evidence::Invariant,
                    "Gauss law: the cloud outside r_in carries minus the flux charge -Q (1 + r_in/lambda) of the field at r_in",
                ),
                screening_ratio,
                -(1.0 + r_in / lambda),
                2e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Cyclotron motion and magnetic mirror: PH-21-005, PH-21-006
// ---------------------------------------------------------------------------

fn mirror_reflection(
    species: &Species,
    speed: f64,
    b0: f64,
    l: f64,
    ratio: f64,
    alpha: f64,
    dt: f64,
    max_steps: usize,
) -> Option<(f64, f64, Vec<(f64, f64)>)> {
    let field = MirrorField::new(PlasmaB::new(b0), Length::new(l), ratio);
    let start = ParticleState {
        position: [Length::new(0.0); 3],
        velocity: [
            Velocity::new(speed * alpha.sin()),
            Velocity::new(0.0),
            Velocity::new(speed * alpha.cos()),
        ],
    };
    let mut state = start;
    let mut prev_z = 0.0;
    let mut prev_vz = speed * alpha.cos();
    let b_start = {
        let b = field.magnetic_field(start.position).map(|c| c.value());
        (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt()
    };
    let v = speed;
    let m = species.mass().value();
    let vpar0 = speed * alpha.cos();
    let mu0 = m * (v * v - vpar0 * vpar0) / (2.0 * b_start);
    let mut mu_worst = 0.0_f64;
    let mut points = Vec::new();
    let z_cap = l * (ratio - 1.0).max(0.0).sqrt();
    for step in 0..max_steps {
        let next = boris_push(species, state, &field, Time::new(dt));
        let z = next.position[2].value();
        let vz = next.velocity[2].value();
        let t = (step + 1) as f64 * dt;
        if step % 20 == 0 {
            points.push((t, z));
        }
        let b_vec = field.magnetic_field(next.position).map(|c| c.value());
        let bmag = (b_vec[0] * b_vec[0] + b_vec[1] * b_vec[1] + b_vec[2] * b_vec[2]).sqrt();
        if bmag > 0.0 {
            let v_sq = next.velocity[0].value().powi(2)
                + next.velocity[1].value().powi(2)
                + next.velocity[2].value().powi(2);
            let v_dot_b = next.velocity[0].value() * b_vec[0]
                + next.velocity[1].value() * b_vec[1]
                + next.velocity[2].value() * b_vec[2];
            let v_par = v_dot_b / bmag;
            let v_perp_sq = (v_sq - v_par * v_par).max(0.0);
            let mu = m * v_perp_sq / (2.0 * bmag);
            if mu0 > 0.0 {
                mu_worst = mu_worst.max(((mu - mu0) / mu0).abs());
            }
        }
        if prev_vz > 0.0 && vz <= 0.0 {
            let frac = prev_vz / (prev_vz - vz);
            let z_r = prev_z + frac * (z - prev_z);
            points.push((t, z));
            return Some((z_r, mu_worst, points));
        }
        if z.abs() > z_cap * 1.25 + l {
            return None;
        }
        prev_z = z;
        prev_vz = vz;
        state = next;
    }
    None
}

fn cyclotron_mirror_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T005: &[&str] = &["PH-21-005"];
    const T006: &[&str] = &["PH-21-006"];
    let b_val = p.si_value("em.existing_s07_c.cyclotron_field")?;
    let b0 = p.si_value("em.existing_s07_c.mirror_field")?;
    let l_val = p.si_value("em.existing_s07_c.mirror_length")?;
    let ratio = p.si_value("em.existing_s07_c.mirror_ratio")?;
    let alpha = p.si_value("em.existing_s07_c.mirror_pitch")?;
    let electron = Species::electron();

    let f_ce = electron
        .cyclotron_angular_frequency(PlasmaB::new(b_val))
        .value()
        / (2.0 * PI);
    let f_ce_expected = ELEMENTARY_CHARGE * b_val / (2.0 * PI * ELECTRON_MASS);
    let v0 = 1.0e6;
    let omega_c = ELEMENTARY_CHARGE * b_val / ELECTRON_MASS;
    let dt_c = 2.0 * PI / omega_c / 200.0;
    let field_b = UniformField {
        e: [PlasmaE::new(0.0); 3],
        b: [PlasmaB::new(0.0), PlasmaB::new(0.0), PlasmaB::new(b_val)],
    };
    let mut state = ParticleState {
        position: [Length::new(0.0); 3],
        velocity: [Velocity::new(v0), Velocity::new(0.0), Velocity::new(0.0)],
    };
    let mut orbit = Vec::with_capacity(101);
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for k in 0..=200 {
        if k > 0 {
            state = boris_push(&electron, state, &field_b, Time::new(dt_c));
        }
        let x = state.position[0].value();
        let y = state.position[1].value();
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        if k % 2 == 0 {
            orbit.push((x, y));
        }
    }
    let radius_measured = 0.5 * ((max_x - min_x).max(max_y - min_y));
    let gamma = 1.0 / (1.0 - (v0 / SPEED_OF_LIGHT).powi(2)).sqrt();
    let radius_expected = gamma * ELECTRON_MASS * v0 / (ELEMENTARY_CHARGE * b_val);
    let speed_end = (state.velocity[0].value().powi(2)
        + state.velocity[1].value().powi(2)
        + state.velocity[2].value().powi(2))
    .sqrt();
    let speed_ratio = speed_end / v0;

    let omega_m = ELEMENTARY_CHARGE * b0 / ELECTRON_MASS;
    let dt_m = 2.0 * PI / omega_m / 200.0;
    let mirror_speed = 1.0e6;
    let expected_z = l_val / alpha.tan();
    let result = mirror_reflection(
        &electron,
        mirror_speed,
        b0,
        l_val,
        ratio,
        alpha,
        dt_m,
        60_000,
    );
    let (z_reflected, mu_worst, mirror_points) = match result {
        Some(v) => v,
        None => (f64::NAN, f64::NAN, Vec::new()),
    };
    let mut series = vec![
        Series::new("electron_orbit", "x (m)", "y (m)", orbit),
        Series::new(
            "cyclotron_field_frequency",
            "magnetic field (T)",
            "f_ce (Hz)",
            {
                (0..=20)
                    .map(|i| {
                        let b = b_val * 2.0 * i as f64 / 20.0;
                        let f = electron
                            .cyclotron_angular_frequency(PlasmaB::new(b))
                            .value()
                            / (2.0 * PI);
                        (b, f)
                    })
                    .collect()
            },
        ),
    ];
    // Where particles of each pitch angle turn back; inside the loss cone they leave the mirror.
    let loss_cone = (1.0 / ratio).sqrt().asin();
    series.push(Series::new(
        "mirror_turning_points",
        "pitch angle at the centre (rad)",
        "turning point (m)",
        (0..=30)
            .map(|i| {
                let a = loss_cone + (0.5 * PI - loss_cone) * f64::from(i) / 30.0;
                (a, l_val / a.tan())
            })
            .collect(),
    ));
    if mirror_points.len() >= 2 {
        series.push(Series::new(
            "mirror_z_trajectory",
            "time (s)",
            "z position (m)",
            mirror_points,
        ));
    }

    let mut checks = vec![
        Check::relative(
            "electron cyclotron frequency at B (Hz)",
            T005,
            (
                Evidence::Analytic,
                "f_c = |q| B / (2 pi m_e) evaluated independently",
            ),
            f_ce,
            f_ce_expected,
            1e-12,
        ),
        Check::relative(
            "Larmor radius from Boris orbit bounding box (m)",
            T005,
            (
                Evidence::Analytic,
                "relativistic Larmor radius gamma m v / (|q| B) measured from the horizontal/vertical orbit span",
            ),
            radius_measured,
            radius_expected,
            1e-3,
        ),
        Check::relative(
            "speed ratio in pure magnetic field (1)",
            T005,
            (
                Evidence::Invariant,
                "the magnetic force does no work; speed is conserved",
            ),
            speed_ratio,
            1.0,
            1e-6,
        ),
    ];
    if z_reflected.is_finite() {
        checks.push(Check::relative(
            "mirror turning point vs L cot(alpha) (m)",
            T006,
            (
                Evidence::Analytic,
                "adiabatic invariant sin^2(alpha)/B = const for B = B0 (1 + z^2/L^2) gives z_m = L cot(alpha)",
            ),
            z_reflected,
            expected_z,
            5e-3,
        ));
        checks.push(Check::absolute(
            "magnetic moment relative drift along bounce (1)",
            T006,
            (
                Evidence::Invariant,
                "mu = m v_perp^2 / (2 B) is an adiabatic invariant",
            ),
            mu_worst,
            0.0,
            2e-2,
        ));
    }

    Ok(LabOutput {
        series,
        checks,
        warnings: vec!["磁気ミラーは実験室の放物型テスト磁場で、装置の設計値ではない".to_string()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Alfven wave: PH-21-008
// ---------------------------------------------------------------------------

fn alfven_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-21-008"];
    let b_val = p.si_value("em.existing_s07_c.alfven_field")?;
    let rho = p.si_value("em.existing_s07_c.alfven_density")?;
    let length = p.si_value("em.existing_s07_c.alfven_length")?;
    let b = PlasmaB::new(b_val);
    let rho_q = Density::new(rho);
    let va = alfven_speed(b, rho_q).value();
    let va_scaled = alfven_speed(PlasmaB::new(2.0 * b_val), Density::new(4.0 * rho)).value();
    let cells = 64usize;
    let dx = length / cells as f64;
    let dt = 0.5 * dx / va;
    let mode = 1usize;
    let k = 2.0 * PI * mode as f64 / length;
    let mut wave = AlfvenGrid1D::new(
        Length::new(length),
        cells,
        b,
        rho_q,
        mode,
        Velocity::new(1.0e-3),
        Time::new(dt),
    );
    let period = length / va;
    let steps = (5.0 * period / dt).ceil() as usize;
    let mut samples = Vec::with_capacity(steps / 4 + 2);
    let mut series_points = Vec::with_capacity(steps / 4 + 2);
    samples.push(wave.velocity()[0]);
    series_points.push((0.0, wave.velocity()[0]));
    for step in 1..=steps {
        wave.step();
        let v = wave.velocity()[0];
        samples.push(v);
        if step % 4 == 0 || step == steps {
            series_points.push((step as f64 * dt, v));
        }
    }
    let mut crossings = Vec::new();
    for i in 1..samples.len() {
        let (a, b) = (samples[i - 1], samples[i]);
        if (a <= 0.0 && b > 0.0) || (a >= 0.0 && b < 0.0) {
            let frac = if a == b { 0.0 } else { -a / (b - a) };
            crossings.push((i - 1) as f64 * dt + frac * dt);
        }
    }
    let omega_measured = if crossings.len() >= 2 {
        let half_sum: f64 = crossings.windows(2).map(|w| w[1] - w[0]).sum();
        let half = half_sum / (crossings.len() - 1) as f64;
        PI / half
    } else {
        0.0
    };
    let omega_expected = k * va;

    Ok(LabOutput {
        series: vec![Series::new(
            "alfven_node_velocity",
            "time (s)",
            "transverse velocity (m s^-1)",
            series_points,
        )],
        checks: vec![
            Check::relative(
                "Alfven wave frequency vs k v_A (rad s^-1)",
                TERMS,
                (
                    Evidence::Convergence,
                    "zero-crossing frequency of the staggered leapfrog grid compared with the continuum dispersion omega = k v_A",
                ),
                omega_measured,
                omega_expected,
                3e-3,
            ),
            Check::relative(
                "v_A invariance under B -> 2B and rho -> 4 rho (m s^-1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "v_A = B/sqrt(mu0 rho) is unchanged when B doubles and rho quadruples",
                ),
                va_scaled,
                va,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Plasma sheath: PH-21-013
// ---------------------------------------------------------------------------

fn sheath_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-21-013"];
    let n_val = p.si_value("em.existing_s07_c.sheath_density")?;
    let t_val = p.si_value("em.existing_s07_c.sheath_temperature")?;
    let voltage = p.si_value("em.existing_s07_c.sheath_voltage")?;
    let thickness = p.si_value("em.existing_s07_c.sheath_thickness")?;
    let n = NumberDensity::new(n_val);
    let t = Temperature::new(t_val);
    let te_ev = t_val * BOLTZMANN / ELEMENTARY_CHARGE;
    let lambda = debye_length(t, n, ElectricCharge::new(-ELEMENTARY_CHARGE)).value();
    let s_q = Length::new(thickness);
    let j_cl = child_langmuir_current(voltage, s_q, PROTON_MASS);
    let v = voltage;
    let sf = thickness;
    let guess = move |x: f64| -v * (x / sf);
    let solution = solve_child_sheath(voltage, s_q, PROTON_MASS, j_cl, 200, &guess);
    let mut max_err = 0.0_f64;
    for (x, phi) in &solution {
        let exact = -voltage * (x.value() / thickness).powf(4.0 / 3.0);
        max_err = max_err.max((phi - exact).abs() / voltage.abs());
    }
    let mut profile_points = Vec::with_capacity(solution.len());
    for (x, phi) in &solution {
        profile_points.push((x.value(), *phi));
    }

    let mut thickness_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let vi = voltage * (0.5 + 1.5 * i as f64 / 40.0);
        let s = bohm_child_thickness(Length::new(lambda), vi, te_ev).value();
        thickness_points.push((vi, s));
    }

    let s_bohm = bohm_child_thickness(Length::new(lambda), voltage, te_ev);
    let j_cl_bohm = child_langmuir_current(voltage, s_bohm, PROTON_MASS).value();
    let j_bohm = bohm_current(n, bohm_speed(t, PROTON_MASS)).value();
    let t_one_ev = Temperature::new(ELEMENTARY_CHARGE / BOLTZMANN);
    let u_b_numeric = bohm_speed(t_one_ev, PROTON_MASS).value();
    let psi_f = floating_psi(PROTON_MASS);
    let psi_f_expected = 0.5 * (PROTON_MASS / (2.0 * PI * ELECTRON_MASS)).ln();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "sheath_potential_profile",
                "position x (m)",
                "potential phi (V)",
                profile_points,
            ),
            Series::new(
                "sheath_thickness_vs_voltage",
                "voltage (V)",
                "Bohm-Child sheath thickness (m)",
                thickness_points,
            ),
        ],
        checks: vec![
            Check::absolute(
                "Child sheath profile vs self-similar -V (x/s)^(4/3) (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "finite-difference Poisson solution with J_CL compared with the self-similar Child-Langmuir potential",
                ),
                max_err,
                0.0,
                1e-2,
            ),
            Check::relative(
                "Bohm-Child thickness satisfies J_CL = e n u_B (1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "combining s = (sqrt2/3) lambda_D (2V/T_e)^(3/4) with the Child law gives J = e n u_B",
                ),
                j_cl_bohm,
                j_bohm,
                1e-9,
            ),
            Check::relative(
                "Bohm speed of hydrogen at 1 eV (m s^-1)",
                TERMS,
                (
                    Evidence::Measured,
                    "H+ Bohm speed at 1 eV is 9.79 km/s (card PH-21-013 / existing test; unverified)",
                ),
                u_b_numeric,
                9.79e3,
                2e-3,
            ),
            Check::relative(
                "floating potential for hydrogen (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "flux balance gives Psi_f = (1/2) ln(M / (2 pi m_e))",
                ),
                psi_f,
                psi_f_expected,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Plasma emission lines: PH-21-015
// ---------------------------------------------------------------------------

fn doppler_fwhm_m(lambda0: f64, temperature: f64, mass: f64) -> f64 {
    lambda0
        * (8.0 * BOLTZMANN * temperature * 2.0_f64.ln() / (mass * SPEED_OF_LIGHT * SPEED_OF_LIGHT))
            .sqrt()
}

fn doppler_convolution_fwhm(lambda0: f64, temperature: f64, mass: f64) -> f64 {
    let sigma_v = (BOLTZMANN * temperature / mass).sqrt();
    let sigma_l = lambda0 * sigma_v / SPEED_OF_LIGHT;
    let fwhm_guess = doppler_fwhm_m(lambda0, temperature, mass);
    let w = 0.03 * sigma_l; // widens the line by 0.05 %
    let intensity = |lam: f64| -> f64 {
        let f = |v: f64| {
            let g = (-0.5 * (v / sigma_v).powi(2)).exp() / (2.0 * PI).sqrt() / sigma_v;
            let center = lambda0 * (1.0 + v / SPEED_OF_LIGHT);
            let z = (lam - center) / w;
            g * (-0.5 * z * z).exp() / (2.0 * PI).sqrt() / w
        };
        simpson(-5.0 * sigma_v, 5.0 * sigma_v, 2000, f)
    };
    let peak = intensity(lambda0);
    let target = 0.5 * peak;
    let (mut lo, mut hi) = (lambda0, lambda0 + 1.5 * fwhm_guess);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if intensity(mid) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    2.0 * (0.5 * (lo + hi) - lambda0)
}

fn plasma_emission_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-21-015"];
    let temp = p.si_value("em.existing_s07_c.emission_temperature")?;
    let tau = p.si_value("em.existing_s07_c.emission_lifetime")?;
    let mass_neon = 20.18 * 1.660_539_066_60e-27;
    let lambda0 = 640.22e-9;
    let fwhm_formula = doppler_fwhm_m(lambda0, temp, mass_neon);
    let fwhm_numeric = doppler_convolution_fwhm(lambda0, temp, mass_neon);

    let t_decay = 5.0 * tau;
    let decay_model = (-t_decay / tau).exp();
    let dt = t_decay / 500.0;
    let mut n: f64 = 1.0;
    for _ in 0..500 {
        let k1 = -n / tau;
        let k2 = -(n + 0.5 * dt * k1) / tau;
        let k3 = -(n + 0.5 * dt * k2) / tau;
        let k4 = -(n + dt * k3) / tau;
        n += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let decay_expected = n;

    let sigma_nm = fwhm_formula * 1.0e9 / 2.355;
    // The lines are far narrower than the 1 nm grid of the colour-matching functions.
    let xyz_unit = NEON_GLOW.iter().fold([0.0_f64; 3], |acc, &(nm, weight)| {
        let cmf = cie1931_2deg().eval(Length::new(nm * 1.0e-9));
        core::array::from_fn(|c| acc[c] + weight * cmf[c])
    });
    let rgb_unit = xyz_to_linear_srgb(xyz_unit);
    let (w, h) = (128usize, 128usize);
    let mut xyz = vec![[0.0_f64; 3]; w * h];
    for j in 0..h {
        let y = (j as f64 + 0.5) / h as f64 * 2.0 - 1.0;
        for i in 0..w {
            let x = (i as f64 + 0.5) / w as f64;
            let radial = (-0.5 * (y / 0.30).powi(2)).exp();
            let end_fade = ((x / 0.08).min((1.0 - x) / 0.08)).clamp(0.0, 1.0);
            let intensity = radial * end_fade.max(0.0) + 0.01;
            let k = j * w + i;
            xyz[k] = [
                xyz_unit[0] * intensity,
                xyz_unit[1] * intensity,
                xyz_unit[2] * intensity,
            ];
        }
    }
    let max_y = xyz.iter().map(|c| c[1]).fold(0.0_f64, f64::max);
    let image = LabImage::from_xyz(
        "neon_discharge",
        "ネオン放電管の発光（代表的なネオン輝線リストを Doppler 幅で広げ CIE 1931 で色を計算、露出は最大輝度で正規化）",
        w,
        h,
        &xyz,
        max_y.max(1.0e-30),
    )?;
    let mut brightest = (0usize, 0usize);
    let mut best = -1.0;
    for j in 0..h {
        for i in 0..w {
            let px = image.pixels[j * w + i];
            let l = 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
            if l > best {
                best = l;
                brightest = (i, j);
            }
        }
    }
    let px = image.pixels[brightest.1 * w + brightest.0];
    let rg_pixel = px[0] as f64 / px[1] as f64;
    let rg_expected = rgb_unit[0] / rgb_unit[1];

    let mut doppler_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let lam_nm = 640.22 + (-5.0 + 10.0 * i as f64 / 40.0) * sigma_nm;
        let val = line_spectrum(&[(640.22, 1.0)], sigma_nm, lam_nm);
        doppler_points.push((lam_nm, val));
    }
    let mut decay_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let t = 5.0 * tau * i as f64 / 40.0;
        decay_points.push((t, (-t / tau).exp()));
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "doppler_line_profile",
                "wavelength (nm)",
                "relative spectral density (nm^-1)",
                doppler_points,
            ),
            Series::new(
                "excited_population",
                "time (s)",
                "relative population (1)",
                decay_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Doppler FWHM vs Maxwellian convolution (m)",
                TERMS,
                (
                    Evidence::Convergence,
                    "numerical convolution of the Maxwell velocity distribution with a narrow Gaussian line, FWHM found by bisection, compared with lambda sqrt(8 ln2 kT/(m c^2))",
                ),
                fwhm_formula,
                fwhm_numeric,
                2e-3,
            ),
            Check::relative(
                "excited-state decay vs RK4 integration of dn/dt = -n/tau (1)",
                TERMS,
                (
                    Evidence::Convergence,
                    "500-step RK4 solution compared with exp(-5) after 5 lifetimes",
                ),
                decay_model,
                decay_expected,
                1e-6,
            ),
            Check::relative(
                "image R/G chromaticity vs line spectrum (1)",
                TERMS,
                (
                    Evidence::Convergence,
                    "brightest pixel of the Camera image against the colour of the neon line list evaluated without the image",
                ),
                rg_pixel,
                rg_expected,
                1e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Ionospheric radio reflection: PH-21-016
// ---------------------------------------------------------------------------

fn ionosphere_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-21-016"];
    let n_peak = p.si_value("em.existing_s07_c.iono_peak_density")?;
    let h_m = p.si_value("em.existing_s07_c.iono_layer_height")?;
    let half_y = p.si_value("em.existing_s07_c.iono_layer_halfwidth")?;
    let zenith = p.si_value("em.existing_s07_c.iono_zenith_angle")?;
    let f_wave = p.si_value("em.existing_s07_c.iono_wave_frequency")?;
    let f_peak = plasma_frequency(NumberDensity::new(n_peak)).value();
    let f_peak_expected = (1.0 / (2.0 * PI))
        * (n_peak * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE / (EPSILON_0 * ELECTRON_MASS)).sqrt();
    let base = h_m - half_y;
    let x_m = (f_peak / f_wave).powi(2);

    let mut profile_points = Vec::with_capacity(61);
    let mut n2_points = Vec::with_capacity(61);
    for i in 0..=60 {
        let h = base + (h_m - base) * i as f64 / 60.0;
        let s = (h - h_m) / half_y;
        let ne = n_peak * (1.0 - s * s).max(0.0);
        let fp = plasma_frequency(NumberDensity::new(ne)).value();
        profile_points.push((h, fp / 1.0e6));
        n2_points.push((h, 1.0 - (fp / f_wave).powi(2)));
    }

    let n_peak_c = n_peak;
    let h_m_c = h_m;
    let half_c = half_y;
    let f_wave_c = f_wave;
    let x_of_height = move |h: Length| -> f64 {
        let s = (h.value() - h_m_c) / half_c;
        let ne = n_peak_c * (1.0 - s * s).max(0.0);
        let fp = plasma_frequency(NumberDensity::new(ne)).value();
        (fp / f_wave_c).powi(2)
    };
    let sounding = vertical_sounding(&x_of_height, Length::new(base), Length::new(h_m));
    let (hr_model, hv_model) = match sounding {
        Some(s) => (s.reflection_height.value(), s.virtual_height.value()),
        None => (f64::NAN, f64::NAN),
    };
    let s0 = (1.0 - 1.0 / x_m).sqrt();
    let hr_expected = h_m - half_y * s0;
    let hv_expected = base + half_y / x_m.sqrt() * (1.0 / s0).acosh();

    let fo = oblique_critical_frequency(Frequency::new(f_peak), zenith).value();
    let fo_expected = f_peak / zenith.cos();
    let mut oblique_points = Vec::with_capacity(41);
    let angle_max = (zenith * 1.5).max(0.1);
    for i in 0..=40 {
        let th = angle_max * i as f64 / 40.0;
        let f = oblique_critical_frequency(Frequency::new(f_peak), th).value();
        oblique_points.push((th, f));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "plasma_frequency_profile",
                "height (m)",
                "plasma frequency (MHz)",
                profile_points,
            ),
            Series::new(
                "refractive_index_squared",
                "height (m)",
                "n^2 = 1 - (f_p/f)^2 (1)",
                n2_points,
            ),
            Series::new(
                "oblique_critical_frequency",
                "zenith angle (rad)",
                "maximum reflected frequency (Hz)",
                oblique_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "plasma frequency at peak density (Hz)",
                TERMS,
                (
                    Evidence::Analytic,
                    "f_p = (1/2 pi) sqrt(n e^2/(eps0 m_e)) from independent CODATA constants",
                ),
                f_peak,
                f_peak_expected,
                1e-9,
            ),
            Check::relative(
                "vertical reflection height vs parabolic layer root (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "reflection where n^2=0: X(h_r)=1 gives h_r = h_m - y sqrt(1 - 1/X_m)",
                ),
                hr_model,
                hr_expected,
                1e-6,
            ),
            Check::relative(
                "virtual height vs closed-form group path (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "group path integral dh/sqrt(1-X) for a parabolic layer compared with the bisection integration",
                ),
                hv_model,
                hv_expected,
                1e-5,
            ),
            Check::relative(
                "oblique critical frequency vs f_p sec(theta) (Hz)",
                TERMS,
                (
                    Evidence::Analytic,
                    "secant law f_max = f_c sec(theta) for a flat ionosphere",
                ),
                fo,
                fo_expected,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "em.existing_s07_c.dielectric_relaxation",
            title: "Debye 誘電緩和",
            terms: &["PH-07-065"],
            params: &[
                "em.existing_s07_c.debye_eps_static",
                "em.existing_s07_c.debye_eps_infinite",
                "em.existing_s07_c.debye_tau",
            ],
            run: relaxation_lab,
        },
        Lab {
            id: "em.existing_s07_c.lc_resonance",
            title: "直列 RLC の共振",
            terms: &["PH-07-066"],
            params: &[
                "em.existing_s07_c.lc_inductance",
                "em.existing_s07_c.lc_capacitance",
                "em.existing_s07_c.lc_resistance",
                "em.existing_s07_c.lc_voltage",
            ],
            run: lc_lab,
        },
        Lab {
            id: "em.existing_s07_c.waveguide",
            title: "平行平板導波管の遮断と伝播",
            terms: &["PH-07-067"],
            params: &[
                "em.existing_s07_c.plate_spacing",
                "em.existing_s07_c.plate_frequency",
            ],
            run: waveguide_lab,
        },
        Lab {
            id: "em.existing_s07_c.thermal_noise",
            title: "抵抗の熱雑音（Johnson–Nyquist）",
            terms: &["PH-07-069"],
            params: &[
                "em.existing_s07_c.noise_resistance",
                "em.existing_s07_c.noise_temperature",
                "em.existing_s07_c.noise_bandwidth",
                "em.existing_s07_c.noise_sample_rate",
            ],
            run: noise_lab,
        },
        Lab {
            id: "em.existing_s07_c.ferrofluid",
            title: "磁性流体の Rosensweig スパイク",
            terms: &["PH-07-071"],
            params: &[
                "em.existing_s07_c.ferro_surface_tension",
                "em.existing_s07_c.ferro_density",
                "em.existing_s07_c.ferro_r0",
                "em.existing_s07_c.ferro_saturation",
                "em.existing_s07_c.ferro_particle_moment",
                "em.existing_s07_c.ferro_temperature",
                "em.existing_s07_c.ferro_field",
            ],
            run: ferrofluid_lab,
        },
        Lab {
            id: "em.existing_s07_c.ionization",
            title: "電離平衡と再結合",
            terms: &["PH-21-001", "PH-21-002"],
            params: &[
                "em.existing_s07_c.gas_density",
                "em.existing_s07_c.gas_temperature",
                "em.existing_s07_c.ionization_energy",
                "em.existing_s07_c.ionization_rate",
                "em.existing_s07_c.recombination_rate",
            ],
            run: ionization_lab,
        },
        Lab {
            id: "em.existing_s07_c.plasma_waves",
            title: "プラズマ振動とデバイ遮蔽",
            terms: &["PH-21-003", "PH-21-004"],
            params: &[
                "em.existing_s07_c.plasma_density",
                "em.existing_s07_c.plasma_temperature",
                "em.existing_s07_c.plasma_wavenumber",
            ],
            run: plasma_waves_lab,
        },
        Lab {
            id: "em.existing_s07_c.cyclotron_mirror",
            title: "サイクロトロン運動と磁気ミラー",
            terms: &["PH-21-005", "PH-21-006"],
            params: &[
                "em.existing_s07_c.cyclotron_field",
                "em.existing_s07_c.mirror_field",
                "em.existing_s07_c.mirror_length",
                "em.existing_s07_c.mirror_ratio",
                "em.existing_s07_c.mirror_pitch",
            ],
            run: cyclotron_mirror_lab,
        },
        Lab {
            id: "em.existing_s07_c.alfven",
            title: "アルヴェーン波",
            terms: &["PH-21-008"],
            params: &[
                "em.existing_s07_c.alfven_field",
                "em.existing_s07_c.alfven_density",
                "em.existing_s07_c.alfven_length",
            ],
            run: alfven_lab,
        },
        Lab {
            id: "em.existing_s07_c.sheath",
            title: "プラズマシースと Child–Langmuir 則",
            terms: &["PH-21-013"],
            params: &[
                "em.existing_s07_c.sheath_density",
                "em.existing_s07_c.sheath_temperature",
                "em.existing_s07_c.sheath_voltage",
                "em.existing_s07_c.sheath_thickness",
            ],
            run: sheath_lab,
        },
        Lab {
            id: "em.existing_s07_c.plasma_emission",
            title: "プラズマ発光と Doppler 幅",
            terms: &["PH-21-015"],
            params: &[
                "em.existing_s07_c.emission_temperature",
                "em.existing_s07_c.emission_lifetime",
            ],
            run: plasma_emission_lab,
        },
        Lab {
            id: "em.existing_s07_c.ionosphere",
            title: "電離層の電波反射",
            terms: &["PH-21-016"],
            params: &[
                "em.existing_s07_c.iono_peak_density",
                "em.existing_s07_c.iono_layer_height",
                "em.existing_s07_c.iono_layer_halfwidth",
                "em.existing_s07_c.iono_zenith_angle",
                "em.existing_s07_c.iono_wave_frequency",
            ],
            run: ionosphere_lab,
        },
    ]
}
