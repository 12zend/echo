//! Labs of T-0402: MHD waves, magnetic reconnection, pinch effect, plasma
//! instability, magnetic confinement and cold plasma.
//!
//! Terms: PH-21-007, PH-21-009, PH-21-010, PH-21-011, PH-21-012, PH-21-014

use echo_core::units::{
    Acceleration, Density, ElectricCharge, ElectricCurrent, Energy, InverseLength, Length, Mass,
    Pressure, Temperature, Time, Velocity,
};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::mhd::cold_plasma;
use crate::mhd::confinement;
use crate::mhd::ideal;
use crate::mhd::instability;
use crate::mhd::pinch;
use crate::mhd::reconnection;
use crate::mhd::{ElectricalConductivity, MhdError};
use crate::plasma::constants::{ELECTRON_MASS, ELEMENTARY_CHARGE, MU_0, PLANCK, PROTON_MASS};
use crate::plasma::{ElectricField, MagneticFluxDensity, NumberDensity};

const P_MHD_B: &str = "em.mhd.magnetic_field";
const P_MHD_BSCALE: &str = "em.plasma.magnetic_field.scale";
const P_MHD_SIGMA: &str = "em.mhd.conductivity";
const P_MHD_SSCALE: &str = "em.plasma.conductivity.scale";
const P_MHD_RHO: &str = "em.mhd.density";

const P_REC_SCALE: &str = "em.plasma.reconnection.resistivity_scale";
const P_REC_L: &str = "em.plasma.reconnection.length";
const P_REC_VA: &str = "em.plasma.reconnection.alfven_speed";
const P_REC_ETA: &str = "em.plasma.reconnection.magnetic_diffusivity";

const P_PINCH_I: &str = "em.pinch.current";
const P_PINCH_A: &str = "em.pinch.radius";

const P_INST_UP: &str = "em.instability.density_upper";
const P_INST_LO: &str = "em.instability.density_lower";
const P_INST_G: &str = "em.instability.gravity";
const P_INST_K: &str = "em.instability.wavenumber";
const P_INST_B: &str = "em.instability.magnetic_field";
const P_INST_ANG: &str = "em.instability.angle";
const P_INST_TENS: &str = "em.plasma.instability.magnetic_tension.scale";

const P_CONF_B: &str = "em.confinement.magnetic_field";
const P_CONF_BSCALE: &str = "em.plasma.magnetic_field.scale";
const P_CONF_E: &str = "em.confinement.electron_energy";
const P_CONF_EFIELD: &str = "em.confinement.electric_field";

const P_CP_TE: &str = "em.cold_plasma.electron_temperature";
const P_CP_TG: &str = "em.cold_plasma.gas_temperature";
const P_CP_N: &str = "em.cold_plasma.neutral_density";
const P_CP_EI: &str = "em.cold_plasma.ionization_energy";
const P_CP_KI: &str = "em.cold_plasma.ionization_rate";
const P_CP_KISCALE: &str = "em.plasma.ionization.rate.scale";

fn lab_err(e: MhdError) -> LabError {
    LabError(e.to_string())
}

fn image_range(field: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in field {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !(lo.is_finite() && hi.is_finite()) {
        return (0.0, 1.0);
    }
    if hi - lo < 1e-30 {
        (lo - 1.0, hi + 1.0)
    } else {
        (lo, hi)
    }
}

// ---------------------------------------------------------------------------
// PH-21-007: MHD behavior
// ---------------------------------------------------------------------------

/// Initial shear Alfvén wave on a periodic grid.
fn alfven_wave_cells(
    n: usize,
    length: f64,
    _bx: f64,
    rho: f64,
    pressure: f64,
    amplitude: f64,
    sign: f64,
) -> Vec<ideal::MhdState> {
    let k = 2.0 * core::f64::consts::PI / length;
    let mut cells = Vec::with_capacity(n);
    for i in 0..n {
        let x = i as f64 * length / n as f64;
        let by = amplitude * (k * x).cos();
        let uy = sign * by / (MU_0 * rho).sqrt();
        cells.push(ideal::MhdState {
            rho,
            ux: 0.0,
            uy,
            uz: 0.0,
            pressure,
            by,
            bz: 0.0,
        });
    }
    cells
}

/// Returns the phase speed of the k = 2 pi / L Fourier mode after a short run.
fn measured_alfven_speed(
    bx: f64,
    rho: f64,
    pressure: f64,
    sigma: f64,
    steps: usize,
) -> Result<f64, LabError> {
    let n = 64usize;
    let length = 1.0_f64;
    let dx = length / n as f64;
    let k = 2.0 * core::f64::consts::PI / length;
    let amplitude = 1.0e-4 * bx.max(1e-6);
    let mut cells = alfven_wave_cells(n, length, bx, rho, pressure, amplitude, -1.0);
    let eta = ideal::magnetic_diffusivity(ElectricalConductivity::new(sigma)).map_err(lab_err)?;
    let v_fast = (bx * bx / (MU_0 * rho) + 1.4 * pressure / rho)
        .sqrt()
        .max(1.0e-9);
    let dt = 0.4 * dx / v_fast;
    let initial_phase = {
        let mut im = 0.0;
        let mut re = 0.0;
        for (i, c) in cells.iter().enumerate() {
            let x = i as f64 * dx;
            re += c.by * (k * x).cos();
            im += -c.by * (k * x).sin();
        }
        im.atan2(re)
    };
    for _ in 0..steps {
        cells = ideal::central_step(
            &cells,
            MagneticFluxDensity::new(bx),
            Length::new(dx),
            Time::new(dt),
            1.4,
            eta,
        )
        .map_err(lab_err)?;
    }
    let mut re = 0.0;
    let mut im = 0.0;
    for (i, c) in cells.iter().enumerate() {
        let x = i as f64 * dx;
        re += c.by * (k * x).cos();
        im += -c.by * (k * x).sin();
    }
    let phase = im.atan2(re);
    let mut delta = phase - initial_phase;
    while delta > core::f64::consts::PI {
        delta -= core::f64::consts::TAU;
    }
    while delta < -core::f64::consts::PI {
        delta += core::f64::consts::TAU;
    }
    let t_total = dt * steps as f64;
    Ok((delta / (k * t_total)).abs())
}

/// Measures resistive decay of a pure B_y Fourier mode with B_x = 0.
fn measured_resistive_decay(
    rho: f64,
    pressure: f64,
    sigma: f64,
    steps: usize,
    dt: f64,
) -> Result<f64, LabError> {
    let n = 64usize;
    let length = 1.0_f64;
    let dx = length / n as f64;
    let k = 2.0 * core::f64::consts::PI / length;
    let amplitude = 1.0e-4;
    let mut cells = Vec::with_capacity(n);
    for i in 0..n {
        let x = i as f64 * dx;
        cells.push(ideal::MhdState {
            rho,
            ux: 0.0,
            uy: 0.0,
            uz: 0.0,
            pressure,
            by: amplitude * (k * x).cos(),
            bz: 0.0,
        });
    }
    let eta = ideal::magnetic_diffusivity(ElectricalConductivity::new(sigma)).map_err(lab_err)?;
    let initial = amplitude;
    for _ in 0..steps {
        cells = ideal::central_step(
            &cells,
            MagneticFluxDensity::new(0.0),
            Length::new(dx),
            Time::new(dt),
            1.4,
            eta,
        )
        .map_err(lab_err)?;
    }
    let mut re = 0.0;
    for (i, c) in cells.iter().enumerate() {
        let x = i as f64 * dx;
        re += c.by * (k * x).cos();
    }
    Ok((2.0 * re / (n as f64 * initial)).abs())
}

fn mhd_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-21-007"];
    let bx_param = p.si_value(P_MHD_B)?;
    let bx_scale = p.get_f64(P_MHD_BSCALE)?;
    let sigma_param = p.si_value(P_MHD_SIGMA)?;
    let sigma_scale = p.get_f64(P_MHD_SSCALE)?;
    let rho = p.si_value(P_MHD_RHO)?;
    let bx = bx_param * bx_scale;
    let sigma = sigma_param * sigma_scale;
    let eta = ideal::magnetic_diffusivity(ElectricalConductivity::new(sigma)).map_err(lab_err)?;

    let mut speed_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let b = bx * (0.2 + 1.8 * i as f64 / 40.0);
        let v =
            ideal::alfven_speed(MagneticFluxDensity::new(b), Density::new(rho)).map_err(lab_err)?;
        speed_curve.push((b, v.value()));
    }

    let mut decay_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let k = 1.0 + 99.0 * i as f64 / 40.0;
        let rate = ideal::resistive_decay_rate(eta, InverseLength::new(k)).map_err(lab_err)?;
        decay_curve.push((k, rate.value()));
    }

    // Short central-scheme Alfvén wave run for the wave-speed check.
    let speed_measured = measured_alfven_speed(bx, rho, 1.0, sigma, 30)?;

    // Brio-Wu shock tube in normalized units (B scaled by sqrt(mu_0)).
    let n_bw = 64usize;
    let dx_bw = 1.0 / n_bw as f64;
    let scale_b = MU_0.sqrt();
    let bx_bw = 0.75 * scale_b;
    let mut bw = Vec::with_capacity(n_bw);
    for i in 0..n_bw {
        let left = (i as f64 + 0.5) * dx_bw < 0.5;
        let cell = if left {
            ideal::MhdState {
                rho: 1.0,
                ux: 0.0,
                uy: 0.0,
                uz: 0.0,
                pressure: 1.0,
                by: 1.0 * scale_b,
                bz: 0.0,
            }
        } else {
            ideal::MhdState {
                rho: 0.125,
                ux: 0.0,
                uy: 0.0,
                uz: 0.0,
                pressure: 0.1,
                by: -scale_b,
                bz: 0.0,
            }
        };
        bw.push(cell);
    }
    let mass_initial: f64 = bw.iter().map(|c| c.rho * dx_bw).sum();
    let bw_steps = 160usize;
    let dt_bw = 0.1 / bw_steps as f64;
    let mut snapshots: Vec<Vec<f64>> = Vec::new();
    snapshots.push(bw.iter().map(|c| c.rho).collect());
    for step in 0..bw_steps {
        bw = ideal::rusanov_step(
            &bw,
            MagneticFluxDensity::new(bx_bw),
            Length::new(dx_bw),
            Time::new(dt_bw),
            2.0,
            0.0,
        )
        .map_err(lab_err)?;
        if step % 4 == 3 {
            snapshots.push(bw.iter().map(|c| c.rho).collect());
        }
    }
    let mass_final: f64 = bw.iter().map(|c| c.rho * dx_bw).sum();
    let mass_drift = (mass_final - mass_initial) / mass_initial;

    const IMG: usize = 144;
    let mut field_map = vec![0.0; IMG * IMG];
    for iy in 0..IMG {
        let sidx = iy * (snapshots.len() - 1) / (IMG - 1);
        let snap = &snapshots[sidx];
        for ix in 0..IMG {
            let pos = ix as f64 / (IMG - 1) as f64 * (snap.len() - 1) as f64;
            let i0 = (pos.floor() as usize).min(snap.len() - 2);
            let frac = pos - i0 as f64;
            let rho_i = snap[i0] * (1.0 - frac) + snap[i0 + 1] * frac;
            field_map[iy * IMG + ix] = rho_i.max(1e-12).log10();
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "brio_wu_density",
        format!("log10(rho), Brio-Wu x 0..1, t 0..0.1 (normalized units), range {lo:.2}..{hi:.2}"),
        IMG,
        IMG,
        &field_map,
        (lo, hi),
    )?;

    let mut bw_profile = Vec::with_capacity(n_bw);
    for (i, c) in bw.iter().enumerate() {
        bw_profile.push(((i as f64 + 0.5) * dx_bw, c.rho));
    }

    let solar_b = 5.0e-9;
    let solar_rho = 5.0e6 * PROTON_MASS;
    let va_solar = ideal::alfven_speed(MagneticFluxDensity::new(solar_b), Density::new(solar_rho))
        .map_err(lab_err)?
        .value();
    let va_solar_expected = solar_b / (MU_0 * solar_rho).sqrt();
    let va_analytic = bx / (MU_0 * rho).sqrt();

    // Resistive decay of a pure Fourier mode over 20 steps of 1e-5 s.
    let dt_decay = 1.0e-5;
    let decay_measured = measured_resistive_decay(rho, 1.0, sigma, 20, dt_decay)?;
    let k_decay = core::f64::consts::TAU;
    let decay_expected = (-eta * k_decay * k_decay * dt_decay * 20.0).exp();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "alfven_speed_field",
                "magnetic flux density (T)",
                "Alfvén speed (m s^-1)",
                speed_curve,
            ),
            Series::new(
                "resistive_decay_k",
                "wavenumber (m^-1)",
                "resistive decay rate (s^-1)",
                decay_curve,
            ),
            Series::new(
                "brio_wu_density_final",
                "x (normalized)",
                "density rho (normalized)",
                bw_profile,
            ),
        ],
        checks: vec![
            Check::relative(
                "solar-wind Alfvén speed (m s^-1)",
                term,
                (
                    Evidence::Analytic,
                    "v_A = |B| / sqrt(mu_0 rho), n = 5e6 m^-3, B = 5 nT, proton mass",
                ),
                va_solar,
                va_solar_expected,
                1e-9,
            ),
            Check::relative(
                "measured shear Alfvén wave phase speed (m s^-1)",
                term,
                (
                    Evidence::Convergence,
                    "second-order central MHD time step vs analytic v_A = B_x / sqrt(mu_0 rho)",
                ),
                speed_measured,
                va_analytic,
                2e-2,
            ),
            Check::relative(
                "resistive decay of a Fourier mode",
                term,
                (
                    Evidence::Convergence,
                    "explicit diffusion step vs exp(-eta_m k^2 t)",
                ),
                decay_measured,
                decay_expected,
                1e-3,
            ),
            Check::absolute(
                "mass conservation drift in the Brio-Wu run",
                term,
                (
                    Evidence::Invariant,
                    "periodic finite-volume flux conserves total mass",
                ),
                mass_drift,
                0.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-21-009: magnetic reconnection
// ---------------------------------------------------------------------------

fn reconnection_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-21-009"];
    let scale = p.get_f64(P_REC_SCALE)?;
    let length = Length::new(p.si_value(P_REC_L)?);
    let va = Velocity::new(p.si_value(P_REC_VA)?);
    let eta = p.si_value(P_REC_ETA)? * scale;

    let mut rate_s = Vec::with_capacity(81);
    for i in 0..=80 {
        let s = 10.0_f64.powf(2.0 + 4.0 * i as f64 / 80.0);
        let m = reconnection::reconnection_rate(s).map_err(lab_err)?;
        rate_s.push((s, m));
    }
    let inflow = (0..=40)
        .map(|i| {
            let s = 10.0_f64.powf(1.0 + 5.0 * f64::from(i) / 40.0);
            Ok((
                s,
                reconnection::inflow_speed(va, s).map_err(lab_err)?.value(),
            ))
        })
        .collect::<Result<Vec<_>, LabError>>()?;
    let mut rate_l = Vec::with_capacity(41);
    for i in 0..=40 {
        let l = length.value() * (0.1 + 1.9 * i as f64 / 40.0);
        let s = reconnection::lundquist_number(Length::new(l), va, eta).map_err(lab_err)?;
        let m = reconnection::reconnection_rate(s).map_err(lab_err)?;
        rate_l.push((l, m));
    }

    const IMG: usize = 144;
    let mut field_map = vec![0.0; IMG * IMG];
    for iy in 0..IMG {
        let va_here = va.value() * (0.5 + 1.0 * iy as f64 / (IMG - 1) as f64);
        for ix in 0..IMG {
            let l = length.value() * (0.1 + 1.9 * ix as f64 / (IMG - 1) as f64);
            let s = reconnection::lundquist_number(Length::new(l), Velocity::new(va_here), eta)
                .map_err(lab_err)?;
            let m = reconnection::reconnection_rate(s).map_err(lab_err)?;
            field_map[iy * IMG + ix] = m.log10();
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "reconnection_rate_map",
        format!("log10(M), L 0.1..2 L0, v_A 0.5..1.5 v_A0, range {lo:.2}..{hi:.2}"),
        IMG,
        IMG,
        &field_map,
        (lo, hi),
    )?;

    // Independent bisection of the coupled Sweet-Parker conditions.
    let l0 = 1.0_f64;
    let va0 = 1.0_f64;
    let eta0 = 0.01_f64;
    let s0 = va0 * l0 / eta0;
    let mut lo_d = 1e-12_f64;
    let mut hi_d = l0;
    for _ in 0..100 {
        let mid = 0.5 * (lo_d + hi_d);
        let f = eta0 / mid - va0 * mid / l0;
        if f > 0.0 {
            lo_d = mid;
        } else {
            hi_d = mid;
        }
    }
    let m_bisect = 0.5 * (lo_d + hi_d) / l0;
    let m_model = reconnection::sweet_parker_rate(s0).map_err(lab_err)?;
    let m2 = reconnection::sweet_parker_rate(1.0e4).map_err(lab_err)?;
    let m1 = reconnection::sweet_parker_rate(1.0e2).map_err(lab_err)?;
    let slope = (m2 / m1).ln() / (1.0e4_f64 / 1.0e2_f64).ln();

    let delta = reconnection::current_sheet_thickness(length, 100.0).map_err(lab_err)?;
    let vin = reconnection::inflow_speed(va, 100.0).map_err(lab_err)?;
    let flux_ratio = vin.value() * length.value() / (va.value() * delta.value());
    let plasmoid = reconnection::reconnection_rate(1.0e5).map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "reconnection_rate_S",
                "Lundquist number S",
                "reconnection rate M",
                rate_s,
            ),
            Series::new(
                "inflow_speed_S",
                "Lundquist number S",
                "inflow speed (m s^-1)",
                inflow,
            ),
            Series::new(
                "reconnection_rate_length",
                "current-sheet half-length (m)",
                "reconnection rate M",
                rate_l,
            ),
        ],
        checks: vec![
            Check::relative(
                "Sweet-Parker rate from independent bisection",
                term,
                (
                    Evidence::Convergence,
                    "bisection of eta_m/delta = v_A delta/L (coupled mass-flux and Ohmic balance) vs S^{-1/2}",
                ),
                m_model,
                m_bisect,
                1e-9,
            ),
            Check::relative(
                "Sweet-Parker log-log slope 1e2..1e4",
                term,
                (
                    Evidence::Analytic,
                    "M = S^{-1/2} gives slope d ln M / d ln S = -1/2",
                ),
                slope,
                -0.5,
                1e-6,
            ),
            Check::relative(
                "plasmoid-regime rate at S = 1e5",
                term,
                (
                    Evidence::Analytic,
                    "S > S_c gives M ~= 0.01 (Loureiro et al. 2007; unverified value)",
                ),
                plasmoid,
                0.01,
                1e-12,
            ),
            Check::relative(
                "Sweet-Parker mass-flux balance v_in L / (v_A delta)",
                term,
                (
                    Evidence::Invariant,
                    "mass conservation v_in L = v_out delta with v_out = v_A",
                ),
                flux_ratio,
                1.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-21-010: pinch effect
// ---------------------------------------------------------------------------

fn pinch_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-21-010"];
    let current = ElectricCurrent::new(p.si_value(P_PINCH_I)?);
    let radius = Length::new(p.si_value(P_PINCH_A)?);

    let mut field_curve = Vec::with_capacity(81);
    for i in 0..=80 {
        let r = 2.0 * radius.value() * i as f64 / 80.0;
        let b = pinch::pinch_magnetic_field(current, radius, Length::new(r)).map_err(lab_err)?;
        field_curve.push((r, b.value()));
    }
    let mut pressure_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let r = radius.value() * i as f64 / 40.0;
        let pr = pinch::pinch_pressure_profile(current, radius, Pressure::new(0.0), Length::new(r))
            .map_err(lab_err)?;
        pressure_curve.push((r, pr.value()));
    }

    const IMG: usize = 144;
    let mut field_map = vec![0.0; IMG * IMG];
    for iy in 0..IMG {
        let i_here = current.value() * (0.2 + 1.8 * iy as f64 / (IMG - 1) as f64);
        for ix in 0..IMG {
            let r = 2.0 * radius.value() * ix as f64 / (IMG - 1) as f64;
            let b =
                pinch::pinch_magnetic_field(ElectricCurrent::new(i_here), radius, Length::new(r))
                    .map_err(lab_err)?;
            field_map[iy * IMG + ix] = b.value();
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "pinch_field_map",
        format!("B_theta (T), r 0..2a, I 0.2..2 I0, range {lo:.3e}..{hi:.3e}"),
        IMG,
        IMG,
        &field_map,
        (lo, hi),
    )?;

    let i_card = ElectricCurrent::new(1.0e4);
    let a_card = Length::new(0.01);
    let b_surface = pinch::pinch_magnetic_field(i_card, a_card, a_card)
        .map_err(lab_err)?
        .value();
    let b_expected = MU_0 * 1.0e4 / (2.0 * core::f64::consts::PI * 0.01);
    let p_surface = pinch::pinch_surface_magnetic_pressure(i_card, a_card)
        .map_err(lab_err)?
        .value();
    let p_expected = b_expected * b_expected / (2.0 * MU_0);

    // Ampere line integral with current enclosed by numerical disc integration.
    let r_test = 0.7 * 0.01;
    let jz = pinch::pinch_current_density(i_card, a_card)
        .map_err(lab_err)?
        .value();
    let n_rad = 2000usize;
    let mut enclosed = 0.0;
    for i in 0..n_rad {
        let r = (i as f64 + 0.5) * r_test / n_rad as f64;
        enclosed += jz * 2.0 * core::f64::consts::PI * r * (r_test / n_rad as f64);
    }
    let b_test = pinch::pinch_magnetic_field(i_card, a_card, Length::new(r_test))
        .map_err(lab_err)?
        .value();
    let ampere_factor = b_test * 2.0 * core::f64::consts::PI * r_test / (MU_0 * enclosed);

    // Pressure balance ODE: dp/dr = -J_z B_theta integrated from r to a.
    let r_p = 0.4 * 0.01;
    let n_p = 4000usize;
    let dr = (0.01 - r_p) / n_p as f64;
    let mut delta_p = 0.0;
    for i in 0..n_p {
        let r = r_p + (i as f64 + 0.5) * dr;
        let b = pinch::pinch_magnetic_field(i_card, a_card, Length::new(r))
            .map_err(lab_err)?
            .value();
        delta_p += jz * b * dr;
    }
    let p_model =
        pinch::pinch_pressure_profile(i_card, a_card, Pressure::new(0.0), Length::new(r_p))
            .map_err(lab_err)?
            .value();
    let p_edge = pinch::pinch_pressure_profile(i_card, a_card, Pressure::new(0.0), a_card)
        .map_err(lab_err)?
        .value();
    let p_from_ode = p_edge + delta_p;

    // Surface magnetic pressure scales as I^2.
    let p2 = pinch::pinch_surface_magnetic_pressure(ElectricCurrent::new(2.0e4), a_card)
        .map_err(lab_err)?
        .value();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "pinch_field_profile",
                "radius r (m)",
                "B_theta (T)",
                field_curve,
            ),
            Series::new(
                "pinch_pressure_profile",
                "radius r (m)",
                "gas pressure p (Pa)",
                pressure_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "surface field B_theta(a) at 10 kA, 1 cm (T)",
                term,
                (
                    Evidence::Analytic,
                    "B_theta(a) = mu_0 I / (2 pi a); card example 0.200 T",
                ),
                b_surface,
                b_expected,
                1e-6,
            ),
            Check::relative(
                "surface magnetic pressure at 10 kA, 1 cm (Pa)",
                term,
                (
                    Evidence::Analytic,
                    "p_B = mu_0 I^2 / (8 pi^2 a^2); card example 1.59e4 Pa",
                ),
                p_surface,
                p_expected,
                1e-4,
            ),
            Check::relative(
                "Ampere line integral with numerically enclosed current",
                term,
                (
                    Evidence::Invariant,
                    "2 pi r B_theta / mu_0 equals the integral of J_z over the disc",
                ),
                ampere_factor,
                1.0,
                1e-6,
            ),
            Check::relative(
                "radial pressure balance integral from r to a",
                term,
                (
                    Evidence::Convergence,
                    "midpoint integration of dp/dr = -J_z B_theta vs analytic pressure profile",
                ),
                p_model,
                p_from_ode,
                1e-4,
            ),
            Check::relative(
                "surface magnetic pressure scaling I -> 2 I",
                term,
                (
                    Evidence::Analytic,
                    "magnetic pressure is proportional to I^2",
                ),
                p2 / p_surface,
                4.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-21-011: plasma instability
// ---------------------------------------------------------------------------

fn instability_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-21-011"];
    let upper = Density::new(p.si_value(P_INST_UP)?);
    let lower = Density::new(p.si_value(P_INST_LO)?);
    let gravity = Acceleration::new(p.si_value(P_INST_G)?);
    let k0 = p.si_value(P_INST_K)?;
    let field = MagneticFluxDensity::new(p.si_value(P_INST_B)?);
    let angle = p.get_f64(P_INST_ANG)?;
    let tension_scale = p.get_f64(P_INST_TENS)?;

    let mut growth_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let k = k0 * (0.1 + 2.4 * i as f64 / 60.0);
        let g2 = instability::rayleigh_taylor_magnetic_growth_squared(
            upper,
            lower,
            gravity,
            InverseLength::new(k),
            field,
            angle,
            tension_scale,
        )
        .map_err(lab_err)?;
        let gamma = instability::growth_rate(g2).map_err(lab_err)?;
        growth_curve.push((k, gamma));
    }

    const IMG: usize = 144;
    let mut field_map = vec![0.0; IMG * IMG];
    for iy in 0..IMG {
        let ang = core::f64::consts::FRAC_PI_2 * iy as f64 / (IMG - 1) as f64;
        for ix in 0..IMG {
            let k = k0 * (0.1 + 2.4 * ix as f64 / (IMG - 1) as f64);
            let g2 = instability::rayleigh_taylor_magnetic_growth_squared(
                upper,
                lower,
                gravity,
                InverseLength::new(k),
                field,
                ang,
                tension_scale,
            )
            .map_err(lab_err)?;
            let gamma = instability::growth_rate(g2).map_err(lab_err)?;
            field_map[iy * IMG + ix] = gamma;
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "rayleigh_taylor_growth_map",
        format!("growth rate gamma (s^-1), k 0.1..2.5 k0, angle 0..pi/2, range {lo:.2}..{hi:.2}"),
        IMG,
        IMG,
        &field_map,
        (lo, hi),
    )?;

    let example = instability::rayleigh_taylor_growth_squared(
        Density::new(1.5),
        Density::new(0.5),
        Acceleration::new(9.8),
        InverseLength::new(62.8),
    )
    .map_err(lab_err)?;
    let example_expected: f64 = 0.5 * 9.8 * 62.8;
    let gamma_example = instability::growth_rate(example).map_err(lab_err)?;
    let gamma_expected = example_expected.sqrt();

    // Bisection for the magnetic stabilization threshold k_c.
    let upper_t = Density::new(1.5);
    let lower_t = Density::new(0.5);
    let g_t = Acceleration::new(9.8);
    let b_t = MagneticFluxDensity::new(0.05);
    let mut lo_k = 1e-6_f64;
    let mut hi_k = 1.0e6_f64;
    for _ in 0..120 {
        let mid = 0.5 * (lo_k + hi_k);
        let g2 = instability::rayleigh_taylor_magnetic_growth_squared(
            upper_t,
            lower_t,
            g_t,
            InverseLength::new(mid),
            b_t,
            0.0,
            1.0,
        )
        .map_err(lab_err)?;
        if g2 > 0.0 {
            lo_k = mid;
        } else {
            hi_k = mid;
        }
    }
    let kc_measured = 0.5 * (lo_k + hi_k);
    let a_t = (1.5_f64 - 0.5) / (1.5 + 0.5);
    let kc_expected = a_t * 9.8 * MU_0 * (1.5 + 0.5) / (2.0 * 0.05 * 0.05);

    let g2_perp = instability::rayleigh_taylor_magnetic_growth_squared(
        upper_t,
        lower_t,
        g_t,
        InverseLength::new(50.0),
        b_t,
        core::f64::consts::FRAC_PI_2,
        1.0,
    )
    .map_err(lab_err)?;
    let perp_expected = a_t * 9.8 * 50.0;
    let g2_stable = instability::rayleigh_taylor_magnetic_growth_squared(
        upper_t,
        lower_t,
        g_t,
        InverseLength::new(2.0 * kc_expected),
        b_t,
        0.0,
        1.0,
    )
    .map_err(lab_err)?;
    let gamma_stable = instability::growth_rate(g2_stable).map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "growth_vs_wavenumber",
            "wavenumber k (m^-1)",
            "growth rate gamma (s^-1)",
            growth_curve,
        )],
        checks: vec![
            Check::relative(
                "field-free growth rate for A = 0.5, g = 9.8, k = 62.8 (s^-1)",
                term,
                (
                    Evidence::Analytic,
                    "gamma = sqrt(A g k); card example 17.5 s^-1",
                ),
                gamma_example,
                gamma_expected,
                1e-9,
            ),
            Check::relative(
                "magnetic stabilization threshold k_c (m^-1)",
                term,
                (
                    Evidence::Convergence,
                    "bisection of gamma^2(k) = 0 vs k_c = A g mu_0 (rho_1+rho_2)/(2 B^2)",
                ),
                kc_measured,
                kc_expected,
                1e-6,
            ),
            Check::relative(
                "k perpendicular to B is unaffected by magnetic tension",
                term,
                (
                    Evidence::Analytic,
                    "k . B = 0 makes the tension term vanish: gamma^2 = A g k",
                ),
                g2_perp,
                perp_expected,
                1e-9,
            ),
            Check::absolute(
                "growth rate above k_c is clamped to zero (s^-1)",
                term,
                (
                    Evidence::Analytic,
                    "stable short-wavelength modes have gamma = 0",
                ),
                gamma_stable,
                0.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-21-012: magnetic confinement
// ---------------------------------------------------------------------------

fn gyro_angle_after(
    charge: ElectricCharge,
    mass: Mass,
    speed_perp: f64,
    field: MagneticFluxDensity,
    steps: usize,
    total_fraction: f64,
) -> Result<f64, LabError> {
    let omega = confinement::cyclotron_frequency(charge, mass, field)
        .map_err(lab_err)?
        .value();
    let period = core::f64::consts::TAU / omega;
    let dt = total_fraction * period / steps as f64;
    let mut state = confinement::ParticleState {
        position: [Length::new(0.0); 3],
        velocity: [
            Velocity::new(speed_perp),
            Velocity::new(0.0),
            Velocity::new(0.0),
        ],
    };
    let e = [ElectricField::new(0.0); 3];
    let b = [
        MagneticFluxDensity::new(0.0),
        MagneticFluxDensity::new(0.0),
        field,
    ];
    for _ in 0..steps {
        state =
            confinement::boris_step(state, charge, mass, e, b, Time::new(dt)).map_err(lab_err)?;
    }
    let vx = state.velocity[0].value();
    let vy = state.velocity[1].value();
    Ok(vy.atan2(vx))
}

fn confinement_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-21-012"];
    let b_param = p.si_value(P_CONF_B)?;
    let b_scale = p.get_f64(P_CONF_BSCALE)?;
    let energy = Energy::new(p.si_value(P_CONF_E)?);
    let e_field = p.si_value(P_CONF_EFIELD)?;
    let b = b_param * b_scale;
    let charge = ElectricCharge::new(-ELEMENTARY_CHARGE);
    let mass = Mass::new(ELECTRON_MASS);
    let field = MagneticFluxDensity::new(b);
    let v_perp = (2.0 * energy.value() / ELECTRON_MASS).sqrt();

    let mut radius_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let en = energy.value() * (0.1 + 1.9 * i as f64 / 40.0);
        let v = (2.0 * en / ELECTRON_MASS).sqrt();
        let r =
            confinement::larmor_radius(mass, charge, Velocity::new(v), field).map_err(lab_err)?;
        radius_curve.push((en, r.value()));
    }

    let mut drift_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let ef = e_field * (0.2 + 1.8 * i as f64 / 40.0);
        let v = confinement::exb_drift_speed(ElectricField::new(ef), field).map_err(lab_err)?;
        drift_curve.push((ef, v.value()));
    }

    // Orbit trace under both E and B.
    let omega = confinement::cyclotron_frequency(charge, mass, field)
        .map_err(lab_err)?
        .value();
    let period = core::f64::consts::TAU / omega;
    let mut state = confinement::ParticleState {
        position: [Length::new(0.0); 3],
        velocity: [
            Velocity::new(v_perp),
            Velocity::new(0.0),
            Velocity::new(0.0),
        ],
    };
    let e_vec = [
        ElectricField::new(e_field),
        ElectricField::new(0.0),
        ElectricField::new(0.0),
    ];
    let b_vec = [
        MagneticFluxDensity::new(0.0),
        MagneticFluxDensity::new(0.0),
        field,
    ];
    let n_orbit = 200usize;
    let dt_orbit = period / 100.0;
    let mut orbit = Vec::with_capacity(n_orbit + 1);
    orbit.push((0.0, 0.0));
    for _ in 0..n_orbit {
        state = confinement::boris_step(state, charge, mass, e_vec, b_vec, Time::new(dt_orbit))
            .map_err(lab_err)?;
        orbit.push((state.position[0].value(), state.position[1].value()));
    }

    const IMG: usize = 144;
    let mut field_map = vec![0.0; IMG * IMG];
    for iy in 0..IMG {
        let en = energy.value() * (0.1 + 1.9 * iy as f64 / (IMG - 1) as f64);
        let v = (2.0 * en / ELECTRON_MASS).sqrt();
        for ix in 0..IMG {
            let bh = b * (0.5 + 1.0 * ix as f64 / (IMG - 1) as f64);
            let r = confinement::larmor_radius(
                mass,
                charge,
                Velocity::new(v),
                MagneticFluxDensity::new(bh),
            )
            .map_err(lab_err)?;
            field_map[iy * IMG + ix] = r.value().log10();
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "larmor_radius_map",
        format!("log10(r_L / m), B 0.5..1.5 B0, energy 0.1..2 E0, range {lo:.2}..{hi:.2}"),
        IMG,
        IMG,
        &field_map,
        (lo, hi),
    )?;

    // Checks at the card example: 1 eV electron, B = 0.01 T.
    let en_card = Energy::new(1.602_176_634e-19);
    let v_card = (2.0 * en_card.value() / ELECTRON_MASS).sqrt();
    let b_card = MagneticFluxDensity::new(0.01);
    let r_card = confinement::larmor_radius(mass, charge, Velocity::new(v_card), b_card)
        .map_err(lab_err)?
        .value();
    let r_expected = ELECTRON_MASS * v_card / (ELEMENTARY_CHARGE * 0.01);
    let fc_card = confinement::cyclotron_frequency(charge, mass, b_card)
        .map_err(lab_err)?
        .value()
        / core::f64::consts::TAU;
    let fc_expected = ELEMENTARY_CHARGE * 0.01 / (core::f64::consts::TAU * ELECTRON_MASS);

    // Gyro phase after 0.1 period with dt = period / 2000.
    let fraction = 0.1_f64;
    let steps = 200usize;
    let angle_measured = gyro_angle_after(charge, mass, v_card, b_card, steps, fraction)?;
    let omega_card = ELEMENTARY_CHARGE * 0.01 / ELECTRON_MASS;
    let time_total = fraction * core::f64::consts::TAU / omega_card;
    let angle_expected = ELEMENTARY_CHARGE * 0.01 * time_total / ELECTRON_MASS;

    // Mean numerical E×B drift with zero initial gyro velocity.
    let e_drift_test = 1000.0;
    let v_drift = e_drift_test / 0.01;
    let b_drift = [
        MagneticFluxDensity::new(0.0),
        MagneticFluxDensity::new(0.0),
        MagneticFluxDensity::new(0.01),
    ];
    let e_drift = [
        ElectricField::new(e_drift_test),
        ElectricField::new(0.0),
        ElectricField::new(0.0),
    ];
    let mut drift_state = confinement::ParticleState {
        position: [Length::new(0.0); 3],
        velocity: [
            Velocity::new(0.0),
            Velocity::new(-v_drift),
            Velocity::new(0.0),
        ],
    };
    let omega_drift = ELEMENTARY_CHARGE * 0.01 / ELECTRON_MASS;
    let dt_drift = core::f64::consts::TAU / omega_drift / 200.0;
    let n_drift = 400usize;
    for _ in 0..n_drift {
        drift_state = confinement::boris_step(
            drift_state,
            charge,
            mass,
            e_drift,
            b_drift,
            Time::new(dt_drift),
        )
        .map_err(lab_err)?;
    }
    let mean_vy = drift_state.velocity[1].value();
    let drift_model = confinement::exb_drift_speed(ElectricField::new(e_drift_test), b_drift[2])
        .map_err(lab_err)?
        .value();
    let _ = omega_drift;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "larmor_radius_energy",
                "electron energy (J)",
                "Larmor radius (m)",
                radius_curve,
            ),
            Series::new(
                "exb_drift_field",
                "electric field (V m^-1)",
                "E x B drift speed (m s^-1)",
                drift_curve,
            ),
            Series::new("orbit_xy", "x position (m)", "y position (m)", orbit),
        ],
        checks: vec![
            Check::relative(
                "Larmor radius of a 1 eV electron in 0.01 T (m)",
                term,
                (
                    Evidence::Analytic,
                    "r_L = m v_perp / (e B); card example 0.34 mm",
                ),
                r_card,
                r_expected,
                1e-6,
            ),
            Check::relative(
                "electron cyclotron frequency at 0.01 T (Hz)",
                term,
                (
                    Evidence::Analytic,
                    "f_c = e B / (2 pi m_e); card example 280 MHz",
                ),
                fc_card,
                fc_expected,
                1e-6,
            ),
            Check::relative(
                "Boris gyro angle after 0.1 period (rad)",
                term,
                (
                    Evidence::Convergence,
                    "Boris push with 2000 steps per period vs analytic rotation angle (e B/m) t",
                ),
                angle_measured,
                angle_expected,
                1e-3,
            ),
            Check::relative(
                "E x B drift speed from analytic formula (m s^-1)",
                term,
                (Evidence::Analytic, "|v_E| = E / B"),
                drift_model,
                v_drift,
                1e-9,
            ),
            Check::relative(
                "numerical mean drift speed from Boris orbit (m s^-1)",
                term,
                (
                    Evidence::Convergence,
                    "uniform-field Boris orbit initialized at the drift velocity vs E/B",
                ),
                mean_vy.abs(),
                v_drift,
                1e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-21-014: cold plasma
// ---------------------------------------------------------------------------

fn cold_plasma_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-21-014"];
    let te_k = p.si_value(P_CP_TE)?;
    let tg_k = p.si_value(P_CP_TG)?;
    let total = NumberDensity::new(p.si_value(P_CP_N)?);
    let ei = Energy::new(p.si_value(P_CP_EI)?);
    let k_ion = p.si_value(P_CP_KI)? * p.get_f64(P_CP_KISCALE)?;
    let weight = 1.0_f64;
    let te = Temperature::new(te_k);
    let te_ev = te_k * crate::plasma::constants::BOLTZMANN / ELEMENTARY_CHARGE;

    let mut te_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let ev = te_ev * (0.1 + 1.9 * i as f64 / 60.0);
        let temp = Temperature::new(ev * ELEMENTARY_CHARGE / crate::plasma::constants::BOLTZMANN);
        let ne = cold_plasma::saha_electron_density(total, temp, ei, weight).map_err(lab_err)?;
        te_curve.push((ev, ne.value() / total.value()));
    }
    let mut gas_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let t = tg_k * (0.5 + 1.5 * i as f64 / 40.0);
        let ne = cold_plasma::saha_electron_density(total, Temperature::new(t), ei, weight)
            .map_err(lab_err)?;
        gas_curve.push((t, ne.value() / total.value()));
    }

    let saha_k = cold_plasma::saha_ratio(te, ei, weight).map_err(lab_err)?;
    let k_rec = if saha_k.value() > 0.0 && k_ion > 0.0 {
        cold_plasma::detailed_balance_recombination(k_ion, saha_k).map_err(lab_err)?
    } else {
        0.0
    };
    let initial = NumberDensity::new(1.0e12);
    let dt = 1.0e-9;
    let evolution =
        cold_plasma::evolve_ionization(initial, total, k_ion, k_rec, Time::new(dt), 200)
            .map_err(lab_err)?;
    let mut evo_curve = Vec::with_capacity(evolution.len());
    for (t, n) in &evolution {
        evo_curve.push((t.value() * 1e9, n.value().max(1.0).log10()));
    }

    const IMG: usize = 144;
    let mut field_map = vec![0.0; IMG * IMG];
    let log_n_center = total.value().max(1.0).log10();
    for iy in 0..IMG {
        let log_n = log_n_center - 2.0 + 4.0 * iy as f64 / (IMG - 1) as f64;
        let n_here = NumberDensity::new(10.0_f64.powf(log_n));
        for ix in 0..IMG {
            let ev = te_ev * (0.1 + 1.9 * ix as f64 / (IMG - 1) as f64);
            let temp =
                Temperature::new(ev * ELEMENTARY_CHARGE / crate::plasma::constants::BOLTZMANN);
            let ne =
                cold_plasma::saha_electron_density(n_here, temp, ei, weight).map_err(lab_err)?;
            let frac = (ne.value() / n_here.value()).max(1e-300);
            field_map[iy * IMG + ix] = frac.log10();
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "saha_fraction_map",
        format!("log10(n_e / N), T_e 0.1..2 T_e0, N 1e-2..1e2 N0, range {lo:.1}..{hi:.1}"),
        IMG,
        IMG,
        &field_map,
        (lo, hi),
    )?;

    // Checks.
    let kelvin_expected = 2.0 * ELEMENTARY_CHARGE / crate::plasma::constants::BOLTZMANN;
    let kelvin_model = cold_plasma::temperature_of_ev(2.0)
        .map_err(lab_err)?
        .value();

    let test_t = Temperature::new(10000.0);
    let test_ei = Energy::new(2.0 * ELEMENTARY_CHARGE);
    let test_n = NumberDensity::new(1.0e22);
    let ne_model = cold_plasma::saha_electron_density(test_n, test_t, test_ei, 1.0)
        .map_err(lab_err)?
        .value();
    let kt = crate::plasma::constants::BOLTZMANN * 10000.0;
    let thermal = 2.0 * core::f64::consts::PI * ELECTRON_MASS * kt / (PLANCK * PLANCK);
    let k_saha = thermal.powf(1.5) * (-2.0 * ELEMENTARY_CHARGE / kt).exp();
    let ne_expected = 2.0 * 1.0e22 / (1.0 + (1.0 + 4.0 * 1.0e22 / k_saha).sqrt());

    // Detailed balance steady rate.
    let k_test = cold_plasma::saha_ratio(test_t, test_ei, 1.0).map_err(lab_err)?;
    let k_rec_test =
        cold_plasma::detailed_balance_recombination(1.0e-15, k_test).map_err(lab_err)?;
    let ne_saha = cold_plasma::saha_electron_density(test_n, test_t, test_ei, 1.0)
        .map_err(lab_err)?
        .value();
    let rate =
        cold_plasma::ionization_rate(NumberDensity::new(ne_saha), test_n, 1.0e-15, k_rec_test)
            .map_err(lab_err)?;
    let rate_scaled = rate / (1.0e-15 * test_n.value() * ne_saha);

    // Branching check with T=5000K, Ei=5 eV where K ~ N.
    let bis_t = Temperature::new(5000.0);
    let bis_ei = Energy::new(5.0 * ELEMENTARY_CHARGE);
    let k_bis = cold_plasma::saha_ratio(bis_t, bis_ei, 1.0).map_err(lab_err)?;
    let krec_bis = cold_plasma::detailed_balance_recombination(1.0e-15, k_bis).map_err(lab_err)?;
    let n_bis = 1.0e22;
    let mut lo_x = n_bis * 1e-9;
    let mut hi_x = n_bis;
    for _ in 0..120 {
        let mid = 0.5 * (lo_x + hi_x);
        let f = cold_plasma::ionization_rate(
            NumberDensity::new(mid),
            NumberDensity::new(n_bis),
            1.0e-15,
            krec_bis,
        )
        .map_err(lab_err)?;
        if f > 0.0 {
            lo_x = mid;
        } else {
            hi_x = mid;
        }
    }
    let root_bis = 0.5 * (lo_x + hi_x);
    let saha_bis =
        cold_plasma::saha_electron_density(NumberDensity::new(n_bis), bis_t, bis_ei, 1.0)
            .map_err(lab_err)?
            .value();

    let non_equilibrium = if te_k > 10.0 * tg_k { 1.0 } else { 0.0 };

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "saha_fraction_electron_temperature",
                "electron temperature (eV)",
                "ionization fraction n_e / N",
                te_curve,
            ),
            Series::new(
                "saha_fraction_gas_temperature",
                "gas temperature (K)",
                "ionization fraction n_e / N",
                gas_curve,
            ),
            Series::new(
                "ionization_evolution",
                "time (ns)",
                "log10(n_e / m^-3)",
                evo_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "temperature equivalent of 2 eV (K)",
                term,
                (
                    Evidence::Analytic,
                    "T = e * T_e[eV] / k_B; exact SI constants",
                ),
                kelvin_model,
                kelvin_expected,
                1e-9,
            ),
            Check::relative(
                "Saha electron density at T = 10000 K, E_i = 2 eV (m^-3)",
                term,
                (
                    Evidence::Analytic,
                    "n_e = 2 N / (1 + sqrt(1 + 4 N / K)) with Saha K",
                ),
                ne_model,
                ne_expected,
                1e-9,
            ),
            Check::absolute(
                "net ionization rate at the Saha density divided by k_ion N n_e",
                term,
                (
                    Evidence::Invariant,
                    "detailed balance k_rec = k_ion / K makes the steady rate vanish",
                ),
                rate_scaled,
                0.0,
                1e-10,
            ),
            Check::relative(
                "rate-equation root from bisection vs Saha density (m^-3)",
                term,
                (
                    Evidence::Convergence,
                    "bisection of dn_e/dt = 0 at T = 5000 K, E_i = 5 eV vs closed-form Saha",
                ),
                root_bis,
                saha_bis,
                1e-6,
            ),
            Check::absolute(
                "cold-plasma regime indicator T_e > 10 T_g",
                term,
                (
                    Evidence::Invariant,
                    "cold plasma has T_e >> T_g (default 2 eV vs 300 K)",
                ),
                non_equilibrium,
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// All labs of the MHD module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "em.mhd_waves",
            title: "磁気流体力学（Alfvén 波・抵抗拡散・Brio-Wu）",
            terms: &["PH-21-007"],
            params: &[P_MHD_B, P_MHD_BSCALE, P_MHD_SIGMA, P_MHD_SSCALE, P_MHD_RHO],
            run: mhd_lab,
        },
        Lab {
            id: "em.reconnection",
            title: "磁気再結合（Sweet-Parker とプラズモイド）",
            terms: &["PH-21-009"],
            params: &[P_REC_SCALE, P_REC_L, P_REC_VA, P_REC_ETA],
            run: reconnection_lab,
        },
        Lab {
            id: "em.pinch",
            title: "ピンチ効果（一様電流円柱の場と圧力）",
            terms: &["PH-21-010"],
            params: &[P_PINCH_I, P_PINCH_A],
            run: pinch_lab,
        },
        Lab {
            id: "em.instability",
            title: "プラズマ不安定性（Rayleigh-Taylor と磁気張力）",
            terms: &["PH-21-011"],
            params: &[
                P_INST_UP,
                P_INST_LO,
                P_INST_G,
                P_INST_K,
                P_INST_B,
                P_INST_ANG,
                P_INST_TENS,
            ],
            run: instability_lab,
        },
        Lab {
            id: "em.confinement",
            title: "磁気閉じ込め（ラーモア運動と E×B ドリフト）",
            terms: &["PH-21-012"],
            params: &[P_CONF_B, P_CONF_BSCALE, P_CONF_E, P_CONF_EFIELD],
            run: confinement_lab,
        },
        Lab {
            id: "em.cold_plasma",
            title: "低温プラズマ（Saha 電離平衡と速度式）",
            terms: &["PH-21-014"],
            params: &[P_CP_TE, P_CP_TG, P_CP_N, P_CP_EI, P_CP_KI, P_CP_KISCALE],
            run: cold_plasma_lab,
        },
    ]
}
