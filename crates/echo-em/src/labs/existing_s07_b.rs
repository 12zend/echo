//! Phenomenon labs of T-0429: waves, dielectrics, optics, Lorentz force,
//! Joule/induction/skin heating, Hall effect, magnetostriction and levitation.
//!
//! Terms: PH-07-023, PH-07-025, PH-07-026, PH-07-028, PH-07-031, PH-07-032,
//! PH-07-033, PH-07-034, PH-07-035, PH-07-036, PH-07-037, PH-07-038,
//! PH-07-039, PH-07-046, PH-07-063

use core::f64::consts::PI;

use echo_core::units::{
    Acceleration, Area, Density, ElectricCharge, ElectricCurrent, Frequency, Length, Mass, Time,
    Velocity,
};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::circuits::dielectric::{debye, heating_density};
use crate::circuits::eddy::{plate_current_density, plate_surface_power};
use crate::circuits::joule::{adiabatic_heating_rate, joule_density, joule_power, wire_resistance};
use crate::circuits::{
    Conductivity, ElectricField, MagneticFieldStrength, PowerDensity, Resistance, Resistivity,
    SpecificHeat,
};
use crate::magnetism::dipole::dipole_field_at;
use crate::magnetism::levitation::{
    axial_diamagnetic_net_force_per_volume, cylinder_levitation_height, levitation_required_b_db_dz,
};
use crate::magnetism::magnet::CylinderMagnet;
use crate::magnetism::magnetostriction::{
    isotropic_magnetostriction, longitudinal_magnetostriction, transverse_magnetostriction,
};
use crate::magnetism::transport::{DrudeModel, hall_coefficient, hall_voltage};
use crate::magnetism::{MagneticDipoleMoment, MagneticFluxDensity as MagB, Magnetization};
use crate::plasma::constants::{ELECTRON_MASS, ELEMENTARY_CHARGE, EPSILON_0, MU_0, SPEED_OF_LIGHT};
use crate::plasma::particle::{ParticleState, Species, UniformField, boris_push};
use crate::plasma::{ElectricField as PlasmaE, MagneticFluxDensity as PlasmaB, NumberDensity};
use crate::waves::dipole::{fields, larmor_power, sphere_power};
use crate::waves::fdtd::{CellMaterial, Edge, Grid, GridConfig, Polarization};
use crate::waves::mie2d::{CylinderPolarization, efficiencies};
use crate::waves::skin::{
    Conductivity as WaveConductivity, skin_depth as wave_delta, wire_ac_dc_ratio,
};
use crate::waves::{DipoleMoment, free_space_impedance};

fn simpson<F: Fn(f64) -> f64>(a: f64, b: f64, n: usize, f: F) -> f64 {
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(a + i as f64 * h);
    }
    sum * h / 3.0
}

fn decode_false_color(px: [f32; 3]) -> f64 {
    let target = px[1] as f64;
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let g = echo_lab::color::false_color(mid)[1] as f64;
        if g < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

// ---------------------------------------------------------------------------
// Electromagnetic wave propagation: PH-07-023
// ---------------------------------------------------------------------------

fn waveform_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-023"];
    let f = p.si_value("em.existing_s07_b.wave_frequency")?;
    let amp = p.si_value("em.existing_s07_b.wave_amplitude")?;
    let dx = SPEED_OF_LIGHT / (f * 40.0);
    let period_steps = 80usize;
    let omega_dt = 2.0 * PI / period_steps as f64;
    let omega = 2.0 * PI * f;
    let courant = 0.5;
    let nx = 300usize;
    let ny = 4usize;
    let mut grid = Grid::new(GridConfig {
        nx,
        ny,
        dx: Length::new(dx),
        courant,
        polarization: Polarization::Tm,
        x_edge: Edge::Pml(30),
        y_edge: Edge::Periodic,
        pml_reflection: 1e-8,
    })
    .map_err(echo_lab::lab_err)?;
    let src = 40usize;
    let (p1, p2) = (100usize, 110usize);
    let total = 800usize;
    let ramp = 3 * period_steps;
    let mut rec1 = Vec::with_capacity(total);
    let mut rec2 = Vec::with_capacity(total);
    let mut snaps = vec![0.0_f64; 128 * 128];
    let snap_start = total - 128;
    for n in 1..=total {
        grid.step();
        let env = if n < ramp {
            (PI * n as f64 / (2.0 * ramp as f64)).sin().powi(2)
        } else {
            1.0
        };
        let s = amp * (omega_dt * n as f64).sin() * env;
        for j in 0..ny {
            grid.inject(src, j, s);
        }
        rec1.push(grid.primary(p1, 0));
        rec2.push(grid.primary(p2, 0));
        if n > snap_start {
            let row = n - snap_start - 1;
            for col in 0..128 {
                snaps[row * 128 + col] = grid.primary(80 + col, 0);
            }
        }
    }
    let window = 4 * period_steps;
    let phasor = |rec: &[f64]| -> (f64, f64) {
        let (mut re, mut im) = (0.0, 0.0);
        for (idx, v) in rec.iter().enumerate().skip(total - window) {
            let ph = omega_dt * (idx + 1) as f64;
            re += v * ph.cos();
            im -= v * ph.sin();
        }
        (re, im)
    };
    let (a1r, a1i) = phasor(&rec1);
    let (a2r, a2i) = phasor(&rec2);
    let cross_re = a2r * a1r + a2i * a1i;
    let cross_im = a2i * a1r - a2r * a1i;
    let k_meas = -cross_im.atan2(cross_re) / ((p2 - p1) as f64 * dx);
    let k_yee = (2.0 / dx) * ((omega_dt / 2.0).sin() / courant).asin();
    let v_phase = omega / k_meas;
    let lambda_yee = 2.0 * PI / k_yee;

    let max_abs = snaps.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let max_abs = max_abs.max(1.0e-30);
    let image = LabImage::false_color(
        "wave_snapshots",
        "平面波電界 E_z (V m^-1) の時空間図、横軸 x、縦軸時間、範囲 -max..max",
        128,
        128,
        &snaps,
        (-max_abs, max_abs),
    )?;
    // Zero crossings on the last row give the spatial wavelength.
    let row = 127;
    let mut crossings = Vec::new();
    for i in 0..127 {
        let v0 = decode_false_color(image.pixels[row * 128 + i]) * 2.0 * max_abs - max_abs;
        let v1 = decode_false_color(image.pixels[row * 128 + i + 1]) * 2.0 * max_abs - max_abs;
        if (v0 <= 0.0 && v1 > 0.0) || (v0 >= 0.0 && v1 < 0.0) {
            let frac = if v1 == v0 { 0.0 } else { -v0 / (v1 - v0) };
            crossings.push(i as f64 + frac);
        }
    }
    let lambda_pixel = if crossings.len() >= 2 {
        let mut spacing = 0.0;
        for pair in crossings.windows(2) {
            spacing += pair[1] - pair[0];
        }
        spacing / (crossings.len() - 1) as f64 * 2.0 * dx
    } else {
        0.0
    };

    let dt = courant * dx / SPEED_OF_LIGHT;
    let mut probe_points = Vec::with_capacity(201);
    for i in (0..total).step_by(4) {
        probe_points.push(((i + 1) as f64 * dt, rec1[i]));
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "probe_electric_field",
            "time (s)",
            "electric field (V m^-1)",
            probe_points,
        )],
        checks: vec![
            Check::relative(
                "c from 1/sqrt(mu0 eps0) (m s^-1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "c = 1/sqrt(mu0 eps0) from the CODATA constants vs the SI definition 299792458 m s^-1",
                ),
                1.0 / (MU_0 * EPSILON_0).sqrt(),
                SPEED_OF_LIGHT,
                1e-9,
            ),
            Check::relative(
                "Yee wave number from phasor difference (m^-1)",
                TERMS,
                (
                    Evidence::Convergence,
                    "measured phase difference over 40 cells vs the 1D Yee dispersion sin(omega dt/2)/S = sin(k dx/2)",
                ),
                k_meas,
                k_yee,
                1e-3,
            ),
            Check::relative(
                "phase speed vs c (m s^-1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "FDTD phase speed omega/k vs c; second-order dispersion error below 1e-3 at 40 cells per wavelength",
                ),
                v_phase,
                SPEED_OF_LIGHT,
                2e-3,
            ),
            Check::relative(
                "wavelength read from image pixels (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "zero-crossing spacing of the last row of the diagnostic wave image vs lambda = 2 pi / k_yee",
                ),
                lambda_pixel,
                lambda_yee,
                5e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Hertz dipole near and far field: PH-07-025, PH-07-026
// ---------------------------------------------------------------------------

fn dipole_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T025: &[&str] = &["PH-07-025"];
    const T026: &[&str] = &["PH-07-026"];
    let p_val = p.si_value("em.existing_s07_b.dipole_moment")?;
    let f_val = p.si_value("em.existing_s07_b.dipole_frequency")?;
    let moment = DipoleMoment::new(p_val);
    let freq = Frequency::new(f_val);
    let lambda = SPEED_OF_LIGHT / f_val;
    let k = 2.0 * PI / lambda;

    let field_mag = |r: f64, theta: f64| -> Result<f64, LabError> {
        let fld = fields(moment, freq, Length::new(r), theta).map_err(echo_lab::lab_err)?;
        let er2 = fld.e_r.re.value().powi(2) + fld.e_r.im.value().powi(2);
        let et2 = fld.e_theta.re.value().powi(2) + fld.e_theta.im.value().powi(2);
        Ok((er2 + et2).sqrt())
    };
    let field_complex = |r: f64, theta: f64| -> Result<[(f64, f64); 2], LabError> {
        let fld = fields(moment, freq, Length::new(r), theta).map_err(echo_lab::lab_err)?;
        Ok([
            (fld.e_r.re.value(), fld.e_r.im.value()),
            (fld.e_theta.re.value(), fld.e_theta.im.value()),
        ])
    };

    // Quasi-static limit: kr = 1e-3, theta = 0.7.
    let theta = 0.7;
    let r_quasi = 1.0e-3 / k;
    let comp = field_complex(r_quasi, theta)?;
    let static_r = 2.0 * p_val * theta.cos() / (4.0 * PI * EPSILON_0 * r_quasi.powi(3));
    let static_t = p_val * theta.sin() / (4.0 * PI * EPSILON_0 * r_quasi.powi(3));
    let diff2 = (comp[0].0 - static_r).powi(2)
        + comp[0].1.powi(2)
        + (comp[1].0 - static_t).powi(2)
        + comp[1].1.powi(2);
    let static2 = static_r * static_r + static_t * static_t;
    let quasi_rel = (diff2 / static2).sqrt();

    // Near-field 1/r^3 ratio.
    let r_near = 2.0e-3 / k;
    let near1 = field_mag(r_near, PI / 2.0)?;
    let near2 = field_mag(2.0 * r_near, PI / 2.0)?;
    let near_ratio = near1 / near2;

    // Diagnostic image of log10 |E| in the x-z plane near the dipole.
    let (w, h) = (128usize, 128usize);
    let half = 0.05 * lambda;
    let mut log_field = Vec::with_capacity(w * h);
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for j in 0..h {
        let z = (j as f64 + 0.5) / h as f64 * 2.0 * half - half;
        for i in 0..w {
            let x = (i as f64 + 0.5) / w as f64 * 2.0 * half - half;
            let r = (x * x + z * z).sqrt();
            let value = if r < 1.0e-4 * lambda {
                0.0
            } else {
                let theta_p = (z / r).clamp(-1.0, 1.0).acos();
                let mag = field_mag(r, theta_p)?;
                mag.max(1.0e-300).log10()
            };
            lo = lo.min(value);
            hi = hi.max(value);
            log_field.push(value);
        }
    }
    if hi <= lo {
        hi = lo + 1.0;
    }
    let image = LabImage::false_color(
        "near_field_log_amplitude",
        "電気双極子の近接場 log10|E| (log10(V m^-1))、x-z 断面、範囲は画像内の最小..最大",
        w,
        h,
        &log_field,
        (lo, hi),
    )?;
    let row = h / 2;
    let target1 = 0.008 * lambda;
    let target2 = 0.016 * lambda;
    let idx = |x: f64| -> usize {
        (((x + half) / (2.0 * half)) * w as f64)
            .floor()
            .clamp(0.0, (w - 1) as f64) as usize
    };
    let (i1, i2) = (idx(target1), idx(target2));
    let x1 = (i1 as f64 + 0.5) / w as f64 * 2.0 * half - half;
    let x2 = (i2 as f64 + 0.5) / w as f64 * 2.0 * half - half;
    let zc = (row as f64 + 0.5) / h as f64 * 2.0 * half - half;
    let r1 = (x1 * x1 + zc * zc).sqrt();
    let r2 = (x2 * x2 + zc * zc).sqrt();
    let log1 = lo + decode_false_color(image.pixels[row * w + i1]) * (hi - lo);
    let log2 = lo + decode_false_color(image.pixels[row * w + i2]) * (hi - lo);
    let image_ratio = 10.0_f64.powf(log1 - log2);
    let image_ratio_expected = (r2 / r1).powi(3);

    // Far-field 1/r ratio and sphere power.
    let r_far = 1.0e5 / k;
    let far1 = field_mag(r_far, PI / 2.0)?;
    let far2 = field_mag(2.0 * r_far, PI / 2.0)?;
    let far_ratio = far1 / far2;
    let p_sphere = sphere_power(moment, freq, Length::new(lambda), 400)
        .map_err(echo_lab::lab_err)?
        .value();
    let p_larmor = larmor_power(moment, freq).value();

    let mut field_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let frac = i as f64 / 40.0;
        let r = 0.01 * lambda * (300.0_f64).powf(frac);
        let mag = field_mag(r, PI / 2.0)?;
        field_points.push((r, mag));
    }
    let mut power_points = Vec::new();
    for factor in [0.1, 0.5, 1.0, 3.0] {
        let r = Length::new(factor * lambda);
        let pw = sphere_power(moment, freq, r, 200).map_err(echo_lab::lab_err)?;
        power_points.push((r.value(), pw.value()));
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "field_vs_radius",
                "distance (m)",
                "electric field magnitude (V m^-1)",
                field_points,
            ),
            Series::new(
                "sphere_power_vs_radius",
                "sphere radius (m)",
                "radiated power (W)",
                power_points,
            ),
        ],
        checks: vec![
            Check::absolute(
                "quasi-static limit relative error at kr=1e-3 (1)",
                T025,
                (
                    Evidence::Analytic,
                    "full Hertz field compared with the electrostatic dipole E = (3(p.rhat)rhat - p)/(4 pi eps0 r^3); difference is O((kr)^2)",
                ),
                quasi_rel,
                0.0,
                1e-5,
            ),
            Check::relative(
                "near-field E(r)/E(2r) ratio (1)",
                T025,
                (
                    Evidence::Analytic,
                    "quasi-static electric dipole field falls as 1/r^3; ratio 8",
                ),
                near_ratio,
                8.0,
                1e-3,
            ),
            Check::relative(
                "near-field pixel ratio E(r1)/E(r2) (1)",
                T025,
                (
                    Evidence::Analytic,
                    "1/r^3 ratio read back from two pixels of the log-amplitude diagnostic image",
                ),
                image_ratio,
                image_ratio_expected,
                1e-1,
            ),
            Check::relative(
                "far-field E(r)/E(2r) ratio (1)",
                T026,
                (
                    Evidence::Analytic,
                    "radiated far field falls as 1/r; ratio 2 at large kr",
                ),
                far_ratio,
                2.0,
                1e-5,
            ),
            Check::relative(
                "sphere power vs Larmor power (W)",
                T026,
                (
                    Evidence::Invariant,
                    "time-averaged Poynting flux through a sphere equals mu0 omega^4 p^2 / (12 pi c)",
                ),
                p_sphere,
                p_larmor,
                2e-4,
            ),
            Check::relative(
                "free-space impedance eta0 = mu0 c (ohm)",
                T026,
                (Evidence::Analytic, "eta0 = sqrt(mu0/eps0) and mu0 c agree"),
                free_space_impedance(),
                MU_0 * SPEED_OF_LIGHT,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Dielectric loss and heating: PH-07-028, PH-07-037
// ---------------------------------------------------------------------------

fn absorbed_power_by_ode(delta_eps: f64, tau: f64, omega: f64, e0: f64) -> f64 {
    let period = 2.0 * PI / omega;
    let steps_per_period = 2000usize;
    let dt = period / steps_per_period as f64;
    let total_periods = 12usize;
    let rhs = |t: f64, p: f64| (delta_eps * EPSILON_0 * e0 * (omega * t).cos() - p) / tau;
    let mut p = 0.0;
    let mut t = 0.0;
    let mut sum = 0.0;
    let mut count = 0usize;
    let warm = (total_periods - 4) * steps_per_period;
    for step in 0..total_periods * steps_per_period {
        let k1 = rhs(t, p);
        let k2 = rhs(t + 0.5 * dt, p + 0.5 * dt * k1);
        let k3 = rhs(t + 0.5 * dt, p + 0.5 * dt * k2);
        let k4 = rhs(t + dt, p + dt * k3);
        let dp = dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if step >= warm {
            let e = e0 * (omega * t).cos();
            sum += e * k1;
            count += 1;
        }
        p += dp;
        t += dt;
    }
    sum / count as f64
}

fn dielectric_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T028: &[&str] = &["PH-07-028"];
    const T037: &[&str] = &["PH-07-037"];
    let es = p.si_value("em.existing_s07_b.eps_static")?;
    let einf = p.si_value("em.existing_s07_b.eps_infinite")?;
    let tau = p.si_value("em.existing_s07_b.relaxation_time")?;
    let e_rms_val = p.si_value("em.existing_s07_b.dielectric_field")?;
    let f = p.si_value("em.existing_s07_b.dielectric_frequency")?;
    let omega = 2.0 * PI * f;

    let mut real_points = Vec::with_capacity(81);
    let mut loss_points = Vec::with_capacity(81);
    let mut heat_points = Vec::with_capacity(81);
    for i in 0..=80 {
        let frac = i as f64 / 80.0 * 4.0 - 2.0; // -2..2 decades around f
        let fi = f * 10.0_f64.powf(frac);
        let wi = 2.0 * PI * fi;
        let eps = debye(es, einf, Time::new(tau), Frequency::new(wi)).map_err(echo_lab::lab_err)?;
        real_points.push((fi, eps.real));
        loss_points.push((fi, eps.loss));
        let p_heat = heating_density(Frequency::new(wi), eps.loss, ElectricField::new(e_rms_val))
            .map_err(echo_lab::lab_err)?;
        heat_points.push((fi, p_heat.value()));
    }

    let eps_op =
        debye(es, einf, Time::new(tau), Frequency::new(omega)).map_err(echo_lab::lab_err)?;
    let p_closed = heating_density(
        Frequency::new(omega),
        eps_op.loss,
        ElectricField::new(e_rms_val),
    )
    .map_err(echo_lab::lab_err)?
    .value();
    let e0 = e_rms_val * 2.0_f64.sqrt();
    let p_ode = absorbed_power_by_ode(es - einf, tau, omega, e0);

    let eps_max =
        debye(es, einf, Time::new(tau), Frequency::new(1.0 / tau)).map_err(echo_lab::lab_err)?;
    let max_ratio = eps_max.loss / (0.5 * (es - einf));
    let low =
        debye(es, einf, Time::new(tau), Frequency::new(1.0e-6 / tau)).map_err(echo_lab::lab_err)?;
    let low_ratio = low.real / es;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "debye_real_permittivity",
                "frequency (Hz)",
                "relative permittivity ε' (1)",
                real_points,
            ),
            Series::new(
                "debye_loss_factor",
                "frequency (Hz)",
                "loss factor ε'' (1)",
                loss_points,
            ),
            Series::new(
                "dielectric_heating",
                "frequency (Hz)",
                "absorbed power density (W m^-3)",
                heat_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Debye loss maximum at omega tau=1 (1)",
                T028,
                (Evidence::Analytic, "ε''(ωτ=1) = (ε_s - ε∞)/2"),
                max_ratio,
                1.0,
                1e-12,
            ),
            Check::relative(
                "Debye low-frequency limit ε'(0)/ε_s (1)",
                T028,
                (Evidence::Analytic, "static limit ε' -> ε_s as ωτ -> 0"),
                low_ratio,
                1.0,
                1e-12,
            ),
            Check::relative(
                "dielectric heating vs Debye ODE time average (W m^-3)",
                T037,
                (
                    Evidence::Convergence,
                    "RK4 time average of E dP/dt for tau dP/dt + P = eps0 (eps_s - eps_inf) E(t) compared with omega eps0 eps'' E_rms^2",
                ),
                p_closed,
                p_ode,
                1e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Mie scattering and Fresnel/slab optics: PH-07-031, PH-07-032, PH-07-033
// ---------------------------------------------------------------------------

fn airy_amplitudes(eps_r: f64, d_over_lambda: f64) -> (f64, f64) {
    let n = eps_r.sqrt();
    let r12 = (1.0 - n) / (1.0 + n);
    let theta = 2.0 * PI * n * d_over_lambda;
    let r2 = r12 * r12;
    let den = (1.0 - 2.0 * r2 * (2.0 * theta).cos() + r2 * r2).sqrt();
    let num_r = r12.abs() * (2.0 - 2.0 * (2.0 * theta).cos()).sqrt();
    (num_r / den, (1.0 - r2) / den)
}

fn slab_run(eps_r: f64, thickness: f64, with_slab: bool) -> Result<(Vec<f64>, Vec<f64>), LabError> {
    const DX: f64 = 1.0e-3;
    let nx = 160usize;
    let ny = 3usize;
    let period = 80usize;
    let omega_dt = 2.0 * PI / period as f64;
    let total = 1200usize;
    let ramp = 3 * period;
    let src = 30usize;
    let front = 45usize;
    let back = 100usize;
    let mut grid = Grid::new(GridConfig {
        nx,
        ny,
        dx: Length::new(DX),
        courant: 0.5,
        polarization: Polarization::Tm,
        x_edge: Edge::Pml(20),
        y_edge: Edge::Periodic,
        pml_reflection: 1e-8,
    })
    .map_err(echo_lab::lab_err)?;
    if with_slab {
        let cells = ((thickness / DX).round() as usize).clamp(1, 30);
        grid.set_columns(
            60..60 + cells,
            CellMaterial {
                eps_r,
                mu_r: 1.0,
                sigma: 0.0,
            },
        );
    }
    let mut rf = Vec::with_capacity(total);
    let mut rb = Vec::with_capacity(total);
    for n in 1..=total {
        grid.step();
        let env = if n < ramp {
            (PI * n as f64 / (2.0 * ramp as f64)).sin().powi(2)
        } else {
            1.0
        };
        let s = (omega_dt * n as f64).sin() * env;
        for j in 0..ny {
            grid.inject(src, j, s);
        }
        rf.push(grid.primary(front, 0));
        rb.push(grid.primary(back, 0));
    }
    Ok((rf, rb))
}

fn phasor_amplitude(rec: &[f64], omega_dt: f64, window: usize) -> f64 {
    let start = rec.len() - window;
    let (mut re, mut im) = (0.0, 0.0);
    for (idx, v) in rec.iter().enumerate().skip(start) {
        let ph = omega_dt * (idx + 1) as f64;
        re += v * ph.cos();
        im -= v * ph.sin();
    }
    re.hypot(im)
}

fn fresnel_reflectance(n1: f64, n2: f64, theta_i: f64) -> (f64, f64) {
    let sin_i = theta_i.sin();
    let sin_t = n1 / n2 * sin_i;
    if sin_t >= 1.0 {
        return (1.0, 1.0);
    }
    let cos_i = theta_i.cos();
    let cos_t = (1.0 - sin_t * sin_t).sqrt();
    let rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t);
    let rp = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t);
    (rs * rs, rp * rp)
}

fn optics_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T031: &[&str] = &["PH-07-031"];
    const T032: &[&str] = &["PH-07-032"];
    const T033: &[&str] = &["PH-07-033"];
    let radius = p.si_value("em.existing_s07_b.particle_radius")?;
    let wavelength = p.si_value("em.existing_s07_b.wavelength")?;
    let m = p.si_value("em.existing_s07_b.relative_index")?;
    let eps_r = p.si_value("em.existing_s07_b.slab_permittivity")?;
    let thickness = p.si_value("em.existing_s07_b.slab_thickness")?;

    // Mie efficiencies vs wavelength around the operating wavelength.
    let mut qe_points = Vec::with_capacity(31);
    let mut qh_points = Vec::with_capacity(31);
    for i in 0..=30 {
        let wl = wavelength * (0.7 + 0.6 * i as f64 / 30.0);
        let x = 2.0 * PI * radius / wl;
        let (qs_e, _) = efficiencies(CylinderPolarization::EParallel, m, x);
        let (qs_h, _) = efficiencies(CylinderPolarization::HParallel, m, x);
        qe_points.push((wl, qs_e));
        qh_points.push((wl, qs_h));
    }
    let x_op = 2.0 * PI * radius / wavelength;
    let (qsca_op, qext_op) = efficiencies(CylinderPolarization::EParallel, m, x_op);
    let optical_residual = (qext_op - qsca_op).abs() / qsca_op;

    let x_small = 0.02;
    let (qsca_small, _) = efficiencies(CylinderPolarization::EParallel, m, x_small);
    // 2D cylinder Rayleigh limit for E parallel: Q_sca -> (pi^2 / 8) x^3 (m^2 - 1)^2.
    let qsca_rayleigh = (PI * PI / 8.0) * x_small.powi(3) * (m * m - 1.0).powi(2);

    // Fresnel angle curves.
    let n2 = eps_r.sqrt();
    let mut rs_points = Vec::with_capacity(41);
    let mut rp_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let th = (PI / 2.0) * i as f64 / 40.0;
        let (rs, rp) = fresnel_reflectance(1.0, n2, th);
        rs_points.push((th, rs));
        rp_points.push((th, rp));
    }
    let theta_b = n2.atan();
    let brewster_rp = fresnel_reflectance(1.0, n2, theta_b).1;

    // Slab transmittance vs thickness from Airy formula (for the observable).
    let mut slab_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let d = thickness * (0.1 + 1.9 * i as f64 / 40.0);
        let d_over_lambda = d / 4.0e-2;
        let (_r, t) = airy_amplitudes(eps_r, d_over_lambda);
        slab_points.push((d, t * t));
    }

    // FDTD slab against the Airy formula.
    let omega_dt = 2.0 * PI / 80.0;
    let window = 4 * 80;
    let (ref_front, ref_back) = slab_run(eps_r, thickness, false)?;
    let (slab_front, slab_back) = slab_run(eps_r, thickness, true)?;
    let diff: Vec<f64> = slab_front
        .iter()
        .zip(&ref_front)
        .map(|(s, r)| s - r)
        .collect();
    let refl =
        phasor_amplitude(&diff, omega_dt, window) / phasor_amplitude(&ref_front, omega_dt, window);
    let trans = phasor_amplitude(&slab_back, omega_dt, window)
        / phasor_amplitude(&ref_back, omega_dt, window);
    const DX: f64 = 1.0e-3;
    let cells = ((thickness / DX).round() as usize).clamp(1, 30);
    let d_over_lambda = cells as f64 * DX / 4.0e-2;
    let (r_airy, t_airy) = airy_amplitudes(eps_r, d_over_lambda);

    Ok(LabOutput {
        series: vec![
            Series::new(
                "mie_qsca_e_parallel",
                "wavelength (m)",
                "Q_sca (1)",
                qe_points,
            ),
            Series::new(
                "mie_qsca_h_parallel",
                "wavelength (m)",
                "Q_sca (1)",
                qh_points,
            ),
            Series::new(
                "fresnel_rs",
                "incidence angle (rad)",
                "reflectance R_s (1)",
                rs_points,
            ),
            Series::new(
                "fresnel_rp",
                "incidence angle (rad)",
                "reflectance R_p (1)",
                rp_points,
            ),
            Series::new(
                "slab_transmittance",
                "thickness (m)",
                "power transmittance T (1)",
                slab_points,
            ),
        ],
        warnings: vec![
            "Mie 散乱は echo-em の 2 次元円柱模型で計算し、カードの 3 次元球の Rayleigh 式ではなく 2 次元の Rayleigh 極限で検証した".to_string(),
        ],
        checks: vec![
            Check::relative(
                "2D Rayleigh limit Q_sca at x=0.02 (1)",
                T031,
                (
                    Evidence::Analytic,
                    "2D cylinder Rayleigh formula Q_sca = (pi^2/8) x^3 (m^2-1)^2 compared with the Mie series",
                ),
                qsca_small,
                qsca_rayleigh,
                1e-2,
            ),
            Check::absolute(
                "Mie optical theorem (Q_ext - Q_sca)/Q_sca (1)",
                T031,
                (
                    Evidence::Invariant,
                    "for a lossless cylinder extinction equals scattering",
                ),
                optical_residual,
                0.0,
                1e-6,
            ),
            Check::absolute(
                "Brewster angle R_p (1)",
                T032,
                (
                    Evidence::Analytic,
                    "tan(theta_B) = n2/n1 gives r_p = 0",
                ),
                brewster_rp,
                0.0,
                1e-12,
            ),
            Check::relative(
                "FDTD slab reflection vs Airy |r| (1)",
                T032,
                (
                    Evidence::Analytic,
                    "FDTD reflected amplitude at the front probe compared with the analytic Airy amplitude for a lossless slab",
                ),
                refl,
                r_airy,
                6e-2,
            ),
            Check::relative(
                "FDTD slab transmission vs Airy |t| (1)",
                T033,
                (
                    Evidence::Analytic,
                    "FDTD transmitted amplitude at the back probe compared with the analytic Airy amplitude",
                ),
                trans,
                t_airy,
                6e-2,
            ),
            Check::relative(
                "lossless slab energy balance R+T (1)",
                T033,
                (
                    Evidence::Invariant,
                    "no absorption in the slab: reflected power plus transmitted power equals 1",
                ),
                refl * refl + trans * trans,
                1.0,
                8e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lorentz force, cyclotron motion and Hall effect: PH-07-034, PH-07-039
// ---------------------------------------------------------------------------

fn lorentz_hall_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T034: &[&str] = &["PH-07-034"];
    const T039: &[&str] = &["PH-07-039"];
    let b_val = p.si_value("em.existing_s07_b.magnetic_field")?;
    let e_val = p.si_value("em.existing_s07_b.electric_field")?;
    let n_val = p.si_value("em.existing_s07_b.carrier_density")?;
    let thickness = p.si_value("em.existing_s07_b.sample_thickness")?;
    let current = p.si_value("em.existing_s07_b.hall_current")?;
    let b_z = PlasmaB::new(b_val);
    let electron = Species::electron();

    // Electron cyclotron trajectory in pure B (and energy conservation).
    let v0 = 1.0e6;
    let omega_nr = ELEMENTARY_CHARGE * b_val / ELECTRON_MASS;
    let dt = 0.01 / omega_nr;
    let field_b = UniformField {
        e: [PlasmaE::new(0.0); 3],
        b: [PlasmaB::new(0.0), PlasmaB::new(0.0), b_z],
    };
    let mut state = ParticleState {
        position: [Length::new(0.0); 3],
        velocity: [Velocity::new(v0), Velocity::new(0.0), Velocity::new(0.0)],
    };
    let steps = 700usize;
    let mut angle_total = 0.0;
    let mut prev_angle = 0.0;
    let mut orbit = Vec::with_capacity(201);
    let speed_start = v0;
    for k in 0..steps {
        state = boris_push(&electron, state, &field_b, Time::new(dt));
        let vx = state.velocity[0].value();
        let vy = state.velocity[1].value();
        let ang = vy.atan2(vx);
        let mut delta = ang - prev_angle;
        if delta > PI {
            delta -= 2.0 * PI;
        } else if delta < -PI {
            delta += 2.0 * PI;
        }
        angle_total += delta;
        prev_angle = ang;
        if k % 3 == 0 {
            orbit.push((state.position[0].value(), state.position[1].value()));
        }
    }
    let speed_end = (state.velocity[0].value().powi(2)
        + state.velocity[1].value().powi(2)
        + state.velocity[2].value().powi(2))
    .sqrt();
    let omega_measured = angle_total.abs() / (steps as f64 * dt);
    let gamma = 1.0 / (1.0 - (v0 / SPEED_OF_LIGHT).powi(2)).sqrt();
    let omega_expected = ELEMENTARY_CHARGE * b_val / (gamma * ELECTRON_MASS);
    let energy_ratio = (speed_end / speed_start).powi(2);

    // E x B drift of a proton.
    let proton = Species::proton();
    let omega_p = ELEMENTARY_CHARGE * b_val / crate::plasma::constants::PROTON_MASS;
    let dt_p = 0.01 / omega_p;
    let period_steps = (2.0 * PI / (omega_p * dt_p)).ceil() as usize;
    let field_eb = UniformField {
        e: [PlasmaE::new(e_val), PlasmaE::new(0.0), PlasmaE::new(0.0)],
        b: [PlasmaB::new(0.0), PlasmaB::new(0.0), b_z],
    };
    let mut pstate = ParticleState {
        position: [Length::new(0.0); 3],
        velocity: [Velocity::new(0.0); 3],
    };
    let total_p_steps = 5 * period_steps;
    let mut drift_points = Vec::with_capacity(201);
    let mut y_after_one = 0.0;
    let mut t_after_one = 0.0;
    for k in 1..=total_p_steps {
        pstate = boris_push(&proton, pstate, &field_eb, Time::new(dt_p));
        if k == period_steps {
            y_after_one = pstate.position[1].value();
            t_after_one = k as f64 * dt_p;
        }
        if k % (total_p_steps / 100).max(1) == 0 {
            drift_points.push((k as f64 * dt_p, pstate.position[1].value()));
        }
    }
    let t_end = total_p_steps as f64 * dt_p;
    let y_end = pstate.position[1].value();
    let drift_measured = (y_end - y_after_one) / (t_end - t_after_one);
    let drift_expected = -e_val / b_val;

    // Hall effect observables.
    let q_e = ElectricCharge::new(-ELEMENTARY_CHARGE);
    let n = NumberDensity::new(n_val);
    let rh_measured = hall_coefficient(n, q_e).map_err(echo_lab::lab_err)?.value();
    let rh_positive = hall_coefficient(n, ElectricCharge::new(ELEMENTARY_CHARGE))
        .map_err(echo_lab::lab_err)?
        .value();
    let vh = hall_voltage(
        ElectricCurrent::new(current),
        MagB::new(b_val),
        Length::new(thickness),
        n,
        q_e,
    )
    .map_err(echo_lab::lab_err)?
    .value();
    let vh_expected = current * b_val / (n_val * ELEMENTARY_CHARGE * thickness);
    let tau = 1.0e-14;
    let drude = DrudeModel::new(n, q_e, Time::new(tau), Mass::new(ELECTRON_MASS))
        .map_err(echo_lab::lab_err)?;
    let rho0 = drude.resistivity_tensor(MagB::new(0.0))[0][0].value();
    let rho_b = drude.resistivity_tensor(MagB::new(b_val))[0][0].value();
    let magneto_ratio = rho_b / rho0;

    let mut hall_points = Vec::with_capacity(21);
    for i in 0..=20 {
        let b = b_val * 2.0 * i as f64 / 20.0;
        let v = hall_voltage(
            ElectricCurrent::new(current),
            MagB::new(b),
            Length::new(thickness),
            n,
            q_e,
        )
        .map_err(echo_lab::lab_err)?
        .value();
        hall_points.push((b, v));
    }

    Ok(LabOutput {
        series: vec![
            Series::new("electron_orbit", "x (m)", "y (m)", orbit),
            Series::new(
                "exb_drift_trajectory",
                "time (s)",
                "y position (m)",
                drift_points,
            ),
            Series::new(
                "hall_voltage_vs_field",
                "magnetic flux density (T)",
                "Hall voltage magnitude (V)",
                hall_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "cyclotron angular frequency from Boris trajectory (s^-1)",
                T034,
                (
                    Evidence::Analytic,
                    "Boris rotation frequency compared with |q| B/(gamma m_e) at omega dt = 0.01; gamma = 1/sqrt(1-v^2/c^2)",
                ),
                omega_measured,
                omega_expected,
                1e-4,
            ),
            Check::relative(
                "kinetic energy ratio in pure B (1)",
                T034,
                (
                    Evidence::Invariant,
                    "the magnetic force does no work; speed ratio after 700 steps is 1",
                ),
                energy_ratio,
                1.0,
                1e-6,
            ),
            Check::relative(
                "E x B drift velocity (m s^-1)",
                T034,
                (
                    Evidence::Analytic,
                    "average drift slope of a proton over 4 cyclotron periods compared with -E/B",
                ),
                drift_measured,
                drift_expected,
                2e-2,
            ),
            Check::relative(
                "copper free-electron Hall coefficient (m^3 C^-1)",
                T039,
                (
                    Evidence::Measured,
                    "card PH-07-039 §10 copper free-electron R_H = -7.37e-11 m^3 C^-1 (unverified)",
                ),
                rh_measured,
                -7.37e-11,
                2e-3,
            ),
            Check::relative(
                "Hall coefficient sign reversal (1)",
                T039,
                (
                    Evidence::Invariant,
                    "q -> -q flips the sign of R_H = 1/(n q)",
                ),
                rh_positive / rh_measured,
                -1.0,
                1e-12,
            ),
            Check::relative(
                "Hall voltage (V)",
                T039,
                (
                    Evidence::Analytic,
                    "V_H = I B / (n e t) evaluated independently",
                ),
                vh,
                vh_expected,
                1e-12,
            ),
            Check::relative(
                "single-carrier Drude magnetoresistance ratio (1)",
                T039,
                (
                    Evidence::Invariant,
                    "Drude resistivity tensor rho_xx(B) equals rho_xx(0)",
                ),
                magneto_ratio,
                1.0,
                1e-12,
            ),
        ],
        warnings: vec![
            "Hall 係数は単一キャリアの Drude 模型で、実測の金属はバンドの効果でずれる".to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Joule heat, induction heating and skin effect: PH-07-035, PH-07-036, PH-07-038
// ---------------------------------------------------------------------------

fn joule_induction_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T035: &[&str] = &["PH-07-035"];
    const T036: &[&str] = &["PH-07-036"];
    const T038: &[&str] = &["PH-07-038"];
    let sigma = p.si_value("em.existing_s07_b.conductor_conductivity")?;
    let i_val = p.si_value("em.existing_s07_b.joule_current")?;
    let length = p.si_value("em.existing_s07_b.wire_length")?;
    let area = p.si_value("em.existing_s07_b.wire_area")?;
    let f_ind = p.si_value("em.existing_s07_b.induction_frequency")?;
    let h0_val = p.si_value("em.existing_s07_b.induction_field")?;
    let a_val = p.si_value("em.existing_s07_b.plate_half_thickness")?;
    let f_skin = p.si_value("em.existing_s07_b.skin_frequency")?;
    let radius = p.si_value("em.existing_s07_b.wire_radius")?;

    let rho = Resistivity::new(1.0 / sigma);
    let r_wire = wire_resistance(rho, Length::new(length), Area::new(area))
        .map_err(echo_lab::lab_err)?
        .value();
    let p_joule = joule_power(ElectricCurrent::new(i_val), Resistance::new(r_wire)).value();
    let j_val = i_val / area;
    let e_val = j_val / sigma;
    let q_density = joule_density(Conductivity::new(sigma), ElectricField::new(e_val)).value();
    let q_expected = i_val * i_val * r_wire / (area * length);
    let heat_rate = adiabatic_heating_rate(
        PowerDensity::new(q_density),
        Density::new(8960.0),
        SpecificHeat::new(385.0),
    )
    .map_err(echo_lab::lab_err)?
    .value();
    let heat_expected = q_density / (8960.0 * 385.0);

    let mut joule_points = Vec::with_capacity(21);
    for i in 0..=20 {
        let current = i_val * (0.1 + 1.9 * i as f64 / 20.0);
        let p = joule_power(ElectricCurrent::new(current), Resistance::new(r_wire)).value();
        joule_points.push((current, p));
    }

    let omega_ind = 2.0 * PI * f_ind;
    let omega_ind_f = Frequency::new(omega_ind);
    let h0 = MagneticFieldStrength::new(h0_val);
    let a = Length::new(a_val);
    let closed_power = plate_surface_power(h0, a, Conductivity::new(sigma), omega_ind_f, 1.0)
        .map_err(echo_lab::lab_err)?
        .value();
    let joule_integral = simpson(-a_val, a_val, 2000, |x| {
        let j = plate_current_density(
            h0,
            a,
            Conductivity::new(sigma),
            omega_ind_f,
            1.0,
            Length::new(x),
        );
        match j {
            Ok(c) => c.norm_sqr(),
            Err(_) => 0.0,
        }
    }) / (2.0 * sigma);

    let mut plate_points = Vec::with_capacity(21);
    for i in 0..=20 {
        let aa = a_val * (0.5 + 1.5 * i as f64 / 20.0);
        let p = plate_surface_power(
            h0,
            Length::new(aa),
            Conductivity::new(sigma),
            omega_ind_f,
            1.0,
        )
        .map_err(echo_lab::lab_err)?
        .value();
        plate_points.push((aa, p));
    }

    let delta_op = wave_delta(Frequency::new(f_skin), WaveConductivity::new(sigma), 1.0)
        .map_err(echo_lab::lab_err)?
        .value();
    let delta_expected = (2.0 / (2.0 * PI * f_skin * MU_0 * sigma)).sqrt();
    let delta_micron = delta_op / 1.0e-6;
    let ac_dc =
        wire_ac_dc_ratio(Length::new(radius), Length::new(delta_op)).map_err(echo_lab::lab_err)?;
    let ac_dc_expected = radius / (2.0 * delta_op) + 0.25;

    let mut skin_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let frac = i as f64 / 40.0 * 2.0 - 1.0;
        let fi = f_skin * 10.0_f64.powf(frac);
        let d = wave_delta(Frequency::new(fi), WaveConductivity::new(sigma), 1.0)
            .map_err(echo_lab::lab_err)?;
        skin_points.push((fi, d.value()));
    }
    let start = (10.0 * delta_op).max(0.1 * radius).min(radius * 0.5);
    let mut ratio_points = Vec::with_capacity(21);
    for i in 0..=20 {
        let r = start + (2.0 * radius - start) * i as f64 / 20.0;
        if let Ok(ratio) = wire_ac_dc_ratio(Length::new(r), Length::new(delta_op)) {
            ratio_points.push((r, ratio));
        }
    }
    if ratio_points.len() < 2 {
        ratio_points.push((radius, ac_dc));
        ratio_points.push((1.01 * radius, ac_dc * 1.01));
    }
    let _ = p_joule;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "joule_power_vs_current",
                "current (A)",
                "Joule power (W)",
                joule_points,
            ),
            Series::new(
                "induction_power_vs_thickness",
                "plate half-thickness (m)",
                "surface power density (W m^-2)",
                plate_points,
            ),
            Series::new(
                "skin_depth_vs_frequency",
                "frequency (Hz)",
                "skin depth (m)",
                skin_points,
            ),
            Series::new(
                "ac_dc_ratio_vs_radius",
                "wire radius (m)",
                "R_ac / R_dc (1)",
                ratio_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "volumetric Joule heating vs I^2 R/V (W m^-3)",
                T035,
                (
                    Evidence::Invariant,
                    "q = sigma E^2 = (I/A)^2 / sigma equals I^2 R / (A L) with R = rho L/A",
                ),
                q_density,
                q_expected,
                1e-12,
            ),
            Check::relative(
                "adiabatic heating rate (K s^-1)",
                T035,
                (
                    Evidence::Analytic,
                    "dT/dt = q / (rho_m c_p) with copper rho_m = 8960 kg m^-3 and c_p = 385 J kg^-1 K^-1",
                ),
                heat_rate,
                heat_expected,
                1e-12,
            ),
            Check::relative(
                "plate induction power vs Joule integral (W m^-2)",
                T036,
                (
                    Evidence::Invariant,
                    "Poynting surface power equals the volume integral of |J|^2/(2 sigma) over both faces",
                ),
                closed_power,
                joule_integral,
                1e-5,
            ),
            Check::relative(
                "skin depth vs sqrt(2/(omega mu sigma)) (m)",
                T038,
                (
                    Evidence::Analytic,
                    "closed-form skin depth compared with the independent algebraic expression",
                ),
                delta_op,
                delta_expected,
                1e-12,
            ),
            Check::relative(
                "copper skin depth at 1 MHz (um)",
                T038,
                (
                    Evidence::Measured,
                    "card PH-07-038 §10 copper skin depth at 1 MHz about 66.1 um (Ramo et al.; unverified)",
                ),
                delta_micron,
                66.1,
                2e-2,
            ),
            Check::relative(
                "round-wire AC/DC resistance ratio (1)",
                T038,
                (
                    Evidence::Analytic,
                    "asymptotic a >= 10 delta form a/(2 delta) + 1/4 compared with the independent expression",
                ),
                ac_dc,
                ac_dc_expected,
                1e-12,
            ),
        ],
        warnings: vec!["表皮効果は円柱の先頭漸近項で、δ/a が小さい範囲の式".to_string()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Magnetostriction and magnetic levitation: PH-07-046, PH-07-063
// ---------------------------------------------------------------------------

fn magnetostriction_levitation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T046: &[&str] = &["PH-07-046"];
    const T063: &[&str] = &["PH-07-063"];
    let lambda_s = p.si_value("em.existing_s07_b.lambda_s")?;
    let m = p.si_value("em.existing_s07_b.magnet_magnetization")?;
    let mr = p.si_value("em.existing_s07_b.magnet_radius")?;
    let ml = p.si_value("em.existing_s07_b.magnet_length")?;
    let chi = p.si_value("em.existing_s07_b.diamag_chi")?;
    let rho = p.si_value("em.existing_s07_b.diamag_density")?;
    let g = 9.80665;
    let magnet = CylinderMagnet::new(Magnetization::new(m), Length::new(mr), Length::new(ml))
        .map_err(echo_lab::lab_err)?;
    let rho_q = Density::new(rho);
    let g_q = Acceleration::new(g);

    let mut lambda_points = Vec::with_capacity(73);
    for i in 0..=72 {
        let theta = 2.0 * PI * i as f64 / 72.0;
        let lam = isotropic_magnetostriction(lambda_s, theta).map_err(echo_lab::lab_err)?;
        lambda_points.push((theta, lam.value()));
    }

    let mut force_points = Vec::with_capacity(61);
    let z_max = 5.0 * ml.max(1.0e-3);
    for i in 0..=60 {
        let z = 0.5 * ml + (z_max - 0.5 * ml) * i as f64 / 60.0;
        let f = axial_diamagnetic_net_force_per_volume(&magnet, chi, rho_q, g_q, Length::new(z))
            .map_err(echo_lab::lab_err)?;
        force_points.push((z, f));
    }

    let lambda_long = longitudinal_magnetostriction(lambda_s)
        .map_err(echo_lab::lab_err)?
        .value();
    let lambda_trans = transverse_magnetostriction(lambda_s)
        .map_err(echo_lab::lab_err)?
        .value();
    let lambda_zero = isotropic_magnetostriction(lambda_s, 0.0)
        .map_err(echo_lab::lab_err)?
        .value();
    let trace = lambda_long + 2.0 * lambda_trans;

    let height = cylinder_levitation_height(&magnet, chi, rho_q, g_q, Length::new(0.01))
        .map_err(echo_lab::lab_err)?;
    let residual = axial_diamagnetic_net_force_per_volume(&magnet, chi, rho_q, g_q, height)
        .map_err(echo_lab::lab_err)?;
    let dz = 1.0e-6;
    let f_plus = axial_diamagnetic_net_force_per_volume(
        &magnet,
        chi,
        rho_q,
        g_q,
        Length::new(height.value() + dz),
    )
    .map_err(echo_lab::lab_err)?;
    let f_minus = axial_diamagnetic_net_force_per_volume(
        &magnet,
        chi,
        rho_q,
        g_q,
        Length::new(height.value() - dz),
    )
    .map_err(echo_lab::lab_err)?;
    let slope_sign = if (f_plus - f_minus) / (2.0 * dz) < 0.0 {
        1.0
    } else {
        -1.0
    };

    let required = levitation_required_b_db_dz(chi, rho_q, g_q)
        .map_err(echo_lab::lab_err)?
        .value();
    let required_expected = MU_0 * rho * g / chi.abs();

    // Earnshaw: fixed dipole energy is harmonic; Richardson-extrapolated central laplacian.
    let moment = [
        MagneticDipoleMoment::new(0.8),
        MagneticDipoleMoment::new(-0.5),
        MagneticDipoleMoment::new(1.2),
    ];
    let probe = [
        MagneticDipoleMoment::new(0.3),
        MagneticDipoleMoment::new(0.9),
        MagneticDipoleMoment::new(-0.4),
    ];
    let p0 = [0.45_f64, -0.35, 0.6];
    let pos = [Length::new(p0[0]), Length::new(p0[1]), Length::new(p0[2])];
    let b_center =
        dipole_field_at(moment, [Length::new(0.0); 3], pos).map_err(echo_lab::lab_err)?;
    let u_center = -(probe[0].value() * b_center[0].value()
        + probe[1].value() * b_center[1].value()
        + probe[2].value() * b_center[2].value());
    let r_ref = (p0[0] * p0[0] + p0[1] * p0[1] + p0[2] * p0[2]).sqrt();
    let energy_at = |p: [f64; 3]| -> Result<f64, LabError> {
        let b = dipole_field_at(
            moment,
            [Length::new(0.0); 3],
            [Length::new(p[0]), Length::new(p[1]), Length::new(p[2])],
        )
        .map_err(echo_lab::lab_err)?;
        Ok(-(probe[0].value() * b[0].value()
            + probe[1].value() * b[1].value()
            + probe[2].value() * b[2].value()))
    };
    let lap = |h: f64| -> Result<f64, LabError> {
        let mut sum = 0.0;
        for k in 0..3 {
            let mut pp = p0;
            let mut pm = p0;
            pp[k] += h;
            pm[k] -= h;
            sum += (energy_at(pp)? - 2.0 * u_center + energy_at(pm)?) / (h * h);
        }
        Ok(sum)
    };
    let l1 = lap(2.0e-2)?;
    let l2 = lap(1.0e-2)?;
    let l3 = lap(5.0e-3)?;
    let extrap = (4.0 * l3 - l2) / 3.0;
    let scale = u_center.abs() / (r_ref * r_ref);
    let harmonic_norm = extrap / scale;
    let _ = l1;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "magnetostriction_vs_angle",
                "angle theta (rad)",
                "strain lambda (1)",
                lambda_points,
            ),
            Series::new(
                "levitation_force_vs_height",
                "height z above magnet centre (m)",
                "net vertical force per volume (N m^-3)",
                force_points,
            ),
        ],
        checks: vec![
            Check::absolute(
                "lambda(0) - lambda_s (1)",
                T046,
                (
                    Evidence::Analytic,
                    "isotropic magnetostriction at theta=0 equals lambda_s",
                ),
                lambda_zero - lambda_s,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "lambda(pi/2) - (-lambda_s/2) (1)",
                T046,
                (
                    Evidence::Analytic,
                    "at theta = pi/2 the isotropic formula gives -lambda_s/2",
                ),
                lambda_trans - (-0.5 * lambda_s),
                0.0,
                1e-12,
            ),
            Check::absolute(
                "volume preservation lambda_parallel + 2 lambda_perp (1)",
                T046,
                (
                    Evidence::Invariant,
                    "isotropic magnetostriction is volume conserving: lambda_parallel + 2 lambda_perp = 0",
                ),
                trace,
                0.0,
                1e-12,
            ),
            Check::relative(
                "required |B dB/dz| for levitation (T^2 m^-1)",
                T063,
                (
                    Evidence::Analytic,
                    "vertical balance mu0 rho g / |chi| evaluated independently",
                ),
                required,
                required_expected,
                1e-12,
            ),
            Check::absolute(
                "net force residual at levitation height (N m^-3)",
                T063,
                (
                    Evidence::Invariant,
                    "height found by bisection has zero net vertical force",
                ),
                residual,
                0.0,
                1e-3,
            ),
            Check::absolute(
                "vertical stability sign dF/dz < 0 (1)",
                T063,
                (
                    Evidence::Invariant,
                    "stable vertical equilibrium requires a negative force slope",
                ),
                slope_sign,
                1.0,
                0.0,
            ),
            Check::absolute(
                "fixed-dipole Earnshaw laplacian / (|U|/r^2) (1)",
                T063,
                (
                    Evidence::Invariant,
                    "Earnshaw: U = -m.B of a fixed dipole is harmonic; Richardson-extrapolated central laplacian vanishes",
                ),
                harmonic_norm,
                0.0,
                2e-5,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "em.existing_s07_b.wave_propagation",
            title: "平面電磁波の伝播",
            terms: &["PH-07-023"],
            params: &[
                "em.existing_s07_b.wave_frequency",
                "em.existing_s07_b.wave_amplitude",
            ],
            run: waveform_lab,
        },
        Lab {
            id: "em.existing_s07_b.dipole_near_far",
            title: "電気双極子の近接場と遠方場",
            terms: &["PH-07-025", "PH-07-026"],
            params: &[
                "em.existing_s07_b.dipole_moment",
                "em.existing_s07_b.dipole_frequency",
            ],
            run: dipole_lab,
        },
        Lab {
            id: "em.existing_s07_b.dielectric_loss",
            title: "誘電損失と誘電加熱",
            terms: &["PH-07-028", "PH-07-037"],
            params: &[
                "em.existing_s07_b.eps_static",
                "em.existing_s07_b.eps_infinite",
                "em.existing_s07_b.relaxation_time",
                "em.existing_s07_b.dielectric_field",
                "em.existing_s07_b.dielectric_frequency",
            ],
            run: dielectric_lab,
        },
        Lab {
            id: "em.existing_s07_b.optics_interface",
            title: "Mie 散乱と Fresnel 反射・透過",
            terms: &["PH-07-031", "PH-07-032", "PH-07-033"],
            params: &[
                "em.existing_s07_b.particle_radius",
                "em.existing_s07_b.wavelength",
                "em.existing_s07_b.relative_index",
                "em.existing_s07_b.slab_permittivity",
                "em.existing_s07_b.slab_thickness",
            ],
            run: optics_lab,
        },
        Lab {
            id: "em.existing_s07_b.lorentz_hall",
            title: "ローレンツ力とホール効果",
            terms: &["PH-07-034", "PH-07-039"],
            params: &[
                "em.existing_s07_b.magnetic_field",
                "em.existing_s07_b.electric_field",
                "em.existing_s07_b.carrier_density",
                "em.existing_s07_b.sample_thickness",
                "em.existing_s07_b.hall_current",
            ],
            run: lorentz_hall_lab,
        },
        Lab {
            id: "em.existing_s07_b.joule_induction",
            title: "ジュール熱・誘導加熱・表皮効果",
            terms: &["PH-07-035", "PH-07-036", "PH-07-038"],
            params: &[
                "em.existing_s07_b.conductor_conductivity",
                "em.existing_s07_b.joule_current",
                "em.existing_s07_b.wire_length",
                "em.existing_s07_b.wire_area",
                "em.existing_s07_b.induction_frequency",
                "em.existing_s07_b.induction_field",
                "em.existing_s07_b.plate_half_thickness",
                "em.existing_s07_b.skin_frequency",
                "em.existing_s07_b.wire_radius",
            ],
            run: joule_induction_lab,
        },
        Lab {
            id: "em.existing_s07_b.magnetostriction_levitation",
            title: "磁歪と反磁性による磁気浮上",
            terms: &["PH-07-046", "PH-07-063"],
            params: &[
                "em.existing_s07_b.lambda_s",
                "em.existing_s07_b.magnet_magnetization",
                "em.existing_s07_b.magnet_radius",
                "em.existing_s07_b.magnet_length",
                "em.existing_s07_b.diamag_chi",
                "em.existing_s07_b.diamag_density",
            ],
            run: magnetostriction_levitation_lab,
        },
    ]
}
