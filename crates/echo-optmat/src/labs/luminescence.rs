//! Phenomenon labs of T-0354: luminescence, incandescence and related light-emitting processes.
//!
//! Terms: PH-08-057, PH-08-060, PH-08-061, PH-08-062, PH-08-063, PH-08-064, PH-08-065,
//! PH-08-095, PH-08-097, PH-08-098, PH-08-102, PH-08-109, PH-08-117

use echo_core::math::complex::Complex64;
use echo_core::units::{
    Area, ElectricCharge, ElectricCurrent, Energy, Frequency, Length, Mass, Temperature, Time,
};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::emission::planck::{PlanckConstants, spectral_radiance};
use crate::luminescence::chem::{
    integrate_bioluminescence, integrate_chemiluminescence, michaelis_menten_rate,
};
use crate::luminescence::electric::{active_volume, integrate_led};
use crate::luminescence::emission::{
    EmitterRates, dipole_pattern, emitted_photons, gaussian_band_nm, integrate_excited_population,
    voigt_profile,
};
use crate::luminescence::incandescence::{
    WIEN_B, graybody_spectral_radiance, integrated_radiance, peak_wavelength,
};
use crate::luminescence::photochem::{
    BrightenerOptics, arrhenius_rate, bleaching_rate, integrate_photobleaching,
    integrate_photochromism, photochromic_forward_rate,
};
use crate::luminescence::quantum_dot::{
    BrusConstants, QuantumDotMaterial, confined_energy_analytic, confined_energy_fd,
    emission_spectrum as qd_emission_spectrum, peak_wavelength as qd_peak_wavelength,
};
use crate::luminescence::scintillation::{
    REFERENCE_CN2, aperture_average, fit_structure_slope, fresnel_propagate_1d,
    generate_phase_screen, structure_function,
};

/// Picks every `stride`-th point so series stay compact.
fn decimated(points: &[(Time, f64)], stride: usize) -> Vec<(f64, f64)> {
    points
        .iter()
        .step_by(stride.max(1))
        .map(|(t, v)| (t.value(), *v))
        .collect()
}

fn blob_xyz(
    name: &'static str,
    caption: impl Into<String>,
    xyz: [f64; 3],
    white_y: f64,
    width: usize,
    height: usize,
) -> Result<LabImage, LabError> {
    let mut pixels = Vec::with_capacity(width * height);
    let cx = (width as f64 - 1.0) / 2.0;
    let cy = (height as f64 - 1.0) / 2.0;
    let rx = (width as f64 * 0.32).max(1.0);
    let ry = (height as f64 * 0.32).max(1.0);
    for y in 0..height {
        for x in 0..width {
            let dx = (x as f64 - cx) / rx;
            let dy = (y as f64 - cy) / ry;
            let r2 = dx * dx + dy * dy;
            let falloff = (-0.5 * r2).exp();
            pixels.push(xyz.map(|v| v * falloff));
        }
    }
    LabImage::from_xyz(name, caption, width, height, &pixels, white_y)
}

fn white_xyz() -> [f64; 3] {
    xyz_of(|nm| {
        if (360.0..=830.0).contains(&nm) {
            1.0
        } else {
            0.0
        }
    })
}

fn spectrum_on_grid(
    spectrum: impl Fn(f64) -> f64,
    start_nm: f64,
    end_nm: f64,
    step_nm: f64,
) -> Vec<(f64, f64)> {
    let mut points = Vec::new();
    let n = ((end_nm - start_nm) / step_nm).round() as usize;
    for i in 0..=n {
        let nm = start_nm + i as f64 * step_nm;
        points.push((nm, spectrum(nm)));
    }
    points
}

fn emission_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-057", "PH-08-095"];
    let quantum_yield = p.get_f64("optmat.luminescence.emitter_quantum_yield")?;
    let lifetime: Time = p.get("optmat.luminescence.emitter_lifetime")?;
    let rates = EmitterRates::from_lifetime_yield(lifetime, quantum_yield).map_err(lab_err)?;
    let n0 = 1.0;
    let t_end = Time::new(10.0 * lifetime.value());
    let steps = 4000usize;
    let trajectory = integrate_excited_population(n0, &rates, t_end, steps).map_err(lab_err)?;
    let tau = 1.0 / rates.total().value();
    let last = trajectory
        .last()
        .copied()
        .ok_or_else(|| LabError("empty trajectory".into()))?;
    let expected_final = n0 * (-(last.0.value()) / tau).exp();
    let photons = emitted_photons(&trajectory, rates.radiative);
    let expected_photons = n0 * quantum_yield * (1.0 - (-(t_end.value()) / tau).exp());

    // Dipole pattern integral: int sin^2(theta) dOmega = 8 pi / 3.
    let n = 2000usize;
    let h = std::f64::consts::PI / n as f64;
    let mut integral = 0.0;
    for i in 0..=n {
        let theta = i as f64 * h;
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        integral += w * dipole_pattern(theta) * theta.sin();
    }
    integral *= 2.0 * std::f64::consts::PI * h / 3.0;

    let line = |nm: f64| quantum_yield * voigt_profile(nm - 550.0, 2.0, 1.0);
    let xyz = xyz_of(line);
    let image = blob_xyz(
        "emission",
        "発光芒の分光（550 nm 付近の Voigt 線、線形 sRGB、白色基準 0.5）",
        xyz,
        0.5,
        48,
        48,
    )?;
    let mut decay_series = decimated(&trajectory, 40);
    if decay_series.is_empty() {
        decay_series.push((0.0, n0));
    }
    let dipole_series: Vec<(f64, f64)> = (0..=90)
        .map(|i| {
            let theta = i as f64 * std::f64::consts::PI / 180.0;
            (i as f64, dipole_pattern(theta))
        })
        .collect();
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "excited_population",
                "time (s)",
                "excited population N2 (1)",
                decay_series,
            ),
            Series::new(
                "dipole_pattern",
                "angle from dipole axis (deg)",
                "sin^2(theta) (1)",
                dipole_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "excited population at 10 lifetimes",
                TERMS,
                (
                    Evidence::Analytic,
                    "N(t) = N0 exp(-t / tau) with tau = 1/(A21+Q)",
                ),
                last.1,
                expected_final,
                1.0e-8,
            ),
            Check::relative(
                "radiative photons / N0",
                TERMS,
                (
                    Evidence::Invariant,
                    "integral A21 N dt = Phi (1 - exp(-T/tau))",
                ),
                photons,
                expected_photons,
                1.0e-4,
            ),
            Check::relative(
                "dipole solid-angle integral (sr)",
                &["PH-08-095"],
                (Evidence::Analytic, "int sin^2(theta) dOmega = 8 pi / 3"),
                integral,
                8.0 * std::f64::consts::PI / 3.0,
                1.0e-6,
            ),
        ],
        warnings: Vec::new(),
        ..LabOutput::default()
    })
}

fn incandescence_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let temperature = read_temperature(p, "optmat.luminescence.filament_temperature")?;
    let emissivity = p.get_f64("optmat.luminescence.tungsten_emissivity")?;
    let constants = PlanckConstants::from_params(p)?;
    let sigma_sb = p.si_value("const.sigma_SB")?;
    let total = integrated_radiance(&constants, temperature, emissivity, 4000)
        .map_err(lab_err)?
        .value();
    let expected_total = emissivity * sigma_sb * temperature.value().powi(4) / std::f64::consts::PI;
    let peak = peak_wavelength(&constants, temperature).map_err(lab_err)?;
    let expected_peak = WIEN_B / temperature.value();

    // Exposure calibrated at the nominal tungsten filament (2700 K, emissivity 0.45).
    let reference_xyz = xyz_of(|nm| {
        let lambda = Length::new(nm * 1.0e-9);
        graybody_spectral_radiance(&constants, lambda, Temperature::new(2700.0), 0.45)
            .map(|v| v.value() * 1.0e-9)
            .unwrap_or(0.0)
    });
    let white_y = reference_xyz[1].max(1.0e-30);

    let xyz = xyz_of(|nm| {
        let lambda = Length::new(nm * 1.0e-9);
        graybody_spectral_radiance(&constants, lambda, temperature, emissivity)
            .map(|v| v.value() * 1.0e-9)
            .unwrap_or(0.0)
    });
    // Filament bar: glowing horizontal strip with a vertical glow profile.
    let (w, h) = (192usize, 144usize);
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        let cy = (h as f64 - 1.0) / 2.0;
        let dy = (y as f64 - cy) / (h as f64 * 0.18);
        let vprofile = (-0.5 * dy * dy).exp();
        for x in 0..w {
            let cx = (w as f64 - 1.0) / 2.0;
            let dx = (x as f64 - cx) / (w as f64 * 0.46);
            let ends = if dx.abs() <= 1.0 {
                (1.0 - dx.powi(8)).max(0.0)
            } else {
                0.0
            };
            let f = vprofile * ends;
            pixels.push(xyz.map(|v| v * f));
        }
    }
    let image = LabImage::from_xyz(
        "incandescence",
        "グレー体フィラメントの可視分光（線形 sRGB、基準は 2700 K・ε=0.45）",
        w,
        h,
        &pixels,
        white_y,
    )?;
    let spectrum = spectrum_on_grid(
        |nm| {
            graybody_spectral_radiance(
                &constants,
                Length::new(nm * 1.0e-9),
                temperature,
                emissivity,
            )
            .map(|v| v.value() * 1.0e-9)
            .unwrap_or(0.0)
        },
        300.0,
        1500.0,
        10.0,
    );
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "spectrum",
            "wavelength (nm)",
            "L_lambda (W sr^-1 m^-2 nm^-1)",
            spectrum,
        )],
        checks: vec![
            Check::relative(
                "integrated radiance (W sr^-1 m^-2)",
                &["PH-08-060"],
                (
                    Evidence::Analytic,
                    "int epsilon B_lambda dlambda = epsilon sigma_SB T^4 / pi",
                ),
                total,
                expected_total,
                1.0e-5,
            ),
            Check::relative(
                "Wien peak wavelength (m)",
                &["PH-08-060"],
                (
                    Evidence::Analytic,
                    "lambda_max = b / T, b = 2.897771955e-3 m K",
                ),
                peak.value(),
                expected_peak,
                1.0e-5,
            ),
        ],
        warnings: vec![
            "灰色体近似: タングステンの分光放射率の波長・温度依存は一定値として扱う".into(),
        ],
        ..LabOutput::default()
    })
}

fn fluorescence_phosphorescence_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let qy_f = p.get_f64("optmat.luminescence.fluorescence_quantum_yield")?;
    let tau_f: Time = p.get("optmat.luminescence.fluorescence_lifetime")?;
    let isc = p.get_f64("optmat.luminescence.phosphorescence_isc_yield")?;
    let qy_p = p.get_f64("optmat.luminescence.phosphorescence_triplet_yield")?;
    let tau_p: Time = p.get("optmat.luminescence.phosphorescence_lifetime")?;
    let n_abs = 1.0;

    let rates_f = EmitterRates::from_lifetime_yield(tau_f, qy_f).map_err(lab_err)?;
    let t_end_f = Time::new(10.0 * tau_f.value());
    let fl = integrate_excited_population(n_abs, &rates_f, t_end_f, 2000).map_err(lab_err)?;
    let fl_last = fl
        .last()
        .copied()
        .ok_or_else(|| LabError("empty fluorescence trajectory".into()))?;
    let expected_fl = n_abs * (-(fl_last.0.value()) / tau_f.value()).exp();

    let n_triplet0 = n_abs * isc;
    let rates_p = EmitterRates::from_lifetime_yield(tau_p, qy_p).map_err(lab_err)?;
    let t_end_p = Time::new(10.0 * tau_p.value());
    let ph = integrate_excited_population(n_triplet0, &rates_p, t_end_p, 4000).map_err(lab_err)?;
    let ph_last = ph
        .last()
        .copied()
        .ok_or_else(|| LabError("empty phosphorescence trajectory".into()))?;
    let ph_photons = emitted_photons(&ph, rates_p.radiative);
    let expected_ph_photons =
        n_triplet0 * qy_p * (1.0 - (-(ph_last.0.value()) / tau_p.value()).exp());

    let fl_xyz = xyz_of(|nm| qy_f * gaussian_band_nm(nm, 520.0, 22.0));
    let ph_xyz = xyz_of(|nm| isc * qy_p * gaussian_band_nm(nm, 600.0, 32.0));
    let (w, h) = (192usize, 144usize);
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let fx = (x as f64 - w as f64 * 0.30) / (w as f64 * 0.22);
            let px = (x as f64 - w as f64 * 0.70) / (w as f64 * 0.22);
            let fy = (y as f64 - h as f64 * 0.5) / (h as f64 * 0.28);
            let fl_fall = (-0.5 * (fx * fx + fy * fy)).exp();
            let ph_fall = (-0.5 * (px * px + fy * fy)).exp();
            let mut c = [0.0; 3];
            for k in 0..3 {
                c[k] = fl_xyz[k] * fl_fall + ph_xyz[k] * ph_fall;
            }
            pixels.push(c);
        }
    }
    let image = LabImage::from_xyz(
        "fluorescence_phosphorescence",
        "蛍光（左、520 nm）と燐光（右、600 nm）の分光（線形 sRGB、白色基準 0.5）",
        w,
        h,
        &pixels,
        0.5,
    )?;
    let fl_series = decimated(&fl, 20);
    let ph_series = decimated(&ph, 40);
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "fluorescence_decay",
                "time (s)",
                "excited population (1)",
                fl_series,
            ),
            Series::new(
                "phosphorescence_decay",
                "time (s)",
                "triplet population (1)",
                ph_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "fluorescence population at 10 lifetimes",
                &["PH-08-061"],
                (Evidence::Analytic, "N(t) = N0 exp(-t / tau_F)"),
                fl_last.1,
                expected_fl,
                1.0e-8,
            ),
            Check::relative(
                "phosphorescence photons / N0",
                &["PH-08-062"],
                (Evidence::Invariant, "Phi_ISC Phi_P (1 - exp(-T/tau_P))"),
                ph_photons,
                expected_ph_photons,
                1.0e-4,
            ),
        ],
        warnings: Vec::new(),
        ..LabOutput::default()
    })
}

fn chem_bio_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let chem_k = p.si_value("optmat.luminescence.chem_rate_constant")?;
    let chem_c0 = p.si_value("optmat.luminescence.chem_initial_concentration")?;
    let chem_qy = p.get_f64("optmat.luminescence.chem_quantum_yield")?;
    let bio_vmax = p.si_value("optmat.luminescence.bio_vmax")?;
    let bio_km = p.si_value("optmat.luminescence.bio_km")?;
    let bio_qy = p.get_f64("optmat.luminescence.bio_quantum_yield")?;
    let bio_s0 = p.si_value("optmat.luminescence.bio_initial_substrate")?;

    let t_chem = 200.0_f64;
    let chem = integrate_chemiluminescence(chem_c0, chem_k, chem_qy, Time::new(t_chem), 4000)
        .map_err(lab_err)?;
    let chem_last = chem
        .concentration
        .last()
        .copied()
        .ok_or_else(|| LabError("empty chem evolution".into()))?;
    let chem_photons = chem
        .cumulative_photons
        .last()
        .map(|p| p.1)
        .ok_or_else(|| LabError("empty chem photons".into()))?;
    let chem_expected_c = chem_c0 / (1.0 + chem_k * chem_c0 * t_chem);
    let chem_expected_photons = (chem_c0 - chem_expected_c) * chem_qy;

    let bio_t_end = 0.5 * bio_s0 / bio_vmax;
    let bio =
        integrate_bioluminescence(bio_s0, bio_vmax, bio_km, bio_qy, Time::new(bio_t_end), 4000)
            .map_err(lab_err)?;
    let bio_last = bio
        .substrate
        .last()
        .copied()
        .ok_or_else(|| LabError("empty bio evolution".into()))?;
    let bio_photons = bio
        .cumulative_photons
        .last()
        .map(|p| p.1)
        .ok_or_else(|| LabError("empty bio photons".into()))?;
    let target = bio_t_end;
    let f = |s: f64| (bio_s0 - s) / bio_vmax + (bio_km / bio_vmax) * (bio_s0 / s).ln() - target;
    let mut lo = (bio_s0 * 1.0e-14).max(1.0e-300);
    let mut hi = bio_s0;
    if f(lo) < 0.0 {
        lo = 1.0e-300;
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let bio_expected_s = 0.5 * (lo + hi);
    let bio_expected_photons = (bio_s0 - bio_expected_s) * bio_qy;

    let chem_rate_points: Vec<(f64, f64)> = chem
        .concentration
        .iter()
        .step_by(10)
        .map(|&(t, c)| (t.value(), chem_k * c * c * chem_qy))
        .collect();
    let bio_rate_points: Vec<(f64, f64)> = bio
        .substrate
        .iter()
        .step_by(10)
        .map(|&(t, s)| {
            let rate = michaelis_menten_rate(s, bio_vmax, bio_km).unwrap_or(0.0);
            (t.value(), rate * bio_qy)
        })
        .collect();

    // Two luminous areas: blue chemiluminescence and yellow-green bioluminescence.
    let chem_xyz = xyz_of(|nm| gaussian_band_nm(nm, 430.0, 25.0));
    let bio_xyz = xyz_of(|nm| gaussian_band_nm(nm, 550.0, 25.0));
    let chem_bright = chem_photons.max(0.0);
    let bio_bright = bio_photons.max(0.0);
    let (w, h) = (192usize, 144usize);
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let fx = (x as f64 - w as f64 * 0.30) / (w as f64 * 0.22);
            let px = (x as f64 - w as f64 * 0.70) / (w as f64 * 0.22);
            let fy = (y as f64 - h as f64 * 0.5) / (h as f64 * 0.28);
            let cf = (-0.5 * (fx * fx + fy * fy)).exp() * chem_bright;
            let bf = (-0.5 * (px * px + fy * fy)).exp() * bio_bright;
            let mut c = [0.0; 3];
            for k in 0..3 {
                c[k] = chem_xyz[k] * cf + bio_xyz[k] * bf;
            }
            pixels.push(c);
        }
    }
    let image = LabImage::from_xyz(
        "chem_bio_luminescence",
        "化学発光（左、430 nm）と生物発光（右、550 nm）の分光（線形 sRGB、相対輝度、白色基準 0.5）",
        w,
        h,
        &pixels,
        0.5,
    )?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "chemiluminescence_rate",
                "time (s)",
                "photon rate (photons m^-3 s^-1)",
                chem_rate_points,
            ),
            Series::new(
                "bioluminescence_rate",
                "time (s)",
                "photon rate (photons m^-3 s^-1)",
                bio_rate_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "second-order reactant concentration at t",
                &["PH-08-063"],
                (Evidence::Analytic, "c(t) = c0 / (1 + k c0 t)"),
                chem_last.1,
                chem_expected_c,
                1.0e-7,
            ),
            Check::relative(
                "chemiluminescence photons per volume",
                &["PH-08-063"],
                (Evidence::Invariant, "photons = (c0 - c(t)) Phi_CL"),
                chem_photons,
                chem_expected_photons,
                1.0e-4,
            ),
            Check::relative(
                "Michaelis-Menten substrate at t",
                &["PH-08-064"],
                (
                    Evidence::Analytic,
                    "invert t = (S0-S)/Vmax + (Km/Vmax) ln(S0/S) by bisection",
                ),
                bio_last.1,
                bio_expected_s,
                1.0e-6,
            ),
            Check::relative(
                "bioluminescence photons per volume",
                &["PH-08-064"],
                (Evidence::Invariant, "photons = (S0 - S(t)) Phi_BL"),
                bio_photons,
                bio_expected_photons,
                1.0e-4,
            ),
        ],
        warnings: Vec::new(),
        ..LabOutput::default()
    })
}

fn electroluminescence_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let qe_int = p.get_f64("optmat.luminescence.led_internal_qe")?;
    let qe_ext = p.get_f64("optmat.luminescence.led_extraction_efficiency")?;
    let current: ElectricCurrent =
        ElectricCurrent::new(p.si_value("optmat.luminescence.led_current")?);
    let peak = p.get::<Length>("optmat.luminescence.led_peak_wavelength")?;
    let lifetime: Time = p.get("optmat.luminescence.led_carrier_lifetime")?;
    let elementary_charge: ElectricCharge = p.get("const.e")?;
    let area = Area::new(1.0e-6);
    let thickness = Length::new(1.0e-6);
    let volume = active_volume(area, thickness);
    let t_end = Time::new(20.0 * lifetime.value());
    let drive = crate::luminescence::electric::LedDrive {
        current,
        volume,
        lifetime,
        internal_qe: qe_int,
        extraction_efficiency: qe_ext,
        elementary_charge,
    };
    let evolution = integrate_led(&drive, t_end, 2000).map_err(lab_err)?;
    let last = evolution
        .density
        .last()
        .copied()
        .ok_or_else(|| LabError("empty LED evolution".into()))?;
    let tau = lifetime.value();
    let generation = current.value() / (elementary_charge.value() * volume.value());
    let n_analytic = generation * tau * (1.0 - (-t_end.value() / tau).exp());
    let photons = evolution
        .cumulative_photons
        .last()
        .map(|p| p.1)
        .ok_or_else(|| LabError("empty LED photons".into()))?;
    let injected_electrons = current.value() * t_end.value() / elementary_charge.value();
    let stored_electrons = n_analytic * volume.value();
    let expected_photons = qe_int * qe_ext * (injected_electrons - stored_electrons);

    let steady_rate = evolution.photon_rate.last().map(|p| p.1).unwrap_or(0.0);
    let brightness = (steady_rate / 5.0e16).max(0.0);
    let peak_nm = peak.value() * 1.0e9;
    let xyz = xyz_of(|nm| brightness * gaussian_band_nm(nm, peak_nm, 10.0));
    let image = blob_xyz(
        "electroluminescence",
        "LED の発光スペクトル（ガウス線、線形 sRGB、白色基準 0.5）",
        xyz,
        0.5,
        48,
        48,
    )?;
    let rate_series: Vec<(f64, f64)> = evolution
        .photon_rate
        .iter()
        .step_by(20)
        .map(|&(t, r)| (t.value(), r))
        .collect();
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "photon_rate",
            "time (s)",
            "extracted photon rate (photons s^-1)",
            rate_series,
        )],
        checks: vec![
            Check::relative(
                "carrier density at 20 lifetimes",
                &["PH-08-065"],
                (
                    Evidence::Analytic,
                    "n(t) = G tau (1 - exp(-t/tau)), G = I/(e V)",
                ),
                last.1,
                n_analytic,
                1.0e-6,
            ),
            Check::relative(
                "cumulative extracted photons",
                &["PH-08-065"],
                (
                    Evidence::Invariant,
                    "N_phot = eta_int eta_out (I T/e - n(T) V)",
                ),
                photons,
                expected_photons,
                1.0e-5,
            ),
        ],
        warnings: vec!["活性層体積は 1 mm^2 × 1 um の代表値に固定している".into()],
        ..LabOutput::default()
    })
}

fn dye_photochemistry_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let sigma: Area = p.get("optmat.luminescence.bleach_cross_section")?;
    let fluence = p.si_value("optmat.luminescence.bleach_fluence_rate")?;
    let bleach_qy = p.get_f64("optmat.luminescence.bleach_quantum_yield")?;
    let bleach_rate = bleaching_rate(sigma, fluence, bleach_qy).map_err(lab_err)?;
    let bleach_t_end = Time::new(5.0 / bleach_rate.value());
    let bleach = integrate_photobleaching(bleach_rate, bleach_t_end, 2000).map_err(lab_err)?;
    let bleach_last = bleach
        .last()
        .copied()
        .ok_or_else(|| LabError("empty bleach trajectory".into()))?;
    let expected_bleach = (-(bleach_last.0.value()) * bleach_rate.value()).exp();

    let kf_coeff = p.si_value("optmat.luminescence.photochromic_forward_rate")?;
    let intensity = p.si_value("optmat.luminescence.photochromic_intensity")?;
    let prefactor: Frequency = p.get("optmat.luminescence.photochromic_prefactor")?;
    let activation: Energy = p.get("optmat.luminescence.photochromic_activation_energy")?;
    let temperature = read_temperature(p, "optmat.luminescence.photochromic_temperature")?;
    let k_b = p.si_value("const.k_B")?;
    let forward = photochromic_forward_rate(kf_coeff, intensity).map_err(lab_err)?;
    let back = arrhenius_rate(prefactor, activation, temperature, k_b).map_err(lab_err)?;
    let lambda = forward.value() + back.value();
    let t_end_ph = Time::new(5.0 / lambda);
    let ph = integrate_photochromism(0.0, forward, back, t_end_ph, 2000).map_err(lab_err)?;
    let ph_last = ph
        .last()
        .copied()
        .ok_or_else(|| LabError("empty photochromism trajectory".into()))?;
    let x_pss = forward.value() / lambda;
    let expected_ph = x_pss * (1.0 - (-lambda * ph_last.0.value()).exp());

    // Colour image: synthetic dye absorption band at 550 nm under flat white light.
    let white = white_xyz();
    let white_y = white[1].max(1.0e-30);
    let dye_alpha = |nm: f64, x: f64| 2.2 * x * (-0.5 * ((nm - 550.0) / 42.0).powi(2)).exp();
    let bleach_t_max = 300.0_f64;
    let (w, h) = (192usize, 144usize);
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let u = x as f64 / (w as f64 - 1.0);
            let c = if y < h / 2 {
                let t = u * bleach_t_max;
                let residual = (-bleach_rate.value() * t).exp();
                xyz_of(|nm| {
                    if (360.0..=830.0).contains(&nm) {
                        (-dye_alpha(nm, residual)).exp()
                    } else {
                        0.0
                    }
                })
            } else {
                let idx = ((u * (ph.len() - 1) as f64).round() as usize).min(ph.len() - 1);
                let coloured = ph[idx].1;
                xyz_of(|nm| {
                    if (360.0..=830.0).contains(&nm) {
                        (-dye_alpha(nm, coloured)).exp()
                    } else {
                        0.0
                    }
                })
            };
            pixels.push(c);
        }
    }
    let image = LabImage::from_xyz(
        "dye_photochemistry",
        "上段: 光退色する色素の色（照射時間 0→300 s）、下段: フォトクロミズムの着色（0→5/λ）の分光色（線形 sRGB、白色基準=白色板）",
        w,
        h,
        &pixels,
        white_y,
    )?;
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "photobleach_residual",
                "time (s)",
                "residual fraction N/N0 (1)",
                decimated(&bleach, 20),
            ),
            Series::new(
                "photochromic_fraction",
                "time (s)",
                "coloured fraction x (1)",
                decimated(&ph, 20),
            ),
        ],
        checks: vec![
            Check::relative(
                "photobleach residual at 5/k_b",
                &["PH-08-097"],
                (Evidence::Analytic, "N(t)/N0 = exp(-sigma Phi phi_b t)"),
                bleach_last.1,
                expected_bleach,
                1.0e-8,
            ),
            Check::relative(
                "photochromic x(t) at 5/lambda",
                &["PH-08-098"],
                (
                    Evidence::Analytic,
                    "x(t) = x_pss (1 - exp(-lambda t)), x_pss = k_f I/(k_f I + k_b)",
                ),
                ph_last.1,
                expected_ph,
                1.0e-6,
            ),
        ],
        warnings: Vec::new(),
        ..LabOutput::default()
    })
}

fn quantum_dot_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let radius: Length = p.get("optmat.luminescence.qd_radius")?;
    let dispersion = p.get_f64("optmat.luminescence.qd_size_dispersion")?;
    let band_gap: Energy = p.get("optmat.luminescence.qd_bandgap")?;
    let constants = BrusConstants::from_params(p)?;
    let material = QuantumDotMaterial {
        band_gap,
        electron_mass_ratio: 0.13,
        hole_mass_ratio: 0.45,
        dielectric: 10.2,
    };
    let m_e = constants.electron_mass.value();
    let reduced_mass = Mass::new(1.0 / (1.0 / (0.13 * m_e) + 1.0 / (0.45 * m_e)));
    let fd = confined_energy_fd(radius, reduced_mass, constants.hbar, 256).map_err(lab_err)?;
    let analytic =
        confined_energy_analytic(radius, reduced_mass, constants.hbar).map_err(lab_err)?;
    let fd_coarse =
        confined_energy_fd(radius, reduced_mass, constants.hbar, 128).map_err(lab_err)?;
    let err_coarse = (fd_coarse.value() - analytic.value()).abs();
    let err_fine = (fd.value() - analytic.value()).abs();
    let order_ratio = if err_fine > 0.0 {
        err_coarse / err_fine
    } else {
        f64::NAN
    };

    let wavelengths_nm: Vec<f64> = (380..=750).map(|nm| nm as f64).collect();
    let spectrum = qd_emission_spectrum(radius, dispersion, &material, &constants, &wavelengths_nm)
        .map_err(lab_err)?;

    // Image: columns across a size gradient, each with its narrow emission colour.
    let (w, h) = (192usize, 144usize);
    let mut pixels = Vec::with_capacity(w * h);
    let cols: Vec<[f64; 3]> = (0..w)
        .map(|x| {
            let u = x as f64 / (w as f64 - 1.0);
            let local = Length::new(radius.value() * (0.75 + 0.5 * u));
            match qd_peak_wavelength(local, &material, &constants) {
                Ok(peak) => {
                    let peak_nm = peak.value() * 1.0e9;
                    xyz_of(|nm| gaussian_band_nm(nm, peak_nm, 8.0))
                }
                Err(_) => [0.0; 3],
            }
        })
        .collect();
    for y in 0..h {
        let cy = (h as f64 - 1.0) / 2.0;
        let dy = (y as f64 - cy) / (h as f64 * 0.36);
        let falloff = (-0.5 * dy * dy).exp();
        for c in &cols {
            pixels.push(c.map(|v| v * falloff));
        }
    }
    let image = LabImage::from_xyz(
        "quantum_dots",
        "粒径を左から右へ変えた量子ドットの発光色（線形 sRGB、白色基準 0.5）",
        w,
        h,
        &pixels,
        0.5,
    )?;
    let series_points: Vec<(f64, f64)> = wavelengths_nm
        .iter()
        .copied()
        .zip(spectrum.iter().copied())
        .collect();
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "emission_spectrum",
            "wavelength (nm)",
            "normalised emission density (nm^-1)",
            series_points,
        )],
        checks: vec![
            Check::relative(
                "finite-difference confinement energy (J)",
                &["PH-08-102"],
                (
                    Evidence::Analytic,
                    "N=256 tridiagonal -d^2/dr^2 on (0,R) vs exact hbar^2 pi^2/(2 mu R^2)",
                ),
                fd.value(),
                analytic.value(),
                1.0e-4,
            ),
            Check::absolute(
                "finite-difference error ratio N=128 / N=256",
                &["PH-08-102"],
                (
                    Evidence::Convergence,
                    "second-order scheme: error ratio approaches 4",
                ),
                order_ratio,
                4.0,
                0.15,
            ),
        ],
        warnings: vec![
            "CdSe の有効質量・比誘電率は代表値（未照合）で、定数として固定している".into(),
            "Brus 式は球形・等方・有効質量近似の範囲（半径 10 nm 以下）".into(),
        ],
        ..LabOutput::default()
    })
}

fn scintillation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-109"];
    let cn2_scale = p.get_f64("optmat.luminescence.turbulence_cn2_scale")?;
    let path: Length = p.get("optmat.luminescence.turbulence_path_length")?;
    let wavelength: Length = p.get("optmat.luminescence.turbulence_wavelength")?;
    let aperture: Length = p.get("optmat.luminescence.turbulence_aperture")?;
    let cn2 = REFERENCE_CN2 * cn2_scale;
    let r0 =
        (0.423 * (2.0 * std::f64::consts::PI / wavelength.value()).powi(2) * cn2 * path.value())
            .powf(-0.6);

    let n = 128usize;
    let width = Length::new(50.0 * r0);
    let lags = [1usize, 2, 3, 4, 6, 8, 12, 16, 24];
    let mut sum_d = vec![0.0; lags.len()];
    let realizations = 32usize;
    let mut first_screen: Option<Vec<f64>> = None;
    for stream in 0..realizations {
        let screen =
            generate_phase_screen(n, width, wavelength, cn2, path, 0x0005_C1A7, stream as u32)
                .map_err(lab_err)?;
        if first_screen.is_none() {
            first_screen = Some(screen.clone());
        }
        let points = structure_function(&screen, width, &lags).map_err(lab_err)?;
        for (acc, point) in sum_d.iter_mut().zip(points) {
            *acc += point.1;
        }
    }
    let structure_points: Vec<(Length, f64)> = lags
        .iter()
        .enumerate()
        .map(|(i, &lag)| {
            let r = Length::new(lag as f64 * width.value() / n as f64);
            (r, sum_d[i] / realizations as f64)
        })
        .collect();
    let slope = fit_structure_slope(&structure_points).map_err(lab_err)?;
    let r0_est = {
        let n = structure_points.len() as f64;
        let mean_residual = structure_points
            .iter()
            .map(|(r, d)| d.ln() - (5.0 / 3.0) * r.value().ln())
            .sum::<f64>()
            / n;
        ((6.88_f64.ln() - mean_residual) * 0.6).exp()
    };

    let screen = first_screen.ok_or_else(|| LabError("no phase screen".into()))?;
    let field: Vec<Complex64> = screen
        .iter()
        .map(|&phase| Complex64::from_polar(1.0, phase))
        .collect();
    let propagated = fresnel_propagate_1d(&field, width, wavelength, path).map_err(lab_err)?;
    let intensity: Vec<f64> = propagated.iter().map(|c| c.norm_sqr()).collect();
    let mean_intensity = intensity.iter().sum::<f64>() / intensity.len() as f64;
    let averaged = aperture_average(&intensity, width, aperture).map_err(lab_err)?;

    let file_slice = |values: &[f64]| -> Vec<f64> {
        let (w, h) = (64usize, 64usize);
        let mut out = Vec::with_capacity(w * h);
        let min = values.iter().copied().fold(f64::INFINITY, f64::min);
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = (max - min).max(1.0e-30);
        for _ in 0..h {
            for x in 0..w {
                let idx = x * values.len() / w;
                out.push((values[idx] - min) / span);
            }
        }
        out
    };
    let phase_image = LabImage::false_color(
        "phase_screen",
        "大気位相スクリーン φ(x) (rad)、偽色 最小→最大",
        64,
        64,
        &file_slice(&screen),
        (0.0, 1.0),
    )?;
    let intensity_image = LabImage::false_color(
        "intensity_pattern",
        "フレネル伝搬後の強度 |E|^2（平均 1 に規格化、任意単位）、偽色 最小→最大",
        64,
        64,
        &file_slice(&intensity),
        (0.0, 1.0),
    )?;
    let r0_expected =
        (0.423 * (2.0 * std::f64::consts::PI / wavelength.value()).powi(2) * cn2 * path.value())
            .powf(-0.6);
    let dx = width.value() / n as f64;
    let intensity_series: Vec<(f64, f64)> = averaged
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as f64 * dx, v))
        .collect();
    Ok(LabOutput {
        images: vec![phase_image, intensity_image],
        series: vec![
            Series::new(
                "structure_function",
                "separation r (m)",
                "D_phi(r) (rad^2)",
                structure_points
                    .iter()
                    .map(|(r, d)| (r.value(), *d))
                    .collect(),
            ),
            Series::new(
                "aperture_averaged_intensity",
                "position x (m)",
                "aperture-averaged intensity (1)",
                intensity_series,
            ),
        ],
        checks: vec![
            Check::absolute(
                "structure-function power-law slope",
                TERMS,
                (
                    Evidence::Analytic,
                    "Kolmogorov D_phi(r) proportional to r^(5/3)",
                ),
                slope,
                5.0 / 3.0,
                0.033,
            ),
            Check::relative(
                "r0 from screen structure function (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "r0 = r (6.88 / D_phi(r))^(3/5) vs Fried formula",
                ),
                r0_est,
                r0_expected,
                0.05,
            ),
            Check::absolute(
                "mean Fresnel-propagated intensity",
                TERMS,
                (
                    Evidence::Invariant,
                    "unitary Fresnel propagation conserves mean |E|^2 = 1",
                ),
                mean_intensity,
                1.0,
                1.0e-6,
            ),
        ],
        warnings: vec![
            "1次元の位相スクリーン（2次元の等方 Kolmogorov 場の断面）".into(),
            "大気は一様な薄層として扱い、C_n^2 の高度分布・外部スケールは含まない".into(),
        ],
        ..LabOutput::default()
    })
}

fn brightener_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-117"];
    let absorbance = p.get_f64("optmat.luminescence.brightener_absorbance_peak")?;
    let qy = p.get_f64("optmat.luminescence.brightener_quantum_yield")?;
    let emission_peak: Length = p.get("optmat.luminescence.brightener_emission_peak")?;
    let optics = BrightenerOptics::new(absorbance, qy, emission_peak).map_err(lab_err)?;
    let planck = PlanckConstants::from_params(p)?;
    let raw_day = |nm: f64| {
        spectral_radiance(&planck, Length::new(nm * 1.0e-9), Temperature::new(5772.0)).value()
            * 1.0e-9
    };
    let raw_inc = |nm: f64| {
        spectral_radiance(&planck, Length::new(nm * 1.0e-9), Temperature::new(2700.0)).value()
            * 1.0e-9
    };
    let visible_integral = |f: &dyn Fn(f64) -> f64| -> f64 {
        let n = 860usize;
        let a = 400.0;
        let b = 830.0;
        let h = (b - a) / n as f64;
        let mut sum = f(a) + f(b);
        for i in 1..n {
            sum += if i % 2 == 1 { 4.0 } else { 2.0 } * f(a + i as f64 * h);
        }
        sum * h / 3.0
    };
    let day_norm = visible_integral(&raw_day);
    let inc_norm = visible_integral(&raw_inc);
    let day = |nm: f64| raw_day(nm) / day_norm;
    let inc = |nm: f64| raw_inc(nm) / inc_norm;
    let paper = |nm: f64| 0.85 - 0.10 * (-0.5 * ((nm - 430.0) / 45.0).powi(2)).exp();
    let absorbed_day = optics.absorbed_power(day);
    let absorbed_inc = optics.absorbed_power(inc);
    let outgoing_day =
        |nm: f64| paper(nm) * day(nm) + optics.emitted_power_density(nm, absorbed_day);
    let outgoing_inc =
        |nm: f64| paper(nm) * inc(nm) + optics.emitted_power_density(nm, absorbed_inc);
    let xyz_day = xyz_of(outgoing_day);
    let xyz_inc = xyz_of(outgoing_inc);
    let white_y = xyz_of(|nm| {
        if (400.0..=830.0).contains(&nm) {
            day(nm)
        } else {
            0.0
        }
    })[1]
        .max(1.0e-30);
    let (w, h) = (192usize, 144usize);
    let background = [0.02, 0.02, 0.02];
    let mut pixels = vec![background; w * h];
    for y in 10..38 {
        for x in 8..30 {
            pixels[y * w + x] = xyz_day;
        }
        for x in 34..56 {
            pixels[y * w + x] = xyz_inc;
        }
    }
    let image = LabImage::from_xyz(
        "brightener",
        "蛍光増白剤を含む紙（左: 昼光 5772 K、右: 白熱電球 2700 K、同じ可視光束に規格化、線形 sRGB）",
        w,
        h,
        &pixels,
        white_y,
    )?;

    // Independent trapezoid integral of the model absorption fraction for the energy check.
    let absorbed_independent = {
        let n = 1901usize;
        let a = 300.0_f64;
        let b = 395.0_f64;
        let h = (b - a) / n as f64;
        let mut sum = 0.0;
        for i in 0..=n {
            let nm = a + i as f64 * h;
            let wgt = if i == 0 || i == n { 0.5 } else { 1.0 };
            sum += wgt * day(nm) * optics.absorption_fraction(nm);
        }
        sum * h
    };
    let emitted_integral = {
        let n = 1600usize;
        let a = 400.0_f64;
        let b = 600.0_f64;
        let h = (b - a) / n as f64;
        let mut sum = 0.0;
        for i in 0..=n {
            let nm = a + i as f64 * h;
            let wgt = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += wgt * optics.emitted_power_density(nm, absorbed_day);
        }
        sum * h / 3.0
    };
    let expected_emitted = absorbed_independent * qy;
    let mut min_emitting = f64::INFINITY;
    let mut max_absorbing = f64::NEG_INFINITY;
    let mut nm = 300.0_f64;
    while nm <= 600.0 {
        if optics.emission_density_nm(nm) > 0.0 {
            min_emitting = min_emitting.min(nm);
        }
        if optics.absorption_fraction(nm) > 1.0e-12 {
            max_absorbing = max_absorbing.max(nm);
        }
        nm += 0.5;
    }
    let stokes_margin = min_emitting - max_absorbing;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "outgoing_daylight",
                "wavelength (nm)",
                "outgoing spectral irradiance (relative W m^-2 nm^-1)",
                spectrum_on_grid(outgoing_day, 360.0, 830.0, 2.0),
            ),
            Series::new(
                "brightener_emission",
                "wavelength (nm)",
                "emitted power density (W m^-2 nm^-1)",
                spectrum_on_grid(
                    |nm| optics.emitted_power_density(nm, absorbed_day),
                    400.0,
                    600.0,
                    1.0,
                ),
            ),
        ],
        checks: vec![
            Check::relative(
                "emitted power / absorbed power (W m^-2)",
                TERMS,
                (
                    Evidence::Invariant,
                    "integral g(lambda) dlambda = 1, emitted power = Phi * absorbed power",
                ),
                emitted_integral,
                expected_emitted,
                1.0e-4,
            ),
            Check::absolute(
                "Stokes support margin min(emitted) - max(absorbed) (nm)",
                TERMS,
                (
                    Evidence::Invariant,
                    "absorption support ends at 395 nm, emission support starts at 400 nm",
                ),
                stokes_margin,
                5.0,
                0.6,
            ),
        ],
        warnings: vec![
            "蛍光増白剤の分光は境界 300–395 nm（吸収）と 400–600 nm（放射）の固定形状".into(),
        ],
        ..LabOutput::default()
    })
}

/// Helper to read a temperature parameter as a typed quantity.
fn read_temperature(p: &ParamSet, id: &str) -> Result<Temperature, LabError> {
    Ok(p.get::<Temperature>(id)?)
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "optmat.emission",
            title: "発光と自然放出：励起状態の減衰と双極子放射",
            terms: &["PH-08-057", "PH-08-095"],
            params: &[
                "optmat.luminescence.emitter_quantum_yield",
                "optmat.luminescence.emitter_lifetime",
            ],
            run: emission_lab,
        },
        Lab {
            id: "optmat.incandescence",
            title: "白熱：グレー体フィラメントの熱放射",
            terms: &["PH-08-060"],
            params: &[
                "optmat.luminescence.filament_temperature",
                "optmat.luminescence.tungsten_emissivity",
            ],
            run: incandescence_lab,
        },
        Lab {
            id: "optmat.fluorescence_phosphorescence",
            title: "蛍光と燐光：吸収後の再放射と寿命",
            terms: &["PH-08-061", "PH-08-062"],
            params: &[
                "optmat.luminescence.fluorescence_quantum_yield",
                "optmat.luminescence.fluorescence_lifetime",
                "optmat.luminescence.phosphorescence_isc_yield",
                "optmat.luminescence.phosphorescence_triplet_yield",
                "optmat.luminescence.phosphorescence_lifetime",
            ],
            run: fluorescence_phosphorescence_lab,
        },
        Lab {
            id: "optmat.chem_bio_luminescence",
            title: "化学発光と生物発光：反応速度と光子生成",
            terms: &["PH-08-063", "PH-08-064"],
            params: &[
                "optmat.luminescence.chem_rate_constant",
                "optmat.luminescence.chem_initial_concentration",
                "optmat.luminescence.chem_quantum_yield",
                "optmat.luminescence.bio_vmax",
                "optmat.luminescence.bio_km",
                "optmat.luminescence.bio_quantum_yield",
                "optmat.luminescence.bio_initial_substrate",
            ],
            run: chem_bio_lab,
        },
        Lab {
            id: "optmat.electroluminescence",
            title: "電界発光：キャリア注入と取り出し光子",
            terms: &["PH-08-065"],
            params: &[
                "optmat.luminescence.led_internal_qe",
                "optmat.luminescence.led_extraction_efficiency",
                "optmat.luminescence.led_current",
                "optmat.luminescence.led_peak_wavelength",
                "optmat.luminescence.led_carrier_lifetime",
            ],
            run: electroluminescence_lab,
        },
        Lab {
            id: "optmat.dye_photochemistry",
            title: "光退色とフォトクロミズム：色素状態の時間発展",
            terms: &["PH-08-097", "PH-08-098"],
            params: &[
                "optmat.luminescence.bleach_cross_section",
                "optmat.luminescence.bleach_fluence_rate",
                "optmat.luminescence.bleach_quantum_yield",
                "optmat.luminescence.photochromic_forward_rate",
                "optmat.luminescence.photochromic_prefactor",
                "optmat.luminescence.photochromic_activation_energy",
                "optmat.luminescence.photochromic_intensity",
                "optmat.luminescence.photochromic_temperature",
            ],
            run: dye_photochemistry_lab,
        },
        Lab {
            id: "optmat.quantum_dot",
            title: "量子ドット発光：粒径による閉じ込めと発光色",
            terms: &["PH-08-102"],
            params: &[
                "optmat.luminescence.qd_radius",
                "optmat.luminescence.qd_size_dispersion",
                "optmat.luminescence.qd_bandgap",
            ],
            run: quantum_dot_lab,
        },
        Lab {
            id: "optmat.scintillation",
            title: "シンチレーション：乱流位相スクリーンとフレネル伝搬",
            terms: &["PH-08-109"],
            params: &[
                "optmat.luminescence.turbulence_cn2_scale",
                "optmat.luminescence.turbulence_path_length",
                "optmat.luminescence.turbulence_wavelength",
                "optmat.luminescence.turbulence_aperture",
            ],
            run: scintillation_lab,
        },
        Lab {
            id: "optmat.brightener",
            title: "蛍光増白：紫外線の吸収と青い再放射",
            terms: &["PH-08-117"],
            params: &[
                "optmat.luminescence.brightener_absorbance_peak",
                "optmat.luminescence.brightener_quantum_yield",
                "optmat.luminescence.brightener_emission_peak",
            ],
            run: brightener_lab,
        },
    ]
}
