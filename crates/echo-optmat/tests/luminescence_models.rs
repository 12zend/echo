//! Tests for the luminescence models of T-0354.
//!
//! Expected values are independent of the model code: analytic solutions, conservation laws,
//! numerical quadrature and grid refinement.

use std::f64::consts::PI;
use std::path::PathBuf;

use echo_core::math::complex::Complex64;
use echo_core::units::{
    Area, ElectricCharge, ElectricCurrent, Energy, Frequency, Length, Mass, Temperature, Time,
    Volume,
};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use echo_optmat::luminescence::chem::{
    integrate_bioluminescence, integrate_chemiluminescence, michaelis_menten_rate,
};
use echo_optmat::luminescence::electric::{LedDrive, active_volume, integrate_led};
use echo_optmat::luminescence::emission::{
    EmitterRates, dipole_pattern, einstein_a_from_b, emitted_photons, gaussian_band_nm,
    integrate_excited_population, photon_energy, quantum_yield, voigt_profile,
};
use echo_optmat::luminescence::incandescence::{
    WIEN_B, band_fraction, graybody_spectral_radiance, integrated_radiance, peak_wavelength,
};
use echo_optmat::luminescence::photochem::{
    BrightenerOptics, arrhenius_rate, bleaching_rate, integrate_photobleaching,
    integrate_photochromism, photochromic_forward_rate, photochromic_steady_state,
    two_state_absorption,
};
use echo_optmat::luminescence::quantum_dot::{
    BrusConstants, QuantumDotMaterial, brus_energy, confined_energy_analytic, confined_energy_fd,
    emission_spectrum, peak_wavelength as qd_peak_wavelength,
};
use echo_optmat::luminescence::scintillation::{
    aperture_average, fit_structure_slope, fresnel_propagate_1d, fried_parameter,
    generate_phase_screen, phase_structure_theory, rytov_scintillation_index, structure_function,
};
use echo_params::{Overrides, ParamSet, Registry};

fn params() -> ParamSet {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../params");
    let registry = Registry::load_dir(&root).expect("params/ loads");
    registry
        .with_overrides(&Overrides::new())
        .expect("default params")
}

fn planck(p: &ParamSet) -> PlanckConstants {
    PlanckConstants::from_params(p).expect("constants")
}

#[test]
fn excited_state_decay_matches_analytic_and_conserves_photons() {
    let rates = EmitterRates::from_lifetime_yield(Time::new(3.0e-9), 0.7).unwrap();
    let n0 = 2.5;
    let trajectory =
        integrate_excited_population(n0, &rates, Time::new(10.0 * 3.0e-9), 4000).unwrap();
    let total = rates.total().value();
    for &(t, n) in trajectory.iter().step_by(200) {
        let expected = n0 * (-total * t.value()).exp();
        assert!((n - expected).abs() <= 1.0e-8 * expected.abs());
    }
    let photons = emitted_photons(&trajectory, rates.radiative);
    let expected_phi = quantum_yield(rates.radiative, rates.nonradiative).unwrap();
    let t_end = trajectory.last().unwrap().0.value();
    let expected_photons = n0 * expected_phi * (1.0 - (-total * t_end).exp());
    assert!((photons - expected_photons).abs() <= 1.0e-4 * expected_photons);
}

#[test]
fn dipole_pattern_integral_is_8pi_over_3() {
    let n = 20_000;
    let h = PI / n as f64;
    let mut sum = dipole_pattern(0.0) * 0.0_f64.sin() + dipole_pattern(PI) * PI.sin();
    for i in 1..n {
        let theta = i as f64 * h;
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * dipole_pattern(theta) * theta.sin();
    }
    let integral = 2.0 * PI * sum * h / 3.0;
    assert!((integral - 8.0 * PI / 3.0).abs() <= 1.0e-9);
}

#[test]
fn voigt_and_gaussian_lines_are_normalised() {
    let mut sum = voigt_profile(-50.0, 1.2, 0.2) + voigt_profile(50.0, 1.2, 0.2);
    let h = 0.02;
    let n = 5000;
    for i in 1..n {
        let x = -50.0 + i as f64 * h;
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * voigt_profile(x, 1.2, 0.2);
    }
    let integral = sum * h / 3.0;
    assert!((integral - 1.0).abs() < 4.0e-3, "voigt integral {integral}");
    assert!((voigt_profile(0.3, 1.2, 0.2) - voigt_profile(-0.3, 1.2, 0.2)).abs() < 1.0e-12);

    let n = 1000;
    let h = 16.0 / n as f64;
    let mut sum = gaussian_band_nm(-8.0, 0.0, 1.0) + gaussian_band_nm(8.0, 0.0, 1.0);
    for i in 1..n {
        let x = -8.0 + i as f64 * h;
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * gaussian_band_nm(x, 0.0, 1.0);
    }
    let g = sum * h / 3.0;
    assert!((g - 1.0).abs() < 1.0e-6, "gaussian integral {g}");
}

#[test]
fn einstein_relation_has_cubic_frequency_scaling() {
    let p = params();
    let constants = planck(&p);
    let nu = Frequency::new(5.0e14);
    let a1 = einstein_a_from_b(nu, 1.0e20, &constants).value();
    let a2 = einstein_a_from_b(Frequency::new(1.0e15), 1.0e20, &constants).value();
    assert!((a2 / a1 - 8.0).abs() < 1.0e-12);
    let expected =
        8.0 * PI * constants.h.value() * 1.0e15_f64.powi(3) / constants.c.value().powi(3) * 1.0e20;
    assert!((a2 - expected).abs() <= 1.0e-12 * expected);
    assert!((photon_energy(nu, &constants).value() - constants.h.value() * 5.0e14).abs() < 1.0e-40);
}

#[test]
fn graybody_matches_stefan_boltzmann_and_wien() {
    let p = params();
    let constants = planck(&p);
    let sigma = p.si_value("const.sigma_SB").unwrap();
    for &temperature in &[1800.0, 2700.0, 3300.0] {
        let t = Temperature::new(temperature);
        let eps = 0.45;
        let integrated = integrated_radiance(&constants, t, eps, 4000)
            .unwrap()
            .value();
        let expected = eps * sigma * temperature.powi(4) / PI;
        let rel = (integrated - expected).abs() / expected;
        assert!(rel < 1.0e-5, "T={temperature}: rel={rel}");
        let peak = peak_wavelength(&constants, t).unwrap().value();
        let wien = WIEN_B / temperature;
        assert!((peak - wien).abs() / wien < 1.0e-5);
    }
    let t = Temperature::new(2700.0);
    let a = graybody_spectral_radiance(&constants, Length::new(550.0e-9), t, 0.3)
        .unwrap()
        .value();
    let b = graybody_spectral_radiance(&constants, Length::new(550.0e-9), t, 0.6)
        .unwrap()
        .value();
    assert!((b - 2.0 * a).abs() <= 1.0e-12 * b.abs());
    let black = spectral_radiance(&constants, Length::new(550.0e-9), t).value();
    assert!((a - 0.3 * black).abs() <= 1.0e-12 * a.abs());
    let visible = band_fraction(
        &constants,
        Temperature::new(2700.0),
        0.45,
        Length::new(380.0e-9),
        Length::new(780.0e-9),
        2000,
    )
    .unwrap();
    assert!((0.02..0.2).contains(&visible), "visible fraction {visible}");
}

#[test]
fn chemiluminescence_second_order_analytic_and_photons() {
    let c0 = 10.0;
    let k = 0.01;
    let yield_ = 0.05;
    let t_end = Time::new(200.0);
    let ev = integrate_chemiluminescence(c0, k, yield_, t_end, 4000).unwrap();
    let c_last = ev.concentration.last().unwrap().1;
    let expected = c0 / (1.0 + k * c0 * t_end.value());
    assert!((c_last - expected).abs() <= 1.0e-7 * expected);
    let photons = ev.cumulative_photons.last().unwrap().1;
    let expected_photons = (c0 - expected) * yield_;
    assert!((photons - expected_photons).abs() <= 1.0e-4 * expected_photons);
}

#[test]
fn bioluminescence_matches_integrated_michaelis_menten() {
    let s0 = 5.0;
    let vmax = 1.0e-5;
    let km = 0.5;
    let yield_ = 0.4;
    let t_end = Time::new(0.5 * s0 / vmax);
    let ev = integrate_bioluminescence(s0, vmax, km, yield_, t_end, 4000).unwrap();
    let s_last = ev.substrate.last().unwrap().1;
    let f = |s: f64| (s0 - s) / vmax + (km / vmax) * (s0 / s).ln() - t_end.value();
    let mut lo = 1.0e-300;
    let mut hi = s0;
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let expected = 0.5 * (lo + hi);
    assert!((s_last - expected).abs() <= 1.0e-6 * expected);
    assert!((michaelis_menten_rate(km, vmax, km).unwrap() - 0.5 * vmax).abs() < 1.0e-18);
    let photons = ev.cumulative_photons.last().unwrap().1;
    let expected_photons = (s0 - expected) * yield_;
    assert!((photons - expected_photons).abs() <= 1.0e-4 * expected_photons);
}

#[test]
fn electroluminescence_conserves_charge_and_reaches_steady_state() {
    let p = params();
    let e: ElectricCharge = p.get("const.e").unwrap();
    let current = ElectricCurrent::new(0.02);
    let volume = active_volume(Area::new(1.0e-6), Length::new(1.0e-6));
    let lifetime = Time::new(2.0e-9);
    let drive = LedDrive {
        current,
        volume,
        lifetime,
        internal_qe: 0.8,
        extraction_efficiency: 0.5,
        elementary_charge: e,
    };
    let t_end = Time::new(20.0 * lifetime.value());
    let ev = integrate_led(&drive, t_end, 2000).unwrap();
    let generation = current.value() / (e.value() * volume.value());
    let tau = lifetime.value();
    let n_expected = generation * tau * (1.0 - (-t_end.value() / tau).exp());
    let n_last = ev.density.last().unwrap().1;
    assert!((n_last - n_expected).abs() <= 1.0e-7 * n_expected);
    let photons = ev.cumulative_photons.last().unwrap().1;
    let injected = current.value() * t_end.value() / e.value();
    let expected_photons = 0.8 * 0.5 * (injected - n_expected * volume.value());
    assert!((photons - expected_photons).abs() <= 1.0e-5 * expected_photons);
    let steady = 0.8 * 0.5 * current.value() / e.value();
    let final_rate = ev.photon_rate.last().unwrap().1;
    assert!((final_rate - steady).abs() <= 1.0e-6 * steady);
}

#[test]
fn photobleaching_and_photochromism_match_analytic_solutions() {
    let rate = bleaching_rate(Area::new(1.0e-20), 1.0e22, 1.0e-4).unwrap();
    assert!((rate.value() - 0.01).abs() < 1.0e-15);
    let t_end = Time::new(5.0 / rate.value());
    let bleach = integrate_photobleaching(rate, t_end, 2000).unwrap();
    for &(t, n) in bleach.iter().step_by(100) {
        let expected = (-rate.value() * t.value()).exp();
        assert!((n - expected).abs() <= 1.0e-8 * expected);
    }

    let forward = photochromic_forward_rate(1.0e-3, 10.0).unwrap();
    let back = arrhenius_rate(
        Frequency::new(1.0e13),
        Energy::new(1.441_958_970_6e-19),
        Temperature::new(298.15),
        p_kb(),
    )
    .unwrap();
    let lambda = forward.value() + back.value();
    let x_pss = photochromic_steady_state(forward, back).unwrap();
    let t_end = Time::new(20.0 / lambda);
    let traj = integrate_photochromism(0.0, forward, back, t_end, 4000).unwrap();
    for &(t, x) in traj.iter().step_by(200) {
        let expected = x_pss * (1.0 - (-lambda * t.value()).exp());
        assert!((x - expected).abs() <= 1.0e-7 * expected.max(1.0e-12));
    }
    let last = traj.last().unwrap().1;
    assert!((last - x_pss).abs() <= 1.0e-6);
    assert!((two_state_absorption(2.0, 0.0, 3.0, 5.0) - 6.0).abs() < 1.0e-15);
    assert!((two_state_absorption(2.0, 1.0, 3.0, 5.0) - 10.0).abs() < 1.0e-15);
    assert!((two_state_absorption(2.0, 0.25, 3.0, 5.0) - 7.0).abs() < 1.0e-15);
}

fn p_kb() -> f64 {
    params().si_value("const.k_B").unwrap()
}

#[test]
fn brightener_conserves_power_and_has_stokes_support_gap() {
    let optics = BrightenerOptics::new(0.5, 0.85, Length::new(440.0e-9)).unwrap();
    let flat = |nm: f64| {
        if (300.0..=395.0).contains(&nm) {
            1.0
        } else {
            0.0
        }
    };
    let absorbed = optics.absorbed_power(flat);
    // Independent finer trapezoid quadrature.
    let n = 7600;
    let h = 95.0 / n as f64;
    let mut sum = 0.0;
    for i in 0..=n {
        let nm = 300.0 + i as f64 * h;
        let w = if i == 0 || i == n { 0.5 } else { 1.0 };
        sum += w * optics.absorption_fraction(nm);
    }
    let absorbed_independent = sum * h;
    assert!((absorbed - absorbed_independent).abs() <= 1.0e-6 * absorbed_independent);

    let n = 2000;
    let h = 200.0 / n as f64;
    let mut sum = 0.0;
    for i in 0..=n {
        let nm = 400.0 + i as f64 * h;
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * optics.emitted_power_density(nm, absorbed);
    }
    let emitted = sum * h / 3.0;
    let expected = 0.85 * absorbed_independent;
    assert!(
        (emitted - expected).abs() <= 1.0e-7 * expected,
        "emitted {emitted} expected {expected}"
    );
    assert_eq!(optics.absorption_fraction(399.0), 0.0);
    assert_eq!(optics.emission_density_nm(399.9), 0.0);
    assert!(optics.absorption_fraction(350.0) > 0.0);
    assert!(optics.emission_density_nm(440.0) > 0.0);
}

#[test]
fn quantum_dot_finite_difference_converges_second_order() {
    let p = params();
    let constants = BrusConstants::from_params(&p).unwrap();
    let radius = Length::new(3.0e-9);
    let m_e = constants.electron_mass.value();
    let reduced = Mass::new(1.0 / (1.0 / (0.13 * m_e) + 1.0 / (0.45 * m_e)));
    let exact = confined_energy_analytic(radius, reduced, constants.hbar)
        .unwrap()
        .value();
    let e128 = confined_energy_fd(radius, reduced, constants.hbar, 128)
        .unwrap()
        .value();
    let e256 = confined_energy_fd(radius, reduced, constants.hbar, 256)
        .unwrap()
        .value();
    let err128 = (e128 - exact).abs();
    let err256 = (e256 - exact).abs();
    assert!(err256 < 2.0e-5 * exact, "relative error {}", err256 / exact);
    let ratio = err128 / err256;
    assert!((ratio - 4.0).abs() < 0.05, "order ratio {ratio}");

    let material = QuantumDotMaterial {
        band_gap: Energy::new(1.74 * p.si_value("const.e").unwrap()),
        electron_mass_ratio: 0.13,
        hole_mass_ratio: 0.45,
        dielectric: 10.2,
    };
    let e1 = brus_energy(Length::new(3.0e-9), &material, &constants)
        .unwrap()
        .value();
    let e2 = brus_energy(Length::new(4.0e-9), &material, &constants)
        .unwrap()
        .value();
    assert!(e1 > material.band_gap.value());
    assert!(e2 > material.band_gap.value());
    assert!(e1 > e2);
    let peak = qd_peak_wavelength(Length::new(3.0e-9), &material, &constants)
        .unwrap()
        .value();
    let expected_peak = 2.0 * PI * constants.hbar.value() * constants.c.value() / e1;
    assert!((peak - expected_peak).abs() <= 1.0e-12 * peak);

    let grid: Vec<f64> = (380..=750).map(|nm| nm as f64).collect();
    let narrow =
        emission_spectrum(Length::new(3.0e-9), 0.02, &material, &constants, &grid).unwrap();
    let broad = emission_spectrum(Length::new(3.0e-9), 0.12, &material, &constants, &grid).unwrap();
    let sum = |s: &[f64]| s.iter().sum::<f64>();
    assert!((sum(&narrow) - 1.0).abs() < 2.0e-2, "sum {}", sum(&narrow));
    assert!(narrow.iter().cloned().fold(0.0, f64::max) > broad.iter().cloned().fold(0.0, f64::max));
    let large = emission_spectrum(Length::new(4.0e-9), 0.02, &material, &constants, &grid).unwrap();
    let argmax = |s: &[f64]| {
        s.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0
    };
    assert!(grid[argmax(&large)] > grid[argmax(&narrow)]);
}

#[test]
fn scintillation_phase_screen_and_fresnel_rules() {
    let wavelength = Length::new(550.0e-9);
    let cn2 = 4.0e-17;
    let path = Length::new(20_000.0);
    let r0 = fried_parameter(wavelength, cn2, path).unwrap().value();
    let k = 2.0 * PI / wavelength.value();
    let expected_r0 = (0.423 * k * k * cn2 * path.value()).powf(-0.6);
    assert!((r0 - expected_r0).abs() <= 1.0e-12 * r0);
    let sigma_1 = rytov_scintillation_index(wavelength, cn2, path).unwrap();
    let sigma_2 = rytov_scintillation_index(Length::new(650.0e-9), cn2, path).unwrap();
    let expected_ratio = (550.0_f64 / 650.0).powf(7.0 / 6.0);
    assert!((sigma_2 / sigma_1 - expected_ratio).abs() < 1.0e-12);
    let d_theory = phase_structure_theory(Length::new(r0), wavelength, cn2, path).unwrap();
    assert!((d_theory - 2.91 / 0.423).abs() < 1.0e-12);

    let n = 128;
    let width = Length::new(50.0 * r0);
    let lags = [1usize, 2, 3, 4, 6, 8, 12, 16, 24];
    let mut sum_d = vec![0.0; lags.len()];
    let realizations = 32u32;
    for stream in 0..realizations {
        let screen =
            generate_phase_screen(n, width, wavelength, cn2, path, 0x0005_C1A7, stream).unwrap();
        let same =
            generate_phase_screen(n, width, wavelength, cn2, path, 0x0005_C1A7, stream).unwrap();
        assert_eq!(screen, same, "phase screen must be deterministic");
        let points = structure_function(&screen, width, &lags).unwrap();
        for (acc, point) in sum_d.iter_mut().zip(points) {
            *acc += point.1;
        }
    }
    let points: Vec<(Length, f64)> = lags
        .iter()
        .enumerate()
        .map(|(i, &lag)| {
            (
                Length::new(lag as f64 * width.value() / n as f64),
                sum_d[i] / realizations as f64,
            )
        })
        .collect();
    let slope = fit_structure_slope(&points).unwrap();
    assert!((slope - 5.0 / 3.0).abs() < 0.033, "slope {slope}");
    let mean_residual = points
        .iter()
        .map(|(r, d)| d.ln() - (5.0 / 3.0) * r.value().ln())
        .sum::<f64>()
        / points.len() as f64;
    let r0_screen = ((6.88_f64.ln() - mean_residual) * 0.6).exp();
    assert!(
        (r0_screen - expected_r0).abs() / expected_r0 < 0.05,
        "r0_screen {r0_screen} expected {expected_r0}"
    );

    let screen = generate_phase_screen(n, width, wavelength, cn2, path, 0x0005_C1A7, 0).unwrap();
    let field: Vec<Complex64> = screen
        .iter()
        .map(|&p| Complex64::from_polar(1.0, p))
        .collect();
    let propagated = fresnel_propagate_1d(&field, width, wavelength, path).unwrap();
    let mean_intensity =
        propagated.iter().map(|c| c.norm_sqr()).sum::<f64>() / propagated.len() as f64;
    assert!((mean_intensity - 1.0).abs() < 1.0e-10);
    let intensity: Vec<f64> = propagated.iter().map(|c| c.norm_sqr()).collect();
    let averaged = aperture_average(&intensity, width, Length::new(0.1)).unwrap();
    let mean_avg = averaged.iter().sum::<f64>() / averaged.len() as f64;
    assert!((mean_avg - mean_intensity).abs() < 1.0e-12);
    let ones = vec![1.0; n];
    let flat = aperture_average(&ones, width, Length::new(0.1)).unwrap();
    assert!(flat.iter().all(|v| (v - 1.0).abs() < 1.0e-14));
}

#[test]
fn active_volume_and_errors_are_checked() {
    let v: Volume = active_volume(Area::new(1.0e-6), Length::new(1.0e-6));
    assert!((v.value() - 1.0e-12).abs() < 1.0e-24);
    assert!(EmitterRates::from_lifetime_yield(Time::new(0.0), 0.5).is_err());
    assert!(EmitterRates::from_lifetime_yield(Time::new(1.0), 1.5).is_err());
    assert!(bleaching_rate(Area::new(-1.0), 1.0, 0.5).is_err());
    assert!(BrightenerOptics::new(0.5, 0.8, Length::new(300.0e-9)).is_err());
}
