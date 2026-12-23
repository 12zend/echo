//! Tests for the 1D electrostatic PIC model and the kinetic dispersion (PH-21-003, PH-21-004).
//!
//! The PIC frequency is compared with Bohm-Gross and the damping rate with the root of the
//! kinetic dispersion relation, which is solved here with its own plasma dispersion function.

use echo_core::units::ElectricCharge;
use echo_core::units::{Length, Temperature, Time};
use echo_em::plasma::NumberDensity;
use echo_em::plasma::constants::{BOLTZMANN, ELEMENTARY_CHARGE, EPSILON_0};
use echo_em::plasma::pic::{ElectronPic1D, PicConfig, landau_root, plasma_dispersion_z};
use echo_em::plasma::waves::{angular_plasma_frequency, debye_length};

/// Builds a configuration with `k lambda_D = k_lambda` for the given density and temperature.
fn config(
    density: f64,
    temp_k: f64,
    k_lambda: f64,
    cells: usize,
    ppc: usize,
    amp: f64,
    seed: u64,
) -> PicConfig {
    let n = NumberDensity::new(density);
    let t = Temperature::new(temp_k);
    let lambda = debye_length(t, n, ElectricCharge::new(-ELEMENTARY_CHARGE)).value();
    let wp = angular_plasma_frequency(n).value();
    // One period of the perturbation in the box: k = 2 pi / L with mode 1.
    let k = k_lambda / lambda;
    let length = 2.0 * std::f64::consts::PI / k;
    PicConfig {
        length: Length::new(length),
        cells,
        density: n,
        temperature: t,
        particles_per_cell: ppc,
        perturbation: amp,
        mode: 1,
        seed,
        dt: Time::new(0.05 / wp),
    }
}

/// Times (in steps) of the sign changes of a series, with linear interpolation.
fn crossings(series: &[f64]) -> Vec<f64> {
    let mut out = Vec::new();
    for i in 1..series.len() {
        let (a, b) = (series[i - 1], series[i]);
        if a * b < 0.0 {
            out.push((i - 1) as f64 + a / (a - b));
        }
    }
    out
}

/// `Z(0) = i sqrt(pi)`, and for real `zeta` the imaginary part is `sqrt(pi) exp(-zeta^2)`.
#[test]
fn plasma_dispersion_function_has_the_known_limits() {
    let z0 = plasma_dispersion_z((0.0, 0.0));
    assert!(z0.0.abs() < 1e-15 && (z0.1 - std::f64::consts::PI.sqrt()).abs() < 1e-14);
    for x in [0.3f64, 0.7, 1.5] {
        let z = plasma_dispersion_z((x, 0.0));
        let exact = std::f64::consts::PI.sqrt() * (-x * x).exp();
        assert!((z.1 - exact).abs() < 1e-12, "Im Z at {x}");
    }
    // Large |zeta|: Z ~ -1/zeta - 1/(2 zeta^3).
    let zeta = 6.0;
    let z = plasma_dispersion_z((zeta, 0.0));
    let asym = -1.0 / zeta - 1.0 / (2.0 * zeta.powi(3));
    assert!((z.0 - asym).abs() < 2e-4, "Re Z {} vs {asym}", z.0);
}

/// Small-`k lambda_D` root: `w/w_pe = sqrt(1 + 3 k^2 lambda_D^2)` (Bohm-Gross) with a tiny damping.
#[test]
fn landau_root_reduces_to_bohm_gross_for_small_k() {
    let kl = 0.1;
    let (wr, wi) = landau_root(kl, (1.0, 0.0));
    let bg = (1.0 + 3.0 * kl * kl).sqrt();
    assert!((wr - bg).abs() / bg < 2e-3, "Re w {wr} vs Bohm-Gross {bg}");
    // Landau damping is exp(-1/(2 k^2 lambda^2)) small here, so it is numerically zero.
    assert!(wi.abs() < 1e-9, "damping {wi}");
}

/// Plasma oscillation: the PIC frequency at `k lambda_D = 0.25` matches Bohm-Gross and the
/// kinetic root within 2 %. The sine moment of the field oscillates as a standing mode.
///
/// Terms: PH-21-003
#[test]
fn pic_plasma_oscillation_matches_bohm_gross() {
    let cfg = config(1.0e16, 1.0e4, 0.25, 32, 200, 0.01, 7);
    let wp = angular_plasma_frequency(cfg.density).value();
    let mut pic = ElectronPic1D::new(cfg);
    let steps = 1200;
    let series = pic.run_mode_series(steps);
    let cross = crossings(&series);
    assert!(cross.len() > 10, "too few crossings: {}", cross.len());
    // Half period from the mean spacing of the crossings, in units of the time step.
    let half_steps = (cross.last().unwrap() - cross.first().unwrap()) / (cross.len() - 1) as f64;
    let dt = cfg.dt.value();
    let w_pic = std::f64::consts::PI / (half_steps * dt);
    let kl = 0.25;
    let (wr, _) = landau_root(kl, (1.0, 0.0));
    let bg = (1.0 + 3.0 * kl * kl).sqrt();
    let wpic_norm = w_pic / wp;
    assert!(
        (wpic_norm - bg).abs() / bg < 2e-2,
        "PIC {wpic_norm} vs Bohm-Gross {bg}"
    );
    assert!(
        (wpic_norm - wr).abs() / wr < 2e-2,
        "PIC {wpic_norm} vs kinetic {wr}"
    );
}

/// Energy diagnostics stay within 2 % over the oscillation (leapfrog, `dt = 0.05 / w_pe`).
///
/// Terms: PH-21-003
#[test]
fn pic_energy_is_conserved_during_the_oscillation() {
    let cfg = config(1.0e16, 1.0e4, 0.25, 32, 200, 0.02, 11);
    let mut pic = ElectronPic1D::new(cfg);
    let e0 = pic.energy_per_length();
    let mut max_dev: f64 = 0.0;
    for _ in 0..800 {
        pic.step();
        max_dev = max_dev.max(((pic.energy_per_length() - e0) / e0).abs());
    }
    assert!(max_dev < 2e-2, "energy deviation {max_dev}");
}

/// Slope of `ln(envelope)` against `t` (units of `1/w_pe`) from the peaks of `|series|`
/// in the window `[t_lo, t_hi]`. The window starts after the initial transient and ends
/// before the thermal-noise floor.
fn damping_slope(series: &[f64], dt_wp: f64, t_lo: f64, t_hi: f64) -> f64 {
    let mags: Vec<f64> = series.iter().map(|v| v.abs()).collect();
    let mut fit: Vec<(f64, f64)> = Vec::new();
    for i in 1..mags.len() - 1 {
        let t = i as f64 * dt_wp;
        if mags[i] > mags[i - 1] && mags[i] >= mags[i + 1] && t >= t_lo && t <= t_hi {
            fit.push((t, mags[i].ln()));
        }
    }
    let n = fit.len() as f64;
    let mt = fit.iter().map(|p| p.0).sum::<f64>() / n;
    let ma = fit.iter().map(|p| p.1).sum::<f64>() / n;
    fit.iter().map(|p| (p.0 - mt) * (p.1 - ma)).sum::<f64>()
        / fit.iter().map(|p| (p.0 - mt).powi(2)).sum::<f64>()
}

/// Landau damping at `k lambda_D = 0.5`: the envelope decays at the rate of the kinetic root
/// (within 10 %). The mean over four seeds is used, because a single run gives a slope that
/// scatters by about 20 % with the peaks available in the window.
///
/// Terms: PH-21-003, PH-21-004
#[test]
fn landau_damping_rate_matches_the_kinetic_root() {
    let kl = 0.5;
    let mut slopes = Vec::new();
    for seed in [3u64, 4, 5, 6] {
        let cfg = config(1.0e16, 1.0e4, kl, 64, 2000, 0.05, seed);
        let wp = angular_plasma_frequency(cfg.density).value();
        let mut pic = ElectronPic1D::new(cfg);
        let series = pic.run_mode_series(800);
        slopes.push(damping_slope(&series, cfg.dt.value() * wp, 4.0, 14.0));
    }
    let slope = slopes.iter().sum::<f64>() / slopes.len() as f64;
    // Amplitude of the field decays as exp(gamma t): gamma = slope (units of w_pe).
    let (_, gamma_root) = landau_root(kl, (1.4, -0.1));
    assert!(gamma_root < 0.0);
    assert!(
        (slope - gamma_root).abs() / gamma_root.abs() < 0.10,
        "PIC damping {slope} vs kinetic root {gamma_root}; per seed {slopes:?}"
    );
}

/// Same seed, same result: the counter-based RNG and single-threaded code are deterministic.
///
/// Terms: PH-21-003
#[test]
fn pic_is_deterministic_for_a_fixed_seed() {
    let cfg = config(1.0e16, 1.0e4, 0.25, 16, 50, 0.01, 99);
    let a = ElectronPic1D::new(cfg).run_mode_series(50);
    let b = ElectronPic1D::new(cfg).run_mode_series(50);
    assert_eq!(a, b);
    let c = ElectronPic1D::new(config(1.0e16, 1.0e4, 0.25, 16, 50, 0.01, 100)).run_mode_series(50);
    assert_ne!(a, c);
}

/// The Debye length used by the run and the quasi-neutral limit `eps0 k_B T / (n e^2)` agree.
///
/// Terms: PH-21-004
#[test]
fn run_debye_length_is_consistent_with_the_formula() {
    let cfg = config(1.0e16, 1.0e4, 0.25, 16, 10, 0.01, 1);
    let pic = ElectronPic1D::new(cfg);
    let lambda = pic.debye().value();
    let direct =
        (EPSILON_0 * BOLTZMANN * 1.0e4 / (1.0e16 * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE)).sqrt();
    assert!((lambda - direct).abs() / direct < 1e-12);
    let k = pic.wavenumber().value();
    assert!((k * lambda - 0.25).abs() < 1e-12);
}

/// Thermal electric-field fluctuations of a quiet, unperturbed plasma fall as `1 / sqrt(N)`
/// with the number of particles per Debye sphere (`N` at fixed grid). The rms of the mode-1
/// field moment is fitted against the particle count per cell over a factor 16 in `N`.
///
/// Terms: PH-21-003, PH-21-004
#[test]
fn thermal_field_noise_falls_as_inverse_sqrt_of_particle_number() {
    let kl = 0.25;
    let mut logs = Vec::new();
    for ppc in [250usize, 1000, 4000] {
        let mut rms_sum = 0.0;
        let seeds = [21u64, 22, 23, 24];
        for &seed in &seeds {
            let cfg = config(1.0e16, 1.0e4, kl, 16, ppc, 0.0, seed);
            let mut pic = ElectronPic1D::new(cfg);
            let series = pic.run_mode_series(1000);
            let tail = &series[400..];
            let mean_sq = tail.iter().map(|v| v * v).sum::<f64>() / tail.len() as f64;
            rms_sum += mean_sq.sqrt();
        }
        logs.push(((16 * ppc) as f64).ln());
        logs.push((rms_sum / seeds.len() as f64).ln());
    }
    // Slope of ln(rms) against ln(N) from the three particle counts.
    let x: Vec<f64> = logs.iter().step_by(2).copied().collect();
    let y: Vec<f64> = logs.iter().skip(1).step_by(2).copied().collect();
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let slope = x
        .iter()
        .zip(&y)
        .map(|(a, b)| (a - mx) * (b - my))
        .sum::<f64>()
        / x.iter().map(|a| (a - mx).powi(2)).sum::<f64>();
    eprintln!("THERMAL noise slope {slope:.4} (expected -0.5)");
    // Four seeds per count and a finite window leave a statistical error of about 0.1 in the slope.
    assert!(
        (slope + 0.5).abs() < 0.15,
        "noise slope {slope}, expected -0.5"
    );
}
