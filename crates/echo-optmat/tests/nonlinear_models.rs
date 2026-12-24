//! Model tests of T-0355 (`echo_optmat::nonlinear`). Reference values come from
//! analytic solutions, conservation laws, limits and independent quadrature, not
//! from the same functions under test.
//!
//! Terms: PH-08-004, PH-08-066, PH-08-067, PH-08-068, PH-08-069, PH-08-070,
//! PH-08-071, PH-08-072, PH-08-096, PH-08-073, PH-08-074, PH-08-075, PH-08-076

use std::f64::consts::{LN_2, PI};

use echo_core::math::complex::Complex64;
use echo_core::rng::Rng;
use echo_core::units::{InverseLength, Length, Time, Velocity};
use echo_optmat::nonlinear::{
    cherenkov, gain, kerr,
    laser::{self, RateParameters},
    nearfield, quantum, radiation, shg, spm, tweezers, two_photon,
};

fn rel(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        ((a - b) / b).abs() <= tol,
        "{what}: {a:.12e} vs {b:.12e} (rel {:.3e} > {tol:.1e})",
        ((a - b) / b).abs()
    );
}

#[test]
fn photon_statistics_poisson() {
    let mean = 7.5;
    let total: f64 = (0..=200)
        .map(|n| quantum::poisson_pmf(mean, n).unwrap())
        .sum();
    assert!((total - 1.0).abs() < 1e-12, "pmf sum = {total}");
    for n in 0..20u32 {
        let ratio =
            quantum::poisson_pmf(mean, n + 1).unwrap() / quantum::poisson_pmf(mean, n).unwrap();
        rel(ratio, mean / f64::from(n + 1), 1e-12, "Poisson recurrence");
    }
    let rng = Rng::new(42, 1);
    let counts: Vec<u32> = (0..20_000)
        .map(|i| quantum::poisson_sample(mean, &rng, i, 0).unwrap())
        .collect();
    let (m, fano) = quantum::fano_factor(&counts).unwrap();
    rel(m, mean, 0.03, "sampled Poisson mean");
    assert!((fano - 1.0).abs() < 0.08, "Fano = {fano}");
}

#[test]
fn cherenkov_threshold_angle_and_frank_tamm() {
    let n = 1.333;
    let beta = 0.95;
    // Solve the phase-matching condition directly rather than calling acos.
    let target = 1.0 / (n * beta);
    let mut lo = 0.0_f64;
    let mut hi = PI / 2.0;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if mid.cos() > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let theta = cherenkov::cherenkov_angle(beta, n).unwrap();
    rel(theta, 0.5 * (lo + hi), 1e-12, "Cherenkov angle");
    assert!(!cherenkov::emits_cherenkov(1.0 / n, n).unwrap());
    assert!(cherenkov::cherenkov_angle(1.0 / n, n).is_err());

    let alpha = 7.297_352_564_3e-3;
    let (l1, l2) = (400e-9, 700e-9);
    let gamma = 1.0 - 1.0 / (beta * beta * n * n);
    let analytic = 2.0 * PI * alpha * gamma * (1.0 / l1 - 1.0 / l2);
    let numeric =
        cherenkov::photons_per_length(beta, n, alpha, Length::new(l1), Length::new(l2), 2000)
            .unwrap();
    rel(numeric, analytic, 1e-8, "Frank-Tamm integral");
    // Angle in water near beta = 1 is about 41.3 degrees (acos(1/1.333)).
    let water = cherenkov::cherenkov_angle(0.9999, 1.333)
        .unwrap()
        .to_degrees();
    assert!((water - 41.3).abs() < 0.1, "water Cherenkov angle {water}");
}

#[test]
fn gain_saturation_matches_implicit_solution() {
    let g = gain::gain_coefficient(1e-20, 2.0e24, 0.5e24, 1.0).unwrap();
    assert!((g - 1.5e4).abs() < 1e-6);
    let out = gain::propagate_saturated(1e8, 1.0, 1e10, Length::new(1.0), 2000).unwrap();
    let x0: f64 = 0.01;
    let target = x0.ln() + x0 + 1.0;
    let mut lo = x0;
    let mut hi = x0 * 1.0_f64.exp();
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if mid.ln() + mid > target {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    rel(out, 1e10 * 0.5 * (lo + hi), 1e-8, "saturated gain");
    let small = gain::propagate_saturated(1e-4, 1.0, 1e10, Length::new(1.0), 1000).unwrap();
    rel(small, 1e-4 * 1.0_f64.exp(), 1e-5, "small-signal gain");
}

#[test]
fn laser_threshold_and_steady_state() {
    let (r1, r2, alpha, l) = (0.99, 0.95, 0.05, 0.1);
    let g = laser::threshold_gain(InverseLength::new(alpha), r1, r2, Length::new(l)).unwrap();
    assert!((r1 * r2 * (2.0 * (g - alpha) * l).exp() - 1.0).abs() < 1e-12);
    let sigma = 1e-20;
    let v = 2e8;
    let tau = 1e-4;
    let n_th = g / sigma;
    let tau_c = 1.0 / (v * g);
    let pump_th = n_th / tau;
    for &scale in &[0.5, 2.0] {
        let p = RateParameters {
            pump_rate: scale * pump_th,
            upper_lifetime: tau,
            cross_section: sigma,
            light_speed: v,
            photon_lifetime: tau_c,
            initial_inversion: n_th,
            initial_photons: 1e12,
        };
        let (n, phi) = laser::steady_state(&p).unwrap();
        if scale < 1.0 {
            rel(n, scale * pump_th * tau, 1e-10, "below threshold inversion");
            assert_eq!(phi, 0.0);
        } else {
            rel(n, n_th, 1e-9, "clamped inversion");
            let expected = (p.pump_rate - n_th / tau) / (sigma * v * n_th);
            rel(phi, expected, 1e-9, "steady photon density");
        }
        let traj = laser::integrate_rates(&p, tau_c / 20.0, 100).unwrap();
        assert_eq!(traj.len(), 101);
        assert!(
            traj.iter()
                .all(|s| s.0.is_finite() && s.1.is_finite() && s.2.is_finite())
        );
    }
}

#[test]
fn kerr_phase_and_birefringence() {
    let lambda = 800e-9;
    let n2 = 2.2e-20;
    let i = 1e13;
    let l = 0.01;
    let prof =
        kerr::integrate_phase(1.45, n2, i, Length::new(l), Length::new(lambda), 100).unwrap();
    let phi_end = prof.last().unwrap().1;
    let k0 = 2.0 * PI / lambda;
    rel(phi_end, k0 * (1.45 + n2 * i) * l, 1e-10, "Kerr total phase");
    let dn = kerr::kerr_birefringence(Length::new(lambda), 3e-14, i).unwrap();
    rel(dn, lambda * 3e-14 * i, 1e-14, "Kerr birefringence");
    let delta = kerr::kerr_retardance(Length::new(lambda), 3e-14, i, Length::new(l)).unwrap();
    rel(delta, 2.0 * PI * 3e-14 * i * l, 1e-13, "Kerr retardance");
}

#[test]
fn spm_parseval_fwhm_and_variance() {
    let i0 = 1e15;
    let tau = 100e-15;
    let n2 = 2.2e-20;
    let l = 0.01;
    let lambda = 532e-9;
    let samples = 1024;
    let spec = spm::spm_spectrum(
        i0,
        Time::new(tau),
        n2,
        Length::new(l),
        Length::new(lambda),
        samples,
    )
    .unwrap();
    assert_eq!(spec.len(), samples);
    let df = 1.0 / (16.0 * tau);
    let energy: f64 = spec.iter().map(|&(_, s)| s * df).sum();
    rel(energy, i0 * tau * PI.sqrt(), 1e-5, "SPM Parseval");
    let m1: f64 = spec.iter().map(|&(f, s)| f * s * df).sum::<f64>() / energy;
    let m2: f64 = spec.iter().map(|&(f, s)| f * f * s * df).sum::<f64>() / energy;
    let var = m2 - m1 * m1;
    let b = 2.0 * PI * n2 * i0 * l / lambda;
    let expected_var =
        1.0 / (8.0 * PI * PI * tau * tau) * (1.0 + 4.0 * b * b / (3.0 * 3.0_f64.sqrt()));
    rel(var, expected_var, 1e-3, "SPM spectral variance");
    let lin = spm::spm_spectrum(
        i0,
        Time::new(tau),
        0.0,
        Length::new(l),
        Length::new(lambda),
        samples,
    )
    .unwrap();
    let fwhm = spm::spectral_fwhm(&lin).unwrap();
    rel(fwhm, LN_2.sqrt() / (PI * tau), 2e-2, "linear SPM FWHM");
}

#[test]
fn shg_analytic_sinc_and_conservation() {
    let e0 = 1.0e8;
    let kappa = 1.0e-7;
    let l = 0.01;
    let path = shg::solve(
        Complex64::real(e0),
        Complex64::ZERO,
        kappa,
        0.0,
        Length::new(l),
        2000,
    )
    .unwrap();
    let last = path.last().unwrap();
    let expected = (kappa * e0 * l / 2.0_f64.sqrt()).tanh().powi(2);
    rel(last.conversion, expected, 1e-7, "SHG sech/tanh");
    for s in &path {
        let total = s.a1.norm_sqr() + 2.0 * s.a2.norm_sqr();
        rel(total, e0 * e0, 1e-10, "Manley-Rowe");
    }
    let k_small = 1.0e-3 * kappa;
    let z0 = shg::solve(
        Complex64::real(e0),
        Complex64::ZERO,
        k_small,
        0.0,
        Length::new(l),
        500,
    )
    .unwrap()
    .last()
    .unwrap()
    .conversion;
    let dk = PI / l;
    let zd = shg::solve(
        Complex64::real(e0),
        Complex64::ZERO,
        k_small,
        dk,
        Length::new(l),
        500,
    )
    .unwrap()
    .last()
    .unwrap()
    .conversion;
    let x = dk * l / 2.0;
    let sinc = x.sin() / x;
    rel(zd / z0, sinc * sinc, 2e-3, "SHG sinc^2");
}

#[test]
fn two_photon_relations() {
    let h = 6.626_070_15e-34;
    let c = 299_792_458.0;
    let lambda = 800e-9;
    let hv = h * c / lambda;
    let sigma = 3e-57;
    let density = 1e24;
    let i0 = 1e14;
    let beta = two_photon::beta_from_sigma2(sigma, density, hv).unwrap();
    rel(beta, sigma * density / hv, 1e-14, "beta from sigma2");
    let rate = two_photon::excitation_rate(sigma, density, i0, hv).unwrap();
    rel(2.0 * hv * rate, beta * i0 * i0, 1e-13, "energy per pair");
    let l = 1e-3;
    let out = two_photon::transmitted_rk4(i0, beta, Length::new(l), 400).unwrap();
    rel(
        out,
        i0 / (1.0 + beta * i0 * l),
        1e-8,
        "two-photon attenuation",
    );
}

#[test]
fn radiation_and_tweezers_forces() {
    let c = Velocity::new(299_792_458.0);
    let p = radiation::radiation_pressure(1361.0, 0.0, c).unwrap();
    rel(p.value(), 4.539e-6, 1e-3, "solar radiation pressure");
    let pr = radiation::radiation_pressure(1361.0, 1.0, c).unwrap();
    rel(pr.value(), 2.0 * p.value(), 1e-14, "perfect reflector");
    let bands = [
        (Length::new(500e-9), 0.6 * 1361.0, 0.2),
        (Length::new(1000e-9), 0.4 * 1361.0, 0.8),
    ];
    let b = radiation::broadband_radiation_pressure(&bands, c).unwrap();
    let expected = (0.6 * 1361.0 * 1.2 + 0.4 * 1361.0 * 1.8) / c.value();
    rel(b.value(), expected, 1e-14, "broadband radiation pressure");

    let eps0 = 8.854_187_812_8e-12;
    let r = Length::new(50e-9);
    let alpha = tweezers::polarizability(r, 1.45, 1.333, eps0).unwrap();
    let lam = Length::new(1064e-9);
    let w = tweezers::gaussian_waist(lam, 1.2).unwrap();
    let power = 0.1;
    let i0 = tweezers::gaussian_peak_intensity(power, w).unwrap();
    let sigma = tweezers::scattering_cross_section(r, lam, 1.45, 1.333).unwrap();
    let f_sca = tweezers::scattering_force(sigma, i0, 1.333, c).unwrap();
    let k = tweezers::trap_stiffness(alpha, power, w, 1.333, c, eps0).unwrap();
    assert!(k > 0.0 && f_sca.value() > 0.0);
    // Stiffness is the small-displacement slope of the gradient force.
    let dr = 1e-4 * w.value();
    let f_plus = tweezers::gradient_force(
        alpha,
        tweezers::gaussian_gradient(power, w, Length::new(dr)).unwrap(),
        1.333,
        c,
        eps0,
    )
    .unwrap()
    .value();
    let f_minus = tweezers::gradient_force(
        alpha,
        tweezers::gaussian_gradient(power, w, Length::new(-dr)).unwrap(),
        1.333,
        c,
        eps0,
    )
    .unwrap()
    .value();
    rel(
        -(f_plus - f_minus) / (2.0 * dr),
        k,
        1e-6,
        "trap stiffness slope",
    );
}

#[test]
fn nearfield_decay_and_tip_transfer() {
    let lambda = Length::new(500e-9);
    let kx = 2.0 * PI / 200e-9;
    let d = nearfield::decay_length_from_kx(kx, lambda, 1.0).unwrap();
    let k0 = 2.0 * PI / 500e-9;
    let expected = 1.0 / (kx * kx - k0 * k0).sqrt();
    rel(d.value(), expected, 1e-14, "evanescent decay length");
    assert!(nearfield::decay_length_from_kx(k0 * 0.5, lambda, 1.0).is_err());
    // Small-radius limit of 2 J1(x)/x is 1 - x^2/8.
    let small = nearfield::tip_transfer(1e-4, 20e-9).unwrap();
    rel(small, 1.0 - 1e-8 / 8.0, 1e-7, "tip transfer small x");
    let i = nearfield::evanescent_intensity(1.0, d, d).unwrap();
    rel(i, (-2.0_f64).exp(), 1e-14, "evanescent decay e^-2");
}
