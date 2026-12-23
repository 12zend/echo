//! Seeded linear sea surface, orbital kinematics, and time stepping (PH-05-035, PH-05-037).
//!
//! References are independent of the code under test: the exact mean square of a lattice
//! sum, the quadrature of the spectrum, the analytic traveling-wave solution, the Gerstner
//! Jacobian `1 - k a` at the cusp, and energy conservation of the discrete oscillator.

use echo_core::units::Density;
use echo_core::units::{Acceleration, Dimensionless, Frequency, InverseLength, Length, Seconds};
use echo_hydro::waves::dispersion::{FluidProperties, SurfaceTension, WaterDepth};
use echo_hydro::waves::field::{FieldError, SeaState, WaveComponent};
use echo_hydro::waves::spectrum::{CosPowerSpread, JonswapSpectrum};

const G: f64 = 9.80665;

fn water() -> FluidProperties {
    FluidProperties {
        gravity: Acceleration::new(G),
        density: Density::new(998.2),
        surface_tension: SurfaceTension::new(0.0728),
    }
}

fn component(k: f64, dir: f64, omega: f64, a: f64, phi: f64) -> WaveComponent {
    WaveComponent {
        wavenumber: InverseLength::new(k),
        direction: dir,
        frequency: Frequency::new(omega),
        amplitude: Length::new(a),
        phase: phi,
    }
}

fn sea_from_spectrum(n_freq: usize, n_dir: usize, seed: u64) -> SeaState {
    let s = JonswapSpectrum::new(
        Frequency::new(0.8),
        Acceleration::new(G),
        Dimensionless::new(0.0081),
        Dimensionless::new(3.3),
        Dimensionless::new(0.07),
        Dimensionless::new(0.09),
    )
    .expect("valid");
    let spread = CosPowerSpread::new(4.0, 0.0).expect("valid");
    SeaState::from_spectrum(
        &s,
        &spread,
        &water(),
        WaterDepth::Infinite,
        (Frequency::new(0.3), Frequency::new(2.5)),
        (n_freq, n_dir),
        seed,
    )
    .expect("sea")
}

#[test]
fn lattice_mean_square_equals_sum_of_half_amplitudes_exactly() {
    // Components k_n = 2 pi n / L along x with arbitrary phases. Sampling N = 256 points over
    // one period makes the cross terms vanish exactly (n +- m, 2n never a multiple of N).
    let l = 10.0;
    let mut comps = Vec::new();
    for n in 1..=40usize {
        let k = 2.0 * std::f64::consts::PI * n as f64 / l;
        let a = 0.01 + 0.002 * (n as f64).sin().abs();
        comps.push(component(k, 0.0, 0.0, a, 0.7 * n as f64));
    }
    let sea = SeaState::from_components(comps.clone());
    let big_n = 256usize;
    let mean_sq: f64 = (0..big_n)
        .map(|m| {
            let x = l * m as f64 / big_n as f64;
            sea.elevation(Length::new(x), Length::new(0.0), Seconds::new(0.0))
                .value()
                .powi(2)
        })
        .sum::<f64>()
        / big_n as f64;
    let expected: f64 = comps
        .iter()
        .map(|c| 0.5 * c.amplitude.value().powi(2))
        .sum();
    assert!(
        ((mean_sq - expected) / expected).abs() < 1e-12,
        "{mean_sq} vs {expected}"
    );
    assert!((sea.variance().value() - expected).abs() < 1e-15);
}

#[test]
fn discrete_variance_converges_to_spectrum_integral() {
    let s = JonswapSpectrum::new(
        Frequency::new(0.8),
        Acceleration::new(G),
        Dimensionless::new(0.0081),
        Dimensionless::new(3.3),
        Dimensionless::new(0.07),
        Dimensionless::new(0.09),
    )
    .expect("valid");
    // Quadrature of S over [lo, hi] by Simpson with many points (independent of the bins).
    let (lo, hi) = (0.3, 2.5);
    let nq = 400_000usize;
    let h = (hi - lo) / nq as f64;
    let mut q = 0.0;
    for i in 0..=nq {
        let w = lo + h * i as f64;
        let wgt = if i == 0 || i == nq {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        q += wgt * s.density(Frequency::new(w)).value();
    }
    let integral = q * h / 3.0;
    let mut errs = Vec::new();
    for &n in &[32usize, 64, 128] {
        let sea = sea_from_spectrum(n, 16, 1);
        errs.push((sea.variance().value() - integral).abs());
    }
    assert!(
        errs[2] / integral < 1e-4,
        "relative error {}",
        errs[2] / integral
    );
    // Midpoint bins converge at least at second order: doubling n divides the error by at
    // least about 4. Measured ratios in this run are about 28 and 8, so the bound is one-sided.
    assert!(
        errs[0] > errs[1] && errs[1] > errs[2],
        "not decreasing {errs:?}"
    );
    assert!(errs[1] / errs[2] > 3.0, "ratios {errs:?}");
}

#[test]
fn ensemble_of_random_phases_has_the_expected_mean_square() {
    // Single point, many seeds. Cross terms average to zero over independent phases, so
    // E[eta^2] = sum a^2 / 2. Tolerance is 5 sigma of a sum of Gaussian-like terms.
    let m = 3000u64;
    let mut acc = 0.0;
    let mut expected = 0.0;
    for seed in 0..m {
        let sea = sea_from_spectrum(24, 8, seed);
        let e = sea
            .elevation(Length::new(0.0), Length::new(0.0), Seconds::new(0.0))
            .value();
        acc += e * e;
        expected = sea.variance().value();
    }
    let mean = acc / m as f64;
    let rel = ((mean - expected) / expected).abs();
    assert!(rel < 5.0 * (2.0 / m as f64).sqrt(), "rel {rel}");
}

#[test]
fn same_seed_gives_identical_field_and_different_seed_differs() {
    let a = sea_from_spectrum(20, 8, 42);
    let b = sea_from_spectrum(20, 8, 42);
    let c = sea_from_spectrum(20, 8, 43);
    assert_eq!(a, b);
    assert_ne!(a, c);
    let p = |s: &SeaState| {
        s.elevation(Length::new(1.3), Length::new(-0.4), Seconds::new(2.0))
            .value()
    };
    assert_eq!(p(&a), p(&b));
}

#[test]
fn invalid_resolution_is_rejected() {
    let s = JonswapSpectrum::new(
        Frequency::new(0.8),
        Acceleration::new(G),
        Dimensionless::new(0.0081),
        Dimensionless::new(3.3),
        Dimensionless::new(0.07),
        Dimensionless::new(0.09),
    )
    .expect("valid");
    let spread = CosPowerSpread::new(4.0, 0.0).expect("valid");
    let r = SeaState::from_spectrum(
        &s,
        &spread,
        &water(),
        WaterDepth::Infinite,
        (Frequency::new(0.3), Frequency::new(2.5)),
        (0, 8),
        1,
    );
    assert_eq!(r.unwrap_err(), FieldError::InvalidResolution);
}

#[test]
fn gerstner_jacobian_vanishes_at_the_cusp_and_equals_one_minus_ka() {
    let k = 2.0;
    let a = 0.5 / k; // k a = 0.5
    let sea = SeaState::from_components(vec![component(k, 0.0, 3.0, a, 0.0)]);
    let j0 = sea
        .jacobian_x(Length::new(0.0), Length::new(0.0), Seconds::new(0.0))
        .value();
    // At x = 0, t = 0 the phase is 0, so J = 1 - k a exactly.
    assert!((j0 - 0.5).abs() < 1e-14, "J={j0}");
    // Minimum over one wavelength is 1 - k a. At k a = 1 it touches zero (cusp).
    let cusp = SeaState::from_components(vec![component(k, 0.0, 3.0, 1.0 / k, 0.0)]);
    let n = 4000;
    let min_j = (0..n)
        .map(|i| {
            let x = std::f64::consts::TAU / k * i as f64 / n as f64;
            cusp.jacobian_x(Length::new(x), Length::new(0.0), Seconds::new(0.0))
                .value()
        })
        .fold(f64::INFINITY, f64::min);
    assert!(min_j.abs() < 1e-6, "min J at ka = 1: {min_j}");
}

#[test]
fn orbital_displacement_amplitude_equals_wave_amplitude_at_the_surface() {
    let k = 1.5;
    let a = 0.05;
    let omega = 2.0;
    let sea = SeaState::from_components(vec![component(k, 0.0, omega, a, 0.0)]);
    // Phase psi = k x - omega t with x = 0: psi = pi/2 at t = -pi / (2 omega).
    let t = Seconds::new(-std::f64::consts::FRAC_PI_2 / omega);
    let (xi_x, xi_y) = sea.horizontal_displacement(Length::new(0.0), Length::new(0.0), t);
    assert!(
        (xi_x.value().abs() - a).abs() < 1e-14,
        "xi_x={}",
        xi_x.value()
    );
    assert!(xi_y.value().abs() < 1e-15);
}

#[test]
fn oscillator_initial_state_reproduces_the_analytic_field() {
    let sea = sea_from_spectrum(12, 6, 7);
    let osc = sea.oscillators();
    for &(x, y) in &[(0.0, 0.0), (3.1, -2.2), (-7.4, 5.5)] {
        let a = osc.elevation(Length::new(x), Length::new(y)).value();
        let b = sea
            .elevation(Length::new(x), Length::new(y), Seconds::new(0.0))
            .value();
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
}

#[test]
fn leapfrog_time_stepping_is_second_order_accurate() {
    // One traveling wave: exact Z(T) = a e^{i phi} e^{-i omega T}.
    let (k, omega, a, phi) = (1.0, 1.7, 0.1, 0.4);
    let sea = SeaState::from_components(vec![component(k, 0.0, omega, a, phi)]);
    let total = 2.0;
    let err_for = |steps: usize| {
        let dt = total / steps as f64;
        let mut osc = sea.oscillators();
        osc.advance(Seconds::new(dt), steps);
        let z = osc.amplitudes()[0];
        let (er, ei) = (a * phi.cos(), a * phi.sin());
        let (ca, sa) = ((-omega * total).cos(), (-omega * total).sin());
        let exact_re = er * ca - ei * sa;
        let exact_im = er * sa + ei * ca;
        ((z[0] - exact_re).powi(2) + (z[1] - exact_im).powi(2)).sqrt()
    };
    let e1 = err_for(400);
    let e2 = err_for(800);
    let ratio = e1 / e2;
    assert!(
        ratio > 3.9 && ratio < 4.1,
        "order ratio {ratio} (e1={e1}, e2={e2})"
    );
}

#[test]
fn leapfrog_is_time_reversible() {
    let sea = sea_from_spectrum(10, 6, 3);
    let mut osc = sea.oscillators();
    let start = osc.clone();
    osc.advance(Seconds::new(0.05), 500);
    osc.reverse();
    osc.advance(Seconds::new(0.05), 500);
    osc.reverse();
    for (a, b) in osc.amplitudes().iter().zip(start.amplitudes()) {
        assert!((a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
    }
    for (a, b) in osc.momenta().iter().zip(start.momenta()) {
        assert!((a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
    }
}

#[test]
fn leapfrog_bounds_the_mode_energy() {
    // Shadow energy E = |Z'|^2 + omega^2 |Z|^2 oscillates with relative size O((omega dt)^2).
    let sea = sea_from_spectrum(8, 4, 5);
    let mut osc = sea.oscillators();
    let energy = |o: &echo_hydro::waves::field::Oscillators| -> f64 {
        o.amplitudes()
            .iter()
            .zip(o.momenta())
            .zip(sea.components())
            .map(|((z, p), c)| {
                let w = c.frequency.value();
                (p[0] * p[0] + p[1] * p[1]) + w * w * (z[0] * z[0] + z[1] * z[1])
            })
            .sum()
    };
    let e0 = energy(&osc);
    let mut worst: f64 = 0.0;
    for _ in 0..2000 {
        osc.advance(Seconds::new(0.01), 1);
        worst = worst.max(((energy(&osc) - e0) / e0).abs());
    }
    assert!(worst < 5e-3, "max relative energy drift {worst}");
}

#[test]
fn sampling_grid_spacing_does_not_change_the_mean_square() {
    // The same continuous realization sampled on spacing 0.2 m and 0.1 m along a 200 m line.
    // Both are quadratures of one integral, so the difference is only quadrature error.
    let sea = sea_from_spectrum(40, 4, 11);
    let mean_sq = |dx: f64| {
        let n = (200.0 / dx).round() as usize;
        (0..n)
            .map(|i| {
                let x = dx * i as f64;
                sea.elevation(Length::new(x), Length::new(0.0), Seconds::new(0.0))
                    .value()
                    .powi(2)
            })
            .sum::<f64>()
            / n as f64
    };
    let coarse = mean_sq(0.2);
    let fine = mean_sq(0.1);
    let rel = ((coarse - fine) / fine).abs();
    assert!(rel < 1e-3, "coarse {coarse} fine {fine} rel {rel}");
    assert!(fine > 0.0);
}
