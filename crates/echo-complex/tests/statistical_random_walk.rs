//! Acceptance tests for random walks and Brownian mean-squared displacement.

use echo_complex::statistical::random_walk::{
    DiffusionCoefficient, brownian_msd, brownian_msd_simulated_2d, lattice_random_walk_msd_2d,
};
use echo_core::units::{Length, Time};

#[test]
fn lattice_random_walk_matches_n_times_step_squared() {
    let walkers = 20_000;
    let steps = 200_u32;
    let step = Length::new(2.0e-9);
    let measured = lattice_random_walk_msd_2d(walkers, steps, step, 88)
        .unwrap()
        .value();
    let expected = f64::from(steps) * step.value() * step.value();
    let rel = (measured - expected).abs() / expected;
    println!("lattice RW: measured={measured:.4e}, expected={expected:.4e}, rel={rel:.4}");
    // Standard error of the sample mean is about 1/sqrt(walkers) ≈ 0.7 %.
    assert!(rel < 0.04, "measured={measured}, expected={expected}");
}

#[test]
fn brownian_msd_matches_stokes_einstein_diffusion() {
    // Stokes–Einstein diffusion coefficient of a 0.5 µm sphere in water at 293 K:
    // D = k_B T / (6π η r) ≈ 4.3e-13 m² s⁻¹ (card PH-19-019 value).
    let d = DiffusionCoefficient::new(4.3e-13);
    let t = Time::new(1.0);
    let analytic = brownian_msd(2, d, t).value();
    assert!((analytic - 4.0 * 4.3e-13).abs() < 1e-27);
    let (mean, stderr) = brownian_msd_simulated_2d(d, t, 40, 20_000, 909).unwrap();
    let mean = mean.value();
    let stderr = stderr.value();
    let rel = (mean - analytic).abs() / analytic;
    println!(
        "Brownian MSD: measured={mean:.4e} ± {stderr:.2e}, expected={analytic:.4e}, rel={rel:.4}"
    );
    assert!(
        (mean - analytic).abs() <= 4.0 * stderr.max(analytic * 0.002),
        "measured={mean}, expected={analytic}, stderr={stderr}"
    );
}
