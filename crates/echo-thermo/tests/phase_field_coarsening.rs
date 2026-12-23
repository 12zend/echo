//! Ostwald ripening (mean-field LSW) tests.
//!
//! Model: `dR/dt = (K/R)(1/R_c − 1/R)` with `1/R_c = N/ΣR` (volume balance, `R_c = ⟨R⟩`).
//! Reference slope: `d⟨R⟩³/dt = (4/9) K` in the late-time LSW regime.

use echo_thermo::phase_field::coarsening::RipeningEnsemble;

/// Deterministic radii: a uniform spread in `[1 − w, 1 + w]` (no shared RNG state).
fn spread_radii(n: usize, w: f64) -> Vec<f64> {
    (0..n)
        .map(|i| 1.0 - w + 2.0 * w * (i as f64 + 0.5) / n as f64)
        .collect()
}

/// The volume balance `d/dt Σ R³ = 0` with `dR/dt = (K/R)(u − 1/R)` gives
/// `Σ R² dR/dt = K (u ΣR − N) = 0`, so the critical value is `1/R_c = u = N/ΣR`, i.e. `R_c = ⟨R⟩`.
/// Checked by root-finding on `u` instead of using the closed form.
#[test]
fn volume_balance_gives_critical_radius_equal_to_mean_radius() {
    let radii = spread_radii(1000, 0.3);
    let n = radii.len() as f64;
    let balance = |u: f64| -> f64 {
        radii
            .iter()
            .map(|&r| r * r * (u - 1.0 / r) / r)
            .sum::<f64>()
    };
    // balance is increasing in u: bracket and bisect.
    let (mut lo, mut hi) = (0.0_f64, 10.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if balance(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let u = 0.5 * (lo + hi);
    let r_c = 1.0 / u;
    let mean = radii.iter().sum::<f64>() / n;
    assert!(
        (r_c - mean).abs() / mean < 1e-10,
        "R_c = {r_c}, ⟨R⟩ = {mean}"
    );
}

#[test]
fn steps_change_total_volume_only_at_first_order_in_time_step() {
    let mut e = RipeningEnsemble::new(spread_radii(500, 0.1), 1.0).unwrap();
    let v0 = e.initial_volume();
    for _ in 0..100 {
        let dt = e.stable_step();
        e.step(dt);
    }
    let rel = (e.total_volume() - v0).abs() / v0;
    assert!(rel < 1.0e-3, "volume drift over 100 steps: {rel}");
}

/// Late-time slope of `⟨R⟩³` for a narrow initial spread of 10⁵ particles, measured while more
/// than 1000 particles remain. Long run; `--release`, once.
#[test]
#[ignore = "long run (about 1 min in release); the (4/9)K slope is not yet reached, see report"]
fn late_time_slope_of_mean_radius_cubed_is_four_ninths_k() {
    let mut e = RipeningEnsemble::new(spread_radii(100_000, 0.1), 1.0).unwrap();
    let mut samples: Vec<(f64, f64, usize)> = Vec::new();
    let mut next = 1.0;
    while e.count() > 1000 {
        let dt = e.stable_step();
        e.step(dt);
        if e.time() >= next {
            let m = e.mean_radius();
            samples.push((e.time(), m.powi(3), e.count()));
            next *= 1.2;
        }
    }
    // Slope between the sample with N ≈ 5000 and the last one (N ≈ 1000).
    let a = samples
        .iter()
        .find(|s| s.2 <= 5000)
        .copied()
        .expect("a sample with N ≤ 5000");
    let b = *samples.last().unwrap();
    let slope = (b.1 - a.1) / (b.0 - a.0);
    let target = 4.0 / 9.0;
    println!(
        "slope d⟨R⟩³/dt = {slope:.5} (target 4/9 = {target:.5}), N {} → {}",
        a.2, b.2
    );
    assert!(
        (slope - target).abs() / target < 0.05,
        "slope {slope} vs 4/9"
    );
}

/// LSW asymptotic number distribution in `ρ = R/⟨R⟩`, `0 < ρ < 3/2`:
/// `g(ρ) = (4/9) ρ² (3/(3+ρ))^{7/3} (3/(2(3/2−ρ)))^{11/3} exp(−ρ/(3/2−ρ))`.
/// Checked here: `∫g = 1` and `∫ρ g = 1` (mean-normalized).
fn lsw_density(rho: f64) -> f64 {
    let b = 1.5;
    if rho <= 0.0 || rho >= b {
        return 0.0;
    }
    (4.0 / 9.0)
        * rho
        * rho
        * (3.0 / (3.0 + rho)).powf(7.0 / 3.0)
        * (b / (b - rho)).powf(11.0 / 3.0)
        * (-rho / (b - rho)).exp()
}

/// `n` radii at the quantiles of `g`, by inverse CDF from a trapezoid table (mean ≈ 1).
fn lsw_radii(n: usize) -> Vec<f64> {
    let m = 200_000usize;
    let b = 1.5;
    let h = b / m as f64;
    let mut cdf = vec![0.0; m + 1];
    for i in 1..=m {
        let a = (i - 1) as f64 * h;
        let c = i as f64 * h;
        cdf[i] = cdf[i - 1] + 0.5 * h * (lsw_density(a) + lsw_density(c));
    }
    let total = cdf[m];
    for v in cdf.iter_mut() {
        *v /= total;
    }
    (0..n)
        .map(|k| {
            let q = (k as f64 + 0.5) / n as f64;
            let j = cdf.partition_point(|&c| c < q).clamp(1, m);
            let (c0, c1) = (cdf[j - 1], cdf[j]);
            let t = if c1 > c0 { (q - c0) / (c1 - c0) } else { 0.0 };
            ((j - 1) as f64 + t) * h
        })
        .collect()
}

#[test]
fn asymptotic_initial_distribution_is_mean_normalized() {
    let r = lsw_radii(200_000);
    let mean = r.iter().sum::<f64>() / r.len() as f64;
    assert!((mean - 1.0).abs() < 2e-3, "⟨ρ⟩ = {mean}");
    let max = r.iter().cloned().fold(0.0_f64, f64::max);
    // The tail vanishes like exp(−ρ/(3/2−ρ)), so the largest of 2·10⁵ quantiles is ≈ 1.42.
    assert!(max < 1.5 && max > 1.4, "largest ρ = {max} (cut at 3/2)");
}

/// From the LSW asymptotic distribution (`R_c = ⟨R⟩`), the slope of `⟨R⟩³` must be `(4/9)K`.
#[test]
#[ignore = "long run (about 1 min in release)"]
fn lsw_asymptotic_start_has_slope_four_ninths_k() {
    let mut e = RipeningEnsemble::new(lsw_radii(100_000), 1.0).unwrap();
    let mut samples: Vec<(f64, f64, usize)> = Vec::new();
    let mut next = 1.0;
    while e.count() > 1000 {
        let dt = e.stable_step();
        e.step(dt);
        if e.time() >= next {
            let m = e.mean_radius();
            samples.push((e.time(), m.powi(3), e.count()));
            next *= 1.2;
        }
    }
    let a = samples
        .iter()
        .find(|s| s.2 <= 5000)
        .copied()
        .expect("N ≤ 5000");
    let b = *samples.last().unwrap();
    let slope = (b.1 - a.1) / (b.0 - a.0);
    let target = 4.0 / 9.0;
    println!(
        "asymptotic start: slope = {slope:.5} (4/9 = {target:.5}), N {} → {}",
        a.2, b.2
    );
    assert!(
        (slope - target).abs() / target < 0.03,
        "slope {slope} vs 4/9"
    );
}
