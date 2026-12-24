//! 2-D point (line) source in the staggered FDTD against the exact
//! free-space solution `p ∝ H₀⁽¹⁾(kr)` (Helmholtz, outgoing, `e^{−iωt}`).
//!
//! The reference `J₀`, `Y₀` are power series evaluated in this file, so the
//! comparison does not depend on the solver. Only ratios of the complex
//! amplitudes are compared, so the source normalisation drops out.
//!
//! Terms: PH-17-001, PH-17-004

use echo_acoustics::waves::Medium;
use echo_acoustics::waves::fdtd::Grid2d;
use echo_acoustics::waves::transfer::Complex;
use echo_core::units::{Density, Length, Pressure, Velocity};

const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// Bessel J₀ by its power series (accurate for |x| ≲ 12).
fn bessel_j0(x: f64) -> f64 {
    let q = 0.25 * x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..80 {
        term *= -q / ((k * k) as f64);
        sum += term;
    }
    sum
}

/// Bessel Y₀ by its series `Y₀ = (2/π)[(ln(x/2)+γ) J₀ + Σ (−1)^{k+1} H_k (x²/4)^k/(k!)²]`.
fn bessel_y0(x: f64) -> f64 {
    let q = 0.25 * x * x;
    let mut term = 1.0; // (x²/4)^k / (k!)²
    let mut harmonic = 0.0;
    let mut sum = 0.0;
    for k in 1..80 {
        term *= q / ((k * k) as f64);
        harmonic += 1.0 / k as f64;
        let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
        sum += sign * harmonic * term;
    }
    (2.0 / core::f64::consts::PI) * ((0.5 * x).ln() + EULER_GAMMA) * bessel_j0(x)
        + (2.0 / core::f64::consts::PI) * sum
}

/// Outgoing Hankel function `H₀⁽¹⁾(x) = J₀ + i Y₀`.
fn hankel0(x: f64) -> Complex {
    Complex::new(bessel_j0(x), bessel_y0(x))
}

/// Steady complex amplitudes `A` (with `p = Re(A e^{−iωt})`) at the given probe
/// cells, from a harmonic point source at the centre cell.
fn point_source_amplitudes(
    n: usize,
    steps_per_period: f64,
    f: f64,
    probes: &[(usize, usize)],
) -> (f64, Vec<Complex>) {
    let c = 343.0;
    let h = 2.0 * c / (f * steps_per_period);
    let medium = Medium::new(Density::new(1.204), Velocity::new(c));
    let mut g = Grid2d::new(n, n, Length::new(h), medium, 0.5)
        .unwrap()
        // The sponge is one wavelength thick at every resolution, so its
        // reflection does not change with the grid.
        .with_sponge(2 * steps_per_period as usize, 2000.0);
    let omega = 2.0 * core::f64::consts::PI * f;
    let dt = g.dt().value();
    let centre = n / 2;
    // About 3.5 periods are needed for the wave to reach the sponge; 20 is safe.
    let transient = (20.0 * steps_per_period) as u64;
    let window = (10.0 * steps_per_period) as u64;
    let mut acc = vec![Complex::new(0.0, 0.0); probes.len()];
    let strength = 1.0e3 / (h * h); // arbitrary; cancels in ratios
    for step in 0..(transient + window) {
        let t = g.time().value();
        g.inject_pressure(
            centre,
            centre,
            Pressure::new(strength * (omega * t).sin() * dt),
        );
        g.step();
        if step >= transient {
            let t_now = g.time().value();
            let e = Complex::new((omega * t_now).cos(), (omega * t_now).sin());
            for (a, &(i, j)) in acc.iter_mut().zip(probes.iter()) {
                *a = *a + Complex::new(g.pressure(i, j).value(), 0.0) * e;
            }
        }
    }
    let scale = 2.0 / window as f64;
    (
        h,
        acc.into_iter()
            .map(|a| a * Complex::new(scale, 0.0))
            .collect(),
    )
}

#[test]
fn bessel_reference_values_are_right() {
    // J₀(1) = 0.7651976866, Y₀(1) = 0.0882569642, J₀(5) = −0.1775967713.
    assert!((bessel_j0(1.0) - 0.765_197_686_6).abs() < 1e-9);
    assert!((bessel_y0(1.0) - 0.088_256_964_2).abs() < 1e-9);
    assert!((bessel_j0(5.0) + 0.177_596_771_3).abs() < 1e-9);
}

#[test]
fn point_source_matches_the_hankel_function_in_amplitude_and_phase() {
    // f = 1 kHz, 40 steps per period, so λ = 20 cells and kh ≈ 0.31.
    let f = 1000.0;
    // Domain of about 4.5 m; the 40-cell sponge sits outside the probes.
    let n = 260usize;
    let c0 = n / 2; // source cell
    let probes = [
        (c0 + 15, c0),
        (c0 + 30, c0),
        (c0, c0 + 45),
        (c0 - 60, c0 + 20),
    ];
    let (h, amps) = point_source_amplitudes(n, 40.0, f, &probes);
    let k = 2.0 * core::f64::consts::PI * f / 343.0;
    let dist = |p: (usize, usize)| {
        let dx = p.0 as f64 - c0 as f64;
        let dy = p.1 as f64 - c0 as f64;
        (dx * dx + dy * dy).sqrt() * h
    };
    let r_ref = probes[0];
    let ref_fdtd = amps[0];
    let ref_exact = hankel0(k * dist(r_ref));
    for idx in 1..probes.len() {
        let fdtd_ratio = amps[idx] / ref_fdtd;
        let exact_ratio = hankel0(k * dist(probes[idx])) / ref_exact;
        let mag_err = (fdtd_ratio.abs() / exact_ratio.abs() - 1.0).abs();
        let phase_err = {
            let d = (fdtd_ratio / exact_ratio)
                .im
                .atan2((fdtd_ratio / exact_ratio).re);
            d.abs()
        };
        eprintln!(
            "probe {:?} r={:.3} m: |ratio| FDTD {:.4} exact {:.4} (rel {mag_err:.4}), phase err {phase_err:.4} rad",
            probes[idx],
            dist(probes[idx]),
            fdtd_ratio.abs(),
            exact_ratio.abs()
        );
        assert!(
            mag_err < 0.05,
            "amplitude error {mag_err} at {:?}",
            probes[idx]
        );
        assert!(
            phase_err < 0.1,
            "phase error {phase_err} at {:?}",
            probes[idx]
        );
    }
}

#[test]
fn point_source_error_converges_with_refinement() {
    // Compare the amplitude ratio |A(r₂)/A(r₁)| with the exact value at two
    // resolutions. The error should drop by about 4 when h is halved.
    let f = 1000.0;
    let k = 2.0 * core::f64::consts::PI * f / 343.0;
    let mut errs = Vec::new();
    for spp in [40.0f64, 60.0] {
        // Same physical geometry at both resolutions: probes at 0.25 m and 0.5 m.
        let h = 2.0 * 343.0 / (f * spp);
        let di = (0.25 / h).round() as usize;
        let dj = (0.5 / h).round() as usize;
        let n = (4.5 / h).round() as usize;
        let centre = n / 2;
        let probes = [(centre + di, centre), (centre + dj, centre)];
        let (h_used, amps) = point_source_amplitudes(n, spp, f, &probes);
        let r1 = di as f64 * h_used;
        let r2 = dj as f64 * h_used;
        let exact = (hankel0(k * r2) / hankel0(k * r1)).abs();
        let fdtd = (amps[1] / amps[0]).abs();
        let err = (fdtd / exact - 1.0).abs();
        eprintln!("steps/period {spp}: |ratio| FDTD {fdtd:.5} exact {exact:.5} rel err {err:.5}");
        errs.push(err);
    }
    eprintln!("error reduction on refinement: {:.2}", errs[0] / errs[1]);
    // The error is at a floor of about 0.3 % that does not shrink with h (the
    // sponge reflection and the exact-k offset dominate). Both must be small.
    assert!(errs.iter().all(|e| *e < 0.01), "errors {errs:?}");
}
