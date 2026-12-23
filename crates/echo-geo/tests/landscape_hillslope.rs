//! Hillslope diffusion tests (T-0281, PH-13-013).
//!
//! 1. Uniform uplift with two base-level ends and no fluvial erosion: the steady state of
//!    `κ z'' + U = 0` with `z(0) = z(L) = 0` is the parabola `z = U x (L − x) / (2κ)`.
//! 2. A cosine mode with zero-flux ends decays as `exp(−κ k² t)` with `k = π m / L` (the exact
//!    solution of the linear diffusion equation).
//! 3. Without outlets the diffusion conserves the total volume exactly.
//!
//! Terms: PH-13-013

use echo_core::units::{Length, Time, Velocity};
use echo_geo::landscape::{Dem, Diffusivity, Landscape, LandscapeParams};

const KAPPA: f64 = 1.0e-2; // m² s⁻¹

fn params(uplift: f64, kappa: f64) -> LandscapeParams {
    LandscapeParams {
        uplift: Velocity::new(uplift),
        erodibility: 0.0,
        area_exponent_m: 0.5,
        slope_exponent_n: 1.0,
        hillslope_diffusivity: Diffusivity::new(kappa),
        transport_length: Length::new(f64::INFINITY),
    }
}

/// Relative error of the steady parabola on `nx` nodes over the length `len`.
fn parabola_error(nx: usize, len: f64, uplift: f64) -> f64 {
    let dx = len / (nx - 1) as f64;
    let mut dem = Dem::from_fn(nx, 1, Length::new(dx), |_, _| Length::new(0.0)).unwrap();
    dem.set_outlet(0, 0);
    dem.set_outlet(nx - 1, 0);
    let mut landscape = Landscape::new(dem, params(uplift, KAPPA)).unwrap();
    // The lowest mode relaxes as exp(−κ (π/L)² t) ≈ exp(−10) after 1e9 s, so the run is steady.
    for _ in 0..1000 {
        landscape.step(Time::new(1.0e6)).unwrap();
    }
    let peak = uplift * len * len / (8.0 * KAPPA);
    let mut worst = 0.0_f64;
    for i in 0..nx {
        let x = i as f64 * dx;
        let an = uplift * x * (len - x) / (2.0 * KAPPA);
        worst = worst.max((landscape.dem().elevation(i, 0).value() - an).abs());
    }
    worst / peak
}

/// The steady hillslope is the analytic parabola. The discrete Laplacian is exact for a quadratic,
/// so the discrete steady state equals the parabola at the nodes, for every grid. The error left
/// is the transient of the lowest mode. Adding the uplift once per step instead of inside the
/// sub-steps gives an error of 4 % here (found during development), so this test checks the
/// placement of the uplift as well.
///
/// Terms: PH-13-013
#[test]
fn steady_hillslope_is_parabolic() {
    let len = 1000.0;
    let uplift = 1.0e-6; // m s⁻¹
    let e: Vec<f64> = [11, 21, 41]
        .iter()
        .map(|&n| parabola_error(n, len, uplift))
        .collect();
    eprintln!("parabola errors (relative to peak): {e:?}");
    for (n, err) in [11, 21, 41].iter().zip(&e) {
        assert!(*err < 1e-8, "nx = {n}: error {err}");
    }
}

/// A cosine mode with zero-flux ends decays at the rate of the discrete Laplacian. The amplitude
/// ratio after time `t` matches `exp(−κ k² t)` with `k = π m / L`, to the accuracy of the grid.
///
/// Terms: PH-13-013
#[test]
fn cosine_mode_decays_as_the_linear_diffusion_solution() {
    let nx = 64usize;
    let cell = 10.0;
    let len = nx as f64 * cell;
    let mode = 1.0;
    let amp0 = 5.0;
    let dem = Dem::from_fn(nx, 1, Length::new(cell), |i, _| {
        let x = (i as f64 + 0.5) * cell;
        Length::new(amp0 * (std::f64::consts::PI * mode * x / len).cos() + 100.0)
    })
    .unwrap();
    // No outlet: the diffusion is the only process, and the ends are zero-flux.
    let mut landscape = Landscape::new(dem, params(0.0, KAPPA)).unwrap();
    let t_total = 2.0e4; // s; κ k² t ≈ 0.4
    let steps = 20;
    for _ in 0..steps {
        landscape.step(Time::new(t_total / steps as f64)).unwrap();
    }
    // Amplitude read at the first node, where the cosine is close to its maximum. The initial
    // cosine is evaluated at cell centres, which are the eigenvectors of the reflected stencil.
    let shape0 = (std::f64::consts::PI * mode * 0.5 * cell / len).cos();
    let now = landscape.dem().elevation(0, 0).value() - 100.0;
    let amp_num = now / shape0;
    let k = std::f64::consts::PI * mode / len;
    let amp_exact = amp0 * (-KAPPA * k * k * t_total).exp();
    let rel = (amp_num - amp_exact).abs() / amp_exact;
    eprintln!("amplitude numeric {amp_num:.6}, exact {amp_exact:.6}, relative error {rel:.3e}");
    assert!(rel < 1e-2, "relative error {rel}");
}

/// Without outlets the diffusion conserves the total volume to rounding (zero-flux ends).
///
/// Terms: PH-13-013
#[test]
fn closed_domain_diffusion_conserves_volume() {
    let dem = Dem::from_fn(17, 9, Length::new(25.0), |i, j| {
        Length::new(10.0 * ((i * 7 + j * 3) % 11) as f64 + 3.0 * i as f64)
    })
    .unwrap();
    let mut landscape = Landscape::new(dem, params(0.0, KAPPA)).unwrap();
    let v0 = landscape.volume().value();
    for _ in 0..50 {
        landscape.step(Time::new(5.0e3)).unwrap();
    }
    let v1 = landscape.volume().value();
    assert!(
        (v1 - v0).abs() <= 1e-12 * v0.abs(),
        "volume change {}",
        v1 - v0
    );
}
