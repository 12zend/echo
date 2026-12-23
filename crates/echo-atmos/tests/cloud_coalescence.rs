//! Collision-coalescence checks for `echo_atmos::cloud::coalescence` with Golovin's kernel
//! K = a (m₁ + m₂).
//!
//! Analytic results used (Golovin 1963; unverified against the text, derived here):
//!
//! - the mass M is conserved, and dN/dt = −a M N, so N(t) = N(0) exp(−a M t);
//! - in the continuum d M₂/dt = 2 a M M₂, so M₂(t) = M₂(0) exp(2 a M t).
//!
//! The discrete scheme conserves mass exactly, so the number law holds for the discrete
//! spectrum to the time-integration error. The second moment is compared with bin
//! refinement, since the discrete collision source has a binning error.
//!
//! Only moments are compared with analytic results here; the full Golovin spectrum is
//! not reproduced (not in the source text available to this work).
//!
//! Terms: PH-09-018

use echo_atmos::cloud::NumberDensity;
use echo_atmos::cloud::coalescence::{BinnedSpectrum, GolovinKernel, MassGrid, MassKernelRate};
use echo_core::units::{Dimensionless, Mass, Time};

/// Initial number density N₀ = 10⁸ m⁻³ and mean drop mass x̄ = 4 × 10⁻¹² kg (≈ 10 µm
/// radius). The time scale is set by a M₀ = 1 s⁻¹ (t_c = 1 s).
const N0: f64 = 1.0e8;
const XBAR: f64 = 4.0e-12;

/// Builds the grid and the exponential initial spectrum (exact bin integrals of
/// N₀/x̄ e^{−x/x̄} over each bin). Returns the spectrum and the rate a for a M₀ = 1 s⁻¹.
fn initial(ratio: f64, bins: usize) -> (BinnedSpectrum, GolovinKernel) {
    let grid =
        MassGrid::geometric(Mass::new(1e-16), Dimensionless::new(ratio), bins).expect("grid");
    let masses = grid.masses();
    let edges_sqrt = ratio.sqrt();
    let numbers: Vec<NumberDensity> = masses
        .iter()
        .enumerate()
        .map(|(k, m)| {
            let x = m.value();
            let lo = if k == 0 { 0.0 } else { x / edges_sqrt };
            let hi = x * edges_sqrt;
            let n = N0 * ((-lo / XBAR).exp() - (-hi / XBAR).exp());
            NumberDensity::new(n)
        })
        .collect();
    let spectrum = BinnedSpectrum::new(grid, &numbers).expect("spectrum");
    let m0 = spectrum.total_mass().value();
    // a M₀ = 1 s⁻¹ with the discrete initial mass.
    let kernel = GolovinKernel {
        rate: MassKernelRate::new(1.0 / m0),
    };
    (spectrum, kernel)
}

#[test]
fn number_follows_the_exact_golovin_law() {
    let (mut s, kernel) = initial(2.0_f64.sqrt(), 67);
    let m0 = s.total_mass().value();
    let n0 = s.total_number().value();
    let a = kernel.rate.value();
    // Window of 0.3 s (= 0.3 t_c). The collisions feed the tail at about one bin per
    // 0.01 s, so the grid top is reached near 0.4 s; the window is a stated limit.
    let dt = 0.01;
    let mut t = 0.0;
    let mut max_rel: f64 = 0.0;
    for _ in 0..30 {
        s.step_rk4(&kernel, Time::new(dt)).expect("step");
        t += dt;
        let exact = n0 * (-a * m0 * t).exp();
        max_rel = max_rel.max((s.total_number().value() - exact).abs() / exact);
    }
    assert!(max_rel < 1e-7, "max relative error of N(t) = {max_rel}");
}

#[test]
fn total_mass_is_conserved_to_rounding() {
    let (mut s, kernel) = initial(2.0_f64.sqrt(), 67);
    let m0 = s.total_mass().value();
    for _ in 0..30 {
        s.step_rk4(&kernel, Time::new(0.01)).expect("step");
    }
    let rel = (s.total_mass().value() - m0).abs() / m0;
    assert!(rel < 1e-12, "relative mass change = {rel}");
}

#[test]
fn second_moment_follows_the_growth_law_and_converges_with_bins() {
    // Compare M₂(t)/M₂(0) with exp(2 a M t) at t = 0.3 s, for two grid refinements.
    let run = |ratio: f64, bins: usize| -> f64 {
        let (mut s, kernel) = initial(ratio, bins);
        let m0 = s.total_mass().value();
        let a = kernel.rate.value();
        let m2_0 = s.second_mass_moment().value();
        let dt = 0.002;
        for _ in 0..150 {
            s.step_rk4(&kernel, Time::new(dt)).expect("step");
        }
        let ratio_num = s.second_mass_moment().value() / m2_0;
        let ratio_exact = (2.0 * a * m0 * 0.3).exp();
        (ratio_num - ratio_exact).abs() / ratio_exact
    };
    // Both grids span 10⁻¹⁶ kg to about 8.6 × 10⁻⁷ kg (≈ 2000 x̄, far above the populated
    // range), so no merged drop leaves the grid.
    let coarse = run(2.0_f64.sqrt(), 67);
    let fine = run(2.0_f64.powf(0.25), 133);
    assert!(
        fine < coarse,
        "refinement must reduce the error: {coarse} → {fine}"
    );
    assert!(fine < 0.02, "fine-grid relative error of M₂(1 s) = {fine}");
}

#[test]
fn golovin_kernel_is_symmetric_and_linear_in_the_masses() {
    // K(m₁, m₂) = K(m₂, m₁) = a (m₁ + m₂): checks the trait implementation.
    use echo_atmos::cloud::coalescence::CollisionKernel;
    let k = GolovinKernel {
        rate: MassKernelRate::new(2.5),
    };
    let a = k.coefficient(Mass::new(1e-12), Mass::new(5e-12)).value();
    let b = k.coefficient(Mass::new(5e-12), Mass::new(1e-12)).value();
    assert_eq!(a, b);
    assert!((a - 2.5 * 6e-12).abs() < 1e-24);
}
