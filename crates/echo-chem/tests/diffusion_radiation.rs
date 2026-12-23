//! Thermal radiation of soot: the Planck integral against σT⁴ (quadrature), the Stefan–Boltzmann
//! constant from the two radiation constants, the optically thin and thick limits of a uniform
//! path, and the second-order convergence of the path marching on a linear source (closed form).
//!
//! Test values (not from a source): T = 1500 K and 900 K for the exitance check (the card's
//! numbers, 2.87e5 and 3.72e4 W m⁻², are checked by the same quadrature), κ = 1 m⁻¹ and path
//! lengths 1e-6 m to 10 m for the limits.
//!
//! Terms: PH-12-009

use echo_chem::combustion::diffusion::radiation::{
    FIRST_RADIATION_CONSTANT, PathSegment, SECOND_RADIATION_CONSTANT, STEFAN_BOLTZMANN,
    SpectralEmission, blackbody_exitance, march, planck_spectral_radiance,
};
use echo_core::units::{InverseLength, Length, SpectralRadiance, Temperature};

/// `E = π ∫ I_b dλ` by the trapezoidal rule in `ln λ` (rapidly converging for this integrand).
fn exitance_by_quadrature(t: f64) -> f64 {
    let (ln_lo, ln_hi) = ((1.0e-8_f64).ln(), (1.0e-2_f64).ln());
    let n = 40_000;
    let h = (ln_hi - ln_lo) / n as f64;
    let mut sum = 0.0;
    for i in 0..=n {
        let lambda = (ln_lo + i as f64 * h).exp();
        let ib = planck_spectral_radiance(Length::new(lambda), Temperature::new(t))
            .expect("valid")
            .value();
        let w = if i == 0 || i == n { 0.5 } else { 1.0 };
        sum += w * ib * lambda; // dλ = λ d(ln λ)
    }
    std::f64::consts::PI * sum * h
}

/// The quadrature of the Planck spectral radiance reproduces `σ T⁴` at 1500 K and 900 K.
#[test]
fn planck_integral_reproduces_sigma_t4() {
    for &t in &[1500.0, 900.0] {
        let numeric = exitance_by_quadrature(t);
        let closed = blackbody_exitance(Temperature::new(t))
            .expect("valid")
            .value();
        assert!(
            (numeric - closed).abs() / closed < 1e-6,
            "T = {t}: quadrature {numeric}, σT⁴ {closed}"
        );
    }
    // The card values: 2.87e5 W m⁻² at 1500 K and 3.72e4 W m⁻² at 900 K.
    let e1500 = blackbody_exitance(Temperature::new(1500.0))
        .expect("valid")
        .value();
    let e900 = blackbody_exitance(Temperature::new(900.0))
        .expect("valid")
        .value();
    assert!(
        (e1500 - 2.87e5).abs() / 2.87e5 < 0.005,
        "E(1500 K) = {e1500}"
    );
    assert!((e900 - 3.72e4).abs() / 3.72e4 < 0.005, "E(900 K) = {e900}");
}

/// `σ = c₁ π⁴ / (15 c₂⁴)` follows from the Planck integral with `∫ x³/(eˣ − 1) dx = π⁴/15`.
#[test]
fn stefan_boltzmann_follows_from_the_radiation_constants() {
    let sigma = FIRST_RADIATION_CONSTANT * std::f64::consts::PI.powi(4)
        / (15.0 * SECOND_RADIATION_CONSTANT.powi(4));
    assert!(
        (sigma - STEFAN_BOLTZMANN).abs() / STEFAN_BOLTZMANN < 1e-6,
        "σ from c1, c2: {sigma}"
    );
}

fn segment(length: f64, kappa: f64, source: f64) -> PathSegment {
    // Emission j = κ S for a source function S.
    PathSegment {
        length: Length::new(length),
        absorption: InverseLength::new(kappa),
        emission: SpectralEmission::new(kappa * source),
    }
}

/// A uniform path with source `S = I_b` gives `I = I_b (1 − e^{−κL})` exactly, for thick and thin
/// paths and for the thin limit `I → κ L I_b`.
#[test]
fn uniform_path_matches_the_exact_attenuation_and_the_limits() {
    let ib = 2.5; // any source value (test input)
    for &(kl, tol) in &[(0.1, 1e-12), (1.0, 1e-12), (10.0, 1e-12)] {
        let i = march(SpectralRadiance::new(0.0), &[segment(kl, 1.0, ib)])
            .expect("valid")
            .value();
        let exact = ib * (1.0 - (-kl).exp());
        assert!((i - exact).abs() / exact < tol, "κL = {kl}: {i} vs {exact}");
    }
    // Thick: the emergent radiance is the source function.
    let thick = march(SpectralRadiance::new(0.0), &[segment(50.0, 1.0, ib)])
        .expect("valid")
        .value();
    assert!((thick - ib).abs() / ib < 1e-15);
    // Thin: I ≈ κ L I_b.
    let thin = march(SpectralRadiance::new(0.0), &[segment(1e-6, 1.0, ib)])
        .expect("valid")
        .value();
    assert!(
        (thin - 1e-6 * ib).abs() / (1e-6 * ib) < 1e-5,
        "thin limit {thin}"
    );
}

/// Linear source `S(s) = s` on a path of length `L` with `κ = 1`:
/// `I(L) = L − (1 − e^{−κL})/κ`. The midpoint marching converges at order two.
#[test]
fn linear_source_path_converges_at_order_two() {
    let (l, kappa) = (2.0_f64, 1.0_f64);
    let exact = l - (1.0 - (-kappa * l).exp()) / kappa;
    let run = |n: usize| {
        let ds = l / n as f64;
        let segs: Vec<PathSegment> = (0..n)
            .map(|i| {
                let s_mid = (i as f64 + 0.5) * ds;
                segment(ds, kappa, s_mid)
            })
            .collect();
        (march(SpectralRadiance::new(0.0), &segs)
            .expect("valid")
            .value()
            - exact)
            .abs()
    };
    let (e50, e100) = (run(50), run(100));
    let e400 = run(400);
    let ratio = e50 / e100;
    assert!(ratio > 3.5 && ratio < 4.5, "order ratio {ratio}");
    assert!(e400 < 1e-5, "error at 400 segments {e400}");
}
