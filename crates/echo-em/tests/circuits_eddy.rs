//! Eddy currents: plate and solid cylinder in an alternating axial field.
//!
//! The closed forms (Poynting identity) are checked against quadrature of the
//! Joule integral built from the field profile, which uses a different route.
//! The thin and thick limits are the analytic ones. Bessel functions are checked
//! against tabulated values and the Bessel ODE.
//!
//! Terms: PH-07-016, PH-07-036, PH-07-038

use core::f64::consts::PI;

use echo_core::units::{Frequency, Length};
use echo_em::circuits::bessel::{j0, j1};
use echo_em::circuits::complex::Complex;
use echo_em::circuits::eddy::{
    cylinder_current_density, cylinder_power_per_length, plate_current_density,
    plate_surface_power, propagation_constant, skin_depth,
};
use echo_em::circuits::{Conductivity, MagneticFieldStrength};
use echo_em::plasma::constants::MU_0;

/// Annealed copper, 100 % IACS (IEC 60028), `σ = 5.80 × 10⁷ S m⁻¹`.
const SIGMA_CU: f64 = 5.80e7;

fn sigma(s: f64) -> Conductivity<f64> {
    Conductivity::new(s)
}

fn omega(f: f64) -> Frequency<f64> {
    Frequency::new(2.0 * PI * f)
}

/// Simpson's rule on `[lo, hi]` with `n` intervals (`n` even).
fn simpson(lo: f64, hi: f64, n: usize, f: impl Fn(f64) -> f64) -> f64 {
    assert!(n % 2 == 0);
    let h = (hi - lo) / n as f64;
    let mut s = f(lo) + f(hi);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        s += w * f(lo + i as f64 * h);
    }
    s * h / 3.0
}

#[test]
fn bessel_functions_match_tabulated_values() {
    // J₀(jx) = I₀(x): I₀(1) = 1.2660658777520084 (A&S Table 9.8).
    let i0_1 = j0(Complex::new(0.0, 1.0)).unwrap();
    assert!(
        (i0_1.re - 1.266_065_877_752_008_4).abs() < 1e-12,
        "I0(1) = {}",
        i0_1.re
    );
    assert!(i0_1.im.abs() < 1e-14);
    // First zeros: j₀,₁ = 2.404825557695773 and j₁,₁ = 3.8317059702075123.
    assert!(j0(Complex::real(2.404_825_557_695_773)).unwrap().abs() < 1e-12);
    assert!(j1(Complex::real(3.831_705_970_207_512)).unwrap().abs() < 1e-12);
}

#[test]
fn bessel_derivative_identity_holds_for_complex_argument() {
    // d/dz J₀(z) = −J₁(z), checked by a central difference at a complex point.
    let z = Complex::new(0.7, 0.4);
    let h = 1e-5;
    let dz = Complex::real(h);
    let num = (j0(z + dz).unwrap() - j0(z - dz).unwrap()).scale(0.5 / h);
    let exact = -j1(z).unwrap();
    assert!(
        (num - exact).abs() < 1e-8,
        "difference {:.3e}",
        (num - exact).abs()
    );
}

#[test]
fn cylinder_field_satisfies_the_diffusion_equation() {
    // ∇²H = κ²H with κ² = jωμσ. The radial solution is H = J₀(ζr), ζ = conj(κ), since ζ² = −κ².
    // The residual is checked with central differences.
    let kappa = propagation_constant(sigma(SIGMA_CU), omega(10_000.0), 1.0).unwrap();
    let zeta = kappa.conj();
    let h_of = |r: f64| j0(zeta.scale(r)).unwrap();
    for r in [0.3e-3, 0.6e-3] {
        let dr = 1e-7;
        let hp = h_of(r + dr);
        let h0 = h_of(r);
        let hm = h_of(r - dr);
        let d1 = (hp - hm).scale(0.5 / dr);
        let d2 = (hp - h0.scale(2.0) + hm).scale(1.0 / (dr * dr));
        let residual = d2 + d1.scale(1.0 / r) - kappa * kappa * h0;
        let scale = (kappa * kappa * h0).abs();
        assert!(
            residual.abs() / scale < 1e-5,
            "r = {r}: residual {:.3e}",
            residual.abs() / scale
        );
    }
}

#[test]
fn skin_depth_has_the_textbook_value_and_scales_as_inverse_root_f() {
    // Copper at 10 kHz: δ = 1/√(π f μ₀ σ) = 0.661 mm.
    let d = skin_depth(sigma(SIGMA_CU), omega(10_000.0), 1.0)
        .unwrap()
        .value();
    let closed = 1.0 / (PI * 10_000.0 * MU_0 * SIGMA_CU).sqrt();
    assert!(((d - closed) / closed).abs() < 1e-12);
    assert!((d - 0.661e-3).abs() < 1e-6, "δ = {d:.6e} m");
    // Aluminium (ρ = 2.65 × 10⁻⁸ Ω m) at 50 Hz: δ = 11.59 mm.
    let al = skin_depth(sigma(1.0 / 2.65e-8), omega(50.0), 1.0)
        .unwrap()
        .value();
    assert!((al - 11.59e-3).abs() < 1e-5, "δ_Al = {al:.6e} m");
    // Four times the frequency halves the depth.
    let d4 = skin_depth(sigma(SIGMA_CU), omega(40_000.0), 1.0)
        .unwrap()
        .value();
    assert!(((d / d4) - 2.0).abs() < 1e-12);
}

#[test]
fn propagation_constant_is_one_plus_j_over_delta() {
    let w = omega(10_000.0);
    let kappa = propagation_constant(sigma(SIGMA_CU), w, 1.0).unwrap();
    let delta = skin_depth(sigma(SIGMA_CU), w, 1.0).unwrap().value();
    assert!((kappa.re - 1.0 / delta).abs() < 1e-9 * kappa.re);
    assert!((kappa.im - 1.0 / delta).abs() < 1e-9 * kappa.im);
    // κ² = jωμσ.
    let k2 = kappa * kappa;
    let target = Complex::new(0.0, w.value() * MU_0 * SIGMA_CU);
    assert!((k2 - target).abs() < 1e-9 * target.abs());
}

#[test]
fn plate_poynting_closed_form_equals_joule_quadrature() {
    // Both faces. Joule: P = (1/2σ) ∫_{−a}^{a} |J(x)|² dx, with J = dH/dx from the profile.
    let h0 = 1000.0;
    let f = 2000.0;
    let s = SIGMA_CU;
    let delta = skin_depth(sigma(s), omega(f), 1.0).unwrap().value();
    for ratio in [0.1, 1.0, 3.0] {
        let a = ratio * delta;
        let closed = plate_surface_power(
            MagneticFieldStrength::new(h0),
            Length::new(a),
            sigma(s),
            omega(f),
            1.0,
        )
        .unwrap()
        .value();
        let joule = simpson(-a, a, 4000, |x| {
            plate_current_density(
                MagneticFieldStrength::new(h0),
                Length::new(a),
                sigma(s),
                omega(f),
                1.0,
                Length::new(x),
            )
            .unwrap()
            .norm_sqr()
        }) / (2.0 * s);
        let err = ((closed - joule) / joule).abs();
        assert!(
            err < 1e-7,
            "a/δ = {ratio}: closed {closed:.6e}, quadrature {joule:.6e}, error {err:.3e}"
        );
    }
}

#[test]
fn plate_thin_and_thick_limits() {
    let h0 = 1000.0;
    let f = 50.0;
    let s = SIGMA_CU;
    let w = omega(f).value();
    let delta = skin_depth(sigma(s), omega(f), 1.0).unwrap().value();

    // Thin: P/A → σ ω² μ² H₀² a³ / 3 (correction O((a/δ)²)). Error must fall as (a/δ)².
    let thin_err = |ratio: f64| {
        let a = ratio * delta;
        let p = plate_surface_power(
            MagneticFieldStrength::new(h0),
            Length::new(a),
            sigma(s),
            omega(f),
            1.0,
        )
        .unwrap()
        .value();
        let limit = s * w * w * MU_0 * MU_0 * h0 * h0 * a.powi(3) / 3.0;
        (p - limit).abs() / limit
    };
    let e1 = thin_err(0.02);
    let e2 = thin_err(0.01);
    assert!(e2 < 1e-6, "thin limit error {e2:.3e}");
    // Re κ² = 0, so the first real correction is (κa)⁴ ∝ (a/δ)⁴.
    let order = (e1 / e2).log2();
    assert!((order - 4.0).abs() < 0.2, "thin-limit order {order:.3}");

    // Thick (a ≫ δ): P/A → 2 · |H₀|²/(2σδ) = |H₀|²/(σδ).
    let a = 8.0 * delta;
    let p = plate_surface_power(
        MagneticFieldStrength::new(h0),
        Length::new(a),
        sigma(s),
        omega(f),
        1.0,
    )
    .unwrap()
    .value();
    let limit = h0 * h0 / (s * delta);
    assert!(
        ((p - limit) / limit).abs() < 1e-6,
        "thick limit: {p:.6e} vs {limit:.6e}"
    );
}

#[test]
fn cylinder_poynting_closed_form_equals_joule_quadrature() {
    // P/ℓ = (π/σ) ∫₀^a |J(r)|² r dr, with J = −dH/dr from the Bessel profile.
    let h0 = 500.0;
    let f = 20_000.0;
    let s = SIGMA_CU;
    let delta = skin_depth(sigma(s), omega(f), 1.0).unwrap().value();
    for ratio in [0.3, 1.0, 3.0] {
        let a = ratio * delta;
        let closed = cylinder_power_per_length(
            MagneticFieldStrength::new(h0),
            Length::new(a),
            sigma(s),
            omega(f),
            1.0,
        )
        .unwrap()
        .value();
        let joule = PI / s
            * simpson(0.0, a, 4000, |r| {
                let j = cylinder_current_density(
                    MagneticFieldStrength::new(h0),
                    Length::new(a),
                    sigma(s),
                    omega(f),
                    1.0,
                    Length::new(r),
                )
                .unwrap();
                j.norm_sqr() * r
            });
        let err = ((closed - joule) / joule).abs();
        assert!(
            err < 1e-7,
            "a/δ = {ratio}: closed {closed:.6e}, quadrature {joule:.6e}, error {err:.3e}"
        );
    }
}

#[test]
fn cylinder_thin_and_thick_limits() {
    let h0 = 500.0;
    let f = 50.0;
    let s = SIGMA_CU;
    let w = omega(f).value();
    let delta = skin_depth(sigma(s), omega(f), 1.0).unwrap().value();

    // Thin: P/ℓ → π σ ω² μ² H₀² a⁴ / 16, error ∝ (a/δ)².
    let thin_err = |ratio: f64| {
        let a = ratio * delta;
        let p = cylinder_power_per_length(
            MagneticFieldStrength::new(h0),
            Length::new(a),
            sigma(s),
            omega(f),
            1.0,
        )
        .unwrap()
        .value();
        let limit = PI * s * w * w * MU_0 * MU_0 * h0 * h0 * a.powi(4) / 16.0;
        (p - limit).abs() / limit
    };
    let e1 = thin_err(0.05);
    let e2 = thin_err(0.025);
    let order = (e1 / e2).log2();
    assert!(e2 < 1e-6, "thin cylinder error {e2:.3e}");
    assert!((order - 4.0).abs() < 0.3, "thin-cylinder order {order:.3}");

    // Thick (a ≫ δ): P/ℓ → 2πa · |H₀|²/(2σδ) = π a |H₀|²/(σδ).
    // The thick limit is approached with a first correction of relative size −δ/(2a):
    // (P/P_limit − 1)·a/δ tends to −1/2. This is a measured trend, not checked against a textbook.
    let signed = |ratio: f64| {
        let a = ratio * delta;
        let p = cylinder_power_per_length(
            MagneticFieldStrength::new(h0),
            Length::new(a),
            sigma(s),
            omega(f),
            1.0,
        )
        .unwrap()
        .value();
        let limit = PI * a * h0 * h0 / (s * delta);
        p / limit - 1.0
    };
    // |κa| = √2·a/δ must stay within the Bessel series range (|z| ≤ 12), so a/δ ≤ 8.
    let t4 = signed(4.0);
    let t8 = signed(8.0);
    assert!(
        t4 < 0.0 && t8 < 0.0,
        "the first correction lowers the loss below the thick limit"
    );
    assert!(
        (t8 * 8.0 + 0.5).abs() < 0.03,
        "a/δ = 8: (P/P_limit − 1)·a/δ = {:.4}",
        t8 * 8.0
    );
    assert!(
        (t8 * 8.0 + 0.5).abs() < (t4 * 4.0 + 0.5).abs(),
        "the thick limit must be approached as a/δ grows"
    );
    // Beyond the series range the closed form is refused, not evaluated inaccurately.
    let refused = cylinder_power_per_length(
        MagneticFieldStrength::new(h0),
        Length::new(16.0 * delta),
        sigma(s),
        omega(f),
        1.0,
    );
    assert!(refused.is_err());
}
