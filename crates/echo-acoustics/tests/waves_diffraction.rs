//! Rigid half-plane diffraction (Sommerfeld exact solution) and the empirical
//! barrier insertion loss.
//!
//! Reference values that do not use the implementation:
//! - `F(0) = (√π/2) e^{iπ/4}` and `F(−∞) = √π e^{iπ/4}` for the Fresnel integral,
//! - the Neumann condition (zero normal derivative on the rigid screen),
//! - the shadow boundary value `|u| = 1/2` (geometric theory of diffraction),
//! - the `(kr)^{−1/2}` decay of the diffracted cylindrical wave in the shadow,
//! - the Kurze–Anderson fit, compared with the exact value (reported, not claimed).
//!
//! Terms: PH-17-009, PH-17-032

use core::f64::consts::PI;

use echo_acoustics::waves::diffraction::{
    barrier_insertion_loss_db, fresnel_tail, half_plane_neumann,
};
use echo_acoustics::waves::transfer::Complex;

fn mag(z: Complex) -> f64 {
    z.abs()
}

#[test]
fn fresnel_integral_matches_closed_endpoint_values() {
    let quarter = Complex::new((PI / 4.0).cos(), (PI / 4.0).sin());
    let f0 = fresnel_tail(0.0);
    let s = PI.sqrt() / 2.0;
    let half_root_pi = Complex::new(s * quarter.re, s * quarter.im);
    assert!(
        (f0.re - half_root_pi.re).abs() < 1e-6 && (f0.im - half_root_pi.im).abs() < 1e-6,
        "F(0) = {f0:?}, expected {half_root_pi:?}"
    );
    // F(−6) ≈ √π e^{iπ/4} − F(6): the far-left limit, to the tail's size.
    let full = Complex::new(PI.sqrt() * quarter.re, PI.sqrt() * quarter.im);
    let left = fresnel_tail(-6.0);
    let far = fresnel_tail(6.0);
    assert!(
        ((left + far) - full).abs() < 1e-5,
        "F(−6)+F(6) − √π e^{{iπ/4}} = {:?}",
        (left + far) - full
    );
}

#[test]
fn neumann_condition_holds_on_the_screen() {
    // ∂u/∂θ at θ = 0 must vanish, so the normal derivative on the rigid screen is 0.
    let theta0 = PI / 2.0;
    for kr in [50.0, 200.0] {
        let eps = 1e-5;
        let up = half_plane_neumann(kr, eps, theta0);
        let um = half_plane_neumann(kr, -eps, theta0);
        let dudt = (up - um) * Complex::new(0.5 / eps, 0.0);
        let scale = kr * mag(half_plane_neumann(kr, 0.5, theta0));
        let rel = mag(dudt) / scale.max(1e-30);
        eprintln!("kr={kr}: |∂u/∂θ| / (kr |u|) at the screen = {rel:.2e}");
        assert!(rel < 1e-3, "normal derivative on the screen: {rel}");
    }
}

#[test]
fn shadow_boundary_has_half_the_incident_amplitude() {
    // The geometric shadow boundary is θ = θ₀ + π. There |u| → 1/2 as kr → ∞.
    let theta0 = PI / 2.0;
    let boundary = theta0 + PI;
    for kr in [100.0, 400.0, 1600.0] {
        let m = mag(half_plane_neumann(kr, boundary, theta0));
        eprintln!("kr={kr}: |u| on the shadow boundary = {m:.5}");
        assert!(
            (m - 0.5).abs() < 0.01 + 1.0 / kr.sqrt(),
            "kr={kr}: |u| = {m}"
        );
    }
}

#[test]
fn deep_shadow_decays_as_inverse_square_root_of_distance() {
    // In the shadow the field is the diffracted cylindrical wave, |u| ∝ (kr)^{−1/2}.
    let theta0 = PI / 2.0;
    let theta = 7.0 * PI / 4.0; // mid-shadow, well away from both boundaries
    let a = mag(half_plane_neumann(50.0, theta, theta0));
    let b = mag(half_plane_neumann(200.0, theta, theta0));
    let ratio = b / a;
    eprintln!("deep shadow |u|(kr=200)/|u|(kr=50) = {ratio:.5}, (1/4)^(1/2) = 0.5");
    assert!((ratio - 0.5).abs() < 0.01, "decay ratio {ratio}");
}

#[test]
fn kurze_anderson_fit_against_exact_insertion_loss() {
    // Insertion loss IL = −20 log₁₀|u| for a point in the shadow at angle θ.
    // Path difference δ = r(1 + cos(θ−θ₀)), Fresnel number N = 2δ/λ = kr(1+cos)/π.
    let theta0 = PI / 2.0;
    let theta = 7.0 * PI / 4.0;
    let mut worst: f64 = 0.0;
    for kr in [40.0, 80.0, 160.0, 320.0] {
        let exact_il = -20.0 * mag(half_plane_neumann(kr, theta, theta0)).log10();
        let n = kr * (1.0 + (theta - theta0).cos()) / PI;
        let fit = barrier_insertion_loss_db(n);
        let diff = fit - exact_il;
        worst = worst.max(diff.abs());
        eprintln!(
            "kr={kr} N={n:.2}: exact IL {exact_il:.2} dB, 10log10(3+20N) {fit:.2} dB, diff {diff:+.2} dB"
        );
    }
    // The fit is empirical. The test only checks that it stays within a few dB here.
    assert!(worst < 6.0, "fit differs by up to {worst} dB");
}
