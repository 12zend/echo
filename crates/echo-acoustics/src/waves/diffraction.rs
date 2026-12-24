//! Diffraction by a rigid half-plane (Sommerfeld's exact solution) and the
//! empirical barrier insertion loss.
//!
//! Geometry: the screen is the ray `θ = 0` (`x > 0`, `y = 0`) with its edge at
//! the origin. A plane wave `e^{−ikr cos(θ−θ₀)}` of unit amplitude is incident
//! from the direction `θ₀`. Time dependence is `e^{−iωt}`. The rigid (Neumann)
//! screen gives the total field (Born & Wolf, *Principles of Optics*, §11.5 —
//! unverified: the section number and the formula were not checked against the book)
//!
//! `u = (e^{−iπ/4}/√π) [ e^{−ikr cos(θ−θ₀)} F(−√(2kr) cos((θ−θ₀)/2))
//!                    + e^{−ikr cos(θ+θ₀)} F(−√(2kr) cos((θ+θ₀)/2)) ]`,
//!
//! with the Fresnel-type integral `F(a) = ∫ₐ^∞ e^{iτ²} dτ`. The `+` sign is the
//! Neumann (rigid) screen. The `−` sign is the Dirichlet (soft) screen. The
//! Neumann form is checked numerically in the tests (normal derivative zero on
//! the screen).
//!
//! The geometric shadow boundary is `θ = θ₀ + π`, where `|u| → 1/2`.
//!
//! Terms: PH-17-009, PH-17-032

use core::f64::consts::PI;

use crate::waves::transfer::Complex;

/// Fresnel-type integral `F(a) = ∫ₐ^∞ e^{iτ²} dτ` for real `a`.
///
/// For `a < 6` the integral is computed by Simpson's rule on `[a, 6]` plus the
/// asymptotic tail at 6. For `a ≥ 6` the tail is the asymptotic series
/// `F(a) ≈ −e^{ia²} Σₙ (−1)ⁿ (2n−1)!! / ((2i)^{n+1} a^{2n+1})`.
///
/// Terms: PH-17-032
pub fn fresnel_tail(a: f64) -> Complex {
    if a >= 6.0 {
        asymptotic_tail(a)
    } else {
        let upper = 6.0;
        let n = 20_000usize;
        let h = (upper - a) / n as f64;
        let f = |t: f64| Complex::new((t * t).cos(), (t * t).sin());
        let mut sum = f(a) + f(upper);
        for k in 1..n {
            let t = a + k as f64 * h;
            let w = if k % 2 == 1 { 4.0 } else { 2.0 };
            sum = sum + f(t) * Complex::new(w, 0.0);
        }
        let integral = sum * Complex::new(h / 3.0, 0.0);
        integral + asymptotic_tail(upper)
    }
}

/// Asymptotic series for `∫ₐ^∞ e^{iτ²} dτ` (valid for large `a > 0`).
fn asymptotic_tail(a: f64) -> Complex {
    // Terms: −e^{ia²} Σ (2n−1)!! / ((2i)^{n+1} a^{2n+1}) (no alternating sign:
    // n = 0 gives i e^{ia²}/(2a), n = 1 gives +e^{ia²}/(4a³)).
    let mut series = Complex::new(0.0, 0.0);
    let mut double_fact = 1.0; // (2n−1)!!
    let two_i_inv = Complex::new(0.0, -0.5); // 1/(2i)
    let mut power = two_i_inv / Complex::new(a, 0.0); // (2i)^{−(n+1)} a^{−(2n+1)}
    for n in 0..12 {
        series = series + power * Complex::new(double_fact, 0.0);
        // Next term: (2n+1)!! = (2n−1)!!·(2n+1); the power gains 1/((2i) a²).
        double_fact *= (2 * n + 1) as f64;
        power = power * two_i_inv / Complex::new(a * a, 0.0);
    }
    let phase = Complex::new((a * a).cos(), (a * a).sin());
    Complex::new(-1.0, 0.0) * phase * series
}

/// Sommerfeld's Neumann (rigid screen) solution for a unit plane wave incident
/// from direction `θ₀` on the half-plane `θ = 0`. Returns the total field at
/// polar coordinates `(kr, θ)`, with `kr` the dimensionless distance times the
/// wavenumber.
///
/// Terms: PH-17-032
pub fn half_plane_neumann(kr: f64, theta: f64, theta0: f64) -> Complex {
    let s = (2.0 * kr).sqrt();
    let d = theta - theta0;
    let p = theta + theta0;
    let term1 = Complex::new((-kr * d.cos()).cos(), (-kr * d.cos()).sin())
        * fresnel_tail(-s * (0.5 * d).cos());
    let term2 = Complex::new((-kr * p.cos()).cos(), (-kr * p.cos()).sin())
        * fresnel_tail(-s * (0.5 * p).cos());
    let pref = Complex::new(
        (-0.25 * PI).cos() / PI.sqrt(),
        (-0.25 * PI).sin() / PI.sqrt(),
    );
    pref * (term1 + term2)
}

/// Empirical barrier insertion loss in dB as a function of the Fresnel number
/// `N = 2δ/λ`, from the curve-fit form `ΔL = 10 log₁₀(3 + 20N)` (the
/// Kurze–Anderson / Maekawa-type fit for a thin barrier).
///
/// Unverified: this form is quoted from memory of the literature. The source
/// text and its coefficients were not checked against the original.
///
/// Terms: PH-17-032
pub fn barrier_insertion_loss_db(fresnel_number: f64) -> f64 {
    10.0 * (3.0 + 20.0 * fresnel_number).log10()
}
