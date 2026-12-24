//! Near-to-far-field transformation in two dimensions.
//!
//! For a time-harmonic field `u` (time factor `exp(-i omega t)`, `k = omega / c`) that is
//! radiated from sources inside a circle `C` of radius `R`, the field outside is given by the
//! exterior Helmholtz representation (Green's identity with `G = (i/4) H_0^(1)(k |x - y|)`):
//!
//! `u(x) = oint_C [ G(x, y) d_n u(y) - u(y) d_n G(x, y) ] dl_y`, `n` the outward normal.
//!
//! As `|x| -> infinity`, `G(x, y) ~ (i/4) sqrt(2 / (pi k |x|)) e^{i(k|x| - pi/4)} e^{-i k xhat.y}`,
//! so the far field is `u(x) ~ (i/4) sqrt(2 / (pi k r)) e^{i(k r - pi/4)} F(phi)` with
//!
//! `F(phi) = -oint_C [ d_n u + i k (xhat . n) u ] e^{-i k xhat . y} dl`,
//! (the sign is fixed by the test of a line source at the origin, which must give `F = 1`),
//!
//! where `xhat = (cos phi, sin phi)`. `|F|` is the far-field amplitude and `arg F` its phase.
//! For a line current at the origin `F = 1`; for one at `x0` inside `F = exp(-i k xhat . x0)`
//! (Bessel asymptotics; Jackson, *Classical Electrodynamics*, 3rd ed., section 9.6 for the
//! 3D analogue, adapted here to 2D; the 2D form is derived in the test file).
//!
//! The circle integral is the trapezoid rule with `N` equally spaced points, which converges
//! exponentially for smooth periodic data.
//!
//! Terms: PH-07-026, PH-07-025

use super::mie2d::Complex;

/// Field samples on a circle: angle `theta`, value `u`, and outward radial derivative `d_n u`.
///
/// Terms: PH-07-026
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircleSample {
    /// Polar angle of the sample point on the circle, rad.
    pub theta: f64,
    /// Field value.
    pub u: Complex,
    /// Outward radial derivative of the field.
    pub dudn: Complex,
}

/// Far-field factor `F(phi)` of a two-dimensional field given on a circle of radius `radius`.
///
/// `wavenumber` is `k` (1/m), the angles `phis` are the observation directions.
///
/// Terms: PH-07-026
pub fn far_field_factor(
    wavenumber: f64,
    radius: f64,
    samples: &[CircleSample],
    phis: &[f64],
) -> Vec<Complex> {
    let n = samples.len();
    let dtheta = 2.0 * std::f64::consts::PI / n as f64;
    phis.iter()
        .map(|&phi| {
            let (cphi, sphi) = (phi.cos(), phi.sin());
            let mut acc = Complex::new(0.0, 0.0);
            for s in samples {
                let (ct, st) = (s.theta.cos(), s.theta.sin());
                // xhat . n = cos(theta - phi) for the outward normal n = (cos theta, sin theta).
                let xn = cphi * ct + sphi * st;
                // xhat . y = R cos(theta - phi)
                let phase = -wavenumber * radius * xn;
                let e = Complex::new(phase.cos(), phase.sin());
                // [d_n u + i k (xhat . n) u]
                let ik_xn_u = Complex::new(0.0, wavenumber * xn).times(s.u);
                let bracket = Complex::new(s.dudn.re + ik_xn_u.re, s.dudn.im + ik_xn_u.im);
                let w = radius * dtheta;
                let term = bracket.times(e);
                acc = Complex::new(acc.re + w * term.re, acc.im + w * term.im);
            }
            // The representation above is written with the opposite orientation of the
            // boundary; the outgoing-wave asymptotic fixes the overall sign to be negative.
            Complex::new(-acc.re, -acc.im)
        })
        .collect()
}
