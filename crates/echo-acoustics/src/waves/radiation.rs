//! Radiation from point sources and apertures in free space.
//!
//! - Spherical wave: `p(r, t) = (P_ref · r_ref / r) cos(ω(t − r/c))` solves the
//!   free-space wave equation for `r > 0` (PH-17-001, T1), so the pressure falls
//!   as `1/r`.
//! - Two coherent point sources at `(±d/2, 0)`: the exact phasor sum of
//!   `e^{ikr}/r` gives the far-field fringes `cos²(π d sin θ / λ)`.
//! - Fraunhofer single slit of width `a`: `I/I₀ = sinc²β`, `β = π a sin θ / λ`.
//!   The numerical aperture integral is also provided as an independent check.
//!
//! Terms: PH-17-001, PH-17-009, PH-17-010, PH-17-012

use echo_core::units::{Dimensionless, Frequency, Length, Pressure, Time};

use super::Medium;

/// Pressure of a spherical wave from a point source at distance `r`.
///
/// `p_ref` is the amplitude at the reference distance `r_ref`. The result is
/// `p(r, t) = p_ref (r_ref / r) cos(ω (t − r/c))`, with `ω = 2π f`.
///
/// Terms: PH-17-001
pub fn spherical_wave_pressure(
    p_ref: Pressure<f64>,
    r_ref: Length<f64>,
    r: Length<f64>,
    medium: Medium,
    frequency: Frequency<f64>,
    t: Time<f64>,
) -> Pressure<f64> {
    let omega = 2.0 * core::f64::consts::PI * frequency.value();
    let rr = r.value();
    let phase = omega * (t.value() - rr / medium.c.value());
    Pressure::new(p_ref.value() * (r_ref.value() / rr) * phase.cos())
}

/// Intensity of two in-phase, equal point sources at `(±d/2, 0)`, relative to
/// the intensity of one of them alone at the same observation point.
///
/// The phasor sum `Σ e^{ik r_j}/r_j` is taken exactly with the true distances
/// `r_j` to the observation point `(x, y)`. Dividing by the single-source
/// intensity `1/R²` (with `R = √(x² + y²)`) and by 4 gives a value of 1 on the
/// axis in the far field. Nothing is approximated, so this is exact for any
/// observation point off the sources.
///
/// Terms: PH-17-010
pub fn two_source_intensity_ratio(
    separation: Length<f64>,
    wavelength: Length<f64>,
    x: Length<f64>,
    y: Length<f64>,
) -> Dimensionless<f64> {
    let d = separation.value();
    let k = 2.0 * core::f64::consts::PI / wavelength.value();
    let (xo, yo) = (x.value(), y.value());
    let big_r2 = xo * xo + yo * yo;
    let mut re = 0.0;
    let mut im = 0.0;
    for s in [-0.5 * d, 0.5 * d] {
        let r = ((xo - s).powi(2) + yo * yo).sqrt();
        let (sn, cs) = (k * r).sin_cos();
        re += cs / r;
        im += sn / r;
    }
    Dimensionless::new((re * re + im * im) * big_r2 / 4.0)
}

/// Fraunhofer single-slit intensity ratio `I/I₀ = (sin β / β)²`, with
/// `β = π a sin θ / λ`, `sin θ` given as a dimensionless value.
///
/// Terms: PH-17-009
pub fn slit_intensity_ratio(
    width: Length<f64>,
    wavelength: Length<f64>,
    sin_theta: Dimensionless<f64>,
) -> Dimensionless<f64> {
    let beta = core::f64::consts::PI * width.value() * sin_theta.value() / wavelength.value();
    let s = if beta.abs() < 1e-12 {
        1.0
    } else {
        beta.sin() / beta
    };
    Dimensionless::new(s * s)
}

/// Single-slit intensity ratio from the midpoint-rule integral of the aperture
/// phasor `(1/a) ∫_{−a/2}^{a/2} e^{i k x sin θ} dx`. This is independent of the
/// closed form in [`slit_intensity_ratio`].
///
/// Terms: PH-17-009
pub fn slit_intensity_numeric(
    width: Length<f64>,
    wavelength: Length<f64>,
    sin_theta: Dimensionless<f64>,
    samples: usize,
) -> Dimensionless<f64> {
    let a = width.value();
    let k = 2.0 * core::f64::consts::PI / wavelength.value();
    let s = sin_theta.value();
    let n = samples.max(1);
    let mut re = 0.0;
    let mut im = 0.0;
    for m in 0..n {
        let x = -0.5 * a + (m as f64 + 0.5) * a / n as f64;
        let (sn, cs) = (k * x * s).sin_cos();
        re += cs;
        im += sn;
    }
    let (re, im) = (re / n as f64, im / n as f64);
    Dimensionless::new(re * re + im * im)
}
