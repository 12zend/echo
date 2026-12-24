//! Eddy currents in a conducting plate and a solid cylinder in an alternating
//! axial field, and the induction-heating power they deposit.
//!
//! Quasi-static diffusion, `∇²H = jωμσ H` with the `e^{jωt}` convention, so
//! `κ² = jωμσ`, `κ = (1 + j)/δ`, and `δ = √(2/(ωμσ))` is the skin depth.
//! `H₀` is a peak amplitude. The time-averaged Joule power is
//! `P = ½ ∫ σ|E|² dV` with `E = J/σ`.
//!
//! Closed forms (each derived by a Poynting or Bessel identity, and checked
//! against quadrature in the tests):
//!
//! - Plate, both faces: `P/A = (|H₀|²/σ) · Re(κ tanh κa)`. This follows from
//!   `∫|H′|² dx = 2 Re(H′(a) H₀*)` with `Re κ² = 0`.
//! - Cylinder, per unit length: `P/ℓ = −(π a |H₀|²/σ) · Re[ζ J₁(ζa)/J₀(ζa)]`,
//!   with `ζ = conj(κ) = (1 − j)/δ`. The field `H(r) = H₀ J₀(ζr)/J₀(ζa)` solves
//!   `H″ + H′/r = κ²H`, because `ζ² = −κ²`. Using `J₀(κr)` instead would be wrong.
//!
//! Limits: a thin plate gives `σω²μ²H₀²a³/3`, a thick one `|H₀|²/(σδ)`
//! (both faces). A thin cylinder gives `πσω²μ²H₀²a⁴/16`, a thick one `πa|H₀|²/(σδ)`.
//! In the thin limits `Re κ² = 0`, so the first real correction is of order
//! `(a/δ)⁴`, not `(a/δ)²`.
//!
//! Terms: PH-07-016, PH-07-036, PH-07-038

use echo_core::units::{Frequency, Length};

use super::bessel::{j0, j1};
use super::complex::Complex;
use super::{
    CircuitError, Conductivity, MagneticFieldStrength, PowerPerLength, SurfacePowerDensity,
};
use crate::plasma::constants::MU_0;

/// Largest `|Re(κa)|` for which `e^{κa}` stays finite in `f64`.
const MAX_REAL_ARGUMENT: f64 = 300.0;

fn material(
    sigma: Conductivity<f64>,
    omega: Frequency<f64>,
    mu_r: f64,
) -> Result<(f64, f64), CircuitError> {
    let s = sigma.value();
    let w = omega.value();
    if !(s > 0.0 && s.is_finite()) {
        return Err(CircuitError::InvalidParameter(
            "conductivity must be positive",
        ));
    }
    if !(w > 0.0 && w.is_finite()) {
        return Err(CircuitError::InvalidParameter(
            "angular frequency must be positive",
        ));
    }
    if !(mu_r >= 1.0 && mu_r.is_finite()) {
        return Err(CircuitError::InvalidParameter(
            "relative permeability must be at least 1",
        ));
    }
    Ok((s, MU_0 * mu_r * w))
}

/// Propagation constant `κ = √(jωμσ) = (1 + j)/δ` (1/m).
///
/// Terms: PH-07-036
pub fn propagation_constant(
    sigma: Conductivity<f64>,
    omega: Frequency<f64>,
    mu_r: f64,
) -> Result<Complex, CircuitError> {
    let (s, wmu) = material(sigma, omega, mu_r)?;
    // ωμ is folded into `wmu`; σ multiplies it.
    Ok(Complex::new(0.0, wmu * s).sqrt())
}

/// Skin depth `δ = √(2/(ωμσ))`.
///
/// Terms: PH-07-016, PH-07-038
pub fn skin_depth(
    sigma: Conductivity<f64>,
    omega: Frequency<f64>,
    mu_r: f64,
) -> Result<Length<f64>, CircuitError> {
    let (s, wmu) = material(sigma, omega, mu_r)?;
    Ok(Length::new((2.0 / (wmu * s)).sqrt()))
}

fn exp_checked(z: Complex) -> Result<Complex, CircuitError> {
    if z.re.abs() > MAX_REAL_ARGUMENT {
        return Err(CircuitError::OutOfRange(
            "Re(κa) too large for the closed form",
        ));
    }
    Ok(z.exp())
}

fn cosh(z: Complex) -> Result<Complex, CircuitError> {
    Ok((exp_checked(z)? + exp_checked(-z)?).scale(0.5))
}

fn sinh(z: Complex) -> Result<Complex, CircuitError> {
    Ok((exp_checked(z)? - exp_checked(-z)?).scale(0.5))
}

fn tanh(z: Complex) -> Result<Complex, CircuitError> {
    Ok(sinh(z)? / cosh(z)?)
}

fn check_amplitude(h0: MagneticFieldStrength<f64>) -> Result<f64, CircuitError> {
    let h = h0.value();
    if h.is_finite() && h >= 0.0 {
        Ok(h)
    } else {
        Err(CircuitError::InvalidParameter(
            "field amplitude must be non-negative",
        ))
    }
}

/// Time-averaged Joule power per unit area of a plate of half-thickness `a`
/// in a peak tangential field `H₀` on both faces, `(|H₀|²/σ) Re(κ tanh κa)`.
///
/// Terms: PH-07-016, PH-07-036
pub fn plate_surface_power(
    h0: MagneticFieldStrength<f64>,
    half_thickness: Length<f64>,
    sigma: Conductivity<f64>,
    omega: Frequency<f64>,
    mu_r: f64,
) -> Result<SurfacePowerDensity<f64>, CircuitError> {
    let h = check_amplitude(h0)?;
    let a = half_thickness.value();
    if !(a > 0.0 && a.is_finite()) {
        return Err(CircuitError::InvalidParameter(
            "half-thickness must be positive",
        ));
    }
    let kappa = propagation_constant(sigma, omega, mu_r)?;
    let ka = kappa.scale(a);
    let p = tanh(ka)? * kappa;
    Ok(SurfacePowerDensity::new(h * h / sigma.value() * p.re))
}

/// Magnitude of the eddy-current density `J(x) = dH/dx` in a plate with
/// `H = H₀ cosh(κx)/cosh(κa)`, for `|x| ≤ a`. Units A m⁻² (complex amplitude).
///
/// Terms: PH-07-016
pub fn plate_current_density(
    h0: MagneticFieldStrength<f64>,
    half_thickness: Length<f64>,
    sigma: Conductivity<f64>,
    omega: Frequency<f64>,
    mu_r: f64,
    x: Length<f64>,
) -> Result<Complex, CircuitError> {
    let h = check_amplitude(h0)?;
    let a = half_thickness.value();
    let kappa = propagation_constant(sigma, omega, mu_r)?;
    let x = x.value();
    if !(a > 0.0 && x.abs() <= a * (1.0 + 1e-12)) {
        return Err(CircuitError::OutOfRange("position outside the plate"));
    }
    Ok(kappa.scale(h) * sinh(kappa.scale(x))? / cosh(kappa.scale(a))?)
}

/// Time-averaged Joule power per unit length of a solid cylinder of radius `a`
/// in a peak axial field `H₀` at its surface.
///
/// Terms: PH-07-016, PH-07-036
pub fn cylinder_power_per_length(
    h0: MagneticFieldStrength<f64>,
    radius: Length<f64>,
    sigma: Conductivity<f64>,
    omega: Frequency<f64>,
    mu_r: f64,
) -> Result<PowerPerLength<f64>, CircuitError> {
    let h = check_amplitude(h0)?;
    let a = radius.value();
    if !(a > 0.0 && a.is_finite()) {
        return Err(CircuitError::InvalidParameter("radius must be positive"));
    }
    let zeta = propagation_constant(sigma, omega, mu_r)?.conj();
    let z = zeta.scale(a);
    let ratio = zeta * j1(z)? / j0(z)?;
    let p = -(std::f64::consts::PI * a * h * h / sigma.value()) * ratio.re;
    Ok(PowerPerLength::new(p))
}

/// Magnitude of the eddy-current density `J(r) = −dH/dr = H₀ κ J₁(κr)/J₀(κa)`
/// in a cylinder, for `0 ≤ r ≤ a`. Units A m⁻² (complex amplitude).
///
/// Terms: PH-07-016
pub fn cylinder_current_density(
    h0: MagneticFieldStrength<f64>,
    radius: Length<f64>,
    sigma: Conductivity<f64>,
    omega: Frequency<f64>,
    mu_r: f64,
    r: Length<f64>,
) -> Result<Complex, CircuitError> {
    let h = check_amplitude(h0)?;
    let a = radius.value();
    let rr = r.value();
    if !(a > 0.0 && (0.0..=a * (1.0 + 1e-12)).contains(&rr)) {
        return Err(CircuitError::OutOfRange("radius outside the cylinder"));
    }
    // H(r) = H₀ J₀(ζr)/J₀(ζa) with ζ = conj(κ), since ζ² = −κ² and ∇²H = κ²H.
    let zeta = propagation_constant(sigma, omega, mu_r)?.conj();
    let num = zeta.scale(h) * j1(zeta.scale(rr))?;
    Ok(num / j0(zeta.scale(a))?)
}
