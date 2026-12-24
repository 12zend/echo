//! Friction-induced vibration and brake squeal (PH-25-010).
//!
//! One-degree-of-freedom slider on a moving belt:
//! `m x'' + c x' + k x = mu(v_b - x') N`. Linearization gives the effective damping
//! `c_eff = c + N dmu/dv` (card eq. 2) and the growth rate `sigma = -c_eff / (2 m)`.
//! Negative `c_eff` means self-excited growth.
//!
//! Two-degree-of-freedom friction mode coupling (card eq. 3, no damping):
//! `M x'' + (K - mu K_f) x = 0` with diagonal `M = diag(m1, m2)`, symmetric stiffness
//! `K = [[k1, k_c], [k_c, k2]]`, and the non-symmetric friction coupling
//! `K_f = [[0, 0], [2 k_c, 0]]` (a minimal representative of the normal-force /
//! tangential-stiffness coupling). The characteristic equation in `z = lambda^2` is
//! `m1 m2 z^2 - (m1 k2 + m2 k1) z + k1 k2 - k_c^2 (1 - 2 mu) = 0`; its discriminant
//! changes sign at `mu_c = [(m1 k2 - m2 k1)^2 + 4 m1 m2 k_c^2] / (8 m1 m2 k_c^2)`, above
//! which the roots are a complex-conjugate pair and the vibration grows.
//!
//! The single-DOF linearization and the reduced two-DOF model are the card's T1 model;
//! the full finite-element multi-DOF and time-domain stick-slip models are outside this
//! module's scope (warning in the lab). The coefficient 3 and the card's illustrative
//! damping values are unverified material/scene quantities.
//!
//! Terms: PH-25-010

use echo_core::math::complex::Complex64;
use echo_core::units::{Dim, Dimensionless, Force, Frequency, Mass, Quantity};
use typenum::consts::{N1, P1, Z0};

use crate::oscillation::DampingCoefficient;
use crate::oscillator::SpringConstant;

use super::{WearError, require_finite, require_non_negative, require_positive};

/// Velocity slope of the friction coefficient `d mu / d v` (s m^-1).
///
/// Terms: PH-25-010
pub type FrictionVelocitySlope<T = f64> = Quantity<Dim<N1, Z0, P1, Z0, Z0, Z0, Z0>, T>;

/// Effective damping `c_eff = c + N dmu/dv` of the linearized slider (card eq. 2).
///
/// `slope` may be negative; the result may be negative (self-excited growth).
///
/// Terms: PH-25-010
pub fn effective_damping(
    damping: DampingCoefficient,
    load: Force,
    slope: FrictionVelocitySlope,
) -> Result<DampingCoefficient, WearError> {
    let c = require_non_negative(damping.value(), "damping c")?;
    let n = require_non_negative(load.value(), "normal load N")?;
    let s = require_finite(slope.value(), "friction velocity slope dmu/dv")?;
    Ok(DampingCoefficient::new(c + n * s))
}

/// Growth rate `sigma = -c_eff / (2 m)` (s^-1) of the one-degree-of-freedom slider.
///
/// Positive when the effective damping is negative.
///
/// Terms: PH-25-010
pub fn slider_growth_rate(
    mass: Mass,
    damping: DampingCoefficient,
    load: Force,
    slope: FrictionVelocitySlope,
) -> Result<Frequency, WearError> {
    let m = require_positive(mass.value(), "slider mass m")?;
    let c_eff = effective_damping(damping, load, slope)?;
    Ok(Frequency::new(-c_eff.value() / (2.0 * m)))
}

/// The slower/faster decay times `2 m / c_eff`? Returns the linearized frequency
/// `sqrt(k/m)` of the slider for reference.
///
/// Terms: PH-25-010
pub fn slider_natural_frequency(
    mass: Mass,
    stiffness: SpringConstant,
) -> Result<Frequency, WearError> {
    let m = require_positive(mass.value(), "slider mass m")?;
    let k = require_non_negative(stiffness.value(), "stiffness k")?;
    Ok(Frequency::new((k / m).sqrt()))
}

/// Result of the two-degree-of-freedom friction-coupled flutter model.
///
/// Terms: PH-25-010
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlutterResult {
    /// Growth rate `Re(lambda)` of the least-damped (or growing) mode (s^-1).
    pub growth_rate: Frequency,
    /// Oscillation angular frequency `|Im(lambda)|` (rad s^-1).
    pub frequency: Frequency,
    /// True when the real part is positive (mode is unstable).
    pub unstable: bool,
}

/// Critical friction coefficient for flutter of the two-DOF system.
///
/// From the vanishing discriminant of the `z = lambda^2` characteristic equation.
///
/// # Errors
///
/// Rejects non-positive masses, stiffnesses or coupling.
///
/// Terms: PH-25-010
pub fn two_dof_critical_friction(
    masses: [Mass; 2],
    stiffnesses: [SpringConstant; 2],
    coupling: SpringConstant,
) -> Result<Dimensionless, WearError> {
    let m1 = require_positive(masses[0].value(), "mass m1")?;
    let m2 = require_positive(masses[1].value(), "mass m2")?;
    let k1 = require_positive(stiffnesses[0].value(), "stiffness k1")?;
    let k2 = require_positive(stiffnesses[1].value(), "stiffness k2")?;
    let kc = require_positive(coupling.value(), "coupling stiffness k_c")?;
    let mu_c = ((m1 * k2 - m2 * k1).powi(2) + 4.0 * m1 * m2 * kc * kc) / (8.0 * m1 * m2 * kc * kc);
    Ok(Dimensionless::new(mu_c))
}

/// Complex eigenvalues of the two-degree-of-freedom friction-coupled system.
///
/// The matrix is `K_eff = [[k1, k_c], [k_c (1 - 2 mu), k2]]` with diagonal mass
/// `diag(m1, m2)` and zero damping. The returned pair are the two roots of the
/// eigenvalue equation for `z = lambda^2`, in the order returned by the quadratic.
///
/// Terms: PH-25-010
pub fn two_dof_eigenvalues_squared(
    masses: [Mass; 2],
    stiffnesses: [SpringConstant; 2],
    coupling: SpringConstant,
    friction: Dimensionless,
) -> Result<[Complex64; 2], WearError> {
    let m1 = require_positive(masses[0].value(), "mass m1")?;
    let m2 = require_positive(masses[1].value(), "mass m2")?;
    let k1 = require_positive(stiffnesses[0].value(), "stiffness k1")?;
    let k2 = require_positive(stiffnesses[1].value(), "stiffness k2")?;
    let kc = require_positive(coupling.value(), "coupling stiffness k_c")?;
    let mu = require_non_negative(friction.value(), "friction coefficient mu")?;
    let a = m1 * m2;
    let b = -(m1 * k2 + m2 * k1);
    let c = k1 * k2 - kc * kc * (1.0 - 2.0 * mu);
    let disc = b * b - 4.0 * a * c;
    if disc >= 0.0 {
        let sq = disc.sqrt();
        Ok([
            Complex64::real((-b + sq) / (2.0 * a)),
            Complex64::real((-b - sq) / (2.0 * a)),
        ])
    } else {
        let sq = (-disc).sqrt();
        Ok([
            Complex64::new(-b / (2.0 * a), sq / (2.0 * a)),
            Complex64::new(-b / (2.0 * a), -sq / (2.0 * a)),
        ])
    }
}

/// Computes the least-damped / fastest-growing mode of the two-DOF friction system.
///
/// Returns growth rate `Re(lambda)` (>= 0 when choosing the positive branch), angular
/// frequency `|Im(lambda)|` of the unstable or oscillatory pair, and the instability flag.
/// Damping is zero (the card's mode-coupling check).
///
/// Terms: PH-25-010
pub fn two_dof_flutter(
    masses: [Mass; 2],
    stiffnesses: [SpringConstant; 2],
    coupling: SpringConstant,
    friction: Dimensionless,
) -> Result<FlutterResult, WearError> {
    let roots = two_dof_eigenvalues_squared(masses, stiffnesses, coupling, friction)?;
    let mut best_growth = f64::NEG_INFINITY;
    let mut best_freq = 0.0_f64;
    for z in roots {
        // The roots returned are z = omega^2 of det(K_eff - z M) = 0; the temporal
        // eigenvalue is lambda = sqrt(-z).
        let lambda = (-z).sqrt();
        let growth = lambda.re.abs();
        let freq = lambda.im.abs();
        if growth > best_growth || (growth == best_growth && freq > best_freq) {
            best_growth = growth;
            best_freq = freq;
        }
    }
    if !best_growth.is_finite() {
        best_growth = 0.0;
    }
    let unstable = best_growth > 1.0e-12 * best_freq.max(1.0);
    Ok(FlutterResult {
        growth_rate: Frequency::new(best_growth),
        frequency: Frequency::new(best_freq),
        unstable,
    })
}

/// Combines the friction coefficient and slope into a single scaling check helper:
/// `mu_scaled = mu * scale`, `slope_scaled = slope * scale` (ADR-0003 §1).
///
/// Terms: PH-25-010
pub fn scale_friction(
    friction: Dimensionless,
    slope: FrictionVelocitySlope,
    scale: Dimensionless,
) -> Result<(Dimensionless, FrictionVelocitySlope), WearError> {
    let mu = require_non_negative(friction.value(), "friction coefficient mu")?;
    let s = require_finite(slope.value(), "velocity slope")?;
    let sc = require_non_negative(scale.value(), "friction scale")?;
    Ok((
        Dimensionless::new(mu * sc),
        FrictionVelocitySlope::new(s * sc),
    ))
}
