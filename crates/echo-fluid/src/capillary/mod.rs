//! Capillarity: menisci, sessile drops and capillary rise (Young–Laplace equation).
//!
//! 担当: PH-04-019（表面張力）、PH-04-020（毛細管現象）、PH-04-021（濡れ）、PH-04-022（接触角）。
//! Card: `cards/s04/PH-04-019.md` 〜 `PH-04-022.md`.
//!
//! Model. A liquid surface with principal curvatures `k1`, `k2` obeys
//! `gamma (k1 + k2) = p_liquid - p_gas`. With hydrostatic pressure `p = -rho g z`
//! (height `z` measured from the bath surface) the shapes are solved as ODEs in
//! the arc length `s` with the tangent angle `psi`:
//! - 2-D wall (`wall`): `x' = cos psi`, `z' = sin psi`, `psi' = z / l_c^2`.
//! - axisymmetric tube (`tube`): the same with `psi' = z / l_c^2 - sin psi / r`.
//! - sessile drop (`sessile`), in units of the apex radius: `psi' = 2 - beta z - sin psi / x`.
//!
//! `l_c = sqrt(gamma / (rho g))` is the capillary length. Water values used in tests are
//! not yet verified against the primary source (IAPWS 1994 / 2002), so they are
//! labelled "unverified" there. The module takes its material values as arguments.
//!
//! Scope limits: tilted-plane drops (advancing/receding sliding), dynamic contact
//! angles and hysteresis are not implemented.

use echo_core::units::{Acceleration, Density, Dimensionless, Length, Quantity};
use std::fmt;
use typenum::consts::{N2, P1, Z0};

pub mod sessile;
pub mod tube;
pub mod wall;
pub mod washburn;

/// Surface tension, N m^-1 (= kg s^-2).
///
/// Terms: PH-04-019
pub type SurfaceTension<T = f64> = Quantity<echo_core::units::Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Errors from the capillary solvers.
///
/// Terms: PH-04-019, PH-04-020, PH-04-022
#[derive(Debug, Clone, PartialEq)]
pub enum CapillaryError {
    /// The contact angle is outside the open interval (0, pi) in radians.
    ContactAngleOutOfRange(f64),
    /// A required input is non-positive or not finite.
    InvalidInput(&'static str),
    /// The root search did not find a solution in the bracket.
    NoSolution(&'static str),
}

impl fmt::Display for CapillaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ContactAngleOutOfRange(t) => {
                write!(f, "contact angle {t} rad is outside (0, pi)")
            }
            Self::InvalidInput(what) => write!(f, "invalid input: {what}"),
            Self::NoSolution(what) => write!(f, "no solution: {what}"),
        }
    }
}

impl std::error::Error for CapillaryError {}

/// Material values of a liquid in contact with its own vapour (or air).
///
/// Terms: PH-04-019, PH-04-020
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Liquid {
    /// Surface tension against the gas, gamma.
    pub surface_tension: SurfaceTension,
    /// Liquid density, rho.
    pub density: Density,
    /// Gravitational acceleration, g.
    pub gravity: Acceleration,
}

impl Liquid {
    /// Creates a liquid from its surface tension, density and gravity.
    ///
    /// Terms: PH-04-019
    pub fn new(surface_tension: SurfaceTension, density: Density, gravity: Acceleration) -> Self {
        Self {
            surface_tension,
            density,
            gravity,
        }
    }

    /// Capillary length `l_c = sqrt(gamma / (rho g))`.
    ///
    /// Terms: PH-04-019
    pub fn capillary_length(&self) -> Length {
        let gamma = self.surface_tension.value();
        let rho_g = self.density.value() * self.gravity.value();
        Length::new((gamma / rho_g).sqrt())
    }
}

/// Validates a contact angle and returns it in radians.
///
/// The angle is measured inside the liquid, so `theta < pi/2` is wetting.
///
/// Terms: PH-04-022
pub fn contact_angle_rad(theta: Dimensionless) -> Result<f64, CapillaryError> {
    let t = theta.value();
    if t.is_finite() && t > 0.0 && t < std::f64::consts::PI {
        Ok(t)
    } else {
        Err(CapillaryError::ContactAngleOutOfRange(t))
    }
}

/// One classical RK4 step for a fixed-size state.
pub(crate) fn rk4_step<const N: usize, F>(f: &F, y: &[f64; N], h: f64) -> [f64; N]
where
    F: Fn(&[f64; N]) -> [f64; N],
{
    let shift = |a: &[f64; N], b: &[f64; N], c: f64| {
        let mut out = [0.0; N];
        for i in 0..N {
            out[i] = a[i] + c * b[i];
        }
        out
    };
    let k1 = f(y);
    let k2 = f(&shift(y, &k1, 0.5 * h));
    let k3 = f(&shift(y, &k2, 0.5 * h));
    let k4 = f(&shift(y, &k3, h));
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = y[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    out
}

/// Integrates `y' = f(y)` with fixed step `h` until `event` changes sign from negative
/// to non-negative. The crossing point is found by re-stepping a fraction of the last step.
/// `record` sees every accepted state, including the crossing state.
///
/// Returns `None` if the event never fires within `max_steps`.
pub(crate) fn integrate_until<const N: usize, F, E, R>(
    f: &F,
    y0: [f64; N],
    h: f64,
    max_steps: usize,
    event: E,
    mut record: R,
) -> Option<[f64; N]>
where
    F: Fn(&[f64; N]) -> [f64; N],
    E: Fn(&[f64; N]) -> f64,
    R: FnMut(&[f64; N]),
{
    let mut y = y0;
    let mut g0 = event(&y);
    for _ in 0..max_steps {
        let y1 = rk4_step(f, &y, h);
        let g1 = event(&y1);
        if g1 >= 0.0 {
            let frac = if g1 == g0 {
                0.5
            } else {
                (-g0 / (g1 - g0)).clamp(0.0, 1.0)
            };
            let yc = rk4_step(f, &y, h * frac);
            record(&yc);
            return Some(yc);
        }
        record(&y1);
        y = y1;
        g0 = g1;
    }
    None
}

/// Bisection on a sign change. `f(lo)` and `f(hi)` must have opposite signs.
pub(crate) fn bisect<F>(f: F, mut lo: f64, mut hi: f64, tol: f64) -> Option<f64>
where
    F: Fn(f64) -> f64,
{
    let mut flo = f(lo);
    let fhi = f(hi);
    if flo == 0.0 {
        return Some(lo);
    }
    if fhi == 0.0 {
        return Some(hi);
    }
    if flo.signum() == fhi.signum() {
        return None;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if fm == 0.0 || (hi - lo) < tol {
            return Some(mid);
        }
        if fm.signum() == flo.signum() {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    Some(0.5 * (lo + hi))
}
