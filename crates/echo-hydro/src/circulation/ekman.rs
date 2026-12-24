//! Steady Ekman layer under a constant vertical eddy viscosity (PH-10-002 T0/T1).
//!
//! Equations (Ekman, 1905; the text is unverified here, the derivation is given in
//! the function docs). With the complex horizontal velocity `W = u + i v`, depth `d`
//! positive downward, Coriolis parameter `f` and eddy viscosity `A`, the steady balance
//! `A d^2 W / dz^2 = i f W` (with `z = -d`) has the decaying solution
//!
//! `W(d) = (tau_c / (rho A lambda)) exp(-lambda d)`, `lambda = (1 + i sgn(f)) / D`,
//!
//! where `tau_c = tau_x + i tau_y` and `D = sqrt(2 A / |f|)`. The surface velocity is
//! 45 degrees to the right of the wind in the northern hemisphere (`f > 0`), and the
//! depth-integrated transport is `M = -i tau_c / (rho f)`, that is
//! `M_x = tau_y / (rho f)`, `M_y = -tau_x / (rho f)`.
//!
//! The velocity reverses direction at the Ekman depth `D_E = pi D`. The closed form is
//! checked against a numerical shooting integration of the ODE in the tests.
//!
//! Terms: PH-10-002, PH-10-001

use echo_core::units::{Density, Frequency, Length, Pressure, Velocity};

use super::{CirculationError, KinematicViscosity, require_positive};
use crate::shallow_water::UnitDischarge;

/// Ekman depth scale `D = sqrt(2 A / |f|)`.
///
/// The depth `D_E = pi D` is where the surface-drift direction reverses.
///
/// Terms: PH-10-002
pub fn ekman_depth_scale(
    coriolis: Frequency<f64>,
    eddy_viscosity: KinematicViscosity<f64>,
) -> Result<Length<f64>, CirculationError> {
    let f = coriolis.value().abs();
    let a = eddy_viscosity.value();
    require_positive(f)?;
    require_positive(a)?;
    Ok(Length::new((2.0 * a / f).sqrt()))
}

/// Ekman transport `M = -i tau_c / (rho f)` (depth-integrated, per unit width).
///
/// Returns `(M_x, M_y)`. In the northern hemisphere the transport is 90 degrees to the
/// right of the wind, so a wind toward `+x` gives `M_y < 0`.
///
/// Terms: PH-10-002
pub fn ekman_transport(
    tau_x: Pressure<f64>,
    tau_y: Pressure<f64>,
    density: Density<f64>,
    coriolis: Frequency<f64>,
) -> Result<(UnitDischarge<f64>, UnitDischarge<f64>), CirculationError> {
    let rho = density.value();
    let f = coriolis.value();
    require_positive(rho)?;
    if !f.is_finite() || f == 0.0 {
        return Err(CirculationError::OutOfRange);
    }
    let scale = 1.0 / (rho * f);
    Ok((
        UnitDischarge::new(tau_y.value() * scale),
        UnitDischarge::new(-tau_x.value() * scale),
    ))
}

/// Horizontal velocity `(u, v)` at a depth `depth` below the surface in the Ekman layer.
///
/// The formula is the closed form `W(d) = (tau_c / (rho A lambda)) exp(-lambda d)`. A
/// negative `depth` is rejected.
///
/// Terms: PH-10-002, PH-10-001
pub fn ekman_velocity(
    depth: Length<f64>,
    tau_x: Pressure<f64>,
    tau_y: Pressure<f64>,
    density: Density<f64>,
    coriolis: Frequency<f64>,
    eddy_viscosity: KinematicViscosity<f64>,
) -> Result<(Velocity<f64>, Velocity<f64>), CirculationError> {
    let d = depth.value();
    if !d.is_finite() || d < 0.0 {
        return Err(CirculationError::InvalidInput);
    }
    let big_d = ekman_depth_scale(coriolis, eddy_viscosity)?.value();
    let rho = density.value();
    require_positive(rho)?;
    let s = coriolis.value().signum();
    let a = eddy_viscosity.value();

    // C = tau_c D (1 - i s) / (2 A rho), since 1 / (A lambda) = D (1 - i s) / (2 A).
    let k = big_d / (2.0 * a * rho);
    let (cr, ci) = (tau_x.value() * k, tau_y.value() * k);
    // (cr + i ci)(1 - i s) = (cr + s ci) + i (ci - s cr)
    let (c_re, c_im) = (cr + s * ci, ci - s * cr);

    // E = exp(-lambda d) = e^{-d/D} (cos theta - i s sin theta), theta = d/D.
    let theta = d / big_d;
    let damp = (-theta).exp();
    let (e_re, e_im) = (damp * theta.cos(), -damp * s * theta.sin());

    let w_re = c_re * e_re - c_im * e_im;
    let w_im = c_re * e_im + c_im * e_re;
    Ok((Velocity::new(w_re), Velocity::new(w_im)))
}
