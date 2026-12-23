//! Capillary rise in a tube in time: Lucas–Washburn with inertia and gravity.
//!
//! The Bosanquet form for a vertical tube of radius `R` with rising length `L(t)`:
//! `rho d(L L')/dt = rho (L L'' + L'^2) = 2 gamma cos theta / R - 8 mu L L' / R^2 - rho g L`.
//! Without inertia and gravity it gives the Washburn law `L^2 = gamma R cos theta t / (2 mu)`.
//! With gravity the rise stops at Jurin's height `2 gamma cos theta / (rho g R)`.
//! References: Washburn (1921), Lucas (1918), Bosanquet (1923); bibliographic detail
//! unverified here.
//!
//! Terms: PH-04-020

use super::{CapillaryError, Liquid, contact_angle_rad};
use echo_core::units::{Length, Quantity, Time};
use typenum::consts::{N1, P1, Z0};

/// Dynamic viscosity, Pa s (= kg m^-1 s^-1).
///
/// Terms: PH-04-020
pub type DynamicViscosity<T = f64> = Quantity<echo_core::units::Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Integrates the rise `L(t)` from `t = 0` to `t_end` with step `dt` (RK4).
///
/// The initial length is a small seed (`1e-6 R`) with the viscous velocity.
/// Returns `(time, length)` samples including `t = 0`.
///
/// Terms: PH-04-020
pub fn rise_history(
    liquid: &Liquid,
    radius: Length,
    viscosity: DynamicViscosity,
    theta: echo_core::units::Dimensionless,
    t_end: Time,
    dt: Time,
) -> Result<Vec<(Time, Length)>, CapillaryError> {
    let t = contact_angle_rad(theta)?;
    let r = radius.value();
    let mu = viscosity.value();
    let rho = liquid.density.value();
    let g = liquid.gravity.value();
    let gamma = liquid.surface_tension.value();
    if !(r > 0.0 && mu > 0.0 && rho > 0.0 && g >= 0.0) {
        return Err(CapillaryError::InvalidInput(
            "radius, viscosity, density must be positive",
        ));
    }
    if t.cos() <= 0.0 {
        return Err(CapillaryError::InvalidInput(
            "rise needs a contact angle below pi/2",
        ));
    }
    let driving = 2.0 * gamma * t.cos() / r;
    let rhs = |y: &[f64; 2]| {
        let [l, v] = *y;
        // rho (L L'' + L'^2) = driving - 8 mu L L' / R^2 - rho g L.
        let force = driving - 8.0 * mu * l * v / (r * r) - rho * g * l;
        let accel = (force / rho - v * v) / l;
        [v, accel]
    };
    let l0 = 1e-6 * r;
    // The column starts at the inertial speed sqrt(2 gamma cos(theta) / (rho R)), the t -> 0 limit
    // of the equation (the viscous speed diverges there).
    let mut y = [l0, (driving / rho).sqrt()];
    let mut out = vec![(Time::new(0.0), Length::new(l0))];
    // The stiff term 2 v / L requires steps below about L / v; the step is capped at dt.
    let (mut time, t_stop, dt_max) = (0.0_f64, t_end.value(), dt.value());
    while time < t_stop {
        let speed = y[1].abs().max(f64::MIN_POSITIVE);
        let h = dt_max.min(0.02 * y[0] / speed).min(t_stop - time);
        y = super::rk4_step(&rhs, &y, h);
        time += h;
        out.push((Time::new(time), Length::new(y[0])));
    }
    Ok(out)
}

/// Jurin's equilibrium rise `2 gamma cos theta / (rho g R)` for the Lucas–Washburn ODE.
///
/// Terms: PH-04-020
pub fn equilibrium_rise(
    liquid: &Liquid,
    radius: Length,
    theta: echo_core::units::Dimensionless,
) -> Result<Length, CapillaryError> {
    let t = contact_angle_rad(theta)?;
    let r = radius.value();
    let rho_g = liquid.density.value() * liquid.gravity.value();
    Ok(Length::new(
        2.0 * liquid.surface_tension.value() * t.cos() / (rho_g * r),
    ))
}
