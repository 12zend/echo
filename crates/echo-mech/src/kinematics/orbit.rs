//! Two-body orbital motion under an inverse-square central force.
//!
//! The numerical model is the kick-drift-kick leapfrog integrator for a point mass
//! in the field of a central mass `GM` (specific equations, m cancels). The
//! analytic model uses Kepler's equation and the eccentric anomaly.
//!
//! Terms: PH-03-007

use core::f64::consts::TAU;

use echo_core::units::{Acceleration, Length, Time, Velocity};

use super::{
    GravitationalParameter, KinematicsError, SpecificAngularMomentum, SpecificEnergy,
    ensure_finite, ensure_positive,
};

/// Plane state of an orbiting point mass (position in m, velocity in m s⁻¹).
///
/// Terms: PH-03-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitState {
    /// Position `[x, y]` in m.
    pub position: [Length; 2],
    /// Velocity `[vx, vy]` in m s⁻¹.
    pub velocity: [Velocity; 2],
}

/// Central acceleration `−GM r / |r|³`.
///
/// # Errors
///
/// Rejects non-finite inputs, a non-positive `GM` and a zero position vector.
///
/// Terms: PH-03-007
pub fn kepler_acceleration(
    position: [Length; 2],
    gm: GravitationalParameter,
) -> Result<[Acceleration; 2], KinematicsError> {
    ensure_positive(gm.value(), "gm")?;
    ensure_finite(position[0].value(), "position_x")?;
    ensure_finite(position[1].value(), "position_y")?;
    let x = position[0].value();
    let y = position[1].value();
    let r2 = x * x + y * y;
    if r2 == 0.0 {
        return Err(KinematicsError::OutOfRange { name: "position" });
    }
    let r3 = r2.sqrt() * r2;
    let factor = -gm.value() / r3;
    Ok([Acceleration::new(factor * x), Acceleration::new(factor * y)])
}

/// One kick-drift-kick leapfrog step with step `dt`.
///
/// For a central force each kick leaves `r × v` unchanged and the drift leaves it
/// unchanged as well, so the discrete angular momentum is conserved exactly.
///
/// # Errors
///
/// Returns the errors of [`kepler_acceleration`] or a non-positive step.
///
/// Terms: PH-03-007
pub fn leapfrog_step(
    state: OrbitState,
    gm: GravitationalParameter,
    dt: Time,
) -> Result<OrbitState, KinematicsError> {
    ensure_positive(dt.value(), "dt")?;
    let h = dt.value();
    let a0 = kepler_acceleration(state.position, gm)?;
    let v_half: [Velocity; 2] = core::array::from_fn(|i| {
        Velocity::new(state.velocity[i].value() + 0.5 * a0[i].value() * h)
    });
    let position_next: [Length; 2] =
        core::array::from_fn(|i| Length::new(state.position[i].value() + v_half[i].value() * h));
    let a1 = kepler_acceleration(position_next, gm)?;
    let velocity_next: [Velocity; 2] =
        core::array::from_fn(|i| Velocity::new(v_half[i].value() + 0.5 * a1[i].value() * h));
    Ok(OrbitState {
        position: position_next,
        velocity: velocity_next,
    })
}

/// Specific angular momentum `L = x v_y − y v_x`.
///
/// Terms: PH-03-007
pub fn specific_angular_momentum(state: OrbitState) -> SpecificAngularMomentum {
    SpecificAngularMomentum::new(
        state.position[0].value() * state.velocity[1].value()
            - state.position[1].value() * state.velocity[0].value(),
    )
}

/// Specific mechanical energy `ε = ½ v² − GM / r`.
///
/// # Errors
///
/// Rejects a zero radius or non-positive `GM`.
///
/// Terms: PH-03-007
pub fn specific_energy(
    state: OrbitState,
    gm: GravitationalParameter,
) -> Result<SpecificEnergy, KinematicsError> {
    ensure_positive(gm.value(), "gm")?;
    let x = state.position[0].value();
    let y = state.position[1].value();
    let r = (x * x + y * y).sqrt();
    if r == 0.0 {
        return Err(KinematicsError::OutOfRange { name: "position" });
    }
    let vx = state.velocity[0].value();
    let vy = state.velocity[1].value();
    Ok(SpecificEnergy::new(
        0.5 * (vx * vx + vy * vy) - gm.value() / r,
    ))
}

/// Kepler orbital period `T = 2π √(a³ / GM)`.
///
/// `semi_major_axis` must be positive.
///
/// Terms: PH-03-007
pub fn orbital_period(
    semi_major_axis: Length,
    gm: GravitationalParameter,
) -> Result<Time, KinematicsError> {
    ensure_positive(semi_major_axis.value(), "semi_major_axis")?;
    ensure_positive(gm.value(), "gm")?;
    let a = semi_major_axis.value();
    Ok(Time::new(TAU * (a * a * a / gm.value()).sqrt()))
}

/// Solves Kepler's equation `M = E − e sin E` for the eccentric anomaly `E`.
///
/// `mean_anomaly` is wrapped to `−π..π`; `eccentricity` must lie in `[0, 1)`.
///
/// # Errors
///
/// Rejects an out-of-range eccentricity or a non-finite mean anomaly, and reports
/// [`KinematicsError::NotConverged`] if Newton iteration does not converge.
///
/// Terms: PH-03-007
pub fn solve_kepler(mean_anomaly: f64, eccentricity: f64) -> Result<f64, KinematicsError> {
    ensure_finite(mean_anomaly, "mean_anomaly")?;
    ensure_finite(eccentricity, "eccentricity")?;
    if !(0.0..1.0).contains(&eccentricity) {
        return Err(KinematicsError::OutOfRange {
            name: "eccentricity",
        });
    }
    let wrapped = mean_anomaly.rem_euclid(TAU);
    let m = if wrapped > core::f64::consts::PI {
        wrapped - TAU
    } else {
        wrapped
    };
    let mut e_anom = if eccentricity < 0.8 {
        m
    } else {
        m + 0.85 * eccentricity * m.sin().signum()
    };
    for _ in 0..100 {
        let f = e_anom - eccentricity * e_anom.sin() - m;
        let fp = 1.0 - eccentricity * e_anom.cos();
        if fp.abs() < 1e-15 {
            break;
        }
        let delta = f / fp;
        e_anom -= delta;
        if delta.abs() < 1e-15 {
            return Ok(e_anom);
        }
    }
    Err(KinematicsError::NotConverged { name: "kepler" })
}

/// Analytic state at `mean_anomaly` for an ellipse with semi-major axis `a`,
/// eccentricity `e`, periapsis on the positive x axis and focus at the origin.
///
/// Terms: PH-03-007
pub fn state_from_elements(
    gm: GravitationalParameter,
    semi_major_axis: Length,
    eccentricity: f64,
    mean_anomaly: f64,
) -> Result<OrbitState, KinematicsError> {
    ensure_positive(gm.value(), "gm")?;
    ensure_positive(semi_major_axis.value(), "semi_major_axis")?;
    let e_anom = solve_kepler(mean_anomaly, eccentricity)?;
    let a = semi_major_axis.value();
    let e = eccentricity;
    let n = (gm.value() / (a * a * a)).sqrt();
    let denom = 1.0 - e * e_anom.cos();
    let sqrt_one_minus_e2 = (1.0 - e * e).sqrt();
    let x = a * (e_anom.cos() - e);
    let y = a * sqrt_one_minus_e2 * e_anom.sin();
    let vx = -a * n * e_anom.sin() / denom;
    let vy = a * n * sqrt_one_minus_e2 * e_anom.cos() / denom;
    Ok(OrbitState {
        position: [Length::new(x), Length::new(y)],
        velocity: [Velocity::new(vx), Velocity::new(vy)],
    })
}
