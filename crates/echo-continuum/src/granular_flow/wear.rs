//! Archard sliding wear on a Hertzian elliptical contact patch (T1).
//!
//! Archard (1953): `V = k F s / H`, where `k` is dimensionless, `F` is the
//! normal load, `s` the sliding distance and `H` the hardness. The local form
//! used here is `dh(x, z)/ds = k p(x, z) / H` with the Hertz pressure
//! `p(r) = p0 sqrt(1 - r^2 / a^2)`, `p0 = 3 F / (2 pi a^2)` for a circular
//! contact of radius `a`. Integrating over the patch gives back Archard's law.
//!
//! The book values of the wear coefficient and hardness are material data
//! that are not opened here; the laboratory defaults are marked unverified.
//!
//! Terms: PH-04-014

use echo_core::units::{Dimensionless, Force, Length, Pressure, Time, Velocity, Volume};

use super::{GranularFlowError, non_negative, positive};

/// Computed wear field on a square grid covering the circular contact patch.
///
/// Terms: PH-04-014
#[derive(Clone, Debug, PartialEq)]
pub struct WearField {
    /// Contact radius `a`.
    pub radius: Length,
    /// Grid points per side.
    pub grid: usize,
    /// Local wear depth in row order (m), length `grid * grid`.
    pub depth: Vec<Length>,
    /// Removed volume integrated over the grid (m^3).
    pub removed_volume: Volume,
    /// Removed volume versus sliding distance.
    pub history: Vec<(Length, Volume)>,
}

/// Local Hertz pressure `p(r) = p0 sqrt(1 - r^2 / a^2)` at radius `r`.
///
/// Terms: PH-04-014
pub fn hertz_pressure(
    local_radius: Length,
    contact_radius: Length,
    load: Force,
) -> Result<Pressure, GranularFlowError> {
    let r = non_negative("local_radius", local_radius.value())?;
    let a = positive("contact_radius", contact_radius.value())?;
    let f = non_negative("load", load.value())?;
    let p0 = 1.5 * f / (core::f64::consts::PI * a * a);
    let q = r / a;
    let shape = if q >= 1.0 { 0.0 } else { (1.0 - q * q).sqrt() };
    Ok(Pressure::new(p0 * shape))
}

/// Integrates Archard wear on a circular Hertzian contact patch.
///
/// The patch spans `[-a, a] x [-a, a]` and is sampled at `grid x grid` cell
/// centres. The local depth is advanced with explicit sliding-distance steps,
/// `h += k p / H ds`; the returned history records the volume integrated from
/// the height field at every step.
///
/// Terms: PH-04-014
#[allow(clippy::too_many_arguments)]
pub fn wear_field(
    coefficient: Dimensionless,
    load: Force,
    hardness: Pressure,
    sliding_distance: Length,
    contact_radius: Length,
    grid: usize,
    steps: usize,
) -> Result<WearField, GranularFlowError> {
    let k = positive("coefficient", coefficient.value())?;
    let f = non_negative("load", load.value())?;
    let h = positive("hardness", hardness.value())?;
    let s_total = non_negative("sliding_distance", sliding_distance.value())?;
    let a = positive("contact_radius", contact_radius.value())?;
    if grid < 2 || steps == 0 {
        return Err(GranularFlowError::InvalidParameter("grid_or_steps"));
    }
    let ds = s_total / steps as f64;
    let dx = 2.0 * a / grid as f64;
    let cell_area = dx * dx;
    let p0 = 1.5 * f / (core::f64::consts::PI * a * a);
    let mut pressure_shape = vec![0.0_f64; grid * grid];
    for iz in 0..grid {
        let z = -a + (iz as f64 + 0.5) * dx;
        for ix in 0..grid {
            let x = -a + (ix as f64 + 0.5) * dx;
            let q2 = (x * x + z * z) / (a * a);
            if q2 < 1.0 {
                pressure_shape[iz * grid + ix] = (1.0 - q2).sqrt();
            }
        }
    }
    let mut depth = vec![0.0_f64; grid * grid];
    let mut history = Vec::with_capacity(steps + 1);
    let mut removed = 0.0_f64;
    history.push((Length::new(0.0), Volume::new(0.0)));
    let rate = k * p0 / h;
    for step in 1..=steps {
        removed = 0.0;
        for (d, shape) in depth.iter_mut().zip(&pressure_shape) {
            *d += rate * shape * ds;
            removed += *d * cell_area;
        }
        history.push((Length::new(step as f64 * ds), Volume::new(removed)));
    }
    Ok(WearField {
        radius: Length::new(a),
        grid,
        depth: depth.into_iter().map(Length::new).collect(),
        removed_volume: Volume::new(removed),
        history,
    })
}

/// Time to slide distance `s` at speed `v`.
///
/// Terms: PH-04-014
pub fn sliding_time(
    sliding_distance: Length,
    velocity: Velocity,
) -> Result<Time, GranularFlowError> {
    let s = non_negative("sliding_distance", sliding_distance.value())?;
    let v = positive("velocity", velocity.value())?;
    Ok(Time::new(s / v))
}
