//! Fretting wear and partial slip (PH-25-007).
//!
//! - Full-slip one-degree-of-freedom Coulomb spring-slider: dissipates
//!   `E_d = 4 mu P (delta* - mu P / k_t)` per cycle (card eq. 1) when
//!   `delta* >= mu P / k_t`; the cumulative slip distance per cycle is
//!   `4 (delta* - mu P / k_t)` and Archard wear is `V = K F s / H` (card eq. 2).
//! - Partial slip (Mindlin, card eq. 4): `delta = (3 mu P/(16 a G*)) [1 - (1 -
//!   Q/(mu P))^(2/3)]`, with `1/G* = (2 - nu1)/G1 + (2 - nu2)/G2` and initial
//!   stiffness `k_t = 8 a G*`; full slip starts at `delta_t = 1.5 mu P / k_t`.
//! - Energy wear `V_c = alpha_E E_d` (card eq. 3), with `alpha_E` supplied by the caller.
//!
//! The Mindlin relations and the energy-wear approach are quoted from the card; the
//! primary sources were not opened here and remain unverified.
//!
//! Terms: PH-25-007

use echo_core::units::{Dim, Dimensionless, Energy, Force, Length, Pressure, Quantity, Volume};
use typenum::consts::{N1, P1, P2, Z0};

use crate::oscillator::SpringConstant;

use super::{WearError, require_finite, require_non_negative, require_positive};

/// Tangential contact stiffness `k_t` (N m^-1 = kg s^-2).
///
/// Terms: PH-25-007
pub type TangentialStiffness<T = f64> = SpringConstant<T>;

/// Energy wear coefficient `alpha_E` (m^3 J^-1 = Pa^-1 = m kg^-1 s^2).
///
/// Terms: PH-25-007
pub type EnergyWearCoefficient<T = f64> = Quantity<Dim<P1, N1, P2, Z0, Z0, Z0, Z0>, T>;

/// Slip amplitude at the onset of full slip `mu P / k_t` (card eq. 1).
///
/// Terms: PH-25-007
pub fn full_slip_threshold(
    friction: Dimensionless,
    load: Force,
    stiffness: TangentialStiffness,
) -> Result<Length, WearError> {
    let mu = require_non_negative(friction.value(), "friction coefficient")?;
    let p = require_positive(load.value(), "normal load")?;
    let k = require_positive(stiffness.value(), "tangential stiffness")?;
    Ok(Length::new(mu * p / k))
}

/// Full-slip dissipated energy per cycle `4 mu P (delta* - mu P/k_t)`.
///
/// Returns [`WearError::OutOfRange`] when `delta* < mu P / k_t` (partial slip; use
/// [`mindlin_tangential_displacement`] there).
///
/// Terms: PH-25-007
pub fn full_slip_energy(
    friction: Dimensionless,
    load: Force,
    amplitude: Length,
    stiffness: TangentialStiffness,
) -> Result<Energy, WearError> {
    let mu = require_non_negative(friction.value(), "friction coefficient")?;
    let p = require_positive(load.value(), "normal load")?;
    let k = require_positive(stiffness.value(), "tangential stiffness")?;
    let delta = require_non_negative(amplitude.value(), "slip amplitude delta*")?;
    let threshold = mu * p / k;
    if delta < threshold {
        return Err(WearError::OutOfRange {
            quantity: "slip amplitude delta*",
            range: "delta* >= mu P / k_t",
        });
    }
    Ok(Energy::new(4.0 * mu * p * (delta - threshold)))
}

/// Cumulative slip distance per full-slip cycle `4 (delta* - mu P/k_t)` (card eq. 2).
///
/// Terms: PH-25-007
pub fn full_slip_distance_per_cycle(
    friction: Dimensionless,
    load: Force,
    amplitude: Length,
    stiffness: TangentialStiffness,
) -> Result<Length, WearError> {
    let e = full_slip_energy(friction, load, amplitude, stiffness)?;
    let p = require_positive(load.value(), "normal load")?;
    let mu = require_non_negative(friction.value(), "friction coefficient")?;
    if mu * p == 0.0 {
        return Ok(Length::new(4.0 * amplitude.value()));
    }
    Ok(Length::new(e.value() / (mu * p)))
}

/// Archard wear volume `V = K F s / H` (card eq. 2).
///
/// `coefficient` is the dimensionless wear coefficient `K`, `slip_distance` the
/// accumulated slip `s`, and `hardness` the surface hardness `H` (Pa).
///
/// Terms: PH-25-007
pub fn archard_wear_volume(
    coefficient: Dimensionless,
    load: Force,
    slip_distance: Length,
    hardness: Pressure,
) -> Result<Volume, WearError> {
    let k = require_non_negative(coefficient.value(), "wear coefficient K")?;
    let f = require_non_negative(load.value(), "normal load")?;
    let s = require_non_negative(slip_distance.value(), "slip distance")?;
    let h = require_positive(hardness.value(), "hardness")?;
    Ok(Volume::new(k * f * s / h))
}

/// Energy wear volume per cycle `V_c = alpha_E E_d` (card eq. 3).
///
/// Terms: PH-25-007
pub fn energy_wear_volume(
    coefficient: EnergyWearCoefficient,
    energy: Energy,
) -> Result<Volume, WearError> {
    let alpha = require_non_negative(coefficient.value(), "energy wear coefficient")?;
    let e = require_non_negative(energy.value(), "dissipated energy")?;
    Ok(Volume::new(alpha * e))
}

/// Combined shear modulus `1/G* = (2 - nu1)/G1 + (2 - nu2)/G2`.
///
/// Terms: PH-25-007
pub fn mindlin_shear_modulus(
    shear_modulus1: Pressure,
    poisson1: Dimensionless,
    shear_modulus2: Pressure,
    poisson2: Dimensionless,
) -> Result<Pressure, WearError> {
    let g1 = require_positive(shear_modulus1.value(), "shear modulus 1")?;
    let g2 = require_positive(shear_modulus2.value(), "shear modulus 2")?;
    let v1 = require_finite(poisson1.value(), "Poisson ratio 1")?;
    let v2 = require_finite(poisson2.value(), "Poisson ratio 2")?;
    if !(-1.0 < v1 && v1 < 0.5) || !(-1.0 < v2 && v2 < 0.5) {
        return Err(WearError::OutOfRange {
            quantity: "Poisson ratio",
            range: "-1 < nu < 0.5",
        });
    }
    let inverse = (2.0 - v1) / g1 + (2.0 - v2) / g2;
    Ok(Pressure::new(1.0 / inverse))
}

/// Initial Mindlin tangential stiffness `k_t = 8 a G*`.
///
/// Terms: PH-25-007
pub fn mindlin_initial_stiffness(
    contact_radius: Length,
    shear_modulus_star: Pressure,
) -> Result<TangentialStiffness, WearError> {
    let a = require_positive(contact_radius.value(), "contact radius")?;
    let g = require_positive(shear_modulus_star.value(), "combined shear modulus G*")?;
    Ok(TangentialStiffness::new(8.0 * a * g))
}

/// Mindlin tangential displacement under tangential force `Q <= mu P` (card eq. 4).
///
/// Terms: PH-25-007
pub fn mindlin_tangential_displacement(
    load: Force,
    tangential_force: Force,
    friction: Dimensionless,
    contact_radius: Length,
    shear_modulus_star: Pressure,
) -> Result<Length, WearError> {
    let p = require_positive(load.value(), "normal load")?;
    let q = require_non_negative(tangential_force.value(), "tangential force")?;
    let mu = require_positive(friction.value(), "friction coefficient")?;
    let a = require_positive(contact_radius.value(), "contact radius")?;
    let g = require_positive(shear_modulus_star.value(), "combined shear modulus G*")?;
    let limit = mu * p;
    if q > limit {
        return Err(WearError::OutOfRange {
            quantity: "tangential force Q",
            range: "0 <= Q <= mu P",
        });
    }
    let ratio = (1.0 - q / limit).clamp(0.0, 1.0);
    let delta = (3.0 * limit / (16.0 * a * g)) * (1.0 - ratio.powf(2.0 / 3.0));
    Ok(Length::new(delta))
}

/// Full-slip tangential displacement `delta_t = 3 mu P/(16 a G*) = 1.5 mu P/k_t`.
///
/// Terms: PH-25-007
pub fn mindlin_full_slip_displacement(
    load: Force,
    friction: Dimensionless,
    contact_radius: Length,
    shear_modulus_star: Pressure,
) -> Result<Length, WearError> {
    mindlin_tangential_displacement(
        load,
        Force::new(friction.value() * load.value()),
        friction,
        contact_radius,
        shear_modulus_star,
    )
}

/// Inverse Mindlin relation: tangential force `Q(delta)` on the partial-slip branch.
///
/// `Q/(mu P) = 1 - (1 - delta/delta_t)^(3/2)` for `0 <= delta <= delta_t`.
///
/// Terms: PH-25-007
pub fn mindlin_tangential_force(
    delta: Length,
    load: Force,
    friction: Dimensionless,
    contact_radius: Length,
    shear_modulus_star: Pressure,
) -> Result<Force, WearError> {
    let d = require_non_negative(delta.value(), "tangential displacement")?;
    let delta_t =
        mindlin_full_slip_displacement(load, friction, contact_radius, shear_modulus_star)?.value();
    if d > delta_t {
        return Err(WearError::OutOfRange {
            quantity: "tangential displacement delta",
            range: "0 <= delta <= delta_t",
        });
    }
    let limit = friction.value() * load.value();
    let ratio = (1.0 - d / delta_t).clamp(0.0, 1.0);
    Ok(Force::new(limit * (1.0 - ratio.powf(1.5))))
}

/// A sampled full-slip Coulomb spring-slider hysteresis loop.
///
/// `points` trace the closed cycle in increasing path order; `energy` is the area
/// enclosed by the polygon (positive work dissipated per cycle).
///
/// Terms: PH-25-007
#[derive(Debug, Clone, PartialEq)]
pub struct HysteresisLoop {
    /// Displacement-force samples `(delta, Q)` around the cycle.
    pub points: Vec<(Length, Force)>,
    /// Polygon area of the loop (J).
    pub energy: Energy,
}

/// Samples the closed full-slip Coulomb spring-slider loop for amplitude `delta*`.
///
/// The cycle starts at `(+delta*, +mu P)`, unloads elastically to `(-mu P)`, slides
/// left at `-mu P` to `-delta*`, loads elastically to `+mu P`, and slides right back.
/// Requires `delta* >= mu P/k_t`; `segments` gives the number of interior samples on
/// each slanted branch.
///
/// Terms: PH-25-007
pub fn full_slip_hysteresis_loop(
    friction: Dimensionless,
    load: Force,
    amplitude: Length,
    stiffness: TangentialStiffness,
    segments: usize,
) -> Result<HysteresisLoop, WearError> {
    let mu = require_non_negative(friction.value(), "friction coefficient")?;
    let p = require_positive(load.value(), "normal load")?;
    let k = require_positive(stiffness.value(), "tangential stiffness")?;
    let d = require_non_negative(amplitude.value(), "slip amplitude delta*")?;
    let threshold = mu * p / k;
    if d < threshold {
        return Err(WearError::OutOfRange {
            quantity: "slip amplitude delta*",
            range: "delta* >= mu P / k_t",
        });
    }
    let seg = segments.max(1);
    let qmax = mu * p;
    let mut points = Vec::new();
    // Start at (+d, +qmax) and descend on the elastic branch to x_turn = d - 2 qmax/k.
    let x_turn_left = d - 2.0 * threshold;
    for i in 0..=seg {
        let t = i as f64 / seg as f64;
        let x = d + (x_turn_left - d) * t;
        let q = qmax - k * (d - x);
        points.push((Length::new(x), Force::new(q)));
    }
    // Slide at -qmax to -d.
    points.push((Length::new(-d), Force::new(-qmax)));
    // Reload on the elastic branch from (-d, -qmax) to (-d + 2 qmax/k, +qmax).
    let x_turn_right = -d + 2.0 * threshold;
    for i in 1..=seg {
        let t = i as f64 / seg as f64;
        let x = -d + (x_turn_right + d) * t;
        let q = -qmax + k * (x + d);
        points.push((Length::new(x), Force::new(q)));
    }
    // Slide at +qmax back to +d (close the loop).
    points.push((Length::new(d), Force::new(qmax)));
    // Shoelace area in (x, q) plane.
    let mut area = 0.0;
    for i in 0..points.len() {
        let (x0, q0) = points[i];
        let (x1, q1) = points[(i + 1) % points.len()];
        area += x0.value() * q1.value() - x1.value() * q0.value();
    }
    Ok(HysteresisLoop {
        points,
        energy: Energy::new(0.5 * area.abs()),
    })
}

/// Archard wear volume accumulated over `cycles` full-slip cycles.
///
/// Terms: PH-25-007
pub fn fretting_archard_volume(
    coefficient: Dimensionless,
    load: Force,
    friction: Dimensionless,
    amplitude: Length,
    stiffness: TangentialStiffness,
    hardness: Pressure,
    cycles: f64,
) -> Result<Volume, WearError> {
    let n = require_non_negative(cycles, "cycle count")?;
    let s_cycle = full_slip_distance_per_cycle(friction, load, amplitude, stiffness)?;
    archard_wear_volume(
        coefficient,
        load,
        Length::new(s_cycle.value() * n),
        hardness,
    )
}
