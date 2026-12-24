//! Single-particle magnetic confinement: gyration, E×B drift and the Boris push.
//!
//! Non-relativistic equations for a charge `q`, mass `m` in uniform fields:
//! `omega_c = |q| B / m`, `r_L = m v_perp / (|q| B)`, `v_E = E x B / B^2`.
//! The gyro-averaged drift is independent of the charge sign.
//!
//! References: Chen, *Introduction to Plasma Physics and Controlled Fusion*
//! (edition unverified); Birdsall & Langdon (1991), ch. 4.
//!
//! Terms: PH-21-012

use echo_core::units::{ElectricCharge, Frequency, Length, Mass, Time, Velocity};

use super::MhdError;
use crate::plasma::{ElectricField, MagneticFluxDensity};

/// Position and velocity of one particle (SI vectors).
///
/// Terms: PH-21-012
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParticleState {
    /// Position vector (m).
    pub position: [Length; 3],
    /// Velocity vector (m s^-1).
    pub velocity: [Velocity; 3],
}

fn positive(value: f64, what: &'static str) -> Result<f64, MhdError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(MhdError::InvalidInput(what))
    }
}

/// Cyclotron angular frequency `omega_c = |q| B / m` in rad s^-1 (stored as `Frequency`).
///
/// Terms: PH-21-012
pub fn cyclotron_frequency(
    charge: ElectricCharge,
    mass: Mass,
    field: MagneticFluxDensity,
) -> Result<Frequency, MhdError> {
    let m = positive(mass.value(), "mass")?;
    let q = electric_charge_magnitude(charge)?;
    let b = positive(field.value(), "magnetic field")?;
    Ok(Frequency::new(q * b / m))
}

fn electric_charge_magnitude(charge: ElectricCharge) -> Result<f64, MhdError> {
    let q = charge.value().abs();
    if q.is_finite() && q > 0.0 {
        Ok(q)
    } else {
        Err(MhdError::InvalidInput("charge"))
    }
}

/// Larmor radius `r_L = m v_perp / (|q| B)`.
///
/// Terms: PH-21-012
pub fn larmor_radius(
    mass: Mass,
    charge: ElectricCharge,
    speed_perp: Velocity,
    field: MagneticFluxDensity,
) -> Result<Length, MhdError> {
    let m = positive(mass.value(), "mass")?;
    let q = electric_charge_magnitude(charge)?;
    let v = positive(speed_perp.value(), "perpendicular speed")?;
    let b = positive(field.value(), "magnetic field")?;
    Ok(Length::new(m * v / (q * b)))
}

/// E×B drift speed `|E| / |B|`.
///
/// Terms: PH-21-012
pub fn exb_drift_speed(
    electric_field: ElectricField,
    field: MagneticFluxDensity,
) -> Result<Velocity, MhdError> {
    let e = electric_field.value();
    let b = positive(field.value(), "magnetic field")?;
    if !e.is_finite() {
        return Err(MhdError::InvalidInput("electric field"));
    }
    Ok(Velocity::new(e.abs() / b))
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// One non-relativistic Boris step in uniform electric and magnetic fields.
///
/// Terms: PH-21-012
pub fn boris_step(
    state: ParticleState,
    charge: ElectricCharge,
    mass: Mass,
    e_field: [ElectricField; 3],
    b_field: [MagneticFluxDensity; 3],
    dt: Time,
) -> Result<ParticleState, MhdError> {
    let m = positive(mass.value(), "mass")?;
    let h = positive(dt.value(), "time step")?;
    let q = charge.value();
    if !q.is_finite() {
        return Err(MhdError::InvalidInput("charge"));
    }
    let qm = q / m;
    let mut x = [0.0; 3];
    let mut v = [0.0; 3];
    let mut e = [0.0; 3];
    let mut b = [0.0; 3];
    for i in 0..3 {
        x[i] = state.position[i].value();
        v[i] = state.velocity[i].value();
        e[i] = e_field[i].value();
        b[i] = b_field[i].value();
        if !(x[i].is_finite() && v[i].is_finite() && e[i].is_finite() && b[i].is_finite()) {
            return Err(MhdError::InvalidInput("particle state or field"));
        }
    }
    // Half electric acceleration.
    let mut v_minus = [0.0; 3];
    for i in 0..3 {
        v_minus[i] = v[i] + 0.5 * h * qm * e[i];
    }
    let t = [
        0.5 * h * qm * b[0],
        0.5 * h * qm * b[1],
        0.5 * h * qm * b[2],
    ];
    let t2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
    let v_prime = {
        let c = cross3(v_minus, t);
        [v_minus[0] + c[0], v_minus[1] + c[1], v_minus[2] + c[2]]
    };
    let s_factor = 2.0 / (1.0 + t2);
    let s = [t[0] * s_factor, t[1] * s_factor, t[2] * s_factor];
    let v_plus = {
        let c = cross3(v_prime, s);
        [v_minus[0] + c[0], v_minus[1] + c[1], v_minus[2] + c[2]]
    };
    let mut v_new = [0.0; 3];
    let mut x_new = [0.0; 3];
    for i in 0..3 {
        v_new[i] = v_plus[i] + 0.5 * h * qm * e[i];
        x_new[i] = x[i] + h * v_new[i];
    }
    Ok(ParticleState {
        position: [
            Length::new(x_new[0]),
            Length::new(x_new[1]),
            Length::new(x_new[2]),
        ],
        velocity: [
            Velocity::new(v_new[0]),
            Velocity::new(v_new[1]),
            Velocity::new(v_new[2]),
        ],
    })
}
