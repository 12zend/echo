//! Variable-mass mechanics and rocket propulsion (Meshchersky / Tsiolkovsky).
//!
//! For a body of mass `m(t)` moving with velocity `v(t)`, ejecting or capturing
//! mass at rate `dm/dt` with relative velocity `u_rel` (velocity of the ejected
//! mass relative to the body), the Meshchersky equation is
//!
//! ```text
//! m dv/dt = F_ext + u_rel dm/dt
//! ```
//!
//! For a rocket, `u_rel` points backwards with magnitude `u_e` (the exhaust
//! speed) and `dm/dt < 0`, so `u_rel dm/dt` points forwards with magnitude
//! `u_e |dm/dt|`. With no external force and constant `u_e`, integrating gives
//! the Tsiolkovsky rocket equation:
//!
//! ```text
//! Δv = u_e ln(m_0 / m_f)
//! ```
//!
//! Source: the Meshchersky equation and Tsiolkovsky formula are standard
//! textbook results (e.g. I. E. Irodov, *Problems in General Physics*, or
//! Landau & Lifshitz, *Mechanics*); the original 1897/1903 papers were not
//! opened here, so the historical citations are **unverified**.
//!
//! Only constant exhaust speed and constant mass flow rate are implemented.
//! No specific vehicle design is modelled.
//!
//! Terms: PH-03-044 (reaction propulsion), PH-03-045 (variable mass)

use crate::flight::FlightError;
use crate::flight::integrate::{IntegrationOptions, integrate_to_time};
use crate::flight::vector::Vector3;
use echo_core::units::{Acceleration, Dim, Force, Length, Mass, Quantity, Time, Velocity};
use typenum::consts::{N1, P1, Z0};

/// Mass flow rate `dm/dt`, `M T^-1` (kg s^-1). Negative while ejecting mass.
///
/// Terms: PH-03-044, PH-03-045
pub type MassFlowRate = Quantity<Dim<Z0, P1, N1, Z0, Z0, Z0, Z0>, f64>;

/// Tsiolkovsky ideal delta-v for a constant exhaust speed in field-free space.
///
/// `delta_v = u_e ln(m_initial / m_final)`.
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] unless `0 < m_final <= m_initial`
/// and `exhaust_speed > 0`, all finite.
///
/// Terms: PH-03-044
pub fn tsiolkovsky_delta_v(
    exhaust_speed: Velocity,
    initial_mass: Mass,
    final_mass: Mass,
) -> Result<Velocity, FlightError> {
    let ue = exhaust_speed.value();
    let m0 = initial_mass.value();
    let mf = final_mass.value();
    let ok = ue.is_finite()
        && m0.is_finite()
        && mf.is_finite()
        && ue > 0.0
        && m0 > 0.0
        && mf > 0.0
        && mf <= m0;
    if !ok {
        return Err(FlightError::InvalidArgument(
            "exhaust speed must be positive and 0 < final mass <= initial mass",
        ));
    }
    Ok(Velocity::new(ue * (m0 / mf).ln()))
}

/// Meshchersky acceleration `a = (F_ext + u_rel dm/dt) / m`.
///
/// `relative_velocity` is the velocity of the exchanged mass relative to the
/// body. `mass_flow_rate` is `dm/dt` of the body (negative when ejecting).
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] for a non-positive or non-finite mass.
///
/// Terms: PH-03-044, PH-03-045
pub fn meshchersky_acceleration(
    external_force: Vector3<Force>,
    relative_velocity: Vector3<Velocity>,
    mass_flow_rate: MassFlowRate,
    mass: Mass,
) -> Result<Vector3<Acceleration>, FlightError> {
    let m = mass.value();
    if !m.is_finite() || m <= 0.0 {
        return Err(FlightError::InvalidArgument(
            "mass must be positive and finite",
        ));
    }
    let momentum_flux = relative_velocity.map(|u| u * mass_flow_rate);
    let acceleration = (external_force + momentum_flux).map(|f| Acceleration::new(f.value() / m));
    let finite = acceleration.x.value().is_finite()
        && acceleration.y.value().is_finite()
        && acceleration.z.value().is_finite();
    if !finite {
        return Err(FlightError::InvalidArgument("acceleration must be finite"));
    }
    Ok(acceleration)
}

/// State of a variable-mass body.
///
/// Terms: PH-03-044, PH-03-045
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RocketState {
    /// Position (m).
    pub position: Vector3<Length>,
    /// Velocity (m s^-1).
    pub velocity: Vector3<Velocity>,
    /// Current mass (kg).
    pub mass: Mass,
}

/// Constant-rate rocket burn configuration.
///
/// `exhaust_velocity` is the exhaust velocity vector relative to the body (for
/// a rocket firing backwards with speed `u_e`, it points opposite to the
/// desired thrust). `mass_flow_rate` is `dm/dt` of the body (negative while
/// burning propellant). `external_acceleration` is an acceleration such as
/// uniform gravity independent of the body mass (e.g. `(0,0,-g)`).
///
/// Terms: PH-03-044, PH-03-045
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RocketConfig {
    /// Exhaust velocity relative to the body.
    pub exhaust_velocity: Vector3<Velocity>,
    /// Body mass flow rate `dm/dt` (negative while ejecting propellant).
    pub mass_flow_rate: MassFlowRate,
    /// External acceleration (e.g. gravity) applied to the body.
    pub external_acceleration: Vector3<Acceleration>,
}

/// Integrates a constant-flow rocket burn over `duration` starting at `t = 0`.
///
/// The mass evolves as `m(t) = m0 + (dm/dt) t` and the thrust acceleration is
/// `u_rel (dm/dt) / m`. The adaptive RK4 integrator is used with `opts`.
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] when the mass would become
/// non-positive during the burn or the initial mass is invalid, and propagates
/// integration errors.
///
/// Terms: PH-03-044, PH-03-045
pub fn simulate_rocket_burn(
    initial: RocketState,
    config: &RocketConfig,
    duration: Time,
    opts: &IntegrationOptions,
) -> Result<RocketState, FlightError> {
    let m0 = initial.mass.value();
    let rate = config.mass_flow_rate.value();
    let t_end = duration.value();
    if !m0.is_finite() || m0 <= 0.0 || !rate.is_finite() || !t_end.is_finite() || t_end < 0.0 {
        return Err(FlightError::InvalidArgument(
            "initial mass must be positive, mass flow rate finite, and duration non-negative",
        ));
    }
    let m_end = m0 + rate * t_end;
    if m_end <= 0.0 {
        return Err(FlightError::InvalidArgument(
            "mass must remain positive during the burn",
        ));
    }

    let y0 = vec![
        initial.position.x.value(),
        initial.position.y.value(),
        initial.position.z.value(),
        initial.velocity.x.value(),
        initial.velocity.y.value(),
        initial.velocity.z.value(),
        m0,
    ];

    let derivative = |_t: f64, y: &[f64]| -> Result<Vec<f64>, FlightError> {
        let mass = y[6];
        if !mass.is_finite() || mass <= 0.0 {
            return Err(FlightError::InvalidArgument(
                "mass must remain positive during the burn",
            ));
        }
        let ax = config.external_acceleration.x.value()
            + config.exhaust_velocity.x.value() * rate / mass;
        let ay = config.external_acceleration.y.value()
            + config.exhaust_velocity.y.value() * rate / mass;
        let az = config.external_acceleration.z.value()
            + config.exhaust_velocity.z.value() * rate / mass;
        Ok(vec![y[3], y[4], y[5], ax, ay, az, rate])
    };

    let out = integrate_to_time(&derivative, 0.0, t_end, &y0, opts)?;
    Ok(RocketState {
        position: Vector3::new(
            Length::new(out[0]),
            Length::new(out[1]),
            Length::new(out[2]),
        ),
        velocity: Vector3::new(
            Velocity::new(out[3]),
            Velocity::new(out[4]),
            Velocity::new(out[5]),
        ),
        mass: Mass::new(out[6]),
    })
}
