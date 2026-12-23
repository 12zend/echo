//! Flight dynamics in a fluid: gravity, drag, added mass, buoyancy, Magnus lift,
//! wind fields and rotating-frame terms, integrated with adaptive RK4.
//!
//! Equation of motion for a sphere of mass `m` and radius `R` in a fluid of
//! density `ρ_f`:
//!
//! ```text
//! (m + C_a ρ_f V) dv/dt = m g - ρ_f V_sub g + F_drag + F_Magnus
//!                         - 2 m (Ω × v) - m Ω × (Ω × r)
//! ```
//!
//! Here `C_a` is the added-mass coefficient (`0.5` for a sphere in inviscid,
//! irrotational flow; Lamb, *Hydrodynamics*, 6th ed., §91 — the standard result
//! is quoted from memory here and the original section was not opened, so the
//! citation is **unverified**). `V_sub` is the submerged volume. The added-mass
//! term is included only through the effective inertia; the Basset history
//! force and fluid acceleration are outside this module.
//!
//! The lift on a spinning sphere uses the low-Reynolds-number result of
//! Rubinow & Keller (1961): `F = π ρ_f R³ (ω × v_rel)`, where `v_rel` is the
//! body velocity relative to the fluid. This formula is valid for `Re << 1`;
//! at higher Reynolds numbers the empirical Magnus coefficient is not modelled
//! here (callers can use [`lift_force_from_coefficient`] with their own `C_L`).
//!
//! Terms: PH-03-005, PH-03-006, PH-03-028, PH-03-029, PH-03-030, PH-03-031, PH-03-032

use core::f64::consts::PI;

use crate::flight::FlightError;
use crate::flight::drag::{
    DragLaw, DynamicViscosity, quadratic_drag_force, raw_velocity, sphere_drag_coefficient,
    sphere_reynolds_number, stokes_drag_force,
};
use crate::flight::integrate::{IntegrationOptions, integrate_to_time, integrate_until};
use crate::flight::rotating::{AngularVelocity, RotatingFrame, rotating_frame_acceleration};
use crate::flight::vector::Vector3;
use echo_core::math::Vec3;
use echo_core::units::{
    Acceleration, Area, Density, Dimensionless, Force, Length, Mass, Time, Velocity, Volume,
};

/// Added-mass coefficient of a sphere in inviscid, irrotational flow.
///
/// Classical potential-flow result (Lamb, *Hydrodynamics*); value `1/2`.
/// Terms: PH-03-028
pub const SPHERE_ADDED_MASS_COEFFICIENT: Dimensionless = Dimensionless::new(0.5);

/// Volume of a sphere `4/3 π R³`.
///
/// Terms: PH-03-030
pub fn sphere_volume(radius: Length) -> Volume {
    let r = radius.value();
    Volume::new(4.0 / 3.0 * PI * r * r * r)
}

/// Cross-sectional area of a sphere `π R²`.
///
/// Terms: PH-03-028
pub fn sphere_cross_section(radius: Length) -> Area {
    let r = radius.value();
    Area::new(PI * r * r)
}

/// Submerged volume of a sphere whose centre is `center_depth` below a plane surface.
///
/// `center_depth > 0` means the centre is below the water surface.
///
/// Terms: PH-03-030
pub fn submerged_sphere_volume(radius: Length, center_depth: Length) -> Volume {
    let r = radius.value();
    let depth = center_depth.value();
    let cap_height = (depth + r).clamp(0.0, 2.0 * r);
    Volume::new(PI * cap_height * cap_height * (3.0 * r - cap_height) / 3.0)
}

/// Buoyant force `F_b = -ρ_f V_sub g` (opposite to the gravity vector).
///
/// Terms: PH-03-030
pub fn buoyant_force(
    fluid_density: Density,
    gravity: Vector3<Acceleration>,
    submerged_volume: Volume,
) -> Vector3<Force> {
    let displaced_mass = fluid_density * submerged_volume;
    gravity.map(|g| -(g * displaced_mass))
}

/// Added mass `C_a ρ_f V` of a body with volume `V`.
///
/// For a sphere use [`added_mass_sphere`] or pass
/// [`SPHERE_ADDED_MASS_COEFFICIENT`].
///
/// Terms: PH-03-028
pub fn added_mass(fluid_density: Density, volume: Volume, coefficient: Dimensionless) -> Mass {
    fluid_density * volume * coefficient
}

/// Added mass of a sphere `C_a ρ_f (4/3 π R³)`.
///
/// Terms: PH-03-028
pub fn added_mass_sphere(
    fluid_density: Density,
    radius: Length,
    coefficient: Dimensionless,
) -> Mass {
    added_mass(fluid_density, sphere_volume(radius), coefficient)
}

/// Magnus force on a slowly rotating sphere `F = π ρ_f R³ (ω × v_rel)`.
///
/// Rubinow & Keller (1961), low-Reynolds-number limit. `relative_velocity` is
/// the sphere velocity relative to the fluid. The cross-product sign gives an
/// upward force for a rightward-moving sphere with spin `+z` (backspin in the
/// x-y plane with z pointing out of the plane).
///
/// Terms: PH-03-029
pub fn magnus_force(
    fluid_density: Density,
    radius: Length,
    spin: Vector3<AngularVelocity>,
    relative_velocity: Vector3<Velocity>,
) -> Vector3<Force> {
    let omega_cross_v: Vector3<Acceleration> = spin.cross(relative_velocity);
    let r = radius.value();
    let factor = PI * fluid_density.value() * r * r * r;
    omega_cross_v.map(|a| Force::new(a.value() * factor))
}

/// Lift force from a lift coefficient: `F_L = ½ ρ C_L A |v_rel|² n`.
///
/// `lift_direction` is normalised internally; a zero vector yields zero force.
///
/// Terms: PH-03-029
pub fn lift_force_from_coefficient(
    fluid_density: Density,
    area: Area,
    lift_coefficient: Dimensionless,
    relative_velocity: Vector3<Velocity>,
    lift_direction: Vector3<Dimensionless>,
) -> Vector3<Force> {
    let raw_v = raw_velocity(relative_velocity);
    let speed_sq = raw_v.norm_sq();
    let dx = lift_direction.x.value();
    let dy = lift_direction.y.value();
    let dz = lift_direction.z.value();
    let norm = (dx * dx + dy * dy + dz * dz).sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return Vector3::zero();
    }
    let factor =
        0.5 * fluid_density.value() * lift_coefficient.value() * area.value() * speed_sq / norm;
    Vector3::new(
        Force::new(factor * dx),
        Force::new(factor * dy),
        Force::new(factor * dz),
    )
}

/// Velocity field of the fluid (wind).
///
/// Terms: PH-03-028, PH-03-006
pub trait WindField {
    /// Fluid velocity at `position` and `time`.
    ///
    /// Terms: PH-03-028
    fn velocity(&self, position: Vector3<Length>, time: Time) -> Vector3<Velocity>;
}

/// Zero wind field (still air).
///
/// Terms: PH-03-028, PH-03-006
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NoWind;

impl WindField for NoWind {
    fn velocity(&self, _position: Vector3<Length>, _time: Time) -> Vector3<Velocity> {
        Vector3::zero()
    }
}

/// Spatially uniform, steady wind.
///
/// Terms: PH-03-028, PH-03-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantWind {
    /// Wind velocity vector.
    pub velocity: Vector3<Velocity>,
}

impl WindField for ConstantWind {
    fn velocity(&self, _position: Vector3<Length>, _time: Time) -> Vector3<Velocity> {
        self.velocity
    }
}

/// Steady linear shear wind `v(z) = v_base + S (z - z_ref)`.
///
/// Each component of `shear` has units of inverse seconds (the same vector type
/// as angular velocity); it multiplies the height above `reference_height`.
///
/// Terms: PH-03-028, PH-03-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearShearWind {
    /// Wind velocity at `reference_height`.
    pub base_velocity: Vector3<Velocity>,
    /// Vertical shear vector (s^-1).
    pub shear: Vector3<AngularVelocity>,
    /// Height at which the wind equals `base_velocity`.
    pub reference_height: Length,
}

impl WindField for LinearShearWind {
    fn velocity(&self, position: Vector3<Length>, _time: Time) -> Vector3<Velocity> {
        let dz = position.z.value() - self.reference_height.value();
        let perturbed = self.shear.map(|s| Velocity::new(s.value() * dz));
        self.base_velocity + perturbed
    }
}

/// Position and velocity of a flying body.
///
/// Terms: PH-03-005, PH-03-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlightState {
    /// Position (m).
    pub position: Vector3<Length>,
    /// Velocity in the integration frame (m s^-1).
    pub velocity: Vector3<Velocity>,
}

/// Parameters of a spherical body moving through a fluid.
///
/// Terms: PH-03-005, PH-03-006, PH-03-028, PH-03-029, PH-03-030, PH-03-031, PH-03-032
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlightConfig {
    /// Body mass (kg).
    pub mass: Mass,
    /// Body radius (m).
    pub radius: Length,
    /// Drag law.
    pub drag: DragLaw,
    /// Fluid density (kg m^-3), used for drag, buoyancy, added mass and Magnus lift.
    pub fluid_density: Density,
    /// Dynamic viscosity (Pa s), used by Stokes drag and the sphere correlation.
    pub dynamic_viscosity: DynamicViscosity,
    /// Gravity acceleration vector (m s^-2), typically `(0, 0, -g)`.
    pub gravity: Vector3<Acceleration>,
    /// Constant submerged volume (m³). `None` means no buoyancy force.
    pub submerged_volume: Option<Volume>,
    /// Added-mass coefficient `C_a`; use [`SPHERE_ADDED_MASS_COEFFICIENT`] for a sphere,
    /// or zero to ignore added mass.
    pub added_mass_coefficient: Dimensionless,
    /// Spin vector of the sphere (rad s^-1) for the Magnus force.
    pub spin: Vector3<AngularVelocity>,
    /// Optional rotating frame whose centrifugal/Coriolis terms are added.
    pub rotating_frame: Option<RotatingFrame>,
}

impl FlightConfig {
    /// Creates a vacuum, non-rotating, non-spinning sphere configuration with
    /// no drag and no buoyancy. Callers set the fields they need.
    ///
    /// Terms: PH-03-005, PH-03-006
    pub fn new(mass: Mass, radius: Length) -> Self {
        Self {
            mass,
            radius,
            drag: DragLaw::None,
            fluid_density: Density::new(0.0),
            dynamic_viscosity: DynamicViscosity::new(0.0),
            gravity: Vector3::<Acceleration>::zero(),
            submerged_volume: None,
            added_mass_coefficient: Dimensionless::new(0.0),
            spin: Vector3::<AngularVelocity>::zero(),
            rotating_frame: None,
        }
    }
}

/// Result of a ground impact.
///
/// Terms: PH-03-005, PH-03-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundImpact {
    /// Absolute time of impact (s).
    pub time: Time,
    /// State at impact.
    pub state: FlightState,
}

fn raw_length(v: Vector3<Length>) -> Vec3<f64> {
    Vec3::new(v.x.value(), v.y.value(), v.z.value())
}

fn raw_acceleration(v: Vector3<Acceleration>) -> Vec3<f64> {
    Vec3::new(v.x.value(), v.y.value(), v.z.value())
}

fn raw_vec(v: Vector3<Velocity>) -> Vec3<f64> {
    raw_velocity(v)
}

fn validate_config(config: &FlightConfig) -> Result<(), FlightError> {
    let m = config.mass.value();
    let r = config.radius.value();
    let rho = config.fluid_density.value();
    let mu = config.dynamic_viscosity.value();
    let ca = config.added_mass_coefficient.value();
    let ok_basic = m.is_finite()
        && m > 0.0
        && r.is_finite()
        && r > 0.0
        && rho.is_finite()
        && rho >= 0.0
        && mu.is_finite()
        && mu >= 0.0
        && ca.is_finite()
        && ca >= 0.0;
    if !ok_basic {
        return Err(FlightError::InvalidArgument(
            "mass, radius, density, viscosity and added-mass coefficient are out of range",
        ));
    }
    if config.drag == DragLaw::Stokes && mu <= 0.0 {
        return Err(FlightError::InvalidArgument(
            "Stokes drag requires positive dynamic viscosity",
        ));
    }
    if config.drag == DragLaw::SphereMorrison && mu <= 0.0 {
        return Err(FlightError::InvalidArgument(
            "sphere drag correlation requires positive dynamic viscosity",
        ));
    }
    if let DragLaw::Quadratic { coefficient } = config.drag
        && (!coefficient.value().is_finite() || coefficient.value() < 0.0)
    {
        return Err(FlightError::InvalidArgument(
            "drag coefficient must be finite and non-negative",
        ));
    }
    if let Some(volume) = config.submerged_volume
        && (!volume.value().is_finite() || volume.value() < 0.0)
    {
        return Err(FlightError::InvalidArgument(
            "submerged volume must be finite and non-negative",
        ));
    }
    let gravity_finite = config.gravity.x.value().is_finite()
        && config.gravity.y.value().is_finite()
        && config.gravity.z.value().is_finite();
    let spin_finite = config.spin.x.value().is_finite()
        && config.spin.y.value().is_finite()
        && config.spin.z.value().is_finite();
    if !gravity_finite || !spin_finite {
        return Err(FlightError::InvalidArgument(
            "gravity and spin must be finite",
        ));
    }
    if let Some(frame) = config.rotating_frame {
        let omega = frame.angular_velocity;
        if !omega.x.value().is_finite()
            || !omega.y.value().is_finite()
            || !omega.z.value().is_finite()
        {
            return Err(FlightError::InvalidArgument(
                "angular velocity must be finite",
            ));
        }
    }
    Ok(())
}

/// Forces acting on the body, before dividing by effective mass.
fn forces_on_body<W: WindField>(
    config: &FlightConfig,
    state: &FlightState,
    wind: &W,
    time: Time,
) -> Result<(Vector3<Force>, Vector3<Velocity>), FlightError> {
    let wind_velocity = wind.velocity(state.position, time);
    let relative_velocity = state.velocity - wind_velocity;

    let mut force = config.gravity.map(|g| g * config.mass);

    if let Some(submerged) = config.submerged_volume {
        force += buoyant_force(config.fluid_density, config.gravity, submerged);
    }

    match config.drag {
        DragLaw::None => {}
        DragLaw::Stokes => {
            force += stokes_drag_force(config.dynamic_viscosity, config.radius, relative_velocity);
        }
        DragLaw::Quadratic { coefficient } => {
            force += quadratic_drag_force(
                config.fluid_density,
                coefficient,
                sphere_cross_section(config.radius),
                relative_velocity,
            );
        }
        DragLaw::SphereMorrison => {
            let raw_v = raw_vec(relative_velocity);
            let speed = raw_v.norm();
            if speed > 0.0 {
                let diameter = Length::new(2.0 * config.radius.value());
                let re = sphere_reynolds_number(
                    config.fluid_density,
                    Velocity::new(speed),
                    diameter,
                    config.dynamic_viscosity,
                )?;
                if re.value() > 0.0 {
                    let cd = sphere_drag_coefficient(re)?;
                    force += quadratic_drag_force(
                        config.fluid_density,
                        cd,
                        sphere_cross_section(config.radius),
                        relative_velocity,
                    );
                }
            }
        }
    }

    force += magnus_force(
        config.fluid_density,
        config.radius,
        config.spin,
        relative_velocity,
    );

    Ok((force, relative_velocity))
}

/// Acceleration of the flying body at `state` and `time`.
///
/// Includes gravity, buoyancy (when `submerged_volume` is set), drag, Magnus
/// lift, added-mass inertia, and rotating-frame centrifugal/Coriolis terms
/// (when `rotating_frame` is set).
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] for invalid parameters and
/// [`FlightError::ReynoldsOutOfRange`] when the sphere correlation is used
/// beyond `Re = 1e6`.
///
/// Terms: PH-03-005, PH-03-006, PH-03-028, PH-03-029, PH-03-030, PH-03-031, PH-03-032
pub fn flight_acceleration<W: WindField>(
    config: &FlightConfig,
    state: &FlightState,
    wind: &W,
    time: Time,
) -> Result<Vector3<Acceleration>, FlightError> {
    validate_config(config)?;
    let (force, _relative_velocity) = forces_on_body(config, state, wind, time)?;

    let added = added_mass_sphere(
        config.fluid_density,
        config.radius,
        config.added_mass_coefficient,
    );
    let effective_mass = config.mass + added;
    if !effective_mass.value().is_finite() || effective_mass.value() <= 0.0 {
        return Err(FlightError::InvalidArgument(
            "effective mass must be positive and finite",
        ));
    }

    let mut acceleration = force.map(|f| Acceleration::new(f.value() / effective_mass.value()));

    if let Some(frame) = config.rotating_frame {
        acceleration +=
            rotating_frame_acceleration(frame.angular_velocity, state.position, state.velocity);
    }

    let finite = acceleration.x.value().is_finite()
        && acceleration.y.value().is_finite()
        && acceleration.z.value().is_finite();
    if !finite {
        return Err(FlightError::IntegrationFailed);
    }
    Ok(acceleration)
}

fn pack_state(state: &FlightState) -> Vec<f64> {
    let p = raw_length(state.position);
    let v = raw_vec(state.velocity);
    vec![p.x, p.y, p.z, v.x, v.y, v.z]
}

fn unpack_state(y: &[f64]) -> Result<FlightState, FlightError> {
    if y.len() != 6 || y.iter().any(|v| !v.is_finite()) {
        return Err(FlightError::IntegrationFailed);
    }
    Ok(FlightState {
        position: Vector3::new(Length::new(y[0]), Length::new(y[1]), Length::new(y[2])),
        velocity: Vector3::new(
            Velocity::new(y[3]),
            Velocity::new(y[4]),
            Velocity::new(y[5]),
        ),
    })
}

fn flight_derivative<W: WindField>(
    config: &FlightConfig,
    wind: &W,
    t: f64,
    y: &[f64],
) -> Result<Vec<f64>, FlightError> {
    let state = unpack_state(y)?;
    let acc = flight_acceleration(config, &state, wind, Time::new(t))?;
    let a = raw_acceleration(acc);
    Ok(vec![y[3], y[4], y[5], a.x, a.y, a.z])
}

/// Integrates the flight state from `start_time` to `end_time`.
///
/// # Errors
///
/// Propagates [`FlightError`] from configuration validation, the sphere drag
/// correlation, or the adaptive integrator.
///
/// Terms: PH-03-005, PH-03-006, PH-03-028, PH-03-029, PH-03-030, PH-03-031, PH-03-032
pub fn integrate_flight<W: WindField>(
    config: &FlightConfig,
    initial: FlightState,
    start_time: Time,
    end_time: Time,
    wind: &W,
    opts: &IntegrationOptions,
) -> Result<FlightState, FlightError> {
    validate_config(config)?;
    let y0 = pack_state(&initial);
    let derivative = |t: f64, y: &[f64]| -> Result<Vec<f64>, FlightError> {
        flight_derivative(config, wind, t, y)
    };
    let out = integrate_to_time(&derivative, start_time.value(), end_time.value(), &y0, opts)?;
    unpack_state(&out)
}

/// Integrates the flight state until it reaches `ground_height` (z coordinate)
/// or until `start_time + max_duration`.
///
/// The impact time is located inside the crossing step with fixed RK4
/// substeps and bisection. If the initial height is already at or below the
/// ground, the event is reported at `start_time`.
///
/// # Errors
///
/// Returns [`FlightError::GroundNotReached`] if no ground crossing occurs in
/// the time window, and propagates other [`FlightError`] values.
///
/// Terms: PH-03-005, PH-03-006, PH-03-028, PH-03-029, PH-03-030, PH-03-031, PH-03-032
pub fn simulate_to_ground<W: WindField>(
    config: &FlightConfig,
    initial: FlightState,
    ground_height: Length,
    start_time: Time,
    max_duration: Time,
    wind: &W,
    opts: &IntegrationOptions,
) -> Result<GroundImpact, FlightError> {
    validate_config(config)?;
    if !max_duration.value().is_finite() || max_duration.value() < 0.0 {
        return Err(FlightError::InvalidArgument(
            "max_duration must be finite and non-negative",
        ));
    }
    let y0 = pack_state(&initial);
    let derivative = |t: f64, y: &[f64]| -> Result<Vec<f64>, FlightError> {
        flight_derivative(config, wind, t, y)
    };
    let ground = ground_height.value();
    let event = |_t: f64, y: &[f64]| -> Result<f64, FlightError> { Ok(y[2] - ground) };
    let t0 = start_time.value();
    let t1 = t0 + max_duration.value();
    let out = integrate_until(&derivative, &event, t0, t1, &y0, opts)?;
    if !out.event {
        return Err(FlightError::GroundNotReached);
    }
    Ok(GroundImpact {
        time: Time::new(out.time),
        state: unpack_state(&out.state)?,
    })
}
