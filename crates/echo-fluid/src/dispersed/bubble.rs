//! Bubble dynamics: Minnaert resonance, Rayleigh–Plesset motion and cavitation.
//!
//! Terms: PH-05-017, PH-05-082

use echo_core::units::{
    Acceleration, Density, Dimensionless, Frequency, Length, Pressure, Time, Velocity,
};

use super::{
    DispersedError, DynamicViscosity, SurfaceTension, require_non_negative, require_positive,
};

/// Rayleigh collapse-time factor for an empty spherical cavity in an incompressible liquid:
/// `t_c = 0.914681 * R0 * sqrt(rho / delta_p)`.
///
/// It equals `sqrt(3/2) / 3 * B(5/6, 1/2) = 0.914681...`, the dimensionless integral of the
/// Rayleigh (1917) collapse solution (primary paper not opened; the constant is the standard
/// analytical value quoted in PH-05-017).
const RAYLEIGH_COLLAPSE_FACTOR: f64 = 0.914_681;

/// Cavitation number `sigma = (p_inf - p_v) / (0.5 * rho * U_inf^2)`.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive density or free-stream speed, or
/// a negative vapor pressure.
///
/// Terms: PH-05-017
pub fn cavitation_number(
    ambient_pressure: Pressure,
    vapor_pressure: Pressure,
    density: Density,
    flow_speed: Velocity,
) -> Result<Dimensionless, DispersedError> {
    let p_inf = require_non_negative(ambient_pressure.value(), "ambient pressure")?;
    let p_v = require_non_negative(vapor_pressure.value(), "vapor pressure")?;
    let rho = require_positive(density.value(), "density")?;
    let u = require_positive(flow_speed.value(), "flow speed")?;
    Ok(Dimensionless::new((p_inf - p_v) / (0.5 * rho * u * u)))
}

/// Inception test: cavitation occurs when the local pressure coefficient reaches `-sigma`.
///
/// The local pressure is `p_inf + C_p * 0.5 rho U^2`; it falls to the vapor pressure when
/// `C_p <= -sigma`. `min_pressure_coefficient` is the most negative `C_p` in the flow.
///
/// # Errors
///
/// Propagates errors from [`cavitation_number`].
///
/// Terms: PH-05-017
pub fn cavitation_inception(
    ambient_pressure: Pressure,
    vapor_pressure: Pressure,
    density: Density,
    flow_speed: Velocity,
    min_pressure_coefficient: Dimensionless,
) -> Result<bool, DispersedError> {
    let sigma = cavitation_number(ambient_pressure, vapor_pressure, density, flow_speed)?.value();
    let cp_min = min_pressure_coefficient.value();
    if !cp_min.is_finite() {
        return Err(DispersedError::InvalidInput {
            quantity: "minimum pressure coefficient",
            reason: "must be finite",
        });
    }
    Ok(cp_min <= -sigma)
}

/// Rayleigh collapse time of an empty cavity `t_c = 0.914681 R0 sqrt(rho / delta_p)`.
///
/// `pressure_difference` is `p_inf - p_v`; a non-positive difference cannot collapse the
/// cavity and is rejected. Rayleigh (1917), as quoted in PH-05-017 (primary paper not
/// opened; factor verified numerically against the Rayleigh–Plesset integrator).
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive radius, density or pressure
/// difference.
///
/// Terms: PH-05-017
pub fn rayleigh_collapse_time(
    initial_radius: Length,
    pressure_difference: Pressure,
    density: Density,
) -> Result<Time, DispersedError> {
    let r0 = require_positive(initial_radius.value(), "initial radius")?;
    let dp = require_positive(pressure_difference.value(), "pressure difference")?;
    let rho = require_positive(density.value(), "density")?;
    Ok(Time::new(RAYLEIGH_COLLAPSE_FACTOR * r0 * (rho / dp).sqrt()))
}

/// Minnaert resonance frequency of a spherical gas bubble
/// `f_0 = (1 / (2 pi r)) sqrt(3 kappa p / rho_l)`.
///
/// `p` is the ambient liquid pressure. Minnaert (1933), as quoted in PH-05-082 (primary
/// paper not opened).
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive radius, pressure, density or
/// polytropic exponent.
///
/// Terms: PH-05-082
pub fn minnaert_frequency(
    radius: Length,
    ambient_pressure: Pressure,
    liquid_density: Density,
    polytropic_exponent: Dimensionless,
) -> Result<Frequency, DispersedError> {
    let r = require_positive(radius.value(), "bubble radius")?;
    let p = require_positive(ambient_pressure.value(), "ambient pressure")?;
    let rho = require_positive(liquid_density.value(), "liquid density")?;
    let kappa = require_positive(polytropic_exponent.value(), "polytropic exponent")?;
    let omega = (3.0 * kappa * p / rho).sqrt() / r;
    Ok(Frequency::new(omega / (2.0 * std::f64::consts::PI)))
}

/// Minnaert frequency including the surface-tension correction
/// `omega^2 = 3 kappa p / (rho r^2) + 2 (3 kappa - 1) sigma / (rho r^3)`.
///
/// Derived from the linearized Rayleigh–Plesset equation about equilibrium
/// `p_g = p + 2 sigma / r` with a polytropic gas; `p` is the ambient pressure.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for invalid quantities, and
/// [`DispersedError::OutOfRange`] when the restoring term is not positive.
///
/// Terms: PH-05-082
pub fn minnaert_frequency_with_surface_tension(
    radius: Length,
    ambient_pressure: Pressure,
    liquid_density: Density,
    surface_tension: SurfaceTension,
    polytropic_exponent: Dimensionless,
) -> Result<Frequency, DispersedError> {
    let r = require_positive(radius.value(), "bubble radius")?;
    let p = require_positive(ambient_pressure.value(), "ambient pressure")?;
    let rho = require_positive(liquid_density.value(), "liquid density")?;
    let sigma = require_non_negative(surface_tension.value(), "surface tension")?;
    let kappa = require_positive(polytropic_exponent.value(), "polytropic exponent")?;
    let omega_sq =
        3.0 * kappa * p / (rho * r * r) + 2.0 * (3.0 * kappa - 1.0) * sigma / (rho * r * r * r);
    if !omega_sq.is_finite() || omega_sq <= 0.0 {
        return Err(DispersedError::OutOfRange {
            quantity: "surface-tension-corrected Minnaert frequency",
            range: "restoring term > 0",
        });
    }
    Ok(Frequency::new(
        omega_sq.sqrt() / (2.0 * std::f64::consts::PI),
    ))
}

/// Linearized angular frequency of small radial oscillations
/// `omega^2 = (3 kappa p_g - 2 sigma / r) / (rho r^2)`.
///
/// Here `p_g` is the gas pressure at the equilibrium radius `r`. The result is an angular
/// frequency in rad s^-1 (dimension T^-1, carried by [`Frequency`]). The damping term of the
/// linearized equation is returned separately by [`linearized_damping_rate`].
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for invalid quantities and
/// [`DispersedError::OutOfRange`] if the restoring term is not positive.
///
/// Terms: PH-05-082
pub fn linearized_angular_frequency(
    radius: Length,
    gas_pressure: Pressure,
    liquid_density: Density,
    surface_tension: SurfaceTension,
    polytropic_exponent: Dimensionless,
) -> Result<Frequency, DispersedError> {
    let r = require_positive(radius.value(), "bubble radius")?;
    let p_g = require_positive(gas_pressure.value(), "gas pressure")?;
    let rho = require_positive(liquid_density.value(), "liquid density")?;
    let sigma = require_non_negative(surface_tension.value(), "surface tension")?;
    let kappa = require_positive(polytropic_exponent.value(), "polytropic exponent")?;
    let stiffness = 3.0 * kappa * p_g - 2.0 * sigma / r;
    if !stiffness.is_finite() || stiffness <= 0.0 {
        return Err(DispersedError::OutOfRange {
            quantity: "linearized bubble frequency",
            range: "3 kappa p_g - 2 sigma / r > 0",
        });
    }
    Ok(Frequency::new((stiffness / (rho * r * r)).sqrt()))
}

/// Amplitude damping rate of small radial oscillations `beta = 2 mu / (rho r^2)`.
///
/// Corresponds to `x'' + 2 beta x' + omega^2 x = 0` obtained from the linearized
/// Rayleigh–Plesset equation with viscosity `mu`. The amplitude decays as `exp(-beta t)`.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive radius, density or viscosity.
///
/// Terms: PH-05-082
pub fn linearized_damping_rate(
    radius: Length,
    liquid_density: Density,
    dynamic_viscosity: DynamicViscosity,
) -> Result<Frequency, DispersedError> {
    let r = require_positive(radius.value(), "bubble radius")?;
    let rho = require_positive(liquid_density.value(), "liquid density")?;
    let mu = require_positive(dynamic_viscosity.value(), "dynamic viscosity")?;
    Ok(Frequency::new(2.0 * mu / (rho * r * r)))
}

/// Pressure model inside a bubble: an inert vapor cavity or a polytropic gas.
///
/// Terms: PH-05-017, PH-05-082
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InternalPressure {
    /// Constant internal pressure (for example a pure vapor cavity at `p_v`).
    Constant(Pressure),
    /// Polytropic gas `p_g(R) = p_ref * (R_ref / R)^(3 kappa)`.
    Polytropic {
        /// Gas pressure at the reference radius.
        reference_pressure: Pressure,
        /// Reference radius at which `reference_pressure` applies.
        reference_radius: Length,
        /// Polytropic exponent `kappa >= 1` (1 is isothermal, `c_p/c_v` adiabatic).
        exponent: Dimensionless,
    },
}

impl InternalPressure {
    /// Internal pressure at the current bubble radius.
    ///
    /// # Errors
    ///
    /// Returns [`DispersedError::InvalidInput`] for a non-positive radius or invalid
    /// reference quantities.
    ///
    /// Terms: PH-05-017, PH-05-082
    pub fn pressure_at(&self, radius: Length) -> Result<Pressure, DispersedError> {
        let r = require_positive(radius.value(), "bubble radius")?;
        match *self {
            Self::Constant(p) => {
                let p = require_non_negative(p.value(), "internal pressure")?;
                Ok(Pressure::new(p))
            }
            Self::Polytropic {
                reference_pressure,
                reference_radius,
                exponent,
            } => {
                let p_ref = require_non_negative(reference_pressure.value(), "reference pressure")?;
                let r_ref = require_positive(reference_radius.value(), "reference radius")?;
                let kappa = require_non_negative(exponent.value(), "polytropic exponent")?;
                Ok(Pressure::new(p_ref * (r_ref / r).powf(3.0 * kappa)))
            }
        }
    }
}

/// Liquid properties and internal-pressure model for the Rayleigh–Plesset equation.
///
/// Terms: PH-05-082
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BubbleModel {
    /// Liquid density `rho_l`.
    pub liquid_density: Density,
    /// Surface tension `sigma`.
    pub surface_tension: SurfaceTension,
    /// Dynamic viscosity `mu_l`.
    pub dynamic_viscosity: DynamicViscosity,
    /// Internal pressure model.
    pub internal_pressure: InternalPressure,
}

impl BubbleModel {
    fn validate(&self) -> Result<(), DispersedError> {
        require_positive(self.liquid_density.value(), "liquid density")?;
        require_non_negative(self.surface_tension.value(), "surface tension")?;
        require_non_negative(self.dynamic_viscosity.value(), "dynamic viscosity")?;
        let _ = self.internal_pressure.pressure_at(Length::new(1.0))?;
        Ok(())
    }
}

/// Bubble radius and radial velocity.
///
/// Terms: PH-05-082
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BubbleState {
    /// Bubble radius `R`.
    pub radius: Length,
    /// Radial velocity `dR/dt`; negative during collapse.
    pub radius_rate: Velocity,
}

/// One accepted sample of the integrated bubble motion.
///
/// Terms: PH-05-082
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BubbleSample {
    /// Time.
    pub time: Time,
    /// Bubble radius.
    pub radius: Length,
    /// Radial velocity.
    pub radius_rate: Velocity,
}

/// Step-control options for [`integrate_bubble`].
///
/// Terms: PH-05-082
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntegrationOptions {
    /// Largest allowed step.
    pub max_step: Time,
    /// Relative local error tolerance per step (dimensionless).
    pub tolerance: Dimensionless,
    /// Stop when the radius reaches this value; a non-positive value disables the stop.
    pub stop_radius: Length,
}

/// Radial acceleration from the Rayleigh–Plesset equation
/// `rho (R R'' + 3/2 R'^2) = p_B(R) - p_inf - 2 sigma / R - 4 mu R' / R`.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive radius or liquid density, a
/// negative surface tension, viscosity, ambient pressure, or an invalid internal pressure.
///
/// Terms: PH-05-082
pub fn rayleigh_plesset_acceleration(
    state: BubbleState,
    model: &BubbleModel,
    ambient_pressure: Pressure,
) -> Result<Acceleration, DispersedError> {
    let r = require_positive(state.radius.value(), "bubble radius")?;
    let u = state.radius_rate.value();
    if !u.is_finite() {
        return Err(DispersedError::InvalidInput {
            quantity: "radial velocity",
            reason: "must be finite",
        });
    }
    let rho = require_positive(model.liquid_density.value(), "liquid density")?;
    let sigma = require_non_negative(model.surface_tension.value(), "surface tension")?;
    let mu = require_non_negative(model.dynamic_viscosity.value(), "dynamic viscosity")?;
    let p_inf = require_non_negative(ambient_pressure.value(), "ambient pressure")?;
    let p_internal = model.internal_pressure.pressure_at(state.radius)?.value();
    let acc =
        (p_internal - p_inf - 2.0 * sigma / r - 4.0 * mu * u / r) / (rho * r) - 1.5 * u * u / r;
    Ok(Acceleration::new(acc))
}

fn rk4_step<F>(derivative: &F, r: f64, u: f64, t: f64, h: f64) -> Option<(f64, f64)>
where
    F: Fn(f64, f64, f64) -> Option<(f64, f64)>,
{
    let (dr1, du1) = derivative(r, u, t)?;
    let (dr2, du2) = derivative(r + 0.5 * h * dr1, u + 0.5 * h * du1, t + 0.5 * h)?;
    let (dr3, du3) = derivative(r + 0.5 * h * dr2, u + 0.5 * h * du2, t + 0.5 * h)?;
    let (dr4, du4) = derivative(r + h * dr3, u + h * du3, t + h)?;
    let r_new = r + h * (dr1 + 2.0 * dr2 + 2.0 * dr3 + dr4) / 6.0;
    let u_new = u + h * (du1 + 2.0 * du2 + 2.0 * du3 + du4) / 6.0;
    if r_new.is_finite() && u_new.is_finite() {
        Some((r_new, u_new))
    } else {
        None
    }
}

/// Integrate the Rayleigh–Plesset equation with adaptive RK4 step doubling.
///
/// `ambient_pressure(t)` supplies `p_inf(t)`. Samples are returned at the initial time and at
/// every accepted step. Steps are adapted by comparing one full RK4 step with two half steps;
/// the integration stops early when the radius falls to `options.stop_radius` or becomes
/// non-positive. The step sequence is deterministic (no randomness).
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive radius or zero time span with
/// invalid options, and [`DispersedError::NotConverged`] if the step size would underflow.
///
/// Terms: PH-05-082
pub fn integrate_bubble<F>(
    initial: BubbleState,
    model: &BubbleModel,
    ambient_pressure: F,
    t_end: Time,
    options: &IntegrationOptions,
) -> Result<Vec<BubbleSample>, DispersedError>
where
    F: Fn(Time) -> Pressure,
{
    let r0 = require_positive(initial.radius.value(), "initial radius")?;
    let u0 = initial.radius_rate.value();
    if !u0.is_finite() {
        return Err(DispersedError::InvalidInput {
            quantity: "initial radial velocity",
            reason: "must be finite",
        });
    }
    model.validate()?;
    let t_end_value = require_non_negative(t_end.value(), "integration end time")?;
    let max_step = require_positive(options.max_step.value(), "maximum step")?;
    let tolerance = require_positive(options.tolerance.value(), "tolerance")?;
    let stop_radius = require_non_negative(options.stop_radius.value(), "stop radius")?;

    let mut samples = vec![BubbleSample {
        time: Time::new(0.0),
        radius: Length::new(r0),
        radius_rate: Velocity::new(u0),
    }];
    if t_end_value == 0.0 || (stop_radius > 0.0 && r0 <= stop_radius) {
        return Ok(samples);
    }

    let derivative = |r: f64, u: f64, t: f64| -> Option<(f64, f64)> {
        if !(r.is_finite() && r > 0.0 && u.is_finite() && t.is_finite()) {
            return None;
        }
        let state = BubbleState {
            radius: Length::new(r),
            radius_rate: Velocity::new(u),
        };
        let p_inf = ambient_pressure(Time::new(t));
        match rayleigh_plesset_acceleration(state, model, p_inf) {
            Ok(acc) => Some((u, acc.value())),
            Err(_) => None,
        }
    };

    let r_floor = (r0 * 1.0e-12).max(stop_radius);
    let u_floor = (r0 / t_end_value * 1.0e-12).max(1.0e-300);
    let min_step = 1.0e-15 * t_end_value.max(1.0e-30);

    let mut t = 0.0_f64;
    let mut r = r0;
    let mut u = u0;
    let mut step = max_step.min(t_end_value - t);
    let mut steps: usize = 0;

    while t < t_end_value && (t_end_value - t) > 1.0e-15 * t_end_value {
        if steps >= 1_000_000 {
            return Err(DispersedError::NotConverged {
                procedure: "Rayleigh-Plesset integration",
            });
        }
        let remaining = t_end_value - t;
        let h = step.min(remaining);
        if h <= 0.0 {
            break;
        }

        let full = rk4_step(&derivative, r, u, t, h);
        let half = match full {
            Some((rf, uf)) => rk4_step(&derivative, r, u, t, 0.5 * h).and_then(|(rm, um)| {
                rk4_step(&derivative, rm, um, t + 0.5 * h, 0.5 * h).map(|hh| (rf, uf, hh))
            }),
            None => None,
        };

        let Some((rf, uf, (rh, uh))) = half else {
            let new_step = 0.5 * h;
            if new_step < min_step {
                return Err(DispersedError::NotConverged {
                    procedure: "Rayleigh-Plesset integration",
                });
            }
            step = new_step;
            continue;
        };

        let err_r = (rh - rf).abs() / 15.0;
        let err_u = (uh - uf).abs() / 15.0;
        let scale_r = rh.abs().max(r_floor);
        let scale_u = uh.abs().max(u_floor);
        let e = (err_r / (tolerance * scale_r)).max(err_u / (tolerance * scale_u));

        if e.is_finite() && e <= 1.0 {
            let factor = if e > 0.0 { 0.9 * e.powf(-0.2) } else { 2.0 };
            t += h;
            r = rh;
            u = uh;
            samples.push(BubbleSample {
                time: Time::new(t),
                radius: Length::new(r),
                radius_rate: Velocity::new(u),
            });
            steps += 1;
            if stop_radius > 0.0 && r <= stop_radius {
                break;
            }
            step = (h * factor.clamp(0.2, 2.0)).min(max_step);
        } else {
            let factor = if e.is_finite() && e > 0.0 {
                0.9 * e.powf(-0.2)
            } else {
                0.1
            };
            let new_step = h * factor.clamp(0.1, 0.5);
            if new_step < min_step {
                return Err(DispersedError::NotConverged {
                    procedure: "Rayleigh-Plesset integration",
                });
            }
            step = new_step;
        }
    }

    Ok(samples)
}
