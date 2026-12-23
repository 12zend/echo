//! Terminal velocities and dimensionless numbers of bubbles and particles.
//!
//! Terms: PH-05-082, PH-05-083, PH-05-086

use echo_core::units::{Acceleration, Density, Dimensionless, Length, Velocity};

use super::{
    DispersedError, DynamicViscosity, SurfaceTension, require_finite, require_non_negative,
    require_positive,
};

/// Largest Reynolds number accepted by the Schiller–Naumann drag correlation.
///
/// The card quotes the correlation for `Re_p <= 1000` (approximately).
const SCHILLER_NAUMANN_MAX_RE: f64 = 1000.0;

/// Interface condition of a gas bubble in a liquid.
///
/// Terms: PH-05-082
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BubbleInterface {
    /// Clean interface: the tangential stress is continuous, so the gas viscosity matters
    /// (Hadamard–Rybczynski).
    Clean,
    /// Contaminated interface: surfactant immobilizes the interface, which then behaves as
    /// a rigid sphere (Stokes).
    Contaminated,
}

/// Reynolds number `Re = rho * v * d / mu`.
///
/// `diameter` is the bubble diameter `2r` for bubbles and the particle diameter for
/// settling particles, matching the definitions in the cards.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive density, diameter or viscosity,
/// or a negative speed.
///
/// Terms: PH-05-082, PH-05-083
pub fn reynolds_number(
    density: Density,
    speed: Velocity,
    diameter: Length,
    dynamic_viscosity: DynamicViscosity,
) -> Result<Dimensionless, DispersedError> {
    let rho = require_positive(density.value(), "density")?;
    let v = require_non_negative(speed.value(), "speed")?;
    let d = require_positive(diameter.value(), "diameter")?;
    let mu = require_positive(dynamic_viscosity.value(), "dynamic viscosity")?;
    Ok(Dimensionless::new(rho * v * d / mu))
}

/// Eötvös (Bond) number `Eo = Bo = delta_rho * g * D^2 / sigma`.
///
/// `delta_rho` is the density difference between the dispersed and continuous phases and
/// `D` is the equivalent diameter. Positive for a bubble or a water drop in air.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for a non-positive diameter, gravity or surface
/// tension.
///
/// Terms: PH-05-082, PH-05-086
pub fn bond_number(
    delta_density: Density,
    gravity: Acceleration,
    diameter: Length,
    surface_tension: SurfaceTension,
) -> Result<Dimensionless, DispersedError> {
    let drho = require_finite(delta_density.value(), "density difference")?;
    let g = require_positive(gravity.value(), "gravity")?;
    let d = require_positive(diameter.value(), "diameter")?;
    let sigma = require_positive(surface_tension.value(), "surface tension")?;
    Ok(Dimensionless::new(drho * g * d * d / sigma))
}

/// Eötvös number; synonym of [`bond_number`].
///
/// Terms: PH-05-082
pub fn eotvos_number(
    delta_density: Density,
    gravity: Acceleration,
    diameter: Length,
    surface_tension: SurfaceTension,
) -> Result<Dimensionless, DispersedError> {
    bond_number(delta_density, gravity, diameter, surface_tension)
}

/// Morton number `Mo = g * mu_l^4 * delta_rho / (rho_l^2 * sigma^3)`.
///
/// Uses the liquid viscosity, liquid density, density difference and surface tension, as in
/// the Grace diagram. Zero gravity or zero density difference gives zero.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive liquid density, liquid
/// viscosity or surface tension.
///
/// Terms: PH-05-082
pub fn morton_number(
    gravity: Acceleration,
    liquid_density: Density,
    liquid_viscosity: DynamicViscosity,
    delta_density: Density,
    surface_tension: SurfaceTension,
) -> Result<Dimensionless, DispersedError> {
    let g = require_non_negative(gravity.value(), "gravity")?;
    let rho = require_positive(liquid_density.value(), "liquid density")?;
    let mu = require_positive(liquid_viscosity.value(), "liquid viscosity")?;
    let drho = require_finite(delta_density.value(), "density difference")?;
    let sigma = require_positive(surface_tension.value(), "surface tension")?;
    Ok(Dimensionless::new(
        g * mu.powi(4) * drho / (rho * rho * sigma.powi(3)),
    ))
}

/// Weber number `We = rho * U^2 * D / sigma`.
///
/// `density` is the density of the phase whose inertia deforms the drop (air for a falling
/// raindrop), `U` the relative speed and `D` the drop diameter.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive density, diameter or surface
/// tension, or a negative speed.
///
/// Terms: PH-05-086
pub fn weber_number(
    density: Density,
    speed: Velocity,
    diameter: Length,
    surface_tension: SurfaceTension,
) -> Result<Dimensionless, DispersedError> {
    let rho = require_positive(density.value(), "density")?;
    let u = require_non_negative(speed.value(), "speed")?;
    let d = require_positive(diameter.value(), "diameter")?;
    let sigma = require_positive(surface_tension.value(), "surface tension")?;
    Ok(Dimensionless::new(rho * u * u * d / sigma))
}

/// Stokes settling velocity of a small sphere `v = (rho_p - rho_f) g d^2 / (18 mu)`.
///
/// Valid for `Re_p << 1`. The result is signed along gravity: positive when the particle is
/// denser than the fluid, negative when it rises. Stokes (1851), as stated in PH-05-083
/// (primary source not opened; the formula is standard).
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive densities, gravity, diameter or
/// viscosity.
///
/// Terms: PH-05-083
pub fn stokes_settling_velocity(
    particle_density: Density,
    fluid_density: Density,
    gravity: Acceleration,
    diameter: Length,
    dynamic_viscosity: DynamicViscosity,
) -> Result<Velocity, DispersedError> {
    let rho_p = require_positive(particle_density.value(), "particle density")?;
    let rho_f = require_positive(fluid_density.value(), "fluid density")?;
    let g = require_positive(gravity.value(), "gravity")?;
    let d = require_positive(diameter.value(), "diameter")?;
    let mu = require_positive(dynamic_viscosity.value(), "dynamic viscosity")?;
    Ok(Velocity::new((rho_p - rho_f) * g * d * d / (18.0 * mu)))
}

/// Hadamard–Rybczynski rise velocity of a clean spherical bubble.
///
/// `v = (2/3) * (delta_rho g r^2 / mu_l) * (mu_l + mu_g) / (2 mu_l + 3 mu_g)`.
/// The result is positive for a bubble lighter than the liquid (`delta_rho = rho_l - rho_g`).
/// Limits: `mu_g -> infinity` gives the rigid-sphere `(2/9) delta_rho g r^2 / mu_l`;
/// `mu_g -> 0` gives `(1/3) delta_rho g r^2 / mu_l`. Hadamard (1911), Rybczynski (1911), as
/// quoted in PH-05-082 (primary sources not opened).
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive bubble radius, gravity or liquid
/// viscosity, a negative gas viscosity, or a non-finite density difference.
///
/// Terms: PH-05-082
pub fn hadamard_rybczynski_velocity(
    bubble_radius: Length,
    delta_density: Density,
    gravity: Acceleration,
    liquid_viscosity: DynamicViscosity,
    gas_viscosity: DynamicViscosity,
) -> Result<Velocity, DispersedError> {
    let r = require_positive(bubble_radius.value(), "bubble radius")?;
    let drho = require_finite(delta_density.value(), "density difference")?;
    let g = require_positive(gravity.value(), "gravity")?;
    let mu_l = require_positive(liquid_viscosity.value(), "liquid viscosity")?;
    let mu_g = require_non_negative(gas_viscosity.value(), "gas viscosity")?;
    let ratio = (mu_l + mu_g) / (2.0 * mu_l + 3.0 * mu_g);
    Ok(Velocity::new(
        (2.0 / 3.0) * (drho * g * r * r / mu_l) * ratio,
    ))
}

/// Stokes rise velocity of a contaminated (rigid-interface) spherical bubble.
///
/// `v = (2/9) delta_rho g r^2 / mu_l`, the `mu_g -> infinity` limit of
/// [`hadamard_rybczynski_velocity`]. With a surfactant-covered interface the tangential
/// velocity vanishes and the bubble drag equals that of a solid sphere.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive radius, gravity or liquid
/// viscosity, or a non-finite density difference.
///
/// Terms: PH-05-082
pub fn rigid_sphere_rise_velocity(
    bubble_radius: Length,
    delta_density: Density,
    gravity: Acceleration,
    liquid_viscosity: DynamicViscosity,
) -> Result<Velocity, DispersedError> {
    let r = require_positive(bubble_radius.value(), "bubble radius")?;
    let drho = require_finite(delta_density.value(), "density difference")?;
    let g = require_positive(gravity.value(), "gravity")?;
    let mu_l = require_positive(liquid_viscosity.value(), "liquid viscosity")?;
    Ok(Velocity::new((2.0 / 9.0) * drho * g * r * r / mu_l))
}

/// Largest Reynolds number (diameter-based) at which the Hadamard–Rybczynski speed is accepted.
/// The first inertial correction to the drag is of relative order `Re / 8`, about 3 % here.
const CLEAN_BUBBLE_MAX_RE: f64 = 0.2;

/// Rise speed of a small spherical gas bubble, selecting the interface behaviour.
///
/// [`BubbleInterface::Clean`] uses Hadamard–Rybczynski, only for `Re <= 0.2` (bubble radii of a
/// few tens of micrometres in water). [`BubbleInterface::Contaminated`] is a rigid sphere with
/// the Schiller–Naumann drag, up to `Re = 1000`. A bubble that large may no longer be spherical;
/// check the Eötvös number ([`eotvos_number`]) against the shape regime.
///
/// # Errors
///
/// [`DispersedError::InvalidInput`] for non-positive radius, densities, gravity or liquid
/// viscosity. [`DispersedError::OutOfRange`] if the gas is not lighter than the liquid, or if the
/// Reynolds number is outside the range above.
///
/// Terms: PH-05-082
pub fn bubble_terminal_velocity(
    bubble_radius: Length,
    liquid_density: Density,
    gas_density: Density,
    gravity: Acceleration,
    liquid_viscosity: DynamicViscosity,
    gas_viscosity: DynamicViscosity,
    interface: BubbleInterface,
) -> Result<Velocity, DispersedError> {
    let delta_density = Density::new(liquid_density.value() - gas_density.value());
    if delta_density.value() <= 0.0 {
        return Err(DispersedError::OutOfRange {
            quantity: "bubble density difference",
            range: "gas density < liquid density",
        });
    }
    let diameter = Length::new(2.0 * bubble_radius.value());
    match interface {
        BubbleInterface::Clean => {
            let speed = hadamard_rybczynski_velocity(
                bubble_radius,
                delta_density,
                gravity,
                liquid_viscosity,
                gas_viscosity,
            )?;
            let re = reynolds_number(liquid_density, speed, diameter, liquid_viscosity)?;
            if re.value() > CLEAN_BUBBLE_MAX_RE {
                return Err(DispersedError::OutOfRange {
                    quantity: "clean bubble Reynolds number",
                    range: "0 < Re <= 0.2",
                });
            }
            Ok(speed)
        }
        BubbleInterface::Contaminated => {
            // A light sphere: the settling speed is negative, so the rise speed is its magnitude.
            let settling = schiller_naumann_terminal_velocity(
                gas_density,
                liquid_density,
                gravity,
                diameter,
                liquid_viscosity,
            )?;
            Ok(Velocity::new(-settling.value()))
        }
    }
}

/// Schiller–Naumann drag coefficient `C_D = 24/Re * (1 + 0.15 Re^0.687)`.
///
/// Schiller & Naumann (1933), as quoted in PH-05-083. The correlation is accepted for
/// `0 < Re <= 1000`; outside that range an error is returned rather than extrapolating.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for `Re <= 0` and
/// [`DispersedError::OutOfRange`] for `Re > 1000`.
///
/// Terms: PH-05-083
pub fn schiller_naumann_drag_coefficient(
    reynolds: Dimensionless,
) -> Result<Dimensionless, DispersedError> {
    let re = require_positive(reynolds.value(), "Reynolds number")?;
    if re > SCHILLER_NAUMANN_MAX_RE {
        return Err(DispersedError::OutOfRange {
            quantity: "Schiller-Naumann drag coefficient",
            range: "0 < Re <= 1000",
        });
    }
    let cd = 24.0 / re * (1.0 + 0.15 * re.powf(0.687));
    Ok(Dimensionless::new(cd))
}

/// Terminal velocity of a spherical particle from the Schiller–Naumann drag balance.
///
/// Solves `C_D(Re) Re^2 = (4/3) |delta_rho| g d^3 rho_f / mu^2` for `Re` in `(0, 1000]` by
/// bisection, then converts `v = Re mu / (rho_f d)`. The result is signed along gravity:
/// positive for a denser particle, negative for a lighter one. The drag balance is
/// `(pi d^3 / 6) delta_rho g = (pi d^2 / 8) C_D rho_f v^2`.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive densities, gravity, diameter or
/// viscosity, and [`DispersedError::OutOfRange`] when the balance requires `Re > 1000`.
///
/// Terms: PH-05-083
pub fn schiller_naumann_terminal_velocity(
    particle_density: Density,
    fluid_density: Density,
    gravity: Acceleration,
    diameter: Length,
    fluid_viscosity: DynamicViscosity,
) -> Result<Velocity, DispersedError> {
    let rho_p = require_positive(particle_density.value(), "particle density")?;
    let rho_f = require_positive(fluid_density.value(), "fluid density")?;
    let g = require_positive(gravity.value(), "gravity")?;
    let d = require_positive(diameter.value(), "diameter")?;
    let mu = require_positive(fluid_viscosity.value(), "fluid viscosity")?;

    let delta_rho = rho_p - rho_f;
    if delta_rho == 0.0 {
        return Ok(Velocity::new(0.0));
    }
    let magnitude = delta_rho.abs();

    // Right-hand side of the drag balance expressed as a function of Re.
    let target = (4.0 / 3.0) * magnitude * g * d * d * d * rho_f / (mu * mu);

    let drag_re = |re: f64| 24.0 * re * (1.0 + 0.15 * re.powf(0.687));

    let mut hi = (target / 24.0).max(1.0e-300);
    if hi > SCHILLER_NAUMANN_MAX_RE {
        hi = SCHILLER_NAUMANN_MAX_RE;
    }
    while drag_re(hi) < target && hi < SCHILLER_NAUMANN_MAX_RE {
        hi = (hi * 2.0).min(SCHILLER_NAUMANN_MAX_RE);
    }
    if drag_re(hi) < target {
        return Err(DispersedError::OutOfRange {
            quantity: "Schiller-Naumann terminal velocity",
            range: "0 < Re <= 1000",
        });
    }

    let mut lo = 0.0_f64;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if drag_re(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1.0e-15 * hi.max(1.0e-300) {
            break;
        }
    }
    let re = 0.5 * (lo + hi);
    let speed = re * mu / (rho_f * d);
    let signed = if delta_rho >= 0.0 { speed } else { -speed };
    Ok(Velocity::new(signed))
}
