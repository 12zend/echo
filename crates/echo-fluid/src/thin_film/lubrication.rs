//! Analytic lubrication solutions: Nusselt film, leveling, Marangoni flow,
//! Rayleigh–Taylor rupture and wine-tear scales.
//!
//! Terms: PH-05-061, PH-05-063, PH-05-085

use echo_core::units::{
    Acceleration, Density, Dimensionless, Frequency, InverseLength, Length, Velocity,
};

use super::{
    DynamicViscosity, FlowRatePerWidth, SurfaceTension, SurfaceTensionGradient, ThinFilmError,
    require_finite, require_non_negative, require_positive,
};

/// Physical parameters of a liquid film on a plane inclined by `inclination`
/// from the horizontal.
///
/// Terms: PH-05-061, PH-05-085
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilmProperties {
    /// Liquid density `rho`.
    pub density: Density,
    /// Dynamic viscosity `mu`.
    pub viscosity: DynamicViscosity,
    /// Surface tension `sigma` (may be zero when capillarity is neglected).
    pub surface_tension: SurfaceTension,
    /// Gravitational acceleration `g`.
    pub gravity: Acceleration,
    /// Plane inclination from the horizontal, in radians, in `[0, pi/2]`.
    pub inclination: Dimensionless,
}

impl FilmProperties {
    /// Validates `rho > 0`, `mu > 0`, `sigma >= 0`, `g >= 0`, and
    /// `0 <= inclination <= pi/2`.
    ///
    /// Terms: PH-05-085
    pub fn new(
        density: Density,
        viscosity: DynamicViscosity,
        surface_tension: SurfaceTension,
        gravity: Acceleration,
        inclination: Dimensionless,
    ) -> Result<Self, ThinFilmError> {
        let props = Self {
            density,
            viscosity,
            surface_tension,
            gravity,
            inclination,
        };
        props.validate()?;
        Ok(props)
    }

    pub(crate) fn validate(&self) -> Result<(), ThinFilmError> {
        require_positive(self.density.value(), "density")?;
        require_positive(self.viscosity.value(), "viscosity")?;
        require_non_negative(self.surface_tension.value(), "surface tension")?;
        require_non_negative(self.gravity.value(), "gravity")?;
        let theta = require_finite(self.inclination.value(), "inclination")?;
        if !(0.0..=std::f64::consts::FRAC_PI_2).contains(&theta) {
            return Err(ThinFilmError::OutOfRange {
                quantity: "film inclination",
                range: "0 <= theta <= pi/2 rad",
            });
        }
        Ok(())
    }

    /// `rho g sin(theta) / (3 mu)` in `kg m^-2 s^-1`? Used internally as the
    /// Nusselt flux coefficient `s`.
    pub(crate) fn driving(&self) -> f64 {
        self.density.value() * self.gravity.value() * self.inclination.value().sin()
    }

    /// `mu` (Pa s).
    pub(crate) fn mu(&self) -> f64 {
        self.viscosity.value()
    }
}

/// Nusselt velocity profile `u(y) = (rho g sin(theta)/(2 mu)) (2 h y - y^2)`
/// at height `y` (`0 <= y <= h`) above the no-slip wall.
///
/// Derived from `mu u'' = -rho g sin(theta)`, `u(0) = 0`, `u'(h) = 0`.
/// Card `PH-05-085` T0 (Nusselt 1916, unverified).
///
/// Terms: PH-05-085
pub fn nusselt_velocity(
    props: &FilmProperties,
    thickness: Length,
    depth_from_wall: Length,
) -> Result<Velocity, ThinFilmError> {
    props.validate()?;
    let h = require_positive(thickness.value(), "film thickness")?;
    let y = require_finite(depth_from_wall.value(), "depth from wall")?;
    if y < 0.0 || y > h {
        return Err(ThinFilmError::OutOfRange {
            quantity: "depth from wall",
            range: "0 <= y <= h",
        });
    }
    let s = props.driving() / (2.0 * props.mu());
    Ok(Velocity::new(s * (2.0 * h * y - y * y)))
}

/// Nusselt surface velocity `u_s = rho g sin(theta) h^2 / (2 mu)`.
///
/// Terms: PH-05-085
pub fn nusselt_surface_velocity(
    props: &FilmProperties,
    thickness: Length,
) -> Result<Velocity, ThinFilmError> {
    props.validate()?;
    let h = require_positive(thickness.value(), "film thickness")?;
    let u = props.driving() * h * h / (2.0 * props.mu());
    Ok(Velocity::new(u))
}

/// Nusselt mean velocity `Q / h = rho g sin(theta) h^2 / (3 mu)`.
///
/// Terms: PH-05-085
pub fn nusselt_mean_velocity(
    props: &FilmProperties,
    thickness: Length,
) -> Result<Velocity, ThinFilmError> {
    props.validate()?;
    let h = require_positive(thickness.value(), "film thickness")?;
    let u = props.driving() * h * h / (3.0 * props.mu());
    Ok(Velocity::new(u))
}

/// Nusselt flow rate per unit width `Q = rho g sin(theta) h^3 / (3 mu)`.
///
/// Returns zero for zero thickness and for `theta = 0`.
///
/// Terms: PH-05-085
pub fn nusselt_flux(
    props: &FilmProperties,
    thickness: Length,
) -> Result<FlowRatePerWidth, ThinFilmError> {
    props.validate()?;
    let h = require_non_negative(thickness.value(), "film thickness")?;
    let q = props.driving() * h.powi(3) / (3.0 * props.mu());
    Ok(FlowRatePerWidth::new(q))
}

/// Linear leveling decay rate of a Fourier mode with wavenumber `k` on a film
/// of mean thickness `h`:
/// `rate = (h^3/(3 mu)) (rho g cos(theta) k^2 + sigma k^4)`.
///
/// On a horizontal plane (`theta = 0`) this is `sigma h^3 k^4 / (3 mu)`.
///
/// Terms: PH-05-085
pub fn leveling_decay_rate(
    props: &FilmProperties,
    thickness: Length,
    wavenumber: InverseLength,
) -> Result<Frequency, ThinFilmError> {
    props.validate()?;
    let h = require_non_negative(thickness.value(), "film thickness")?;
    let k = require_non_negative(wavenumber.value(), "wavenumber")?;
    let mobility = h.powi(3) / (3.0 * props.mu());
    let normal =
        props.density.value() * props.gravity.value() * props.inclination.value().cos() * k * k;
    let capillary = props.surface_tension.value() * k.powi(4);
    Ok(Frequency::new(mobility * (normal + capillary)))
}

/// Velocity profile of a free film driven only by a uniform surface tension
/// gradient `G = d sigma / dx` (no pressure gradient): `u(y) = G y / mu`.
///
/// Derived from `mu u'' = 0`, `u(0) = 0`, `mu u'(h) = G`.
///
/// Terms: PH-05-061, PH-05-063
pub fn marangoni_free_film_velocity_profile(
    gradient: SurfaceTensionGradient,
    viscosity: DynamicViscosity,
    thickness: Length,
    depth_from_wall: Length,
) -> Result<Velocity, ThinFilmError> {
    let g = require_finite(gradient.value(), "surface tension gradient")?;
    let mu = require_positive(viscosity.value(), "viscosity")?;
    let h = require_positive(thickness.value(), "film thickness")?;
    let y = require_finite(depth_from_wall.value(), "depth from wall")?;
    if y < 0.0 || y > h {
        return Err(ThinFilmError::OutOfRange {
            quantity: "depth from wall",
            range: "0 <= y <= h",
        });
    }
    Ok(Velocity::new(g / mu * y))
}

/// Surface velocity `u_s = G h / mu` of a free film driven by a uniform
/// surface tension gradient.
///
/// Terms: PH-05-061, PH-05-063
pub fn marangoni_free_film_surface_velocity(
    gradient: SurfaceTensionGradient,
    viscosity: DynamicViscosity,
    thickness: Length,
) -> Result<Velocity, ThinFilmError> {
    let g = require_finite(gradient.value(), "surface tension gradient")?;
    let mu = require_positive(viscosity.value(), "viscosity")?;
    let h = require_positive(thickness.value(), "film thickness")?;
    Ok(Velocity::new(g * h / mu))
}

/// Flux per unit width `Q = G h^2 / (2 mu)` of a free film driven by a uniform
/// surface tension gradient.
///
/// Terms: PH-05-061, PH-05-063
pub fn marangoni_free_film_flux(
    gradient: SurfaceTensionGradient,
    viscosity: DynamicViscosity,
    thickness: Length,
) -> Result<FlowRatePerWidth, ThinFilmError> {
    let g = require_finite(gradient.value(), "surface tension gradient")?;
    let mu = require_positive(viscosity.value(), "viscosity")?;
    let h = require_positive(thickness.value(), "film thickness")?;
    Ok(FlowRatePerWidth::new(g * h * h / (2.0 * mu)))
}

/// Surface velocity `u_s = G d / (4 mu)` of a closed layer of depth `d`
/// driven by a uniform surface tension gradient with zero net flux (card
/// `PH-05-061` §10 analytic layer solution).
///
/// The pressure gradient adjusts to `p_x = 3 G / (2 d)` so that `Q = 0`.
///
/// Terms: PH-05-061
pub fn marangoni_closed_layer_surface_velocity(
    gradient: SurfaceTensionGradient,
    viscosity: DynamicViscosity,
    depth: Length,
) -> Result<Velocity, ThinFilmError> {
    let g = require_finite(gradient.value(), "surface tension gradient")?;
    let mu = require_positive(viscosity.value(), "viscosity")?;
    let d = require_positive(depth.value(), "layer depth")?;
    Ok(Velocity::new(g * d / (4.0 * mu)))
}

/// Velocity profile `u(y) = -(G/(2 mu)) y + (3 G/(4 mu d)) y^2` of a closed
/// layer with zero net flux.
///
/// Terms: PH-05-061
pub fn marangoni_closed_layer_velocity_profile(
    gradient: SurfaceTensionGradient,
    viscosity: DynamicViscosity,
    depth: Length,
    depth_from_wall: Length,
) -> Result<Velocity, ThinFilmError> {
    let g = require_finite(gradient.value(), "surface tension gradient")?;
    let mu = require_positive(viscosity.value(), "viscosity")?;
    let d = require_positive(depth.value(), "layer depth")?;
    let y = require_finite(depth_from_wall.value(), "depth from wall")?;
    if y < 0.0 || y > d {
        return Err(ThinFilmError::OutOfRange {
            quantity: "depth from wall",
            range: "0 <= y <= d",
        });
    }
    let u = -g / (2.0 * mu) * y + 3.0 * g / (4.0 * mu * d) * y * y;
    Ok(Velocity::new(u))
}

/// Rayleigh–Taylor linear growth rate of a thin film supported under a
/// horizontal surface (heavy liquid above gas):
/// `omega(k) = (h^3/(3 mu)) (rho g k^2 - sigma k^4)`.
///
/// The result is signed: positive values grow, negative values decay
/// (the cutoff is `k_c = sqrt(rho g / sigma)`). Derived from the lubrication
/// equation with the hydrostatic pressure `p = rho g h - sigma h_xx` for the
/// inverted layer.
///
/// Terms: PH-05-085
pub fn rayleigh_taylor_growth_rate(
    viscosity: DynamicViscosity,
    density: Density,
    gravity: Acceleration,
    surface_tension: SurfaceTension,
    thickness: Length,
    wavenumber: InverseLength,
) -> Result<Frequency, ThinFilmError> {
    let mu = require_positive(viscosity.value(), "viscosity")?;
    let rho = require_positive(density.value(), "density")?;
    let g = require_non_negative(gravity.value(), "gravity")?;
    let sigma = require_non_negative(surface_tension.value(), "surface tension")?;
    let h = require_positive(thickness.value(), "film thickness")?;
    let k = require_positive(wavenumber.value(), "wavenumber")?;
    let rate = h.powi(3) / (3.0 * mu) * (rho * g * k * k - sigma * k.powi(4));
    Ok(Frequency::new(rate))
}

/// Wavenumber of maximum Rayleigh–Taylor growth `k_max = sqrt(rho g / (2 sigma))`.
///
/// Requires `sigma > 0` and `rho g > 0`.
///
/// Terms: PH-05-085
pub fn most_unstable_wavenumber(
    density: Density,
    gravity: Acceleration,
    surface_tension: SurfaceTension,
) -> Result<InverseLength, ThinFilmError> {
    let rho = require_positive(density.value(), "density")?;
    let g = require_positive(gravity.value(), "gravity")?;
    let sigma = require_positive(surface_tension.value(), "surface tension")?;
    Ok(InverseLength::new((rho * g / (2.0 * sigma)).sqrt()))
}

/// Maximum Rayleigh–Taylor growth rate `(h^3/(3 mu)) (rho g)^2 / (4 sigma)`.
///
/// Terms: PH-05-085
pub fn max_rayleigh_taylor_growth_rate(
    viscosity: DynamicViscosity,
    density: Density,
    gravity: Acceleration,
    surface_tension: SurfaceTension,
    thickness: Length,
) -> Result<Frequency, ThinFilmError> {
    let mu = require_positive(viscosity.value(), "viscosity")?;
    let rho = require_positive(density.value(), "density")?;
    let g = require_positive(gravity.value(), "gravity")?;
    let sigma = require_positive(surface_tension.value(), "surface tension")?;
    let h = require_positive(thickness.value(), "film thickness")?;
    Ok(Frequency::new(
        h.powi(3) / (3.0 * mu) * (rho * g) * (rho * g) / (4.0 * sigma),
    ))
}

/// Order-of-magnitude thickness of a climbing wine tear from the steady balance
/// between Marangoni upward stress `G = d sigma / dx` and gravity:
/// `h = 3 G / (2 rho g)`.
///
/// The function is an order estimate (card `PH-05-063` T1 balance); the O(1)
/// factor follows from `Q = h^2 G/(2 mu) - rho g h^3/(3 mu) = 0` at the tear
/// front. Evaporation and concentration transport are not solved here.
///
/// Terms: PH-05-063
pub fn wine_tear_thickness_scale(
    surface_tension_gradient: SurfaceTensionGradient,
    density: Density,
    gravity: Acceleration,
) -> Result<Length, ThinFilmError> {
    let g = require_non_negative(surface_tension_gradient.value(), "surface tension gradient")?;
    let rho = require_positive(density.value(), "density")?;
    let grav = require_positive(gravity.value(), "gravity")?;
    Ok(Length::new(3.0 * g / (2.0 * rho * grav)))
}

/// Order-of-magnitude climbing height of a wine tear from a surface tension
/// difference `delta_sigma`: `h = sqrt(delta_sigma / (rho g))` (balance of the
/// Marangoni traction difference against hydrostatic pressure over the height).
///
/// This is a scale estimate, not a solved self-similar profile; the card
/// `PH-05-063` §10 lists the steady problem as unverified.
///
/// Terms: PH-05-063
pub fn wine_tear_height_scale(
    surface_tension_difference: SurfaceTension,
    density: Density,
    gravity: Acceleration,
) -> Result<Length, ThinFilmError> {
    let ds = require_non_negative(
        surface_tension_difference.value(),
        "surface tension difference",
    )?;
    let rho = require_positive(density.value(), "density")?;
    let grav = require_positive(gravity.value(), "gravity")?;
    Ok(Length::new((ds / (rho * grav)).sqrt()))
}
