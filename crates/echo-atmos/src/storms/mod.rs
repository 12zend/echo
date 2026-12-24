//! Storm phenomena: tornado and tropical cyclone vortices, extratropical cyclones and
//! frontogenesis, downbursts, gust fronts, supercells, blowing snow, dust storms and wet
//! snow accretion.
//!
//! The models are reduced (T1) analytic relations from the cards in `cards/s09`. Physical
//! constants and empirical numbers are passed by the caller; defaults and sources live in
//! `params/atmos/storms.toml` and in the labs.
//!
//! Terms: PH-09-028, PH-09-029, PH-09-030, PH-09-031, PH-09-043, PH-09-044,
//! PH-09-045, PH-09-049, PH-09-050, PH-09-051

use core::f64::consts::{E, PI};
use std::fmt;

use echo_core::units::{
    Acceleration, Density, Dimensionless, Frequency, Length, Pressure, Temperature, Time, Velocity,
};

/// Errors of the storm models (outside the range of the T1 relations).
#[derive(Debug, Clone, PartialEq)]
pub enum StormError {
    /// A quantity that must be positive was not.
    NonPositive {
        /// Name of the quantity.
        quantity: &'static str,
    },
    /// A value is outside the domain of the relation.
    OutOfRange {
        /// Name of the quantity.
        quantity: &'static str,
        /// Explanation.
        detail: &'static str,
    },
}

impl fmt::Display for StormError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositive { quantity } => write!(f, "{quantity} must be positive"),
            Self::OutOfRange { quantity, detail } => {
                write!(f, "{quantity} is out of range: {detail}")
            }
        }
    }
}

impl std::error::Error for StormError {}

fn positive(x: f64, quantity: &'static str) -> Result<f64, StormError> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(StormError::NonPositive { quantity })
    }
}

fn nonnegative(x: f64, quantity: &'static str) -> Result<f64, StormError> {
    if x.is_finite() && x >= 0.0 {
        Ok(x)
    } else {
        Err(StormError::OutOfRange {
            quantity,
            detail: "must be finite and non-negative",
        })
    }
}

/// Rankine vortex: rigid rotation inside the core radius `R`, free vortex outside.
///
/// `v_theta(r) = v_max r / R` for `r <= R`, `v_max R / r` for `r >= R`.
/// The cyclostrophic pressure deficit `p(r) - p_infinity = rho v_max^2 (1 - r^2/(2R^2))`
/// inside and `rho v_max^2 R^2 / (2 r^2)` outside, so the centre deficit is
/// `rho v_max^2` and each half (inside and outside) contributes `rho v_max^2 / 2`.
///
/// Terms: PH-09-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankineVortex {
    /// Maximum tangential wind `v_max`.
    pub v_max: Velocity,
    /// Core radius `R`.
    pub core_radius: Length,
    /// Air density `rho`.
    pub density: Density,
}

impl RankineVortex {
    /// Builds a vortex, rejecting non-positive `v_max`, `R` or `rho`.
    ///
    /// Terms: PH-09-028
    pub fn new(v_max: Velocity, core_radius: Length, density: Density) -> Result<Self, StormError> {
        positive(v_max.value(), "v_max")?;
        positive(core_radius.value(), "core_radius")?;
        positive(density.value(), "density")?;
        Ok(Self {
            v_max,
            core_radius,
            density,
        })
    }

    /// Tangential speed at radius `r`.
    ///
    /// Terms: PH-09-028
    pub fn tangential_speed(&self, r: Length) -> Result<Velocity, StormError> {
        let r = nonnegative(r.value(), "radius")?;
        let r_max = self.v_max.value();
        let big_r = self.core_radius.value();
        let v = if r <= big_r {
            r_max * r / big_r
        } else {
            r_max * big_r / r
        };
        Ok(Velocity::new(v))
    }

    /// Pressure drop `p_infinity - p(r)` in Pa (positive toward the centre).
    ///
    /// Terms: PH-09-028
    pub fn pressure_drop(&self, r: Length) -> Result<Pressure, StormError> {
        let r = nonnegative(r.value(), "radius")?;
        let rho = self.density.value();
        let v = self.v_max.value();
        let big_r = self.core_radius.value();
        let drop = if r <= big_r {
            rho * v * v * (1.0 - 0.5 * (r * r) / (big_r * big_r))
        } else {
            rho * v * v * big_r * big_r / (2.0 * r * r)
        };
        Ok(Pressure::new(drop))
    }

    /// Centre pressure deficit `p_infinity - p(0) = rho v_max^2`.
    ///
    /// Terms: PH-09-028
    #[must_use]
    pub fn centre_pressure_drop(&self) -> Pressure {
        Pressure::new(self.density.value() * self.v_max.value().powi(2))
    }
}

/// Holland (1980) tropical cyclone pressure and gradient wind.
///
/// `p(r) = p_c + delta_p exp(-(R/r)^B)` and the positive root of
/// `v^2 + f r v = (r/rho) dp/dr`. The rotation direction is given separately by the sign
/// of the signed Coriolis parameter (Northern Hemisphere `f > 0` counterclockwise).
///
/// Terms: PH-09-029
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HollandCyclone {
    /// Central pressure deficit `delta_p = p_n - p_c`.
    pub pressure_deficit: Pressure,
    /// Radius of maximum wind `R`.
    pub radius_max: Length,
    /// Shape parameter `B`.
    pub shape: Dimensionless,
    /// Air density `rho`.
    pub density: Density,
    /// Magnitude of the Coriolis parameter `|f|`.
    pub coriolis_abs: Frequency,
}

impl HollandCyclone {
    /// Builds the cyclone for `|f| >= 0`.
    ///
    /// Terms: PH-09-029
    pub fn new(
        pressure_deficit: Pressure,
        radius_max: Length,
        shape: Dimensionless,
        density: Density,
        coriolis_abs: Frequency,
    ) -> Result<Self, StormError> {
        nonnegative(pressure_deficit.value(), "pressure_deficit")?;
        positive(radius_max.value(), "radius_max")?;
        positive(shape.value(), "shape")?;
        positive(density.value(), "density")?;
        nonnegative(coriolis_abs.value(), "coriolis_abs")?;
        Ok(Self {
            pressure_deficit,
            radius_max,
            shape,
            density,
            coriolis_abs,
        })
    }

    /// Pressure drop `p(r) - p_c = delta_p exp(-(R/r)^B)` in Pa.
    ///
    /// Terms: PH-09-029
    pub fn pressure_drop(&self, r: Length) -> Result<Pressure, StormError> {
        let r = positive(r.value(), "radius")?;
        let ratio = self.radius_max.value() / r;
        Ok(Pressure::new(
            self.pressure_deficit.value() * (-ratio.powf(self.shape.value())).exp(),
        ))
    }

    /// Gradient wind magnitude at radius `r` (m s^-1).
    ///
    /// Terms: PH-09-029
    pub fn wind_speed(&self, r: Length) -> Result<Velocity, StormError> {
        let r = positive(r.value(), "radius")?;
        let dp = self.pressure_deficit.value();
        let big_r = self.radius_max.value();
        let b = self.shape.value();
        let rho = self.density.value();
        let f = self.coriolis_abs.value();
        let x = (big_r / r).powf(b);
        let dp_dr = dp * b * x / r * (-x).exp();
        let a = r * dp_dr / rho;
        if a < 0.0 || !a.is_finite() {
            return Err(StormError::OutOfRange {
                quantity: "pressure_gradient",
                detail: "non-finite or negative",
            });
        }
        if a == 0.0 {
            return Ok(Velocity::new(0.0));
        }
        let fr = f * r;
        let v = 2.0 * a / (fr + (fr * fr + 4.0 * a).sqrt());
        Ok(Velocity::new(v))
    }

    /// Maximum-wind speed and radius. For `f = 0` it is the analytic `(sqrt(B delta_p /
    /// (rho e)), R)`; for `f > 0` the peak radius is found by golden-section search on
    /// the gradient-wind curve.
    ///
    /// Terms: PH-09-029
    pub fn peak(&self) -> Result<(Velocity, Length), StormError> {
        let r0 = self.radius_max.value();
        if self.coriolis_abs.value() == 0.0 {
            let v = (self.shape.value() * self.pressure_deficit.value()
                / (self.density.value() * E))
                .sqrt();
            return Ok((Velocity::new(v), self.radius_max));
        }
        let mut a = 0.5 * r0;
        let mut b = 2.0 * r0;
        let phi = (5.0_f64.sqrt() - 1.0) / 2.0;
        let f = |r: f64| self.wind_speed(Length::new(r)).map(|v| v.value());
        let mut c = b - phi * (b - a);
        let mut d = a + phi * (b - a);
        let mut fc = f(c)?;
        let mut fd = f(d)?;
        for _ in 0..100 {
            if b - a < 1.0e-3 * r0 {
                break;
            }
            if fc > fd {
                b = d;
                d = c;
                fd = fc;
                c = b - phi * (b - a);
                fc = f(c)?;
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + phi * (b - a);
                fd = f(d)?;
            }
        }
        let r = 0.5 * (a + b);
        Ok((Velocity::new(f(r)?), Length::new(r)))
    }

    /// Rotation sign `+1` counterclockwise, `-1` clockwise, from the signed Coriolis
    /// parameter `2 Omega sin(latitude)` (a low-pressure vortex: sign of `f`).
    ///
    /// Terms: PH-09-029
    pub fn rotation_sign(signed_coriolis: Frequency) -> Result<i8, StormError> {
        let f = signed_coriolis.value();
        if f == 0.0 || !f.is_finite() {
            return Err(StormError::OutOfRange {
                quantity: "signed_coriolis",
                detail: "rotation sense is undefined at f = 0",
            });
        }
        Ok(if f > 0.0 { 1 } else { -1 })
    }
}

/// Coriolis parameter `f = 2 Omega sin(latitude)`.
///
/// Terms: PH-09-029
pub fn coriolis_parameter(angular_velocity: Frequency, latitude: Dimensionless) -> Frequency {
    Frequency::new(2.0 * angular_velocity.value() * latitude.value().sin())
}

/// Eady baroclinic growth rate `sigma_max = 0.31 |f| |Lambda| / N`.
///
/// Terms: PH-09-030
pub fn eady_growth_rate(
    coriolis: Frequency,
    shear: Frequency,
    buoyancy_frequency: Frequency,
) -> Result<Frequency, StormError> {
    let n = positive(buoyancy_frequency.value(), "buoyancy_frequency")?;
    Ok(Frequency::new(
        0.31 * coriolis.value().abs() * shear.value().abs() / n,
    ))
}

/// Thermal wind shear `du/dz = -(g / (f theta_bar)) dtheta/dy`.
///
/// Returns an error at `f = 0`.
///
/// Terms: PH-09-030, PH-09-031
pub fn thermal_wind_shear(
    gravity: Acceleration,
    coriolis: Frequency,
    theta_bar: Temperature,
    dtheta_dy: Temperature,
) -> Result<Frequency, StormError> {
    let g = positive(gravity.value(), "gravity")?;
    let f = coriolis.value();
    if f == 0.0 || !f.is_finite() {
        return Err(StormError::OutOfRange {
            quantity: "coriolis",
            detail: "thermal wind is undefined at f = 0",
        });
    }
    let theta = positive(theta_bar.value(), "theta_bar")?;
    let grad = dtheta_dy.value();
    if !grad.is_finite() {
        return Err(StormError::OutOfRange {
            quantity: "dtheta_dy",
            detail: "must be finite",
        });
    }
    Ok(Frequency::new(-g * grad / (f * theta)))
}

/// Integrates frontogenesis `dG/dt = D G` with classical RK4 in `steps` equal steps.
///
/// Terms: PH-09-031
pub fn frontogenesis_rk4(
    initial_strength: f64,
    deformation: Frequency,
    duration: Time,
    steps: usize,
) -> Result<f64, StormError> {
    nonnegative(initial_strength, "initial_strength")?;
    if steps == 0 {
        return Err(StormError::OutOfRange {
            quantity: "steps",
            detail: "must be at least one",
        });
    }
    let t = nonnegative(duration.value(), "duration")?;
    let h = t / steps as f64;
    let d = deformation.value();
    let mut g = initial_strength;
    for _ in 0..steps {
        let k1 = d * g;
        let k2 = d * (g + 0.5 * h * k1);
        let k3 = d * (g + 0.5 * h * k2);
        let k4 = d * (g + h * k3);
        g += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    Ok(g)
}

/// Buoyancy `B = g theta' / theta_bar` (m s^-2).
///
/// Terms: PH-09-043
pub fn buoyancy(
    gravity: Acceleration,
    theta_perturbation: Temperature,
    theta_bar: Temperature,
) -> Result<Acceleration, StormError> {
    let g = positive(gravity.value(), "gravity")?;
    let tb = positive(theta_bar.value(), "theta_bar")?;
    let tp = theta_perturbation.value();
    if !tp.is_finite() {
        return Err(StormError::OutOfRange {
            quantity: "theta_perturbation",
            detail: "must be finite",
        });
    }
    Ok(Acceleration::new(g * tp / tb))
}

/// Downburst outflow speed `V = sqrt(2 integral_0^h (-B) dz)` for uniform negative
/// buoyancy `B`; returns zero when `B >= 0` or `h = 0`.
///
/// Terms: PH-09-043
pub fn downburst_outflow(b: Acceleration, depth: Length) -> Result<Velocity, StormError> {
    let h = nonnegative(depth.value(), "depth")?;
    let bb = b.value();
    if !bb.is_finite() {
        return Err(StormError::OutOfRange {
            quantity: "buoyancy",
            detail: "must be finite",
        });
    }
    if bb >= 0.0 || h == 0.0 {
        return Ok(Velocity::new(0.0));
    }
    Ok(Velocity::new((2.0 * (-bb) * h).sqrt()))
}

/// Evaporative cooling `Delta T = -L_v Delta q / c_p` (K).
///
/// Terms: PH-09-043
pub fn evaporative_cooling(
    latent_heat: f64,
    delta_q: Dimensionless,
    specific_heat: f64,
) -> Result<f64, StormError> {
    let lv = positive(latent_heat, "latent_heat")?;
    let dq = nonnegative(delta_q.value(), "delta_q")?;
    let cp = positive(specific_heat, "specific_heat")?;
    Ok(-lv * dq / cp)
}

/// Reduced gravity `g' = g (theta_a - theta_c) / theta_bar`; zero when the cold pool is
/// not colder than its surroundings.
///
/// Terms: PH-09-044
pub fn reduced_gravity(
    gravity: Acceleration,
    theta_ambient: Temperature,
    theta_cold: Temperature,
    theta_bar: Temperature,
) -> Result<Acceleration, StormError> {
    let g = positive(gravity.value(), "gravity")?;
    let tb = positive(theta_bar.value(), "theta_bar")?;
    let ta = positive(theta_ambient.value(), "theta_ambient")?;
    let tc = positive(theta_cold.value(), "theta_cold")?;
    Ok(Acceleration::new((g * (ta - tc) / tb).max(0.0)))
}

/// Gravity-current front speed `c = Fr sqrt(g' h)`.
///
/// Terms: PH-09-044
pub fn gust_front_speed(
    froude: Dimensionless,
    g_prime: Acceleration,
    depth: Length,
) -> Result<Velocity, StormError> {
    let fr = nonnegative(froude.value(), "froude")?;
    let g = nonnegative(g_prime.value(), "g_prime")?;
    let h = nonnegative(depth.value(), "depth")?;
    Ok(Velocity::new(fr * (g * h).sqrt()))
}

/// Maximum updraft speed of a parcel `w_max = sqrt(2 CAPE)`; `cape` is in J kg^-1.
///
/// Terms: PH-09-045
pub fn updraft_limit(cape: f64) -> Result<Velocity, StormError> {
    let c = nonnegative(cape, "cape")?;
    Ok(Velocity::new((2.0 * c).sqrt()))
}

/// Vertical vorticity of solid-body rotation `zeta = 2 v / r`.
///
/// Terms: PH-09-045
pub fn solid_body_vorticity(speed: Velocity, radius: Length) -> Result<Frequency, StormError> {
    let v = nonnegative(speed.value(), "speed")?;
    let r = positive(radius.value(), "radius")?;
    Ok(Frequency::new(2.0 * v / r))
}

/// One point of a wind hodograph.
///
/// Terms: PH-09-045
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HodographPoint {
    /// Altitude `z`.
    pub height: Length,
    /// Eastward wind `u`.
    pub east: Velocity,
    /// Northward wind `v`.
    pub north: Velocity,
}

/// Storm-relative helicity `SRH = integral (v - c) . zeta_h dz`, with horizontal
/// vorticity `zeta_h = (-dv/dz, du/dz)`.
///
/// The integral uses the trapezoidal rule on the piecewise-linear hodograph.
///
/// Terms: PH-09-045
pub fn storm_relative_helicity(
    points: &[HodographPoint],
    storm_east: Velocity,
    storm_north: Velocity,
) -> Result<f64, StormError> {
    if points.len() < 2 {
        return Err(StormError::OutOfRange {
            quantity: "hodograph",
            detail: "at least two points are required",
        });
    }
    let n = points.len();
    let mut srh = 0.0;
    for i in 0..n - 1 {
        let a = points[i];
        let b = points[i + 1];
        let dz = b.height.value() - a.height.value();
        if dz < 0.0 {
            return Err(StormError::OutOfRange {
                quantity: "height",
                detail: "hodograph heights must increase",
            });
        }
        let du_dz = (b.east.value() - a.east.value()) / dz;
        let dv_dz = (b.north.value() - a.north.value()) / dz;
        let fa = (a.east.value() - storm_east.value()) * (-dv_dz)
            + (a.north.value() - storm_north.value()) * du_dz;
        let fb = (b.east.value() - storm_east.value()) * (-dv_dz)
            + (b.north.value() - storm_north.value()) * du_dz;
        srh += 0.5 * (fa + fb) * dz;
    }
    Ok(srh)
}

/// Friction velocity from the neutral log wind profile `u* = kappa U / ln(z / z0)`.
///
/// Terms: PH-09-050
pub fn friction_velocity(
    wind_speed: Velocity,
    height: Length,
    roughness: Length,
    von_karman: Dimensionless,
) -> Result<Velocity, StormError> {
    let u = nonnegative(wind_speed.value(), "wind_speed")?;
    let z = positive(height.value(), "height")?;
    let z0 = positive(roughness.value(), "roughness")?;
    let k = positive(von_karman.value(), "von_karman")?;
    let ratio = z / z0;
    if ratio <= 1.0 {
        return Err(StormError::OutOfRange {
            quantity: "height",
            detail: "must be above the roughness length",
        });
    }
    Ok(Velocity::new(k * u / ratio.ln()))
}

/// Blowing-snow saltation mass flux `Q = C (rho_a / g) u*^3 (1 - u*t^2 / u*^2)` for
/// `u* > u*t`, zero otherwise (kg m^-1 s^-1).
///
/// Terms: PH-09-050
pub fn blowing_snow_flux(
    u_star: Velocity,
    u_threshold: Velocity,
    density: Density,
    gravity: Acceleration,
    coefficient: Dimensionless,
) -> Result<f64, StormError> {
    let us = nonnegative(u_star.value(), "u_star")?;
    let ut = nonnegative(u_threshold.value(), "u_threshold")?;
    let rho = positive(density.value(), "density")?;
    let g = positive(gravity.value(), "gravity")?;
    let c = nonnegative(coefficient.value(), "coefficient")?;
    if us <= ut {
        return Ok(0.0);
    }
    let ratio = ut / us;
    Ok(c * (rho / g) * us * us * us * (1.0 - ratio * ratio))
}

/// Visibility from the Koschmieder relation `V = 3.912 / beta`; `beta_km` is the extinction
/// coefficient in km^-1 and the result is in km.
///
/// Terms: PH-09-050
pub fn koschmieder_visibility(beta_km: f64) -> Result<f64, StormError> {
    let b = positive(beta_km, "beta_km")?;
    Ok(3.912 / b)
}

/// Extinction coefficient (m^-1) of suspended snow from the saltation flux: the mass is
/// spread over a layer `depth` moving at `wind_speed`, giving mass concentration `c = Q /
/// (depth * wind_speed)`, and the geometric-optics extinction of spheres of density
/// `rho_ice` and radius `radius` is `beta = 3 c / (2 rho_ice radius)`.
///
/// Terms: PH-09-050
pub fn blowing_snow_extinction(
    flux: f64,
    wind_speed: Velocity,
    depth: Length,
    ice_density: Density,
    radius: Length,
) -> Result<f64, StormError> {
    let q = nonnegative(flux, "flux")?;
    let u = positive(wind_speed.value(), "wind_speed")?;
    let h = positive(depth.value(), "depth")?;
    let rho = positive(ice_density.value(), "ice_density")?;
    let r = positive(radius.value(), "radius")?;
    let c = q / (u * h);
    Ok(1.5 * c / (rho * r))
}

/// Threshold friction velocity `u*t = A sqrt(rho_p g d / rho_a)`.
///
/// Terms: PH-09-051
pub fn threshold_friction_velocity(
    coefficient: Dimensionless,
    particle_density: Density,
    gravity: Acceleration,
    diameter: Length,
    air_density: Density,
) -> Result<Velocity, StormError> {
    let a = positive(coefficient.value(), "coefficient")?;
    let rho_p = positive(particle_density.value(), "particle_density")?;
    let g = positive(gravity.value(), "gravity")?;
    let d = positive(diameter.value(), "diameter")?;
    let rho_a = positive(air_density.value(), "air_density")?;
    Ok(Velocity::new(a * (rho_p * g * d / rho_a).sqrt()))
}

/// Bagnold–Marticorena dust horizontal flux
/// `Q = C (rho_a / g) u*^3 (1 + u*t/u*)(1 - u*t^2/u*^2)` for `u* > u*t`, zero otherwise
/// (kg m^-1 s^-1).
///
/// Terms: PH-09-051
pub fn dust_flux(
    u_star: Velocity,
    u_threshold: Velocity,
    air_density: Density,
    gravity: Acceleration,
    coefficient: Dimensionless,
) -> Result<f64, StormError> {
    let us = nonnegative(u_star.value(), "u_star")?;
    let ut = nonnegative(u_threshold.value(), "u_threshold")?;
    let rho = positive(air_density.value(), "air_density")?;
    let g = positive(gravity.value(), "gravity")?;
    let c = nonnegative(coefficient.value(), "coefficient")?;
    if us <= ut {
        return Ok(0.0);
    }
    let r = ut / us;
    Ok(c * (rho / g) * us * us * us * (1.0 + r) * (1.0 - r * r))
}

/// Stokes terminal settling speed `v_s = rho_p g d^2 / (18 mu)`; `dynamic_viscosity` is
/// in Pa s.
///
/// Terms: PH-09-051
pub fn stokes_settling_speed(
    particle_density: Density,
    gravity: Acceleration,
    diameter: Length,
    dynamic_viscosity: f64,
) -> Result<Velocity, StormError> {
    let rho = positive(particle_density.value(), "particle_density")?;
    let g = positive(gravity.value(), "gravity")?;
    let d = positive(diameter.value(), "diameter")?;
    let mu = positive(dynamic_viscosity, "dynamic_viscosity")?;
    Ok(Velocity::new(rho * g * d * d / (18.0 * mu)))
}

/// Wet-snow adhesion efficiency from the liquid water fraction: linear ramp from zero at
/// the threshold to `scale` at `f = 1`.
///
/// Terms: PH-09-049
pub fn snow_adhesion_efficiency(
    liquid_fraction: Dimensionless,
    threshold: Dimensionless,
    scale: Dimensionless,
) -> Result<Dimensionless, StormError> {
    let f = liquid_fraction.value();
    let th = threshold.value();
    let s = nonnegative(scale.value(), "scale")?;
    if !f.is_finite() || !th.is_finite() || th < 0.0 || th >= 1.0 {
        return Err(StormError::OutOfRange {
            quantity: "liquid_fraction or threshold",
            detail: "threshold must be in [0, 1)",
        });
    }
    if f <= th {
        return Ok(Dimensionless::new(0.0));
    }
    let x = ((f - th) / (1.0 - th)).clamp(0.0, 1.0);
    Ok(Dimensionless::new((s * x).min(1.0)))
}

/// Snow mass per unit wire length `m' = rho_acc (pi/4) (D^2 - d^2)` (kg m^-1).
///
/// Terms: PH-09-049
pub fn snow_mass_per_length(
    accretion_density: Density,
    wire_diameter: Length,
    outer_diameter: Length,
) -> Result<f64, StormError> {
    let rho = positive(accretion_density.value(), "accretion_density")?;
    let d = positive(wire_diameter.value(), "wire_diameter")?;
    let big_d = nonnegative(outer_diameter.value(), "outer_diameter")?;
    if big_d < d {
        return Err(StormError::OutOfRange {
            quantity: "outer_diameter",
            detail: "must not be smaller than the wire diameter",
        });
    }
    Ok(rho * PI / 4.0 * (big_d * big_d - d * d))
}

/// Relative speed for snow capture `v_rel = sqrt(U^2 + V_s^2)`.
///
/// Terms: PH-09-049
pub fn snow_relative_speed(
    wind_speed: Velocity,
    fall_speed: Velocity,
) -> Result<Velocity, StormError> {
    let u = nonnegative(wind_speed.value(), "wind_speed")?;
    let v = nonnegative(fall_speed.value(), "fall_speed")?;
    Ok(Velocity::new((u * u + v * v).sqrt()))
}

/// Wet-snow mass growth rate per unit wire length
/// `dm'/dt = E S w_s v_rel D` (kg m^-1 s^-1).
///
/// Terms: PH-09-049
pub fn snow_mass_rate(
    capture_efficiency: Dimensionless,
    adhesion_efficiency: Dimensionless,
    snow_concentration: Density,
    relative_speed: Velocity,
    diameter: Length,
) -> Result<f64, StormError> {
    let e = nonnegative(capture_efficiency.value(), "capture_efficiency")?;
    let s = nonnegative(adhesion_efficiency.value(), "adhesion_efficiency")?;
    let w = nonnegative(snow_concentration.value(), "snow_concentration")?;
    let v = nonnegative(relative_speed.value(), "relative_speed")?;
    let d = nonnegative(diameter.value(), "diameter")?;
    Ok(e * s * w * v * d)
}
