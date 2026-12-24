//! Bubbles and foam: Minnaert oscillation, Rayleigh-Plesset dynamics, Laplace
//! pressure, Reynolds film drainage, Taylor-Culick rupture and bubble coalescence.
//!
//! Terms: PH-05-044, PH-05-045, PH-05-046

use echo_core::units::{Density, Frequency, Length, Pressure, Time, Velocity};

use super::{PhaseError, SurfaceTension, positive};

/// Pressure jump across a spherical bubble interface (Laplace pressure), Pa.
///
/// `Delta p = 2 sigma / R` for a single gas-liquid interface.
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for non-positive surface tension or radius.
///
/// Terms: PH-05-044
pub fn laplace_pressure(
    surface_tension: SurfaceTension,
    radius: Length,
) -> Result<Pressure, PhaseError> {
    let sigma = positive("surface tension", surface_tension.value())?;
    let r = positive("bubble radius", radius.value())?;
    Ok(Pressure::new(2.0 * sigma / r))
}

/// Minnaert natural frequency of a spherical bubble, Hz.
///
/// `f = 1 / (2 pi R) sqrt(3 gamma p_0 / rho_l)` (small amplitude, adiabatic gas).
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for non-positive radius, pressure, heat-capacity
/// ratio or liquid density.
///
/// Terms: PH-05-044
pub fn minnaert_frequency(
    radius: Length,
    ambient_pressure: Pressure,
    heat_capacity_ratio: f64,
    liquid_density: Density,
) -> Result<Frequency, PhaseError> {
    let r = positive("bubble radius", radius.value())?;
    let p0 = positive("ambient pressure", ambient_pressure.value())?;
    let gamma = positive("heat capacity ratio", heat_capacity_ratio)?;
    let rho = positive("liquid density", liquid_density.value())?;
    let omega = (3.0 * gamma * p0 / rho).sqrt() / r;
    Ok(Frequency::new(omega / (2.0 * std::f64::consts::PI)))
}

/// Parameters of a spherical bubble oscillation for the Rayleigh-Plesset model.
///
/// Terms: PH-05-044
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayleighPlesset {
    /// Equilibrium bubble radius, m.
    ///
    /// Terms: PH-05-044
    pub radius: Length,
    /// Ambient pressure far from the bubble, Pa.
    ///
    /// Terms: PH-05-044
    pub ambient_pressure: Pressure,
    /// Surface tension, N m^-1.
    ///
    /// Terms: PH-05-044
    pub surface_tension: SurfaceTension,
    /// Liquid density, kg m^-3.
    ///
    /// Terms: PH-05-044
    pub liquid_density: Density,
    /// Liquid dynamic viscosity, Pa s.
    ///
    /// Terms: PH-05-044
    pub liquid_viscosity: f64,
    /// Heat capacity ratio of the gas, dimensionless.
    ///
    /// Terms: PH-05-044
    pub heat_capacity_ratio: f64,
}

impl RayleighPlesset {
    /// Integrates the Rayleigh-Plesset equation for a small radial oscillation and
    /// returns the `(time, radius)` trace, s and m.
    ///
    /// `rho (R R'' + 3/2 R'^2) = p_B0 (R_0/R)^(3 gamma) - p_inf - 2 sigma/R - 4 mu R'/R`,
    /// with the equilibrium internal pressure `p_B0 = p_inf + 2 sigma/R_0`.
    /// Initial condition `R = R_0 (1 + amplitude)`, `R' = 0`.
    ///
    /// # Errors
    ///
    /// Returns [`PhaseError::OutOfRange`] for invalid properties, amplitude or settings.
    ///
    /// Terms: PH-05-044
    pub fn trace(
        &self,
        amplitude: f64,
        steps_per_period: usize,
        periods: f64,
    ) -> Result<Vec<(f64, f64)>, PhaseError> {
        let r0 = positive("bubble radius", self.radius.value())?;
        let p_inf = positive("ambient pressure", self.ambient_pressure.value())?;
        let sigma = positive("surface tension", self.surface_tension.value())?;
        let rho = positive("liquid density", self.liquid_density.value())?;
        let gamma = positive("heat capacity ratio", self.heat_capacity_ratio)?;
        let eps = positive("relative amplitude", amplitude)?;
        if eps >= 0.5 {
            return Err(PhaseError::OutOfRange {
                quantity: "relative amplitude",
                bound: "0 < amplitude < 0.5",
            });
        }
        let mu = super::non_negative("viscosity", self.liquid_viscosity)?;
        if steps_per_period < 50 || !(periods.is_finite() && periods > 0.0) {
            return Err(PhaseError::OutOfRange {
                quantity: "integration settings",
                bound: "steps_per_period >= 50 and periods > 0",
            });
        }
        let p_b0 = p_inf + 2.0 * sigma / r0;
        let omega0 = (3.0 * gamma * p_inf / (rho * r0 * r0)).sqrt();
        let period0 = 2.0 * std::f64::consts::PI / omega0;
        let dt = period0 / steps_per_period as f64;

        let accel = |r: f64, v: f64| -> f64 {
            let rhs =
                p_b0 * (r0 / r).powf(3.0 * gamma) - p_inf - 2.0 * sigma / r - 4.0 * mu * v / r;
            rhs / (rho * r) - 1.5 * v * v / r
        };

        let mut r = r0 * (1.0 + eps);
        let mut v = 0.0;
        let mut t = 0.0;
        let total_steps = ((periods * steps_per_period as f64).ceil() as usize).max(1);
        let mut trace = Vec::with_capacity(total_steps + 1);
        trace.push((0.0, r));
        for _ in 0..total_steps {
            let k1r = v;
            let k1v = accel(r, v);
            let k2r = v + 0.5 * dt * k1v;
            let k2v = accel(r + 0.5 * dt * k1r, v + 0.5 * dt * k1v);
            let k3r = v + 0.5 * dt * k2v;
            let k3v = accel(r + 0.5 * dt * k2r, v + 0.5 * dt * k2v);
            let k4r = v + dt * k3v;
            let k4v = accel(r + dt * k3r, v + dt * k3v);
            let r_new = r + dt / 6.0 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r);
            let v_new = v + dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
            if !(r_new.is_finite() && v_new.is_finite()) || r_new <= 0.0 {
                return Err(PhaseError::OutOfRange {
                    quantity: "Rayleigh-Plesset integration",
                    bound: "finite positive radius",
                });
            }
            r = r_new;
            v = v_new;
            t += dt;
            trace.push((t, r));
        }
        Ok(trace)
    }

    /// Period of a small Rayleigh-Plesset oscillation, s, measured from downward zero
    /// crossings of `R - R_0`.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::trace`] and requires at least two crossings.
    ///
    /// Terms: PH-05-044
    pub fn period(&self, amplitude: f64, steps_per_period: usize) -> Result<Time, PhaseError> {
        let r0 = self.radius.value();
        let trace = self.trace(amplitude, steps_per_period, 3.0)?;
        let mut crossings = Vec::new();
        for pair in trace.windows(2) {
            let (t0, r_a) = pair[0];
            let (t1, r_b) = pair[1];
            if r_a > r0 && r_b <= r0 {
                let frac = (r_a - r0) / (r_a - r_b);
                crossings.push(t0 + frac * (t1 - t0));
                if crossings.len() >= 2 {
                    break;
                }
            }
        }
        if crossings.len() < 2 {
            return Err(PhaseError::NoSolution {
                quantity: "Rayleigh-Plesset period",
            });
        }
        Ok(Time::new(crossings[1] - crossings[0]))
    }
}

/// Reynolds drainage rate of a circular foam film, `dh/dt = -2 h^3 Delta p / (3 mu a^2)`, m/s.
///
/// Negative means the film is thinning. Returns exactly zero when `Delta p = 0`.
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for non-positive thickness, radius, viscosity
/// or negative pressure difference.
///
/// Terms: PH-05-045
pub fn reynolds_drainage_rate(
    thickness: Length,
    film_radius: Length,
    pressure_difference: Pressure,
    liquid_viscosity: f64,
) -> Result<Velocity, PhaseError> {
    let h = positive("film thickness", thickness.value())?;
    let a = positive("film radius", film_radius.value())?;
    let dp = super::non_negative("pressure difference", pressure_difference.value())?;
    let mu = positive("liquid viscosity", liquid_viscosity)?;
    Ok(Velocity::new(-2.0 * h * h * h * dp / (3.0 * mu * a * a)))
}

/// Analytical Reynolds drainage time from thickness `h0` to `h1`, s.
///
/// `t = (3 mu a^2 / (4 Delta p)) (1/h1^2 - 1/h0^2)`.
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for invalid inputs or `h1 >= h0`.
///
/// Terms: PH-05-045, PH-05-046
pub fn reynolds_drainage_time(
    h0: Length,
    h1: Length,
    film_radius: Length,
    pressure_difference: Pressure,
    liquid_viscosity: f64,
) -> Result<Time, PhaseError> {
    let a0 = positive("initial thickness", h0.value())?;
    let a1 = positive("final thickness", h1.value())?;
    let a = positive("film radius", film_radius.value())?;
    let dp = positive("pressure difference", pressure_difference.value())?;
    let mu = positive("liquid viscosity", liquid_viscosity)?;
    if a1 >= a0 {
        return Err(PhaseError::OutOfRange {
            quantity: "final thickness",
            bound: "h1 < h0",
        });
    }
    Ok(Time::new(
        3.0 * mu * a * a / (4.0 * dp) * (1.0 / (a1 * a1) - 1.0 / (a0 * a0)),
    ))
}

/// Result of numerically integrating Reynolds film drainage from `h0` to `h1`.
///
/// Terms: PH-05-045
#[derive(Debug, Clone, PartialEq)]
pub struct DrainageRun {
    /// Time when `h1` is reached, s.
    ///
    /// Terms: PH-05-045
    pub time_to_h1: f64,
    /// Sampled `(time, thickness)` pairs, s and m.
    ///
    /// Terms: PH-05-045
    pub samples: Vec<(f64, f64)>,
}

/// Integrates Reynolds drainage with classical RK4 until the thickness reaches `h1`.
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for invalid inputs or too many steps.
///
/// Terms: PH-05-045, PH-05-046
pub fn simulate_reynolds_drainage(
    h0: Length,
    h1: Length,
    film_radius: Length,
    pressure_difference: Pressure,
    liquid_viscosity: f64,
    steps_per_timescale: usize,
) -> Result<DrainageRun, PhaseError> {
    let start = positive("initial thickness", h0.value())?;
    let end = positive("final thickness", h1.value())?;
    if end >= start {
        return Err(PhaseError::OutOfRange {
            quantity: "final thickness",
            bound: "h1 < h0",
        });
    }
    let a = positive("film radius", film_radius.value())?;
    let dp = positive("pressure difference", pressure_difference.value())?;
    let mu = positive("liquid viscosity", liquid_viscosity)?;
    if steps_per_timescale == 0 {
        return Err(PhaseError::OutOfRange {
            quantity: "steps per timescale",
            bound: ">= 1",
        });
    }
    let tau = 3.0 * mu * a * a / (4.0 * dp * start * start);
    let dt = tau / steps_per_timescale as f64;
    let rate = |h: f64| -2.0 * h * h * h * dp / (3.0 * mu * a * a);
    let mut h = start;
    let mut t = 0.0;
    let mut samples = vec![(0.0, h)];
    let max_steps = steps_per_timescale.saturating_mul(10_000).max(100_000);
    let sample_every = (steps_per_timescale / 20).max(1);
    for step in 0..max_steps {
        let k1 = rate(h);
        let k2 = rate(h + 0.5 * dt * k1);
        let k3 = rate(h + 0.5 * dt * k2);
        let k4 = rate(h + dt * k3);
        let h_new = h + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if h_new <= end {
            let frac = ((h - end) / (h - h_new)).clamp(0.0, 1.0);
            let t_hit = t + frac * dt;
            samples.push((t_hit, end));
            return Ok(DrainageRun {
                time_to_h1: t_hit,
                samples,
            });
        }
        h = h_new;
        t += dt;
        if step % sample_every == 0 {
            samples.push((t, h));
        }
        if !h.is_finite() || h <= 0.0 {
            return Err(PhaseError::OutOfRange {
                quantity: "film thickness",
                bound: "finite and > 0",
            });
        }
    }
    Err(PhaseError::NoSolution {
        quantity: "Reynolds drainage time",
    })
}

/// Taylor-Culick retraction speed of a hole rim in a free soap film, m/s.
///
/// `v = sqrt(2 sigma / (rho_l h))` (two interfaces, factor 2 in the numerator).
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for non-positive inputs.
///
/// Terms: PH-05-046
pub fn taylor_culick_speed(
    surface_tension: SurfaceTension,
    liquid_density: Density,
    thickness: Length,
) -> Result<Velocity, PhaseError> {
    let sigma = positive("surface tension", surface_tension.value())?;
    let rho = positive("liquid density", liquid_density.value())?;
    let h = positive("film thickness", thickness.value())?;
    Ok(Velocity::new((2.0 * sigma / (rho * h)).sqrt()))
}

/// One-sided film retraction speed `sqrt(sigma / (rho_l h))`, m/s (a film on a solid).
///
/// Terms: PH-05-046
pub fn one_sided_retraction_speed(
    surface_tension: SurfaceTension,
    liquid_density: Density,
    thickness: Length,
) -> Result<Velocity, PhaseError> {
    let sigma = positive("surface tension", surface_tension.value())?;
    let rho = positive("liquid density", liquid_density.value())?;
    let h = positive("film thickness", thickness.value())?;
    Ok(Velocity::new((sigma / (rho * h)).sqrt()))
}

/// Radius after merging two bubbles conserving volume, m.
///
/// `R_new = (R1^3 + R2^3)^(1/3)`.
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for non-positive radii.
///
/// Terms: PH-05-046
pub fn coalesced_radius(radius_a: Length, radius_b: Length) -> Result<Length, PhaseError> {
    let a = positive("first bubble radius", radius_a.value())?;
    let b = positive("second bubble radius", radius_b.value())?;
    Ok(Length::new((a * a * a + b * b * b).cbrt()))
}

/// Whether a foam film has reached the critical thickness and ruptures.
///
/// Terms: PH-05-046
pub fn film_ruptures(thickness: Length, critical_thickness: Length) -> Result<bool, PhaseError> {
    let h = positive("film thickness", thickness.value())?;
    let hc = positive("critical thickness", critical_thickness.value())?;
    Ok(h <= hc)
}
