//! Brownian motion: Stokes friction, Stokes-Einstein relation and the exact
//! free Langevin propagator (PH-06-015).
//!
//! The Langevin equation for one Cartesian component of a free particle is
//!
//! ```text
//! m dv/dt = -gamma v + sqrt(2 gamma k_B T) xi(t)
//! ```
//!
//! with `<xi(t) xi(s)> = delta(t - s)`. The friction coefficient of a sphere of
//! radius `a` in a fluid of dynamic viscosity `eta` is `gamma = 6 pi eta a`
//! (Stokes 1851), and the diffusion coefficient is `D = k_B T / gamma`
//! (Einstein 1905).
//!
//! [`FreeLangevin::step`] propagates the joint Gaussian distribution of position
//! and velocity exactly for any time step, so the mean-square displacement is
//! exact from the ballistic short-time limit (`<v^2> t^2`) to the diffusive
//! long-time limit (`6 D t`).
//!
//! Terms: PH-06-015

use core::f64::consts::PI;
use echo_core::rng::Rng;
use echo_core::units::{Area, Length, Mass, Temperature, Time, Velocity};

use super::distribution::sample_velocity;
use super::random::standard_normal;
use super::{BOLTZMANN, Diffusivity, DragCoefficient, DynamicViscosity, KineticError, positive};

/// Stokes drag coefficient `gamma = 6 pi eta a`.
///
/// Terms: PH-06-015
pub fn stokes_drag(
    viscosity: DynamicViscosity,
    radius: Length,
) -> Result<DragCoefficient, KineticError> {
    let eta = positive(viscosity.value(), "dynamic viscosity")?;
    let a = positive(radius.value(), "particle radius")?;
    Ok(DragCoefficient::new(6.0 * PI * eta * a))
}

/// Einstein diffusivity `D = k_B T / gamma`.
///
/// Terms: PH-06-015
pub fn einstein_diffusivity(
    temperature: Temperature,
    friction: DragCoefficient,
) -> Result<Diffusivity, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let gamma = positive(friction.value(), "friction coefficient")?;
    Ok(Diffusivity::new(BOLTZMANN * t / gamma))
}

/// Stokes-Einstein diffusivity `D = k_B T / (6 pi eta a)`.
///
/// Terms: PH-06-015
pub fn stokes_einstein_diffusivity(
    temperature: Temperature,
    viscosity: DynamicViscosity,
    radius: Length,
) -> Result<Diffusivity, KineticError> {
    let gamma = stokes_drag(viscosity, radius)?;
    einstein_diffusivity(temperature, gamma)
}

/// Velocity relaxation time `tau_v = m / gamma`.
///
/// Terms: PH-06-015
pub fn velocity_relaxation_time(
    mass: Mass,
    friction: DragCoefficient,
) -> Result<Time, KineticError> {
    let m = positive(mass.value(), "mass")?;
    let gamma = positive(friction.value(), "friction coefficient")?;
    Ok(Time::new(m / gamma))
}

/// Exact one-dimensional mean-square displacement of a free Brownian particle
/// starting with a Maxwell velocity distribution:
///
/// `MSD_1D(t) = 2 (k_B T m / gamma^2) (a - 1 + exp(-a))`, `a = gamma t / m`.
///
/// Terms: PH-06-015
pub fn exact_mean_square_displacement_1d(
    temperature: Temperature,
    mass: Mass,
    friction: DragCoefficient,
    time: Time,
) -> Result<Area, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let m = positive(mass.value(), "mass")?;
    let gamma = positive(friction.value(), "friction coefficient")?;
    let dt = time.value();
    if !(dt.is_finite() && dt >= 0.0) {
        return Err(KineticError::OutOfRange {
            quantity: "time",
            bound: "finite and >= 0",
        });
    }
    let a = gamma * dt / m;
    // f(a) = a - 1 + exp(-a) = a^2/2 - a^3/6 + a^4/24 - ...
    let f = if a < 1e-3 {
        let a2 = a * a;
        a2 * (0.5 - a / 6.0 + a2 / 24.0 - a * a2 / 120.0 + a2 * a2 / 720.0)
    } else {
        a - 1.0 + (-a).exp()
    };
    Ok(Area::new(2.0 * BOLTZMANN * t * m / (gamma * gamma) * f))
}

/// Exact three-dimensional mean-square displacement `<|r(t)-r(0)|^2>`.
///
/// Equals three times the one-dimensional result; approaches `6 D t` at long
/// times and `3 k_B T t^2 / m` at short times.
///
/// Terms: PH-06-015
pub fn exact_mean_square_displacement(
    temperature: Temperature,
    mass: Mass,
    friction: DragCoefficient,
    time: Time,
) -> Result<Area, KineticError> {
    let msd_1d = exact_mean_square_displacement_1d(temperature, mass, friction, time)?;
    Ok(Area::new(3.0 * msd_1d.value()))
}

/// A free Brownian particle with an exact Langevin time step.
///
/// Terms: PH-06-015
#[derive(Debug, Clone, PartialEq)]
pub struct FreeLangevin {
    /// Bath temperature, K.
    pub temperature: Temperature,
    /// Particle mass, kg.
    pub mass: Mass,
    /// Friction coefficient, kg/s.
    pub friction: DragCoefficient,
    /// Position, m.
    pub position: [Length; 3],
    /// Velocity, m/s.
    pub velocity: [Velocity; 3],
}

impl FreeLangevin {
    /// Creates a particle with the given position and velocity.
    ///
    /// Terms: PH-06-015
    pub fn new(
        temperature: Temperature,
        mass: Mass,
        friction: DragCoefficient,
        position: [Length; 3],
        velocity: [Velocity; 3],
    ) -> Result<Self, KineticError> {
        positive(temperature.value(), "temperature")?;
        positive(mass.value(), "mass")?;
        positive(friction.value(), "friction coefficient")?;
        Ok(Self {
            temperature,
            mass,
            friction,
            position,
            velocity,
        })
    }

    /// Creates a particle at the origin with velocity sampled from the
    /// Maxwell-Boltzmann distribution at rest temperature.
    ///
    /// Terms: PH-06-015, PH-06-036
    pub fn equilibrium(
        temperature: Temperature,
        mass: Mass,
        friction: DragCoefficient,
        rng: &Rng,
        particle: u32,
        sample: u32,
    ) -> Result<Self, KineticError> {
        let v = sample_velocity(rng, particle, sample, temperature, mass)?;
        Self::new(temperature, mass, friction, [Length::new(0.0); 3], v)
    }

    /// Advances position and velocity by `dt` using the exact free-particle
    /// propagator.
    ///
    /// The update is exact for the joint Gaussian distribution of `(x, v)` at
    /// the end of the step, for any `dt`. Counter dimensions 0,1,2 are used for
    /// the velocity noise and 3,4,5 for the independent position noise.
    ///
    /// Terms: PH-06-015
    pub fn step(
        &mut self,
        dt: Time,
        rng: &Rng,
        pixel: u32,
        sample: u32,
    ) -> Result<(), KineticError> {
        let t = positive(self.temperature.value(), "temperature")?;
        let m = positive(self.mass.value(), "mass")?;
        let gamma = positive(self.friction.value(), "friction coefficient")?;
        let dt_s = dt.value();
        if !(dt_s.is_finite() && dt_s >= 0.0) {
            return Err(KineticError::OutOfRange {
                quantity: "time step",
                bound: "finite and >= 0",
            });
        }
        if dt_s == 0.0 {
            return Ok(());
        }

        let lambda = gamma / m;
        let a = lambda * dt_s;
        let b = (-a).exp();
        let one_minus_b = -(-a).exp_m1();
        let one_minus_b2 = -(-2.0 * a).exp_m1();
        let one_minus_b_sq = one_minus_b * one_minus_b;

        // F(a) = 2a - 3 + 4 e^{-a} - e^{-2a}; stable series for small a.
        let f = if a < 0.05 {
            let a2 = a * a;
            let a3 = a2 * a;
            a3 * (2.0 / 3.0 - 0.5 * a + 7.0 / 30.0 * a2 - a3 / 12.0 + 31.0 / 1260.0 * a2 * a2
                - a3 * a2 / 160.0
                + 127.0 / 90720.0 * a3 * a3
                - 17.0 / 60480.0 * a3 * a3 * a)
        } else {
            2.0 * a - 3.0 + 4.0 * b - b * b
        };

        let kt_over_m = BOLTZMANN * t / m;
        let c = kt_over_m / (lambda * lambda);
        let var_eta = c * f;
        let cov = kt_over_m * one_minus_b_sq / lambda;
        let var_zeta = kt_over_m * one_minus_b2;
        let sigma_zeta = var_zeta.sqrt();
        let coeff = if sigma_zeta > 0.0 {
            cov / sigma_zeta
        } else {
            0.0
        };
        let residual = (var_eta - coeff * coeff).max(0.0).sqrt();
        let disp_coeff = one_minus_b / lambda;
        let decay = b;

        for axis in 0..3 {
            let z1 = standard_normal(rng, pixel, sample, axis as u32);
            let z2 = standard_normal(rng, pixel, sample, axis as u32 + 3);
            let v0 = self.velocity[axis].value();
            let x0 = self.position[axis].value();
            let zeta = sigma_zeta * z1;
            let eta = coeff * z1 + residual * z2;
            let v1 = decay * v0 + zeta;
            let x1 = x0 + disp_coeff * v0 + eta;
            self.velocity[axis] = Velocity::new(v1);
            self.position[axis] = Length::new(x1);
        }
        Ok(())
    }
}
