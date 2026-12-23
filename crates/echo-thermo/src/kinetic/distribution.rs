//! Maxwell-Boltzmann velocity distribution (PH-06-036) and equipartition (PH-06-001).
//!
//! Speed distribution for a 3D ideal gas:
//!
//! ```text
//! f(v) = 4 pi (m / (2 pi k_B T))^(3/2) v^2 exp(-m v^2 / (2 k_B T))
//! ```
//!
//! References: Maxwell (1860), Boltzmann (1872); standard kinetic-theory form
//! (e.g. Chapman & Cowling, *The Mathematical Theory of Non-uniform Gases*).
//! The distribution is classical and non-degenerate; quantum statistics are outside
//! the scope of this module.
//!
//! Terms: PH-06-001, PH-06-036

use core::f64::consts::PI;
use echo_core::rng::Rng;
use echo_core::units::{Energy, Mass, Temperature, Velocity};

use super::random::standard_normal as normal_from_rng;
use super::{BOLTZMANN, KineticError, SpeedPdf, positive};

/// Returns a standard normal variate from the counter-based generator.
///
/// This is a deterministic pure function of `(seed, stream, pixel, sample, dimension)`
/// and is used by the sampling routines and by tests of fluctuation formulas.
///
/// Terms: PH-06-001, PH-06-036
pub fn standard_normal(rng: &Rng, pixel: u32, sample: u32, dimension: u32) -> f64 {
    normal_from_rng(rng, pixel, sample, dimension)
}

/// Error function `erf(x)`, accurate to about 1e-15 absolute.
fn erf(x: f64) -> f64 {
    if x < 0.0 {
        return -erf(-x);
    }
    if x < 2.0 {
        // Convergent series erf(x) = 2/sqrt(pi) e^{-x^2} sum 2^n x^{2n+1}/(2n+1)!!
        let mut term = x;
        let mut sum = x;
        let x2 = x * x;
        for n in 1..200 {
            term *= 2.0 * x2 / (2.0 * n as f64 + 1.0);
            sum += term;
            if term.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        2.0 / PI.sqrt() * (-x2).exp() * sum
    } else {
        1.0 - erfc(x)
    }
}

/// Complementary error function `erfc(x)` for `x >= 2`.
fn erfc(x: f64) -> f64 {
    // Modified Lentz evaluation of the continued fraction
    // G = x + (1/2)/(x + 1/(x + (3/2)/(x + ...))), erfc(x) = exp(-x^2)/(sqrt(pi) G).
    let tiny = 1.0e-300;
    let mut f = x;
    let mut c = f;
    let mut d = 0.0;
    for i in 1..200 {
        let a = 0.5 * i as f64;
        d = x + a * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = x + a / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    (-x * x).exp() / (PI.sqrt() * f)
}

/// Most probable speed `sqrt(2 k_B T / m)`.
///
/// Terms: PH-06-036
pub fn most_probable_speed(temperature: Temperature, mass: Mass) -> Result<Velocity, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let m = positive(mass.value(), "mass")?;
    Ok(Velocity::new((2.0 * BOLTZMANN * t / m).sqrt()))
}

/// Mean speed `sqrt(8 k_B T / (pi m))`.
///
/// Terms: PH-06-036
pub fn mean_speed(temperature: Temperature, mass: Mass) -> Result<Velocity, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let m = positive(mass.value(), "mass")?;
    Ok(Velocity::new((8.0 * BOLTZMANN * t / (PI * m)).sqrt()))
}

/// Root-mean-square speed `sqrt(3 k_B T / m)`.
///
/// Terms: PH-06-036
pub fn rms_speed(temperature: Temperature, mass: Mass) -> Result<Velocity, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let m = positive(mass.value(), "mass")?;
    Ok(Velocity::new((3.0 * BOLTZMANN * t / m).sqrt()))
}

/// Maxwell-Boltzmann speed probability density `f(v)` in s/m.
///
/// Negative speeds and non-positive temperature or mass return
/// [`KineticError::OutOfRange`].
///
/// Terms: PH-06-036
pub fn speed_pdf(
    speed: Velocity,
    temperature: Temperature,
    mass: Mass,
) -> Result<SpeedPdf, KineticError> {
    let v = speed.value();
    if !(v.is_finite() && v >= 0.0) {
        return Err(KineticError::OutOfRange {
            quantity: "speed",
            bound: "finite and >= 0",
        });
    }
    let t = positive(temperature.value(), "temperature")?;
    let m = positive(mass.value(), "mass")?;
    let a = m / (2.0 * BOLTZMANN * t);
    let f = 4.0 * PI * (a / PI).powf(1.5) * v * v * (-a * v * v).exp();
    Ok(SpeedPdf::new(f))
}

/// Maxwell-Boltzmann speed cumulative distribution `P(V <= speed)`.
///
/// Equals `erf(x) - (2/sqrt(pi)) x exp(-x^2)` with `x = v / sqrt(2 k_B T / m)`.
///
/// Terms: PH-06-036
pub fn speed_cdf(
    speed: Velocity,
    temperature: Temperature,
    mass: Mass,
) -> Result<f64, KineticError> {
    let v = speed.value();
    if !(v.is_finite() && v >= 0.0) {
        return Err(KineticError::OutOfRange {
            quantity: "speed",
            bound: "finite and >= 0",
        });
    }
    let t = positive(temperature.value(), "temperature")?;
    let m = positive(mass.value(), "mass")?;
    if v == 0.0 {
        return Ok(0.0);
    }
    let x = v * (m / (2.0 * BOLTZMANN * t)).sqrt();
    if x > 6.0 {
        // 1 - erfc(x) - (2/sqrt(pi)) x e^{-x^2} = 1 - (2/sqrt(pi)) e^{-x^2}(1/(2x) + x + ...)
        // Use 1 - erfc(x) - tail directly; erfc(x) is tiny here.
        let tail = 2.0 / PI.sqrt() * x * (-x * x).exp();
        return Ok((1.0 - erfc(x) - tail).clamp(0.0, 1.0));
    }
    Ok((erf(x) - 2.0 / PI.sqrt() * x * (-x * x).exp()).clamp(0.0, 1.0))
}

/// Samples a 3D velocity vector from the Maxwell-Boltzmann distribution.
///
/// Each Cartesian component is an independent normal variate with standard
/// deviation `sqrt(k_B T / m)`. The three components use counter dimensions
/// 0, 1 and 2.
///
/// Terms: PH-06-001, PH-06-036
pub fn sample_velocity(
    rng: &Rng,
    pixel: u32,
    sample: u32,
    temperature: Temperature,
    mass: Mass,
) -> Result<[Velocity; 3], KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let m = positive(mass.value(), "mass")?;
    let sigma = (BOLTZMANN * t / m).sqrt();
    let vx = Velocity::new(sigma * normal_from_rng(rng, pixel, sample, 0));
    let vy = Velocity::new(sigma * normal_from_rng(rng, pixel, sample, 1));
    let vz = Velocity::new(sigma * normal_from_rng(rng, pixel, sample, 2));
    Ok([vx, vy, vz])
}

/// Samples the speed of a particle from the Maxwell-Boltzmann distribution.
///
/// Implemented by sampling the 3D velocity vector and taking its magnitude.
///
/// Terms: PH-06-036
pub fn sample_speed(
    rng: &Rng,
    pixel: u32,
    sample: u32,
    temperature: Temperature,
    mass: Mass,
) -> Result<Velocity, KineticError> {
    let v = sample_velocity(rng, pixel, sample, temperature, mass)?;
    let vx = v[0].value();
    let vy = v[1].value();
    let vz = v[2].value();
    Ok(Velocity::new((vx * vx + vy * vy + vz * vz).sqrt()))
}

/// Mean kinetic energy per particle, `(3/2) k_B T` (equipartition).
///
/// Terms: PH-06-001
pub fn mean_kinetic_energy(temperature: Temperature) -> Result<Energy, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    Ok(Energy::new(1.5 * BOLTZMANN * t))
}

/// Mean energy per quadratic degree of freedom, `(1/2) k_B T`.
///
/// Terms: PH-06-001
pub fn equipartition_energy_per_dof(temperature: Temperature) -> Result<Energy, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    Ok(Energy::new(0.5 * BOLTZMANN * t))
}

/// Kinetic temperature of `particle_count` particles with total kinetic energy `energy`.
///
/// `T = 2 U / (3 N k_B)` for three translational degrees of freedom per particle.
///
/// Terms: PH-06-001, PH-06-036
pub fn kinetic_temperature(
    total_kinetic_energy: Energy,
    particle_count: usize,
) -> Result<Temperature, KineticError> {
    if particle_count == 0 {
        return Err(KineticError::InvalidInput {
            reason: "particle count must be positive",
        });
    }
    let u = total_kinetic_energy.value();
    if !(u.is_finite() && u >= 0.0) {
        return Err(KineticError::OutOfRange {
            quantity: "total kinetic energy",
            bound: "finite and >= 0",
        });
    }
    Ok(Temperature::new(
        2.0 * u / (3.0 * particle_count as f64 * BOLTZMANN),
    ))
}
