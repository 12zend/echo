//! Homogeneous direct simulation Monte Carlo (DSMC) with elastic hard spheres.
//!
//! This is the T2 tier of PH-06-036 and PH-06-037: a spatially uniform gas is
//! represented by simulation particles; collisions are selected with Bird's
//! no-time-counter (NTC) scheme and scattered isotropically in the centre-of-mass
//! frame (hard-sphere differential cross section is isotropic).
//!
//! Reference: G. A. Bird, *Molecular Gas Dynamics and the Direct Simulation of Gas
//! Flows* (1994), chapter 11 (NTC collisions; book details unverified here).
//!
//! The gas is homogeneous, so particle positions are not stored. Collisions
//! conserve total momentum and total kinetic energy to floating-point roundoff.
//!
//! Terms: PH-06-001, PH-06-036, PH-06-037

use core::f64::consts::{PI, TAU};
use echo_core::rng::Rng;
use echo_core::units::{Energy, Length, Mass, Momentum, Temperature, Time, Velocity, Volume};

use super::{BOLTZMANN, KineticError, positive};

/// A gas species with its particle count and initial temperature.
///
/// Terms: PH-06-036, PH-06-037
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Species {
    /// Molecular mass, kg.
    pub mass: Mass,
    /// Hard-sphere diameter, m.
    pub diameter: Length,
    /// Number of simulation particles of this species.
    pub count: usize,
    /// Initial kinetic temperature of this species, K.
    pub temperature: Temperature,
}

impl Species {
    /// Creates a species description.
    ///
    /// Terms: PH-06-036, PH-06-037
    pub fn new(mass: Mass, diameter: Length, count: usize, temperature: Temperature) -> Self {
        Self {
            mass,
            diameter,
            count,
            temperature,
        }
    }
}

/// A homogeneous gas of simulation particles evolved by DSMC.
///
/// Terms: PH-06-001, PH-06-036, PH-06-037
#[derive(Debug, Clone)]
pub struct DsmcGas {
    masses: Vec<f64>,
    diameters: Vec<f64>,
    species_of: Vec<usize>,
    species_count: usize,
    velocities: Vec<[f64; 3]>,
    volume: f64,
    collision_count: usize,
}

impl DsmcGas {
    /// Initialises a homogeneous gas by sampling every species from its own
    /// Maxwell-Boltzmann distribution and removing the centre-of-mass drift.
    ///
    /// Randomness comes only from `Rng::new(seed, 0)`; the same seed gives the
    /// same initial velocities and therefore the same evolution.
    ///
    /// Terms: PH-06-001, PH-06-036
    pub fn from_equilibrium(
        species: &[Species],
        volume: Volume,
        seed: u64,
    ) -> Result<Self, KineticError> {
        if species.is_empty() {
            return Err(KineticError::InvalidInput {
                reason: "at least one species is required",
            });
        }
        let v_vol = positive(volume.value(), "volume")?;
        let total_particles: usize = species.iter().map(|s| s.count).sum();
        if total_particles < 2 {
            return Err(KineticError::InvalidInput {
                reason: "at least two simulation particles are required",
            });
        }
        let rng = Rng::new(seed, 0);
        let mut masses = Vec::with_capacity(total_particles);
        let mut diameters = Vec::with_capacity(total_particles);
        let mut species_of = Vec::with_capacity(total_particles);
        let mut velocities = Vec::with_capacity(total_particles);

        for (si, sp) in species.iter().enumerate() {
            let m = positive(sp.mass.value(), "molecular mass")?;
            let d = positive(sp.diameter.value(), "molecular diameter")?;
            let t = positive(sp.temperature.value(), "temperature")?;
            for _ in 0..sp.count {
                let idx = velocities.len() as u32;
                let v = super::distribution::sample_velocity(
                    &rng,
                    idx,
                    0,
                    Temperature::new(t),
                    Mass::new(m),
                )?;
                let vf = [v[0].value(), v[1].value(), v[2].value()];
                masses.push(m);
                diameters.push(d);
                species_of.push(si);
                velocities.push(vf);
            }
        }

        // Remove the centre-of-mass velocity so that the total momentum is zero
        // (card PH-06-001 §5, T2 initial condition).
        let total_mass: f64 = masses.iter().sum();
        let mut p = [0.0_f64; 3];
        for (i, v) in velocities.iter().enumerate() {
            for (axis, value) in p.iter_mut().enumerate() {
                *value += masses[i] * v[axis];
            }
        }
        let drift = [p[0] / total_mass, p[1] / total_mass, p[2] / total_mass];
        for v in &mut velocities {
            for axis in 0..3 {
                v[axis] -= drift[axis];
            }
        }

        Ok(Self {
            masses,
            diameters,
            species_of,
            species_count: species.len(),
            velocities,
            volume: v_vol,
            collision_count: 0,
        })
    }

    /// Number of simulation particles.
    ///
    /// Terms: PH-06-036
    pub fn particle_count(&self) -> usize {
        self.velocities.len()
    }

    /// Number of species.
    ///
    /// Terms: PH-06-036
    pub fn species_count(&self) -> usize {
        self.species_count
    }

    /// Cumulative number of collision events since construction.
    ///
    /// Terms: PH-06-037
    pub fn collision_count(&self) -> usize {
        self.collision_count
    }

    /// Total kinetic energy of all particles.
    ///
    /// Terms: PH-06-001
    pub fn kinetic_energy(&self) -> Energy {
        let mut sum = 0.0;
        for (i, v) in self.velocities.iter().enumerate() {
            sum += 0.5 * self.masses[i] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }
        Energy::new(sum)
    }

    /// Total linear momentum of all particles.
    ///
    /// Terms: PH-06-001
    pub fn momentum(&self) -> [Momentum; 3] {
        let mut p = [0.0_f64; 3];
        for (i, v) in self.velocities.iter().enumerate() {
            for (axis, value) in p.iter_mut().enumerate() {
                *value += self.masses[i] * v[axis];
            }
        }
        [
            Momentum::new(p[0]),
            Momentum::new(p[1]),
            Momentum::new(p[2]),
        ]
    }

    /// Mean speed of all particles.
    ///
    /// Terms: PH-06-037
    pub fn mean_speed(&self) -> Velocity {
        let mut sum = 0.0;
        for v in &self.velocities {
            sum += (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        }
        Velocity::new(sum / self.velocities.len() as f64)
    }

    /// Kinetic temperature of all particles, `T = 2 U / (3 N k_B)`.
    ///
    /// Terms: PH-06-001, PH-06-036
    pub fn temperature(&self) -> Result<Temperature, KineticError> {
        super::distribution::kinetic_temperature(self.kinetic_energy(), self.particle_count())
    }

    /// Kinetic temperature of one species.
    ///
    /// Terms: PH-06-036
    pub fn species_temperature(&self, species_index: usize) -> Result<Temperature, KineticError> {
        if species_index >= self.species_count {
            return Err(KineticError::InvalidInput {
                reason: "species index out of range",
            });
        }
        let mut energy = 0.0;
        let mut count = 0usize;
        for (i, v) in self.velocities.iter().enumerate() {
            if self.species_of[i] == species_index {
                energy += 0.5 * self.masses[i] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                count += 1;
            }
        }
        super::distribution::kinetic_temperature(Energy::new(energy), count)
    }

    /// Advances the homogeneous gas by `dt` using the NTC collision scheme.
    ///
    /// Returns the number of collisions accepted during this step.
    ///
    /// Terms: PH-06-036, PH-06-037
    pub fn step(&mut self, dt: Time, rng: &Rng, step_index: u32) -> Result<usize, KineticError> {
        let dt_s = positive(dt.value(), "time step")?;
        let n = self.velocities.len();
        if n < 2 {
            return Ok(0);
        }

        // Majorants: sigma_max = pi d_max^2 and g_max = 2 v_max.
        let mut v_max = 0.0_f64;
        for v in &self.velocities {
            let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if speed > v_max {
                v_max = speed;
            }
        }
        let g_max = 2.0 * v_max;
        if g_max <= 0.0 {
            return Ok(0);
        }
        let d_max = self
            .diameters
            .iter()
            .copied()
            .fold(0.0_f64, |a, b| a.max(b));
        let sigma_max = PI * d_max * d_max;

        // The expected number is not an integer. Rounding it up or down at random, with the
        // fractional part as the probability, keeps the collision rate unbiased for any step.
        let expected = 0.5 * (n * (n - 1)) as f64 * sigma_max * g_max * dt_s / self.volume;
        let candidates = (expected + rng.uniform_f64(0, step_index, 5)).floor() as usize;
        let mut collisions = 0usize;
        for k in 0..candidates {
            let kk = k as u32;
            let u1 = rng.uniform_f64(kk, step_index, 0);
            let i = ((u1 * n as f64) as usize).min(n - 1);
            let u2 = rng.uniform_f64(kk, step_index, 1);
            let others = n - 1;
            let offset = ((u2 * others as f64) as usize) % others;
            let j = (i + 1 + offset) % n;

            let d_ij = 0.5 * (self.diameters[i] + self.diameters[j]);
            let sigma_ij = PI * d_ij * d_ij;
            let vi = self.velocities[i];
            let vj = self.velocities[j];
            let gx = vi[0] - vj[0];
            let gy = vi[1] - vj[1];
            let gz = vi[2] - vj[2];
            let g = (gx * gx + gy * gy + gz * gz).sqrt();
            if g <= 0.0 {
                continue;
            }
            let p_accept = (sigma_ij * g / (sigma_max * g_max)).min(1.0);
            let u_accept = rng.uniform_f64(kk, step_index, 2);
            if u_accept >= p_accept {
                continue;
            }

            // Isotropic hard-sphere scattering in the centre-of-mass frame.
            let u3 = rng.uniform_f64(kk, step_index, 3);
            let u4 = rng.uniform_f64(kk, step_index, 4);
            let cos_theta = 2.0 * u3 - 1.0;
            let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
            let phi = TAU * u4;
            let gx_new = g * sin_theta * phi.cos();
            let gy_new = g * sin_theta * phi.sin();
            let gz_new = g * cos_theta;

            let mi = self.masses[i];
            let mj = self.masses[j];
            let inv_m = 1.0 / (mi + mj);
            let cmx = (mi * vi[0] + mj * vj[0]) * inv_m;
            let cmy = (mi * vi[1] + mj * vj[1]) * inv_m;
            let cmz = (mi * vi[2] + mj * vj[2]) * inv_m;
            let f_i = mj * inv_m;
            let f_j = mi * inv_m;
            self.velocities[i] = [cmx + f_i * gx_new, cmy + f_i * gy_new, cmz + f_i * gz_new];
            self.velocities[j] = [cmx - f_j * gx_new, cmy - f_j * gy_new, cmz - f_j * gz_new];
            collisions += 1;
        }
        self.collision_count += collisions;
        Ok(collisions)
    }
}

/// Kinetic temperature of a uniform gas from its total energy (helper for tests).
///
/// The unused `BOLTZMANN` import is kept with this function so callers can
/// reconstruct `k_B T` from moments without redefining the constant.
///
/// Terms: PH-06-001
pub fn boltzmann_energy_scale(temperature: Temperature) -> Result<Energy, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    Ok(Energy::new(BOLTZMANN * t))
}
