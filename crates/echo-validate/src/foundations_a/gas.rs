//! Ideal-gas samples: Maxwell–Boltzmann velocities, kinetic pressure and mass density.
//!
//! Terms: PH-01-016, PH-01-017, PH-01-018

use echo_core::rng::Rng;
use echo_core::units::{Density, Energy, Mass, Pressure, Temperature, Volume};

use super::FoundationsError;

/// Boltzmann constant k_B in J K^-1 (exact, SI 2019; BIPM SI Brochure 9th ed.).
const K_B: f64 = 1.380_649e-23;
/// Avogadro constant N_A in mol^-1 (exact, SI 2019; BIPM SI Brochure 9th ed.).
const N_A: f64 = 6.022_140_76e23;

/// Histogram bins on a fixed speed axis so changing temperature or molar mass moves the
/// distribution across bins instead of merely rescaling the axis.
const HISTOGRAM_BINS: usize = 80;
const HISTOGRAM_MAX_SPEED_M_S: f64 = 2000.0;

/// Result of independent ideal-gas velocity samples in a cubic box.
///
/// Terms: PH-01-016, PH-01-017, PH-01-018
#[derive(Debug, Clone, PartialEq)]
pub struct GasRun {
    /// Mass of one molecule (kg).
    pub particle_mass: Mass,
    /// Box volume chosen from `p V = N k_B T` (m^3).
    pub volume: Volume,
    /// Total mass of the `N` particles in one snapshot (kg).
    pub total_mass: Mass,
    /// Mean translational kinetic energy per particle over all samples (J).
    pub mean_kinetic_energy: Energy,
    /// Kinetic pressure `(1/(3V)) sum m v^2` averaged over snapshots (Pa).
    pub measured_pressure: Pressure,
    /// Mass density `N m / V` (kg m^-3).
    pub measured_density: Density,
    /// Speed histogram `(bin centre in m s^-1, count)` on the fixed axis.
    pub speed_histogram: Vec<(f64, f64)>,
    /// Running mean of the kinetic pressure `(snapshot index, Pa)`.
    pub pressure_running_mean: Vec<(f64, f64)>,
}

/// Draws `particles_per_snapshot * snapshots` three-dimensional Gaussian velocities from
/// `Rng`, converts each velocity to speed `sqrt(k_B T / m) * |z|`, and evaluates the
/// equipartition energy, kinetic pressure and density.
///
/// The same `seed` and arguments always give bit-identical results on one machine.
///
/// Terms: PH-01-016, PH-01-017, PH-01-018
pub fn ideal_gas(
    temperature: Temperature,
    pressure: Pressure,
    molar_mass_kg_per_mol: f64,
    particles_per_snapshot: usize,
    snapshots: usize,
    seed: u64,
) -> Result<GasRun, FoundationsError> {
    let t = temperature.value();
    let p = pressure.value();
    let molar = molar_mass_kg_per_mol;
    if !(t.is_finite() && t > 0.0 && p.is_finite() && p > 0.0) {
        return Err(FoundationsError::new(
            "temperature and pressure must be positive",
        ));
    }
    if !(molar.is_finite() && molar > 0.0) {
        return Err(FoundationsError::new("molar mass must be positive"));
    }
    if particles_per_snapshot == 0 || snapshots == 0 {
        return Err(FoundationsError::new(
            "particles_per_snapshot and snapshots must be positive",
        ));
    }
    let particle_mass = molar / N_A;
    let particles = particles_per_snapshot as f64;
    let volume = particles * K_B * t / p;
    let sigma_v = (K_B * t / particle_mass).sqrt();
    let total_particles = particles * snapshots as f64;
    let rng = Rng::new(seed, 1);
    let mut histogram = vec![0u64; HISTOGRAM_BINS];
    let mut cumulative_snapshot_ke = 0.0_f64;
    let mut total_ke = 0.0_f64;
    let mut running = Vec::with_capacity(snapshots);
    let mut work: u32 = 0;
    for snap in 0..snapshots {
        let mut snapshot_ke = 0.0_f64;
        for _ in 0..particles_per_snapshot {
            let (n1, n2) = normal_pair(&rng, work, 0);
            let (n3, _) = normal_pair(&rng, work, 2);
            work = work.wrapping_add(1);
            let vx = sigma_v * n1;
            let vy = sigma_v * n2;
            let vz = sigma_v * n3;
            let speed = (vx * vx + vy * vy + vz * vz).sqrt();
            let bin = ((speed / HISTOGRAM_MAX_SPEED_M_S) * HISTOGRAM_BINS as f64) as usize;
            let bin = bin.min(HISTOGRAM_BINS - 1);
            histogram[bin] += 1;
            let ke = 0.5 * particle_mass * (vx * vx + vy * vy + vz * vz);
            snapshot_ke += ke;
            total_ke += ke;
        }
        cumulative_snapshot_ke += snapshot_ke;
        let mean_slice_ke = cumulative_snapshot_ke / (snap + 1) as f64;
        let mean_pressure = 2.0 * mean_slice_ke / (3.0 * volume);
        running.push(((snap + 1) as f64, mean_pressure));
    }
    let mean_ke = total_ke / total_particles;
    let measured_pressure_value =
        2.0 * (cumulative_snapshot_ke / snapshots as f64) / (3.0 * volume);
    let total_mass = particles * particle_mass;
    let density = total_mass / volume;
    let bin_width = HISTOGRAM_MAX_SPEED_M_S / HISTOGRAM_BINS as f64;
    let speed_histogram = histogram
        .iter()
        .enumerate()
        .map(|(i, &count)| ((i as f64 + 0.5) * bin_width, count as f64))
        .collect();
    Ok(GasRun {
        particle_mass: Mass::new(particle_mass),
        volume: Volume::new(volume),
        total_mass: Mass::new(total_mass),
        mean_kinetic_energy: Energy::new(mean_ke),
        measured_pressure: Pressure::new(measured_pressure_value),
        measured_density: Density::new(density),
        speed_histogram,
        pressure_running_mean: running,
    })
}

/// Two independent standard normal draws from two uniforms (Box–Muller).
fn normal_pair(rng: &Rng, work: u32, dimension: u32) -> (f64, f64) {
    let u1 = rng.uniform_f64(work, 0, dimension).max(f64::MIN_POSITIVE);
    let u2 = rng.uniform_f64(work, 0, dimension + 1);
    let radius = (-2.0 * u1.ln()).sqrt();
    let angle = core::f64::consts::TAU * u2;
    (radius * angle.cos(), radius * angle.sin())
}
