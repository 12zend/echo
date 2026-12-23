//! Discrete-element world: deterministic cell-list neighbour search, contact
//! assembly and time stepping.
//!
//! Time integration is velocity Verlet with velocity-dependent contact forces
//! evaluated at the half-step velocity:
//!
//! 1. `v_half = v + a dt / 2`, `x_new = x + v_half dt`,
//! 2. evaluate forces using `x_new` and `v_half` (advancing the Mindlin
//!    tangential spring by `v_t dt`),
//! 3. `v_new = v_half + a_new dt / 2`.
//!
//! Contact forces are evaluated in parallel over a deterministic, sorted
//! contact list and reduced sequentially in that order, so results are
//! independent of the number of Rayon worker threads.
//!
//! Terms: PH-04-023, PH-04-025, PH-04-057, PH-04-058, PH-04-060

use std::collections::HashMap;

use echo_core::units::{
    Acceleration, AngularMomentum, Energy, Force, Length, Mass, Momentum, Time,
};
use rayon::prelude::*;

use super::contact::{Material, MaterialSi, pair_contact};
use super::math::Vec3;
use super::particle::Particle;
use super::wall::{Wall, wall_contact, wall_touches};

/// Stored tangential force of a persistent particle pair, keyed by `(i, j)`
/// with `i < j`.
///
/// Terms: PH-04-023
#[derive(Clone, Copy, Debug)]
struct PairMemory {
    i: usize,
    j: usize,
    ft: Vec3,
}

/// Stored tangential force of a persistent particle-wall contact.
///
/// Terms: PH-04-023
#[derive(Clone, Copy, Debug)]
struct WallMemory {
    wall: usize,
    particle: usize,
    ft: Vec3,
}

/// Deterministic uniform cell grid for overlapping-pair candidate search.
///
/// The cell size is twice the largest particle radius, so any two touching
/// spheres are in the same or adjacent cells. `HashMap` is only queried by
/// key; cell contents are built in particle-index order and therefore
/// deterministic.
///
/// Terms: PH-04-023
struct CellGrid {
    cell_size: f64,
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
}

impl CellGrid {
    /// Builds the grid for the current particle positions.
    ///
    /// Terms: PH-04-023
    fn build(particles: &[Particle]) -> Self {
        let max_radius = particles.iter().map(|p| p.radius).fold(0.0_f64, f64::max);
        let cell_size = if max_radius > 0.0 {
            2.0 * max_radius
        } else {
            1.0
        };
        let mut cells: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
        for (idx, p) in particles.iter().enumerate() {
            let key = cell_key(p.position, cell_size);
            cells.entry(key).or_default().push(idx);
        }
        Self { cell_size, cells }
    }

    /// Visits candidate particles in the 27 neighbouring cells around `p`.
    ///
    /// Terms: PH-04-023
    fn for_each_neighbour(&self, p: &Particle, mut f: impl FnMut(usize)) {
        let (cx, cy, cz) = cell_key(p.position, self.cell_size);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = (
                        cx.saturating_add(dx),
                        cy.saturating_add(dy),
                        cz.saturating_add(dz),
                    );
                    if let Some(list) = self.cells.get(&key) {
                        for &j in list {
                            f(j);
                        }
                    }
                }
            }
        }
    }
}

/// Integer cell coordinates of a position.
///
/// Terms: PH-04-023
fn cell_key(position: Vec3, cell_size: f64) -> (i32, i32, i32) {
    let x = (position.x / cell_size).floor();
    let y = (position.y / cell_size).floor();
    let z = (position.z / cell_size).floor();
    (x as i32, y as i32, z as i32)
}

/// Builds the sorted list of potentially contacting pairs `(i, j)` with `i < j`.
///
/// Terms: PH-04-023
fn candidate_pairs(particles: &[Particle]) -> Vec<(usize, usize)> {
    if particles.len() < 2 {
        return Vec::new();
    }
    let grid = CellGrid::build(particles);
    let mut pairs = Vec::new();
    for (i, pi) in particles.iter().enumerate() {
        grid.for_each_neighbour(pi, |j| {
            if j <= i {
                return;
            }
            let sum_r = pi.radius + particles[j].radius;
            let d = particles[j].position - pi.position;
            if d.norm_squared() < sum_r * sum_r {
                pairs.push((i, j));
            }
        });
    }
    pairs.sort_unstable();
    pairs
}

/// Looks up stored tangential force for pair `(i, j)`.
///
/// Terms: PH-04-023
fn lookup_pair_force(memory: &[PairMemory], i: usize, j: usize) -> Vec3 {
    match memory.binary_search_by(|m| (m.i, m.j).cmp(&(i, j))) {
        Ok(idx) => memory[idx].ft,
        Err(_) => Vec3::zero(),
    }
}

/// Looks up stored tangential force for wall contact `(wall, particle)`.
///
/// Terms: PH-04-023
fn lookup_wall_force(memory: &[WallMemory], wall: usize, particle: usize) -> Vec3 {
    match memory.binary_search_by(|m| (m.wall, m.particle).cmp(&(wall, particle))) {
        Ok(idx) => memory[idx].ft,
        Err(_) => Vec3::zero(),
    }
}

/// One evaluated particle-pair contact used for deterministic reduction.
///
/// Terms: PH-04-023
type PairEval = (PairMemory, Vec3, Vec3, Vec3, Vec3);

/// One evaluated particle-wall contact used for deterministic reduction.
///
/// Terms: PH-04-023
type WallEval = (WallMemory, Vec3, Vec3);

/// Below these work sizes the parallel dispatch overhead dominates, so the
/// same deterministic loops run sequentially.
const PARALLEL_PARTICLE_THRESHOLD: usize = 64;
const PARALLEL_CONTACT_THRESHOLD: usize = 64;

/// A granular DEM world: spheres, rigid walls, gravity and contact memory.
///
/// Terms: PH-04-023, PH-04-025, PH-04-057, PH-04-058, PH-04-060
pub struct World {
    material: MaterialSi,
    gravity: Vec3,
    particles: Vec<Particle>,
    walls: Vec<Wall>,
    pair_memory: Vec<PairMemory>,
    wall_memory: Vec<WallMemory>,
    wall_forces: Vec<Vec3>,
    initialized: bool,
}

impl World {
    /// Creates an empty world with one particle material and a constant
    /// gravitational acceleration vector.
    ///
    /// # Panics
    ///
    /// Panics if any gravity component is non-finite.
    ///
    /// Terms: PH-04-023, PH-04-060
    pub fn new(material: Material, gravity: [Acceleration; 3]) -> Self {
        let g = Vec3::from_array(gravity.map(|a| a.value()));
        assert!(
            g.to_array().iter().all(|x| x.is_finite()),
            "gravity must be finite"
        );
        Self {
            material: MaterialSi::from_material(&material),
            gravity: g,
            particles: Vec::new(),
            walls: Vec::new(),
            pair_memory: Vec::new(),
            wall_memory: Vec::new(),
            wall_forces: Vec::new(),
            initialized: false,
        }
    }

    /// Adds a particle and returns its index.
    ///
    /// Terms: PH-04-023
    pub fn add_particle(&mut self, particle: Particle) -> usize {
        let idx = self.particles.len();
        self.particles.push(particle);
        self.reset_force_state();
        idx
    }

    /// Adds a wall and returns its index.
    ///
    /// Terms: PH-04-023, PH-04-025
    pub fn add_wall(&mut self, wall: Wall) -> usize {
        let idx = self.walls.len();
        self.walls.push(wall);
        self.wall_forces.push(Vec3::zero());
        self.reset_force_state();
        idx
    }

    /// Clears cached force and contact-history state.
    ///
    /// Terms: PH-04-023
    fn reset_force_state(&mut self) {
        self.initialized = false;
        self.pair_memory.clear();
        self.wall_memory.clear();
        for f in &mut self.wall_forces {
            *f = Vec3::zero();
        }
    }

    /// Read access to the particles.
    ///
    /// Terms: PH-04-023
    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// Mutable access to the particles. This invalidates cached forces and
    /// contact history, so call it only between runs.
    ///
    /// Terms: PH-04-023
    pub fn particles_mut(&mut self) -> &mut [Particle] {
        self.reset_force_state();
        &mut self.particles
    }

    /// Number of particles.
    ///
    /// Terms: PH-04-023
    pub fn particle_count(&self) -> usize {
        self.particles.len()
    }

    /// Number of walls.
    ///
    /// Terms: PH-04-023
    pub fn wall_count(&self) -> usize {
        self.walls.len()
    }

    /// Total force currently exerted on wall `index` by all particles,
    /// component-wise in the world frame. The force is evaluated during the
    /// last force evaluation; after a step it is the force at the end state.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of range.
    ///
    /// Terms: PH-04-023, PH-04-025
    pub fn wall_force(&self, index: usize) -> [Force; 3] {
        self.wall_forces[index].to_array().map(Force::new)
    }

    /// Total mass of all particles.
    ///
    /// Terms: PH-04-023
    pub fn total_mass(&self) -> Mass {
        Mass::new(self.particles.iter().map(|p| p.mass).sum())
    }

    /// Centre of mass of all particles.
    ///
    /// Terms: PH-04-023
    pub fn center_of_mass(&self) -> [Length; 3] {
        let total = self.total_mass().value();
        if total <= 0.0 {
            return [Length::new(0.0); 3];
        }
        let mut sum = Vec3::zero();
        for p in &self.particles {
            sum += p.position * p.mass;
        }
        (sum / total).to_array().map(Length::new)
    }

    /// Total kinetic energy (translational + rotational).
    ///
    /// Terms: PH-04-023
    pub fn kinetic_energy(&self) -> Energy {
        let mut e = 0.0;
        for p in &self.particles {
            e += p.kinetic_energy().value();
        }
        Energy::new(e)
    }

    /// Total linear momentum.
    ///
    /// Terms: PH-04-023
    pub fn linear_momentum(&self) -> [Momentum; 3] {
        let mut sum = Vec3::zero();
        for p in &self.particles {
            sum += p.velocity * p.mass;
        }
        sum.to_array().map(Momentum::new)
    }

    /// Total angular momentum about `origin`, including orbital and spin
    /// contributions.
    ///
    /// Terms: PH-04-023
    pub fn angular_momentum_about(&self, origin: [Length; 3]) -> [AngularMomentum; 3] {
        let mut sum = Vec3::zero();
        for p in &self.particles {
            let lm = p.angular_momentum_about(origin);
            let arr = lm.map(|q| q.value());
            sum += Vec3::from_array(arr);
        }
        sum.to_array().map(AngularMomentum::new)
    }

    /// Advances the world by one velocity-Verlet step of `dt`.
    ///
    /// # Panics
    ///
    /// Panics unless `dt` is positive and finite.
    ///
    /// Terms: PH-04-023
    pub fn step(&mut self, dt: Time) {
        let h = dt.value();
        assert!(h.is_finite() && h > 0.0, "dt must be positive and finite");
        if !self.initialized {
            self.evaluate_forces(0.0);
            self.initialized = true;
        }

        let half_step = |p: &mut Particle| {
            let v_half = p.velocity + p.acceleration * (0.5 * h);
            let w_half = p.angular_velocity + p.angular_acceleration * (0.5 * h);
            p.velocity = v_half;
            p.angular_velocity = w_half;
            p.position += v_half * h;
        };
        // Half-step velocity and position drift.
        if self.particles.len() >= PARALLEL_PARTICLE_THRESHOLD {
            self.particles.par_iter_mut().for_each(half_step);
        } else {
            self.particles.iter_mut().for_each(half_step);
        }

        // Force evaluation at the new positions with the half-step velocities.
        self.evaluate_forces(h);

        // Finish the velocity Verlet step.
        let finish_step = |p: &mut Particle| {
            p.velocity += p.acceleration * (0.5 * h);
            p.angular_velocity += p.angular_acceleration * (0.5 * h);
        };
        if self.particles.len() >= PARALLEL_PARTICLE_THRESHOLD {
            self.particles.par_iter_mut().for_each(finish_step);
        } else {
            self.particles.iter_mut().for_each(finish_step);
        }
    }

    /// Evaluates all pair and wall contacts and updates particle accelerations
    /// and contact memory. `dt` advances the Mindlin tangential spring; pass
    /// zero for the initialization evaluation.
    ///
    /// Terms: PH-04-023, PH-04-057
    fn evaluate_forces(&mut self, dt: f64) {
        let n = self.particles.len();
        let mut forces = vec![Vec3::zero(); n];
        let mut torques = vec![Vec3::zero(); n];

        // Particle-particle contacts in parallel over a sorted contact list.
        let pairs = candidate_pairs(&self.particles);
        let old_pair_memory = &self.pair_memory;
        let particles = &self.particles;
        let material = &self.material;
        let evaluate_pair = |&(i, j): &(usize, usize)| -> Option<PairEval> {
            let old_ft = lookup_pair_force(old_pair_memory, i, j);
            pair_contact(&particles[i], &particles[j], material, material, old_ft, dt).map(|c| {
                let force_on_i = -c.force_on_j;
                (
                    PairMemory { i, j, ft: c.ft },
                    force_on_i,
                    c.force_on_j,
                    c.torque_on_i,
                    c.torque_on_j,
                )
            })
        };
        let pair_results: Vec<Option<PairEval>> = if pairs.len() >= PARALLEL_CONTACT_THRESHOLD {
            pairs.par_iter().map(evaluate_pair).collect()
        } else {
            pairs.iter().map(evaluate_pair).collect()
        };

        let mut new_pair_memory = Vec::with_capacity(pairs.len());
        for (memory, force_i, force_j, torque_i, torque_j) in pair_results.into_iter().flatten() {
            forces[memory.i] += force_i;
            torques[memory.i] += torque_i;
            forces[memory.j] += force_j;
            torques[memory.j] += torque_j;
            new_pair_memory.push(memory);
        }
        self.pair_memory = new_pair_memory;

        // Particle-wall contacts. Candidate order is (wall, particle), sorted.
        let mut wall_candidates = Vec::new();
        for (wi, wall) in self.walls.iter().enumerate() {
            for (pi, p) in self.particles.iter().enumerate() {
                if wall_touches(wall, p.position, p.radius) {
                    wall_candidates.push((wi, pi));
                }
            }
        }
        let old_wall_memory = &self.wall_memory;
        let walls = &self.walls;
        let evaluate_wall = |&(wi, pi): &(usize, usize)| -> Option<WallEval> {
            let old_ft = lookup_wall_force(old_wall_memory, wi, pi);
            wall_contact(&walls[wi], &particles[pi], material, old_ft, dt).map(|c| {
                (
                    WallMemory {
                        wall: wi,
                        particle: pi,
                        ft: c.ft,
                    },
                    c.force_on_particle,
                    c.torque_on_particle,
                )
            })
        };
        let wall_results: Vec<Option<WallEval>> =
            if wall_candidates.len() >= PARALLEL_CONTACT_THRESHOLD {
                wall_candidates.par_iter().map(evaluate_wall).collect()
            } else {
                wall_candidates.iter().map(evaluate_wall).collect()
            };

        let mut new_wall_memory = Vec::with_capacity(wall_candidates.len());
        let mut wall_forces = vec![Vec3::zero(); self.walls.len()];
        for (memory, force, torque) in wall_results.into_iter().flatten() {
            forces[memory.particle] += force;
            torques[memory.particle] += torque;
            wall_forces[memory.wall] -= force;
            new_wall_memory.push(memory);
        }
        self.wall_memory = new_wall_memory;
        self.wall_forces = wall_forces;

        // Accelerations from contact forces, torques and gravity.
        for i in 0..n {
            let p = &mut self.particles[i];
            p.acceleration = forces[i] / p.mass + self.gravity;
            p.angular_acceleration = torques[i] / p.inertia;
        }
    }
}
