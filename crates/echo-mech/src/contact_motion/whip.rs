//! Driven tapered elastic rod (whip) in two dimensions (PH-03-059).
//!
//! The rod is discretised into `N` nodes along a straight rest configuration of
//! length `L`. The radius tapers linearly from the root radius
//! `r(s) = r_root (1 − τ s/L)`; each node has a lumped mass `ρ π r² Δs`, each
//! link has an axial spring `k_a = E π r² / l0`, and each interior joint has a
//! bending spring `k_b = E I / l0` with `I = π r^4 / 4` (Euler–Bernoulli beam
//! energy `½ ∫ EI θ'² ds` discretised by link angle differences). This is a
//! lumped Cosserat/Euler–Bernoulli rod model; the continuous beam theory is
//! standard (Antman 1995, *Nonlinear Problems of Elasticity*; Cosserat 1909;
//! bibliographic details not re-opened — 未照合).
//!
//! The root is clamped and its first link angle follows
//! `θ_root(t) = (A/2)(1 − cos(Ω t))` for `0 ≤ t ≤ T_drive`. After `T_drive` the
//! constraints are released and the rod evolves freely. Velocity Verlet is used
//! in both phases; the free phase tests energy conservation.
//!
//! The material values (density, Young's modulus, root radius, taper) and the
//! drive amplitude/frequency are representative lab-scene values, not a
//! measurement of a particular whip (未照合).
//!
//! Terms: PH-03-059

use echo_core::units::{Density, Dimensionless, Energy, Length, Pressure, Time, Velocity};

use super::{AngularFrequency, ContactMotionError, ensure_positive};

/// Error type of this module.
///
/// Terms: PH-03-059
pub type WhipError = ContactMotionError;

/// Base Young's modulus of the whip material (Pa, representative soft polymer/leather, 未照合).
///
/// Terms: PH-03-059
pub const BASE_WHIP_YOUNGS_MODULUS: f64 = 1.0e7;

/// Base density of the whip material (kg m^-3, representative, 未照合).
///
/// Terms: PH-03-059
pub const BASE_WHIP_DENSITY: f64 = 1200.0;

/// Configuration of a driven tapered rod.
///
/// Terms: PH-03-059
#[derive(Debug, Clone, PartialEq)]
pub struct WhipConfig {
    /// Rod length `L` (m).
    pub length: Length,
    /// Root radius (m).
    pub root_radius: Length,
    /// Taper fraction `τ` in `[0, 1)`: tip radius is `r_root (1 − τ)`.
    pub taper_fraction: Dimensionless,
    /// Mass density (kg m^-3).
    pub density: Density,
    /// Young's modulus used for axial and bending stiffness (Pa).
    pub youngs_modulus: Pressure,
    /// Number of nodes (`>= 4`).
    pub beads: usize,
    /// Root angle pulse amplitude `A` (rad).
    pub drive_amplitude: Dimensionless,
    /// Drive angular frequency `Ω` (rad s^-1) in the pulse `(A/2)(1−cos Ωt)`.
    pub drive_frequency: AngularFrequency,
    /// Duration of the driven phase (s).
    pub drive_time: Time,
    /// Duration of the free phase after release (s).
    ///
    /// Terms: PH-03-059
    pub free_time: Time,
}

/// A configuration (node positions) of the rod at one time.
///
/// Terms: PH-03-059
#[derive(Debug, Clone, PartialEq)]
pub struct WhipSnapshot {
    /// Time (s).
    pub time: Time,
    /// Node `(x, z)` positions from root to tip (m).
    pub nodes: Vec<(Length, Length)>,
    /// Tip speed (m s^-1).
    pub tip_speed: Velocity,
}

/// A time sample of the rod's tip and drive.
///
/// Terms: PH-03-059
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhipSample {
    /// Time (s).
    pub time: Time,
    /// Tip speed (m s^-1).
    pub tip_speed: Velocity,
    /// Speed of a rigid rod tip driven at the same root angle rate, `L |θ'|` (m s^-1).
    pub rigid_root_speed: Velocity,
    /// Total mechanical energy (J).
    pub energy: Energy,
}

/// Result of a whip simulation.
///
/// Terms: PH-03-059
#[derive(Debug, Clone, PartialEq)]
pub struct WhipResult {
    /// Downsampled time history (about 400 samples).
    pub samples: Vec<WhipSample>,
    /// Snapshots of the rod shape (about 24).
    pub snapshots: Vec<WhipSnapshot>,
    /// Maximum tip speed over the whole run (m s^-1).
    pub max_tip_speed: Velocity,
    /// Maximum rigid-root-drive tip speed during the drive (m s^-1).
    pub max_rigid_root_speed: Velocity,
    /// Tip speed at the final time (m s^-1).
    pub final_tip_speed: Velocity,
    /// Largest relative total-energy drift during the free phase.
    pub max_energy_drift_free: f64,
    /// Release time (s).
    pub release_time: Time,
}

struct Model {
    n: usize,
    rest_l: Vec<f64>,
    link_len: f64,
    mass: Vec<f64>,
    k_ax: Vec<f64>,
    k_bend: Vec<f64>, // len n-2, joint j between link j and j+1 at node j+1
    total_mass: f64,
}

fn wrap_angle(mut a: f64) -> f64 {
    let pi = core::f64::consts::PI;
    while a > pi {
        a -= 2.0 * pi;
    }
    while a < -pi {
        a += 2.0 * pi;
    }
    a
}

fn build(cfg: &WhipConfig) -> Result<Model, WhipError> {
    let length = cfg.length.value();
    let root_r = cfg.root_radius.value();
    let taper = cfg.taper_fraction.value();
    let rho = cfg.density.value();
    let e = cfg.youngs_modulus.value();
    let n = cfg.beads;
    ensure_positive(length, "length")?;
    ensure_positive(root_r, "root_radius")?;
    if !(taper.is_finite() && (0.0..1.0).contains(&taper)) {
        return Err(WhipError::OutOfRange {
            name: "taper_fraction",
        });
    }
    ensure_positive(rho, "density")?;
    ensure_positive(e, "youngs_modulus")?;
    if !(4..=256).contains(&n) {
        return Err(WhipError::OutOfRange { name: "beads" });
    }
    let ds = length / (n - 1) as f64;
    let mut radius = Vec::with_capacity(n);
    let mut mass = Vec::with_capacity(n);
    let mut total_mass = 0.0;
    for i in 0..n {
        let s = i as f64 * ds / length;
        let r = root_r * (1.0 - taper * s);
        radius.push(r);
        let trib = if i == 0 || i == n - 1 { 0.5 * ds } else { ds };
        let m = rho * core::f64::consts::PI * r * r * trib;
        mass.push(m);
        total_mass += m;
    }
    let mut k_ax = Vec::with_capacity(n - 1);
    for i in 0..n - 1 {
        let r_mid = 0.5 * (radius[i] + radius[i + 1]);
        k_ax.push(e * core::f64::consts::PI * r_mid * r_mid / ds);
    }
    let mut k_bend = Vec::with_capacity(n - 2);
    for j in 0..n - 2 {
        let r = radius[j + 1];
        let i_sec = core::f64::consts::PI * r.powi(4) / 4.0;
        k_bend.push(e * i_sec / ds);
    }
    Ok(Model {
        n,
        rest_l: vec![ds; n - 1],
        link_len: ds,
        mass,
        k_ax,
        k_bend,
        total_mass,
    })
}

impl Model {
    /// Forces and spring potential for `pos` (`n` 2D points).
    fn forces(&self, pos: &[[f64; 2]]) -> (Vec<[f64; 2]>, f64) {
        let n = self.n;
        let mut force = vec![[0.0_f64; 2]; n];
        let mut potential = 0.0;
        // Axial springs.
        for i in 0..n - 1 {
            let dx = pos[i + 1][0] - pos[i][0];
            let dz = pos[i + 1][1] - pos[i][1];
            let l = (dx * dx + dz * dz).sqrt();
            if l > 1e-14 {
                let ux = dx / l;
                let uz = dz / l;
                let stretch = l - self.rest_l[i];
                let f = self.k_ax[i] * stretch;
                potential += 0.5 * self.k_ax[i] * stretch * stretch;
                force[i + 1][0] -= f * ux;
                force[i + 1][1] -= f * uz;
                force[i][0] += f * ux;
                force[i][1] += f * uz;
            }
        }
        // Bending springs between consecutive link angles.
        let link_count = n - 1;
        let mut phi = Vec::with_capacity(link_count);
        let mut ux = Vec::with_capacity(link_count);
        let mut uz = Vec::with_capacity(link_count);
        let mut lens = Vec::with_capacity(link_count);
        for i in 0..link_count {
            let dx = pos[i + 1][0] - pos[i][0];
            let dz = pos[i + 1][1] - pos[i][1];
            let l = (dx * dx + dz * dz).sqrt().max(1e-14);
            phi.push(dz.atan2(dx));
            ux.push(dx / l);
            uz.push(dz / l);
            lens.push(l);
        }
        let delta: Vec<f64> = (0..link_count - 1)
            .map(|j| wrap_angle(phi[j + 1] - phi[j]))
            .collect();
        for (j, d) in delta.iter().enumerate() {
            potential += 0.5 * self.k_bend[j] * d * d;
        }
        // Torque on link i: k_i Δ_i - k_{i-1} Δ_{i-1}.
        for i in 0..link_count {
            let mut torque = 0.0;
            if i < link_count - 1 {
                torque += self.k_bend[i] * delta[i];
            }
            if i > 0 {
                torque -= self.k_bend[i - 1] * delta[i - 1];
            }
            // Force on the far endpoint (i+1) in +perp(u), opposite on node i.
            // Use the current link length because the link can stretch slightly.
            let sx = -uz[i] * torque / lens[i];
            let sz = ux[i] * torque / lens[i];
            force[i + 1][0] += sx;
            force[i + 1][1] += sz;
            force[i][0] -= sx;
            force[i][1] -= sz;
        }
        (force, potential)
    }

    fn kinetic(&self, vel: &[[f64; 2]]) -> f64 {
        let mut ke = 0.0;
        for (m, v) in self.mass.iter().zip(vel.iter()) {
            ke += 0.5 * m * (v[0] * v[0] + v[1] * v[1]);
        }
        ke
    }
}

/// Simulates the driven tapered rod with a manufacturing refinement factor.
///
/// `refinement >= 1` divides the automatically chosen time step by that factor.
///
/// # Errors
///
/// Returns an error for invalid configuration values, non-positive drive/free
/// time, or if the drive frequency or amplitude is not finite.
///
/// Terms: PH-03-059
pub fn simulate_whip(cfg: &WhipConfig, refinement: u32) -> Result<WhipResult, WhipError> {
    if refinement == 0 {
        return Err(WhipError::OutOfRange { name: "refinement" });
    }
    let model = build(cfg)?;
    let amp = cfg.drive_amplitude.value();
    let omega_drive = cfg.drive_frequency.value();
    let t_drive = cfg.drive_time.value();
    let t_free = cfg.free_time.value();
    if !amp.is_finite() || !omega_drive.is_finite() {
        return Err(WhipError::NonFinite { name: "drive" });
    }
    ensure_positive(t_drive, "drive_time")?;
    ensure_positive(t_free, "free_time")?;

    let n = model.n;
    let length = cfg.length.value();
    // Estimate the highest spring frequency for the time step.
    let m_min = model.mass.iter().copied().fold(f64::INFINITY, f64::min);
    let mut omega_max = 0.0_f64;
    for i in 0..n - 1 {
        let f = model.k_ax[i] * (1.0 / model.mass[i] + 1.0 / model.mass[i + 1]);
        omega_max = omega_max.max(f.sqrt());
    }
    for (j, kb) in model.k_bend.iter().enumerate() {
        // Effective rotational inertia scale of the two adjacent nodes.
        let m_eff = (model.mass[j + 1] + 0.5 * model.mass[j] + 0.5 * model.mass[j + 2]).max(m_min);
        let f = kb * 8.0 / (m_eff * model.link_len * model.link_len);
        omega_max = omega_max.max(f.sqrt());
    }
    let base_dt = 0.04 / omega_max;
    let target_dt = base_dt / refinement as f64;
    let n_drive = (t_drive / target_dt).ceil().max(2.0) as usize;
    let n_free = (t_free / target_dt).ceil().max(2.0) as usize;
    let dt_drive = t_drive / n_drive as f64;
    let dt_free = t_free / n_free as f64;

    // Rest configuration.
    let mut pos = Vec::with_capacity(n);
    let mut vel = vec![[0.0_f64; 2]; n];
    for i in 0..n {
        pos.push([i as f64 * model.link_len, 0.0]);
    }
    let root_theta = |t: f64| -> (f64, f64) {
        let phase = omega_drive * t;
        let theta = 0.5 * amp * (1.0 - phase.cos());
        let theta_dot = 0.5 * amp * omega_drive * phase.sin();
        (theta, theta_dot)
    };
    let set_drive = |pos: &mut [[f64; 2]], vel: &mut [[f64; 2]], t: f64| {
        let (theta, theta_dot) = root_theta(t);
        let (s, c) = theta.sin_cos();
        pos[0] = [0.0, 0.0];
        vel[0] = [0.0, 0.0];
        pos[1] = [model.link_len * c, model.link_len * s];
        vel[1] = [
            -model.link_len * theta_dot * s,
            model.link_len * theta_dot * c,
        ];
    };
    set_drive(&mut pos, &mut vel, 0.0);

    let total_steps = n_drive + n_free;
    let sample_stride = (total_steps / 400).max(1);
    let snapshot_stride = (total_steps / 24).max(1);
    let mut samples = Vec::new();
    let mut snapshots = Vec::new();
    let mut max_tip_speed = 0.0_f64;
    let mut max_rigid_root_speed = 0.0_f64;

    let tip_speed_of = |vel: &[[f64; 2]]| -> f64 {
        let v = vel[n - 1];
        (v[0] * v[0] + v[1] * v[1]).sqrt()
    };
    let push_snapshot =
        |snapshots: &mut Vec<WhipSnapshot>, pos: &[[f64; 2]], vel: &[[f64; 2]], t: f64| {
            snapshots.push(WhipSnapshot {
                time: Time::new(t),
                nodes: pos
                    .iter()
                    .map(|p| (Length::new(p[0]), Length::new(p[1])))
                    .collect(),
                tip_speed: Velocity::new(tip_speed_of(vel)),
            });
        };

    // Driven phase.
    let (mut force, mut potential) = model.forces(&pos);
    let mut accel = vec![[0.0_f64; 2]; n];
    for i in 0..n {
        accel[i] = [force[i][0] / model.mass[i], force[i][1] / model.mass[i]];
    }
    for step in 0..n_drive {
        let t = step as f64 * dt_drive;
        if step % sample_stride == 0 {
            let (_, theta_dot) = root_theta(t);
            let rigid = length * theta_dot.abs();
            let tip = tip_speed_of(&vel);
            max_tip_speed = max_tip_speed.max(tip);
            max_rigid_root_speed = max_rigid_root_speed.max(rigid);
            samples.push(WhipSample {
                time: Time::new(t),
                tip_speed: Velocity::new(tip),
                rigid_root_speed: Velocity::new(rigid),
                energy: Energy::new(model.kinetic(&vel) + potential),
            });
        }
        if step % snapshot_stride == 0 {
            push_snapshot(&mut snapshots, &pos, &vel, t);
        }
        let mut pos_new = pos.clone();
        for i in 2..n {
            pos_new[i][0] =
                pos[i][0] + vel[i][0] * dt_drive + 0.5 * accel[i][0] * dt_drive * dt_drive;
            pos_new[i][1] =
                pos[i][1] + vel[i][1] * dt_drive + 0.5 * accel[i][1] * dt_drive * dt_drive;
        }
        let mut vel_new = vel.clone();
        let t_new = (step + 1) as f64 * dt_drive;
        set_drive(&mut pos_new, &mut vel_new, t_new);
        let (force_new, potential_new) = model.forces(&pos_new);
        for i in 2..n {
            let a_new = [
                force_new[i][0] / model.mass[i],
                force_new[i][1] / model.mass[i],
            ];
            vel_new[i][0] = vel[i][0] + 0.5 * (accel[i][0] + a_new[0]) * dt_drive;
            vel_new[i][1] = vel[i][1] + 0.5 * (accel[i][1] + a_new[1]) * dt_drive;
            accel[i] = a_new;
        }
        set_drive(&mut pos_new, &mut vel_new, t_new);
        force = force_new;
        potential = potential_new;
        pos = pos_new;
        vel = vel_new;
        let (_, theta_dot) = root_theta(t_new);
        let rigid = length * theta_dot.abs();
        max_rigid_root_speed = max_rigid_root_speed.max(rigid);
        max_tip_speed = max_tip_speed.max(tip_speed_of(&vel));
    }
    // Release state at t = t_drive.
    set_drive(&mut pos, &mut vel, t_drive);
    let (force_rel, pot_rel) = model.forces(&pos);
    let mut accel_rel = vec![[0.0_f64; 2]; n];
    for i in 0..n {
        accel_rel[i] = [
            force_rel[i][0] / model.mass[i],
            force_rel[i][1] / model.mass[i],
        ];
    }
    let energy_release = model.kinetic(&vel) + pot_rel;
    let _ = (&force, potential);
    push_snapshot(&mut snapshots, &pos, &vel, t_drive);
    samples.push(WhipSample {
        time: Time::new(t_drive),
        tip_speed: Velocity::new(tip_speed_of(&vel)),
        rigid_root_speed: Velocity::new(0.0),
        energy: Energy::new(energy_release),
    });

    // Free phase (all nodes free, velocity Verlet, energy conserved).
    let mut max_energy_drift = 0.0_f64;
    let mut accel = accel_rel;
    let mut potential = pot_rel;
    for step in 0..n_free {
        let t = t_drive + step as f64 * dt_free;
        if step % sample_stride == 0 {
            let tip = tip_speed_of(&vel);
            max_tip_speed = max_tip_speed.max(tip);
            samples.push(WhipSample {
                time: Time::new(t),
                tip_speed: Velocity::new(tip),
                rigid_root_speed: Velocity::new(0.0),
                energy: Energy::new(model.kinetic(&vel) + potential),
            });
        }
        if step % snapshot_stride == 0 {
            push_snapshot(&mut snapshots, &pos, &vel, t);
        }
        let mut pos_new = pos.clone();
        for i in 0..n {
            pos_new[i][0] = pos[i][0] + vel[i][0] * dt_free + 0.5 * accel[i][0] * dt_free * dt_free;
            pos_new[i][1] = pos[i][1] + vel[i][1] * dt_free + 0.5 * accel[i][1] * dt_free * dt_free;
        }
        let (force_new, pot_new) = model.forces(&pos_new);
        let mut vel_new = vel.clone();
        for i in 0..n {
            let a_new = [
                force_new[i][0] / model.mass[i],
                force_new[i][1] / model.mass[i],
            ];
            vel_new[i][0] = vel[i][0] + 0.5 * (accel[i][0] + a_new[0]) * dt_free;
            vel_new[i][1] = vel[i][1] + 0.5 * (accel[i][1] + a_new[1]) * dt_free;
            accel[i] = a_new;
        }
        pos = pos_new;
        vel = vel_new;
        potential = pot_new;
        let e = model.kinetic(&vel) + potential;
        let drift = (e - energy_release).abs() / energy_release.abs().max(1.0e-12);
        max_energy_drift = max_energy_drift.max(drift);
        max_tip_speed = max_tip_speed.max(tip_speed_of(&vel));
    }
    let final_time = t_drive + t_free;
    let final_tip_speed = tip_speed_of(&vel);
    max_tip_speed = max_tip_speed.max(final_tip_speed);
    push_snapshot(&mut snapshots, &pos, &vel, final_time);
    samples.push(WhipSample {
        time: Time::new(final_time),
        tip_speed: Velocity::new(final_tip_speed),
        rigid_root_speed: Velocity::new(0.0),
        energy: Energy::new(model.kinetic(&vel) + potential),
    });
    let _ = model.total_mass();
    Ok(WhipResult {
        samples,
        snapshots,
        max_tip_speed: Velocity::new(max_tip_speed),
        max_rigid_root_speed: Velocity::new(max_rigid_root_speed),
        final_tip_speed: Velocity::new(final_tip_speed),
        max_energy_drift_free: max_energy_drift,
        release_time: Time::new(t_drive),
    })
}

impl Model {
    fn total_mass(&self) -> f64 {
        self.total_mass
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(taper: f64, stiffness_scale: f64) -> WhipConfig {
        let omega = 12.0_f64;
        WhipConfig {
            length: Length::new(0.8),
            root_radius: Length::new(0.005),
            taper_fraction: Dimensionless::new(taper),
            density: Density::new(BASE_WHIP_DENSITY),
            youngs_modulus: Pressure::new(BASE_WHIP_YOUNGS_MODULUS * stiffness_scale),
            beads: 13,
            drive_amplitude: Dimensionless::new(0.35),
            drive_frequency: AngularFrequency::new(omega),
            drive_time: Time::new(core::f64::consts::TAU / omega),
            free_time: Time::new(0.25),
        }
    }

    #[test]
    fn whip_runs_and_conserves_energy_in_free_phase() {
        let cfg = config(0.6, 1.0);
        let r = simulate_whip(&cfg, 1).unwrap();
        assert!(r.max_tip_speed.value().is_finite());
        assert!(r.max_tip_speed.value() > 0.0);
        assert!(r.snapshots.len() > 5);
        assert!(
            r.max_energy_drift_free < 1e-3,
            "{}",
            r.max_energy_drift_free
        );
    }

    #[test]
    fn refinement_is_close() {
        let cfg = config(0.6, 1.0);
        let r1 = simulate_whip(&cfg, 1).unwrap();
        let r2 = simulate_whip(&cfg, 2).unwrap();
        let rel = (r1.max_tip_speed.value() - r2.max_tip_speed.value()).abs()
            / r2.max_tip_speed.value().max(1e-9);
        assert!(rel < 1e-2, "rel={rel}");
    }
}

#[cfg(test)]
mod grad_tests {
    use super::*;

    fn config() -> WhipConfig {
        WhipConfig {
            length: Length::new(0.8),
            root_radius: Length::new(0.005),
            taper_fraction: Dimensionless::new(0.6),
            density: Density::new(BASE_WHIP_DENSITY),
            youngs_modulus: Pressure::new(BASE_WHIP_YOUNGS_MODULUS),
            beads: 8,
            drive_amplitude: Dimensionless::new(0.35),
            drive_frequency: AngularFrequency::new(12.0),
            drive_time: Time::new(0.5),
            free_time: Time::new(0.25),
        }
    }

    #[test]
    fn forces_match_potential_gradient() {
        let cfg = config();
        let m = build(&cfg).unwrap();
        let mut pos = Vec::new();
        for i in 0..m.n {
            let a = 0.1 * i as f64 + 0.02 * (i as f64 * 1.7).sin();
            let x = i as f64 * m.link_len + 0.01 * (i as f64 * 0.9).cos();
            let z = 0.03 * a;
            pos.push([x, z]);
        }
        let (f, _) = m.forces(&pos);
        let h = 1e-7;
        let mut max_rel = 0.0_f64;
        for i in 0..m.n {
            for c in 0..2 {
                let mut p1 = pos.clone();
                let mut p0 = pos.clone();
                p1[i][c] += h;
                p0[i][c] -= h;
                let (_, u1) = m.forces(&p1);
                let (_, u0) = m.forces(&p0);
                let g = -(u1 - u0) / (2.0 * h);
                let fv = f[i][c];
                let denom = fv.abs().max(g.abs()).max(1.0);
                max_rel = max_rel.max((fv - g).abs() / denom);
            }
        }
        assert!(max_rel < 1e-6, "max_rel {max_rel}");
    }
}
