//! Tidal bores: the stationary hydraulic-jump relation and a one-dimensional HLL
//! shallow-water solver (PH-10-023 T0/T1).
//!
//! Conjugate depth `d_2 / d_1 = (sqrt(1 + 8 Fr_1^2) - 1) / 2` and `U_2 = U_1 d_1 / d_2`
//! (Chow 1959; unverified against the text). The numerical solver is a conservative
//! finite-volume scheme with HLL fluxes and a CFL time step.
//!
//! Terms: PH-10-023

use echo_core::units::{Acceleration, Length, Velocity};

/// Conjugate depth `d_2` of a hydraulic jump with upstream depth `d_1` and Froude
/// number `Fr_1 > 1`.
///
/// Terms: PH-10-023
pub fn conjugate_depth(d1: Length<f64>, froude: f64) -> Length<f64> {
    Length::new(d1.value() * ((1.0 + 8.0 * froude * froude).sqrt() - 1.0) / 2.0)
}

/// Post-jump velocity `U_2 = U_1 d_1 / d_2` (mass conservation).
///
/// Terms: PH-10-023
pub fn conjugate_velocity(u1: Velocity<f64>, d1: Length<f64>, d2: Length<f64>) -> Velocity<f64> {
    Velocity::new(u1.value() * d1.value() / d2.value())
}

/// Upstream Froude number `Fr = U / sqrt(g d)`.
///
/// Terms: PH-10-023
pub fn froude(velocity: Velocity<f64>, depth: Length<f64>, gravity: Acceleration<f64>) -> f64 {
    velocity.value().abs() / (gravity.value() * depth.value()).sqrt()
}

/// One-dimensional shallow-water state (depth, velocity) on a uniform grid.
///
/// Terms: PH-10-023
#[derive(Debug, Clone)]
pub struct BoreSolver {
    h: Vec<f64>,
    hu: Vec<f64>,
    dx: f64,
    g: f64,
    time: f64,
}

impl BoreSolver {
    /// Builds a solver from cell depths and velocities.
    ///
    /// Terms: PH-10-023
    pub fn new(
        depths: &[Length<f64>],
        velocities: &[Velocity<f64>],
        dx: Length<f64>,
        gravity: Acceleration<f64>,
    ) -> Self {
        let h: Vec<f64> = depths.iter().map(|d| d.value()).collect();
        let hu: Vec<f64> = h
            .iter()
            .zip(velocities)
            .map(|(d, v)| d * v.value())
            .collect();
        Self {
            h,
            hu,
            dx: dx.value(),
            g: gravity.value(),
            time: 0.0,
        }
    }

    /// Cell depths.
    pub fn depths(&self) -> Vec<Length<f64>> {
        self.h.iter().map(|&v| Length::new(v)).collect()
    }

    /// Cell velocities.
    pub fn velocities(&self) -> Vec<Velocity<f64>> {
        self.h
            .iter()
            .zip(&self.hu)
            .map(|(&d, &q)| Velocity::new(if d > 1.0e-12 { q / d } else { 0.0 }))
            .collect()
    }

    /// Elapsed time.
    pub fn time(&self) -> f64 {
        self.time
    }

    fn flux(h: f64, q: f64, g: f64) -> [f64; 2] {
        let u = if h > 1.0e-12 { q / h } else { 0.0 };
        [q, q * u + 0.5 * g * h * h]
    }

    fn hll(left: (f64, f64), right: (f64, f64), g: f64) -> [f64; 2] {
        let (hl, ql) = left;
        let (hr, qr) = right;
        let ul = if hl > 1.0e-12 { ql / hl } else { 0.0 };
        let ur = if hr > 1.0e-12 { qr / hr } else { 0.0 };
        let cl = (g * hl).sqrt();
        let cr = (g * hr).sqrt();
        let sl = (ul - cl).min(ur - cr);
        let sr = (ul + cl).max(ur + cr);
        let fl = Self::flux(hl, ql, g);
        let fr = Self::flux(hr, qr, g);
        if sl >= 0.0 {
            fl
        } else if sr <= 0.0 {
            fr
        } else {
            let mut out = [0.0; 2];
            for k in 0..2 {
                out[k] =
                    (sr * fl[k] - sl * fr[k] + sl * sr * (right.1 * 0.0 + hr * 0.0)) / (sr - sl);
            }
            // Standard HLL: (sr F_l - sl F_r + sl sr (U_r - U_l)) / (sr - sl).
            let u_l = [hl, ql];
            let u_r = [hr, qr];
            for (k, out_k) in out.iter_mut().enumerate() {
                *out_k = (sr * fl[k] - sl * fr[k] + sl * sr * (u_r[k] - u_l[k])) / (sr - sl);
            }
            out
        }
    }

    /// Takes one explicit HLL step with the given time step.
    ///
    /// Terms: PH-10-023
    pub fn step(&mut self, dt: f64) {
        let n = self.h.len();
        let mut flux = vec![[0.0; 2]; n + 1];
        // Closed walls so that total mass is conserved during the bore run.
        flux[0] = [0.0, 0.5 * self.g * self.h[0] * self.h[0]];
        flux[n] = [0.0, 0.5 * self.g * self.h[n - 1] * self.h[n - 1]];
        for i in 0..n - 1 {
            flux[i + 1] = Self::hll(
                (self.h[i], self.hu[i]),
                (self.h[i + 1], self.hu[i + 1]),
                self.g,
            );
        }
        let scale = dt / self.dx;
        for i in 0..n {
            self.h[i] -= scale * (flux[i + 1][0] - flux[i][0]);
            self.hu[i] -= scale * (flux[i + 1][1] - flux[i][1]);
        }
        self.time += dt;
    }

    /// Stable time step for CFL `cfl`.
    pub fn stable_dt(&self, cfl: f64) -> f64 {
        let max_speed = self
            .h
            .iter()
            .zip(&self.hu)
            .map(|(&h, &q)| {
                let u = if h > 1.0e-12 { q / h } else { 0.0 };
                u.abs() + (self.g * h).sqrt()
            })
            .fold(0.0_f64, f64::max);
        if max_speed > 0.0 {
            cfl * self.dx / max_speed
        } else {
            1.0
        }
    }

    /// Total mass per unit width `sum h dx`.
    pub fn mass(&self) -> f64 {
        self.h.iter().sum::<f64>() * self.dx
    }
}
