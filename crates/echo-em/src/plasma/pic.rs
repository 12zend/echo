//! One-dimensional electrostatic particle-in-cell (PIC) model of electrons over a
//! uniform neutralizing ion background, and the kinetic dispersion relation used
//! to check it.
//!
//! Scheme: cloud-in-cell (linear) weighting, periodic domain, Poisson solved in
//! Fourier space with a direct DFT (`O(N^2)`, adequate for the grid sizes here),
//! leapfrog time stepping. Random numbers come from `echo_core::rng::Rng` only;
//! the code is single-threaded, so the result does not depend on the thread count.
//!
//! The kinetic dispersion of a Maxwellian electron plasma (Landau, 1946; Fried & Conte,
//! *The Plasma Dispersion Function*, Academic Press, 1961): `1 + (1 / k^2 lambda_D^2) (1 + zeta Z(zeta)) = 0`,
//! `zeta = w / (k sqrt(2 k_B T_e / m_e))`, with `Z` the plasma dispersion function.
//!
//! Terms: PH-21-003, PH-21-004

use echo_core::rng::Rng;
use echo_core::units::{Frequency, InverseLength, Length, Temperature, Time};

use super::NumberDensity;
use super::constants::{BOLTZMANN, ELECTRON_MASS, ELEMENTARY_CHARGE, EPSILON_0};
use super::waves::{angular_plasma_frequency, debye_length};
use echo_core::units::ElectricCharge;

/// Configuration of the electron PIC run.
///
/// Terms: PH-21-003, PH-21-004
#[derive(Debug, Clone, Copy)]
pub struct PicConfig {
    /// Periodic domain length.
    pub length: Length,
    /// Number of grid cells (nodes).
    pub cells: usize,
    /// Electron density (= ion background density).
    pub density: NumberDensity,
    /// Electron temperature (Maxwellian).
    pub temperature: Temperature,
    /// Macro-particles per cell.
    pub particles_per_cell: usize,
    /// Relative amplitude of the initial density perturbation `n = n0 (1 + a cos k x)`.
    pub perturbation: f64,
    /// Mode number of the perturbation (`k = 2 pi mode / length`).
    pub mode: usize,
    /// Seed of the counter-based random stream.
    pub seed: u64,
    /// Time step.
    pub dt: Time,
}

/// Electron PIC state. Positions and velocities are stored in SI units.
///
/// Terms: PH-21-003, PH-21-004
pub struct ElectronPic1D {
    cfg: PicConfig,
    dx: f64,
    weight: f64,
    x: Vec<f64>,
    v: Vec<f64>,
    /// Electric field at the nodes.
    e_nodes: Vec<f64>,
    cos_table: Vec<f64>,
    sin_table: Vec<f64>,
    time: f64,
}

impl ElectronPic1D {
    /// Builds a quiet-start initial condition: uniform spacing, a displacement that
    /// gives the density perturbation, and Maxwellian velocities from the counter RNG.
    ///
    /// Terms: PH-21-003
    pub fn new(cfg: PicConfig) -> Self {
        let l = cfg.length.value();
        let n_cells = cfg.cells;
        let np = n_cells * cfg.particles_per_cell;
        let dx = l / n_cells as f64;
        let k = 2.0 * std::f64::consts::PI * cfg.mode as f64 / l;
        let n0 = cfg.density.value();
        // Macro-particle weight: electron charge per particle, so that the mean density is n0.
        let weight = n0 * l / np as f64;
        let rng = Rng::new(cfg.seed, 0);
        let sigma = (BOLTZMANN * cfg.temperature.value() / ELECTRON_MASS).sqrt();
        let mut x = Vec::with_capacity(np);
        let mut v = Vec::with_capacity(np);
        for p in 0..np {
            let x0 = (p as f64 + 0.5) * l / np as f64;
            // Density n0 (1 + a cos k x) from a displacement delta = -(a/k) sin(k x0).
            let disp = -(cfg.perturbation / k) * (k * x0).sin();
            x.push((x0 + disp).rem_euclid(l));
            // Box-Muller, two uniforms from the counter RNG (u1 avoids zero).
            let u1 = 1.0 - rng.uniform_f64(p as u32, 0, 0);
            let u2 = rng.uniform_f64(p as u32, 0, 1);
            let g = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            v.push(sigma * g);
        }
        let cos_table = (0..n_cells * n_cells)
            .map(|idx| {
                let (j, m) = (idx / n_cells, idx % n_cells);
                (2.0 * std::f64::consts::PI * (j * m) as f64 / n_cells as f64).cos()
            })
            .collect();
        let sin_table = (0..n_cells * n_cells)
            .map(|idx| {
                let (j, m) = (idx / n_cells, idx % n_cells);
                (2.0 * std::f64::consts::PI * (j * m) as f64 / n_cells as f64).sin()
            })
            .collect();
        let mut pic = Self {
            cfg,
            dx,
            weight,
            x,
            v,
            e_nodes: vec![0.0; n_cells],
            cos_table,
            sin_table,
            time: 0.0,
        };
        pic.solve_field();
        // Leapfrog start: velocities at t = -dt/2.
        let half = -0.5 * cfg.dt.value();
        let acc = pic.acceleration_at_particles();
        for (vi, ai) in pic.v.iter_mut().zip(acc) {
            *vi += half * ai;
        }
        pic
    }

    /// Electron charge-to-mass acceleration factor applied to the field: `-e / m_e`.
    fn qm(&self) -> f64 {
        -ELEMENTARY_CHARGE / ELECTRON_MASS
    }

    /// Solves Poisson's equation on the nodes: `dE/dx = rho / eps0`,
    /// with `rho = -e (n_e - n0)` (the uniform ion background cancels the mean).
    fn solve_field(&mut self) {
        let n = self.cfg.cells;
        let mut density = vec![0.0f64; n];
        for &xp in &self.x {
            let s = xp / self.dx;
            let j = s.floor() as usize % n;
            let f = s - s.floor();
            density[j] += (1.0 - f) * self.weight;
            density[(j + 1) % n] += f * self.weight;
        }
        // Number density per node (weight sum divided by dx).
        let n0 = self.cfg.density.value();
        let rho: Vec<f64> = density
            .iter()
            .map(|&count| -ELEMENTARY_CHARGE * (count / self.dx - n0))
            .collect();
        // Fourier transform rho, then E_k = -i rho_k / (k eps0) with k = 2 pi m / N dx.
        let l = self.cfg.length.value();
        let kfac = 2.0 * std::f64::consts::PI / l;
        let mut e_hat_re = vec![0.0f64; n];
        let mut e_hat_im = vec![0.0f64; n];
        for m in 1..n {
            let mut re = 0.0;
            let mut im = 0.0;
            for (j, &r) in rho.iter().enumerate() {
                let c = self.cos_table[m * n + j];
                let s = self.sin_table[m * n + j];
                re += r * c;
                im -= r * s;
            }
            // Ehat_m = -i rho_m / (k_m eps0), with the transform sign convention above.
            let km = kfac * m.min(n - m) as f64;
            let signed_k = if m <= n / 2 { km } else { -km };
            // Divide by (i k): (re + i im) / (i k) = (im - i re) / k.
            e_hat_re[m] = im / (signed_k * EPSILON_0);
            e_hat_im[m] = -re / (signed_k * EPSILON_0);
        }
        // Inverse transform: E_j = (1/N) sum_m Ehat_m exp(+i 2 pi m j / N), keep the real part.
        for (j, e) in self.e_nodes.iter_mut().enumerate() {
            let mut acc = 0.0;
            for m in 1..n {
                let c = self.cos_table[m * n + j];
                let s = self.sin_table[m * n + j];
                acc += e_hat_re[m] * c - e_hat_im[m] * s;
            }
            *e = acc / n as f64;
        }
    }

    /// Acceleration of each particle from the node field (cloud-in-cell gather).
    fn acceleration_at_particles(&self) -> Vec<f64> {
        let n = self.cfg.cells;
        let qm = self.qm();
        self.x
            .iter()
            .map(|&xp| {
                let s = xp / self.dx;
                let j = s.floor() as usize % n;
                let f = s - s.floor();
                let e = (1.0 - f) * self.e_nodes[j] + f * self.e_nodes[(j + 1) % n];
                qm * e
            })
            .collect()
    }

    /// Advances one leapfrog step.
    ///
    /// Terms: PH-21-003
    pub fn step(&mut self) {
        let dt = self.cfg.dt.value();
        let l = self.cfg.length.value();
        let acc = self.acceleration_at_particles();
        for (vi, ai) in self.v.iter_mut().zip(acc) {
            *vi += dt * ai;
        }
        for (xp, vp) in self.x.iter_mut().zip(&self.v) {
            *xp = (*xp + dt * vp).rem_euclid(l);
        }
        self.time += dt;
        self.solve_field();
    }

    /// Runs `steps` steps and returns the time series of the sine moment of the field
    /// (`(2/N) sum_j E_j sin(k x_j)`), which oscillates as the standing mode.
    ///
    /// Terms: PH-21-003, PH-21-004
    pub fn run_mode_series(&mut self, steps: usize) -> Vec<f64> {
        let mut out = Vec::with_capacity(steps + 1);
        out.push(self.mode_sine_moment());
        for _ in 0..steps {
            self.step();
            out.push(self.mode_sine_moment());
        }
        out
    }

    /// `(2/N) sum_j E_j sin(k x_j)` on the nodes.
    pub fn mode_sine_moment(&self) -> f64 {
        let n = self.cfg.cells;
        let m = self.cfg.mode;
        let mut acc = 0.0;
        #[allow(clippy::needless_range_loop)]
        for j in 0..n {
            let s = (2.0 * std::f64::consts::PI * (m * j) as f64 / n as f64).sin();
            acc += self.e_nodes[j] * s;
        }
        2.0 * acc / n as f64
    }

    /// Total energy per unit length (kinetic of electrons + field energy), J m^-1.
    /// The electrons are at the given velocities; the leapfrog velocities are at half steps,
    /// so the kinetic part uses the average of the two half-step velocities (as a diagnostic only).
    ///
    /// Terms: PH-21-003
    pub fn energy_per_length(&self) -> f64 {
        let kin: f64 = self
            .v
            .iter()
            .map(|v| 0.5 * ELECTRON_MASS * v * v)
            .sum::<f64>()
            * self.weight
            / self.cfg.length.value();
        let field: f64 = self
            .e_nodes
            .iter()
            .map(|e| 0.5 * EPSILON_0 * e * e)
            .sum::<f64>()
            * self.dx
            / self.cfg.length.value();
        kin + field
    }

    /// Electron plasma angular frequency of the run.
    ///
    /// Terms: PH-21-003
    pub fn plasma_angular_frequency(&self) -> Frequency {
        angular_plasma_frequency(self.cfg.density)
    }

    /// Debye length of the run.
    ///
    /// Terms: PH-21-004
    pub fn debye(&self) -> Length {
        debye_length(
            self.cfg.temperature,
            self.cfg.density,
            ElectricCharge::new(-ELEMENTARY_CHARGE),
        )
    }

    /// Wavenumber of the perturbation.
    ///
    /// Terms: PH-21-003
    pub fn wavenumber(&self) -> InverseLength {
        InverseLength::new(
            2.0 * std::f64::consts::PI * self.cfg.mode as f64 / self.cfg.length.value(),
        )
    }

    /// Simulated time.
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }
}

/// Plasma dispersion function `Z(zeta)` for complex `zeta = (re, im)`.
///
/// For `|zeta| < 4` the Taylor series `Z = i sqrt(pi) exp(-zeta^2) - 2 zeta sum_n (-2 zeta^2)^n / (2n+1)!!`
/// is used. For `|zeta| >= 4` in the upper half plane the asymptotic series
/// `Z ~ -(1/zeta) sum_n (2n-1)!! / (2 zeta^2)^n` (truncated at its smallest term) is used.
/// The lower half plane follows from `Z(zeta) = 2 i sqrt(pi) exp(-zeta^2) - Z(-zeta)`.
///
/// Terms: PH-21-003
pub fn plasma_dispersion_z(zeta: (f64, f64)) -> (f64, f64) {
    if zeta.1 < 0.0 {
        let neg = plasma_dispersion_z((-zeta.0, -zeta.1));
        // 2 i sqrt(pi) exp(-zeta^2) - Z(-zeta)
        let z2 = (zeta.0 * zeta.0 - zeta.1 * zeta.1, 2.0 * zeta.0 * zeta.1);
        let e = (-z2.0).exp();
        let (es, ec) = (-z2.1).sin_cos();
        let sp2 = 2.0 * std::f64::consts::PI.sqrt();
        // i * (a + i b) = -b + i a with (a, b) = e (cos, sin)
        let head = (-sp2 * e * es, sp2 * e * ec);
        return (head.0 - neg.0, head.1 - neg.1);
    }
    let (zr, zi) = zeta;
    let z2 = (zr * zr - zi * zi, 2.0 * zr * zi);
    if zr.hypot(zi) >= 4.0 {
        // Asymptotic: -(1/zeta) * sum_n a_n with a_0 = 1, a_{n} = a_{n-1} (2n-1) / (2 zeta^2).
        let inv2z2 = complex_div((0.5, 0.0), z2);
        let mut term = (1.0, 0.0);
        let mut sum = (0.0, 0.0);
        for n in 0..200usize {
            sum.0 += term.0;
            sum.1 += term.1;
            let next = (
                term.0 * inv2z2.0 - term.1 * inv2z2.1,
                term.0 * inv2z2.1 + term.1 * inv2z2.0,
            );
            let factor = (2 * n + 1) as f64;
            let cand = (next.0 * factor, next.1 * factor);
            // Optimal truncation: the asymptotic terms first shrink, then grow.
            if cand.0.hypot(cand.1) > term.0.hypot(term.1) {
                break;
            }
            term = cand;
            if term.0.hypot(term.1) < 1e-17 * sum.0.hypot(sum.1) {
                break;
            }
        }
        let inv_zeta = complex_div((1.0, 0.0), zeta);
        return (
            -(inv_zeta.0 * sum.0 - inv_zeta.1 * sum.1),
            -(inv_zeta.0 * sum.1 + inv_zeta.1 * sum.0),
        );
    }
    // exp(-zeta^2)
    let e = (-z2.0).exp();
    let (es, ec) = (-z2.1).sin_cos();
    let exp_re = e * ec;
    let exp_im = e * es;
    // sum_n (-2 zeta^2)^n / (2n+1)!!
    let w = (-2.0 * z2.0, -2.0 * z2.1);
    let mut term = (1.0, 0.0);
    let mut sum = (0.0, 0.0);
    for n in 0..400 {
        sum.0 += term.0;
        sum.1 += term.1;
        // a_{n+1} = a_n * w / (2n+3)
        let t = (term.0 * w.0 - term.1 * w.1, term.0 * w.1 + term.1 * w.0);
        term = (t.0 / (2 * n + 3) as f64, t.1 / (2 * n + 3) as f64);
        if term.0.hypot(term.1) < 1e-17 {
            break;
        }
    }
    // -2 zeta * sum
    let two_z = (-2.0 * zr, -2.0 * zi);
    let tail = (
        two_z.0 * sum.0 - two_z.1 * sum.1,
        two_z.0 * sum.1 + two_z.1 * sum.0,
    );
    // i sqrt(pi) exp(-zeta^2)
    let sp = std::f64::consts::PI.sqrt();
    let head = (-sp * exp_im, sp * exp_re);
    (head.0 + tail.0, head.1 + tail.1)
}

const SQRT_2: f64 = std::f64::consts::SQRT_2;

/// Solves the Maxwellian electron dispersion relation `1 + (1/(k lambda)^2)(1 + zeta Z(zeta)) = 0`
/// for the complex frequency `w / w_pe`, starting from `guess`, with a secant iteration.
/// Returns `(Re w/w_pe, Im w/w_pe)`.
///
/// Terms: PH-21-003, PH-21-004
pub fn landau_root(k_lambda_d: f64, guess: (f64, f64)) -> (f64, f64) {
    // w_th = sqrt(2 k_B T / m) = sqrt(2) lambda w_pe, so k w_th = sqrt(2) k lambda w_pe and
    // zeta = (w / w_pe) / (sqrt(2) k lambda).
    let kl = k_lambda_d;
    let inv_k2l2 = 1.0 / (kl * kl);
    let f = |w: (f64, f64)| -> (f64, f64) {
        let zeta = (w.0 / (SQRT_2 * kl), w.1 / (SQRT_2 * kl));
        let z = plasma_dispersion_z(zeta);
        // zeta * Z
        let zz = (zeta.0 * z.0 - zeta.1 * z.1, zeta.0 * z.1 + zeta.1 * z.0);
        (1.0 + inv_k2l2 * (1.0 + zz.0), inv_k2l2 * zz.1)
    };
    let mut x0 = guess;
    let mut x1 = (guess.0 * 1.001, guess.1 + 1e-4);
    let mut f0 = f(x0);
    let mut f1 = f(x1);
    for _ in 0..200 {
        // secant: x2 = x1 - f1 (x1 - x0) / (f1 - f0), complex division
        let num = (x1.0 - x0.0, x1.1 - x0.1);
        let den = (f1.0 - f0.0, f1.1 - f0.1);
        let q = complex_div(
            (f1.0 * num.0 - f1.1 * num.1, f1.0 * num.1 + f1.1 * num.0),
            den,
        );
        let x2 = (x1.0 - q.0, x1.1 - q.1);
        x0 = x1;
        f0 = f1;
        x1 = x2;
        f1 = f(x1);
        if f1.0.hypot(f1.1) < 1e-14 {
            break;
        }
    }
    x1
}

fn complex_div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}
