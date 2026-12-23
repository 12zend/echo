//! Seeded linear sea surface: a sum of plane waves with spectrum-given amplitudes and
//! random phases, its orbital displacement, and a symplectic time stepper.
//!
//! `eta(x, y, t) = sum_i a_i cos(k_i . x - omega_i t + phi_i)` with
//! `a_ij^2 = 2 S(omega_i) d omega D(theta_j) d theta`, so that the ensemble mean of `eta^2` is
//! `sum a_ij^2 / 2 = integral S d omega` (the discrete sum converges to the spectrum integral).
//! Phases come from the counter-based RNG `echo_core::rng::Rng` and do not depend on the
//! thread count or the evaluation order.
//!
//! Time evolution advances the complex mode amplitude `Z_i'' = -omega_i^2 Z_i` by leapfrog
//! (second order, time reversible). The deep-water orbital displacement is linear with
//! amplitude `a` at the surface.
//!
//! Terms: PH-05-035, PH-05-037

use echo_core::rng::Rng;
use echo_core::units::{Area, Dimensionless, Frequency, InverseLength, Length, Seconds};

use super::dispersion::{DispersionError, FluidProperties, WaterDepth, wavenumber_from_frequency};
use super::spectrum::{CosPowerSpread, JonswapSpectrum};

/// Errors from building a sea state.
///
/// Terms: PH-05-037
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldError {
    /// Fewer than one frequency bin or direction bin, or an empty or reversed frequency range.
    InvalidResolution,
    /// The dispersion relation could not be inverted at a bin frequency.
    Dispersion(DispersionError),
}

impl From<DispersionError> for FieldError {
    fn from(e: DispersionError) -> Self {
        Self::Dispersion(e)
    }
}

impl std::fmt::Display for FieldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidResolution => write!(f, "invalid frequency or direction resolution"),
            Self::Dispersion(e) => write!(f, "dispersion: {e}"),
        }
    }
}

impl std::error::Error for FieldError {}

/// One plane-wave component of the sea surface.
///
/// Terms: PH-05-035, PH-05-037
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaveComponent {
    /// Wavenumber magnitude `k`.
    pub wavenumber: InverseLength<f64>,
    /// Direction of propagation `theta` (rad, from the x axis).
    pub direction: f64,
    /// Angular frequency `omega`.
    pub frequency: Frequency<f64>,
    /// Amplitude `a` (surface elevation of this component).
    pub amplitude: Length<f64>,
    /// Random phase `phi` (rad).
    pub phase: f64,
}

impl WaveComponent {
    fn kx(&self) -> f64 {
        self.wavenumber.value() * self.direction.cos()
    }
    fn ky(&self) -> f64 {
        self.wavenumber.value() * self.direction.sin()
    }
}

/// A linear sea surface: a set of plane-wave components.
///
/// Terms: PH-05-035, PH-05-037
#[derive(Debug, Clone, PartialEq)]
pub struct SeaState {
    components: Vec<WaveComponent>,
}

impl SeaState {
    /// Builds a sea state from explicit components.
    ///
    /// Terms: PH-05-035
    pub fn from_components(components: Vec<WaveComponent>) -> Self {
        Self { components }
    }

    /// Builds a sea state from a JONSWAP spectrum and directional spreading.
    ///
    /// Frequencies are `n_freq` midpoint bins over `[omega_lo, omega_hi]`, directions are `n_dir`
    /// midpoint bins over one full turn around the mean direction. Each bin gets amplitude
    /// `a = sqrt(2 S(omega) d omega D(theta) d theta)` and a phase drawn from the RNG with
    /// `(seed, bin index)`.
    ///
    /// Terms: PH-05-037
    pub fn from_spectrum(
        spectrum: &JonswapSpectrum,
        spread: &CosPowerSpread,
        fluid: &FluidProperties,
        depth: WaterDepth,
        omega_range: (Frequency<f64>, Frequency<f64>),
        resolution: (usize, usize),
        seed: u64,
    ) -> Result<Self, FieldError> {
        let (lo, hi) = (omega_range.0.value(), omega_range.1.value());
        let (n_freq, n_dir) = resolution;
        if n_freq == 0 || n_dir == 0 || lo.is_nan() || hi.is_nan() || lo <= 0.0 || hi <= lo {
            return Err(FieldError::InvalidResolution);
        }
        let rng = Rng::new(seed, 0);
        let d_omega = (hi - lo) / n_freq as f64;
        let d_theta = 2.0 * std::f64::consts::PI / n_dir as f64;
        let mut components = Vec::with_capacity(n_freq * n_dir);
        for i in 0..n_freq {
            let omega = lo + (i as f64 + 0.5) * d_omega;
            let frequency = Frequency::new(omega);
            let s = spectrum.density(frequency).value();
            let k = wavenumber_from_frequency(frequency, fluid, depth)?;
            for j in 0..n_dir {
                let direction =
                    spread.mean_direction() - std::f64::consts::PI + (j as f64 + 0.5) * d_theta;
                let dens = spread.density(direction);
                let index = (i * n_dir + j) as u32;
                let amplitude = (2.0 * s * d_omega * dens * d_theta).sqrt();
                components.push(WaveComponent {
                    wavenumber: k,
                    direction,
                    frequency,
                    amplitude: Length::new(amplitude),
                    phase: 2.0 * std::f64::consts::PI * rng.uniform_f64(index, 0, 0),
                });
            }
        }
        Ok(Self { components })
    }

    /// The plane-wave components.
    pub fn components(&self) -> &[WaveComponent] {
        &self.components
    }

    /// Ensemble-mean variance of the elevation, `sum a^2 / 2`.
    ///
    /// Terms: PH-05-037
    pub fn variance(&self) -> Area<f64> {
        let v: f64 = self
            .components
            .iter()
            .map(|c| 0.5 * c.amplitude.value().powi(2))
            .sum();
        Area::new(v)
    }

    /// Surface elevation `eta(x, y, t)`.
    ///
    /// Terms: PH-05-035, PH-05-037
    pub fn elevation(&self, x: Length<f64>, y: Length<f64>, t: Seconds<f64>) -> Length<f64> {
        let v: f64 = self
            .components
            .iter()
            .map(|c| c.amplitude.value() * phase_of(c, x.value(), y.value(), t.value()).cos())
            .sum();
        Length::new(v)
    }

    /// Horizontal orbital displacement `(xi_x, xi_y)` of the surface particles at `(x, y, t)`.
    ///
    /// Deep-water linear kinematics: `xi = -sum a k_hat sin(psi)`, with amplitude `a` at the
    /// surface. Terms: PH-05-035
    pub fn horizontal_displacement(
        &self,
        x: Length<f64>,
        y: Length<f64>,
        t: Seconds<f64>,
    ) -> (Length<f64>, Length<f64>) {
        let (mut sx, mut sy) = (0.0, 0.0);
        for c in &self.components {
            let s = c.amplitude.value() * phase_of(c, x.value(), y.value(), t.value()).sin();
            sx -= s * c.direction.cos();
            sy -= s * c.direction.sin();
        }
        (Length::new(sx), Length::new(sy))
    }

    /// Jacobian `J = d(x + xi_x)/dx` of the Lagrangian map in x, linearized:
    /// `J = 1 - sum a k cos^2(theta) cos(psi)`. Zero at `k a = 1` for a single component along x
    /// (the Gerstner cusp).
    ///
    /// Terms: PH-05-035
    pub fn jacobian_x(
        &self,
        x: Length<f64>,
        y: Length<f64>,
        t: Seconds<f64>,
    ) -> Dimensionless<f64> {
        let mut j = 1.0;
        for c in &self.components {
            let cos_dir = c.direction.cos();
            j -= c.amplitude.value()
                * c.wavenumber.value()
                * cos_dir
                * cos_dir
                * phase_of(c, x.value(), y.value(), t.value()).cos();
        }
        Dimensionless::new(j)
    }

    /// Starts the time stepper from `t = 0` with the traveling-wave initial conditions.
    ///
    /// Terms: PH-05-035
    pub fn oscillators(&self) -> Oscillators {
        let mut z = Vec::with_capacity(self.components.len());
        let mut p = Vec::with_capacity(self.components.len());
        let mut omega = Vec::with_capacity(self.components.len());
        let mut kvec = Vec::with_capacity(self.components.len());
        for c in &self.components {
            let a = c.amplitude.value();
            let (zr, zi) = (a * c.phase.cos(), a * c.phase.sin());
            let w = c.frequency.value();
            z.push([zr, zi]);
            // d/dt (Z e^{-i omega t}) at t = 0 is -i omega Z.
            p.push([w * zi, -w * zr]);
            omega.push(w);
            kvec.push([c.kx(), c.ky()]);
        }
        Oscillators { omega, kvec, z, p }
    }
}

fn phase_of(c: &WaveComponent, x: f64, y: f64, t: f64) -> f64 {
    c.kx() * x + c.ky() * y - c.frequency.value() * t + c.phase
}

/// Mode-wise state of the linear sea, advanced in time by leapfrog.
///
/// Each mode is the complex amplitude `Z_i` with `Z_i'' = -omega_i^2 Z_i`. The elevation is
/// `Re sum Z_i exp(i k_i . x)`.
///
/// Terms: PH-05-035
#[derive(Debug, Clone, PartialEq)]
pub struct Oscillators {
    omega: Vec<f64>,
    kvec: Vec<[f64; 2]>,
    z: Vec<[f64; 2]>,
    p: Vec<[f64; 2]>,
}

impl Oscillators {
    /// One leapfrog step of length `dt` (kick–drift–kick).
    ///
    /// Second-order accurate in `dt`. Exactly reversible when combined with [`Self::reverse`].
    ///
    /// Terms: PH-05-035
    pub fn step(&mut self, dt: Seconds<f64>) {
        let h = 0.5 * dt.value();
        let d = dt.value();
        for i in 0..self.z.len() {
            let w2 = self.omega[i] * self.omega[i];
            for part in 0..2 {
                self.p[i][part] -= h * w2 * self.z[i][part];
            }
            for part in 0..2 {
                self.z[i][part] += d * self.p[i][part];
            }
            for part in 0..2 {
                self.p[i][part] -= h * w2 * self.z[i][part];
            }
        }
    }

    /// Advances `n` steps of length `dt`.
    ///
    /// Terms: PH-05-035
    pub fn advance(&mut self, dt: Seconds<f64>, n: usize) {
        for _ in 0..n {
            self.step(dt);
        }
    }

    /// Flips the momentum, which turns the next steps into the reverse of the previous ones.
    ///
    /// Terms: PH-05-035
    pub fn reverse(&mut self) {
        for p in &mut self.p {
            p[0] = -p[0];
            p[1] = -p[1];
        }
    }

    /// Surface elevation of the current state at `(x, y)`.
    ///
    /// Terms: PH-05-035, PH-05-037
    pub fn elevation(&self, x: Length<f64>, y: Length<f64>) -> Length<f64> {
        let mut v = 0.0;
        for (z, k) in self.z.iter().zip(&self.kvec) {
            let arg = k[0] * x.value() + k[1] * y.value();
            // Re[(zr + i zi)(cos arg + i sin arg)] = zr cos arg - zi sin arg
            v += z[0] * arg.cos() - z[1] * arg.sin();
        }
        Length::new(v)
    }

    /// Complex mode amplitudes `Z_i` (real, imaginary).
    pub fn amplitudes(&self) -> &[[f64; 2]] {
        &self.z
    }

    /// Momenta `Z_i'` (real, imaginary).
    pub fn momenta(&self) -> &[[f64; 2]] {
        &self.p
    }
}
