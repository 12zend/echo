//! One-dimensional particle transport in a temperature gradient: thermophoresis and the
//! Soret effect.
//!
//! Thermophoresis uses the continuum-limit velocity of Talbot et al. (1980, J. Fluid Mech.
//! 101, 737; unverified):
//!
//! ```text
//! V_T = -K_T nu (dT/dx) / T
//! ```
//!
//! The Soret model solves
//!
//! ```text
//! J = -rho D (dc/dx + S_T c (1 - c) dT/dx)
//! ```
//!
//! (de Groot & Mazur 1962; unverified) with reflecting boundaries. The thermophoretic
//! number-density flux is `J = u n - D dn/dx` with `u = V_T`.
//!
//! Terms: PH-06-057, PH-06-058

use echo_core::units::{Length, Temperature};

use super::{Diffusivity, EquilibriumError, ExpansionCoefficient, finite, positive};

/// A grid profile in one dimension, sampled at cell centres.
///
/// Terms: PH-06-057, PH-06-058
#[derive(Debug, Clone, PartialEq)]
pub struct GridProfile {
    /// Domain length, m.
    pub length: Length,
    /// Cell-centre values (number density normalised by its mean, or mass fraction).
    pub values: Vec<f64>,
}

/// Solves a tridiagonal system `lower[i] x[i-1] + diag[i] x[i] + upper[i] x[i+1] = rhs[i]`.
fn solve_tridiagonal(
    lower: &[f64],
    diag: &mut [f64],
    upper: &[f64],
    rhs: &mut [f64],
) -> Result<(), EquilibriumError> {
    let n = diag.len();
    if n == 0 || lower.len() != n || upper.len() != n || rhs.len() != n {
        return Err(EquilibriumError::Invalid {
            quantity: "tridiagonal system",
        });
    }
    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];
    for i in 0..n {
        let denom = if i == 0 {
            diag[0]
        } else {
            diag[i] - lower[i] * c_prime[i - 1]
        };
        if !(denom.is_finite() && denom.abs() > 0.0) {
            return Err(EquilibriumError::Invalid {
                quantity: "tridiagonal pivot",
            });
        }
        c_prime[i] = if i + 1 < n { upper[i] / denom } else { 0.0 };
        d_prime[i] = if i == 0 {
            rhs[0] / denom
        } else {
            (rhs[i] - lower[i] * d_prime[i - 1]) / denom
        };
    }
    rhs[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        rhs[i] = d_prime[i] - c_prime[i] * rhs[i + 1];
    }
    Ok(())
}

/// Thermophoresis in a gas between a hot wall (`x = 0`) and a cold wall (`x = L`).
///
/// Terms: PH-06-057
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thermophoresis {
    /// Thermophoretic coefficient `K_T` (dimensionless, continuum limit).
    pub coefficient: f64,
    /// Kinematic viscosity of the gas, m^2 s^-1.
    pub kinematic_viscosity: Diffusivity,
    /// Particle diffusivity, m^2 s^-1.
    pub diffusivity: Diffusivity,
    /// Gap width, m.
    pub length: Length,
    /// Hot-side temperature, K.
    pub hot_temperature: Temperature,
    /// Cold-side temperature, K.
    pub cold_temperature: Temperature,
}

impl Thermophoresis {
    /// Checks the inputs and returns the model.
    ///
    /// Terms: PH-06-057
    pub fn new(
        coefficient: f64,
        kinematic_viscosity: Diffusivity,
        diffusivity: Diffusivity,
        length: Length,
        hot_temperature: Temperature,
        cold_temperature: Temperature,
    ) -> Result<Self, EquilibriumError> {
        let kt = finite(coefficient, "thermophoretic coefficient")?;
        if kt < 0.0 {
            return Err(EquilibriumError::OutOfRange {
                quantity: "thermophoretic coefficient",
                bound: ">= 0",
            });
        }
        positive(kinematic_viscosity.value(), "kinematic viscosity")?;
        positive(diffusivity.value(), "particle diffusivity")?;
        positive(length.value(), "gap width")?;
        let hot = positive(hot_temperature.value(), "hot temperature")?;
        let cold = positive(cold_temperature.value(), "cold temperature")?;
        if hot <= cold {
            return Err(EquilibriumError::OutOfRange {
                quantity: "thermophoresis temperatures",
                bound: "T_hot > T_cold > 0",
            });
        }
        Ok(Self {
            coefficient: kt,
            kinematic_viscosity,
            diffusivity,
            length,
            hot_temperature,
            cold_temperature,
        })
    }

    /// Local thermophoretic velocity at position `x` (m from the hot wall), m/s.
    ///
    /// Terms: PH-06-057
    pub fn drift_velocity(&self, x: f64) -> Result<f64, EquilibriumError> {
        let l = self.length.value();
        let xv = finite(x, "position")?;
        if !(0.0..=l).contains(&xv) {
            return Err(EquilibriumError::OutOfRange {
                quantity: "thermophoresis position",
                bound: "0 <= x <= L",
            });
        }
        let hot = self.hot_temperature.value();
        let cold = self.cold_temperature.value();
        let gradient = (cold - hot) / l;
        let temp = hot + gradient * xv;
        if temp <= 0.0 {
            return Err(EquilibriumError::OutOfRange {
                quantity: "temperature along the gap",
                bound: "> 0",
            });
        }
        Ok(-self.coefficient * self.kinematic_viscosity.value() * gradient / temp)
    }

    /// Integrates the drift-diffusion equation with backward Euler and central face fluxes
    /// for `steps` steps of `dt` seconds. Initial density is uniform and normalised to 1.
    ///
    /// Terms: PH-06-057
    pub fn simulate(
        &self,
        cells: usize,
        dt_seconds: f64,
        steps: usize,
    ) -> Result<GridProfile, EquilibriumError> {
        if cells < 2 || steps == 0 {
            return Err(EquilibriumError::Invalid {
                quantity: "cells or steps",
            });
        }
        let dt = positive(dt_seconds, "time step")?;
        let l = self.length.value();
        let d = self.diffusivity.value();
        let dx = l / cells as f64;
        let mut n = vec![1.0; cells];
        let face_velocity = |j: usize| -> Result<f64, EquilibriumError> {
            let x_face = j as f64 * dx;
            self.drift_velocity(x_face)
        };
        for _ in 0..steps {
            let mut lower = vec![0.0; cells];
            let mut diag = vec![1.0; cells];
            let mut upper = vec![0.0; cells];
            let mut rhs = n.clone();
            let diffusion = d / dx;
            let scale = dt / dx;
            // Right face of cell 0.
            let u_r = face_velocity(1)?;
            diag[0] += scale * (0.5 * u_r + diffusion);
            upper[0] = scale * (0.5 * u_r - diffusion);
            for i in 1..cells {
                // Left face (between i-1 and i) has index i.
                let u_l = face_velocity(i)?;
                if i + 1 < cells {
                    let u_r = face_velocity(i + 1)?;
                    lower[i] = -scale * (0.5 * u_l + diffusion);
                    diag[i] += scale * ((0.5 * u_r + diffusion) + (diffusion - 0.5 * u_l));
                    upper[i] = scale * (0.5 * u_r - diffusion);
                } else {
                    // Right boundary: zero flux.
                    lower[i] = -scale * (0.5 * u_l + diffusion);
                    diag[i] += scale * (diffusion - 0.5 * u_l);
                }
            }
            solve_tridiagonal(&lower, &mut diag, &upper, &mut rhs)?;
            n = rhs;
        }
        Ok(GridProfile {
            length: self.length,
            values: n,
        })
    }
}

/// Binary-mixture Soret (thermodiffusion) model in a slab between cold (`x = 0`) and hot
/// (`x = L`) walls.
///
/// Terms: PH-06-058
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoretSlab {
    /// Diffusion coefficient `D`, m^2 s^-1.
    pub diffusivity: Diffusivity,
    /// Soret coefficient `S_T`, K^-1 (sign is material dependent).
    pub soret: ExpansionCoefficient,
    /// Slab thickness, m.
    pub length: Length,
    /// Cold-wall temperature, K.
    pub cold_temperature: Temperature,
    /// Hot-wall temperature, K.
    pub hot_temperature: Temperature,
    /// Initial uniform mass fraction.
    pub initial_fraction: f64,
}

impl SoretSlab {
    /// Checks the inputs and returns the model.
    ///
    /// Terms: PH-06-058
    pub fn new(
        diffusivity: Diffusivity,
        soret: ExpansionCoefficient,
        length: Length,
        cold_temperature: Temperature,
        hot_temperature: Temperature,
        initial_fraction: f64,
    ) -> Result<Self, EquilibriumError> {
        positive(diffusivity.value(), "diffusivity")?;
        finite(soret.value(), "Soret coefficient")?;
        positive(length.value(), "slab thickness")?;
        let cold = positive(cold_temperature.value(), "cold temperature")?;
        let hot = positive(hot_temperature.value(), "hot temperature")?;
        if hot <= cold {
            return Err(EquilibriumError::OutOfRange {
                quantity: "Soret temperatures",
                bound: "T_hot > T_cold > 0",
            });
        }
        let c0 = finite(initial_fraction, "mass fraction")?;
        if !(0.0 < c0 && c0 < 1.0) {
            return Err(EquilibriumError::OutOfRange {
                quantity: "mass fraction",
                bound: "0 < c < 1",
            });
        }
        Ok(Self {
            diffusivity,
            soret,
            length,
            cold_temperature,
            hot_temperature,
            initial_fraction: c0,
        })
    }

    /// Integrates the Soret diffusion equation with semi-implicit backward Euler
    /// (diffusion implicit, nonlinear thermodiffusion source lagged one step). Initial
    /// concentration is uniform.
    ///
    /// Terms: PH-06-058
    pub fn simulate(
        &self,
        cells: usize,
        dt_seconds: f64,
        steps: usize,
    ) -> Result<GridProfile, EquilibriumError> {
        if cells < 2 || steps == 0 {
            return Err(EquilibriumError::Invalid {
                quantity: "cells or steps",
            });
        }
        let dt = positive(dt_seconds, "time step")?;
        let l = self.length.value();
        let d = self.diffusivity.value();
        let st = self.soret.value();
        let dx = l / cells as f64;
        let gradient = (self.hot_temperature.value() - self.cold_temperature.value()) / l;
        let r = d * dt / (dx * dx);
        let mut c = vec![self.initial_fraction; cells];
        let mut lower = vec![0.0; cells];
        let mut diag = vec![1.0; cells];
        let mut upper = vec![0.0; cells];
        for i in 0..cells {
            if i == 0 {
                diag[i] = 1.0 + r;
                upper[i] = -r;
            } else if i + 1 == cells {
                lower[i] = -r;
                diag[i] = 1.0 + r;
            } else {
                lower[i] = -r;
                diag[i] = 1.0 + 2.0 * r;
                upper[i] = -r;
            }
        }
        for _ in 0..steps {
            let mut source_flux = vec![0.0; cells + 1];
            for j in 1..cells {
                let c_face = 0.5 * (c[j - 1] + c[j]);
                source_flux[j] = -d * st * c_face * (1.0 - c_face) * gradient;
            }
            let mut rhs = vec![0.0; cells];
            for i in 0..cells {
                let divergence = source_flux[i + 1] - source_flux[i];
                rhs[i] = c[i] - dt / dx * divergence;
            }
            let mut d_mut = diag.clone();
            let u_ref = upper.clone();
            solve_tridiagonal(&lower, &mut d_mut, &u_ref, &mut rhs)?;
            c = rhs;
        }
        Ok(GridProfile {
            length: self.length,
            values: c,
        })
    }
}
