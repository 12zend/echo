//! Gravity-driven thin-film spreading and the Huppert self-similar solution.
//!
//! Horizontal plane (`theta = 0`), capillarity neglected:
//! `dh/dt = (rho g / (3 mu)) d/dx (h^3 dh/dx)`.
//!
//! With constant volume per unit width `V` (area, m^2) and `D = rho g / (3 mu)`
//! (m^-1 s^-1), the self-similar solution is
//! `h(x, t) = (V / L) f(x / L)`, `L = (D V^3 t)^(1/5)`,
//! `f(xi) = [3 (a^2 - xi^2) / 10]^(1/3)` for `|xi| <= a`, zero outside,
//! where `a` normalizes `integral f dxi = 1` and is about `0.9310743`.
//! The profile itself has the 1/3-power shape and the front moves as `t^(1/5)`.
//! Derived directly from the lubrication equation; matches Huppert (1982),
//! whose paper was not opened on this branch (unverified bibliographic detail).
//!
//! Terms: PH-05-085

use std::sync::OnceLock;

use echo_core::units::{Acceleration, Area, Density, Length, Time};

use super::{
    DynamicViscosity, ThinFilmError, require_finite, require_non_negative, require_positive,
};

/// Self-similar front constant `a` such that the profile support is `|xi| <= a`
/// and `integral_{-a}^{a} [3(a^2 - xi^2)/10]^(1/3) dxi = 1`.
///
/// Computed by Simpson quadrature of `2 integral_0^{pi/2} cos^(5/3) phi d phi`.
///
/// Terms: PH-05-085
pub fn huppert_similarity_constant() -> f64 {
    static A: OnceLock<f64> = OnceLock::new();
    *A.get_or_init(|| {
        // J = integral_{-1}^{1} (1 - s^2)^(1/3) ds = 2 integral_0^{pi/2} cos^(5/3) phi dphi.
        const N: usize = 20_000;
        let h = std::f64::consts::FRAC_PI_2 / N as f64;
        let mut sum = 0.0;
        for i in 0..=N {
            let phi = i as f64 * h;
            let weight = if i == 0 || i == N {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += weight * phi.cos().powf(5.0 / 3.0);
        }
        let j_total = 2.0 * sum * h / 3.0;
        let prefix = (3.0_f64 / 10.0).powf(1.0 / 3.0) * j_total;
        (1.0 / prefix).powf(3.0 / 5.0)
    })
}

/// Self-similar profile factor `f(xi) = [3(a^2 - xi^2)/10]^(1/3)` for
/// `|xi| <= a`, else zero.
fn huppert_profile_factor(xi: f64) -> f64 {
    let a = huppert_similarity_constant();
    if xi.abs() >= a {
        0.0
    } else {
        (0.3 * (a * a - xi * xi)).powf(1.0 / 3.0)
    }
}

/// Diffusion coefficient `D = rho g / (3 mu)` (m^-1 s^-1) of the horizontal
/// gravity-spreading equation.
fn gravity_diffusion(
    density: Density,
    viscosity: DynamicViscosity,
    gravity: Acceleration,
) -> Result<f64, ThinFilmError> {
    let rho = require_positive(density.value(), "density")?;
    let mu = require_positive(viscosity.value(), "viscosity")?;
    let g = require_non_negative(gravity.value(), "gravity")?;
    Ok(rho * g / (3.0 * mu))
}

/// Huppert similarity length `L(t) = (D V^3 t)^(1/5)`.
fn huppert_scale(
    volume_per_width: Area,
    density: Density,
    viscosity: DynamicViscosity,
    gravity: Acceleration,
    time: Time,
) -> Result<f64, ThinFilmError> {
    let d = gravity_diffusion(density, viscosity, gravity)?;
    let v = require_positive(volume_per_width.value(), "volume per width")?;
    let t = require_positive(time.value(), "time")?;
    Ok((d * v * v * v * t).powf(0.2))
}

/// Exact Huppert self-similar thickness `h(x, t)` of a constant-volume
/// gravity current on a horizontal plane (no capillarity).
///
/// # Errors
///
/// Rejects non-positive density, viscosity, volume, time or `D V^3 > 0`.
///
/// Terms: PH-05-085
pub fn huppert_current_profile(
    volume_per_width: Area,
    density: Density,
    viscosity: DynamicViscosity,
    gravity: Acceleration,
    time: Time,
    position: Length,
) -> Result<Length, ThinFilmError> {
    let v = require_positive(volume_per_width.value(), "volume per width")?;
    let x = require_finite(position.value(), "position")?;
    let l = huppert_scale(volume_per_width, density, viscosity, gravity, time)?;
    let xi = x / l;
    let h = v / l * huppert_profile_factor(xi);
    Ok(Length::new(h))
}

/// Exact Huppert front position `a L(t)` at time `t`.
///
/// Terms: PH-05-085
pub fn huppert_front_position(
    volume_per_width: Area,
    density: Density,
    viscosity: DynamicViscosity,
    gravity: Acceleration,
    time: Time,
) -> Result<Length, ThinFilmError> {
    let l = huppert_scale(volume_per_width, density, viscosity, gravity, time)?;
    Ok(Length::new(huppert_similarity_constant() * l))
}

/// Conservative finite-volume solver for one-dimensional gravity spreading on
/// a horizontal plane with no flux through the domain ends.
///
/// Terms: PH-05-085
#[derive(Debug, Clone)]
pub struct GravityCurrent {
    n: usize,
    dx: f64,
    diffusion: f64,
    thickness: Vec<f64>,
    time: f64,
}

impl GravityCurrent {
    /// Creates a solver on `[0, length]` from cell-centred initial thicknesses.
    ///
    /// Requires positive density and viscosity, non-negative gravity, positive
    /// domain length, at least 3 cells, and finite non-negative thicknesses.
    ///
    /// Terms: PH-05-085
    pub fn new(
        density: Density,
        viscosity: DynamicViscosity,
        gravity: Acceleration,
        length: Length,
        initial: &[Length],
    ) -> Result<Self, ThinFilmError> {
        let diffusion = gravity_diffusion(density, viscosity, gravity)?;
        let l = require_positive(length.value(), "domain length")?;
        if initial.len() < 3 {
            return Err(ThinFilmError::InvalidInput {
                quantity: "cells",
                reason: "must be at least 3",
            });
        }
        let mut h = Vec::with_capacity(initial.len());
        for value in initial {
            h.push(require_non_negative(value.value(), "film thickness")?);
        }
        let n = h.len();
        Ok(Self {
            n,
            dx: l / n as f64,
            diffusion,
            thickness: h,
            time: 0.0,
        })
    }

    /// Current simulation time.
    ///
    /// Terms: PH-05-085
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }

    /// Cell-centred thicknesses.
    ///
    /// Terms: PH-05-085
    pub fn thickness(&self) -> Vec<Length> {
        self.thickness.iter().map(|&h| Length::new(h)).collect()
    }

    /// Total area per unit width `integral h dx` (conserved).
    ///
    /// Terms: PH-05-085
    pub fn area_per_width(&self) -> Area {
        let sum: f64 = self.thickness.iter().sum();
        Area::new(sum * self.dx)
    }

    /// Face fluxes `q_{i+1/2} = -D (h_{i+1}^4 - h_i^4) / (4 dx)` with zero
    /// flux at the two domain ends. This is the central difference of the
    /// Kirchhoff form `h^3 h_x = (h^4 / 4)_x`.
    fn fluxes(&self, h: &[f64]) -> Vec<f64> {
        let mut q = vec![0.0_f64; self.n + 1];
        for i in 1..self.n {
            let hl = h[i - 1].max(0.0);
            let hr = h[i].max(0.0);
            q[i] = -self.diffusion * 0.25 * (hr.powi(4) - hl.powi(4)) / self.dx;
        }
        q
    }

    fn rhs(&self, h: &[f64]) -> Vec<f64> {
        let q = self.fluxes(h);
        let mut out = vec![0.0_f64; self.n];
        for i in 0..self.n {
            out[i] = -(q[i + 1] - q[i]) / self.dx;
        }
        out
    }

    /// Advances by `dt` with the Heun (explicit trapezoidal RK2) method.
    ///
    /// The caller chooses `dt`; the explicit scheme requires roughly
    /// `dt <= O(dx^2 / (D h_max^3))`.
    ///
    /// Terms: PH-05-085
    pub fn step(&mut self, dt: Time) -> Result<(), ThinFilmError> {
        let dt = require_positive(dt.value(), "time step")?;
        let k1 = self.rhs(&self.thickness);
        let predicted: Vec<f64> = self
            .thickness
            .iter()
            .zip(&k1)
            .map(|(&h, &k)| h + dt * k)
            .collect();
        let k2 = self.rhs(&predicted);
        for i in 0..self.n {
            self.thickness[i] += 0.5 * dt * (k1[i] + k2[i]);
            if !self.thickness[i].is_finite() {
                return Err(ThinFilmError::InvalidInput {
                    quantity: "film thickness",
                    reason: "integration produced a non-finite value",
                });
            }
        }
        self.time += dt;
        Ok(())
    }
}
