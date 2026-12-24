//! Rayleigh–Bénard convection (PH-05-058).
//!
//! Linear stability of a horizontal fluid layer heated from below is written in
//! the nondimensional Boussinesq variables (length d, time d²/κ, velocity κ/d,
//! temperature ΔT). For a Fourier mode `exp(σt + i k x) sin(m z)` with
//! `q² = k² + m²` and Prandtl number `Pr = ν/κ`, the growth rate solves
//!
//! `(σ + q²)(σ + Pr q²) = Ra Pr k² / q²`,
//!
//! with `Ra = g α ΔT d³ / (ν κ)`. The free-boundary critical value is
//! `Ra_c = 27π⁴/4 ≈ 657.51` at `(k, m) = (π/√2, π)` (PH-05-058 §2, Chandrasekhar
//! 1961, edition to be confirmed). The time integration below solves the
//! linearized mode equations directly and measures the growth rate numerically.
//!
//! Terms: PH-05-058

use echo_core::math::complex::Complex64;
use echo_core::units::{Acceleration, InverseLength, Length, Temperature, Time};

use super::{InstabilityError, KinematicViscosity, ThermalExpansion, cscale, require_positive};

/// Rayleigh number `Ra = g α ΔT d³ / (ν κ)` (dimensionless).
///
/// Terms: PH-05-058
#[allow(clippy::too_many_arguments)]
pub fn rayleigh_number(
    g: Acceleration,
    alpha: ThermalExpansion,
    delta_t: Temperature,
    depth: Length,
    nu: KinematicViscosity,
    kappa: KinematicViscosity,
) -> Result<f64, InstabilityError> {
    let g = require_positive(g.value(), "gravity")?;
    let alpha = require_positive(alpha.value(), "thermal expansion coefficient")?;
    let delta_t = require_positive(delta_t.value(), "temperature difference")?;
    let d = require_positive(depth.value(), "layer depth")?;
    let nu = require_positive(nu.value(), "kinematic viscosity")?;
    let kappa = require_positive(kappa.value(), "thermal diffusivity")?;
    Ok(g * alpha * delta_t * d * d * d / (nu * kappa))
}

/// Critical Rayleigh number for a free-free layer at wavenumbers `k` and `m`.
///
/// `Ra_c(k, m) = (k² + m²)³ / k²`. The minimum over k for `m = π` is
/// `27π⁴/4 ≈ 657.51` at `k = π/√2`.
///
/// Terms: PH-05-058
pub fn critical_rayleigh(k: InverseLength, m: InverseLength) -> Result<f64, InstabilityError> {
    let k = require_positive(k.value(), "horizontal wavenumber")?;
    let m = require_positive(m.value(), "vertical wavenumber")?;
    let q2 = k * k + m * m;
    Ok(q2 * q2 * q2 / (k * k))
}

/// Linear growth rate `σ` in nondimensional time units `d²/κ` for wave numbers
/// `k`, `m` and Rayleigh and Prandtl numbers `ra`, `pr`.
///
/// Solves the quadratic `(σ + q²)(σ + Pr q²) = Ra Pr k² / q²` and returns the
/// root with the largest real part (negative for a decaying mode).
///
/// Terms: PH-05-058
pub fn rb_growth_rate(
    ra: f64,
    pr: f64,
    k: InverseLength,
    m: InverseLength,
) -> Result<f64, InstabilityError> {
    if !ra.is_finite() {
        return Err(InstabilityError::InvalidInput {
            quantity: "Rayleigh number",
            reason: "must be finite",
        });
    }
    let pr = require_positive(pr, "Prandtl number")?;
    let k = require_positive(k.value(), "horizontal wavenumber")?;
    let m = require_positive(m.value(), "vertical wavenumber")?;
    let q2 = k * k + m * m;
    let disc = (1.0 - pr).powi(2) * q2 * q2 + 4.0 * ra * pr * k * k / q2;
    if disc < 0.0 {
        // Overdamped/oscillatory regime (ra < 0): both roots have the same real part.
        return Ok(-0.5 * (1.0 + pr) * q2);
    }
    let sigma = 0.5 * (-(1.0 + pr) * q2 + disc.sqrt());
    Ok(sigma)
}

/// Result of a time integration of one linear Rayleigh–Bénard mode.
///
/// Terms: PH-05-058
#[derive(Debug, Clone, PartialEq)]
pub struct RayleighBenardRun {
    /// `(t, ln|A|)` samples at uniform nondimensional times, where `A` is the
    /// streamfunction amplitude of the mode.
    pub log_amplitude: Vec<(f64, f64)>,
    /// Streamfunction complex amplitude at the final time.
    pub final_psi: Complex64,
    /// Temperature complex amplitude at the final time.
    pub final_theta: Complex64,
    /// Horizontal wavenumber in m^-1 (nondimensional with d = 1).
    pub k: f64,
    /// Vertical wavenumber in m^-1 (nondimensional with d = 1).
    pub m: f64,
}

impl RayleighBenardRun {
    /// Evaluate the temperature perturbation `θ(x, z)` (normalized units) on an
    /// `nx` by `ny` grid over one horizontal wavelength `2π/k` and the half layer
    /// `0..π/m`.
    ///
    /// Terms: PH-05-058
    pub fn temperature_field(&self, nx: usize, ny: usize) -> Result<Vec<f64>, InstabilityError> {
        if nx == 0 || ny == 0 {
            return Err(InstabilityError::InvalidInput {
                quantity: "image size",
                reason: "must be positive",
            });
        }
        let lx = std::f64::consts::TAU / self.k;
        let lz = std::f64::consts::PI / self.m;
        let b = self.final_theta;
        let mut out = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            let z = (j as f64 + 0.5) / ny as f64 * lz;
            let sz = (self.m * z).sin();
            for i in 0..nx {
                let x = (i as f64 + 0.5) / nx as f64 * lx;
                let (sx, cx) = ((self.k * x).sin(), (self.k * x).cos());
                out.push((b.re * cx - b.im * sx) * sz);
            }
        }
        Ok(out)
    }

    /// Evaluate the vertical velocity perturbation `w(x, z)` from the final
    /// streamfunction amplitude.
    ///
    /// Terms: PH-05-058
    pub fn vertical_velocity_field(
        &self,
        nx: usize,
        ny: usize,
    ) -> Result<Vec<f64>, InstabilityError> {
        if nx == 0 || ny == 0 {
            return Err(InstabilityError::InvalidInput {
                quantity: "image size",
                reason: "must be positive",
            });
        }
        let lx = std::f64::consts::TAU / self.k;
        let lz = std::f64::consts::PI / self.m;
        let a = self.final_psi;
        let mut out = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            let z = (j as f64 + 0.5) / ny as f64 * lz;
            let sz = (self.m * z).sin();
            for i in 0..nx {
                let x = (i as f64 + 0.5) / nx as f64 * lx;
                let (sx, cx) = ((self.k * x).sin(), (self.k * x).cos());
                // w = -∂ψ/∂x = Re[-i k A e^{ikx}] sin(mz).
                out.push(self.k * (a.re * sx + a.im * cx) * sz);
            }
        }
        Ok(out)
    }
}

/// Integrate one linear Rayleigh–Bénard mode from an initial streamfunction
/// amplitude `A = 1` (in units of 10^-3 of the scale) by RK4.
///
/// `ra` and `pr` are dimensionless; `k` and `m` are wave numbers in nondimensional
/// units (d = 1). The mode equations are
/// `dA/dt = −Pr q² A + i Ra Pr k B / q²`, `dB/dt = −q² B − i k A`.
///
/// Terms: PH-05-058
pub fn simulate_rayleigh_benard(
    ra: f64,
    pr: f64,
    k: InverseLength,
    m: InverseLength,
    duration: Time,
    steps: usize,
) -> Result<RayleighBenardRun, InstabilityError> {
    if !ra.is_finite() {
        return Err(InstabilityError::InvalidInput {
            quantity: "Rayleigh number",
            reason: "must be finite",
        });
    }
    let pr = require_positive(pr, "Prandtl number")?;
    let k = require_positive(k.value(), "horizontal wavenumber")?;
    let m = require_positive(m.value(), "vertical wavenumber")?;
    let duration = require_positive(duration.value(), "duration")?;
    if steps == 0 {
        return Err(InstabilityError::InvalidInput {
            quantity: "steps",
            reason: "must be positive",
        });
    }
    let q2 = k * k + m * m;
    let dt = duration / steps as f64;
    let damping_a = -pr * q2;
    let coupling_a = Complex64::new(0.0, ra * pr * k / q2);
    let damping_b = -q2;
    let coupling_b = Complex64::new(0.0, -k);
    let rhs = |a: Complex64, b: Complex64| {
        (
            cscale(a, damping_a) + b * coupling_a,
            cscale(b, damping_b) + a * coupling_b,
        )
    };
    let mut a = Complex64::new(1.0e-3, 0.0);
    let mut b = Complex64::ZERO;
    let mut log_scale = 0.0_f64;
    let mut log_amplitude = Vec::with_capacity(steps + 1);
    log_amplitude.push((0.0, a.abs().ln()));
    for i in 0..steps {
        let (ka1, kb1) = rhs(a, b);
        let (ka2, kb2) = rhs(a + cscale(ka1, 0.5 * dt), b + cscale(kb1, 0.5 * dt));
        let (ka3, kb3) = rhs(a + cscale(ka2, 0.5 * dt), b + cscale(kb2, 0.5 * dt));
        let (ka4, kb4) = rhs(a + cscale(ka3, dt), b + cscale(kb3, dt));
        a = a + cscale(ka1 + cscale(ka2, 2.0) + cscale(ka3, 2.0) + ka4, dt / 6.0);
        b = b + cscale(kb1 + cscale(kb2, 2.0) + cscale(kb3, 2.0) + kb4, dt / 6.0);
        // The linear system is homogeneous; rescale to keep amplitudes well
        // inside the f64 range and carry the scale in the logarithm.
        let mag = a.abs();
        if mag > 0.0 && (mag > 1.0e6 || mag < 1.0e-6) {
            let l = mag.ln();
            a = a / Complex64::new(mag, 0.0);
            b = b / Complex64::new(mag, 0.0);
            log_scale += l;
        }
        log_amplitude.push(((i + 1) as f64 * dt, log_scale + a.abs().ln()));
    }
    Ok(RayleighBenardRun {
        log_amplitude,
        final_psi: a,
        final_theta: b,
        k,
        m,
    })
}
