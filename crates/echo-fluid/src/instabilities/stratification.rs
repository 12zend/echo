//! Stratification (PH-05-033) and internal gravity waves (PH-05-034).
//!
//! The Brunt–Väisälä frequency squared is `N² = −(g/ρ₀) ∂ρ/∂z` in the
//! Boussinesq approximation and `N² = (g/θ) ∂θ/∂z` for atmospheric potential
//! temperature θ (PH-05-033 §2, edition to be confirmed). In a linear,
//! non-viscous, Boussinesq fluid the dispersion relation is
//! `ω = N k_h / sqrt(k_h² + k_z²) = N sin θ`, bounded by `N`, and the group
//! velocity is perpendicular to the wavevector (PH-05-034 §2).
//!
//! Terms: PH-05-033, PH-05-034

use echo_core::math::complex::Complex64;
use echo_core::units::{Acceleration, Density, Frequency, InverseLength, Temperature, Time};

use super::{
    DensityGradient, InstabilityError, TemperatureGradient, require_finite, require_non_negative,
    require_positive,
};

/// Brunt–Väisälä frequency squared from a Boussinesq density gradient, in s^-2.
///
/// `N² = −(g/ρ₀) ∂ρ/∂z`. A positive value means a stable stratification
/// (lighter fluid above heavier fluid); a negative value means an unstable one.
///
/// Terms: PH-05-033
pub fn boussinesq_n_squared(
    g: Acceleration,
    rho0: Density,
    rho_gradient: DensityGradient,
) -> Result<f64, InstabilityError> {
    let g = require_positive(g.value(), "gravity")?;
    let rho0 = require_positive(rho0.value(), "reference density")?;
    let drho = require_finite(rho_gradient.value(), "density gradient")?;
    let n2 = -(g / rho0) * drho;
    require_finite(n2, "N²")
}

/// Brunt–Väisälä frequency squared for atmospheric potential temperature, in s^-2.
///
/// `N² = (g/θ) ∂θ/∂z`. Positive for stable stratification.
///
/// Terms: PH-05-033
pub fn potential_temperature_n_squared(
    g: Acceleration,
    theta: Temperature,
    theta_gradient: TemperatureGradient,
) -> Result<f64, InstabilityError> {
    let g = require_positive(g.value(), "gravity")?;
    let theta = require_positive(theta.value(), "potential temperature")?;
    let dtheta = require_finite(theta_gradient.value(), "potential temperature gradient")?;
    let n2 = (g / theta) * dtheta;
    require_finite(n2, "N²")
}

/// Angular frequency of a linear internal gravity wave, in s^-1.
///
/// `ω = |N| |k_h| / sqrt(k_h² + k_z²)`. `N` is the buoyancy frequency
/// (`sqrt(N²)` for a stable layer); the result is in `[0, |N|]`.
///
/// Terms: PH-05-034
pub fn internal_wave_omega(
    n: Frequency,
    k_h: InverseLength,
    k_z: InverseLength,
) -> Result<Frequency, InstabilityError> {
    let n = require_non_negative(n.value(), "buoyancy frequency N")?;
    let kh = require_finite(k_h.value(), "horizontal wavenumber")?;
    let kz = require_finite(k_z.value(), "vertical wavenumber")?;
    let k2 = kh * kh + kz * kz;
    if k2.is_nan() || k2 <= 0.0 {
        return Err(InstabilityError::InvalidInput {
            quantity: "wavevector",
            reason: "k_h and k_z cannot both be zero",
        });
    }
    Ok(Frequency::new(n * kh.abs() / k2.sqrt()))
}

/// Group velocity `(c_g,h, c_g,z)` of a linear internal gravity wave, in m s^-1.
///
/// Differentiating `ω = |N| k_h / k` gives
/// `c_g,h = |N| k_z² / k³` and `c_g,z = −|N| k_h k_z / k³`; the vector is
/// orthogonal to `k` (`c_g · k = 0`).
///
/// Terms: PH-05-034
pub fn internal_wave_group_velocity(
    n: Frequency,
    k_h: InverseLength,
    k_z: InverseLength,
) -> Result<(f64, f64), InstabilityError> {
    let n = require_non_negative(n.value(), "buoyancy frequency N")?;
    let kh = require_finite(k_h.value(), "horizontal wavenumber")?;
    let kz = require_finite(k_z.value(), "vertical wavenumber")?;
    let k2 = kh * kh + kz * kz;
    if k2.is_nan() || k2 <= 0.0 {
        return Err(InstabilityError::InvalidInput {
            quantity: "wavevector",
            reason: "k_h and k_z cannot both be zero",
        });
    }
    let k3 = k2 * k2.sqrt();
    Ok((n * kz * kz / k3, -n * kh * kz / k3))
}

/// Result of a one-mode two-dimensional integration of a linear internal wave.
///
/// Terms: PH-05-034
#[derive(Debug, Clone, PartialEq)]
pub struct InternalWaveRun {
    /// Samples `(t in s, normalized buoyancy coefficient B)` at uniform times.
    pub samples: Vec<(f64, f64)>,
    /// Buoyancy coefficient at the final time, normalized by its initial value.
    pub final_buoyancy: f64,
    /// Vorticity coefficient of the mode (``ζ = Z cos(k_h x) sin(k_z z)``) at the final time.
    pub final_vorticity: f64,
    /// Horizontal wavenumber in m^-1.
    pub k_h: f64,
    /// Vertical wavenumber in m^-1.
    pub k_z: f64,
    /// Buoyancy frequency squared in s^-2.
    pub n_squared: f64,
}

impl InternalWaveRun {
    /// Evaluate the buoyancy perturbation `b(x, z)` (dimensionless, normalized) at
    /// time `index` of the sample list, on a grid `nx` by `ny` over one horizontal
    /// wavelength `2π / k_h` and one vertical half-wavelength `π / k_z`.
    ///
    /// Terms: PH-05-034
    pub fn buoyancy_field(
        &self,
        index: usize,
        nx: usize,
        ny: usize,
    ) -> Result<Vec<f64>, InstabilityError> {
        let b = self
            .samples
            .get(index)
            .map(|s| s.1)
            .ok_or(InstabilityError::OutOfRange {
                quantity: "field index",
                range: "0..samples.len()",
            })?;
        self.field_with_buoyancy(b, nx, ny)
    }

    /// Evaluate the buoyancy field from an explicit normalized buoyancy coefficient.
    ///
    /// Terms: PH-05-034
    pub fn field_with_buoyancy(
        &self,
        b: f64,
        nx: usize,
        ny: usize,
    ) -> Result<Vec<f64>, InstabilityError> {
        if nx == 0 || ny == 0 {
            return Err(InstabilityError::InvalidInput {
                quantity: "image size",
                reason: "must be positive",
            });
        }
        let lx = std::f64::consts::TAU / self.k_h.abs();
        let lz = std::f64::consts::PI / self.k_z.abs();
        let mut out = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            let z = (j as f64 + 0.5) / ny as f64 * lz;
            let sz = (self.k_z.abs() * z).sin();
            for i in 0..nx {
                let x = (i as f64 + 0.5) / nx as f64 * lx;
                let sx = (self.k_h.abs() * x).sin();
                out.push(b * sx * sz);
            }
        }
        Ok(out)
    }
}

/// Integrate one Fourier mode of the linear Boussinesq equations for an internal wave.
///
/// The mode is `ψ = A(t) cos(k_h x) sin(k_z z)`, `b = B(t) sin(k_h x) sin(k_z z)`,
/// with `dZ/dt = k_h B`, `dB/dt = −N² k_h Z / (k_h² + k_z²)` where `Z = (k_h²+k_z²)A`
/// is the vorticity amplitude. The integration is RK4 on the uniform time grid with
/// `steps` intervals to `duration`, starting from `B(0) = 1, Z(0) = 0`. This is a
/// numerical solution of the linearized equations; the frequency it produces is
/// compared independently with the closed-form dispersion relation.
///
/// Terms: PH-05-034
pub fn simulate_internal_wave(
    n_squared: f64,
    k_h: InverseLength,
    k_z: InverseLength,
    duration: Time,
    steps: usize,
) -> Result<InternalWaveRun, InstabilityError> {
    let n_sq = require_non_negative(n_squared, "N²")?;
    let kh = require_finite(k_h.value(), "horizontal wavenumber")?;
    let kz = require_finite(k_z.value(), "vertical wavenumber")?;
    let kh = kh.abs();
    let kz = kz.abs();
    let q2 = kh * kh + kz * kz;
    if q2.is_nan() || q2 <= 0.0 {
        return Err(InstabilityError::InvalidInput {
            quantity: "wavevector",
            reason: "k_h and k_z cannot both be zero",
        });
    }
    if kh == 0.0 {
        return Err(InstabilityError::InvalidInput {
            quantity: "horizontal wavenumber",
            reason: "must be nonzero for a propagating internal wave",
        });
    }
    let duration = require_positive(duration.value(), "duration")?;
    if steps == 0 {
        return Err(InstabilityError::InvalidInput {
            quantity: "steps",
            reason: "must be positive",
        });
    }
    let dt = duration / steps as f64;
    let rhs = |s: [f64; 2]| [kh * s[1], -n_sq * kh * s[0] / q2];
    let mut state = [0.0, 1.0];
    let mut samples = Vec::with_capacity(steps + 1);
    samples.push((0.0, state[1]));
    for i in 0..steps {
        let k1 = rhs(state);
        let k2 = rhs([state[0] + 0.5 * dt * k1[0], state[1] + 0.5 * dt * k1[1]]);
        let k3 = rhs([state[0] + 0.5 * dt * k2[0], state[1] + 0.5 * dt * k2[1]]);
        let k4 = rhs([state[0] + dt * k3[0], state[1] + dt * k3[1]]);
        for c in 0..2 {
            state[c] += dt / 6.0 * (k1[c] + 2.0 * k2[c] + 2.0 * k3[c] + k4[c]);
        }
        samples.push(((i + 1) as f64 * dt, state[1]));
    }
    Ok(InternalWaveRun {
        final_buoyancy: state[1],
        final_vorticity: state[0],
        samples,
        k_h: kh,
        k_z: kz,
        n_squared: n_sq,
    })
}

/// Smallest positive angular frequency from the zero crossings of a sampled
/// oscillation `y(t)` (linear interpolation). Used by tests and labs.
///
/// Terms: PH-05-034
pub fn frequency_from_zero_crossings(samples: &[(f64, f64)]) -> Result<f64, InstabilityError> {
    let mut crossings: Vec<f64> = Vec::new();
    for w in samples.windows(2) {
        let (t0, y0) = w[0];
        let (t1, y1) = w[1];
        if y0 == 0.0 {
            crossings.push(t0);
        } else if y0.signum() != y1.signum() {
            let f = y0 / (y0 - y1);
            crossings.push(t0 + f * (t1 - t0));
        }
    }
    if crossings.len() < 2 {
        return Err(InstabilityError::NotConverged {
            procedure: "zero crossings of internal wave",
        });
    }
    // Full period is the time between every second crossing.
    let half = crossings[1] - crossings[0];
    if half.is_nan() || half <= 0.0 {
        return Err(InstabilityError::InvalidInput {
            quantity: "zero-crossing spacing",
            reason: "must be positive",
        });
    }
    Ok(std::f64::consts::PI / half)
}

/// Complex angular frequency of a damped internal wave with linear damping `gamma`
/// (s^-1): returns `gamma + i ω` with `ω = N k_h / (k_h² + k_z²)^(1/2)`.
///
/// Terms: PH-05-034
pub fn internal_wave_complex_omega(
    n: Frequency,
    k_h: InverseLength,
    k_z: InverseLength,
    gamma: Frequency,
) -> Result<Complex64, InstabilityError> {
    let omega = internal_wave_omega(n, k_h, k_z)?.value();
    let gamma = require_non_negative(gamma.value(), "damping rate")?;
    Ok(Complex64::new(gamma, omega))
}
