//! Ductile fracture and shear-band localisation.
//!
//! - Gurson–Tvergaard–Needleman (GTN) yield function and void growth
//!   (`PH-04-009`).
//! - Cockcroft–Latham damage integral.
//! - Rice's acoustic-tensor localisation condition for an associated J2
//!   material in plane strain with isotropic hardening/softening (`PH-04-031`).
//!
//! References (book bibliographies not opened for this implementation):
//! Gurson (1977), Tvergaard (1981), Rice (1976); see the term cards.
//! Card values marked `要確認` in the cards stay caller-supplied inputs here.
//!
//! Terms: PH-04-009 PH-04-031

use echo_core::units::{Dimensionless, Pressure, Time};

use super::{FractureError, Result};

/// GTN porous-plasticity yield function:
///
/// `Φ = (σ_eq / σ_Y)² + 2 q₁ f cosh(3 q₂ σ_m / (2 σ_Y)) − 1 − (q₁ f)²`.
///
/// `f = 0` reduces Φ to the von Mises function `(σ_eq/σ_Y)² − 1`.
///
/// Terms: PH-04-009
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GtnModel {
    /// Yield stress of the matrix `σ_Y` (Pa).
    pub yield_stress: Pressure,
    /// Tvergaard parameter `q₁` (dimensionless, 1.5 in the card, unverified).
    pub q1: Dimensionless,
    /// Tvergaard parameter `q₂` (dimensionless, 1.0 in the card, unverified).
    pub q2: Dimensionless,
}

impl GtnModel {
    /// Creates a GTN model, checking that `σ_Y > 0` and `q₁, q₂ > 0`.
    ///
    /// Terms: PH-04-009
    pub fn new(yield_stress: Pressure, q1: Dimensionless, q2: Dimensionless) -> Result<Self> {
        if yield_stress.value() <= 0.0 {
            return Err(FractureError::InvalidParameter(
                "matrix yield stress must be positive",
            ));
        }
        if q1.value() <= 0.0 || q2.value() <= 0.0 {
            return Err(FractureError::InvalidParameter(
                "GTN parameters q1 and q2 must be positive",
            ));
        }
        Ok(Self {
            yield_stress,
            q1,
            q2,
        })
    }

    /// Evaluates the GTN yield function for equivalent stress `σ_eq`, mean
    /// (hydrostatic) stress `σ_m` (tension positive) and void volume fraction `f`.
    ///
    /// Terms: PH-04-009
    pub fn yield_function(
        &self,
        equivalent_stress: Pressure,
        mean_stress: Pressure,
        porosity: Dimensionless,
    ) -> Result<Dimensionless> {
        let f = porosity.value();
        if !(0.0..1.0).contains(&f) {
            return Err(FractureError::OutOfRange("porosity must lie in [0, 1)"));
        }
        let sy = self.yield_stress.value();
        let seq = equivalent_stress.value() / sy;
        let sm = mean_stress.value() / sy;
        let q1 = self.q1.value();
        let q2 = self.q2.value();
        let phi = seq * seq + 2.0 * q1 * f * (1.5 * q2 * sm).cosh() - 1.0 - (q1 * f) * (q1 * f);
        Ok(Dimensionless::new(phi))
    }
}

/// Cockcroft–Latham damage integral `C = ∫₀^{ε_end} σ₁(ε) dε` by Simpson's rule.
///
/// `max_principal_stress` takes the equivalent plastic strain (dimensionless) and
/// returns the maximum principal stress (Pa). The result has the unit of pressure
/// (J/m³ = Pa) and is compared with the material constant `C_CL`.
///
/// Terms: PH-04-009
pub fn cockcroft_latham_integral(
    max_principal_stress: impl Fn(Dimensionless) -> Pressure,
    strain_end: Dimensionless,
    steps: usize,
) -> Result<Pressure> {
    let e = strain_end.value();
    if e <= 0.0 || !e.is_finite() {
        return Err(FractureError::InvalidParameter(
            "strain_end must be positive",
        ));
    }
    if steps < 2 || steps % 2 != 0 {
        return Err(FractureError::InvalidParameter(
            "Simpson's rule needs an even number of steps >= 2",
        ));
    }
    let h = e / steps as f64;
    let eval = |k: usize| max_principal_stress(Dimensionless::new(k as f64 * h)).value();
    let mut sum = eval(0) + eval(steps);
    for k in 1..steps {
        sum += if k % 2 == 1 { 4.0 } else { 2.0 } * eval(k);
    }
    let integral = sum * h / 3.0;
    if !integral.is_finite() {
        return Err(FractureError::InvalidParameter(
            "Cockcroft-Latham integral is not finite",
        ));
    }
    Ok(Pressure::new(integral))
}

/// Evolves the void volume fraction `f` under the GTN growth law
/// `df/dt = (1 − f) tr(ε̇_p)` (nucleation term omitted) with classical RK4.
///
/// `dilation_rate(t)` returns `tr(ε̇_p)` in s⁻¹ for time `t` (seconds).
///
/// Terms: PH-04-009
pub fn evolve_porosity(
    initial: Dimensionless,
    dilation_rate: impl Fn(Time) -> Dimensionless,
    duration: Time,
    steps: usize,
) -> Result<Dimensionless> {
    let mut f = initial.value();
    if !(0.0..1.0).contains(&f) {
        return Err(FractureError::InvalidParameter(
            "initial porosity must lie in [0, 1)",
        ));
    }
    let t_end = duration.value();
    if t_end < 0.0 || steps == 0 {
        return Err(FractureError::InvalidParameter(
            "duration must be non-negative and steps positive",
        ));
    }
    if t_end == 0.0 {
        return Ok(Dimensionless::new(f));
    }
    let dt = t_end / steps as f64;
    let rate = |t: f64, x: f64| -> f64 {
        if !(0.0..1.0).contains(&x) {
            return f64::NAN;
        }
        (1.0 - x) * dilation_rate(Time::new(t)).value()
    };
    for step in 0..steps {
        let t = step as f64 * dt;
        let k1 = rate(t, f);
        let k2 = rate(t + 0.5 * dt, f + 0.5 * dt * k1);
        let k3 = rate(t + 0.5 * dt, f + 0.5 * dt * k2);
        let k4 = rate(t + dt, f + dt * k3);
        f += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if !f.is_finite() {
            return Err(FractureError::OutOfRange(
                "porosity left the physical range during integration",
            ));
        }
        if f >= 1.0 {
            return Err(FractureError::OutOfRange(
                "porosity reached 1 during integration",
            ));
        }
    }
    if f < 0.0 {
        return Err(FractureError::OutOfRange(
            "porosity became negative during integration",
        ));
    }
    Ok(Dimensionless::new(f))
}

/// Result of the Rice acoustic-tensor localisation test.
///
/// Terms: PH-04-031
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Localization {
    /// Minimum over band normals `n` of `det(n_i Cᵉᵖ_ijkl n_l) / E²`
    /// (dimensionless; negative means loss of ellipticity).
    pub normalized_min_determinant: f64,
    /// Band normal angle `θ` (rad) where the determinant is minimum, in `[0, π)`.
    pub angle_rad: f64,
}

/// Maximum of the absolute value of `a` and `b` scaled to avoid overflow in the
/// 4th-order tangent tensor. Used only internally.
fn tiny() -> f64 {
    1.0e-30
}

/// Checks the acoustic tensor of an associated J2 tangent in plane strain for
/// a pure-shear stress state `s = diag(τ, −τ, 0)`.
///
/// `hardening` is the plastic modulus `H = dσ_Y/dε̄_p` (Pa; negative for
/// softening). The tangent is
/// `Cᵉᵖ = Cᵉ − (2μ m) ⊗ (2μ m) / (H + 3μ)` with `m = (3/2) s / σ_eq`.
///
/// Returns the minimum over normal angles of the determinant of the 2×2
/// in-plane acoustic tensor `A_ik = n_j Cᵉᵖ_ijkl n_l` (normalised by `E²`).
///
/// Terms: PH-04-031
pub fn plane_strain_pure_shear_localization(
    youngs: Pressure,
    poisson: Dimensionless,
    shear_stress: Pressure,
    hardening: Pressure,
) -> Result<Localization> {
    let e = youngs.value();
    let nu = poisson.value();
    if e <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "Young's modulus must be positive",
        ));
    }
    if !(-1.0 < nu && nu < 0.5) {
        return Err(FractureError::OutOfRange(
            "Poisson's ratio must lie in (-1, 0.5)",
        ));
    }
    let tau = shear_stress.value();
    if tau.abs() <= tiny() {
        return Err(FractureError::InvalidParameter(
            "shear stress must be non-zero",
        ));
    }
    let h = hardening.value();
    let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = e / (2.0 * (1.0 + nu));
    let denom = h + 3.0 * mu;
    if denom.abs() <= 1.0e-9 * mu {
        return Err(FractureError::OutOfRange(
            "hardening modulus is at the tangent singularity H = -3 mu",
        ));
    }
    // m = (3/2) s / sigma_eq for pure shear s = diag(tau, -tau, 0):
    // sigma_eq = sqrt(3) |tau|, so m = diag(sqrt(3)/2, -sqrt(3)/2, 0) * sign(tau).
    let sgn = if tau >= 0.0 { 1.0 } else { -1.0 };
    let m = [0.5 * 3.0_f64.sqrt() * sgn, -0.5 * 3.0_f64.sqrt() * sgn, 0.0];
    // Cᵉᵖ_ijkl = Cᵉ_ijkl - (2mu m_ij)(2mu m_kl)/(H+3mu).
    let c_ep = |i: usize, j: usize, k: usize, l: usize| -> f64 {
        let delta = |a: usize, b: usize| if a == b { 1.0 } else { 0.0 };
        let c_e = lam * delta(i, j) * delta(k, l)
            + mu * (delta(i, k) * delta(j, l) + delta(i, l) * delta(j, k));
        let m_ij = delta(i, j) * m[i];
        let m_kl = delta(k, l) * m[k];
        c_e - (2.0 * mu * m_ij) * (2.0 * mu * m_kl) / denom
    };
    let samples = 360usize;
    let mut best = f64::INFINITY;
    let mut best_angle = 0.0;
    for s in 0..=samples {
        let angle = std::f64::consts::PI * s as f64 / samples as f64;
        let (sn, cs) = angle.sin_cos();
        let n = [cs, sn];
        let mut a = [[0.0_f64; 2]; 2];
        for (i, row) in a.iter_mut().enumerate() {
            for (k, cell) in row.iter_mut().enumerate() {
                let mut sum = 0.0;
                for j in 0..2 {
                    for l in 0..2 {
                        sum += n[j] * c_ep(i, j, k, l) * n[l];
                    }
                }
                *cell = sum;
            }
        }
        let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        if det < best {
            best = det;
            best_angle = angle;
        }
    }
    Ok(Localization {
        normalized_min_determinant: best / (e * e),
        angle_rad: best_angle,
    })
}
