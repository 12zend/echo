//! Large-deflection thin rod: the planar elastica and Euler post-buckling.
//!
//! For a pinned–pinned inextensible elastica under axial compressive load `P`,
//! let `k = sin(θ₀/2) ∈ [0, 1)` where `θ₀` is the end slope. With complete
//! elliptic integrals `K(k)` and `E(k)`:
//!
//! ```text
//! P       = 4 K(k)² E I / L²
//! y_mid   = k L / K(k)
//! Δ       = 2 L (1 − E(k)/K(k))          (end shortening)
//! P/P_cr  = (2 K(k) / π)²,   P_cr = π² E I / L²
//! ```
//!
//! As `k → 0`, `P → P_cr` and `y_mid → 0`. The parametric shape uses
//! `θ(φ) = −2 asin(k sin φ)` with `ds = dφ / (ω sqrt(1 − k² sin²φ))`,
//! `ω² = P/EI`, and `y(φ) = (2k/ω) cos φ`.
//!
//! Terms: PH-04-013, PH-04-012

use core::f64::consts::{FRAC_PI_2, PI};

use echo_core::units::{Force, Length};

use super::material::ElasticError;
use super::units::FlexuralRigidity;

/// Complete elliptic integral of the first kind `K(k)` (modulus `k`).
///
/// Uses the arithmetic–geometric mean: `a₀ = 1`, `b₀ = √(1−k²)`,
/// `K = π / (2 AGM(a₀, b₀))`. Defined for `0 ≤ k < 1`.
///
/// Terms: PH-04-013
pub fn complete_elliptic_k(modulus: f64) -> Result<f64, ElasticError> {
    if !modulus.is_finite() || modulus < 0.0 || modulus >= 1.0 {
        return Err(ElasticError::InvalidInput(format!(
            "elliptic modulus must lie in [0, 1), got {modulus}"
        )));
    }
    let m2 = modulus * modulus;
    let mut a = 1.0f64;
    let mut b = (1.0 - m2).sqrt();
    for _ in 0..80 {
        let an = 0.5 * (a + b);
        let bn = (a * b).sqrt();
        a = an;
        b = bn;
        if (a - b).abs() <= 1e-16 * a {
            break;
        }
    }
    Ok(FRAC_PI_2 / a)
}

/// Complete elliptic integral of the second kind `E(k)` (modulus `k`).
///
/// Uses `E = K (1 − ½ Σ_{n≥0} 2^{n−1} c_n²)` with the AGM sequence
/// `c₀ = k`, `c_{n} = (a_{n−1} − b_{n−1})/2`.
///
/// Terms: PH-04-013
pub fn complete_elliptic_e(modulus: f64) -> Result<f64, ElasticError> {
    if !modulus.is_finite() || modulus < 0.0 || modulus >= 1.0 {
        return Err(ElasticError::InvalidInput(format!(
            "elliptic modulus must lie in [0, 1), got {modulus}"
        )));
    }
    let m2 = modulus * modulus;
    let mut a = 1.0f64;
    let mut b = (1.0 - m2).sqrt();
    let mut sum = 0.5 * m2;
    let mut power = 1.0f64;
    for _ in 0..80 {
        let c = 0.5 * (a - b);
        sum += power * c * c;
        let an = 0.5 * (a + b);
        let bn = (a * b).sqrt();
        a = an;
        b = bn;
        power *= 2.0;
        if c.abs() <= 1e-15 * a {
            break;
        }
    }
    let k_val = FRAC_PI_2 / a;
    Ok(k_val * (1.0 - sum))
}

/// Post-buckling solution of a pinned–pinned elastica.
///
/// Terms: PH-04-012, PH-04-013
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElasticaState {
    /// Elliptic modulus `k = sin(θ₀/2)` in `[0, 1)`.
    pub parameter: f64,
    /// Bending stiffness `E I` (N m²).
    pub bending: FlexuralRigidity,
    /// Arc length `L` of the rod (m).
    pub length: Length,
    /// Axial compressive load `P` (N).
    pub load: Force,
    /// Midspan lateral deflection `y_mid` (m).
    pub midspan_deflection: Length,
    /// End shortening `Δ = L − x_chord` (m).
    pub end_shortening: Length,
}

/// Pinned–pinned elastica state for a given elliptic modulus `k`.
///
/// Terms: PH-04-013
pub fn pinned_elastica_from_k(
    parameter: f64,
    bending: FlexuralRigidity,
    length: Length,
) -> Result<ElasticaState, ElasticError> {
    if !parameter.is_finite() || parameter < 0.0 || parameter >= 1.0 {
        return Err(ElasticError::InvalidInput(format!(
            "elastica modulus must lie in [0, 1), got {parameter}"
        )));
    }
    let ei = bending.value();
    let l = length.value();
    if !ei.is_finite() || ei <= 0.0 {
        return Err(ElasticError::InvalidMaterial(
            "flexural rigidity must be positive and finite".into(),
        ));
    }
    if !l.is_finite() || l <= 0.0 {
        return Err(ElasticError::InvalidInput(
            "rod length must be positive and finite".into(),
        ));
    }
    let kk = complete_elliptic_k(parameter)?;
    let ee = complete_elliptic_e(parameter)?;
    let load = 4.0 * kk * kk * ei / (l * l);
    let midspan = parameter * l / kk;
    let shortening = 2.0 * l * (1.0 - ee / kk);
    Ok(ElasticaState {
        parameter,
        bending,
        length,
        load: Force::new(load),
        midspan_deflection: Length::new(midspan),
        end_shortening: Length::new(shortening),
    })
}

/// Pinned–pinned elastica state for a specified compressive load `P ≥ P_cr`.
///
/// Solves `P/P_cr = (2 K(k)/π)²` by bisection.
///
/// Terms: PH-04-013
pub fn pinned_elastica_from_load(
    load: Force,
    bending: FlexuralRigidity,
    length: Length,
) -> Result<ElasticaState, ElasticError> {
    let ei = bending.value();
    let l = length.value();
    let p = load.value();
    if !ei.is_finite() || ei <= 0.0 || !l.is_finite() || l <= 0.0 {
        return Err(ElasticError::InvalidInput(
            "bending stiffness and length must be positive and finite".into(),
        ));
    }
    if !p.is_finite() || p < 0.0 {
        return Err(ElasticError::InvalidInput(
            "compressive load must be non-negative and finite".into(),
        ));
    }
    let p_cr = PI * PI * ei / (l * l);
    if p < p_cr * (1.0 - 1e-14) {
        return Err(ElasticError::InvalidInput(format!(
            "load {p} is below the Euler critical load {p_cr}"
        )));
    }
    if (p - p_cr).abs() <= 1e-14 * p_cr {
        return pinned_elastica_from_k(0.0, bending, length);
    }
    let predicted = |k: f64| -> Result<f64, ElasticError> {
        let kk = complete_elliptic_k(k)?;
        Ok(4.0 * kk * kk * ei / (l * l))
    };
    let mut lo = 0.0f64;
    let mut hi = 0.5f64;
    while predicted(hi)? < p {
        hi = 1.0 - 0.5 * (1.0 - hi);
        if hi >= 1.0 - 1e-15 {
            return Err(ElasticError::InvalidInput(
                "load exceeds the elliptic-integral range".into(),
            ));
        }
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if predicted(mid)? < p {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-14 * hi.max(1.0) {
            break;
        }
    }
    pinned_elastica_from_k(0.5 * (lo + hi), bending, length)
}

/// Pinned–pinned elastica state for a specified end shortening `Δ`.
///
/// Solves `Δ = 2 L (1 − E(k)/K(k))` by bisection.
///
/// Terms: PH-04-013
pub fn pinned_elastica_from_shortening(
    shortening: Length,
    bending: FlexuralRigidity,
    length: Length,
) -> Result<ElasticaState, ElasticError> {
    let ei = bending.value();
    let l = length.value();
    let delta = shortening.value();
    if !ei.is_finite() || ei <= 0.0 || !l.is_finite() || l <= 0.0 {
        return Err(ElasticError::InvalidInput(
            "bending stiffness and length must be positive and finite".into(),
        ));
    }
    if !delta.is_finite() || delta < 0.0 || delta >= 2.0 * l {
        return Err(ElasticError::InvalidInput(format!(
            "end shortening must lie in [0, 2L), got {delta}"
        )));
    }
    if delta == 0.0 {
        return pinned_elastica_from_k(0.0, bending, length);
    }
    let target = |k: f64| -> Result<f64, ElasticError> {
        let kk = complete_elliptic_k(k)?;
        let ee = complete_elliptic_e(k)?;
        Ok(2.0 * l * (1.0 - ee / kk))
    };
    let mut lo = 0.0f64;
    let mut hi = 0.5f64;
    while target(hi)? < delta {
        hi = 1.0 - 0.5 * (1.0 - hi);
        if hi >= 1.0 - 1e-15 {
            return Err(ElasticError::InvalidInput(
                "shortening exceeds the elliptic-integral range".into(),
            ));
        }
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if target(mid)? < delta {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-14 * hi.max(1.0) {
            break;
        }
    }
    pinned_elastica_from_k(0.5 * (lo + hi), bending, length)
}

/// Samples the deflected shape `(x, y)` of a pinned–pinned elastica from the
/// left end `(0, 0)` to the right end.
///
/// `samples` points are returned evenly spaced in the elliptic angle `φ`;
/// `samples` must be at least 2. The chord length is `L − Δ`, so the right end
/// has `x = L − Δ`, `y = 0` and the midspan point has `y = y_mid`.
///
/// Terms: PH-04-013
pub fn elastica_shape(
    state: &ElasticaState,
    samples: usize,
) -> Result<Vec<(Length, Length)>, ElasticError> {
    if samples < 2 {
        return Err(ElasticError::InvalidInput(
            "elastica shape needs at least two samples".into(),
        ));
    }
    let k = state.parameter;
    let kk = complete_elliptic_k(k)?;
    let l = state.length.value();
    let inv_omega = l / (2.0 * kk);
    let ky2 = k * k;
    let integrand = |phi: f64| -> f64 {
        let s = phi.sin();
        let denom = (1.0 - ky2 * s * s).sqrt();
        (1.0 - 2.0 * k * k * s * s) / denom
    };
    let segments = samples - 1;
    let dphi = PI / segments as f64;
    let mut points = Vec::with_capacity(samples);
    let mut x = 0.0f64;
    for i in 0..samples {
        let phi = -FRAC_PI_2 + dphi * i as f64;
        let y = 2.0 * k * inv_omega * phi.cos();
        points.push((Length::new(x), Length::new(y)));
        if i < segments {
            let a = phi;
            let b = phi + dphi;
            const SUBSTEPS: usize = 256;
            let h = (b - a) / SUBSTEPS as f64;
            let mut sum = integrand(a) + integrand(b);
            for j in 1..SUBSTEPS {
                let t = a + h * j as f64;
                sum += if j % 2 == 1 { 4.0 } else { 2.0 } * integrand(t);
            }
            x += inv_omega * sum * h / 3.0;
        }
    }
    Ok(points)
}
