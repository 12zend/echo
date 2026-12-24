//! Precomputed Hankel quadrature of the similarity mixture fraction (PH-12-004).
//!
//! `Z(ξ, τ) = ∫₀^∞ J₁(q) J₀(qξ) exp(−τ q²) dq` (see [`super::mixture`]). For a fixed grid in `ξ`
//! the Bessel values are computed once; each `τ` then costs one weighted sum over the nodes.
//! The `q` range is cut at `√(40/τ_min)`, so the table is valid for `τ ≥ τ_min`: the neglected
//! tail is below `exp(−40)`.
//!
//! Terms: PH-12-004

use super::mixture::bessel_j;
use super::{DiffusionError, positive};

/// Table of `J₁(q_i) w_i` and `J₀(q_i ξ_k)` for the similarity integral.
///
/// Terms: PH-12-004
#[derive(Debug, Clone)]
pub struct SimilarityTable {
    xi: Vec<f64>,
    tau_min: f64,
    q: Vec<f64>,
    weights: Vec<f64>,
    j0: Vec<f64>,
}

impl SimilarityTable {
    /// Builds the table for `ξ ∈ [0, xi_max]` on a grid of step `xi_step`, valid for
    /// `τ ≥ tau_min`, with Simpson's rule in `q` of step about `dq`.
    ///
    /// Terms: PH-12-004
    pub fn new(xi_max: f64, xi_step: f64, tau_min: f64, dq: f64) -> Result<Self, DiffusionError> {
        let xi_max = positive("xi_max", xi_max)?;
        let xi_step = positive("xi_step", xi_step)?;
        let tau_min = positive("tau_min", tau_min)?;
        let dq = positive("dq", dq)?;
        let n_xi = (xi_max / xi_step).round() as usize;
        let xi: Vec<f64> = (0..=n_xi).map(|k| k as f64 * xi_step).collect();
        let q_max = (40.0 / tau_min).sqrt();
        let mut n = ((q_max / dq).ceil() as usize).max(2);
        if n % 2 == 1 {
            n += 1;
        }
        let h = q_max / n as f64;
        let mut q = Vec::with_capacity(n + 1);
        let mut weights = Vec::with_capacity(n + 1);
        let mut j0 = Vec::with_capacity((n + 1) * xi.len());
        for i in 0..=n {
            let qi = i as f64 * h;
            let w = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            q.push(qi);
            weights.push(w * h / 3.0 * bessel_j(1, qi));
            for &xk in &xi {
                j0.push(bessel_j(0, qi * xk));
            }
        }
        Ok(Self {
            xi,
            tau_min,
            q,
            weights,
            j0,
        })
    }

    /// Grid values of `ξ`.
    ///
    /// Terms: PH-12-004
    pub fn xi(&self) -> &[f64] {
        &self.xi
    }

    /// `Z(ξ_k, τ)` on the grid, for `τ ≥ τ_min`.
    ///
    /// Terms: PH-12-004
    pub fn row(&self, tau: f64) -> Result<Vec<f64>, DiffusionError> {
        let tau = positive("tau", tau)?;
        if tau < self.tau_min {
            return Err(DiffusionError::OutOfRange {
                quantity: "tau",
                value: tau,
            });
        }
        let nk = self.xi.len();
        let mut z = vec![0.0; nk];
        for (i, (&qi, &wi)) in self.q.iter().zip(&self.weights).enumerate() {
            let c = wi * (-tau * qi * qi).exp();
            let base = i * nk;
            for (zk, &jk) in z.iter_mut().zip(&self.j0[base..base + nk]) {
                *zk += c * jk;
            }
        }
        Ok(z)
    }

    /// Linear interpolation of a row at `ξ`; zero beyond the last grid point.
    ///
    /// Terms: PH-12-004
    pub fn interpolate(&self, row: &[f64], xi: f64) -> f64 {
        let step = if self.xi.len() > 1 { self.xi[1] } else { 1.0 };
        let last = *self.xi.last().unwrap_or(&0.0);
        if xi.is_nan() || xi < 0.0 || xi >= last {
            return 0.0;
        }
        let s = xi / step;
        let k = (s.floor() as usize).min(row.len() - 2);
        let f = s - k as f64;
        row[k] * (1.0 - f) + row[k + 1] * f
    }
}
