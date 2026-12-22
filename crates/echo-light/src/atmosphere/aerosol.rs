//! Aerosol (haze) scattering phase matrix of the spherical atmosphere (T-0083).
//!
//! The aerosol phase matrix is a table over the scattering cosine `μ = cos Θ`, with the four
//! elements that a spherical particle leaves nonzero: `P11`, `P12`, `P33`, `P34`. For spheres
//! `P22 = P11` and `P44 = P33`. In ADR-0005 indexing (row, column from 0):
//!
//! ```text
//! [ P11  P12   0    0  ]
//! [ P12  P11   0    0  ]
//! [  0    0   P33 −P34 ]
//! [  0    0   P34  P33 ]
//! ```
//!
//! `P34` is the `[3][2]` entry, so `S3′ = P34 S2 + P33 S3`. This is the form that
//! [`echo_optmat::mie::mueller_matrix`] returns (`[3][2] = Im(S2 S1*)`).
//!
//! Normalization: `∫ P11 dΩ / 4π = 1`, that is `∫_{−1}^{1} P11 dμ = 2`. The table is rescaled at
//! construction so that this holds exactly for its piecewise-linear interpolant. The sampling
//! density of `μ` is `P11(μ)/2`, and the path weight `P/P11` is then unbiased for the same
//! interpolant.
//!
//! Terms: PH-08-014, PH-09-023

use echo_optmat::molecular::phase::Matrix4;

/// Errors when an aerosol phase table is rejected.
///
/// Terms: PH-08-014
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AerosolError {
    /// Fewer than two angular nodes, or the arrays differ in length.
    BadLength,
    /// The nodes are not strictly ascending, or they do not start at `μ = −1` and end at `μ = 1`.
    BadNodes,
    /// A value is negative or not finite, or the integral of `P11` is zero.
    BadValue,
}

/// Aerosol phase matrix tabulated over `μ = cos Θ`, piecewise linear in `μ`.
///
/// Terms: PH-08-014, PH-09-023
#[derive(Debug, Clone, PartialEq)]
pub struct AerosolPhase {
    mu: Vec<f64>,
    p11: Vec<f64>,
    p12: Vec<f64>,
    p33: Vec<f64>,
    p34: Vec<f64>,
    /// `cumulative[i] = ∫_{−1}^{μ_i} P11/2 dμ`, with the last entry 1.
    cumulative: Vec<f64>,
}

impl AerosolPhase {
    /// Builds the table from the nodes `mu` (ascending, from −1 to 1) and the four elements.
    ///
    /// The elements are rescaled together so that `∫ P11 dμ = 2` for the interpolant. A Mie
    /// table already has this normalization, and the rescaling only removes its quadrature error.
    ///
    /// # Errors
    /// Returns [`AerosolError`] when the lengths differ, the nodes are not ascending from −1 to
    /// 1, a value is negative or not finite, or `P11` integrates to zero.
    ///
    /// Terms: PH-08-014
    pub fn new(
        mu: &[f64],
        p11: &[f64],
        p12: &[f64],
        p33: &[f64],
        p34: &[f64],
    ) -> Result<Self, AerosolError> {
        let n = mu.len();
        if n < 2
            || [p11.len(), p12.len(), p33.len(), p34.len()]
                .iter()
                .any(|&l| l != n)
        {
            return Err(AerosolError::BadLength);
        }
        if mu[0] != -1.0 || mu[n - 1] != 1.0 || mu.windows(2).any(|w| w[1] <= w[0]) {
            return Err(AerosolError::BadNodes);
        }
        let all = [p11, p12, p33, p34];
        if all.iter().any(|v| v.iter().any(|x| !x.is_finite())) || p11.iter().any(|&x| x < 0.0) {
            return Err(AerosolError::BadValue);
        }
        // Trapezoid integral of the piecewise-linear P11 (exact for the interpolant).
        let integral: f64 = mu
            .windows(2)
            .zip(p11.windows(2))
            .map(|(m, p)| (m[1] - m[0]) * 0.5 * (p[0] + p[1]))
            .sum();
        if integral.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(AerosolError::BadValue);
        }
        let scale = 2.0 / integral;
        let scaled = |v: &[f64]| v.iter().map(|x| x * scale).collect::<Vec<f64>>();
        let p11 = scaled(p11);
        let mut cumulative = vec![0.0; n];
        for i in 0..n - 1 {
            let dm = mu[i + 1] - mu[i];
            cumulative[i + 1] = cumulative[i] + dm * 0.25 * (p11[i] + p11[i + 1]);
        }
        Ok(Self {
            mu: mu.to_vec(),
            p11,
            p12: scaled(p12),
            p33: scaled(p33),
            p34: scaled(p34),
            cumulative,
        })
    }

    /// Angular nodes `μ` (ascending).
    ///
    /// Terms: PH-08-014
    pub fn nodes(&self) -> &[f64] {
        &self.mu
    }

    /// `P11(μ)`, linear in `μ` between the nodes, clamped to the end values outside `[−1, 1]`.
    ///
    /// Terms: PH-08-014
    pub fn p11(&self, mu: f64) -> f64 {
        self.interpolate(&self.p11, mu)
    }

    /// The Mueller matrix of the aerosol at `μ = cos Θ`, in the ADR-0005 frames (see the module
    /// documentation for its layout).
    ///
    /// Terms: PH-08-014, PH-09-023
    pub fn matrix(&self, mu: f64) -> Matrix4 {
        let p11 = self.p11(mu);
        let p12 = self.interpolate(&self.p12, mu);
        let p33 = self.interpolate(&self.p33, mu);
        let p34 = self.interpolate(&self.p34, mu);
        [
            [p11, p12, 0.0, 0.0],
            [p12, p11, 0.0, 0.0],
            [0.0, 0.0, p33, -p34],
            [0.0, 0.0, p34, p33],
        ]
    }

    /// Samples `μ` from the density `P11(μ)/2` by inverting the cumulative distribution of the
    /// piecewise-linear interpolant. `u ∈ [0, 1]` is a uniform number.
    ///
    /// The result is deterministic in `u`. Forward peaks are resolved if the nodes resolve them.
    ///
    /// Terms: PH-08-106, PH-09-023
    pub fn sample_cos_theta(&self, u: f64) -> f64 {
        assert!((0.0..=1.0).contains(&u), "u must be in [0, 1]");
        let n = self.mu.len();
        let target = u * self.cumulative[n - 1];
        // Largest i with cumulative[i] ≤ target, kept inside the last segment.
        let i = self
            .cumulative
            .partition_point(|&c| c <= target)
            .saturating_sub(1)
            .min(n - 2);
        let dm = self.mu[i + 1] - self.mu[i];
        let delta = (target - self.cumulative[i]).max(0.0);
        // Density on the segment: a + b t, with a = P11_i/2 and b its slope per unit μ.
        let a = 0.5 * self.p11[i];
        let b = 0.5 * (self.p11[i + 1] - self.p11[i]) / dm;
        // Solve a t + b t²/2 = delta; the root is written in the form that is stable for b → 0.
        let disc = (a * a + 2.0 * b * delta).max(0.0);
        let denom = a + disc.sqrt();
        let t = if denom > 0.0 {
            2.0 * delta / denom
        } else {
            0.0
        };
        (self.mu[i] + t.clamp(0.0, dm)).clamp(-1.0, 1.0)
    }

    fn interpolate(&self, values: &[f64], mu: f64) -> f64 {
        let mu = mu.clamp(-1.0, 1.0);
        let n = self.mu.len();
        let i = self
            .mu
            .partition_point(|&m| m <= mu)
            .saturating_sub(1)
            .min(n - 2);
        let t = ((mu - self.mu[i]) / (self.mu[i + 1] - self.mu[i])).clamp(0.0, 1.0);
        (1.0 - t) * values[i] + t * values[i + 1]
    }
}
