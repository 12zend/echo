//! Averages of Mie efficiencies over a polydisperse population of spheres.
//!
//! Terms: PH-08-014
//!
//! Size distributions are given as a number density in `ln r`:
//! - Log-normal: `h(t) = exp(-(t - ln r_m)^2 / (2 s^2))`, with `t = ln r`,
//!   median radius `r_m` and `s = ln(sigma_g)` (geometric standard deviation `sigma_g`).
//!   Moments: `<r^p> ∝ exp(p ln r_m + p^2 s^2 / 2)`.
//! - Modified gamma: `n(r) ∝ r^alpha exp(-(r / r_c)^gamma)`, so
//!   `h(t) = exp((alpha + 1) t - exp(gamma (t - ln r_c)))` per unit `t`.
//!   Moments: `∫ r^p n(r) dr ∝ Gamma((alpha + p + 1)/gamma) r_c^(alpha + p + 1)`.
//!
//! The mean is weighted by the geometric cross section, `pi r^2`, of each sphere:
//! `<Q> = ∫ h(t) r^2 Q(r) dt / ∫ h(t) r^2 dt`. The integral is a trapezoid rule
//! on a uniform grid in `t`, which converges exponentially for smooth `h`.

use echo_core::units::Length;

use super::{MieError, efficiencies, relative_index, size_parameter};
use crate::fresnel::ComplexIor;

/// A number size distribution of sphere radii.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SizeDistribution {
    /// Log-normal distribution in radius.
    LogNormal {
        /// Median (number) radius `r_m`.
        median_radius: Length,
        /// Geometric standard deviation `sigma_g > 1`.
        geometric_sd: f64,
    },
    /// Modified gamma distribution `n(r) ∝ r^alpha exp(-(r/r_c)^gamma)`.
    ModifiedGamma {
        /// Exponent `alpha > -1`.
        alpha: f64,
        /// Shape exponent `gamma > 0`.
        gamma: f64,
        /// Scale radius `r_c`.
        scale_radius: Length,
    },
}

/// Geometric-cross-section-weighted mean efficiencies over a distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistributionMean {
    /// Mean extinction efficiency.
    pub q_ext: f64,
    /// Mean scattering efficiency.
    pub q_sca: f64,
    /// Mean asymmetry factor, weighted by the scattering cross section.
    pub asymmetry: f64,
}

impl SizeDistribution {
    fn validate(&self) -> Result<(), MieError> {
        let ok = match *self {
            SizeDistribution::LogNormal {
                median_radius,
                geometric_sd,
            } => {
                median_radius.value() > 0.0
                    && median_radius.value().is_finite()
                    && geometric_sd > 1.0
                    && geometric_sd.is_finite()
            }
            SizeDistribution::ModifiedGamma {
                alpha,
                gamma,
                scale_radius,
            } => {
                alpha > -1.0
                    && alpha.is_finite()
                    && gamma > 0.0
                    && gamma.is_finite()
                    && scale_radius.value() > 0.0
                    && scale_radius.value().is_finite()
            }
        };
        if ok {
            Ok(())
        } else {
            Err(MieError::InvalidDistribution)
        }
    }

    /// Grid `[t_lo, t_hi]` in `t = ln r` that holds essentially all of the weight.
    fn log_range(&self) -> (f64, f64) {
        match *self {
            SizeDistribution::LogNormal {
                median_radius,
                geometric_sd,
            } => {
                let s = geometric_sd.ln();
                let mu = median_radius.value().ln();
                (mu - 9.0 * s, mu + 9.0 * s)
            }
            SizeDistribution::ModifiedGamma {
                alpha,
                gamma,
                scale_radius,
            } => {
                // With u = ln(r / r_c): the density in u is exp((alpha+1) u - e^(gamma u)).
                // Cut where the small-r factor reaches e^-40 and the large-r factor e^-80.
                let u_lo = -40.0 / (alpha + 1.0);
                let u_hi = 80.0_f64.ln() / gamma + 2.0;
                let rc = scale_radius.value().ln();
                (rc + u_lo, rc + u_hi)
            }
        }
    }

    /// Density `h(t)` per unit `t = ln r`, up to a constant factor.
    fn log_density(&self, t: f64) -> f64 {
        match *self {
            SizeDistribution::LogNormal {
                median_radius,
                geometric_sd,
            } => {
                let s = geometric_sd.ln();
                let d = t - median_radius.value().ln();
                (-0.5 * d * d / (s * s)).exp()
            }
            SizeDistribution::ModifiedGamma {
                alpha,
                gamma,
                scale_radius,
            } => {
                let r = t.exp();
                let rc = scale_radius.value();
                // n(r) dr = n(r) r dt
                ((alpha + 1.0) * t - (r / rc).powf(gamma)).exp()
            }
        }
    }
}

/// Geometric-cross-section-weighted mean `Q_ext`, `Q_sca` and asymmetry of a
/// population of homogeneous spheres.
///
/// `particle` is the sphere's own complex index (`n + i k`) in a medium of index
/// `n_medium`, at vacuum wavelength `wavelength_vacuum`. `nodes` is the number of
/// trapezoid points in `ln r` (at least 3).
///
/// Terms: PH-08-014
pub fn mean_efficiencies(
    dist: &SizeDistribution,
    particle: ComplexIor,
    n_medium: f64,
    wavelength_vacuum: Length,
    nodes: usize,
) -> Result<DistributionMean, MieError> {
    dist.validate()?;
    if nodes < 3 {
        return Err(MieError::InvalidDistribution);
    }
    let (t_lo, t_hi) = dist.log_range();
    let dt = (t_hi - t_lo) / (nodes - 1) as f64;
    let m = relative_index(particle, n_medium)?;
    let mut w_sum = 0.0;
    let mut ext_sum = 0.0;
    let mut sca_sum = 0.0;
    let mut g_num = 0.0;
    for i in 0..nodes {
        let t = t_lo + dt * i as f64;
        let r = t.exp();
        let x = size_parameter(Length::new(r), wavelength_vacuum, n_medium);
        let e = efficiencies(x, m)?;
        // Weight: density in t times geometric cross section r^2 (the pi cancels).
        let w = dist.log_density(t) * r * r;
        w_sum += w;
        ext_sum += w * e.q_ext;
        sca_sum += w * e.q_sca;
        g_num += w * e.q_sca * e.asymmetry;
    }
    Ok(DistributionMean {
        q_ext: ext_sum / w_sum,
        q_sca: sca_sum / w_sum,
        asymmetry: if sca_sum > 0.0 { g_num / sca_sum } else { 0.0 },
    })
}
