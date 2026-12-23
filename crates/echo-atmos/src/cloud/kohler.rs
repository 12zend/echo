//! Köhler equilibrium of a soluble droplet (κ-Köhler form).
//!
//! The equilibrium saturation ratio of a droplet of radius r around a dry particle of
//! radius r_d with hygroscopicity κ is
//!
//! S_eq(r) = exp(A / r) · (r³ − r_d³) / (r³ − r_d³ (1 − κ)),
//! A = 2 σ M_w / (ρ_w R T)
//!
//! (Petters & Kreidenweis 2007, Atmos. Chem. Phys. 7, 1961; unverified against the text).
//! Its large-r expansion gives ln S ≈ A/r − B/r³ with B = κ r_d³ (Köhler 1936, Trans.
//! Faraday Soc. 32, 1152; unverified), whose critical point has the closed form
//! r_c = √(3B/A), ln S_c = √(4A³/(27B)). The κ-form critical point is found numerically
//! and compared with that closed form in the tests.
//!
//! Terms: PH-09-014

use echo_core::units::{Dimensionless, Length, Temperature};

use super::CloudConstants;
use super::CloudError;

/// Critical point (maximum of the Köhler curve) of a droplet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CriticalPoint {
    /// Critical radius r_c. A droplet larger than this grows without limit.
    pub radius: Length,
    /// Critical saturation ratio S_c. The activation supersaturation is S_c − 1.
    pub saturation_ratio: Dimensionless,
}

/// Köhler curve of one dry particle at one temperature.
///
/// Terms: PH-09-014
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KohlerCurve {
    kelvin_m: f64,
    dry_radius_m: f64,
    kappa: f64,
}

/// Kelvin coefficient A = 2 σ M_w / (ρ_w R T) in metres.
pub(crate) fn kelvin_coefficient_m(constants: &CloudConstants, temperature_k: f64) -> f64 {
    2.0 * constants.surface_tension.value() * constants.water_molar_mass.value()
        / (constants.liquid_density.value() * constants.gas_constant.value() * temperature_k)
}

impl KohlerCurve {
    /// Builds the curve for a dry particle of radius `dry_radius` and hygroscopicity
    /// `kappa` (κ ≥ 0) at `temperature`.
    ///
    /// # Errors
    /// Returns [`CloudError::NonPositive`] for a non-positive radius or temperature and
    /// [`CloudError::OutOfRange`] for a negative κ.
    ///
    /// Terms: PH-09-014
    pub fn new(
        constants: &CloudConstants,
        temperature: Temperature,
        dry_radius: Length,
        kappa: Dimensionless,
    ) -> Result<Self, CloudError> {
        let t = temperature.value();
        let rd = dry_radius.value();
        let k = kappa.value();
        if super::not_positive(t) {
            return Err(CloudError::NonPositive {
                quantity: "temperature",
            });
        }
        if super::not_positive(rd) {
            return Err(CloudError::NonPositive {
                quantity: "dry radius",
            });
        }
        if super::negative(k) {
            return Err(CloudError::OutOfRange {
                quantity: "kappa",
                detail: "hygroscopicity must be zero or positive",
            });
        }
        Ok(Self {
            kelvin_m: kelvin_coefficient_m(constants, t),
            dry_radius_m: rd,
            kappa: k,
        })
    }

    /// Builds a curve from a Kelvin coefficient (m) and dry radius (m) directly. Used by
    /// the parcel model, which updates the temperature every step.
    pub(crate) fn from_parts(kelvin_m: f64, dry_radius_m: f64, kappa: f64) -> Self {
        Self {
            kelvin_m,
            dry_radius_m,
            kappa,
        }
    }

    /// Kelvin coefficient A of this curve.
    #[must_use]
    pub fn kelvin_length(&self) -> Length {
        Length::new(self.kelvin_m)
    }

    /// Equilibrium saturation ratio S_eq at droplet radius `radius`.
    ///
    /// Returns 0 at r = r_d and below. The solute term is singular at r = r_d for κ = 0,
    /// so the curve is only meaningful for r > r_d.
    #[must_use]
    pub fn saturation_ratio(&self, radius: Length) -> Dimensionless {
        Dimensionless::new(self.ratio_f64(radius.value()))
    }

    pub(crate) fn ratio_f64(&self, r: f64) -> f64 {
        let rd = self.dry_radius_m;
        if r <= rd {
            return 0.0;
        }
        let r3 = r * r * r;
        let rd3 = rd * rd * rd;
        let numerator = r3 - rd3;
        let denominator = r3 - rd3 * (1.0 - self.kappa);
        (self.kelvin_m / r).exp() * numerator / denominator
    }

    /// d ln S_eq / dr for r > r_d (metres⁻¹).
    pub(crate) fn log_slope_f64(&self, r: f64) -> f64 {
        let rd = self.dry_radius_m;
        let r2 = r * r;
        let r3 = r2 * r;
        let rd3 = rd * rd * rd;
        let numerator = r3 - rd3;
        let denominator = r3 - rd3 * (1.0 - self.kappa);
        -self.kelvin_m / r2 + 3.0 * r2 / numerator - 3.0 * r2 / denominator
    }

    /// Numerical critical point: the maximum of S_eq over r > r_d.
    ///
    /// The search scans ln r on a grid and refines the best bracket with golden-section
    /// search.
    ///
    /// # Errors
    /// Returns [`CloudError::NoCriticalPoint`] when κ = 0 (no maximum).
    ///
    /// Terms: PH-09-014
    pub fn critical_point(&self) -> Result<CriticalPoint, CloudError> {
        if self.kappa <= 0.0 {
            return Err(CloudError::NoCriticalPoint);
        }
        let rd = self.dry_radius_m;
        let estimate = (3.0 * self.kappa * rd * rd * rd / self.kelvin_m).sqrt();
        let lo = (rd * (1.0 + 1e-9)).ln();
        let hi = (rd.max(estimate) * 50.0).ln();
        let n = 4000;
        let step = (hi - lo) / n as f64;
        let f = |x: f64| self.ratio_f64(x.exp()).ln();
        let mut best_i = 0;
        let mut best = f64::NEG_INFINITY;
        for i in 0..=n {
            let v = f(lo + step * i as f64);
            if v > best {
                best = v;
                best_i = i;
            }
        }
        if best_i == 0 || best_i == n {
            return Err(CloudError::NoCriticalPoint);
        }
        let mut a = lo + step * (best_i - 1) as f64;
        let mut b = lo + step * (best_i + 1) as f64;
        let phi = (5.0_f64.sqrt() - 1.0) / 2.0;
        let mut c = b - phi * (b - a);
        let mut d = a + phi * (b - a);
        let (mut fc, mut fd) = (f(c), f(d));
        for _ in 0..200 {
            if (b - a).abs() < 1e-13 {
                break;
            }
            if fc > fd {
                b = d;
                d = c;
                fd = fc;
                c = b - phi * (b - a);
                fc = f(c);
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + phi * (b - a);
                fd = f(d);
            }
        }
        let x = 0.5 * (a + b);
        let r = x.exp();
        Ok(CriticalPoint {
            radius: Length::new(r),
            saturation_ratio: Dimensionless::new(self.ratio_f64(r)),
        })
    }

    /// Closed-form critical point of the large-r expansion ln S = A/r − B/r³ with
    /// B = κ r_d³: r_c = √(3B/A), ln S_c = √(4A³/(27B)).
    ///
    /// # Errors
    /// Returns [`CloudError::NoCriticalPoint`] when κ = 0.
    ///
    /// Terms: PH-09-014
    pub fn closed_form_critical_point(&self) -> Result<CriticalPoint, CloudError> {
        if self.kappa <= 0.0 {
            return Err(CloudError::NoCriticalPoint);
        }
        let a = self.kelvin_m;
        let b = self.kappa * self.dry_radius_m.powi(3);
        let r = (3.0 * b / a).sqrt();
        let ln_s = (4.0 * a.powi(3) / (27.0 * b)).sqrt();
        Ok(CriticalPoint {
            radius: Length::new(r),
            saturation_ratio: Dimensionless::new(ln_s.exp()),
        })
    }
}
