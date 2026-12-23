//! Wind-sea frequency spectrum (JONSWAP) and cosine-power directional spreading.
//!
//! JONSWAP (Hasselmann et al., 1973, *Deutsche Hydrographische Zeitschrift* A8(12); the text
//! is not yet verified here):
//! `S(omega) = alpha g^2 omega^-5 exp[-5/4 (omega_p/omega)^4] gamma^r`,
//! `r = exp[-(omega - omega_p)^2 / (2 sigma^2 omega_p^2)]`, with `sigma = sigma_a` below the
//! peak and `sigma_b` above. With `gamma = 1` it is the Pierson–Moskowitz form, whose zeroth
//! moment is `alpha g^2 / (5 omega_p^4)` (derived in the tests).
//!
//! Default constants (`alpha = 0.0081`, `gamma = 3.3`, `sigma_a = 0.07`, `sigma_b = 0.09`) are
//! the commonly quoted values, unverified against the paper. They are arguments, not defaults.
//!
//! Terms: PH-05-037

use echo_core::units::{Acceleration, Area, Dim, Dimensionless, Frequency, Length, Quantity};
use typenum::{P1, P2, Z0};

/// One-sided spectral density `S(omega)`, units m^2 s.
///
/// Terms: PH-05-037
pub type SpectralDensity<T = f64> = Quantity<Dim<P2, Z0, P1, Z0, Z0, Z0, Z0>, T>;

/// Errors from spectrum construction.
///
/// Terms: PH-05-037
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpectrumError {
    /// A shape parameter is not finite and positive.
    InvalidParameter,
}

impl std::fmt::Display for SpectrumError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "spectrum parameter must be finite and positive")
    }
}

impl std::error::Error for SpectrumError {}

/// JONSWAP wind-sea spectrum.
///
/// Terms: PH-05-037
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JonswapSpectrum {
    peak_frequency: Frequency<f64>,
    gravity: Acceleration<f64>,
    alpha: Dimensionless<f64>,
    gamma: Dimensionless<f64>,
    sigma_below: Dimensionless<f64>,
    sigma_above: Dimensionless<f64>,
}

impl JonswapSpectrum {
    /// Builds a JONSWAP spectrum from its peak frequency and shape constants.
    ///
    /// Errors if `alpha`, `gamma`, or a shape width is not finite and positive.
    ///
    /// Terms: PH-05-037
    pub fn new(
        peak_frequency: Frequency<f64>,
        gravity: Acceleration<f64>,
        alpha: Dimensionless<f64>,
        gamma: Dimensionless<f64>,
        sigma_below: Dimensionless<f64>,
        sigma_above: Dimensionless<f64>,
    ) -> Result<Self, SpectrumError> {
        let ok = |x: f64| x.is_finite() && x > 0.0;
        if ok(peak_frequency.value())
            && ok(gravity.value())
            && ok(alpha.value())
            && ok(gamma.value())
            && ok(sigma_below.value())
            && ok(sigma_above.value())
        {
            Ok(Self {
                peak_frequency,
                gravity,
                alpha,
                gamma,
                sigma_below,
                sigma_above,
            })
        } else {
            Err(SpectrumError::InvalidParameter)
        }
    }

    /// Peak angular frequency `omega_p`.
    ///
    /// Terms: PH-05-037
    pub fn peak_frequency(&self) -> Frequency<f64> {
        self.peak_frequency
    }

    /// Spectral density `S(omega)` at angular frequency `omega` (zero for `omega <= 0`).
    ///
    /// Terms: PH-05-037
    pub fn density(&self, omega: Frequency<f64>) -> SpectralDensity<f64> {
        let w = omega.value();
        if w.is_nan() || w <= 0.0 {
            return SpectralDensity::new(0.0);
        }
        let wp = self.peak_frequency.value();
        let g = self.gravity.value();
        let sigma = if w <= wp {
            self.sigma_below.value()
        } else {
            self.sigma_above.value()
        };
        let r = (-(w - wp).powi(2) / (2.0 * sigma * sigma * wp * wp)).exp();
        let pm = (-1.25 * (wp / w).powi(4)).exp();
        let s = self.alpha.value() * g * g * w.powi(-5) * pm * self.gamma.value().powf(r);
        SpectralDensity::new(s)
    }

    /// Zeroth spectral moment `m0 = integral S(omega) d omega`.
    ///
    /// Integrated by Simpson's rule in `ln omega` over `[0.02 omega_p, 80 omega_p]`. The
    /// omega^-5 tail above `80 omega_p` is omitted (relative size about `1.6e-7` for gamma = 1).
    ///
    /// Terms: PH-05-037
    pub fn zeroth_moment(&self) -> Area<f64> {
        let wp = self.peak_frequency.value();
        let a = (0.02 * wp).ln();
        let b = (80.0 * wp).ln();
        let n = 20_000usize;
        let h = (b - a) / n as f64;
        let f = |s: f64| {
            let w = s.exp();
            self.density(Frequency::new(w)).value() * w
        };
        let mut sum = f(a) + f(b);
        for i in 1..n {
            let s = a + h * i as f64;
            sum += if i % 2 == 1 { 4.0 * f(s) } else { 2.0 * f(s) };
        }
        Area::new(sum * h / 3.0)
    }

    /// Significant wave height `H_s = 4 sqrt(m0)`.
    ///
    /// Terms: PH-05-037
    pub fn significant_wave_height(&self) -> Length<f64> {
        Length::new(4.0 * self.zeroth_moment().value().sqrt())
    }
}

/// Cosine-power directional spreading `D(theta) ∝ cos^(2s)((theta - theta_0) / 2)`,
/// normalized so that `integral D dtheta = 1` over one full turn.
///
/// The normalization is computed by Simpson quadrature at construction (deterministic).
///
/// Terms: PH-05-037
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosPowerSpread {
    exponent: f64,
    mean_direction: f64,
    norm: f64,
}

impl CosPowerSpread {
    /// Builds the spreading function. `exponent` is `s` and must be finite and positive.
    /// `mean_direction` is `theta_0` in radians.
    ///
    /// Terms: PH-05-037
    pub fn new(exponent: f64, mean_direction: f64) -> Result<Self, SpectrumError> {
        if !exponent.is_finite() || exponent <= 0.0 || !mean_direction.is_finite() {
            return Err(SpectrumError::InvalidParameter);
        }
        let raw = |d: f64| (0.5 * d).cos().abs().powf(2.0 * exponent);
        let n = 20_000usize;
        let h = 2.0 * std::f64::consts::PI / n as f64;
        let mut sum = raw(-std::f64::consts::PI) + raw(std::f64::consts::PI);
        for i in 1..n {
            let d = -std::f64::consts::PI + h * i as f64;
            sum += if i % 2 == 1 {
                4.0 * raw(d)
            } else {
                2.0 * raw(d)
            };
        }
        let total = sum * h / 3.0;
        Ok(Self {
            exponent,
            mean_direction,
            norm: 1.0 / total,
        })
    }

    /// Spreading exponent `s`.
    pub fn exponent(&self) -> f64 {
        self.exponent
    }

    /// Mean propagation direction `theta_0` (rad).
    pub fn mean_direction(&self) -> f64 {
        self.mean_direction
    }

    /// Normalized density per radian at propagation direction `theta` (rad).
    ///
    /// Terms: PH-05-037
    pub fn density(&self, theta: f64) -> f64 {
        let d = theta - self.mean_direction;
        self.norm * (0.5 * d).cos().abs().powf(2.0 * self.exponent)
    }
}
