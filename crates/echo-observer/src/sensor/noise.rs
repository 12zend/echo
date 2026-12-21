//! Random variates for the sensor model, drawn from the counter-based RNG.
//!
//! The Poisson sampler is exact in distribution: Knuth's multiplication
//! method for small means, and the transformed rejection method with squeeze
//! (PTRS, Hörmann 1993, "The transformed rejection method for generating
//! Poisson random variables", Insurance: Mathematics and Economics 12) for
//! means of 10 and above. PTRS only accepts or rejects proposals using the
//! exact Poisson pmf, so no normal approximation is involved.
//!
//! Terms: PH-20-002, PH-28-004

use echo_core::rng::Rng;

/// Mean at which the sampler switches from Knuth's method to PTRS.
const PTRS_MIN_MEAN: f64 = 10.0;

/// Stream of uniform and derived variates for one `(seed, stream, pixel, sample)`.
///
/// Each draw consumes one RNG dimension index, so the sequence is reproducible
/// and independent of how many other pixels are evaluated.
///
/// Terms: PH-20-002
#[derive(Debug, Clone)]
pub struct NoiseSource {
    rng: Rng,
    pixel: u32,
    sample: u32,
    next_dim: u32,
}

impl NoiseSource {
    /// Creates a source bound to one pixel and one sample index.
    ///
    /// Terms: PH-20-002
    pub fn new(rng: Rng, pixel: u32, sample: u32) -> Self {
        Self {
            rng,
            pixel,
            sample,
            next_dim: 0,
        }
    }

    /// Uniform `f64` in `[0, 1)`.
    ///
    /// Terms: PH-20-002
    pub fn uniform(&mut self) -> f64 {
        let u = self.rng.uniform_f64(self.pixel, self.sample, self.next_dim);
        self.next_dim = self
            .next_dim
            .checked_add(1)
            .expect("sensor RNG dimension overflow");
        u
    }

    /// Standard normal variate (Box-Muller; the second value is discarded).
    ///
    /// Terms: PH-28-004
    pub fn standard_normal(&mut self) -> f64 {
        let u1 = 1.0 - self.uniform(); // in (0, 1], so ln is finite
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Poisson variate with the given mean, drawn exactly in distribution.
    ///
    /// Terms: PH-20-002
    ///
    /// # Panics
    ///
    /// Panics if `mean` is negative or not finite.
    pub fn poisson(&mut self, mean: f64) -> u64 {
        assert!(
            mean.is_finite() && mean >= 0.0,
            "Poisson mean must be finite and non-negative, got {mean}"
        );
        if mean == 0.0 {
            return 0;
        }
        if mean < PTRS_MIN_MEAN {
            self.poisson_knuth(mean)
        } else {
            self.poisson_ptrs(mean)
        }
    }

    /// Knuth's multiplication method, exact and cheap for small means.
    fn poisson_knuth(&mut self, mean: f64) -> u64 {
        let limit = (-mean).exp();
        let mut product = 1.0;
        let mut count = 0u64;
        loop {
            product *= self.uniform();
            if product <= limit {
                return count;
            }
            count += 1;
        }
    }

    /// PTRS (Hörmann 1993) with squeeze, for means of at least 10.
    fn poisson_ptrs(&mut self, mean: f64) -> u64 {
        let slam = mean.sqrt();
        let loglam = mean.ln();
        let b = 0.931 + 2.53 * slam;
        let a = -0.059 + 0.02483 * b;
        let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
        let v_r = 0.9277 - 3.6224 / (b - 2.0);

        loop {
            let u = self.uniform() - 0.5;
            let v = self.uniform();
            let us = 0.5 - u.abs();
            if us <= 0.0 {
                continue;
            }
            let kf = ((2.0 * a / us + b) * u + mean + 0.43).floor();
            if us >= 0.07 && v <= v_r {
                return kf as u64;
            }
            if kf < 0.0 || (us < 0.013 && v > us) {
                continue;
            }
            let k = kf as u64;
            // PTRS acceptance: log(v·α / (a/us² + b)) <= log pmf(k) + log(the proposal constant).
            let lhs = (v * inv_alpha / (a / (us * us) + b)).ln();
            let rhs = -mean + kf * loglam - ln_factorial(k);
            if lhs <= rhs {
                return k;
            }
        }
    }
}

/// `ln(k!)`: exact sum for small `k`, Stirling series with four correction terms above.
///
/// The truncation error of the Stirling part is below 1e-15 at `k = 20`.
///
/// Terms: PH-20-002
fn ln_factorial(k: u64) -> f64 {
    if k < 20 {
        (1..=k).map(|i| (i as f64).ln()).sum()
    } else {
        let x = k as f64;
        let x2 = x * x;
        x * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI * x).ln() + (1.0 / (12.0 * x))
            - (1.0 / (360.0 * x * x2))
            + (1.0 / (1260.0 * x * x2 * x2))
            - (1.0 / (1680.0 * x * x2 * x2 * x2))
    }
}
