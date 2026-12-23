//! Gaussian random field on the sphere with a power-law degree variance.
//!
//! The field is `f(x) = Σ_ℓ Σ_k c_ℓk Y_ℓk(x)` with independent
//! `c_ℓk ~ N(0, C_ℓ / (2ℓ+1))` and `C_ℓ = ℓ^(-β)` (degree variance `Σ_k c_ℓk² ≈ C_ℓ`).
//! The mean (`ℓ = 0`) is zero.
//!
//! Randomness comes only from [`echo_core::rng::Rng`] (counter-based): the draw
//! for basis function `(ℓ, k)` is a pure function of `(seed, ℓ² - 1 + k)`, so
//! the field does not depend on the evaluation order or on the thread count.
//!
//! Terms: (planet terrain, card pending)

use echo_core::rng::Rng;

use crate::legendre::{
    degree_offset, degree_size, dpbar_dtheta, harmonic_norm, order_of, pbar_table, table_len, tri,
};

/// Stream id of the terrain random numbers (see `echo_core::rng`).
const TERRAIN_STREAM: u32 = 0x007E_44A1;

/// Value and tangent gradient of the field at one direction.
///
/// Terms: (planet terrain, card pending)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FieldSample {
    /// `f(x)`, dimensionless.
    pub value: f64,
    /// `∂f/∂θ`.
    pub d_theta: f64,
    /// `(1/sin θ) ∂f/∂φ`. Zero at the poles, where the frame is undefined.
    pub d_phi_over_sin: f64,
}

/// Gaussian random field defined by its harmonic coefficients.
///
/// Terms: (planet terrain, card pending)
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    lmax: usize,
    seed: u64,
    beta: f64,
    coeff: Vec<f64>,
}

impl Field {
    /// Builds the field with degree variance `C_ℓ = ℓ^(-β)` for `1 ≤ ℓ ≤ lmax`.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn power_law(seed: u64, lmax: usize, beta: f64) -> Self {
        assert!(lmax >= 1, "lmax must be at least 1");
        let rng = Rng::new(seed, TERRAIN_STREAM);
        let total = (lmax + 1) * (lmax + 1) - 1;
        let mut coeff = vec![0.0; total];
        for l in 1..=lmax {
            let variance = (l as f64).powf(-beta) / degree_size(l) as f64;
            let sigma = variance.sqrt();
            let offset = degree_offset(l);
            for k in 0..degree_size(l) {
                let pixel = (offset + k) as u32;
                coeff[offset + k] = sigma * gaussian(&rng, pixel);
            }
        }
        Self {
            lmax,
            seed,
            beta,
            coeff,
        }
    }

    /// Maximum degree `ℓ_max` of the expansion.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn lmax(&self) -> usize {
        self.lmax
    }

    /// Seed the field was drawn with.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Exponent `β` of the degree variance.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Packed coefficients, `ℓ = 1..=lmax`, with `2ℓ+1` entries per degree.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn coefficients(&self) -> &[f64] {
        &self.coeff
    }

    /// Value and tangent gradient at the unit vector `dir`.
    ///
    /// `dir` need not be exactly normalized; it is normalized here.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn sample(&self, dir: [f64; 3]) -> FieldSample {
        let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        let (x, y, z) = (dir[0] / norm, dir[1] / norm, dir[2] / norm);
        let cos_t = z.clamp(-1.0, 1.0);
        let sin_t = (x * x + y * y).sqrt();
        let phi = y.atan2(x);

        let mut p = vec![0.0; table_len(self.lmax)];
        pbar_table(cos_t, sin_t, self.lmax, &mut p);

        // cos(mφ) and sin(mφ) for every order, computed once per point.
        let cos_m: Vec<f64> = (0..=self.lmax).map(|m| (m as f64 * phi).cos()).collect();
        let sin_m: Vec<f64> = (0..=self.lmax).map(|m| (m as f64 * phi).sin()).collect();

        let mut value = 0.0;
        let mut d_theta = 0.0;
        let mut d_phi = 0.0;
        for l in 1..=self.lmax {
            let offset = degree_offset(l);
            for k in 0..degree_size(l) {
                let (m, is_cos) = order_of(k);
                let mf = m as f64;
                let c = self.coeff[offset + k] * harmonic_norm(m);
                let (ang, dang) = if is_cos {
                    (cos_m[m], -mf * sin_m[m])
                } else {
                    (sin_m[m], mf * cos_m[m])
                };
                let pl = p[tri(l, m)];
                value += c * pl * ang;
                if sin_t > 0.0 {
                    d_theta += c * dpbar_dtheta(&p, cos_t, sin_t, l, m) * ang;
                    d_phi += c * pl * dang / sin_t;
                }
            }
        }
        FieldSample {
            value,
            d_theta,
            d_phi_over_sin: d_phi,
        }
    }

    /// Sum of squared coefficients of degree `ℓ` (the degree variance estimate).
    ///
    /// Terms: (planet terrain, card pending)
    pub fn degree_variance(&self, l: usize) -> f64 {
        let offset = degree_offset(l);
        self.coeff[offset..offset + degree_size(l)]
            .iter()
            .map(|c| c * c)
            .sum()
    }
}

/// Standard normal draw for one counter `pixel`, by Box–Muller on two
/// independent uniforms of the same counter (dimensions 0 and 1).
fn gaussian(rng: &Rng, pixel: u32) -> f64 {
    let u1 = 1.0 - rng.uniform_f64(pixel, 0, 0); // in (0, 1], so ln is finite
    let u2 = rng.uniform_f64(pixel, 0, 1);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}
