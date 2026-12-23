//! Deterministic normal variates from the counter-based generator.
//!
//! One 128-bit counter-based block provides four 32-bit words, which we split
//! into two independent 53-bit uniforms for the Box-Muller transform.

use core::f64::consts::TAU;
use echo_core::rng::Rng;

/// 2^53 as f64, the scale of a 53-bit mantissa.
const TWO53: f64 = 9_007_199_254_740_992.0;

/// Returns a standard normal variate from `(pixel, sample, dimension)`.
///
/// The mapping is a deterministic pure function of the counter, so repeated
/// runs with the same seed produce identical sequences.
pub(crate) fn standard_normal(rng: &Rng, pixel: u32, sample: u32, dimension: u32) -> f64 {
    let [a, b, c, d] = rng.sample(pixel, sample, dimension);
    let bits1 = ((u64::from(a) << 21) | u64::from(b >> 11)) as f64;
    // Map to the open interval (0, 1) so that ln(u1) is always finite.
    let u1 = (bits1 + 0.5) / TWO53;
    let bits2 = ((u64::from(c) << 21) | u64::from(d >> 11)) as f64;
    let u2 = bits2 / TWO53;
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
}
