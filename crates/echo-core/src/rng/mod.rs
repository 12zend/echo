//! Counter-based random numbers (Philox4x32-10).
//!
//! All randomness in echo comes from this module (AGENTS.md §1-6). The
//! generator is stateless: every value is a pure function of
//! `(seed, stream, pixel, sample_index, dimension)`, so results are
//! reproducible and independent of evaluation order or thread count.
//!
//! Word assignment (fixed, do not change without a golden-test update):
//!
//! - **key** (`[u32; 2]`): the 64-bit `seed`, low word first.
//! - **counter** (`[u32; 4]`): `[pixel, sample_index, dimension, stream]`.
//!
//! Limits that follow from this layout: `pixel` is a `u32` (up to 2^32 work
//! items per stream), `sample_index` and `dimension` are `u32`. Use distinct
//! `stream` values for independent random-number consumers that share a seed.
//!
//! Uniform conversion: `uniform_f64` uses the first 53 bits of one 128-bit
//! block (32 + 21 bits from two words); `uniform_f32` uses the top 24 bits of
//! the first word. Both return values in `[0, 1)`.
//!
//! Terms: PH-30-037

mod philox;

pub use philox::philox4x32_10;

/// Stateless counter-based generator bound to a seed and a stream.
///
/// Terms: PH-30-037
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rng {
    key: [u32; 2],
    stream: u32,
}

/// Exact IEEE-754 value of `2^-53`.
const INV_2_POW_53: f64 = f64::from_bits(0x3ca0_0000_0000_0000);
/// Exact IEEE-754 value of `2^-24`.
const INV_2_POW_24: f32 = f32::from_bits(0x3380_0000);

impl Rng {
    /// Creates a generator. The key is `seed` (low 32 bits first); `stream`
    /// is placed in the counter word 3 by every draw.
    ///
    /// Terms: PH-30-037
    #[inline]
    pub fn new(seed: u64, stream: u32) -> Self {
        Self {
            key: [seed as u32, (seed >> 32) as u32],
            stream,
        }
    }

    /// Returns 128 random bits for the given work item, sample and dimension.
    ///
    /// Terms: PH-30-037
    #[inline]
    pub fn sample(&self, pixel: u32, sample_index: u32, dimension: u32) -> [u32; 4] {
        philox4x32_10([pixel, sample_index, dimension, self.stream], self.key)
    }

    /// Uniform `f64` in `[0, 1)` with 53 random bits.
    ///
    /// Terms: PH-30-037
    #[inline]
    pub fn uniform_f64(&self, pixel: u32, sample_index: u32, dimension: u32) -> f64 {
        let [a, b, _, _] = self.sample(pixel, sample_index, dimension);
        let bits = (u64::from(a) << 21) | u64::from(b >> 11);
        bits as f64 * INV_2_POW_53
    }

    /// Uniform `f32` in `[0, 1)` with 24 random bits.
    ///
    /// Terms: PH-30-037
    #[inline]
    pub fn uniform_f32(&self, pixel: u32, sample_index: u32, dimension: u32) -> f32 {
        let [a, _, _, _] = self.sample(pixel, sample_index, dimension);
        (a >> 8) as f32 * INV_2_POW_24
    }
}
