//! Philox4x32-10 counter-based PRNG (pure function).
//!
//! Source: J. K. Salmon, M. A. Moraes, R. O. Dror, D. E. Shaw,
//! "Parallel Random Numbers: As Easy as 1, 2, 3", SC'11; Random123 library.
//! Constants: multipliers M0 = 0xD2511F53, M1 = 0xCD9E8D57;
//! Weyl (key-bump) constants W0 = 0x9E3779B9 (golden ratio),
//! W1 = 0xBB67AE85 (sqrt(3) - 1); 10 rounds.
//!
//! Terms: PH-30-037

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

/// Full 64-bit product of two `u32`, split into (high, low) words.
#[inline(always)]
fn mulhilo32(a: u32, b: u32) -> (u32, u32) {
    let p = u64::from(a) * u64::from(b);
    ((p >> 32) as u32, p as u32)
}

#[inline(always)]
fn round(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (hi0, lo0) = mulhilo32(M0, ctr[0]);
    let (hi1, lo1) = mulhilo32(M1, ctr[2]);
    [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
}

/// Philox4x32-10 block function: maps a 128-bit counter and a 64-bit key to
/// 128 pseudo-random bits. Stateless and deterministic; for a fixed key it is
/// a bijection on the counter space.
///
/// `ctr` and `key` are given as 32-bit words, least significant word first
/// as in the Random123 reference (`ctr[0]` is the first counter word).
///
/// Terms: PH-30-037
#[inline]
pub fn philox4x32_10(mut c: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    c = round(c, key);
    c = round(c, [key[0].wrapping_add(W0), key[1].wrapping_add(W1)]);
    c = round(
        c,
        [
            key[0].wrapping_add(W0.wrapping_mul(2)),
            key[1].wrapping_add(W1.wrapping_mul(2)),
        ],
    );
    c = round(
        c,
        [
            key[0].wrapping_add(W0.wrapping_mul(3)),
            key[1].wrapping_add(W1.wrapping_mul(3)),
        ],
    );
    c = round(
        c,
        [
            key[0].wrapping_add(W0.wrapping_mul(4)),
            key[1].wrapping_add(W1.wrapping_mul(4)),
        ],
    );
    c = round(
        c,
        [
            key[0].wrapping_add(W0.wrapping_mul(5)),
            key[1].wrapping_add(W1.wrapping_mul(5)),
        ],
    );
    c = round(
        c,
        [
            key[0].wrapping_add(W0.wrapping_mul(6)),
            key[1].wrapping_add(W1.wrapping_mul(6)),
        ],
    );
    c = round(
        c,
        [
            key[0].wrapping_add(W0.wrapping_mul(7)),
            key[1].wrapping_add(W1.wrapping_mul(7)),
        ],
    );
    c = round(
        c,
        [
            key[0].wrapping_add(W0.wrapping_mul(8)),
            key[1].wrapping_add(W1.wrapping_mul(8)),
        ],
    );
    c = round(
        c,
        [
            key[0].wrapping_add(W0.wrapping_mul(9)),
            key[1].wrapping_add(W1.wrapping_mul(9)),
        ],
    );
    c
}
