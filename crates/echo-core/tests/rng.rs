//! Tests for the counter-based RNG (Philox4x32-10).
//!
//! Terms: PH-30-037

use echo_core::rng::{Rng, philox4x32_10};
use rayon::prelude::*;

/// Known-answer vectors from the Random123 reference suite
/// (`kat_vectors`, Salmon et al., SC'11).
#[test]
fn known_answer_all_zero() {
    assert_eq!(
        philox4x32_10([0, 0, 0, 0], [0, 0]),
        [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
    );
}

#[test]
fn known_answer_all_ones() {
    assert_eq!(
        philox4x32_10([0xffffffff; 4], [0xffffffff; 2]),
        [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
    );
}

#[test]
fn known_answer_pi_digits() {
    assert_eq!(
        philox4x32_10(
            [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
            [0xa4093822, 0x299f31d0]
        ),
        [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
    );
}

#[test]
fn same_arguments_give_same_values() {
    let rng = Rng::new(0x0123_4567_89ab_cdef, 7);
    for pixel in 0..64 {
        for s in 0..4 {
            for d in 0..4 {
                assert_eq!(rng.sample(pixel, s, d), rng.sample(pixel, s, d));
                assert_eq!(rng.uniform_f64(pixel, s, d), rng.uniform_f64(pixel, s, d));
                assert_eq!(rng.uniform_f32(pixel, s, d), rng.uniform_f32(pixel, s, d));
            }
        }
    }
}

#[test]
fn different_stream_or_seed_gives_different_values() {
    let a = Rng::new(42, 0);
    let b = Rng::new(42, 1);
    let c = Rng::new(43, 0);
    assert_ne!(a.sample(3, 5, 2), b.sample(3, 5, 2));
    assert_ne!(a.sample(3, 5, 2), c.sample(3, 5, 2));
}

#[test]
fn different_counter_components_give_different_values() {
    let rng = Rng::new(1, 1);
    let base = rng.sample(10, 10, 10);
    assert_ne!(base, rng.sample(11, 10, 10));
    assert_ne!(base, rng.sample(10, 11, 10));
    assert_ne!(base, rng.sample(10, 10, 11));
}

#[test]
fn parallel_generation_matches_sequential() {
    const N: u32 = 100_000;
    let rng = Rng::new(0xdead_beef_cafe_f00d, 3);

    let sequential: Vec<[u32; 4]> = (0..N).map(|p| rng.sample(p, 0, 0)).collect();
    let parallel: Vec<[u32; 4]> = (0..N)
        .into_par_iter()
        .map(|p| rng.sample(p, 0, 0))
        .collect();
    assert_eq!(sequential, parallel);

    let seq_f64: Vec<f64> = (0..N).map(|p| rng.uniform_f64(p, 1, 2)).collect();
    let par_f64: Vec<f64> = (0..N)
        .into_par_iter()
        .map(|p| rng.uniform_f64(p, 1, 2))
        .collect();
    assert_eq!(seq_f64, par_f64);
}

/// Sample mean and (unbiased-ish) variance of a set of values.
fn mean_var(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    (mean, var)
}

/// For U(0,1): mean = 1/2, variance = 1/12, fourth central moment = 1/80.
/// Standard error of the sample variance is sqrt((mu4 - sigma^4) / n).
const UNIFORM_MEAN: f64 = 0.5;
const UNIFORM_VAR: f64 = 1.0 / 12.0;
const UNIFORM_MU4_MINUS_VAR_SQ: f64 = 1.0 / 80.0 - 1.0 / 144.0;

#[test]
fn uniform_f64_is_in_unit_interval_with_uniform_moments() {
    const N: usize = 100_000;
    let rng = Rng::new(20261221, 0);
    let xs: Vec<f64> = (0..N as u32)
        .into_par_iter()
        .map(|p| rng.uniform_f64(p, 0, 0))
        .collect();

    assert!(
        xs.iter().all(|&x| (0.0..1.0).contains(&x)),
        "value outside [0,1)"
    );

    let n = N as f64;
    let (mean, var) = mean_var(&xs);
    let mean_tol = 5.0 * (UNIFORM_VAR / n).sqrt();
    let var_tol = 5.0 * (UNIFORM_MU4_MINUS_VAR_SQ / n).sqrt();
    assert!(
        (mean - UNIFORM_MEAN).abs() < mean_tol,
        "mean {mean} outside {UNIFORM_MEAN} +/- {mean_tol}"
    );
    assert!(
        (var - UNIFORM_VAR).abs() < var_tol,
        "variance {var} outside {UNIFORM_VAR} +/- {var_tol}"
    );
}

#[test]
fn uniform_f32_is_in_unit_interval_with_uniform_moments() {
    const N: usize = 100_000;
    let rng = Rng::new(20261221, 9);
    let xs: Vec<f64> = (0..N as u32)
        .into_par_iter()
        .map(|p| f64::from(rng.uniform_f32(p, 0, 0)))
        .collect();

    assert!(
        xs.iter().all(|&x| (0.0..1.0).contains(&x)),
        "value outside [0,1)"
    );

    let n = N as f64;
    let (mean, var) = mean_var(&xs);
    let mean_tol = 5.0 * (UNIFORM_VAR / n).sqrt();
    let var_tol = 5.0 * (UNIFORM_MU4_MINUS_VAR_SQ / n).sqrt();
    assert!((mean - UNIFORM_MEAN).abs() < mean_tol, "mean {mean}");
    assert!((var - UNIFORM_VAR).abs() < var_tol, "variance {var}");
}
