//! Conformance of the WGSL Philox4x32-10 kernel against the CPU reference.
//! Tests skip (and pass) when no GPU adapter is available.
//!
//! Terms: PH-30-037

#![cfg(feature = "gpu")]

use echo_core::rng::philox4x32_10;
use echo_light::gpu::GpuContext;

fn context_or_skip(test: &str) -> Option<GpuContext> {
    let ctx = GpuContext::new();
    if ctx.is_none() {
        eprintln!("skipped {test}: no GPU adapter available");
    }
    ctx
}

/// Known-answer vectors from the Random123 reference suite (`kat_vectors`,
/// Salmon et al., SC'11). Expected values are the published constants.
#[test]
fn random123_known_answers_on_gpu() {
    let Some(ctx) = context_or_skip("random123_known_answers_on_gpu") else {
        return;
    };
    let cases: [([u32; 4], [u32; 2], [u32; 4]); 3] = [
        (
            [0, 0, 0, 0],
            [0, 0],
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8],
        ),
        (
            [0xffffffff; 4],
            [0xffffffff; 2],
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd],
        ),
        (
            [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
            [0xa4093822, 0x299f31d0],
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1],
        ),
    ];
    for (ctr, key, expected) in cases {
        let got = ctx.philox_batch(&[ctr], key);
        assert_eq!(got, vec![expected], "ctr={ctr:08x?} key={key:08x?}");
    }
}

/// Counters with varied bit patterns, including carries across 16-bit halves.
fn counters(n: usize) -> Vec<[u32; 4]> {
    (0..n as u32)
        .map(|i| {
            [
                i,
                i.wrapping_mul(0x85eb_ca6b) ^ 0xdead_beef,
                i.wrapping_mul(0xc2b2_ae35).rotate_left(7),
                !i,
            ]
        })
        .collect()
}

#[test]
fn matches_cpu_bit_for_bit_for_one_million_counters() {
    let Some(ctx) = context_or_skip("matches_cpu_bit_for_bit_for_one_million_counters") else {
        return;
    };
    let key = [0x0123_4567, 0x89ab_cdef];
    let ctrs = counters(1_000_000);
    let got = ctx.philox_batch(&ctrs, key);
    assert_eq!(got.len(), ctrs.len());
    for (i, (ctr, g)) in ctrs.iter().zip(&got).enumerate() {
        let want = philox4x32_10(*ctr, key);
        assert_eq!(*g, want, "mismatch at counter {i}: {ctr:08x?}");
    }
}

#[test]
fn matches_cpu_across_submission_boundary() {
    let Some(ctx) = context_or_skip("matches_cpu_across_submission_boundary") else {
        return;
    };
    let key = [0xffff_ffff, 0x0000_0001];
    let ctrs = counters((1 << 22) + 1000);
    let got = ctx.philox_batch(&ctrs, key);
    assert_eq!(got.len(), ctrs.len());
    for (i, (ctr, g)) in ctrs.iter().zip(&got).enumerate() {
        assert_eq!(*g, philox4x32_10(*ctr, key), "mismatch at counter {i}");
    }
}

#[test]
fn empty_batch_returns_empty() {
    let Some(ctx) = context_or_skip("empty_batch_returns_empty") else {
        return;
    };
    assert!(ctx.philox_batch(&[], [0, 0]).is_empty());
}
