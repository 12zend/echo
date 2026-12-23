//! Tests for the dielectric-breakdown model and fractal dimension estimator.
//!
//! Terms: PH-09-025

use echo_atmos::thunderstorm::discharge::{DbmConfig, box_counting_dimension, grow_dbm};
use echo_atmos::thunderstorm::{ElectricPotential, ThunderstormError};
use echo_core::units::Length;

fn config(nx: usize, eta: f64, seed: u64) -> DbmConfig {
    let mut cfg = DbmConfig::new(
        nx,
        nx,
        Length::new(1.0),
        eta,
        seed,
        7,
        ElectricPotential::new(1.0),
    )
    .unwrap();
    cfg.tolerance = 1e-6;
    cfg.max_sweeps = 10_000;
    cfg.omega = 1.9;
    cfg
}

#[test]
fn box_counting_dimension_recovers_known_sets() {
    let mut square = Vec::new();
    for x in 0..20 {
        for y in 0..20 {
            square.push((x, y));
        }
    }
    let d2 = box_counting_dimension(&square, &[1, 2, 4, 5]).unwrap();
    assert!((d2 - 2.0).abs() < 1e-10, "square dimension = {d2}");

    let line: Vec<(usize, usize)> = (0..40).map(|x| (x, 0)).collect();
    let d1 = box_counting_dimension(&line, &[1, 2, 4, 8]).unwrap();
    assert!((d1 - 1.0).abs() < 1e-10, "line dimension = {d1}");

    assert!(matches!(
        box_counting_dimension(&line, &[1]),
        Err(ThunderstormError::Degenerate(_))
    ));
}

#[test]
fn dbm_is_deterministic_and_eta_changes_compactness() {
    let cfg_e0 = config(41, 0.0, 12345);
    let tree_a = grow_dbm(&cfg_e0, 110).unwrap();
    let tree_b = grow_dbm(&cfg_e0, 110).unwrap();
    assert_eq!(tree_a.sites(), tree_b.sites());
    assert_eq!(tree_a.sites().len(), 110);

    let cfg_e1 = config(41, 1.0, 12345);
    let tree_dla = grow_dbm(&cfg_e1, 110).unwrap();
    assert_ne!(tree_a.sites(), tree_dla.sites());

    // A different seed must change the η = 1 tree (it is not degenerate).
    let cfg_other = config(41, 1.0, 54321);
    let tree_other = grow_dbm(&cfg_other, 110).unwrap();
    assert_ne!(tree_dla.sites(), tree_other.sites());

    // η = 0 is the compact Eden cluster: R_g is close to the compact-disk value
    // sqrt(N / (2 pi)) within the lattice factor.
    let rg_eden = tree_a.radius_of_gyration().unwrap();
    let rg_dla = tree_dla.radius_of_gyration().unwrap();
    println!("quick DBM: R_g(eta=0) = {rg_eden:.4}, R_g(eta=1) = {rg_dla:.4}");
    let compact = (110.0 / (2.0 * std::f64::consts::PI)).sqrt();
    assert!(
        rg_eden > 0.6 * compact && rg_eden < 1.5 * compact,
        "Eden R_g = {rg_eden}, compact disk value = {compact}"
    );
    // The η = 1 tree is more spread out than Eden at the same site count.
    let rg_dla = tree_dla.radius_of_gyration().unwrap();
    assert!(
        rg_dla > rg_eden * 1.1,
        "expected DLA to be less compact: R_g Eden {rg_eden}, DLA {rg_dla}"
    );
}

#[test]
fn dbm_rejects_invalid_parameters() {
    assert!(matches!(
        DbmConfig::new(
            3,
            5,
            Length::new(1.0),
            1.0,
            0,
            0,
            ElectricPotential::new(1.0)
        ),
        Err(ThunderstormError::Degenerate(_))
    ));
    assert!(matches!(
        DbmConfig::new(
            10,
            10,
            Length::new(1.0),
            -0.5,
            0,
            0,
            ElectricPotential::new(1.0)
        ),
        Err(ThunderstormError::InvalidInput(_))
    ));
    assert!(matches!(
        DbmConfig::new(
            10,
            10,
            Length::new(1.0),
            1.0,
            0,
            0,
            ElectricPotential::new(-1.0)
        ),
        Err(ThunderstormError::InvalidInput(_))
    ));
    assert!(matches!(
        grow_dbm(&config(11, 1.0, 1), 0),
        Err(ThunderstormError::InvalidInput(_))
    ));
}

/// Statistical fractal-dimension test for η = 1. This is long and marked
/// `#[ignore]`; run once with `--ignored`.
///
/// The dimension is measured from the mass-radius scaling of the radius of
/// gyration along one growth trajectory (prefixes of the same deterministic
/// tree at many sizes `40 <= N <= 400`), which reduces the finite-size bias of
/// small-cluster box counting. The quoted spread is over seeds.
///
/// Terms: PH-09-025
#[test]
#[ignore]
fn dbm_eta_one_has_dla_fractal_dimension() {
    let n = 101;
    let max_sites = 400;
    let min_n = 40;
    let step = 8;
    let seeds = [1_u64, 2, 3, 4];
    let mut dims = Vec::new();
    for seed in seeds {
        let tree = grow_dbm(&config(n, 1.0, seed), max_sites).unwrap();
        assert_eq!(tree.sites().len(), max_sites);
        let mut ln_n = Vec::new();
        let mut ln_rg = Vec::new();
        for count in (min_n..=max_sites).step_by(step) {
            let prefix = &tree.sites()[..count];
            let m = count as f64;
            let cx = prefix.iter().map(|s| s.0 as f64).sum::<f64>() / m;
            let cy = prefix.iter().map(|s| s.1 as f64).sum::<f64>() / m;
            let rg2 = prefix
                .iter()
                .map(|&(x, y)| (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2))
                .sum::<f64>()
                / m;
            ln_n.push(m.ln());
            ln_rg.push(0.5 * rg2.ln());
        }
        let points = ln_n.len() as f64;
        let mean_x = ln_n.iter().sum::<f64>() / points;
        let mean_y = ln_rg.iter().sum::<f64>() / points;
        let num: f64 = ln_n
            .iter()
            .zip(&ln_rg)
            .map(|(x, y)| (x - mean_x) * (y - mean_y))
            .sum();
        let den: f64 = ln_n.iter().map(|x| (x - mean_x).powi(2)).sum();
        let exponent = num / den;
        dims.push(1.0 / exponent);
    }
    let mean = dims.iter().sum::<f64>() / dims.len() as f64;
    let variance = dims.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (dims.len() - 1) as f64;
    let std = variance.sqrt();
    let stderr = std / (dims.len() as f64).sqrt();
    println!(
        "DLA mass-radius dimension: mean = {mean:.4}, std = {std:.4}, stderr = {stderr:.4}, dims = {dims:?} (grid {n}, N = {min_n}..{max_sites})"
    );
    // Published 2D DLA dimension is about 1.71; require the measured mean near
    // it and report the spread.
    assert!(
        (1.62..1.80).contains(&mean),
        "mean dimension {mean} (std {std}) from seeds {seeds:?}, dims {dims:?}"
    );
}

/// Compactness check for η = 0 over a larger cluster; long, `#[ignore]`.
///
/// Terms: PH-09-025
#[test]
#[ignore]
fn dbm_eta_zero_is_compact_larger_cluster() {
    let tree = grow_dbm(&config(121, 0.0, 99), 900).unwrap();
    let rg = tree.radius_of_gyration().unwrap();
    let compact = (900.0 / (2.0 * std::f64::consts::PI)).sqrt();
    println!("Eden R_g = {rg:.3}, compact disk value = {compact:.3}");
    assert!(rg < 1.25 * compact && rg > 0.75 * compact);
}
