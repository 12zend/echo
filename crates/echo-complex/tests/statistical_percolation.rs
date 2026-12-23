//! Acceptance tests for 2D square-lattice bond percolation (p_c = 1/2).

use echo_complex::statistical::percolation::{
    UnionFind, bond_spanning_probability_2d, estimate_bond_threshold_2d, site_clusters_2d,
};
use echo_core::units::Dimensionless;

#[test]
fn union_find_basics() {
    let mut uf = UnionFind::new(6);
    assert_eq!(uf.component_count(), 6);
    assert!(uf.union(0, 1));
    assert!(uf.union(2, 3));
    assert!(!uf.union(1, 0));
    assert!(uf.connected(0, 1));
    assert!(!uf.connected(0, 2));
    assert!(uf.union(3, 0));
    assert_eq!(uf.component_count(), 3);
}

#[test]
fn square_bond_spanning_probability_at_half_is_one_half() {
    // Self-duality of the square lattice: with free boundaries the probability
    // of a left-right open crossing at p = 1/2 is 1/2 (Kesten 1980, unverified
    // original). Monte Carlo error at N=2000 is ~0.011.
    let l = 32;
    let samples = 2000;
    let p_half = bond_spanning_probability_2d(l, Dimensionless::new(0.5), samples, 77)
        .unwrap()
        .into_scalar();
    let p_low = bond_spanning_probability_2d(l, Dimensionless::new(0.3), samples, 78)
        .unwrap()
        .into_scalar();
    let p_high = bond_spanning_probability_2d(l, Dimensionless::new(0.7), samples, 79)
        .unwrap()
        .into_scalar();
    println!("L={l}: P(span|p=0.5)={p_half:.4}, P(p=0.3)={p_low:.4}, P(p=0.7)={p_high:.4}");
    assert!((p_half - 0.5).abs() < 0.04, "P(span|p=0.5)={p_half}");
    assert!(p_low < 0.02, "P(p=0.3)={p_low}");
    assert!(p_high > 0.98, "P(p=0.7)={p_high}");
}

#[test]
fn finite_size_bond_threshold_converges_to_one_half() {
    let mut previous: f64 = 0.0;
    for &(l, samples) in &[(24_usize, 300_u32), (48, 300)] {
        let pc = estimate_bond_threshold_2d(l, samples, 1234 + l as u64)
            .unwrap()
            .into_scalar();
        println!("L={l}: p_c(L)={pc:.5}");
        assert!(
            (pc - 0.5).abs() < 0.012,
            "L={l}: p_c(L)={pc}, expected close to 0.5"
        );
        if previous > 0.0 {
            // The finite-size shift should shrink as L grows.
            assert!((pc - 0.5).abs() <= (previous - 0.5).abs() + 0.004);
        }
        previous = pc;
    }
}

#[test]
fn site_clusters_are_consistent() {
    let l = 40;
    let clusters = site_clusters_2d(l, Dimensionless::new(0.5927), 999).unwrap();
    let total: u32 = clusters.sizes.iter().sum();
    assert_eq!(
        total as usize,
        clusters.labels.iter().filter(|&&v| v > 0).count()
    );
    for (i, &lab) in clusters.labels.iter().enumerate() {
        if lab > 0 {
            let y = i / l;
            let x = i % l;
            // Label must match a neighbour if present (4-neighbour connectivity).
            let mut ok = true;
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < l && ny < l {
                    let nl = clusters.labels[ny * l + nx];
                    if nl == lab {
                        ok = true;
                    }
                }
            }
            assert!(ok);
        }
    }
}
