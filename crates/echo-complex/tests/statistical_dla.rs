//! Acceptance tests for diffusion-limited aggregation (DLA) fractal dimension.

use std::time::Instant;

use echo_complex::statistical::fractal::{box_counting_dimension, dla_2d, mass_radius_dimension};

fn largest_radius(cluster: &echo_complex::statistical::fractal::DlaCluster) -> f64 {
    cluster
        .positions
        .iter()
        .map(|&(x, y)| {
            let dx = x as f64 - cluster.center.0 as f64;
            let dy = y as f64 - cluster.center.1 as f64;
            (dx * dx + dy * dy).sqrt()
        })
        .fold(0.0_f64, f64::max)
}

#[test]
fn dla_cluster_has_fractal_dimension_about_1_71() {
    let n_particles = 3000;
    let seeds = [2024_u64, 2025, 2026];
    let start = Instant::now();
    let mut dims = Vec::new();
    for &seed in &seeds {
        let cluster = dla_2d(n_particles, seed).unwrap();
        assert_eq!(cluster.positions.len(), n_particles);
        let max_r = largest_radius(&cluster);
        let dim = mass_radius_dimension(&cluster, 8.0, max_r * 0.7)
            .unwrap()
            .into_scalar();
        println!("DLA seed={seed} n={n_particles}: r_max={max_r:.1}, D_mass={dim:.3}");
        dims.push(dim);
    }
    let elapsed = start.elapsed();
    let mean = dims.iter().sum::<f64>() / dims.len() as f64;
    println!("DLA {seeds:?}: mean D={mean:.4}, total time={elapsed:?}");
    assert!(
        (mean - 1.71).abs() < 0.05,
        "mean D={mean} (per-seed {dims:?})"
    );
    // Box counting is also provided; on this small lattice-aligned grid it is
    // finite and of order the expected fractal dimension.
    let cluster = dla_2d(1200, 77).unwrap();
    let dim_box = box_counting_dimension(&cluster, &[2, 4, 8, 16])
        .unwrap()
        .into_scalar();
    println!("DLA box-counting check (n=1200): D_box={dim_box:.3}");
    assert!(dim_box > 1.3 && dim_box < 1.9, "D_box={dim_box}");
}
