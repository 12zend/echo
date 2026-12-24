//! Blasius boundary layer: wall curvature and boundary-layer thickness.
//!
//! Reference values (independent of the implementation, from the similarity equation
//! f''' + ½ f f'' = 0 with η = y √(U/(ν x)), f'(∞) = 1):
//! - f''(0) = 0.33206 (Blasius 1908, tabulated; Schlichting, Boundary-Layer Theory).
//!   It gives C_f = 2 f''(0) / √Re_x = 0.664 / √Re_x.
//! - η₉₉ ≈ 4.91, i.e. δ99 = 4.91 x / √Re_x (same source).
//!
//! Terms: PH-05-008

use echo_fluid::wake::blasius;

#[test]
fn wall_curvature_matches_the_tabulated_blasius_value() {
    let s = blasius::wall_curvature(10.0, 20_000);
    eprintln!("Blasius f''(0) = {s:.7} (tabulated 0.33206)");
    assert!((s - 0.33206).abs() < 2e-5, "f''(0) = {s}");
}

#[test]
fn wall_curvature_is_insensitive_to_the_step_count() {
    // RK4 is fourth order; at N = 5000 the step error is already below the bisection tolerance.
    let fine = blasius::wall_curvature(10.0, 40_000);
    let coarse = blasius::wall_curvature(10.0, 5_000);
    let e_coarse = (coarse - fine).abs();
    eprintln!("f''(0) step error at N=5000: {e_coarse:.3e}");
    assert!(e_coarse < 1e-5, "coarse error {e_coarse}");
}

#[test]
fn boundary_layer_thickness_is_4_91_in_similarity_units() {
    let p = blasius::solve(10.0, 20_000);
    let eta99 = p.eta_at_ratio(0.99).expect("profile reaches 0.99");
    eprintln!("eta_99 = {eta99:.4}");
    assert!((eta99 - 4.91).abs() < 0.01, "eta_99 = {eta99}");
}

#[test]
fn profile_satisfies_the_far_field_and_wall_conditions() {
    let p = blasius::solve(10.0, 20_000);
    assert!(p.f[0].abs() < 1e-12 && p.fp[0].abs() < 1e-12);
    assert!((p.fp.last().copied().unwrap_or(0.0) - 1.0).abs() < 1e-6);
    // Far from the plate f(η) ≈ η − β with β = 1.7208 (Blasius; Howarth 1938 tables).
    let n = p.eta.len() - 1;
    let beta = p.eta[n] - p.f[n];
    eprintln!("beta = {beta:.5} (tabulated 1.7208)");
    assert!((beta - 1.7208).abs() < 1e-3, "beta {beta}");
}
