//! Steady 1-D premixed flame with a one-step reaction: ZFK limit, grid convergence,
//! prefactor scaling and the heat-release balance.
//!
//! Reference values are independent of the solver:
//! - the ZFK flame speed `√(2A)/β` from the integral `S² = 2 ∫ ω dθ` (Zeldovich–Frank-Kamenetskii),
//! - the prefactor scaling `S ∝ √A` at leading order,
//! - the balance `∫ ω dx = S` (fuel consumed equals the enthalpy flux, unity Lewis number).
//!
//! The unit-ZFK normalization `A = β²/2` keeps the background rate `A e^{−β}` at the unburned
//! temperature small only for large β. The tests therefore use `β ≥ 12` (the background is then
//! below 1e-4 of the flame speed). At `β ≤ 4` the solver finds a branch dominated by that
//! background, which is not the flame, and the tests must not use those values.
//!
//! Terms: PH-12-002

use echo_chem::combustion::premixed::flame1d::{
    FlameGrid, FlameProfile, heat_release_integral, initial_profile, solve,
};
use echo_chem::combustion::premixed::reaction::OneStepReaction;

/// Half width of the domain in flame-thickness units.
const HALF_WIDTH: f64 = 20.0;

/// Solves a sequence of Zeldovich numbers on one grid, reusing each profile as the next guess.
fn continuation(
    betas: &[f64],
    grid: &FlameGrid,
    prefactor_of: impl Fn(f64) -> f64,
) -> FlameProfile {
    let mut guess = initial_profile(grid);
    let mut last = None;
    for &beta in betas {
        let reaction = OneStepReaction::new(beta, prefactor_of(beta)).expect("valid reaction");
        let profile = solve(&reaction, grid, &guess).expect("Newton converges");
        guess = profile.theta.clone();
        last = Some(profile);
    }
    last.expect("at least one beta")
}

fn unit_zfk(beta: f64) -> f64 {
    0.5 * beta * beta
}

#[test]
fn speed_approaches_zfk_limit_with_first_order_error_in_inverse_beta() {
    let grid = FlameGrid {
        half_width: HALF_WIDTH,
        cells: 20480,
    };
    let betas = [8.0, 12.0, 16.0, 24.0, 32.0, 48.0];
    let mut guess = initial_profile(&grid);
    let mut errors = Vec::new();
    for &beta in &betas {
        let reaction = OneStepReaction::with_unit_zfk_speed(beta).expect("valid");
        let profile = solve(&reaction, &grid, &guess).expect("converges");
        guess = profile.theta.clone();
        let zfk = reaction.zfk_speed();
        assert!((zfk - 1.0).abs() < 1e-12, "unit ZFK speed by construction");
        errors.push((beta, (profile.speed / zfk - 1.0).abs()));
    }
    println!("ZFK relative errors (beta, error): {errors:?}");
    let e12 = errors[1].1;
    let e16 = errors[2].1;
    let e24 = errors[3].1;
    let e32 = errors[4].1;
    let e48 = errors[5].1;
    assert!(
        e48 < e32 && e32 < e24 && e24 < e16 && e16 < e12,
        "error must decrease with beta"
    );
    // The error is c/β + d/β² with c ≈ 1.3 (fitted); the ratio tends to 2 as β grows.
    let r16_32 = e16 / e32;
    assert!(
        (1.6..=2.5).contains(&r16_32),
        "order check 16->32: ratio {r16_32}"
    );
    // beta * error stays bounded: the leading correction is O(1/β), not larger.
    assert!(
        e16 * 16.0 < 2.0 && e48 * 48.0 < 2.0,
        "beta * error must stay bounded"
    );
    assert!(e32 < 0.05, "error at beta = 32 is {e32}");
}

#[test]
fn speed_scales_with_sqrt_of_prefactor() {
    // At leading order S = √(2A)/β, so halving A divides S by √2.
    let grid = FlameGrid {
        half_width: HALF_WIDTH,
        cells: 10240,
    };
    let betas = [8.0, 12.0, 16.0];
    let full = continuation(&betas, &grid, unit_zfk);
    let half = continuation(&betas, &grid, |b| 0.5 * unit_zfk(b));
    let ratio = full.speed / half.speed;
    let expected = 2.0_f64.sqrt();
    println!("S(A)/S(A/2) = {ratio}");
    assert!(
        (ratio / expected - 1.0).abs() < 0.03,
        "S(A)/S(A/2) = {ratio}, expected √2 = {expected}"
    );
}

#[test]
fn grid_refinement_is_second_order() {
    // beta = 12: the reaction layer has width ~1/β, so the grids below resolve it with
    // roughly 2 to 16 cells, moving into the asymptotic range of the second-order scheme.
    let speeds: Vec<f64> = [2560_usize, 5120, 10240, 20480]
        .iter()
        .map(|&cells| {
            let grid = FlameGrid {
                half_width: HALF_WIDTH,
                cells,
            };
            continuation(&[8.0, 12.0], &grid, unit_zfk).speed
        })
        .collect();
    println!("speeds on refinement (2560..20480 cells): {speeds:?}");
    let d1 = speeds[0] - speeds[1];
    let d2 = speeds[1] - speeds[2];
    let d3 = speeds[2] - speeds[3];
    let r1 = d1 / d2;
    let r2 = d2 / d3;
    println!("difference ratios {r1} {r2}");
    assert!((3.0..=5.0).contains(&r1), "difference ratio {r1}");
    assert!((3.0..=5.0).contains(&r2), "difference ratio {r2}");
}

#[test]
fn heat_release_balances_flame_speed() {
    // For unity Lewis number: ∫ ω dx = S (θ' vanishes at both ends).
    let grid = FlameGrid {
        half_width: HALF_WIDTH,
        cells: 10240,
    };
    let beta = 12.0;
    let profile = continuation(&[8.0, 12.0], &grid, unit_zfk);
    let reaction = OneStepReaction::new(beta, unit_zfk(beta)).expect("valid");
    let released = heat_release_integral(&reaction, &profile);
    let rel = (released / profile.speed - 1.0).abs();
    println!(
        "heat release {released}, speed {}, relative mismatch {rel}",
        profile.speed
    );
    assert!(rel < 1e-3, "balance mismatch {rel}");
}

#[test]
fn profile_is_monotone_from_unburned_to_burned() {
    let grid = FlameGrid {
        half_width: HALF_WIDTH,
        cells: 5120,
    };
    let profile = continuation(&[8.0, 12.0], &grid, unit_zfk);
    assert!(profile.theta[0].abs() < 1e-12);
    assert!((profile.theta[grid.cells] - 1.0).abs() < 1e-12);
    for w in profile.theta.windows(2) {
        assert!(w[1] >= w[0] - 1e-12, "profile must not decrease");
    }
    assert!(
        (profile.theta[grid.cells / 2] - 0.5).abs() < 1e-9,
        "pin at the centre"
    );
}
