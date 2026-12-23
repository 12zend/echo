//! ゼロ速度曲線の試験（PH-18-036 の補助）。
//!
//! 期待値の出所：L1 の位置を、Ω の x 偏微分の根として別の二分法で求める（zvc.rs の根の探索とは独立）。
//! L1 は二天体の間の Ω の最大点（x 軸上）なので、`C = 2Ω(L1)` が臨界値。
//! 許される領域は `2Ω ≥ C`。したがって、
//! - C が臨界値より小さいと、二天体の間に境界（ZVC）はなく、領域は開いている。
//! - C が臨界値より大きいと、L1 の近傍で二つの境界が現れ、領域は閉じている。
//!
//! 試験用の質量比 μ = 0.01215（地球と月の質量比の概略値、要確認）。

use echo_cosmos::celestial::zvc::zvc_roots_on_x_axis;
use echo_cosmos::tides::cr3bp::effective_potential;

fn omega(mu: f64, x: f64) -> f64 {
    effective_potential(mu, [x, 0.0, 0.0]).unwrap()
}

const MU: f64 = 0.01215; // 試験用

/// L1 の位置：二天体の間で Ω_x = 0 の根（二分法、zvc.rs とは独立な実装）。
fn l1_position(mu: f64) -> f64 {
    let omega_x = |x: f64| {
        let d1 = x + mu;
        let d2 = x - 1.0 + mu;
        x - (1.0 - mu) * d1 / d1.abs().powi(3) - mu * d2 / d2.abs().powi(3)
    };
    let mut lo = -mu + 1e-9;
    let mut hi = 1.0 - mu - 1e-9;
    assert!(omega_x(lo) < 0.0 && omega_x(hi) > 0.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if omega_x(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn just_above_c_l1_the_boundary_pair_straddles_l1() {
    let l1 = l1_position(MU);
    let c_l1 = 2.0 * omega(MU, l1);
    let c = c_l1 + 1e-6;
    let roots = zvc_roots_on_x_axis(MU, c).unwrap();
    let between: Vec<f64> = roots
        .iter()
        .cloned()
        .filter(|x| *x > -MU && *x < 1.0 - MU)
        .collect();
    assert_eq!(between.len(), 2, "roots {roots:?}");
    // 二根は L1 の両側にあり、2Ω = C を満たす。
    assert!(between[0] < l1 && l1 < between[1]);
    for x in &between {
        assert!((x - l1).abs() < 0.01, "root {x} far from L1 {l1}");
        assert!((2.0 * omega(MU, *x) - c).abs() < 1e-9);
    }
}

#[test]
fn below_c_l1_there_is_no_boundary_between_the_primaries() {
    let l1 = l1_position(MU);
    let c_l1 = 2.0 * omega(MU, l1);
    let roots = zvc_roots_on_x_axis(MU, c_l1 - 1e-3).unwrap();
    let between: Vec<f64> = roots
        .iter()
        .cloned()
        .filter(|x| *x > -MU && *x < 1.0 - MU)
        .collect();
    assert!(between.is_empty(), "roots {roots:?}");
    // 外側には境界が二つずつある（二天体の外）。
    assert!(roots.len() >= 2);
}

#[test]
fn zvc_roots_are_on_the_level_set_outside_the_primaries() {
    let c = 3.1;
    let roots = zvc_roots_on_x_axis(MU, c).unwrap();
    assert!(!roots.is_empty());
    for x in &roots {
        assert!((2.0 * omega(MU, *x) - c).abs() < 1e-9);
    }
}

#[test]
fn rejects_mass_ratio_outside_the_range() {
    assert!(zvc_roots_on_x_axis(0.0, 3.0).is_err());
    assert!(zvc_roots_on_x_axis(0.6, 3.0).is_err());
}
