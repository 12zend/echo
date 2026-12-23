//! 惑星の環の試験（PH-18-039）。
//!
//! 期待値の出所：
//! - 剛体のロッシュ限界：衛星表面での、Newton の式の厳密な潮汐差 `GM_p (1/(d−s)² − 1/d²)` と
//!   自己重力 `(4/3) π G ρ_s s` の釣り合いを二分法で解く（展開を使わない）。s/d → 0 で導出式に収束する。
//! - 透過：光学的厚さ τ の一様な層の放射輸送方程式 `dI/dτ = −I/μ` を RK4 で積分した値（exp(−τ/μ) と比べる）。
//!
//! 試験用の値：惑星の半径 R = 1、密度 ρ_p = 1000、衛星の密度 ρ_s = 900（G = 1 の無次元単位、試験用）。

use echo_core::units::{Density, Length};
use echo_cosmos::celestial::integrator::integrate_rk4;
use echo_cosmos::celestial::rings::{RingBand, optical_depth_at, rigid_roche_limit, transmission};

const PI: f64 = std::f64::consts::PI;

/// 剛体のロッシュ限界を、Newton の厳密な式の釣り合いから二分法で求める（G = 1）。
fn roche_by_bisection(r: f64, rho_p: f64, rho_s: f64, s: f64) -> f64 {
    let gm_p = 4.0 / 3.0 * PI * r * r * r * rho_p;
    let self_gravity = 4.0 / 3.0 * PI * rho_s * s;
    // 衛星の表面（中心から s）での、中心に対する潮汐加速度（Newton の式を直接評価）。
    let f = |d: f64| gm_p * (1.0 / ((d - s) * (d - s)) - 1.0 / (d * d)) - self_gravity;
    let mut lo = 1.0001 * s + r; // 惑星の表面の外側
    let mut hi = 100.0 * r;
    assert!(f(lo) > 0.0 && f(hi) < 0.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            lo = mid; // 潮汐が勝つのは内側（d が小さい側）
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn rigid_roche_limit_matches_the_exact_balance_in_the_small_satellite_limit() {
    let (r, rho_p, rho_s) = (1.0, 1000.0, 900.0); // 試験用、G = 1
    let derived = rigid_roche_limit(Length::new(r), Density::new(rho_p), Density::new(rho_s))
        .unwrap()
        .value();
    // 導出式 d = 2^{1/3} R (ρ_p/ρ_s)^{1/3}。
    assert!((derived / (2.0_f64.cbrt() * (rho_p / rho_s).cbrt() * r) - 1.0).abs() < 1e-12);

    // 厳密な釣り合いの解との比は、s/d に比例して 1 に近づく（次数 1）。
    let err = |s: f64| (roche_by_bisection(r, rho_p, rho_s, s) / derived - 1.0).abs();
    let e1 = err(1e-3);
    let e2 = err(5e-4);
    assert!(e1 > 1e-7, "error too small: {e1}");
    let ratio = e1 / e2;
    assert!((1.8..2.2).contains(&ratio), "order check ratio {ratio}");
    assert!(err(1e-5) < 1e-4);
}

#[test]
fn transmission_matches_radiative_transfer_integration_with_first_order_error() {
    // dI/dτ = −I/μ を RK4 で積分し、exp(−τ/μ) と比べる。RK4 の誤差は非常に小さいので、
    // 誤差を見るため、刻みを粗くした別の数値解（オイラー法）の誤差の次数 1 を確かめる。
    let tau = 2.0;
    let mu = 0.5;
    let exact = transmission(tau, mu).unwrap();
    let rk = integrate_rk4([1.0], tau, 200, &|_t: f64, y: &[f64; 1]| [-y[0] / mu])[0];
    // RK4 の大域誤差（刻み 0.01、4 次）は 1e-9 程度。
    assert!(
        (rk - exact).abs() < 1e-8,
        "rk4 vs closed form: {rk} vs {exact}"
    );

    let euler = |n: usize| {
        let h = tau / n as f64;
        let mut i = 1.0;
        for _ in 0..n {
            i += h * (-i / mu);
        }
        (i - exact).abs()
    };
    let e1 = euler(200);
    let e2 = euler(400);
    let ratio = e1 / e2;
    assert!((1.8..2.2).contains(&ratio), "Euler order ratio {ratio}");
}

#[test]
fn gap_between_bands_is_transparent_and_overlaps_add() {
    let bands = [
        RingBand {
            inner: Length::new(1.2),
            outer: Length::new(1.5),
            tau: 0.3,
        }, // 試験用
        RingBand {
            inner: Length::new(1.7),
            outer: Length::new(2.0),
            tau: 0.5,
        }, // 試験用
    ];
    assert_eq!(optical_depth_at(&bands, Length::new(1.6)), 0.0);
    assert!((optical_depth_at(&bands, Length::new(1.3)) - 0.3).abs() < 1e-15);
    let overlapping = [
        bands[0],
        RingBand {
            inner: Length::new(1.4),
            outer: Length::new(1.6),
            tau: 0.1,
        },
    ];
    assert!((optical_depth_at(&overlapping, Length::new(1.45)) - 0.4).abs() < 1e-15);
}
