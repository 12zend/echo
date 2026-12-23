//! 潮汐変形と潮汐ロックの試験（PH-18-004 の T0・T1、PH-18-034 の T0・T1）。
//!
//! 期待値の出所：
//! - 潮汐加速度：Newton の式を軸上で直接評価した対称差分（展開を使わない）。誤差の次数は (R/d)²。
//! - W₂ の形：ニュートンの万有引力の Legendre 展開を数値で評価した残差。誤差の次数は R/d。
//! - 同期化の時間：ω > n の間は dω/dt = −K の定減速。数値積分（RK4）の結果と閉じた式を比べる。
//!
//! 試験用の値（出典は要確認、値は試験のためのもの）：
//! 地球の GM = 3.986004e14 m³ s⁻²、月の R = 1.7374e6 m、質量 7.342e22 kg、
//! C/(mR²) = 0.3935、k₂ = 0.024、Q = 37.5、地球–月の距離 3.844e8 m。

use echo_core::units::{Frequency, Length, Mass, Time};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::celestial::integrator::integrate_rk4;
use echo_cosmos::celestial::tidal::{
    lock_timescale, love_radial_displacement, surface_gravity, synchronous_rate,
    tidal_acceleration_difference, time_to_synchronous,
};

const GM_EARTH: f64 = 3.986_004e14; // 試験用
const R_MOON: f64 = 1.7374e6; // 試験用
const M_MOON: f64 = 7.342e22; // 試験用
const INERTIA_FACTOR_MOON: f64 = 0.3935; // 試験用
const K2_MOON: f64 = 0.024; // 試験用
const Q_MOON: f64 = 37.5; // 試験用
const DIST_EARTH_MOON: f64 = 3.844e8; // 試験用

/// 軸上の潮汐の差分の厳密な値（Newton の式を直接評価した、点 ±R の対称差分の半分）。
/// 近い側の加速度 GM/(d−R)² と遠い側の GM/(d+R)² の差の半分。
fn exact_axial_tidal(gm: f64, r: f64, d: f64) -> f64 {
    0.5 * gm * (1.0 / ((d - r) * (d - r)) - 1.0 / ((d + r) * (d + r)))
}

#[test]
fn tidal_acceleration_matches_newton_difference_with_second_order_error() {
    let gm = GravitationalParameter::from_m3_per_s2(GM_EARTH);
    let rel_err = |d: f64| {
        let r = Length::new(1000.0);
        let d = Length::new(d);
        let formula = tidal_acceleration_difference(gm, r, d).unwrap().value();
        let exact = exact_axial_tidal(GM_EARTH, r.value(), d.value());
        (formula / exact - 1.0).abs()
    };
    let e1 = rel_err(1.0e6);
    let e2 = rel_err(2.0e6);
    assert!(e1 > 1e-9, "error too small to measure: {e1}");
    // 相対誤差は (R/d)² に比例するので、距離を 2 倍にすると 4 分の 1 になる。
    let ratio = e1 / e2;
    assert!((3.5..4.5).contains(&ratio), "ratio {ratio}");
    // 地球–月の値の検算（2 G M R / d³ の大きさ）：約 1.1 × 10⁻⁶ m s⁻²（月の潮汐、地球表面）。
    let a_moon = tidal_acceleration_difference(
        GravitationalParameter::from_m3_per_s2(4.9028e12),
        Length::new(6.371e6),
        Length::new(DIST_EARTH_MOON),
    )
    .unwrap()
    .value();
    assert!((a_moon - 1.10e-6).abs() < 0.02e-6, "a_moon = {a_moon}");
}

#[test]
fn quadrupole_is_the_legendre_p2_term_of_the_newtonian_potential() {
    // GM/|P − x| を ψ の関数として数値で求め、monopole と dipole を引いて GM R²/d³ で割ると P₂(cos ψ) になる。
    let d = 3.844e8_f64;
    let residual = |r: f64, psi: f64| {
        let gm = 1.0;
        let x = [r * psi.sin(), r * psi.cos()];
        let p = [0.0, d];
        let dist = ((p[0] - x[0]).powi(2) + (p[1] - x[1]).powi(2)).sqrt();
        let monopole = gm / d;
        let dipole = gm * r * psi.cos() / (d * d);
        (gm / dist - monopole - dipole) / (gm * r * r / (d * d * d))
    };
    let p2 = |c: f64| 0.5 * (3.0 * c * c - 1.0);
    for &psi in &[0.3_f64, 1.0, 2.0] {
        let r1 = 1.0e5;
        let e1 = (residual(r1, psi) - p2(psi.cos())).abs();
        let e2 = (residual(0.5 * r1, psi) - p2(psi.cos())).abs();
        // 残差の誤差は l = 3 項で、R/d に比例する。半分にすると誤差は約 1/2。
        assert!(e1 < 1e-3, "psi {psi} e1 {e1}");
        let ratio = e1 / e2;
        assert!(
            (1.8..2.2).contains(&ratio),
            "order check psi {psi} ratio {ratio}"
        );
    }
}

#[test]
fn love_displacement_follows_p2_and_is_inward_at_the_equator() {
    let gm_moon = GravitationalParameter::from_m3_per_s2(4.9028e12); // 試験用
    let radius = Length::new(R_MOON);
    let d = Length::new(DIST_EARTH_MOON);
    let g = surface_gravity(
        GravitationalParameter::from_m3_per_s2(GM_EARTH),
        Length::new(6.371e6),
    );
    let h2 = 0.6; // 試験用
    let u0 = love_radial_displacement(h2, gm_moon, radius, d, g, 1.0)
        .unwrap()
        .value();
    let u_eq = love_radial_displacement(h2, gm_moon, radius, d, g, 0.0)
        .unwrap()
        .value();
    let u_30 = love_radial_displacement(h2, gm_moon, radius, d, g, 0.5_f64.sqrt())
        .unwrap()
        .value();
    // P₂(1) = 1、P₂(0) = −1/2、P₂(√½) = 1/4。
    assert!((u_eq / u0 + 0.5).abs() < 1e-12);
    assert!((u_30 / u0 - 0.25).abs() < 1e-12);
    // 潮汐の振幅（ψ = 0）の大きさは、ニュートンのポテンシャルの展開から直接求めた値と一致する。
    let direct = h2 * (gm_moon.m3_per_s2() * R_MOON * R_MOON / DIST_EARTH_MOON.powi(3)) / g.value();
    assert!((u0 / direct - 1.0).abs() < 1e-12);
}

#[test]
fn synchronous_rate_gives_the_moon_sidereal_period_within_one_percent() {
    let n = synchronous_rate(
        GravitationalParameter::from_m3_per_s2(GM_EARTH),
        Length::new(DIST_EARTH_MOON),
    )
    .value();
    let period_days = 2.0 * std::f64::consts::PI / n / 86_400.0;
    // 地球–月の平均距離から、月の恒星周期（約 27.32 日）と 1 % 以内で一致する。
    assert!(
        (period_days / 27.32 - 1.0).abs() < 0.01,
        "period {period_days} d"
    );
}

fn lock_time(q: f64, k2: f64, a: f64, omega: f64) -> Time {
    lock_timescale(
        Frequency::new(omega),
        Length::new(a),
        GravitationalParameter::from_m3_per_s2(GM_EARTH),
        Mass::new(M_MOON),
        Length::new(R_MOON),
        INERTIA_FACTOR_MOON,
        k2,
        q,
    )
    .unwrap()
}

#[test]
fn lock_timescale_scales_with_q_k2_and_a_to_the_sixth() {
    let base = lock_time(Q_MOON, K2_MOON, DIST_EARTH_MOON, 7.29e-5).value();
    // 散逸 Q に比例、Love 数 k₂ に反比例、距離の 6 乗に比例（Peale 1977 の依存性）。
    assert!(
        (lock_time(2.0 * Q_MOON, K2_MOON, DIST_EARTH_MOON, 7.29e-5).value() / base - 2.0).abs()
            < 1e-12
    );
    assert!(
        (lock_time(Q_MOON, 2.0 * K2_MOON, DIST_EARTH_MOON, 7.29e-5).value() / base - 0.5).abs()
            < 1e-12
    );
    assert!(
        (lock_time(Q_MOON, K2_MOON, 2.0 * DIST_EARTH_MOON, 7.29e-5).value() / base - 64.0).abs()
            < 1e-9
    );
}

#[test]
fn constant_torque_spin_down_reaches_sync_at_the_closed_form_time() {
    // ω > n の間は dω/dt = −K（K = ω / τ）。RK4 で数値積分して同期の時刻を求め、閉じた式と比べる。
    let omega0 = 7.29e-5;
    let a = DIST_EARTH_MOON;
    let n = synchronous_rate(
        GravitationalParameter::from_m3_per_s2(GM_EARTH),
        Length::new(a),
    )
    .value();
    let tau = lock_time(Q_MOON, K2_MOON, a, omega0);
    let k = omega0 / tau.value();
    let closed = time_to_synchronous(Frequency::new(omega0), Frequency::new(n), tau).value();

    // 刻み h で進め、ω が n を下回った歩で線形補間して同期時刻を求める。
    let h = closed / 2000.0;
    let f = |_t: f64, _y: &[f64; 1]| [-k];
    let mut y = [omega0];
    let mut t = 0.0;
    loop {
        let next = integrate_rk4(y, h, 1, &f);
        if next[0] <= n {
            let frac = (y[0] - n) / (y[0] - next[0]);
            t += frac * h;
            break;
        }
        y = next;
        t += h;
    }
    assert!(
        (t / closed - 1.0).abs() < 1e-9,
        "numeric {t} closed {closed}"
    );
    // 同期時間は τ（ω ≫ n）にほぼ等しい：比は 1 − n/ω。
    assert!((closed / tau.value() - (1.0 - n / omega0)).abs() < 1e-12);
    // 地球の自転（ω ≈ 7.29e-5 rad/s）は月の平均運動（n ≈ 2.65e-6 rad/s）の約 27 倍なので、
    // 補正 n/ω ≈ 0.036 は無視できない（τ の式は ω ≫ n の近似である）。
    assert!((n / omega0 - 0.0363).abs() < 5e-4, "n/omega {}", n / omega0);
}
