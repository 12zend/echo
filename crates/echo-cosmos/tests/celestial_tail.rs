//! 彗星の塵の尾の試験（PH-18-040）。
//!
//! 期待値の出所：
//! - 独立なケプラー解：塵の初期状態（位置と速度）から、軌道要素を逆算し（試験内の式、h、e、ν、E の定義）、
//!   `KeplerElements::state_at` で GM(1 − β) の解析解を求める。数値積分（RK4）とは別の経路。
//! - 短い尾の放物線：相対変位 `½ β GM/r² t²`（外向き）。同じ放出の β = 0 の塵との差から求める。
//! - β = 0 の塵：核と同じ軌道（核の解析解）。
//!
//! 試験用の値（単位は AU と年、GM = 4π² AU³ yr⁻²）：核の a = 3 AU、e = 0.6、i = 0.3 rad、
//! β = 0.3。近日点は時刻 0。

use echo_core::units::{Length, Time};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::celestial::tail::{Comet, dust_position, propagate_dust, synchrone, syndyne};
use echo_cosmos::kepler::KeplerElements;

const PI: f64 = std::f64::consts::PI;
const GM_SUN: f64 = 4.0 * PI * PI; // 試験用

fn comet() -> Comet {
    Comet {
        gm: GravitationalParameter::from_m3_per_s2(GM_SUN),
        orbit: KeplerElements {
            semi_major_axis: Length::new(3.0),
            eccentricity: 0.6,
            inclination_rad: 0.3,
            node_rad: 0.5,
            arg_periapsis_rad: 1.0,
            mean_anomaly_epoch_rad: 0.0,
            epoch: Time::new(0.0),
        },
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// 状態（r, v）から軌道要素を逆算する（試験内の独立な式）。時刻 `epoch` での平均近点角 M を返す。
fn elements_from_state(mu: f64, r: [f64; 3], v: [f64; 3], epoch: f64) -> KeplerElements {
    let rn = dot(r, r).sqrt();
    let energy = 0.5 * dot(v, v) - mu / rn;
    let a = -mu / (2.0 * energy);
    let h = cross(r, v);
    let hn = dot(h, h).sqrt();
    let vh = cross(v, h);
    let e_vec = [
        vh[0] / mu - r[0] / rn,
        vh[1] / mu - r[1] / rn,
        vh[2] / mu - r[2] / rn,
    ];
    let e = dot(e_vec, e_vec).sqrt();
    let inc = (h[2] / hn).acos();
    // 昇交点ベクトル ẑ × h = (−h_y, h_x, 0)。
    let node_vec = [-h[1], h[0], 0.0];
    let nn = dot(node_vec, node_vec).sqrt();
    let node = h[0].atan2(-h[1]);
    let mut argp = (dot(node_vec, e_vec) / (nn * e)).clamp(-1.0, 1.0).acos();
    if e_vec[2] < 0.0 {
        argp = 2.0 * PI - argp;
    }
    let mut nu = (dot(e_vec, r) / (e * rn)).clamp(-1.0, 1.0).acos();
    if dot(r, v) < 0.0 {
        nu = 2.0 * PI - nu;
    }
    let big_e =
        2.0 * ((1.0 - e).sqrt() * (0.5 * nu).sin()).atan2((1.0 + e).sqrt() * (0.5 * nu).cos());
    let m0 = big_e - e * big_e.sin();
    KeplerElements {
        semi_major_axis: Length::new(a),
        eccentricity: e,
        inclination_rad: inc,
        node_rad: node,
        arg_periapsis_rad: argp,
        mean_anomaly_epoch_rad: m0,
        epoch: Time::new(epoch),
    }
}

#[test]
fn syndyne_points_match_the_independent_kepler_solution_with_gm_one_minus_beta() {
    // β = 0.3 では τ = −0.2 の塵が非束縛（双曲線）になるので、束縛な β = 0.1 で比べる。
    // 非束縛の場合は楕円の逆算が適用できない（試験の範囲の外）。
    let c = comet();
    let beta = 0.1;
    let mu_eff = GM_SUN * (1.0 - beta);
    let taus = [-0.6, -0.2, 0.1, 0.45];
    let t = 1.3;
    let curve = syndyne(&c, beta, &taus, t, 4000).unwrap();
    for (tau, p) in taus.iter().zip(curve.iter()) {
        let (r0, v0) = c.state(*tau).unwrap();
        let el = elements_from_state(mu_eff, r0, v0, *tau);
        let exact = el
            .state_at(GravitationalParameter::from_m3_per_s2(mu_eff), Time::new(t))
            .unwrap();
        let ex = exact.position.map(|x| x.value());
        let err = ((p[0] - ex[0]).powi(2) + (p[1] - ex[1]).powi(2) + (p[2] - ex[2]).powi(2)).sqrt();
        eprintln!("tau {tau}: |dust - kepler| = {err:e} AU");
        assert!(err < 1e-7, "tau {tau}: error {err}");
    }
}

#[test]
fn short_tail_follows_the_half_beta_gm_over_r_squared_parabola() {
    // 同じ放出の β と β = 0 の塵の差は、短い時間で ½ β GM / r² t² の外向きの変位になる。
    let c = comet();
    let beta = 0.3;
    let tau = -0.3;
    let (r0, _) = c.state(tau).unwrap();
    let r = dot(r0, r0).sqrt();
    let rhat = [r0[0] / r, r0[1] / r, r0[2] / r];
    let err = |t_span: f64| {
        let p = dust_position(&c, beta, tau, 0.0, [1.0, 0.0, 0.0], tau + t_span, 2000).unwrap();
        let p0 = dust_position(&c, 0.0, tau, 0.0, [1.0, 0.0, 0.0], tau + t_span, 2000).unwrap();
        let rel = [p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]];
        let expected_mag = 0.5 * beta * GM_SUN / (r * r) * t_span * t_span;
        let expected = [
            expected_mag * rhat[0],
            expected_mag * rhat[1],
            expected_mag * rhat[2],
        ];
        let diff = ((rel[0] - expected[0]).powi(2)
            + (rel[1] - expected[1]).powi(2)
            + (rel[2] - expected[2]).powi(2))
        .sqrt();
        (diff / expected_mag, dot(rel, rhat) > 0.0)
    };
    let (e1, out1) = err(0.02);
    let (e2, out2) = err(0.01);
    eprintln!("parabola: relative error at t=0.02: {e1:e}, at 0.01: {e2:e}");
    assert!(out1 && out2, "relative displacement is not outward");
    // 相対誤差は t に比例する（次数 1）。
    let ratio = e1 / e2;
    assert!((1.8..2.2).contains(&ratio), "order ratio {ratio}");
    assert!(e2 < 0.05);
}

#[test]
fn beta_zero_synchrone_stays_on_the_comet_orbit() {
    let c = comet();
    let t = 0.7;
    let pts = synchrone(&c, -0.4, &[0.0], t, 4000).unwrap();
    let (rc, _) = c.state(t).unwrap();
    for k in 0..3 {
        assert!((pts[0][k] - rc[k]).abs() < 1e-7, "axis {k}");
    }
}

#[test]
fn propagate_dust_is_exact_for_beta_one_and_zero_force() {
    let (p, v) = propagate_dust(GM_SUN, 1.0, [1.0, 0.2, -0.1], [0.3, -0.5, 0.1], 2.0, 100).unwrap();
    assert!((p[0] - (1.0 + 0.3 * 2.0)).abs() < 1e-12);
    assert!((p[1] - (0.2 - 0.5 * 2.0)).abs() < 1e-12);
    assert!((v[2] - 0.1).abs() < 1e-14);
}
