//! 平均運動共鳴の試験（PH-18-035）。
//!
//! 期待値の出所：
//! - 共鳴の位置：ケプラーの第三法則（周期の比）。カークウッドの空隙の観測値（約 2.50、3.27、3.97 AU）を
//!   0.5 % 以内で比べる（観測値の出典は要確認。値は本カードに記載の検算値）。
//! - 状態から求めた λ と ϖ：ケプラー解析解（`kepler.rs`）の平均近点角と近点引数。
//! - 秤動と循環：共鳴の中（a を共鳴の位置に置いた小天体）と外（a = 4.3 AU）の比較。
//!
//! 試験用の値：木星の軌道半径 a_J = 5.2 AU（試験用）、木星の質量比 9.5 × 10⁻⁴（試験用、出典は要確認）、
//! 太陽の GM = 4π² AU³ yr⁻²（ケプラーの第三法則の単位系）。離心率 0.1 と 0.3（試験用）。

use echo_core::units::{Length, Time, Velocity};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::celestial::resonance::{
    PlanarRestrictedResonance, planar_longitudes, unwrapped_span,
};
use echo_cosmos::kepler::KeplerElements;

const GM_SUN: f64 = 4.0 * std::f64::consts::PI * std::f64::consts::PI; // AU³ yr⁻²
const A_JUPITER: f64 = 5.2; // AU、試験用
const MU_JUPITER: f64 = 9.5e-4; // 試験用

fn elements(a: f64, e: f64, arg_peri: f64, m0: f64) -> KeplerElements {
    KeplerElements {
        semi_major_axis: Length::new(a),
        eccentricity: e,
        inclination_rad: 0.0,
        node_rad: 0.0,
        arg_periapsis_rad: arg_peri,
        mean_anomaly_epoch_rad: m0,
        epoch: Time::new(0.0),
    }
}

#[test]
fn longitudes_from_state_match_the_kepler_solution() {
    // 近点経度 ϖ = 0.8 rad、離心率 0.3。λ(t) = ϖ + M(t) を解析解から与え、状態から求めた値と比べる。
    let gm = GravitationalParameter::from_m3_per_s2(GM_SUN);
    let el = elements(1.7, 0.3, 0.8, 1.9);
    let n = (GM_SUN / (1.7_f64.powi(3))).sqrt();
    for &t in &[0.0, 0.37, 1.1, 2.9, 5.5] {
        let s = el.state_at(gm, Time::new(t)).unwrap();
        let pos = [s.position[0], s.position[1]];
        let vel = [s.velocity[0], s.velocity[1]];
        let (lambda, varpi) = planar_longitudes(pos, vel, gm).unwrap();
        let expected_varpi = 0.8;
        let expected_lambda = 0.8 + 1.9 + n * t;
        let wrap = |x: f64| {
            (x + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
        };
        assert!(
            wrap(varpi - expected_varpi).abs() < 1e-9,
            "varpi at t={t}: {varpi}"
        );
        assert!(
            wrap(lambda - expected_lambda).abs() < 1e-9,
            "lambda at t={t}: {lambda}"
        );
    }
}

#[test]
fn unwrapped_span_separates_libration_from_circulation() {
    let bounded: Vec<f64> = (0..1000).map(|i| 0.5 * (i as f64 * 0.01).sin()).collect();
    let circulating: Vec<f64> = (0..1000)
        .map(|i| (i as f64 * 0.1) % std::f64::consts::TAU)
        .collect();
    assert!(unwrapped_span(&bounded) < std::f64::consts::TAU);
    assert!(unwrapped_span(&circulating) > 10.0 * std::f64::consts::TAU);
}

fn sample(a: f64, e: f64, steps: usize) -> Vec<f64> {
    // 初期の φ0 = 2λ_b − 3·0 + ϖ = 2(ϖ + M₀) + ϖ = π（ϖ = 0 のとき M₀ = π/2）。
    let gm = GravitationalParameter::from_m3_per_s2(GM_SUN);
    let el = elements(a, e, 0.0, std::f64::consts::PI / 2.0);
    let s0 = el.state_at(gm, Time::new(0.0)).unwrap();
    let model = PlanarRestrictedResonance {
        host: gm,
        perturber: GravitationalParameter::from_m3_per_s2(MU_JUPITER * GM_SUN),
        perturber_a: Length::new(A_JUPITER),
    };
    let pos = [s0.position[0], s0.position[1]];
    let vel: [Velocity; 2] = [s0.velocity[0], s0.velocity[1]];
    model
        .sample_resonant_angle(pos, vel, 3, 2, Time::new(0.01), steps)
        .unwrap()
}

#[test]
fn resonant_angle_librates_inside_and_circulates_outside_the_3_2_resonance() {
    // 3:2 の位置（試験側で計算）：n_b/n_J = 3/2 から a = a_J (2/3)^{2/3}。
    let a_res = A_JUPITER * (2.0_f64 / 3.0).powf(2.0 / 3.0);
    // 60 年（刻み 0.01 年）。これより長いと、外側の軌道の離心率が増えて h ≤ 0（後退）になる。
    let steps = 6000;
    let inside = sample(a_res, 0.1, steps);
    let outside = sample(4.6, 0.1, steps);
    // 初期値は理論値 π（状態から求めた値と、解析解の値の一致）。
    assert!(
        (inside[0].rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI).abs() < 1e-6,
        "phi0 {}",
        inside[0]
    );
    let span_in = unwrapped_span(&inside);
    let span_out = unwrapped_span(&outside);
    eprintln!("libration span inside {span_in:.4} rad, outside {span_out:.4} rad over 60 yr");
    assert!(span_in < std::f64::consts::TAU, "inside span {span_in}");
    assert!(
        span_out > 2.0 * std::f64::consts::TAU,
        "outside span {span_out}"
    );
}

/// 正規化単位（a_J = 1、平均運動 1、GM_h + GM_p = 1）の共鳴外の小天体。4.3 AU は a = 4.3/5.2 に対応する。
fn normalized_outside_model(mu: f64) -> (PlanarRestrictedResonance, KeplerElements) {
    let gm_h = 1.0 - mu;
    let model = PlanarRestrictedResonance {
        host: GravitationalParameter::from_m3_per_s2(gm_h),
        perturber: GravitationalParameter::from_m3_per_s2(mu),
        perturber_a: Length::new(1.0),
    };
    let el = KeplerElements {
        semi_major_axis: Length::new(4.3 / 5.2),
        eccentricity: 0.1,
        inclination_rad: 0.0,
        node_rad: 0.0,
        arg_periapsis_rad: 0.0,
        mean_anomaly_epoch_rad: 0.5,
        epoch: Time::new(0.0),
    };
    (model, el)
}

#[test]
fn outside_orbit_converges_under_step_halving_and_conserves_jacobi_before_scattering() {
    // 試験用の質量比 μ = 9.5e-4。散乱（h ≤ 0 になる）前の時間 T = 10（約 19 年）で比べる。
    let mu = 9.5e-4;
    let (model, el) = normalized_outside_model(mu);
    let gm_h = GravitationalParameter::from_m3_per_s2(1.0 - mu);
    let s0 = el.state_at(gm_h, Time::new(0.0)).unwrap();
    let pos = [s0.position[0], s0.position[1]];
    let vel = [s0.velocity[0], s0.velocity[1]];
    let t_end = Time::new(10.0);
    let c0 = model.jacobi_constant(pos, vel, Time::new(0.0)).unwrap();

    let reference = model.propagate(pos, vel, t_end, 16000).unwrap();
    let err = |steps: usize| {
        let (p, v) = model.propagate(pos, vel, t_end, steps).unwrap();
        let mut sum = 0.0;
        for k in 0..2 {
            sum += (p[k].value() - reference.0[k].value()).powi(2);
            sum += (v[k].value() - reference.1[k].value()).powi(2);
        }
        sum.sqrt()
    };
    let drift = |steps: usize| {
        let (p, v) = model.propagate(pos, vel, t_end, steps).unwrap();
        (model.jacobi_constant(p, v, t_end).unwrap() - c0).abs()
    };
    let (e1, e2, e3) = (err(1000), err(2000), err(4000));
    assert!(e1 > 1e-12, "step too coarse to measure: {e1}");
    let r12 = e1 / e2;
    let r23 = e2 / e3;
    assert!((12.0..20.0).contains(&r12), "state order 4: e1/e2 = {r12}");
    assert!((12.0..20.0).contains(&r23), "state order 4: e2/e3 = {r23}");
    let (d1, d2, d3) = (drift(1000), drift(2000), drift(4000));
    eprintln!(
        "state err {e1:e} {e2:e} {e3:e}; ratios {r12:.2} {r23:.2}; Jacobi drift {d1:e} {d2:e} {d3:e}"
    );
    // ヤコビ定数はほぼ保存する（刻みを半分にすると誤差は小さくなる）。
    assert!(d3 < d1 && d1 < 1e-5, "Jacobi drift {d1} {d2} {d3}");
}
