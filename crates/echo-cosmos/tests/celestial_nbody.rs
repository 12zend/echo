//! N 体の試験（PH-18-037 の T2）。
//!
//! 期待値の出所：
//! - 保存則：運動量と角運動量は、中心力の対称な kick と drift で厳密に保たれる（丸め誤差のみ）。
//! - 次数：leapfrog は大域 2 次。刻みを半分にすると、エネルギー誤差の振幅は 1/4 になる。
//! - 解析解：偏心した不等質量の二体問題（ケプラー解、`kepler.rs` の解析式）。
//! - 八の字解：Chenciner & Montgomery (2000) の初期条件（G = m = 1）。周期 6.32591398 は
//!   文献の値として未確認（本カードの起草時に数値積分で一周期の回帰を確かめた値）。
//!
//! 試験用の値：不等質量 (1.0, 0.5, 0.2)、二体の質量比 1 : 0.3、離心率 0.6（試験用）。
//! 縮退を避けるため、八の字以外の試験では質量も配置も一般的な値にする。

use echo_core::units::{Length, Time, Velocity};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::celestial::nbody::{adaptive_step, evolve};
use echo_cosmos::kepler::KeplerElements;
use echo_cosmos::nbody::{Body, energy_and_angular_momentum, leapfrog};

const FIGURE8_PERIOD: f64 = 6.325_913_98; // 文献値（未確認）、試験用に採用

fn body(gm: f64, pos: [f64; 3], vel: [f64; 3]) -> Body {
    Body {
        gm: GravitationalParameter::from_m3_per_s2(gm),
        position: pos.map(Length::new),
        velocity: vel.map(Velocity::new),
    }
}

fn figure_eight() -> Vec<Body> {
    let x1 = [-0.970_004_36, 0.243_087_53, 0.0];
    let x2 = [0.970_004_36, -0.243_087_53, 0.0];
    let x3 = [0.0, 0.0, 0.0];
    let v3 = [-0.932_407_37, -0.864_731_46, 0.0];
    let v1 = [-0.5 * v3[0], -0.5 * v3[1], 0.0];
    let v2 = v1;
    vec![
        body(1.0, x1, v1),
        body(1.0, x2, v2),
        body(1.0, x3, [v3[0], v3[1], 0.0]),
    ]
}

fn unequal_three() -> Vec<Body> {
    vec![
        body(1.0, [0.9, -0.1, 0.05], [0.05, 0.4, -0.02]),
        body(0.5, [-0.6, 0.7, -0.1], [-0.35, -0.2, 0.1]),
        body(0.2, [0.1, -0.8, 0.3], [0.2, 0.05, -0.3]),
    ]
}

fn positions_and_velocities(bodies: &[Body]) -> Vec<([f64; 3], [f64; 3])> {
    bodies
        .iter()
        .map(|b| (b.position.map(|c| c.value()), b.velocity.map(|c| c.value())))
        .collect()
}

fn max_state_difference(a: &[Body], b: &[Body]) -> f64 {
    let pa = positions_and_velocities(a);
    let pb = positions_and_velocities(b);
    let mut m: f64 = 0.0;
    for ((ra, va), (rb, vb)) in pa.iter().zip(pb.iter()) {
        for k in 0..3 {
            m = m.max((ra[k] - rb[k]).abs()).max((va[k] - vb[k]).abs());
        }
    }
    m
}

fn total_momentum(bodies: &[Body]) -> [f64; 3] {
    let mut p = [0.0; 3];
    for b in bodies {
        for (pk, vk) in p.iter_mut().zip(b.velocity.iter()) {
            *pk += b.gm.m3_per_s2() * vk.value();
        }
    }
    p
}

/// 不等質量・偏心の二体（質量中心の座標）。相対運動は `KeplerElements` の解析解に従う。
fn eccentric_binary(el: &KeplerElements, gm1: f64, gm2: f64, t: f64) -> Vec<Body> {
    let mu = gm1 + gm2;
    let s = el
        .state_at(GravitationalParameter::from_m3_per_s2(mu), Time::new(t))
        .expect("state");
    let r = s.position.map(|c| c.value());
    let v = s.velocity.map(|c| c.value());
    // 質量中心の周りで、m₁ = gm₁ と m₂ = gm₂ の比で分ける。
    let f1 = gm2 / mu;
    let f2 = gm1 / mu;
    let x1: [f64; 3] = std::array::from_fn(|k| -f1 * r[k]);
    let x2: [f64; 3] = std::array::from_fn(|k| f2 * r[k]);
    let v1: [f64; 3] = std::array::from_fn(|k| -f1 * v[k]);
    let v2: [f64; 3] = std::array::from_fn(|k| f2 * v[k]);
    vec![body(gm1, x1, v1), body(gm2, x2, v2)]
}

fn binary_elements(e: f64) -> KeplerElements {
    KeplerElements {
        semi_major_axis: Length::new(1.0),
        eccentricity: e,
        inclination_rad: 0.4,
        node_rad: 1.1,
        arg_periapsis_rad: 0.7,
        mean_anomaly_epoch_rad: 2.0,
        epoch: Time::new(0.0),
    }
}

#[test]
fn figure_eight_returns_to_its_initial_state_after_one_period() {
    let init = figure_eight();
    let mut b = figure_eight();
    evolve(&mut b, Time::new(FIGURE8_PERIOD), 0.005).expect("evolve");
    let err = max_state_difference(&b, &init);
    assert!(err < 1e-4, "return error {err}");

    // 半周期では初期状態に戻らない（試験が常に通るわけではないことの確認）。
    let mut half = figure_eight();
    evolve(&mut half, Time::new(0.5 * FIGURE8_PERIOD), 0.005).expect("evolve");
    assert!(max_state_difference(&half, &init) > 0.1);
}

#[test]
fn figure_eight_return_error_shrinks_with_the_step_factor() {
    let init = figure_eight();
    let run = |eta: f64| {
        let mut b = figure_eight();
        evolve(&mut b, Time::new(FIGURE8_PERIOD), eta).expect("evolve");
        max_state_difference(&b, &init)
    };
    let coarse = run(0.04);
    let fine = run(0.02);
    assert!(coarse > fine * 2.0, "coarse {coarse} fine {fine}");
}

#[test]
fn momentum_and_angular_momentum_are_conserved_for_unequal_masses() {
    let mut b = unequal_three();
    let p0 = total_momentum(&b);
    let (_, l0) = energy_and_angular_momentum(&b);
    evolve(&mut b, Time::new(20.0), 0.05).expect("evolve");
    let p1 = total_momentum(&b);
    let (_, l1) = energy_and_angular_momentum(&b);
    for k in 0..3 {
        assert!(
            (p1[k] - p0[k]).abs() < 1e-12,
            "momentum {k}: {}",
            p1[k] - p0[k]
        );
        let scale = l0[k].abs().max(1.0);
        assert!((l1[k] - l0[k]).abs() / scale < 1e-10, "L {k}");
    }
}

#[test]
fn fixed_step_energy_error_shrinks_as_dt_squared_for_unequal_masses() {
    // 固定刻みの leapfrog（2 次）：エネルギー誤差の最大値は刻みの 2 乗に比例する。
    let max_energy_error = |dt: f64| {
        let mut b = unequal_three();
        let (e0, _) = energy_and_angular_momentum(&b);
        let steps = (10.0 / dt).round() as usize;
        let mut worst: f64 = 0.0;
        for _ in 0..steps {
            leapfrog(&mut b, Time::new(dt), 1);
            let (e, _) = energy_and_angular_momentum(&b);
            worst = worst.max(((e - e0) / e0).abs());
        }
        worst
    };
    let e1 = max_energy_error(0.02);
    let e2 = max_energy_error(0.01);
    let e3 = max_energy_error(0.005);
    assert!(e1 > 1e-9, "error too small to measure: {e1}");
    let r12 = e1 / e2;
    let r23 = e2 / e3;
    assert!((3.0..5.5).contains(&r12), "r12 = {r12}");
    assert!((3.0..5.5).contains(&r23), "r23 = {r23}");
}

#[test]
fn eccentric_unequal_binary_matches_kepler_solution_and_is_second_order() {
    let el = binary_elements(0.6);
    let gm1 = 1.0;
    let gm2 = 0.3;
    let mu = gm1 + gm2;
    let period = el
        .period(GravitationalParameter::from_m3_per_s2(mu))
        .value();
    let t_check = 0.7 * period;
    let exact = eccentric_binary(&el, gm1, gm2, t_check);
    let run = |steps: usize| {
        let mut b = eccentric_binary(&el, gm1, gm2, 0.0);
        let dt = t_check / steps as f64;
        for _ in 0..steps {
            leapfrog(&mut b, Time::new(dt), 1);
        }
        max_state_difference(&b, &exact)
    };
    let e1 = run(2000);
    let e2 = run(4000);
    let e3 = run(8000);
    assert!(e1 > 1e-9, "too small: {e1}");
    assert!((3.0..5.5).contains(&(e1 / e2)), "e1/e2 = {}", e1 / e2);
    assert!((3.0..5.5).contains(&(e2 / e3)), "e2/e3 = {}", e2 / e3);
    assert!(e3 < 1e-5, "absolute error {e3}");
}

#[test]
fn adaptive_step_shrinks_at_pericentre_of_a_high_eccentricity_binary() {
    // 近点では刻みが遠点より十分小さい（ケプラー運動の自由落下の時間尺度に従う）。
    // 平均近点角 M = 0 で元期にすると、t = 0 は近点、t = T/2 は遠点になる。
    let el = KeplerElements {
        mean_anomaly_epoch_rad: 0.0,
        ..binary_elements(0.9)
    };
    let gm1 = 1.0;
    let gm2 = 0.3;
    let mu = gm1 + gm2;
    let period = el
        .period(GravitationalParameter::from_m3_per_s2(mu))
        .value();
    let peri = eccentric_binary(&el, gm1, gm2, 0.0);
    let apo = eccentric_binary(&el, gm1, gm2, 0.5 * period);
    let dt_peri = adaptive_step(&peri, 0.05).unwrap().value();
    let dt_apo = adaptive_step(&apo, 0.05).unwrap().value();
    // 近点と遠点の距離は a(1 − e) と a(1 + e)。刻みは r^{3/2} に比例するので、
    // dt_peri / dt_apo = ((1 − e) / (1 + e))^{3/2}（幾何から決まる値）。
    let expected = ((1.0 - 0.9_f64) / (1.0 + 0.9_f64)).powf(1.5);
    assert!(
        (dt_peri / dt_apo / expected - 1.0).abs() < 1e-6,
        "ratio {} expected {expected}",
        dt_peri / dt_apo
    );
}

#[test]
fn adaptive_energy_error_decreases_with_the_step_factor_through_close_passage() {
    // e = 0.9 の不等質量の二体を、近点を含めて 1 周期分進める。
    let el = binary_elements(0.9);
    let gm1 = 1.0;
    let gm2 = 0.3;
    let mu = gm1 + gm2;
    let period = el
        .period(GravitationalParameter::from_m3_per_s2(mu))
        .value();
    let run = |eta: f64| {
        let mut b = eccentric_binary(&el, gm1, gm2, 0.0);
        let (e0, _) = energy_and_angular_momentum(&b);
        evolve(&mut b, Time::new(period), eta).expect("evolve");
        let (e1, _) = energy_and_angular_momentum(&b);
        ((e1 - e0) / e0).abs()
    };
    let coarse = run(0.1);
    let fine = run(0.025);
    assert!(fine < 1e-3, "energy error {fine}");
    assert!(coarse > fine, "coarse {coarse} fine {fine}");
}
