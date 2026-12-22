//! N 体の数値積分の検証（leapfrog、2 次）。
//!
//! 比較対象：ケプラー運動の解析解（kepler.rs と独立な式）、エネルギーと角運動量の保存。

use echo_core::units::{Length, Time, Velocity};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::kepler::{KeplerElements, StateVector};
use echo_cosmos::nbody::{Body, energy_and_angular_momentum, leapfrog};

const SUN_GM: f64 = 1.327_124_4e20;
const EARTH_GM: f64 = 3.986_004_355_07e14;
const AU: f64 = 149_597_870_700.0;

fn elements() -> KeplerElements {
    KeplerElements {
        semi_major_axis: Length::new(AU),
        eccentricity: 0.6,
        inclination_rad: 0.5,
        node_rad: 0.9,
        arg_periapsis_rad: 1.7,
        mean_anomaly_epoch_rad: 0.3,
        epoch: Time::new(0.0),
    }
}

/// 二体（恒星＋惑星）の初期状態を、相対運動のケプラー解から作る。
/// 質量中心を原点に置く（運動量ゼロ）。
fn two_body_initial(el: &KeplerElements) -> Vec<Body> {
    let mu = SUN_GM + EARTH_GM;
    let s = el
        .state_at(GravitationalParameter::from_m3_per_s2(mu), Time::new(0.0))
        .expect("state");
    let r = s.position.map(|c| c.value());
    let v = s.velocity.map(|c| c.value());
    let f_sun = EARTH_GM / mu;
    let f_planet = SUN_GM / mu;
    // 恒星の位置 = −(m_p/M) r、惑星の位置 = (m_s/M) r。
    let sun_r = r.map(|x| -f_sun * x);
    let sun_v = v.map(|x| -f_sun * x);
    let pl_r = r.map(|x| f_planet * x);
    let pl_v = v.map(|x| f_planet * x);
    vec![
        Body {
            gm: GravitationalParameter::from_m3_per_s2(SUN_GM),
            position: sun_r.map(Length::new),
            velocity: sun_v.map(Velocity::new),
        },
        Body {
            gm: GravitationalParameter::from_m3_per_s2(EARTH_GM),
            position: pl_r.map(Length::new),
            velocity: pl_v.map(Velocity::new),
        },
    ]
}

/// 解析解での相対位置（惑星 − 恒星）と、それを数値解の相対位置と比べる。
fn relative_error_after(steps_per_period: usize, periods: usize) -> f64 {
    let el = elements();
    let mu = SUN_GM + EARTH_GM;
    let period = el
        .period(GravitationalParameter::from_m3_per_s2(mu))
        .value();
    let mut bodies = two_body_initial(&el);
    let dt = period / steps_per_period as f64;
    leapfrog(&mut bodies, Time::new(dt), steps_per_period * periods);
    let t_end = Time::new(period * periods as f64);
    let exact: StateVector = el
        .state_at(GravitationalParameter::from_m3_per_s2(mu), t_end)
        .expect("state");
    let rel = [
        bodies[1].position[0].value() - bodies[0].position[0].value(),
        bodies[1].position[1].value() - bodies[0].position[1].value(),
        bodies[1].position[2].value() - bodies[0].position[2].value(),
    ];
    let ex = exact.position.map(|c| c.value());
    let d = [rel[0] - ex[0], rel[1] - ex[1], rel[2] - ex[2]];
    let err = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    err / AU
}

#[test]
fn leapfrog_is_second_order_over_one_period() {
    let e1 = relative_error_after(400, 1);
    let e2 = relative_error_after(800, 1);
    let e3 = relative_error_after(1600, 1);
    let r12 = e1 / e2;
    let r23 = e2 / e3;
    // 2 次の方法では刻みを半分にすると誤差は 1/4 になる。
    assert!((3.8..4.2).contains(&r12), "ratio {r12} (errors {e1} {e2})");
    assert!((3.8..4.2).contains(&r23), "ratio {r23} (errors {e2} {e3})");
}

#[test]
fn energy_and_angular_momentum_are_conserved_over_many_orbits() {
    let el = elements();
    let mu = SUN_GM + EARTH_GM;
    let period = el
        .period(GravitationalParameter::from_m3_per_s2(mu))
        .value();
    let mut bodies = two_body_initial(&el);
    let (e0, l0) = energy_and_angular_momentum(&bodies);
    let steps_per_period = 2000;
    let periods = 10_000;
    let dt = period / steps_per_period as f64;
    let mut max_de: f64 = 0.0;
    let mut max_dl: f64 = 0.0;
    for _ in 0..periods {
        leapfrog(&mut bodies, Time::new(dt), steps_per_period);
        let (e, l) = energy_and_angular_momentum(&bodies);
        max_de = max_de.max(((e - e0) / e0).abs());
        let dl = ((l[0] - l0[0]).powi(2) + (l[1] - l0[1]).powi(2) + (l[2] - l0[2]).powi(2)).sqrt();
        let l0n = (l0[0].powi(2) + l0[1].powi(2) + l0[2].powi(2)).sqrt();
        max_dl = max_dl.max(dl / l0n);
    }
    // 有界な振動にとどまること（10⁴ 周期で、ドリフトしない）。
    // 最大の誤差は刻みの 2 乗に比例し、刻みを半分にすると 1/4 になる（下の test で確認）。
    assert!(max_de < 2e-4, "max relative energy error {max_de}");
    assert!(
        max_dl < 1e-9,
        "max relative angular momentum error {max_dl}"
    );
    let end = energy_and_angular_momentum(&bodies).0;
    assert!(
        ((end - e0) / e0).abs() < 2e-4,
        "energy at end differs by {}",
        (end - e0) / e0
    );
}

#[test]
fn energy_error_scales_quadratically_with_step() {
    let el = elements();
    let mu = SUN_GM + EARTH_GM;
    let period = el
        .period(GravitationalParameter::from_m3_per_s2(mu))
        .value();
    let max_energy_error = |steps_per_period: usize| {
        let mut bodies = two_body_initial(&el);
        let (e0, _) = energy_and_angular_momentum(&bodies);
        let dt = period / steps_per_period as f64;
        let mut max_de: f64 = 0.0;
        // 全ての歩で測る（周期の整数倍だけで測ると、位相の偶然で誤差が小さく見える）。
        for _ in 0..(100 * steps_per_period) {
            leapfrog(&mut bodies, Time::new(dt), 1);
            let (e, _) = energy_and_angular_momentum(&bodies);
            max_de = max_de.max(((e - e0) / e0).abs());
        }
        max_de
    };
    let a = max_energy_error(1000);
    let b = max_energy_error(2000);
    let ratio = a / b;
    assert!(
        (3.5..4.5).contains(&ratio),
        "energy error ratio {ratio} ({a} vs {b})"
    );
}
