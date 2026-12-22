//! ケプラー運動の検証（PH-18-003）。
//!
//! 比較対象は実装と独立なもの：二分法で解いたケプラー方程式、vis-viva の式、
//! 角運動量の大きさ |r × v| = sqrt(GM a (1 − e²))、軌道面の法線への直交性。

use echo_core::units::{Length, Time};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::kepler::{KeplerElements, solve_kepler};

const SUN_GM: f64 = 1.327_124_4e20;
const AU: f64 = 149_597_870_700.0;

/// 二分法による独立な解（ケプラー方程式 f(E) = E − e sin E − M の根）。
fn kepler_by_bisection(m: f64, e: f64) -> f64 {
    // M を −π〜π に戻してから、E は同じ範囲（単調増加の関数の根）。
    let two_pi = std::f64::consts::TAU;
    let mm = (m + std::f64::consts::PI).rem_euclid(two_pi) - std::f64::consts::PI;
    let f = |x: f64| x - e * x.sin() - mm;
    let (mut lo, mut hi) = (-std::f64::consts::PI, std::f64::consts::PI);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

fn tilted_elements(e: f64) -> KeplerElements {
    KeplerElements {
        semi_major_axis: Length::new(1.2 * AU),
        eccentricity: e,
        inclination_rad: 0.7,
        node_rad: 1.1,
        arg_periapsis_rad: 2.3,
        mean_anomaly_epoch_rad: 0.4,
        epoch: Time::new(1000.0),
    }
}

#[test]
fn kepler_equation_matches_bisection() {
    for &e in &[0.0, 0.6, 0.99] {
        for k in 0..=720 {
            let m = -std::f64::consts::PI + 2.0 * std::f64::consts::PI * (k as f64) / 720.0;
            let newton = solve_kepler(m, e).expect("solver converges");
            let bis = kepler_by_bisection(m, e);
            // ±π は同じ角度なので、差は 2π の剰余で比べる。
            let diff = echo_cosmos::kepler::wrap_pi(newton - bis).abs();
            assert!(
                diff < 1e-12,
                "e={e} M={m}: Newton {newton} vs bisection {bis} (diff {diff})"
            );
            // 元の方程式の残差。
            let residual = echo_cosmos::kepler::wrap_pi(newton - e * newton.sin() - m);
            assert!(residual.abs() < 1e-12, "residual {residual} at e={e} M={m}");
        }
    }
}

#[test]
fn kepler_equation_high_eccentricity_near_periapsis() {
    // e = 0.99 で近点付近（M が小さい）。開始値の選び方に注意が必要な領域。
    for &m in &[1e-6, 1e-3, 0.05, -0.05, -1e-4] {
        let e_anom = solve_kepler(m, 0.99).expect("converges");
        let residual = e_anom - 0.99 * e_anom.sin() - m;
        assert!(residual.abs() < 1e-13, "M={m}: residual {residual}");
    }
}

#[test]
fn eccentricity_outside_ellipse_is_rejected() {
    assert!(solve_kepler(0.1, 1.0).is_err());
    assert!(solve_kepler(0.1, -0.1).is_err());
    let el = KeplerElements {
        eccentricity: 1.2,
        ..tilted_elements(0.0)
    };
    assert!(
        el.state_at(
            GravitationalParameter::from_m3_per_s2(SUN_GM),
            Time::new(0.0)
        )
        .is_err()
    );
}

#[test]
fn vis_viva_and_angular_momentum_hold_for_tilted_orbit() {
    let gm = GravitationalParameter::from_m3_per_s2(SUN_GM);
    for &e in &[0.0, 0.6, 0.99] {
        let el = tilted_elements(e);
        let a = el.semi_major_axis.value();
        for k in 0..50 {
            let t = Time::new(1000.0 + 0.37 * (a * a * a / SUN_GM).sqrt() * (k as f64));
            let s = el.state_at(gm, t).expect("state");
            let r = s.position.map(|c| c.value());
            let v = s.velocity.map(|c| c.value());
            let rn = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            // vis-viva：v² = GM (2/r − 1/a)。
            let vv = SUN_GM * (2.0 / rn - 1.0 / a);
            assert!(((v2 - vv) / vv).abs() < 1e-12, "vis-viva e={e} k={k}");
            // |r × v| = sqrt(GM a (1 − e²))。
            let c = [
                r[1] * v[2] - r[2] * v[1],
                r[2] * v[0] - r[0] * v[2],
                r[0] * v[1] - r[1] * v[0],
            ];
            let h = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
            let h_expect = (SUN_GM * a * (1.0 - e * e)).sqrt();
            assert!(((h - h_expect) / h_expect).abs() < 1e-12, "h e={e} k={k}");
        }
    }
}

#[test]
fn position_lies_in_tilted_orbital_plane_and_at_periapsis() {
    let gm = GravitationalParameter::from_m3_per_s2(SUN_GM);
    let el = tilted_elements(0.6);
    let a = el.semi_major_axis.value();
    let (node, inc, argp) = (el.node_rad, el.inclination_rad, el.arg_periapsis_rad);
    // 軌道面の法線（黄道座標）は (sinΩ sin i, −cosΩ sin i, cos i)。
    let normal = [node.sin() * inc.sin(), -node.cos() * inc.sin(), inc.cos()];
    // 近点方向は (cosΩ cosω − sinΩ sinω cos i, sinΩ cosω + cosΩ sinω cos i, sinω sin i)。
    let peri_dir = [
        node.cos() * argp.cos() - node.sin() * argp.sin() * inc.cos(),
        node.sin() * argp.cos() + node.cos() * argp.sin() * inc.cos(),
        argp.sin() * inc.sin(),
    ];
    for k in 0..40 {
        let t = Time::new(1000.0 + 0.9 * (a * a * a / SUN_GM).sqrt() * (k as f64));
        let s = el.state_at(gm, t).expect("state");
        let r = s.position.map(|c| c.value());
        let dot_n = r[0] * normal[0] + r[1] * normal[1] + r[2] * normal[2];
        assert!(dot_n.abs() < 1e-6 * a, "off-plane {dot_n} at k={k}");
    }
    // 元期 M0 = 0 のときは近点にいる。
    let peri = KeplerElements {
        mean_anomaly_epoch_rad: 0.0,
        ..el
    };
    let s = peri.state_at(gm, peri.epoch).expect("state");
    let r = s.position.map(|c| c.value());
    let rn = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    assert!(
        (rn - a * (1.0 - 0.6)).abs() < 1e-6 * a,
        "periapsis distance {rn}"
    );
    for k in 0..3 {
        assert!(
            (r[k] / rn - peri_dir[k]).abs() < 1e-12,
            "periapsis direction component {k}"
        );
    }
}

#[test]
fn period_is_kepler_third_law() {
    let el = tilted_elements(0.0);
    let p = el
        .period(GravitationalParameter::from_m3_per_s2(SUN_GM))
        .value();
    // 1 au の円軌道の周期は、太陽の GM だけで約 365.2568 日（恒星年の天文学的な値との差は
    // 地球質量の寄与による。ここでは式どうしを比べる）。
    let one_au = KeplerElements {
        semi_major_axis: Length::new(AU),
        ..tilted_elements(0.0)
    };
    let p1 = one_au
        .period(GravitationalParameter::from_m3_per_s2(SUN_GM))
        .value();
    assert!(
        (p1 / 86_400.0 - 365.2568).abs() < 1e-3,
        "1 au period {} d",
        p1 / 86_400.0
    );
    assert!((p / (1.2f64.powf(1.5)) - p1).abs() / p1 < 1e-12);
}
