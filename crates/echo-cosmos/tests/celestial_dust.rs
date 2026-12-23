//! 彗星の塵の尾の試験（PH-18-040）。
//!
//! 期待値の出所：
//! - β：輻射圧と重力の力の比を、力の定義式から直接計算する（閉じた式を使わない）。距離に依らないことも確かめる。
//! - β = 1：有効な重力がゼロなので直線運動（厳密な解）。
//! - β < 1：有効な GM(1 − β) の下のケプラー運動（`kepler.rs` の解析解）。RK4 の次数 4 を確かめる。
//! - β = 0 の塵の放出：核の軌道と一致する（円軌道の解析解）。
//!
//! 試験用の値：太陽の GM = 4π² AU³ yr⁻²（無次元の試験）、β の試験は SI 単位の太陽の値（試験用、要確認）。

use echo_core::units::{Density, Length, Power, Time, Velocity};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::celestial::dust::{
    DustDynamics, comet_position, comet_velocity, dust_position, ion_tail_direction,
    radiation_pressure_ratio,
};
use echo_cosmos::kepler::KeplerElements;

const PI: f64 = std::f64::consts::PI;
const GM_SUN: f64 = 4.0 * PI * PI; // AU³ yr⁻²、試験用

#[test]
fn beta_matches_the_ratio_of_the_defining_forces_at_any_distance() {
    // 試験用：Q = 1、L = 3.8e26 W（太陽の光度の概略値、要確認）、密度 1000 kg/m³、半径 1 μm。
    let l = 3.8e26;
    let rho = 1000.0;
    let s = 1.0e-6;
    let gm_si = 1.327_124_4e20; // 太陽の GM（m³ s⁻²、試験用）
    let c_si = 2.997_924_58e8;
    let beta = radiation_pressure_ratio(
        1.0,
        Power::new(l),
        GravitationalParameter::from_m3_per_s2(gm_si),
        Velocity::new(c_si),
        Density::new(rho),
        Length::new(s),
    )
    .unwrap();
    for &r in &[1.5e11, 3.0e11, 7.0e11] {
        // 力の定義式から直接計算：F_rad = (L/(4π r² c)) π s²、F_g = (GM/r²)(4/3)π s³ ρ。
        let f_rad = l / (4.0 * PI * r * r * c_si) * PI * s * s;
        let f_g = gm_si / (r * r) * 4.0 / 3.0 * PI * s.powi(3) * rho;
        assert!((f_rad / f_g / beta - 1.0).abs() < 1e-12, "r = {r}");
    }
    assert!(beta > 0.0);
}

#[test]
fn beta_equal_one_moves_in_a_straight_line() {
    // β = 1 なら有効な重力がゼロ：速度は一定（厳密）。
    let dyn_ = DustDynamics {
        gm: GravitationalParameter::from_m3_per_s2(GM_SUN),
        beta: 1.0,
    };
    let pos = [Length::new(1.0), Length::new(0.3)];
    let vel = [Velocity::new(-0.2), Velocity::new(0.9)];
    let t = 3.7;
    let (p, v) = dyn_.propagate(pos, vel, Time::new(t), 500).unwrap();
    for k in 0..2 {
        assert!((p[k].value() - (pos[k].value() + vel[k].value() * t)).abs() < 1e-12);
        assert!((v[k].value() - vel[k].value()).abs() < 1e-14);
    }
}

#[test]
fn beta_below_one_follows_the_kepler_orbit_of_the_effective_mass() {
    // 有効な GM' = GM (1 − β) のケプラー運動。初期状態をケプラー解から取り、t 後の位置を解析解と比べる。
    let beta = 0.3;
    let gm_eff = GM_SUN * (1.0 - beta);
    let el = KeplerElements {
        semi_major_axis: Length::new(2.0),
        eccentricity: 0.4,
        inclination_rad: 0.0,
        node_rad: 0.0,
        arg_periapsis_rad: 0.6,
        mean_anomaly_epoch_rad: 0.9,
        epoch: Time::new(0.0),
    };
    let gm_eff_t = GravitationalParameter::from_m3_per_s2(gm_eff);
    let s0 = el.state_at(gm_eff_t, Time::new(0.0)).unwrap();
    let pos = [s0.position[0], s0.position[1]];
    let vel = [s0.velocity[0], s0.velocity[1]];
    let t = 0.5 * el.period(gm_eff_t).value();
    let exact = el.state_at(gm_eff_t, Time::new(t)).unwrap();
    let dyn_ = DustDynamics {
        gm: GravitationalParameter::from_m3_per_s2(GM_SUN),
        beta,
    };
    let err = |steps: usize| {
        let (p, _) = dyn_.propagate(pos, vel, Time::new(t), steps).unwrap();
        (p[0].value() - exact.position[0].value()).hypot(p[1].value() - exact.position[1].value())
    };
    let e1 = err(400);
    let e2 = err(800);
    assert!(e1 > 1e-12, "too small: {e1}");
    let ratio = e1 / e2;
    assert!((12.0..20.0).contains(&ratio), "RK4 order ratio {ratio}");
    assert!(err(4000) < 1e-8);
}

#[test]
fn dust_released_with_beta_zero_stays_with_the_comet() {
    // β = 0 の塵は核と同じ軌道（シンクロンとシンダインの β = 0 の極限）。
    let gm = GravitationalParameter::from_m3_per_s2(GM_SUN);
    let r_c = Length::new(3.0);
    let dyn_ = DustDynamics { gm, beta: 0.0 };
    let release = Time::new(0.4);
    let t = Time::new(1.9);
    let p = dust_position(&dyn_, gm, r_c, release, t, 4000).unwrap();
    let c = comet_position(gm, r_c, t);
    for k in 0..2 {
        assert!((p[k].value() - c[k].value()).abs() < 1e-7, "axis {k}");
    }
}

#[test]
fn dust_released_with_beta_one_moves_straight_from_the_release_point() {
    // β = 1 の塵は、放出時の核の位置から、放出時の核の速度で直線運動する（厳密）。
    let gm = GravitationalParameter::from_m3_per_s2(GM_SUN);
    let r_c = Length::new(3.0);
    let dyn_ = DustDynamics { gm, beta: 1.0 };
    let release = Time::new(0.4);
    let t = Time::new(1.9);
    let p = dust_position(&dyn_, gm, r_c, release, t, 300).unwrap();
    let p0 = comet_position(gm, r_c, release);
    let v0 = comet_velocity(gm, r_c, release);
    for k in 0..2 {
        let expected = p0[k].value() + v0[k].value() * (t.value() - release.value());
        assert!((p[k].value() - expected).abs() < 1e-12, "axis {k}");
    }
}

#[test]
fn ion_tail_points_away_from_the_sun() {
    let d = ion_tail_direction([Length::new(3.0), Length::new(4.0)]).unwrap();
    assert!((d[0] - 0.6).abs() < 1e-15 && (d[1] - 0.8).abs() < 1e-15);
    assert!(ion_tail_direction([Length::new(0.0), Length::new(0.0)]).is_err());
}
