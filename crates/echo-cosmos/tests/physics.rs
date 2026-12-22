//! 季節・日長・反事実の検査（T-0073 の受け入れ条件）。
//!
//! 比較対象は解析式（球面三角、δ と φ から求める高度・日長の式）と、
//! 因子を変えたときに期待される向き（傾き 0 で季節が消える、自転を逆にすると西から昇る）。

use echo_core::units::{Length, Time};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::earth::EarthModel;
use echo_cosmos::kepler::KeplerElements;
use echo_cosmos::planet::{Ellipsoid, PlanetModel, Site, SunHorizontal};

const SUN_GM: f64 = 1.327_124_4e20;
const EMB_GM: f64 = 3.986_004_355_07e14 + 4.902_800_118e12;
const AU: f64 = 149_597_870_700.0;
const DEG: f64 = std::f64::consts::PI / 180.0;
/// 黄道傾斜 ε0（IAU 2006、84381.406″）。
const EPS0_DEG: f64 = 84_381.406 / 3600.0;
/// 恒星日（JPL の sidereal rotation period 0.99726968 d、params/astro/earth.toml の出典）。
const SIDEREAL_DAY_S: f64 = 86_164.098_9;

fn site(lon_deg: f64, lat_deg: f64) -> Site {
    Site {
        longitude_east_rad: lon_deg * DEG,
        geodetic_latitude_rad: lat_deg * DEG,
        height: Length::new(0.0),
    }
}

/// 2000-01-01 12:00 TT からの秒で、年月日（UT）を指定する（TT は UT とみなす。検査の精度に十分）。
fn seconds_from_j2000(days_since_j2000_noon: f64) -> Time {
    Time::new(days_since_j2000_noon * 86_400.0)
}

/// 2026-06-21 00:00 UT は J2000 から何日か（2000-01-01 12:00 から）。
fn day_2026(month: u32, day: u32) -> f64 {
    // 2000-01-01 からの通日を数える簡単な計算（閏年を考慮）。
    let leap = |y: i32| (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let mut days: i64 = 0;
    for y in 2000..2026 {
        days += if leap(y) { 366 } else { 365 };
    }
    let month_len = [
        31,
        if leap(2026) { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    for len in month_len.iter().take(month as usize - 1) {
        days += len;
    }
    days += day as i64 - 1;
    // 2000-01-01 00:00 からの日数から、J2000（2000-01-01 12:00）を引く。
    days as f64 - 0.5
}

/// 1 分刻みで太陽の高度を測る（一日分）。
fn altitudes_over_day(
    model: &EarthModel,
    lat_deg: f64,
    lon_deg: f64,
    day_start_s: f64,
) -> Vec<f64> {
    let s = site(lon_deg, lat_deg);
    (0..1440)
        .map(|m| {
            let t = Time::new(day_start_s + 60.0 * m as f64);
            model
                .sun_horizontal(&s, t, Time::new(69.184))
                .expect("sun")
                .altitude_rad
                / DEG
        })
        .collect()
}

#[test]
fn polar_day_minimum_altitude_matches_the_analytic_value() {
    // 北緯 80°、夏至。太陽の高度の最小（下方の南中）は φ + δ − 90°。δ = 23.44° で 13.44°。
    let model = EarthModel::new().expect("model");
    let start = seconds_from_j2000(day_2026(6, 21));
    let alts = altitudes_over_day(&model, 80.0, 0.0, start.value());
    let min = alts.iter().cloned().fold(f64::INFINITY, f64::min);
    let analytic = 80.0 + 23.44 - 90.0;
    assert!(
        min > 0.0,
        "polar day should have no sunset, min altitude {min}"
    );
    assert!(
        (min - analytic).abs() < 0.05,
        "min altitude {min} vs analytic {analytic}"
    );
}

#[test]
fn polar_night_maximum_altitude_is_negative() {
    // 北緯 80°、冬至。最大の高度は 90° − |φ − δ| = 90 − |80 + 23.44| の負の値。
    let model = EarthModel::new().expect("model");
    let start = seconds_from_j2000(day_2026(12, 21));
    let alts = altitudes_over_day(&model, 80.0, 0.0, start.value());
    let max = alts.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let analytic = 90.0 - (80.0 + 23.44);
    assert!(
        max < 0.0,
        "polar night should have no sunrise, max altitude {max}"
    );
    assert!(
        (max - analytic).abs() < 0.05,
        "max altitude {max} vs analytic {analytic}"
    );
}

#[test]
fn day_length_at_35_north_on_the_solstice() {
    // 解析式：cos H0 = −tan φ tan δ、日長 = 2 H0 / 15°（時間）。δ = 23.44°、φ = 35°。
    let model = EarthModel::new().expect("model");
    let start = seconds_from_j2000(day_2026(6, 21));
    let alts = altitudes_over_day(&model, 35.0, 0.0, start.value());
    // 1 分刻みで高度 > 0 の分数。日の出の高度を 0 とする（大気差は入れない）。
    let minutes_up = alts.iter().filter(|&&a| a > 0.0).count() as f64;
    let hours = minutes_up / 60.0;
    let h0 = (-(35.0f64 * DEG).tan() * (23.44 * DEG).tan()).acos() / DEG;
    let analytic = 2.0 * h0 / 15.0;
    assert!(
        (hours - analytic).abs() < 0.03,
        "day length {hours} h vs analytic {analytic} h"
    );
}

#[test]
fn sunrise_azimuth_at_the_equinox_on_the_equator_is_due_east() {
    // 春分（δ ≈ 0）の赤道では、日の出の方位は真東（90°）。解析式 cos A = sin δ / cos φ で、
    // δ の符号に応じて 90° からずれる。春分の時刻（2026-03-20 約 14:46 UT）の前後の日の出を選ぶ。
    // 日の出が春分の時刻に来るよう経度を選ぶ（太陽時の 6 時が UT 14:46 になる経度 ≈ −131.25°）。
    let model = EarthModel::new().expect("model");
    let start = seconds_from_j2000(day_2026(3, 20)).value() + 12.0 * 3600.0;
    let s = site(-131.25, 0.0);
    let mut prev: Option<SunHorizontal> = None;
    let mut found = None;
    for m in 0..(6 * 60) {
        let t = Time::new(start + 60.0 * m as f64);
        let cur = model.sun_horizontal(&s, t, Time::new(69.184)).expect("sun");
        if let Some(p) = prev {
            if p.altitude_rad < 0.0 && cur.altitude_rad >= 0.0 {
                found = Some(cur.azimuth_rad / DEG);
                break;
            }
        }
        prev = Some(cur);
    }
    let az = found.expect("sunrise found");
    assert!((az - 90.0).abs() < 0.1, "sunrise azimuth {az}");
}

/// 地球と同じ軌道を持つ汎用の惑星（歳差なし）を作る。
fn earthlike_planet(obliquity_deg: f64, spin_sign: f64) -> PlanetModel {
    let a = 1.000_002_61 * AU;
    let peri = 102.937_681_93 * DEG;
    PlanetModel {
        star_gm: GravitationalParameter::from_m3_per_s2(SUN_GM),
        planet_gm: GravitationalParameter::from_m3_per_s2(EMB_GM),
        orbit: KeplerElements {
            semi_major_axis: Length::new(a),
            eccentricity: 0.016_711_23,
            inclination_rad: -0.000_015_31 * DEG,
            node_rad: 0.0,
            arg_periapsis_rad: peri,
            mean_anomaly_epoch_rad: (100.464_571_66 - 102.937_681_93) * DEG,
            epoch: Time::new(0.0),
        },
        obliquity_rad: obliquity_deg * DEG,
        spin_rate_rad_per_s: spin_sign * std::f64::consts::TAU / SIDEREAL_DAY_S,
        prime_meridian_epoch_rad: 0.0,
        ellipsoid: Ellipsoid::wgs84(),
        light_speed: echo_core::units::Velocity::new(299_792_458.0),
    }
}

#[test]
fn reversed_spin_makes_the_sun_rise_in_the_west() {
    // 自転を逆にすると、太陽は西から昇る（春分の赤道、日の出の方位 270°）。
    let model = earthlike_planet(EPS0_DEG, -1.0);
    let s = site(0.0, 0.0);
    let start = seconds_from_j2000(day_2026(3, 20));
    let mut prev: Option<SunHorizontal> = None;
    let mut found = None;
    for m in 0..(2 * 1440) {
        let t = Time::new(start.value() + 60.0 * m as f64);
        let cur = model.sun_horizontal(&s, t, true, true).expect("sun");
        if let Some(p) = prev {
            if p.altitude_rad < 0.0 && cur.altitude_rad >= 0.0 {
                found = Some(cur.azimuth_rad / DEG);
                break;
            }
        }
        prev = Some(cur);
    }
    let az = found.expect("a sunrise within two days");
    assert!(
        (az - 270.0).abs() < 1.0,
        "reversed-spin sunrise azimuth {az}"
    );
}

#[test]
fn normal_spin_on_the_same_planet_rises_in_the_east() {
    // 比較用：同じ惑星の自転の向きを正にすると、日の出の方位は 90°。
    let model = earthlike_planet(EPS0_DEG, 1.0);
    let s = site(0.0, 0.0);
    let start = seconds_from_j2000(day_2026(3, 20));
    let mut prev: Option<SunHorizontal> = None;
    let mut found = None;
    for m in 0..(2 * 1440) {
        let t = Time::new(start.value() + 60.0 * m as f64);
        let cur = model.sun_horizontal(&s, t, true, true).expect("sun");
        if let Some(p) = prev {
            if p.altitude_rad < 0.0 && cur.altitude_rad >= 0.0 {
                found = Some(cur.azimuth_rad / DEG);
                break;
            }
        }
        prev = Some(cur);
    }
    let az = found.expect("a sunrise within two days");
    assert!((az - 90.0).abs() < 1.0, "sunrise azimuth {az}");
}

#[test]
fn zero_tilt_removes_the_seasons() {
    // 傾き 0 では、太陽の赤緯は 0 のまま。南中の高度は年間を通じて 90° − φ で一定。
    let model = earthlike_planet(0.0, 1.0);
    let s = site(10.0, 50.0);
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for k in 0..12 {
        let day0 = day_2026(1, 1) + 30.4 * k as f64;
        let start = seconds_from_j2000(day0).value();
        let mut noon: f64 = f64::NEG_INFINITY;
        for m in 0..1440 {
            let t = Time::new(start + 60.0 * m as f64);
            let alt = model
                .sun_horizontal(&s, t, true, true)
                .expect("sun")
                .altitude_rad
                / DEG;
            noon = noon.max(alt);
        }
        lo = lo.min(noon);
        hi = hi.max(noon);
    }
    assert!(
        hi - lo < 0.02,
        "noon altitude varies by {} deg with zero tilt",
        hi - lo
    );
    assert!((hi - 40.0).abs() < 0.05, "noon altitude {hi} vs 90 - 50");
}

#[test]
fn eccentricity_counterfactual_gives_the_analytic_distance_ratio() {
    // 離心率を 0.3 に変えた反事実：近点・遠点の距離は a(1 − e)、a(1 + e)。
    let mut model = earthlike_planet(EPS0_DEG, 1.0);
    model.orbit.eccentricity = 0.3;
    model.orbit.mean_anomaly_epoch_rad = 0.0;
    let a = model.orbit.semi_major_axis.value();
    let mu = SUN_GM + EMB_GM;
    let n = (mu / (a * a * a)).sqrt();
    let half_period = std::f64::consts::PI / n;
    let (r0, _) = model.heliocentric_state_si(Time::new(0.0)).expect("state");
    let (r1, _) = model
        .heliocentric_state_si(Time::new(half_period))
        .expect("state");
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    assert!(
        (norm(r0) / (a * 0.7) - 1.0).abs() < 1e-12,
        "perihelion {}",
        norm(r0)
    );
    assert!(
        (norm(r1) / (a * 1.3) - 1.0).abs() < 1e-12,
        "aphelion {}",
        norm(r1)
    );
}

#[test]
fn solstice_polar_insolation_factor_is_sin_epsilon() {
    // 北極点での太陽の高度は δ そのもの。日平均の sin(高度) は sin δ = sin ε（夏至）。
    // 解析式 Q̄ = S sin ε の無次元部分。
    let model = EarthModel::new().expect("model");
    let start = seconds_from_j2000(day_2026(6, 21)).value();
    let s = site(0.0, 90.0);
    let mut acc = 0.0;
    let n = 1440;
    for m in 0..n {
        let t = Time::new(start + 60.0 * m as f64);
        let alt = model
            .sun_horizontal(&s, t, Time::new(69.184))
            .expect("sun")
            .altitude_rad;
        acc += alt.sin();
    }
    let mean = acc / n as f64;
    let analytic = (EPS0_DEG * DEG).sin();
    assert!(
        (mean - analytic).abs() < 1e-3,
        "daily mean sin(alt) {mean} vs sin(eps) {analytic}"
    );
    let _ = AU;
}
