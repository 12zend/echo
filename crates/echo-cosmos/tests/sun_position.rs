//! 太陽の方位・高度の照合（JPL Horizons）と、わざと因子を外したときの失敗の確認（T-0073）。
//!
//! 照合値：`data/cosmos/horizons_sun_azel.csv`（問い合わせ条件はファイルの冒頭に記す）。
//! 大気差なし、観測地（地心ではなく）、見かけの位置（光行差・歳差・章動を含む）。
//!
//! 本モデルは章動を含まない。誤差の見積もり（度）：
//! - 章動（黄経 ±17″、春分点の赤経の補正 ≤ 17″）：約 0.005°
//! - JPL 近似位置の平均要素（名目 20″ の黄経誤差）：約 0.006°
//! - 月による地球の揺れ（約 4670 km）：太陽方向で約 0.0018°
//! - UT1 − UTC（|DUT1| ≤ 0.9 s）：地球回転で最大 0.0038°
//! - 日周光行差・極運動：約 0.0001°
//!
//! 時刻は UTC を UT1 とみなし、TT = UT1 + 69.184 s（TT − UT1 の ΔT）とした。

use echo_core::units::{Length, Time};
use echo_cosmos::earth::EarthCorrections;
use echo_cosmos::earth::EarthModel;
use echo_cosmos::planet::Site;

const DELTA_T_S: f64 = 69.184;

struct Row {
    id: String,
    utc_s: f64,
    lon_deg: f64,
    lat_deg: f64,
    az_deg: f64,
    el_deg: f64,
}

fn rows() -> Vec<Row> {
    let text = include_str!("../../../data/cosmos/horizons_sun_azel.csv");
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("id,") && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            Row {
                id: f[0].to_string(),
                utc_s: f[1].parse().expect("utc"),
                lon_deg: f[2].parse().expect("lon"),
                lat_deg: f[3].parse().expect("lat"),
                az_deg: f[4].parse().expect("az"),
                el_deg: f[5].parse().expect("el"),
            }
        })
        .collect()
}

fn site(lon_deg: f64, lat_deg: f64) -> Site {
    Site {
        longitude_east_rad: lon_deg.to_radians(),
        geodetic_latitude_rad: lat_deg.to_radians(),
        height: Length::new(0.0),
    }
}

/// 方位の差を −180〜180 度に戻す。
fn az_diff(a: f64, b: f64) -> f64 {
    (a - b + 540.0).rem_euclid(360.0) - 180.0
}

/// 1 点の比較結果。
struct Diff {
    id: String,
    d_az: f64,
    d_el: f64,
    /// 2 つの方向の角距離（度）。天頂付近では方位の差が大きく見えるので、こちらを判定に使う。
    separation: f64,
}

/// 各照合点の比較結果。
fn errors(model: &EarthModel) -> Vec<Diff> {
    rows()
        .iter()
        .map(|r| {
            let s = model
                .sun_horizontal(
                    &site(r.lon_deg, r.lat_deg),
                    Time::new(r.utc_s + DELTA_T_S),
                    Time::new(DELTA_T_S),
                )
                .expect("sun");
            let az = s.azimuth_rad.to_degrees();
            let el = s.altitude_rad.to_degrees();
            let (a1, h1) = (az.to_radians(), el.to_radians());
            let (a2, h2) = (r.az_deg.to_radians(), r.el_deg.to_radians());
            let cos_sep = h1.sin() * h2.sin() + h1.cos() * h2.cos() * (a1 - a2).cos();
            Diff {
                id: r.id.clone(),
                d_az: az_diff(az, r.az_deg),
                d_el: el - r.el_deg,
                separation: cos_sep.clamp(-1.0, 1.0).acos().to_degrees(),
            }
        })
        .collect()
}

fn max_separation(errs: &[Diff]) -> f64 {
    errs.iter().map(|d| d.separation).fold(0.0, f64::max)
}

#[test]
fn sun_position_matches_horizons_within_one_hundredth_degree() {
    let model = EarthModel::new().expect("earth model");
    let errs = errors(&model);
    eprintln!("id    d_az(deg)    d_el(deg)   separation(deg)");
    for d in &errs {
        eprintln!(
            "{}  {:+.5}  {:+.5}  {:.5}",
            d.id, d.d_az, d.d_el, d.separation
        );
    }
    assert!(errs.len() >= 12, "need at least 12 reference points");
    let m = max_separation(&errs);
    eprintln!("max separation = {m:.5} deg over {} points", errs.len());
    assert!(m < 0.01, "max separation {m} deg");
    // 高度の差も 0.01° 以内（方位は天頂付近の点を除いて見る）。
    for d in &errs {
        assert!(
            d.d_el.abs() < 0.01,
            "{} altitude difference {}",
            d.id,
            d.d_el
        );
    }
}

#[test]
fn lead_reference_point_2026_01_01_is_reproduced() {
    // リードが取得した 2026-01-01 00:00 UT、東経 20°・北緯 50° の値（方位 36.085803°、高度 −59.132420°）。
    let model = EarthModel::new().expect("earth model");
    let errs = errors(&model);
    let d = errs.iter().find(|d| d.id == "P10").expect("P10 present");
    assert!(d.separation < 0.01, "P10 separation {}", d.separation);
}

/// わざと外すと失敗すること（因子が効いていることの確認）。
fn knocked(corr: EarthCorrections) -> f64 {
    let mut model = EarthModel::new().expect("earth model");
    model.corrections = corr;
    max_separation(&errors(&model))
}

#[test]
fn precession_is_needed_for_the_comparison() {
    let m = knocked(EarthCorrections {
        precession: false,
        ..EarthCorrections::default()
    });
    eprintln!("without precession: max {m:.5} deg");
    assert!(
        m > 0.01,
        "removing precession should break the comparison, got {m}"
    );
}

#[test]
fn light_time_aberration_is_needed_for_the_comparison() {
    let m = knocked(EarthCorrections {
        aberration: false,
        ..EarthCorrections::default()
    });
    eprintln!("without aberration: max {m:.5} deg");
    assert!(
        m > 0.01,
        "removing aberration should break the comparison, got {m}"
    );
}

#[test]
fn sidereal_versus_solar_day_is_needed_for_the_comparison() {
    let m = knocked(EarthCorrections {
        sidereal_day: false,
        ..EarthCorrections::default()
    });
    eprintln!("without sidereal correction: max {m:.5} deg");
    assert!(
        m > 0.01,
        "using the solar day only should break the comparison, got {m}"
    );
}

/// 視差の効果は、観測地の半径 / 1 au ≈ 6378 km / 1.496e8 km ≈ 0.00244° 以下であるはず。
/// 照合の判定（0.01°）には効かない小さな因子なので、「外すと失敗する」ではなく、
/// 外したときの方向の変化が理論の大きさ（0.0024° 程度）になることを確かめる。
#[test]
fn parallax_effect_has_the_expected_size() {
    let with = EarthModel::new().expect("earth model");
    let mut without = EarthModel::new().expect("earth model");
    without.corrections.parallax = false;
    let mut largest: f64 = 0.0;
    for r in rows() {
        let s = site(r.lon_deg, r.lat_deg);
        let t = Time::new(r.utc_s + DELTA_T_S);
        let dt = Time::new(DELTA_T_S);
        let a = with.sun_horizontal(&s, t, dt).expect("sun");
        let b = without.sun_horizontal(&s, t, dt).expect("sun");
        let cos_sep = a.altitude_rad.sin() * b.altitude_rad.sin()
            + a.altitude_rad.cos() * b.altitude_rad.cos() * (a.azimuth_rad - b.azimuth_rad).cos();
        let sep = cos_sep.clamp(-1.0, 1.0).acos().to_degrees();
        largest = largest.max(sep);
    }
    eprintln!("parallax effect (largest over points): {largest:.5} deg");
    let expected = (6_378_137.0f64 / 149_597_870_700.0).to_degrees();
    assert!(
        largest > 0.5 * expected && largest < 1.1 * expected,
        "effect {largest} vs {expected}"
    );
}
