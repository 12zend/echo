//! `[place_time]` と `[params]` の上書き（T-0082）。
//!
//! 比較対象：太陽の角半径は asin(R / d)（R は太陽半径、d は観測地から太陽までの距離）。
//! 太陽方向の高度は `echo-cosmos` の `EarthModel` を、上書きを入れた ParamSet から直接評価したもの。
//! 既定の場合は 2026-01-20（近日点の前後、地球–太陽距離は約 0.983 au）なので、
//! 角半径は 1 au の値より大きい。

use std::path::PathBuf;

use echo_cli::config::SceneFile;
use echo_cli::{atmos, load_registry, setup};
use echo_core::units::{Length, Time};
use echo_cosmos::earth::EarthModel;
use echo_cosmos::planet::Site;
use echo_params::{Overrides, ParamSet};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// D1 のテキストを、大気の経路数を減らして返す（テストを速くするため。太陽の位置は変えない）。
fn d1_table(overrides: &[(&str, f64)]) -> toml::Value {
    let text =
        std::fs::read_to_string(repo().join("scenes/d1_window_glass.echo.toml")).expect("D1");
    let mut table: toml::Value = toml::from_str(&text).expect("parse D1");
    table["atmosphere"]["paths"] = toml::Value::Integer(200);
    if !overrides.is_empty() {
        let mut params = toml::map::Map::new();
        for &(id, v) in overrides {
            params.insert(id.to_string(), toml::Value::Float(v));
        }
        table
            .as_table_mut()
            .unwrap()
            .insert("params".into(), toml::Value::Table(params));
    }
    table
}

fn build(overrides: &[(&str, f64)]) -> setup::RenderSetup {
    let table = d1_table(overrides);
    let file: SceneFile = toml::from_str(&toml::to_string(&table).unwrap()).expect("scene");
    let registry = load_registry(&repo().join("params")).expect("params");
    setup::build_from_file(&file, &repo().join("scenes"), &registry).expect("build")
}

/// D1 の `[place_time]` と同じ場所・時刻・ΔT（scenes/d1_window_glass.echo.toml）。
fn d1_place() -> (Site, Time, Time) {
    let site = Site {
        longitude_east_rad: 0.0,
        geodetic_latitude_rad: 40.0_f64.to_radians(),
        height: Length::new(0.0),
    };
    let delta_t = Time::new(69.2);
    let tt = Time::new(atmos::parse_utc("2026-01-20T12:12:00Z").expect("utc") + delta_t.value());
    (site, tt, delta_t)
}

fn earth_with(overrides: &[(&str, f64)]) -> (EarthModel, ParamSet) {
    let reg = load_registry(&repo().join("params")).expect("params");
    let mut o = Overrides::new();
    for &(id, v) in overrides {
        o.set(id, v);
    }
    let params = reg.with_overrides(&o).expect("param set");
    (EarthModel::from_params(&params).expect("earth"), params)
}

#[test]
fn default_sun_disk_follows_the_distance_at_the_render_time() {
    // 既定：角半径 = asin(R / d)（d は EarthModel の観測地からの距離）。1 au より大きい（近日点の前後）。
    let setup = build(&[]);
    let (earth, params) = earth_with(&[]);
    let (site, tt, delta_t) = d1_place();
    let h = earth.sun_horizontal(&site, tt, delta_t).expect("sun");
    let radius = params
        .get::<Length>("astro.sun.radius")
        .expect("radius")
        .value();
    let expected = (radius / h.distance.value()).asin();
    assert!(
        (setup.sun_half_angle - expected).abs() < 1e-12,
        "half angle {} vs {expected}",
        setup.sun_half_angle
    );
    let one_au = radius / 1.495_978_707e11;
    assert!(
        setup.sun_half_angle > one_au,
        "{} vs 1 au {one_au}",
        setup.sun_half_angle
    );
}

#[test]
fn eccentricity_override_changes_the_sun_disk_and_is_recorded() {
    let base = build(&[]);
    let eccentric = build(&[("astro.earth.eccentricity", 0.1)]);

    // 上書きは再現メタデータに残る。
    let ids: Vec<&str> = eccentric
        .non_default
        .iter()
        .map(|d| d.id.as_str())
        .collect();
    assert!(ids.contains(&"astro.earth.eccentricity"), "{ids:?}");
    assert!(base.non_default.is_empty());

    // 角半径は上書きした軌道の距離から。独立に計算した値と一致する。
    let (earth, params) = earth_with(&[("astro.earth.eccentricity", 0.1)]);
    let (site, tt, delta_t) = d1_place();
    let h = earth.sun_horizontal(&site, tt, delta_t).expect("sun");
    let radius = params
        .get::<Length>("astro.sun.radius")
        .expect("radius")
        .value();
    let expected = (radius / h.distance.value()).asin();
    assert!((eccentric.sun_half_angle - expected).abs() < 1e-12);
    assert!((eccentric.sun_half_angle - base.sun_half_angle).abs() > 1e-6);
}

#[test]
fn axial_tilt_override_moves_the_sun_at_the_place_and_time() {
    // 傾きの上書きは [place_time] の太陽方向に効く。CLI の方向は EarthModel の高度と一致する。
    let (site, tt, delta_t) = d1_place();
    let tilt = 0.3;
    let base = build(&[]);
    let tilted = build(&[("env.planet.axial_tilt", tilt)]);
    let (earth, _) = earth_with(&[("env.planet.axial_tilt", tilt)]);
    let altitude = earth
        .sun_horizontal(&site, tt, delta_t)
        .expect("sun")
        .altitude_rad;
    // 方向の y 成分は sin(高度)。
    assert!(
        (tilted.sun_direction.y - altitude.sin()).abs() < 1e-9,
        "y {} vs {}",
        tilted.sun_direction.y,
        altitude.sin()
    );
    assert!((tilted.sun_direction.y - base.sun_direction.y).abs() > 1e-4);
    assert!(
        tilted
            .non_default
            .iter()
            .any(|d| d.id == "env.planet.axial_tilt")
    );
}
