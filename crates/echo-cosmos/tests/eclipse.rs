//! 日食と月の満ち欠けの幾何（`echo_cosmos::eclipse`）の検証（T-0086）。
//!
//! 照合の値：
//! - 解析的な特殊値（幾何の解析解、位相角の極限）。
//! - 影の長さ・本影の半径の検算値（PH-18-052 のカードの §10 L1）。
//! - 2026-08-12 の皆既日食：NASA GSFC（Espenak）の公表値。
//!   https://eclipse.gsfc.nasa.gov/SEpath/SEpath2001/SE2026Aug12Tpath.html
//!   最大食 17:45:53.8 UT、65°13.5′N、25°13.7′W（WGS 84）。
//! - ΔT：USNO の長期予測（https://maia.usno.navy.mil/ser7/deltat.preds）。2026.50 年 69.11 s、
//!   2026.75 年 69.09 s の間を、2026-08-12（2026.61 年）で線形に補間して 69.10 s。予測値である。
//!   1 s の誤差は中心線の経度を 0.004° 動かす（地球の自転 15°/h）。時刻の許容 120 秒には影響しない。

use std::f64::consts::{FRAC_PI_2, PI};

use echo_core::units::{Length, Time};
use echo_cosmos::eclipse::{
    Geodetic, OBLIQUITY_J2000_RAD, bright_limb_right_component, central_point,
    ecliptic_longitude_latitude, elongation_rad, greatest_eclipse, illuminated_fraction,
    new_moon_time, obscuration, observer_position_icrs, shadow_axis_distance, umbra_length,
    zenith_icrs,
};
use echo_cosmos::ephemeris::{Body, Ephemeris, j2000_initial_states};

const DAY: f64 = 86_400.0;
const J2000_JD: f64 = 2_451_545.0;
/// 2026-08-12 00:00 UT の JD（＝ 2026-08-12 00:00 TDB ではなく UT の 0 時。JD n.5）。
const JD_2026_08_12_0H: f64 = 2_461_264.5;
/// ΔT（秒）。USNO の長期予測（deltat.preds）の 2026-08-12 への線形補間。予測値。
const DELTA_T_2026_S: f64 = 69.10;

fn param_default(text: &str, table: &str) -> f64 {
    let value: toml::Value = toml::from_str(text).expect("toml");
    let mut node = &value;
    for key in table.split('.') {
        node = node
            .get(key)
            .unwrap_or_else(|| panic!("missing key {key} in {table}"));
    }
    node.get("default")
        .and_then(|d| d.as_float())
        .unwrap_or_else(|| panic!("no default for {table}"))
}

fn integrate_default() -> Ephemeris {
    let states = j2000_initial_states().expect("states");
    Ephemeris::integrate(
        &states,
        Time::new(-365.25 * DAY),
        Time::new(28.0 * 365.25 * DAY),
    )
    .expect("integrate")
}

fn jd_tdb_to_t(jd: f64) -> f64 {
    (jd - J2000_JD) * DAY
}

fn v(x: f64, y: f64, z: f64) -> [Length; 3] {
    [Length::new(x), Length::new(y), Length::new(z)]
}

#[test]
fn umbra_length_matches_card_check_values() {
    let sun_r = Length::new(param_default(
        include_str!("../../../params/astro/sun.toml"),
        "astro.sun.radius",
    ));
    let earth_r = Length::new(param_default(
        include_str!("../../../params/astro/earth.toml"),
        "astro.earth.mean_radius",
    ));
    let moon_r = Length::new(param_default(
        include_str!("../../../params/astro/moon.toml"),
        "astro.moon.mean_radius",
    ));
    let au = Length::new(param_default(
        include_str!("../../../params/astro/sun.toml"),
        "astro.au",
    ));
    let d_em = Length::new(param_default(
        include_str!("../../../params/astro/moon.toml"),
        "astro.moon.semi_major_axis",
    ));

    // 地球の本影の長さ（PH-18-052 §10 L1、検算値 1.383e9 m）。
    let l_e = umbra_length(sun_r, earth_r, au).value();
    eprintln!("Earth umbra length {l_e:.6e} m (card 1.383e9)");
    assert!(((l_e - 1.383e9) / 1.383e9).abs() < 1e-3);

    // 月の本影の長さ（検算値 3.745e8 m）。地球までの距離 3.844e8 m より短いので金環になる。
    let l_m = umbra_length(sun_r, moon_r, au).value();
    eprintln!(
        "Moon umbra length {l_m:.6e} m (card 3.745e8), Earth-Moon {:.6e} m",
        d_em.value()
    );
    assert!(((l_m - 3.745e8) / 3.745e8).abs() < 1e-3);
    assert!(
        l_m < d_em.value(),
        "the lunar umbra should end before Earth at the mean distance"
    );

    // 地球の本影の半径（月の距離で）。検算値は約 4600 km、月の半径の約 2.6 倍。
    let r_at_moon = echo_cosmos::eclipse::umbra_radius(earth_r, Length::new(l_e), d_em).value();
    let ratio = r_at_moon / moon_r.value();
    eprintln!(
        "Earth umbra radius at lunar distance {r_at_moon:.6e} m, ratio to Moon radius {ratio:.4}"
    );
    assert!(((r_at_moon - 4.6e6) / 4.6e6).abs() < 1e-2);
}

#[test]
fn shadow_axis_distance_analytic() {
    // 軸は z 方向、月は y 方向に 3e6 m ずれる。地心から軸までの距離は 3e6 m（解析解）。
    let d = shadow_axis_distance(v(0.0, 0.0, -1.5e11), v(0.0, 3.0e6, 0.0)).value();
    assert!(((d - 3.0e6) / 3.0e6).abs() < 1e-6, "distance {d}");
}

#[test]
fn illuminated_fraction_limits() {
    let d = 3.844e8;
    let obs = v(0.0, 0.0, 0.0);
    let moon = v(d, 0.0, 0.0);
    // 太陽が観測者の背後（−x 方向）：満月。
    let full = illuminated_fraction(v(-1.0e13, 0.0, 0.0), moon, obs);
    assert!((full - 1.0).abs() < 1e-9, "full {full}");
    // 太陽が月の背後（+x 方向）：新月。
    let new = illuminated_fraction(v(1.0e13, 0.0, 0.0), moon, obs);
    assert!(new.abs() < 1e-9, "new {new}");
    // 太陽が +y 方向の無限遠：上弦か下弦。k = 1/2（有限の距離による誤差 4e-5 を許す）。
    let half = illuminated_fraction(v(0.0, 1.0e13, 0.0), moon, obs);
    assert!((half - 0.5).abs() < 1e-4, "half {half}");
}

#[test]
fn elongation_and_ecliptic_frame_analytic() {
    let e = elongation_rad(v(0.0, 1.0e13, 0.0), v(3.844e8, 0.0, 0.0));
    assert!((e - FRAC_PI_2).abs() < 1e-12, "elongation {e}");
    // 北天の極（ICRS の z 軸）の黄緯は 90° − ε。
    let (_, lat) = ecliptic_longitude_latitude(v(0.0, 0.0, 1.0));
    assert!(
        (lat - (FRAC_PI_2 - OBLIQUITY_J2000_RAD)).abs() < 1e-12,
        "lat {lat}"
    );
    // ICRS の x 軸は黄経 0、y 軸の黄経は 90°（黄緯 0）。
    let (lon_x, _) = ecliptic_longitude_latitude(v(1.0, 0.0, 0.0));
    let (lon_y, lat_y) = ecliptic_longitude_latitude(v(0.0, 1.0, 0.0));
    assert!(lon_x.abs() < 1e-12);
    assert!((lon_y - FRAC_PI_2).abs() < 1e-12);
    // ICRS の y 軸は黄道の下側（黄緯 −ε）に見える。
    assert!((lat_y + OBLIQUITY_J2000_RAD).abs() < 1e-12, "lat_y {lat_y}");
}

#[test]
fn obliquity_constant_matches_params_earth() {
    let p = param_default(
        include_str!("../../../params/astro/earth.toml"),
        "astro.earth.obliquity",
    );
    assert!((p - OBLIQUITY_J2000_RAD).abs() < 1e-15);
}

/// 受け入れ条件は 2 分・0.5°。実測（2026-12-23）に合わせて、時刻は 30 秒まで絞る
/// （光の伝わる時間を抜くと約 40 秒、EIH の三体の項を誤ると約 70 秒動く）。
#[test]
fn eclipse_2026_08_12_matches_nasa() {
    let e = integrate_default();
    // 新月（離角の極小）をまず探し、その前後 1 時間で最大食（軸の距離の極小）を探す。
    let jd_guess_lo = 2_461_263.5; // 2026-08-11 0h TDB
    let jd_guess_hi = 2_461_265.5; // 2026-08-13 0h TDB
    let t_nm = new_moon_time(
        &e,
        Time::new(jd_tdb_to_t(jd_guess_lo)),
        Time::new(jd_tdb_to_t(jd_guess_hi)),
    )
    .expect("new moon");
    let (t_max, dist) = greatest_eclipse(
        &e,
        Time::new(t_nm.value() - 3600.0),
        Time::new(t_nm.value() + 3600.0),
    )
    .expect("greatest eclipse");
    // 極小が区間の内側にあること（端ではないこと）。
    assert!((t_max.value() - (t_nm.value() - 3600.0)).abs() > 60.0);
    assert!((t_max.value() - (t_nm.value() + 3600.0)).abs() > 60.0);

    // TDB から UT へ（UT = TT − ΔT。TDB と TT の差は無視）。
    let jd_ut = J2000_JD + t_max.value() / DAY - DELTA_T_2026_S / DAY;
    let ut_minutes = (jd_ut - JD_2026_08_12_0H) * 1440.0;
    let nasa_minutes = 17.0 * 60.0 + 45.0 + 53.8 / 60.0; // 17:45:53.8 UT
    let dt_s = (ut_minutes - nasa_minutes) * 60.0;
    eprintln!(
        "greatest eclipse: {ut_minutes:.4} min UT (17:45:53.8 = {nasa_minutes:.4}), diff {dt_s:.2} s"
    );
    eprintln!(
        "shadow axis distance at maximum {:.6e} m (Earth radius 6.371e6 m)",
        dist.value()
    );
    // すべての照合を集めてから判定する（途中で止めず、ずれの全体を報告するため）。
    let mut failures = Vec::new();
    if dt_s.abs() >= 30.0 {
        failures.push(format!("time differs by {dt_s:.1} s (limit 30 s)"));
    }
    if dist.value() >= 6.371e6 {
        failures.push("the axis must pass within the Earth at maximum".to_string());
    }

    // 診断：NASA の時刻（UT 17:45:53.8、TDB に換算）での中心線の点。時刻のずれを除いた幾何の照合。
    let t_nasa = Time::new(
        (JD_2026_08_12_0H + nasa_minutes / 1440.0 - J2000_JD + DELTA_T_2026_S / DAY) * DAY,
    );
    let cp_nasa =
        central_point(&e, t_nasa, Time::new(DELTA_T_2026_S)).expect("central point at NASA time");
    eprintln!(
        "diagnostic: central point at the NASA time {:.4} N, {:.4} E",
        cp_nasa.latitude_rad.to_degrees(),
        cp_nasa.longitude_rad.to_degrees()
    );

    // 中心線の点（NASA: 65°13.5′N、25°13.7′W）。
    let cp = central_point(&e, t_max, Time::new(DELTA_T_2026_S)).expect("central point");
    let lat_deg = cp.latitude_rad.to_degrees();
    let lon_deg = cp.longitude_rad.to_degrees();
    let nasa_lat = 65.0 + 13.5 / 60.0;
    let nasa_lon = -(25.0 + 13.7 / 60.0);
    let dlat = lat_deg - nasa_lat;
    let dlon = lon_deg - nasa_lon;
    eprintln!(
        "central point {lat_deg:.4} N, {lon_deg:.4} E; NASA {nasa_lat:.4} N, {nasa_lon:.4} E; diff ({dlat:.4}, {dlon:.4}) deg"
    );
    if dlat.abs() >= 0.5 || dlon.abs() >= 0.5 {
        failures.push(format!(
            "central point off by ({dlat:.3}, {dlon:.3}) deg (limit 0.5)"
        ));
    }

    // 中心線の上では皆既（食分 1 以上）、少し離れると皆既ではない。
    let sun = e
        .light_time_geocentric_si(Body::Sun, t_max)
        .expect("sun")
        .map(Length::new);
    let moon = e
        .light_time_geocentric_si(Body::Moon, t_max)
        .expect("moon")
        .map(Length::new);
    let sun_r = Length::new(param_default(
        include_str!("../../../params/astro/sun.toml"),
        "astro.sun.radius",
    ));
    let moon_r = Length::new(param_default(
        include_str!("../../../params/astro/moon.toml"),
        "astro.moon.mean_radius",
    ));
    let tt = Time::new(t_max.value());
    let on_line = observer_position_icrs(cp, 0.0, tt, Time::new(DELTA_T_2026_S));
    let mag_on = obscuration(sun, moon, on_line, sun_r, moon_r);
    let off = Geodetic {
        latitude_rad: cp.latitude_rad - 3.0_f64.to_radians(),
        longitude_rad: cp.longitude_rad,
    };
    let off_line = observer_position_icrs(off, 0.0, tt, Time::new(DELTA_T_2026_S));
    let mag_off = obscuration(sun, moon, off_line, sun_r, moon_r);
    eprintln!("obscuration on the central line {mag_on:.5}, 3 deg south {mag_off:.5}");
    if mag_on < 1.0 {
        failures.push(format!("central line should be total: {mag_on}"));
    }
    if mag_off >= 1.0 {
        failures.push(format!("3 deg off the line should not be total: {mag_off}"));
    }
    assert!(failures.is_empty(), "eclipse checks failed: {failures:?}");
}

/// 上弦（λ_月 − λ_太陽 = +π/2）、下弦（−π/2）の時刻を、区間 [jd_lo, jd_hi] の中で探す。
fn quarter_time(e: &Ephemeris, jd_lo: f64, jd_hi: f64, target: f64) -> f64 {
    let f = |t: f64| {
        let s = e.geocentric_si(Body::Sun, Time::new(t)).expect("sun");
        let m = e.geocentric_si(Body::Moon, Time::new(t)).expect("moon");
        let (ls, _) = ecliptic_longitude_latitude(s.map(Length::new));
        let (lm, _) = ecliptic_longitude_latitude(m.map(Length::new));
        let d = (lm - ls - target).rem_euclid(2.0 * PI);
        if d > PI { d - 2.0 * PI } else { d }
    };
    // 1 日刻みで、連続的に負から正へ変わる区間（周期の折り返しを除く）を探す。
    let mut found = None;
    let mut jd = jd_lo;
    while jd < jd_hi {
        let (a, b) = (jd_tdb_to_t(jd), jd_tdb_to_t(jd + 1.0));
        let (fa, fb) = (f(a), f(b));
        if fa < 0.0 && fb >= 0.0 && fb - fa < PI {
            found = Some((a, b));
            break;
        }
        jd += 1.0;
    }
    let (mut lo, mut hi) = found.expect("a quarter moon in the window");
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

#[test]
fn moon_phase_orientation_differs_between_hemispheres() {
    let e = integrate_default();
    let dt = Time::new(DELTA_T_2026_S);
    let north = Geodetic {
        latitude_rad: 35.0_f64.to_radians(),
        longitude_rad: 0.0,
    };
    let south = Geodetic {
        latitude_rad: -35.0_f64.to_radians(),
        longitude_rad: 0.0,
    };
    // 2026 年の上弦と下弦（TDB の JD で範囲を指定）。
    let cases = [
        ("first quarter", FRAC_PI_2, 2_461_040.5, 2_461_080.5),
        ("last quarter", -FRAC_PI_2, 2_461_040.5, 2_461_080.5),
    ];
    for (name, target, lo, hi) in cases {
        let t = quarter_time(&e, lo, hi, target);
        let tt = Time::new(t);
        let sun = e
            .geocentric_si(Body::Sun, tt)
            .expect("sun")
            .map(Length::new);
        let moon = e
            .geocentric_si(Body::Moon, tt)
            .expect("moon")
            .map(Length::new);
        let k = illuminated_fraction(sun, moon, v(0.0, 0.0, 0.0));
        let obs_n = observer_position_icrs(north, 0.0, tt, dt);
        let obs_s = observer_position_icrs(south, 0.0, tt, dt);
        let z_n = zenith_icrs(north, tt, dt);
        let z_s = zenith_icrs(south, tt, dt);
        let r_n = bright_limb_right_component(sun, moon, obs_n, z_n);
        let r_s = bright_limb_right_component(sun, moon, obs_s, z_s);
        eprintln!("{name}: k(geocentric) {k:.4}; north right-component {r_n:+.4}, south {r_s:+.4}");
        assert!((k - 0.5).abs() < 0.01, "k {k}");
        // 北半球では上弦は右が光り（正）、下弦は左が光る（負）。南半球では左右が逆。
        let expect_north_positive = target > 0.0;
        assert_eq!(
            r_n > 0.0,
            expect_north_positive,
            "north orientation for {name}"
        );
        assert_eq!(
            r_s > 0.0,
            !expect_north_positive,
            "south orientation for {name}"
        );
    }
}

#[test]
fn synodic_new_moon_is_at_zero_elongation() {
    let e = integrate_default();
    let t = new_moon_time(
        &e,
        Time::new(jd_tdb_to_t(2_461_263.5)),
        Time::new(jd_tdb_to_t(2_461_265.5)),
    )
    .expect("new moon");
    let sun = e.geocentric_si(Body::Sun, t).expect("sun").map(Length::new);
    let moon = e
        .geocentric_si(Body::Moon, t)
        .expect("moon")
        .map(Length::new);
    let el = elongation_rad(sun, moon);
    // 黄経の合では、角距離の最小は月の黄緯（最大 約 5.1°）に等しい。0 ではない。
    let (_, lat_moon) = ecliptic_longitude_latitude(moon);
    eprintln!(
        "minimum elongation at the new moon {el:.4e} rad, moon ecliptic latitude {lat_moon:.4e} rad"
    );
    assert!(el < 6.0_f64.to_radians(), "elongation {el}");
    assert!(
        (el - lat_moon.abs()).abs() < 0.05_f64.to_radians(),
        "elongation {el} vs |beta| {}",
        lat_moon.abs()
    );
    let k = illuminated_fraction(sun, moon, v(0.0, 0.0, 0.0));
    assert!(k < 1e-3, "k {k}");
}
