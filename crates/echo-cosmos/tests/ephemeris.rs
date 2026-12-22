//! N 体の表（`echo_cosmos::ephemeris`）の検証（T-0086）。
//!
//! 照合の値はすべて実装と独立：
//! - 初期値の GM と月・太陽の地心方向：JPL Horizons（DE441）の取得結果（`data/cosmos/`）。
//! - GM の照合：`params/astro/*.toml`（IAU 2015 の公称値、JPL の DE440 の値）。
//! - 朔望月：平均朔望月 29.530589 日（Meeus, Astronomical Algorithms の値）。
//! - 太陽の方向：T-0073 の地球の軌道モデル（`EarthModel`、JPL 近似位置）。
//!
//! 時刻は J2000.0 TDB からの秒（TDB と TT の差 1.7 ms は無視する）。

use std::f64::consts::{PI, TAU};

use echo_core::units::{Length, Time};
use echo_cosmos::earth::EarthModel;
use echo_cosmos::eclipse::{OBLIQUITY_J2000_RAD, ecliptic_longitude_latitude};
use echo_cosmos::ephemeris::{Body, Ephemeris, j2000_initial_states};

const DAY: f64 = 86_400.0;
const JULIAN_YEAR_DAYS: f64 = 365.25;
const J2000_JD: f64 = 2_451_545.0;

/// 積分の範囲：元期の 1 年前から 28 年後まで。
fn integrate_default() -> Ephemeris {
    let states = j2000_initial_states().expect("initial states");
    Ephemeris::integrate(
        &states,
        Time::new(-JULIAN_YEAR_DAYS * DAY),
        Time::new(28.0 * JULIAN_YEAR_DAYS * DAY),
    )
    .expect("integrate")
}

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

fn angle_rad(a: [f64; 3], b: [f64; 3]) -> f64 {
    let c = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let cn = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    cn.atan2(d)
}

fn jd_tdb_to_t(jd: f64) -> f64 {
    (jd - J2000_JD) * DAY
}

/// 太陽と月の黄経差（月 − 太陽）を [0, 2π) で返す。
fn lambda_difference(e: &Ephemeris, t: f64) -> f64 {
    let s = e.geocentric_si(Body::Sun, Time::new(t)).expect("sun");
    let m = e.geocentric_si(Body::Moon, Time::new(t)).expect("moon");
    let (ls, _) = ecliptic_longitude_latitude(s.map(Length::new));
    let (lm, _) = ecliptic_longitude_latitude(m.map(Length::new));
    (lm - ls).rem_euclid(TAU)
}

/// 黄経差を (−π, π] に写す。新月（差が 0 を通過）で符号が負から正に変わる。
fn signed_lambda_difference(e: &Ephemeris, t: f64) -> f64 {
    let d = lambda_difference(e, t);
    if d > PI { d - TAU } else { d }
}

/// Horizons の地心の状態（ICRF、幾何学的）を、指定した天体（"Sun" または "Moon"）について読む。
/// 各要素は (JD TDB, 位置（m）)。
fn load_horizons(body_name: &str) -> Vec<(f64, [f64; 3])> {
    // 各行：jd_tdb, date, body, target, x, y, z（km）。
    let text = include_str!("../../../data/cosmos/horizons_geocentric_check.csv");
    text.lines()
        .skip(1)
        .filter_map(|line| {
            let cols: Vec<&str> = line.split(',').collect();
            if cols[2] != body_name {
                return None;
            }
            let jd: f64 = cols[0].parse().expect("jd");
            Some((
                jd,
                [
                    cols[4].parse::<f64>().expect("x") * 1.0e3,
                    cols[5].parse::<f64>().expect("y") * 1.0e3,
                    cols[6].parse::<f64>().expect("z") * 1.0e3,
                ],
            ))
        })
        .collect()
}

#[test]
fn initial_gm_agrees_with_params() {
    let states = j2000_initial_states().expect("states");
    let sun_params = param_default(
        include_str!("../../../params/astro/sun.toml"),
        "astro.sun.gm",
    );
    let earth_params = param_default(
        include_str!("../../../params/astro/earth.toml"),
        "astro.earth.gm",
    );
    let moon_params = param_default(
        include_str!("../../../params/astro/moon.toml"),
        "astro.moon.gm",
    );
    let get = |b: Body| {
        states
            .iter()
            .find(|s| s.body == b)
            .expect("body")
            .gm
            .m3_per_s2()
    };
    // 相対差を報告する。DE441（Horizons）と DE440（params）の違いを含む。
    for (name, params, horizons, tol) in [
        ("sun", sun_params, get(Body::Sun), 1e-9),
        ("earth", earth_params, get(Body::Earth), 1e-9),
        ("moon", moon_params, get(Body::Moon), 1e-7),
    ] {
        let rel = (horizons - params).abs() / params;
        eprintln!("GM {name}: params {params:e}, horizons {horizons:e}, rel {rel:e}");
        assert!(rel < tol, "{name}: rel {rel} >= {tol}");
    }
}

#[test]
fn geocentric_moon_and_sun_agree_with_horizons_at_13_epochs() {
    let e = integrate_default();
    let moon_rows = load_horizons("Moon");
    let sun_rows = load_horizons("Sun");
    assert!(moon_rows.len() >= 10, "need 10 or more epochs");
    assert_eq!(moon_rows.len(), sun_rows.len());
    eprintln!("epoch(JD TDB)  moon_dir_err_deg  moon_dist_rel  sun_dir_err_deg");
    let mut worst_moon: f64 = 0.0;
    let mut worst_sun: f64 = 0.0;
    for ((jd, horizons_moon), (jd_sun, horizons_sun)) in moon_rows.iter().zip(sun_rows.iter()) {
        assert_eq!(jd, jd_sun, "epochs must match");
        let t = Time::new(jd_tdb_to_t(*jd));
        let ours_moon = e.geocentric_si(Body::Moon, t).expect("moon");
        let ours_sun = e.geocentric_si(Body::Sun, t).expect("sun");
        let dm = angle_rad(ours_moon, *horizons_moon).to_degrees();
        let dist_rel = (norm(ours_moon) - norm(*horizons_moon)).abs() / norm(*horizons_moon);
        let ds = angle_rad(ours_sun, *horizons_sun).to_degrees();
        eprintln!("{jd:.3}  {dm:.6}  {dist_rel:.3e}  {ds:.6}");
        worst_moon = worst_moon.max(dm);
        worst_sun = worst_sun.max(ds);
    }
    eprintln!(
        "worst moon direction error {worst_moon} deg, worst sun direction error {worst_sun} deg"
    );
    assert!(
        worst_moon < 0.05,
        "moon direction error {worst_moon} deg >= 0.05"
    );
    assert!(
        worst_sun < 0.01,
        "sun direction error {worst_sun} deg >= 0.01"
    );
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[test]
fn energy_and_angular_momentum_are_conserved() {
    let e = integrate_default();
    let (e0, l0) = e
        .energy_and_angular_momentum(Time::new(0.0))
        .expect("state");
    let l0n = norm(l0);
    let mut worst_e: f64 = 0.0;
    let mut worst_l: f64 = 0.0;
    // 1 年ごとに評価する（節点の上の値なので補間の影響はない）。
    let mut t = -JULIAN_YEAR_DAYS * DAY;
    while t <= 27.0 * JULIAN_YEAR_DAYS * DAY {
        let (en, ln) = e.energy_and_angular_momentum(Time::new(t)).expect("state");
        let de = ((en - e0) / e0).abs();
        let dl = norm([ln[0] - l0[0], ln[1] - l0[1], ln[2] - l0[2]]) / l0n;
        worst_e = worst_e.max(de);
        worst_l = worst_l.max(dl);
        t += JULIAN_YEAR_DAYS * DAY;
    }
    eprintln!("relative energy error (max over 28 yr, 1 yr samples): {worst_e:e}");
    eprintln!("relative angular momentum error: {worst_l:e}");
    assert!(worst_e < 1e-8, "energy drift {worst_e}");
    assert!(worst_l < 1e-9, "angular momentum drift {worst_l}");
}

#[test]
fn convergence_with_step_size_is_fourth_order() {
    let states = j2000_initial_states().expect("states");
    // 節点の間隔は 0.4 日に固定し、歩の大きさだけを変える。
    let build = |step_days: f64, stride: usize| {
        Ephemeris::integrate_with_step(
            &states,
            Time::new(0.0),
            Time::new(27.0 * JULIAN_YEAR_DAYS * DAY),
            step_days * DAY,
            stride,
            true,
        )
        .expect("integrate")
    };
    let t_check = Time::new(26.0 * JULIAN_YEAR_DAYS * DAY);
    let e04 = build(0.4, 1);
    let e02 = build(0.2, 2);
    let e01 = build(0.1, 4);
    let p = |e: &Ephemeris| {
        let (pos, _) = e.state(Body::Moon, t_check).expect("state");
        pos.map(|x| x.value())
    };
    let (p04, p02, p01) = (p(&e04), p(&e02), p(&e01));
    let d_coarse = dist(p04, p02);
    let d_fine = dist(p02, p01);
    let ratio = d_coarse / d_fine;
    eprintln!("moon position difference, step 0.4 vs 0.2 d: {d_coarse:.3e} m");
    eprintln!("moon position difference, step 0.2 vs 0.1 d: {d_fine:.3e} m");
    eprintln!("ratio {ratio:.2} (4th order expects 16)");
    assert!(
        ratio > 8.0 && ratio < 32.0,
        "order check failed, ratio {ratio}"
    );
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

#[test]
fn synodic_month_mean_over_26_years() {
    let e = integrate_default();
    let t0 = jd_tdb_to_t(2_451_910.5); // 2001-01-01
    let t1 = jd_tdb_to_t(2_461_395.5); // 2026-12-21
    // 黄経差が 0 を負から正へ通過する時刻（合）を、0.5 日刻みの符号変化から二分法で求める。
    let mut conj = Vec::new();
    let mut t = t0;
    let mut prev = signed_lambda_difference(&e, t);
    while t < t1 {
        let next_t = t + 0.5 * DAY;
        let next = signed_lambda_difference(&e, next_t);
        if prev < 0.0 && next >= 0.0 && (next - prev).abs() < PI {
            let (mut lo, mut hi) = (t, next_t);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if signed_lambda_difference(&e, mid) < 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            conj.push(0.5 * (lo + hi));
        }
        prev = next;
        t = next_t;
    }
    assert!(conj.len() >= 300, "too few conjunctions: {}", conj.len());
    let n = conj.len() - 1;
    let mean_days = (conj[n] - conj[0]) / DAY / n as f64;
    let reference = 29.530_588_861; // Meeus, Astronomical Algorithms, 平均朔望月（日）
    let diff = (mean_days - reference).abs();
    eprintln!(
        "conjunctions: {}, mean synodic month (endpoints) {mean_days:.8} d, diff {diff:.2e} d",
        conj.len()
    );
    // O−C の解析：最小二乗の傾きと、残差の範囲。
    let k: Vec<f64> = (0..=n).map(|i| i as f64).collect();
    let y: Vec<f64> = conj.iter().map(|t| t / DAY).collect();
    let km = k.iter().sum::<f64>() / k.len() as f64;
    let ym = y.iter().sum::<f64>() / y.len() as f64;
    let slope = k
        .iter()
        .zip(&y)
        .map(|(a, b)| (a - km) * (b - ym))
        .sum::<f64>()
        / k.iter().map(|a| (a - km) * (a - km)).sum::<f64>();
    let resid: Vec<f64> = k
        .iter()
        .zip(&y)
        .map(|(a, b)| b - ym - slope * (a - km))
        .collect();
    let rmin = resid.iter().cloned().fold(f64::INFINITY, f64::min);
    let rmax = resid.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    eprintln!("least-squares slope {slope:.8} d, residual range [{rmin:.4}, {rmax:.4}] d");
    eprintln!("O-C first/last (d): {:.4} {:.4}", resid[0], resid[n]);
    let slope_diff = (slope - reference).abs();
    eprintln!("slope diff from reference {slope_diff:.2e} d");
    // 周期項の残りを消すため、223 朔望月（サロス周期、約 6585.3 日。239 近点月 ≈ 6585.5 日）の窓で平均する。
    // 窓の平均の平均を採る。端点や最小二乗では、周期項の残りが 1e-4 d を超える（上の出力）。
    let window = 223;
    let est: Vec<f64> = (0..conj.len() - window)
        .map(|i| (conj[i + window] - conj[i]) / DAY / window as f64)
        .collect();
    let window_mean = est.iter().sum::<f64>() / est.len() as f64;
    let window_diff = (window_mean - reference).abs();
    eprintln!("saros-window (223) mean {window_mean:.8} d, diff {window_diff:.2e} d");
    assert!(
        window_diff < 1e-4,
        "synodic month differs by {window_diff} d"
    );
}

#[test]
fn sun_direction_agrees_with_t0073_earth_model() {
    let e = integrate_default();
    let model = EarthModel::new().expect("earth model");
    eprintln!("epoch (JD TDB)  dlon_arcsec  dlat_arcsec");
    let mut worst: f64 = 0.0;
    for jd in [
        2_451_910.5,
        2_455_013.5,
        2_458_243.5,
        2_461_119.5,
        2_461_395.5,
    ] {
        let t = jd_tdb_to_t(jd);
        let (emb, _) = model.heliocentric_state_si(Time::new(t)).expect("emb");
        // T-0073 の値は黄道 J2000 の座標（地球・月重心の日心位置）。太陽の地心方向はその逆向き。
        let sun_model = [-emb[0], -emb[1], -emb[2]];
        let lm = sun_model[1].atan2(sun_model[0]).rem_euclid(TAU);
        let bm = sun_model[2].atan2((sun_model[0].powi(2) + sun_model[1].powi(2)).sqrt());
        // こちらは ICRS の位置を黄道 J2000 に回してから比べる。
        let ours = e.geocentric_si(Body::Sun, Time::new(t)).expect("sun");
        let (lo, bo) = ecliptic_longitude_latitude(ours.map(Length::new));
        let dlon = wrap(lo - lm).to_degrees() * 3600.0;
        let dlat = (bo - bm).to_degrees() * 3600.0;
        eprintln!("{jd:.1}  {dlon:.2}  {dlat:.2}");
        worst = worst.max(dlon.abs()).max(dlat.abs());
    }
    eprintln!("obliquity check: {OBLIQUITY_J2000_RAD}");
    eprintln!("worst difference vs T-0073 model {worst:.2} arcsec");
    // 地球・月重心と地球中心の差（約 4670 km、太陽方向で約 0.0018°）と JPL 近似の名目 20″ の範囲。
    assert!(worst < 60.0, "sun direction differs by {worst} arcsec");
}

fn wrap(a: f64) -> f64 {
    let x = a.rem_euclid(TAU);
    if x > PI { x - TAU } else { x }
}

#[test]
fn obliquity_constant_agrees_with_params() {
    let params = param_default(
        include_str!("../../../params/astro/earth.toml"),
        "astro.earth.obliquity",
    );
    assert!(
        (params - OBLIQUITY_J2000_RAD).abs() < 1e-15,
        "{params} vs {OBLIQUITY_J2000_RAD}"
    );
}

#[test]
fn earth_radius_constant_matches_params() {
    let p = param_default(
        include_str!("../../../params/astro/earth.toml"),
        "astro.earth.equatorial_radius",
    );
    assert!(
        (p - echo_cosmos::ephemeris::EARTH_EQUATORIAL_RADIUS_M).abs() < 1e-6,
        "{p}"
    );
}

#[test]
fn state_outside_range_is_an_error() {
    let e = integrate_default();
    assert!(
        e.state(Body::Moon, Time::new(40.0 * JULIAN_YEAR_DAYS * DAY))
            .is_err()
    );
}
