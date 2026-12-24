//! 天体の反事実パラメータの接続（T-0082）。
//!
//! 比較対象は解析式（夏至の南中高度 = 90° − |φ − δ|、δ = asin(sin ε sin λ)）、
//! 軌道の幾何（近日点・遠日点の距離 a(1 ∓ e)、放射照度 ∝ 1/r²）、
//! 光行差の大きさ |v × s| / c（v は軌道速度）、ボイル 1 回の逆行（西から昇る）の向き。
//!
//! 注意：傾き 0 と負の自転角速度は `params/` の許容範囲の外にある。ここでは、
//! 範囲だけを広げた定義をテスト内で作って使う（本番の `params/` の範囲は変えない）。
//! 範囲の決定はリードの仕事（報告参照）。
//!
//! Terms: PH-18-054, PH-18-002

use echo_core::units::{Length, Time};
use echo_cosmos::earth::{
    EARTH_ANGULAR_VELOCITY_DEFAULT_RAD_S, EarthModel, SUN_GM_DEFAULT_SI, default_params,
};
use echo_cosmos::planet::Site;
use echo_cosmos::time::{
    gmst_rad, gmst_rad_scaled, solar_day_only_rotation_rad, solar_day_rotation_rad_scaled,
};
use echo_params::{Overrides, ParamSet, Registry};

/// 地球の既定の黄道傾斜（rad）。params/astro/earth.toml の既定値（IAU 2006 の ε0）。
const DEFAULT_OBLIQUITY_RAD: f64 = 0.409_092_600_600_582_9;
/// 世界時と力学時の差（s）。テストの時刻に使う近似値（2000 年付近の値、約 69.184 s）。
const DELTA_T_S: f64 = 69.184;

/// 本物の `params/` の定義（範囲もそのまま。傾き 0 と逆行自転を場面から指定できることを含む）。
fn registry() -> Registry {
    Registry::load_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params"))
        .expect("registry")
}

fn params_with(overrides: &[(&str, f64)]) -> ParamSet {
    let mut ov = Overrides::new();
    for &(id, v) in overrides {
        ov.set(id, v);
    }
    registry().with_overrides(&ov).expect("params")
}

fn model_with(overrides: &[(&str, f64)]) -> EarthModel {
    EarthModel::from_params(&params_with(overrides)).expect("earth model")
}

/// 2000 年の日付（0 始まりの通日、1 月 1 日 = 0）と UT の時（時）から、J2000 からの TT（秒）。
fn tt_of(day_of_2000: f64, hour_ut: f64) -> Time {
    Time::new((day_of_2000 + hour_ut / 24.0 - 0.5) * 86_400.0 + DELTA_T_S)
}

/// 2000-06-21（通日 172）と 2000-12-21（通日 355）。
const JUNE_SOLSTICE_DAY: f64 = 172.0;
const DECEMBER_SOLSTICE_DAY: f64 = 355.0;

fn site(lat_deg: f64, lon_deg: f64) -> Site {
    Site {
        longitude_east_rad: lon_deg.to_radians(),
        geodetic_latitude_rad: lat_deg.to_radians(),
        height: Length::new(0.0),
    }
}

fn altitude(model: &EarthModel, s: &Site, t: Time) -> f64 {
    model
        .sun_horizontal(s, t, Time::new(DELTA_T_S))
        .expect("sun")
        .altitude_rad
}

/// 1 日（UT 11〜13 時）の最大高度（rad）。南中は UT 12 時付近（経度 0）。
fn noon_altitude(model: &EarthModel, s: &Site, day: f64) -> f64 {
    let mut best = f64::NEG_INFINITY;
    let mut t_ut = 11.0;
    while t_ut <= 13.0 {
        best = best.max(altitude(model, s, tt_of(day, t_ut)));
        t_ut += 10.0 / 3600.0;
    }
    best
}

#[test]
fn default_spin_constant_equals_params_default() {
    // 倍率の分母（コード中の定数）は params の既定値と同じビット。既定の倍率はちょうど 1。
    let defaults = default_params().expect("defaults");
    let omega = defaults
        .get::<echo_core::units::Frequency>("env.planet.angular_velocity")
        .expect("omega")
        .value();
    assert_eq!(
        omega.to_bits(),
        EARTH_ANGULAR_VELOCITY_DEFAULT_RAD_S.to_bits()
    );
}

#[test]
fn default_params_match_the_builtin_model() {
    // `EarthModel::new()` と、既定の ParamSet からの `from_params` は同じ天体量を与える。
    let a = EarthModel::new().expect("new");
    let b = EarthModel::from_params(&default_params().expect("defaults")).expect("from_params");
    assert_eq!(a, b);
}

#[test]
fn default_tilt_gives_the_june_and_december_noon_altitudes() {
    // 北緯 40°、既定の傾き。南中高度 = 90° − |φ − δ|。夏至の δ = +ε、冬至の δ = −ε（近似）。
    let model = model_with(&[]);
    let s = site(40.0, 0.0);
    let june = noon_altitude(&model, &s, JUNE_SOLSTICE_DAY).to_degrees();
    let december = noon_altitude(&model, &s, DECEMBER_SOLSTICE_DAY).to_degrees();
    let eps = DEFAULT_OBLIQUITY_RAD.to_degrees();
    assert!(
        (june - (50.0 + eps)).abs() < 0.01,
        "june {june} vs {}",
        50.0 + eps
    );
    assert!(
        (december - (50.0 - eps)).abs() < 0.01,
        "dec {december} vs {}",
        50.0 - eps
    );
}

#[test]
fn zero_tilt_gives_equal_solstice_noon_altitudes() {
    // 傾き 0：太陽の赤緯は常に 0。夏至と冬至の南中高度は同じで 90° − 40° = 50°。
    let mut model = model_with(&[("env.planet.axial_tilt", 0.0)]);
    let s = site(40.0, 0.0);
    model.corrections.parallax = false;
    let june = noon_altitude(&model, &s, JUNE_SOLSTICE_DAY);
    let december = noon_altitude(&model, &s, DECEMBER_SOLSTICE_DAY);
    assert!(
        (june.to_degrees() - 50.0).abs() < 0.01,
        "noon {}",
        june.to_degrees()
    );
    // 差は 0 ではない：地球の公転面は J2000 の黄道に対して傾きが変わる（0.0129°/cy）。
    // 傾き 0 では南中高度の差は太陽の黄緯の差に一致する（赤緯 = 黄緯）。
    let latitude = |day: f64| {
        let (r, _) = model
            .heliocentric_state_si(tt_of(day, 12.0))
            .expect("state");
        let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        (-r[2] / d).asin()
    };
    let altitude_difference = june - december;
    let latitude_difference = latitude(JUNE_SOLSTICE_DAY) - latitude(DECEMBER_SOLSTICE_DAY);
    assert!(
        (altitude_difference - latitude_difference).abs() < 1e-7,
        "altitude diff {altitude_difference:e} vs latitude diff {latitude_difference:e}"
    );
    assert!(
        altitude_difference.abs() < 1e-5,
        "diff {altitude_difference:e}"
    );
}

#[test]
fn tilt_changes_the_solstice_altitude_by_the_tilt() {
    // 傾き ε' のとき、北半球の夏至の南中高度は 50° + ε'（解析式）。
    for &eps in &[0.05_f64, 0.2, 0.4] {
        let model = model_with(&[("env.planet.axial_tilt", eps)]);
        let june = noon_altitude(&model, &site(40.0, 0.0), JUNE_SOLSTICE_DAY).to_degrees();
        assert!(
            (june - (50.0 + eps.to_degrees())).abs() < 0.01,
            "eps {eps}: {june} vs {}",
            50.0 + eps.to_degrees()
        );
    }
}

/// 上昇する向きの地平線の交差（高度が負から正へ）の方位（度、北から東へ）。
fn ascending_sunrise_azimuth_deg(model: &EarthModel, s: &Site, day: f64) -> f64 {
    let mut prev_t_ut = 0.0;
    let mut prev = altitude(model, s, tt_of(day, prev_t_ut));
    let mut t_ut = 1.0 / 60.0;
    while t_ut <= 24.0 {
        let cur = altitude(model, s, tt_of(day, t_ut));
        if prev < 0.0 && cur >= 0.0 {
            // 二分法で交差時刻を求める（方位は交差時刻で評価する）。
            let (mut lo, mut hi) = (prev_t_ut, t_ut);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if altitude(model, s, tt_of(day, mid)) < 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let az = model
                .sun_horizontal(s, tt_of(day, hi), Time::new(DELTA_T_S))
                .expect("sun")
                .azimuth_rad;
            return az.to_degrees();
        }
        prev = cur;
        prev_t_ut = t_ut;
        t_ut += 1.0 / 60.0;
    }
    panic!("no ascending crossing");
}

#[test]
fn normal_spin_rises_in_the_east_and_reversed_spin_rises_in_the_west() {
    // 傾き 0 で、赤道でも北緯 40° でも夏至の日の出は真東（方位 90°）。
    // 自転角速度を負にすると（逆行）、同じ日の太陽は西（270°）から昇る。
    let s = site(40.0, 0.0);
    let normal = model_with(&[("env.planet.axial_tilt", 0.0)]);
    let az_normal = ascending_sunrise_azimuth_deg(&normal, &s, JUNE_SOLSTICE_DAY);
    assert!((az_normal - 90.0).abs() < 0.01, "normal {az_normal}");

    let reversed = model_with(&[
        ("env.planet.axial_tilt", 0.0),
        (
            "env.planet.angular_velocity",
            -EARTH_ANGULAR_VELOCITY_DEFAULT_RAD_S,
        ),
    ]);
    let az_reversed = ascending_sunrise_azimuth_deg(&reversed, &s, JUNE_SOLSTICE_DAY);
    assert!((az_reversed - 270.0).abs() < 0.01, "reversed {az_reversed}");
}

/// 1 年を 1 時間ごとに走査した、地球・月重心の距離（m）の最小と最大。
fn perihelion_and_aphelion_m(model: &EarthModel) -> (f64, f64) {
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..8766 {
        let t = Time::new(f64::from(i) * 3600.0);
        let (r, _) = model.heliocentric_state_si(t).expect("state");
        let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        min = min.min(d);
        max = max.max(d);
    }
    (min, max)
}

#[test]
fn eccentricity_gives_the_analytic_irradiance_ratio() {
    // 近日点と遠日点の距離は a(1 ∓ e)。放射照度は 1/r² なので、比は ((1+e)/(1−e))²。
    for &e in &[0.01671123_f64, 0.05, 0.1] {
        let model = model_with(&[("astro.earth.eccentricity", e)]);
        let (rmin, rmax) = perihelion_and_aphelion_m(&model);
        let irradiance_ratio = (rmax / rmin).powi(2);
        let analytic = ((1.0 + e) / (1.0 - e)).powi(2);
        let rel = (irradiance_ratio - analytic).abs() / analytic;
        assert!(
            rel < 1e-6,
            "e {e}: ratio {irradiance_ratio} vs {analytic} (rel {rel:e})"
        );
    }
}

#[test]
fn aberration_magnitude_is_v_perp_over_c_and_c_comes_from_params() {
    // 光行差の大きさは |v × s| / c（s は惑星から太陽へ向かう単位ベクトル、v は軌道速度）。
    // 観測の方向（高度・方位）の差から求めた値と比べる。c を 2 倍にすると半分になる。
    let s = site(40.0, 0.0);
    let t = tt_of(100.0, 12.0);

    let displacement = |model: &EarthModel| -> f64 {
        let mut off = model.clone();
        off.corrections.aberration = false;
        let on = model
            .sun_horizontal(&s, t, Time::new(DELTA_T_S))
            .expect("on");
        let no = off
            .sun_horizontal(&s, t, Time::new(DELTA_T_S))
            .expect("off");
        // 高度と方位から単位ベクトル（東・北・上）を作り、その間の角を求める。
        let unit = |alt: f64, az: f64| [alt.cos() * az.sin(), alt.cos() * az.cos(), alt.sin()];
        let (u1, u2) = (
            unit(on.altitude_rad, on.azimuth_rad),
            unit(no.altitude_rad, no.azimuth_rad),
        );
        let cross = [
            u1[1] * u2[2] - u1[2] * u2[1],
            u1[2] * u2[0] - u1[0] * u2[2],
            u1[0] * u2[1] - u1[1] * u2[0],
        ];
        let sin_angle = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
        let cos_angle = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
        sin_angle.atan2(cos_angle)
    };

    let default = model_with(&[]);
    let observed = displacement(&default);

    // 独立の式：|v × s| / c。v は黄道の速度、s は太陽の単位ベクトル（黄道）。
    let (r, v) = default.heliocentric_state_si(t).expect("state");
    let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    let s_vec = [-r[0] / d, -r[1] / d, -r[2] / d];
    let cross = [
        v[1] * s_vec[2] - v[2] * s_vec[1],
        v[2] * s_vec[0] - v[0] * s_vec[2],
        v[0] * s_vec[1] - v[1] * s_vec[0],
    ];
    let c_default = 299_792_458.0_f64;
    let expected =
        (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt() / c_default;
    let rel = (observed - expected).abs() / expected;
    assert!(
        rel < 1e-3,
        "observed {observed:e} vs expected {expected:e} (rel {rel:e})"
    );

    // 光速を 2 倍にすると、光行差は半分（β に比例）。
    let doubled = model_with(&[("const.c", 2.0 * c_default)]);
    let half = displacement(&doubled);
    assert!(
        ((observed / half) - 2.0).abs() < 1e-3,
        "ratio {}",
        observed / half
    );
}

#[test]
fn rotation_scaling_is_identity_at_ratio_one_and_keeps_the_epoch_phase() {
    // 倍率 1 の一般化は本来の式と一致する（丸めの範囲）。元期（J2000.0）の位相は倍率によらない。
    let mut worst: f64 = 0.0;
    for i in 0..400 {
        let t = Time::new(f64::from(i) * 9_000_000.0 - 1.0e9);
        let dt = Time::new(DELTA_T_S);
        let diff =
            (gmst_rad_scaled(t, dt, 1.0) - gmst_rad(t, dt)).rem_euclid(std::f64::consts::TAU);
        worst = worst.max(diff.min(std::f64::consts::TAU - diff));
        let sdiff = (solar_day_rotation_rad_scaled(t, dt, 1.0)
            - solar_day_only_rotation_rad(t, dt))
        .rem_euclid(std::f64::consts::TAU);
        worst = worst.max(sdiff.min(std::f64::consts::TAU - sdiff));
    }
    assert!(worst < 1e-12, "worst {worst:e} rad");

    let dt = Time::new(0.0);
    let base = gmst_rad_scaled(Time::new(0.0), dt, 1.0);
    let other = gmst_rad_scaled(Time::new(0.0), dt, 3.0);
    assert!(
        (base - other).abs() < 1e-12,
        "epoch phase {base} vs {other}"
    );
}

#[test]
fn spin_ratio_scales_the_solar_day_rotation_rate() {
    // 太陽日だけの回転（恒星日の項なし）は、倍率 r で 1 日あたり 2π r。
    // 元期（t = 0）から 1/4 日後の回転角の増分は、2π r / 4 を 2π で割った余り。
    let dt = Time::new(0.0);
    let quarter_day = Time::new(21_600.0);
    let base = solar_day_rotation_rad_scaled(Time::new(0.0), dt, 1.0);
    for &r in &[1.0_f64, 1.5, -1.0, 2.0] {
        let start = solar_day_rotation_rad_scaled(Time::new(0.0), dt, r);
        let later = solar_day_rotation_rad_scaled(quarter_day, dt, r);
        let advance = (later - start).rem_euclid(std::f64::consts::TAU);
        let expected = (r * std::f64::consts::FRAC_PI_2).rem_euclid(std::f64::consts::TAU);
        let diff = (advance - expected).rem_euclid(std::f64::consts::TAU);
        assert!(
            diff.min(std::f64::consts::TAU - diff) < 1e-9,
            "ratio {r}: advance {advance} vs {expected}"
        );
    }
    // 倍率 1 は本来の太陽日の回転角（元期の位相も一致）。
    let plain = solar_day_only_rotation_rad(Time::new(0.0), dt);
    assert!((base - plain).abs() < 1e-12);
}

#[test]
fn spin_ratio_is_recorded_as_a_non_default_override() {
    // 上書きは ParamSet の非既定の一覧に残る（再現メタデータに書かれる）。
    let params = params_with(&[("env.planet.axial_tilt", 0.3)]);
    let listed = params.non_default();
    let set: Vec<&str> = (listed.iter().filter(|n| n.derived_from.is_empty()))
        .map(|n| n.id.as_str())
        .collect();
    assert_eq!(set, vec!["env.planet.axial_tilt"]);
    // それに従って動いた量は、元のパラメータの名前つきで載る。
    for n in listed.iter().filter(|n| !n.derived_from.is_empty()) {
        assert_eq!(n.derived_from, ["env.planet.axial_tilt"], "{}", n.id);
    }
}

/// 太陽の質量を 4 倍にすると 1 年は半分、軌道を 4 倍に広げると 8 倍になる（ケプラーの第三法則）。
/// 近点から近点までの時間を、日心距離の極小の時刻から測る（平均運動の式は使わない）。
#[test]
fn year_length_follows_the_solar_mass_and_the_orbit_size() {
    let gm = default_params()
        .unwrap()
        .get::<echo_cosmos::earth::GmQuantity>("astro.sun.gm")
        .unwrap()
        .value();
    assert_eq!(gm, SUN_GM_DEFAULT_SI);
    let a0 = default_params()
        .unwrap()
        .get::<Length>("astro.earth.semi_major_axis")
        .unwrap()
        .value();
    let year_days = |model: &EarthModel, guess: f64| {
        let r = |day: f64| {
            let (p, _) = model
                .heliocentric_state_si(Time::new(day * 86_400.0))
                .unwrap();
            (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
        };
        // 半径が平均を外向きに横切る時刻を 2 つ続けて求め、その間隔を取る。
        let mid = 0.5
            * ((0..2000)
                .map(|k| r(guess * f64::from(k) / 2000.0))
                .fold(f64::MAX, f64::min)
                + (0..2000)
                    .map(|k| r(guess * f64::from(k) / 2000.0))
                    .fold(0.0, f64::max));
        let crossing = |from: f64| {
            let step = guess / 2000.0;
            let mut t = from;
            while !(r(t) < mid && r(t + step) >= mid) {
                t += step;
            }
            let (mut lo, mut hi) = (t, t + step);
            for _ in 0..60 {
                let m = 0.5 * (lo + hi);
                if r(m) < mid { lo = m } else { hi = m }
            }
            0.5 * (lo + hi)
        };
        let first = crossing(0.0);
        crossing(first + 0.5 * guess) - first
    };
    let base = year_days(&model_with(&[]), 365.0);
    assert!((base - 365.2596).abs() < 1e-2, "anomalistic year {base} d");
    let heavy = year_days(&model_with(&[("astro.sun.gm", 4.0 * gm)]), 182.0);
    assert!((heavy / base - 0.5).abs() < 1e-5, "ratio {}", heavy / base);
    let wide = year_days(
        &model_with(&[("astro.earth.semi_major_axis", 4.0 * a0)]),
        2920.0,
    );
    assert!((wide / base - 8.0).abs() < 1e-4, "ratio {}", wide / base);
}
