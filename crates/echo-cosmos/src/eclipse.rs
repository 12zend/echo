//! 日食の幾何と、月の満ち欠けの幾何（T-0086）。
//!
//! 入力は [`crate::ephemeris::Ephemeris`] の天体の位置（ICRF、地球の中心基準、m）。
//! 大気の屈折と散乱（赤い縁、影の減光）は含まない（大気のカードで扱う）。
//!
//! 影の幾何（PH-18-052 T1）：本影の長さ L = d R_B / (R_S − R_B)、本影の半径 r_u(x) = R_B (1 − x/L)、
//! 半影の半径 r_p(x) = R_B + (R_S + R_B) x / d。出典：天文学の標準的な教科書（書誌は要確認。
//! 式の形は T-0086 のカード PH-18-052 §2 の T1 に従う）。
//!
//! 食の時刻と中心線には、光が届くまでの時間を入れた位置（[`Ephemeris::light_time_geocentric_si`]）を使う。
//! 地球の自転軸は ICRS の z 軸とする（歳差・章動を無視。2026 年で約 0.15°、中心線の緯度・経度に効く）。
//!
//! 極大（最大食）は、太陽の中心と月の中心を結ぶ直線（影の軸）が地心に最も近づく時刻とする。
//! 中心線の点は、その軸が WGS 84 の楕円体と交わる点（太陽側の交点）。地球の回転角は
//! [`crate::time::earth_rotation_turns`]（ERA、ICRS 基準）を使う。
//!
//! Terms: PH-18-052, PH-18-053

use echo_core::units::{Length, Time};

use crate::CosmosError;
use crate::ephemeris::{Body, Ephemeris};
use crate::planet::Ellipsoid;
use crate::time::{earth_rotation_turns, ut1_days_from_tt};

type Vec3 = [f64; 3];

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn to_si(v: [Length; 3]) -> Vec3 {
    v.map(|x| x.value())
}

/// 本影の長さ L = d R_B / (R_S − R_B)（遮る天体の中心からの影の先端まで）。
///
/// `sun_radius > body_radius` を要する。`distance` は光源と遮る天体の中心距離。
///
/// Terms: PH-18-052
pub fn umbra_length(sun_radius: Length, body_radius: Length, distance: Length) -> Length {
    let (rs, rb, d) = (sun_radius.value(), body_radius.value(), distance.value());
    Length::new(d * rb / (rs - rb))
}

/// 遮る天体の中心から距離 `x` での本影の半径 R_B (1 − x / L)。`x > L` では負になる（影の外）。
///
/// Terms: PH-18-052
pub fn umbra_radius(body_radius: Length, umbra_len: Length, x: Length) -> Length {
    Length::new(body_radius.value() * (1.0 - x.value() / umbra_len.value()))
}

/// 地心から影の軸（光源の中心と月の中心を結ぶ直線、月から地球への向き）までの距離。
///
/// 軸の向き u = (M − S) / |M − S|。直線 M + s u と原点の距離は |M × u|。
///
/// Terms: PH-18-052
pub fn shadow_axis_distance(sun: [Length; 3], moon: [Length; 3]) -> Length {
    let s = to_si(sun);
    let m = to_si(moon);
    let u = scale(sub(m, s), 1.0 / norm(sub(m, s)));
    Length::new(norm(cross(m, u)))
}

/// 黄道 J2000 の平均黄道傾斜 ε₀ = 84381.406″（23°26′21.406″）。IAU 2006。
/// 出典：USNO Circular No. 179（Kaplan 2005）arXiv:astro-ph/0602086 Table 5.1。
/// `params/astro/earth.toml` の `astro.earth.obliquity` と一致する（テストで確認）。
pub const OBLIQUITY_J2000_RAD: f64 = 0.409_092_600_600_582_9;

/// ICRS の位置を黄道 J2000 の座標に回し、（黄経、黄緯）をラジアンで返す。黄経は 0 以上 2π 未満。
///
/// Terms: PH-18-053
pub fn ecliptic_longitude_latitude(v: [Length; 3]) -> (f64, f64) {
    let v = to_si(v);
    let (s, c) = OBLIQUITY_J2000_RAD.sin_cos();
    let x = v[0];
    let y = c * v[1] + s * v[2];
    let z = -s * v[1] + c * v[2];
    let lon = y.atan2(x).rem_euclid(std::f64::consts::TAU);
    let lat = z.atan2((x * x + y * y).sqrt());
    (lon, lat)
}

/// 地心から見た太陽と月の離角（ラジアン）。新月で 0、満月で π。
///
/// Terms: PH-18-053
pub fn elongation_rad(sun: [Length; 3], moon: [Length; 3]) -> f64 {
    let s = to_si(sun);
    let m = to_si(moon);
    (dot(s, m) / (norm(s) * norm(m))).clamp(-1.0, 1.0).acos()
}

/// 観測者から見た位相角 i（太陽−月−観測者の角）の下での、照らされた割合 k = (1 + cos i) / 2。
///
/// 位置はすべて同じ基準（ICRF）の位置。太陽と月の距離の違いを含む正確な幾何である。
///
/// Terms: PH-18-053
pub fn illuminated_fraction(sun: [Length; 3], moon: [Length; 3], observer: [Length; 3]) -> f64 {
    let s = to_si(sun);
    let m = to_si(moon);
    let o = to_si(observer);
    let to_sun = sub(s, m);
    let to_obs = sub(o, m);
    let cos_i = dot(to_sun, to_obs) / (norm(to_sun) * norm(to_obs));
    0.5 * (1.0 + cos_i)
}

/// 観測者の天頂（ICRS）の方向に対して、月の明るい縁が観測者の右側にある度合い。
///
/// 観測者が月の方向を向いたとき、右の方向は m × z（m は月の方向の単位ベクトル、z は天頂）。
/// 太陽の方向の、月の方向に垂直な成分との内積を返す。正なら明るい縁が右側。
///
/// Terms: PH-18-053
pub fn bright_limb_right_component(
    sun: [Length; 3],
    moon: [Length; 3],
    observer: [Length; 3],
    zenith: [f64; 3],
) -> f64 {
    let o = to_si(observer);
    let m = scale(sub(to_si(moon), o), 1.0 / norm(sub(to_si(moon), o)));
    let s = scale(sub(to_si(sun), o), 1.0 / norm(sub(to_si(sun), o)));
    let right = cross(m, zenith);
    dot(s, right)
}

/// 観測者の位置から見た太陽と月の食分（太陽の直径に対する覆われた割合）。皆既・金環で 1 以上。
///
/// 太陽と月の角半径 α_S、α_M と、中心間の角距離 θ から (α_S + α_M − θ) / (2 α_S)。
/// 0 以下は食なし。
///
/// Terms: PH-18-052
pub fn obscuration(
    sun: [Length; 3],
    moon: [Length; 3],
    observer: [Length; 3],
    sun_radius: Length,
    moon_radius: Length,
) -> f64 {
    let o = to_si(observer);
    let s = sub(to_si(sun), o);
    let m = sub(to_si(moon), o);
    let alpha_s = (sun_radius.value() / norm(s)).asin();
    let alpha_m = (moon_radius.value() / norm(m)).asin();
    let theta = (dot(s, m) / (norm(s) * norm(m))).clamp(-1.0, 1.0).acos();
    (alpha_s + alpha_m - theta) / (2.0 * alpha_s)
}

/// 測地座標（地球の楕円体）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geodetic {
    /// 測地緯度（ラジアン、北を正）。
    pub latitude_rad: f64,
    /// 経度（ラジアン、東を正）。
    pub longitude_rad: f64,
}

/// 地球の回転（ERA）の角度（ラジアン）。`t_tt` は J2000.0 TT からの秒、`delta_t` は ΔT（秒）。
fn era_rad(t_tt: Time, delta_t: Time) -> f64 {
    let du = ut1_days_from_tt(t_tt, delta_t);
    earth_rotation_turns(du) * std::f64::consts::TAU
}

/// ICRS の位置を ECEF（地球固定）へ回す。R3(θ) の作用。
fn icrs_to_ecef(v: Vec3, theta: f64) -> Vec3 {
    let (s, c) = theta.sin_cos();
    [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]]
}

/// ECEF を ICRS へ回す。`icrs_to_ecef` の逆。
fn ecef_to_icrs(v: Vec3, theta: f64) -> Vec3 {
    let (s, c) = theta.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]
}

/// 測地座標から ECEF（m）へ。
fn geodetic_to_ecef(site: Geodetic, height_m: f64, ell: Ellipsoid) -> Vec3 {
    let a = ell.equatorial_radius.value();
    let e2 = ell.flattening * (2.0 - ell.flattening);
    let (sp, cp) = site.latitude_rad.sin_cos();
    let (sl, cl) = site.longitude_rad.sin_cos();
    let n = a / (1.0 - e2 * sp * sp).sqrt();
    [
        (n + height_m) * cp * cl,
        (n + height_m) * cp * sl,
        (n * (1.0 - e2) + height_m) * sp,
    ]
}

/// ECEF（m）から測地緯度と経度を求める（反復）。
fn ecef_to_geodetic(p: Vec3, ell: Ellipsoid) -> Geodetic {
    let a = ell.equatorial_radius.value();
    let e2 = ell.flattening * (2.0 - ell.flattening);
    let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
    let mut lat = (p[2] / (rho * (1.0 - e2))).atan();
    for _ in 0..20 {
        let n = a / (1.0 - e2 * lat.sin() * lat.sin()).sqrt();
        lat = (p[2] + e2 * n * lat.sin()).atan2(rho);
    }
    Geodetic {
        latitude_rad: lat,
        longitude_rad: p[1].atan2(p[0]),
    }
}

/// 観測地の ICRS での位置（地心基準、m）。
///
/// Terms: PH-18-052
pub fn observer_position_icrs(
    site: Geodetic,
    height_m: f64,
    t_tt: Time,
    delta_t: Time,
) -> [Length; 3] {
    let ecef = geodetic_to_ecef(site, height_m, Ellipsoid::wgs84());
    ecef_to_icrs(ecef, era_rad(t_tt, delta_t)).map(Length::new)
}

/// 観測地の天頂方向（ICRS の単位ベクトル）。
///
/// Terms: PH-18-053
pub fn zenith_icrs(site: Geodetic, t_tt: Time, delta_t: Time) -> [f64; 3] {
    let (sp, cp) = site.latitude_rad.sin_cos();
    let (sl, cl) = site.longitude_rad.sin_cos();
    let up = [cp * cl, cp * sl, sp];
    ecef_to_icrs(up, era_rad(t_tt, delta_t))
}

/// 影の軸が地表（WGS 84 の楕円体）と交わる点（太陽側の交点）の測地座標。
///
/// 軸は `M + s u`（M は月の地心位置、u は太陽から月への単位ベクトル）。
/// 交点が無いとき（軸が地球を外れるとき）は [`CosmosError::Data`] を返す。
///
/// Terms: PH-18-052
pub fn central_point(ephem: &Ephemeris, t: Time, delta_t: Time) -> Result<Geodetic, CosmosError> {
    let s = ephem.light_time_geocentric_si(Body::Sun, t)?;
    let m = ephem.light_time_geocentric_si(Body::Moon, t)?;
    let u = scale(sub(m, s), 1.0 / norm(sub(m, s)));
    let theta = era_rad(t, delta_t);
    let c = icrs_to_ecef(m, theta);
    let d = icrs_to_ecef(u, theta);
    let ell = Ellipsoid::wgs84();
    let a = ell.equatorial_radius.value();
    let b = a * (1.0 - ell.flattening);
    // (x² + y²)/a² + z²/b² = 1 を s について解く。
    let qa = (d[0] * d[0] + d[1] * d[1]) / (a * a) + d[2] * d[2] / (b * b);
    let qb = (c[0] * d[0] + c[1] * d[1]) / (a * a) + c[2] * d[2] / (b * b);
    let qc = (c[0] * c[0] + c[1] * c[1]) / (a * a) + c[2] * c[2] / (b * b) - 1.0;
    let disc = qb * qb - qa * qc;
    if disc < 0.0 {
        return Err(CosmosError::Data(
            "the shadow axis does not hit the Earth".into(),
        ));
    }
    let s_near = (-qb - disc.sqrt()) / qa;
    let p = [
        c[0] + s_near * d[0],
        c[1] + s_near * d[1],
        c[2] + s_near * d[2],
    ];
    Ok(ecef_to_geodetic(p, ell))
}

/// 極小値を黄金分割で探す（関数は区間内で単峰とする）。戻り値は (引数, 値)。
fn golden_min(
    mut f: impl FnMut(f64) -> Result<f64, CosmosError>,
    mut a: f64,
    mut b: f64,
    tol: f64,
) -> Result<(f64, f64), CosmosError> {
    let gr = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    let mut fc = f(c)?;
    let mut fd = f(d)?;
    while (b - a) > tol {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = f(c)?;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = f(d)?;
        }
    }
    let x = 0.5 * (a + b);
    Ok((x, f(x)?))
}

/// 太陽と月の離角が最小になる時刻（新月）を区間 `[t_lo, t_hi]` で探す（秒、J2000.0 TDB）。
///
/// Terms: PH-18-053
pub fn new_moon_time(ephem: &Ephemeris, t_lo: Time, t_hi: Time) -> Result<Time, CosmosError> {
    let (x, _) = golden_min(
        |t| {
            let tt = Time::new(t);
            let s = ephem.geocentric_si(Body::Sun, tt)?;
            let m = ephem.geocentric_si(Body::Moon, tt)?;
            Ok(elongation_rad(s.map(Length::new), m.map(Length::new)))
        },
        t_lo.value(),
        t_hi.value(),
        0.01,
    )?;
    Ok(Time::new(x))
}

/// 影の軸が地心に最も近づく時刻（最大食）と、そのときの距離。区間 `[t_lo, t_hi]` で探す。
///
/// Terms: PH-18-052
pub fn greatest_eclipse(
    ephem: &Ephemeris,
    t_lo: Time,
    t_hi: Time,
) -> Result<(Time, Length), CosmosError> {
    let (x, d) = golden_min(
        |t| {
            let tt = Time::new(t);
            let s = ephem.light_time_geocentric_si(Body::Sun, tt)?;
            let m = ephem.light_time_geocentric_si(Body::Moon, tt)?;
            Ok(shadow_axis_distance(s.map(Length::new), m.map(Length::new)).value())
        },
        t_lo.value(),
        t_hi.value(),
        0.01,
    )?;
    Ok((Time::new(x), Length::new(d)))
}
