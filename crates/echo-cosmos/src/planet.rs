//! 汎用の惑星モデルと、観測地から見た太陽の地平座標。
//!
//! 惑星の要素：
//! - 軌道（ケプラー要素、中心は恒星。GM は恒星と惑星の和）
//! - 自転軸の傾き（黄道に対する角度）と、自転角速度（符号で向きを表す。負は逆回転）
//! - 元期（TT の J2000.0）での自転の位相 W0（黄道の春分点から測る）
//! - 楕円体（赤道半径と扁平率）。観測地の測地緯度から地心の位置を求めるのに使う
//!
//! 太陽の方向は次の順に求める：
//! 1. 惑星の重心から太陽へ向かう単位ベクトル（黄道座標、J2000）
//! 2. 光行差（観測者の速度 v/c による方向の変化。太陽は原点に固定されているので
//!    光行時間の効果は光行差として現れる）
//! 3. 惑星の赤道座標の枠へ回転
//! 4. 観測地の地平座標（方位は北から東へ、高度は地平線から上）
//!
//! 地平座標の天頂は楕円体の法線（測地緯度）の向き。地心の位置ベクトルは地心緯度で表す。
//! 測地緯度と地心緯度を混同しないよう、`Site` は測地緯度を持つ。
//!
//! 地球の歳差・地球回転角を使う計算は [`crate::earth`] にある。ここは歳差を含まない
//! 一般の枠（反事実の検査のための枠）を与える。
//!
//! Terms: PH-18-002, PH-18-054

use echo_core::units::{Length, Time, Velocity};

use crate::kepler::{KeplerElements, state_si_from_mean_anomaly};
use crate::precession::{Matrix3, mat_vec};
use crate::{CosmosError, GravitationalParameter};

/// 観測地。
///
/// Terms: PH-18-054
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Site {
    /// 経度（東経が正、ラジアン）。
    pub longitude_east_rad: f64,
    /// 測地緯度（楕円体の法線と赤道面のなす角、ラジアン）。
    pub geodetic_latitude_rad: f64,
    /// 楕円体からの高さ。
    pub height: Length,
}

/// 参照楕円体。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ellipsoid {
    /// 赤道半径 a。
    pub equatorial_radius: Length,
    /// 扁平率 f。
    pub flattening: f64,
}

impl Ellipsoid {
    /// WGS 84 の楕円体。a = 6378137 m、f = 1/298.257223563。
    ///
    /// 出典：USNO Circular No. 179（Kaplan 2005）§6.5.2、WGS 84 の定義値。
    /// Terms: PH-18-054
    pub fn wgs84() -> Self {
        Self {
            equatorial_radius: Length::new(6_378_137.0),
            flattening: 1.0 / 298.257_223_563,
        }
    }
}

/// 観測地から見た太陽の地平座標。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunHorizontal {
    /// 方位（北を 0、東へ正、0 以上 2π 未満、ラジアン）。
    pub azimuth_rad: f64,
    /// 高度（地平線を 0、天頂を π/2、ラジアン）。大気差は含まない。
    pub altitude_rad: f64,
    /// 観測地から太陽までの距離（視差を含む）。
    pub distance: Length,
}

/// 地平座標の計算。太陽の位置ベクトルは、枠の原点（惑星の中心）からのベクトル（m）。
///
/// - `sun_frame`：惑星の赤道枠（x は春分方向、z は自転軸、右手系）の座標での太陽の位置（m）
/// - `theta`：枠の x 軸から観測地の子午線までの角（グリニッジ恒星時の役割）。東経を加える前の値
///
/// Terms: PH-18-054
pub fn horizontal(
    site: &Site,
    sun_frame: [f64; 3],
    theta: f64,
    ellipsoid: &Ellipsoid,
    parallax: bool,
) -> SunHorizontal {
    let a = ellipsoid.equatorial_radius.value();
    let f = ellipsoid.flattening;
    let e2 = f * (2.0 - f);
    let phi = site.geodetic_latitude_rad;
    let (sphi, cphi) = phi.sin_cos();
    let h = site.height.value();
    let n = a / (1.0 - e2 * sphi * sphi).sqrt();
    // 地心直交座標の成分（地心緯度に対応する）。
    let rho_c = (n + h) * cphi;
    let rho_s = (n * (1.0 - e2) + h) * sphi;

    let lst = theta + site.longitude_east_rad;
    let (sl, cl) = lst.sin_cos();
    // 視差なしの計算では観測者を地心に置く（方向だけを比べる検査用）。
    let obs = if parallax {
        [rho_c * cl, rho_c * sl, rho_s]
    } else {
        [0.0; 3]
    };
    let rel = [
        sun_frame[0] - obs[0],
        sun_frame[1] - obs[1],
        sun_frame[2] - obs[2],
    ];
    let dist = (rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]).sqrt();

    // 測地線の法線（天頂）、東、北の単位ベクトル。
    let up = [cphi * cl, cphi * sl, sphi];
    let east = [-sl, cl, 0.0];
    let north = [-sphi * cl, -sphi * sl, cphi];
    let dot = |u: &[f64; 3]| (rel[0] * u[0] + rel[1] * u[1] + rel[2] * u[2]) / dist;
    let e_comp = dot(&east);
    let n_comp = dot(&north);
    let u_comp = dot(&up);
    let mut az = e_comp.atan2(n_comp);
    if az < 0.0 {
        az += std::f64::consts::TAU;
    }
    SunHorizontal {
        azimuth_rad: az,
        altitude_rad: u_comp.clamp(-1.0, 1.0).asin(),
        distance: Length::new(dist),
    }
}

/// 惑星の赤道枠の基底（黄道 J2000 の座標で表す）。
///
/// 自転軸は傾き `obliquity` で、昇交点を黄道の春分点方向（x 軸）に取る。
/// 基底は (X, Y, Z) = (x 軸, Z × X, 自転軸)。Y は Z × X（右手系）。
///
/// Terms: PH-18-054
pub fn equatorial_basis_ecliptic(obliquity: f64) -> Matrix3 {
    let (so, co) = obliquity.sin_cos();
    // 自転軸の北極の黄道座標（黄経 90°、黄緯 90° − ε）。
    let z = [0.0, so, co];
    let x = [1.0, 0.0, 0.0];
    let y = [
        z[1] * x[2] - z[2] * x[1],
        z[2] * x[0] - z[0] * x[2],
        z[0] * x[1] - z[1] * x[0],
    ];
    // 行は枠の基底ベクトル。行列 × 黄道座標 = 枠の座標。
    [x, y, z]
}

/// 汎用の惑星モデル（歳差なし）。
///
/// 反事実の検査（傾き、自転の向き、離心率）に使う。地球の正確な値（歳差と地球回転角を含む）は
/// [`crate::earth::EarthModel`] を使う。
///
/// Terms: PH-18-002, PH-18-054
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetModel {
    /// 恒星の GM。
    pub star_gm: GravitationalParameter,
    /// 惑星の GM。
    pub planet_gm: GravitationalParameter,
    /// 惑星の軌道（恒星中心、黄道 J2000 基準）。`node_rad` と `inclination_rad` は黄道基準。
    pub orbit: KeplerElements,
    /// 自転軸の傾き（軌道面＝黄道からの角、ラジアン）。
    pub obliquity_rad: f64,
    /// 自転角速度（rad s⁻¹、符号つき。負は逆行自転）。
    pub spin_rate_rad_per_s: f64,
    /// 元期（J2000.0 TT）での自転の位相 W0（x 軸から子午線まで、ラジアン）。
    pub prime_meridian_epoch_rad: f64,
    /// 楕円体。
    pub ellipsoid: Ellipsoid,
    /// 真空中の光速（光行差に使う）。既定は `const.c`（SI の定義値 299 792 458 m s⁻¹）。
    pub light_speed: Velocity,
}

impl PlanetModel {
    /// 時刻 `t` での惑星の重心の、恒星中心の位置と速度（黄道 J2000、SI）。
    ///
    /// 平均運動は `sqrt((GM_恒星 + GM_惑星) / a³)`。
    ///
    /// Terms: PH-18-003
    pub fn heliocentric_state_si(&self, t: Time) -> Result<([f64; 3], [f64; 3]), CosmosError> {
        let mu = self.star_gm.m3_per_s2() + self.planet_gm.m3_per_s2();
        let el = &self.orbit;
        let a = el.semi_major_axis.value();
        let n = (mu / (a * a * a)).sqrt();
        let m = el.mean_anomaly_epoch_rad + n * (t.value() - el.epoch.value());
        state_si_from_mean_anomaly(
            a,
            el.eccentricity,
            el.inclination_rad,
            el.node_rad,
            el.arg_periapsis_rad,
            m,
            n,
        )
    }

    /// 観測地から見た太陽の地平座標。
    ///
    /// `delta_t` は TT − UT1（秒）。`aberration` と `parallax` は反事実の検査用の切替。
    /// 通常は両方 `true`。
    ///
    /// Terms: PH-18-002, PH-18-054
    pub fn sun_horizontal(
        &self,
        site: &Site,
        t_tt: Time,
        aberration: bool,
        parallax: bool,
    ) -> Result<SunHorizontal, CosmosError> {
        let (r, v) = self.heliocentric_state_si(t_tt)?;
        let sun_geo = aberrated_direction(r, v, aberration, self.light_speed);
        let dist = norm(r);
        // 太陽は原点にあるので、惑星から見た太陽の位置は −r。
        let sun_ecl = [-dist * sun_geo[0], -dist * sun_geo[1], -dist * sun_geo[2]];
        let basis = equatorial_basis_ecliptic(self.obliquity_rad);
        let sun_frame = mat_vec(&basis, sun_ecl);
        let theta = (self.prime_meridian_epoch_rad + self.spin_rate_rad_per_s * t_tt.value())
            .rem_euclid(std::f64::consts::TAU);
        Ok(horizontal(
            site,
            sun_frame,
            theta,
            &self.ellipsoid,
            parallax,
        ))
    }
}

/// 太陽の方向（単位ベクトル）。光行差を入れるかどうかを選ぶ。
///
/// 観測者の速度 v に対する光行差は、方向を `s + β` の方向へずらす（β = v / c、一次）。
/// 単位ベクトル `s` は惑星から太陽へ向かう向き。`light_speed` は c（`const.c`）。
///
/// Terms: PH-18-002
pub fn aberrated_direction(
    planet_pos: [f64; 3],
    planet_vel: [f64; 3],
    aberration: bool,
    light_speed: Velocity,
) -> [f64; 3] {
    let d = norm(planet_pos);
    // 惑星から太陽へ向かう単位ベクトルは −r / |r|。
    let s = [-planet_pos[0] / d, -planet_pos[1] / d, -planet_pos[2] / d];
    if !aberration {
        return s;
    }
    let c = light_speed.value();
    let beta = [planet_vel[0] / c, planet_vel[1] / c, planet_vel[2] / c];
    let sum = [s[0] + beta[0], s[1] + beta[1], s[2] + beta[2]];
    let n = norm(sum);
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

pub(crate) fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
