//! 地球の天体量による太陽の位置（T-0073 の本体）。
//!
//! - 軌道：JPL 近似惑星位置（Table 1、EM Bary）の平均要素と、その 1 世紀あたりの変化率
//!   （`data/cosmos/earth_epoch.toml`）。平均近点角 M = L − ϖ。
//! - 歳差：IAU 2000 P03（USNO Circular 179、式 (5.7)、[`crate::precession`]）。
//! - 地球回転：ERA と GMST（USNO Circular 179、式 (2.11)、(2.12)、[`crate::time`]）。
//! - 光行差：観測者の速度 v/c による方向の変化（[`crate::planet::aberrated_direction`]）。
//! - 視差：観測地の位置（WGS 84 の楕円体、測地緯度）による。
//!
//! 反事実パラメータ（[`EarthModel::from_params`]）：
//! - `astro.earth.semi_major_axis`、`astro.earth.eccentricity`、`astro.earth.perihelion_longitude`：
//!   J2000 の値を置き換える。永年変化の率（`data/cosmos/earth_epoch.toml`）はそのまま足す。
//!   長半径を変えても公転の平均運動は変えない（表の率から取る）。
//! - `env.planet.axial_tilt`：J2000 の平均黄道傾斜 ε0 の置き換え。歳差行列の ε0 の項だけを差し替え、
//!   歳差の角の変化率（ψA、ωA、χA）はそのまま足す。
//! - `env.planet.angular_velocity`：地球回転角（ERA）の進み方の倍率 ω / ω_地球。元期（J2000.0）の位相は
//!   変えず、GMST の歳差の多項式の項も変えない。負の値は逆行自転（太陽が西から昇る）。
//! - `const.c`：光行差の β = v / c。`astro.au`：表（au 単位）を m に換算する値。長半径は m で与える
//!   ので、`astro.au` は表の換算だけに効き、m 単位の結果は変えない。
//!
//! 入れていないもの（誤差の見積もりは各テストの注記を参照）：章動（約 0.005°）、
//! 惑星の摂動と平均要素の近似（名目 20″）、月による地球の揺れ（約 0.0018°）、
//! 日周光行差（約 0.0001°）、極運動（約 0.0001°）、大気差。
//!
//! Terms: PH-18-002, PH-18-054

use echo_core::units::{Acceleration, Area, Frequency, Length, Time, Velocity};
use echo_params::{Overrides, ParamSet, Registry};
use serde::Deserialize;

use crate::planet::{Ellipsoid, Site, SunHorizontal, aberrated_direction, horizontal, norm};
use crate::precession::{
    EPSILON0_ARCSEC, Matrix3, mat_mul, mat_vec, precession_angles, rot1, rot3,
};
use crate::time::{
    SECONDS_PER_JULIAN_CENTURY, earth_rotation_turns_scaled, gmst_rad_scaled, julian_centuries_tt,
    solar_day_rotation_rad_scaled,
};
use crate::{CosmosError, kepler::state_si_from_mean_anomaly};

const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;
const ARCSEC_TO_RAD: f64 = std::f64::consts::PI / (180.0 * 3600.0);

/// 地球の自転角速度の既定値（rad s⁻¹）。`env.planet.angular_velocity` の既定値（params/env/planet.toml）と
/// 同じ値。回転率の倍率 `ω / ω_地球` の分母に使う。既定のとき倍率はちょうど 1 になる。
/// 一致は `tests/counterfactual_astro.rs` で確認する。
///
/// Terms: PH-18-054
pub const EARTH_ANGULAR_VELOCITY_DEFAULT_RAD_S: f64 = 7.292_115_024_135_738e-5;

/// 検査用の切替。すべて `true` が本来の計算。
///
/// 切ったときに照合が失敗することを確かめるために使う（T-0073 の受け入れ条件）。
///
/// Terms: PH-18-054
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EarthCorrections {
    /// 歳差（P03 の行列と、GMST の歳差項）。
    pub precession: bool,
    /// 光行差（観測者の速度による方向の変化）。
    pub aberration: bool,
    /// 視差（観測地の位置）。
    pub parallax: bool,
    /// 恒星日と太陽日の違い（地球回転の 0.00273781 DU の項）。
    pub sidereal_day: bool,
}

impl Default for EarthCorrections {
    fn default() -> Self {
        Self {
            precession: true,
            aberration: true,
            parallax: true,
            sidereal_day: true,
        }
    }
}

#[derive(Deserialize)]
struct EpochFile {
    emb: EmbElements,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
struct EmbElements {
    a_au: f64,
    a_rate_au_per_cy: f64,
    e: f64,
    e_rate_per_cy: f64,
    inclination_deg: f64,
    inclination_rate_deg_per_cy: f64,
    mean_longitude_deg: f64,
    mean_longitude_rate_deg_per_cy: f64,
    longitude_perihelion_deg: f64,
    longitude_perihelion_rate_deg_per_cy: f64,
}

/// GM の次元（m³ s⁻² = 加速度 × 面積）。パラメータの型付き取得に使う。
///
/// Terms: PH-18-002
pub type GmQuantity = <Acceleration as core::ops::Mul<Area>>::Output;

/// `astro.sun.gm` の既定値（m³ s⁻²）。平均運動の倍率の分母に使う。
/// `params/astro/sun.toml` の既定値と同じであることを試験で確認する。
///
/// Terms: PH-18-002
pub const SUN_GM_DEFAULT_SI: f64 = 1.327_124_4e20;

/// パラメータから来る地球の定数（SI）。
#[derive(Clone, Copy, Debug, PartialEq)]
struct EarthConstants {
    light_speed: Velocity,
    astronomical_unit: Length,
    /// J2000 の平均黄道傾斜 ε0（rad）。既定は `env.planet.axial_tilt`。
    obliquity_rad: f64,
    /// 地球回転角の進み方の倍率 ω / ω_地球。既定は 1。
    spin_ratio: f64,
}

/// 地球の天体量のモデル。
///
/// Terms: PH-18-002, PH-18-054
#[derive(Clone, Debug, PartialEq)]
pub struct EarthModel {
    elements: EmbElements,
    constants: EarthConstants,
    /// 検査用の切替。
    pub corrections: EarthCorrections,
}

/// 既定の値（`params/` の定義、上書きなし）のパラメータ集合。
///
/// 地球の天体量が読むパラメータ（`const.c`、`astro.au`、`astro.earth.*`、`env.planet.*`）を含む。
/// 定義ファイルはコンパイル時に埋め込む。
///
/// # Errors
/// 定義を読めないとき。
///
/// Terms: PH-01-039, PH-18-054
pub fn default_params() -> Result<ParamSet, CosmosError> {
    let registry = Registry::from_toml_strs(&[
        (
            "core/constants.toml",
            include_str!("../../../params/core/constants.toml"),
        ),
        (
            "astro/sun.toml",
            include_str!("../../../params/astro/sun.toml"),
        ),
        (
            "astro/earth.toml",
            include_str!("../../../params/astro/earth.toml"),
        ),
        (
            "env/planet.toml",
            include_str!("../../../params/env/planet.toml"),
        ),
    ])
    .map_err(|e| CosmosError::Data(e.to_string()))?;
    registry
        .with_overrides(&Overrides::new())
        .map_err(|e| CosmosError::Data(e.to_string()))
}

impl EarthModel {
    /// 既定の値（`params/` の既定値）と `data/cosmos/earth_epoch.toml` から作る。
    ///
    /// # Errors
    /// データファイルまたは定義を読めないとき。
    ///
    /// Terms: PH-18-002
    pub fn new() -> Result<Self, CosmosError> {
        Self::from_params(&default_params()?)
    }

    /// パラメータ集合（上書きを含む）から作る。
    ///
    /// 軌道の永年変化の率と、平均黄経・黄道面の傾きは `data/cosmos/earth_epoch.toml` から取る。
    ///
    /// # Errors
    /// データファイルを読めないとき、またはパラメータの型・単位が合わないとき。
    ///
    /// Terms: PH-18-002, PH-18-054
    pub fn from_params(params: &ParamSet) -> Result<Self, CosmosError> {
        let data_err = |e: echo_params::ParamError| CosmosError::Data(e.to_string());
        let text = include_str!("../../../data/cosmos/earth_epoch.toml");
        let file: EpochFile = toml::from_str(text).map_err(|e| CosmosError::Data(e.to_string()))?;
        let mut elements = file.emb;

        let astronomical_unit = params.get::<Length>("astro.au").map_err(data_err)?;
        let semi_major_axis = params
            .get::<Length>("astro.earth.semi_major_axis")
            .map_err(data_err)?;
        // 表は au で書かれているので、長半径は同じ換算で au に戻して入れる。
        let table_a_au = elements.a_au;
        elements.a_au = semi_major_axis.value() / astronomical_unit.value();
        // 平均運動はケプラーの第三法則に従って n ∝ √GM / a^{3/2} で変える（既定では表の率のまま）。
        // 近日点の移動の率は摂動によるもので、ここでは変えない。
        let sun_gm = params
            .get::<GmQuantity>("astro.sun.gm")
            .map_err(data_err)?
            .value();
        let motion_ratio =
            (sun_gm / SUN_GM_DEFAULT_SI).sqrt() * (table_a_au / elements.a_au).powf(1.5);
        let anomalistic_rate =
            elements.mean_longitude_rate_deg_per_cy - elements.longitude_perihelion_rate_deg_per_cy;
        elements.mean_longitude_rate_deg_per_cy =
            elements.longitude_perihelion_rate_deg_per_cy + anomalistic_rate * motion_ratio;
        elements.e = params
            .get_f64("astro.earth.eccentricity")
            .map_err(data_err)?;
        let perihelion_rad = params
            .get_f64("astro.earth.perihelion_longitude")
            .map_err(data_err)?;
        elements.longitude_perihelion_deg = perihelion_rad / DEG_TO_RAD;

        let light_speed = params.get::<Velocity>("const.c").map_err(data_err)?;
        let obliquity_rad = params.get_f64("env.planet.axial_tilt").map_err(data_err)?;
        let angular_velocity = params
            .get::<Frequency>("env.planet.angular_velocity")
            .map_err(data_err)?;
        let spin_ratio = angular_velocity.value() / EARTH_ANGULAR_VELOCITY_DEFAULT_RAD_S;

        Ok(Self {
            elements,
            constants: EarthConstants {
                light_speed,
                astronomical_unit,
                obliquity_rad,
                spin_ratio,
            },
            corrections: EarthCorrections::default(),
        })
    }

    /// 地球・月重心の位置と速度（黄道 J2000、恒星中心、SI）。時刻は TT の J2000.0 からの秒。
    ///
    /// 平均近点角 M = L − ϖ の変化率（rad s⁻¹）を速度の計算に使う。
    ///
    /// Terms: PH-18-002
    pub fn heliocentric_state_si(&self, t_tt: Time) -> Result<([f64; 3], [f64; 3]), CosmosError> {
        let el = &self.elements;
        let t = julian_centuries_tt(t_tt);
        let a = (el.a_au + el.a_rate_au_per_cy * t) * self.constants.astronomical_unit.value();
        let e = el.e + el.e_rate_per_cy * t;
        let inc = (el.inclination_deg + el.inclination_rate_deg_per_cy * t) * DEG_TO_RAD;
        let lon = (el.mean_longitude_deg + el.mean_longitude_rate_deg_per_cy * t) * DEG_TO_RAD;
        let peri = (el.longitude_perihelion_deg + el.longitude_perihelion_rate_deg_per_cy * t)
            * DEG_TO_RAD;
        let mean_anomaly = lon - peri;
        // 平均近点角の変化率（rad s⁻¹）。L の変化率から ϖ の変化率を引く。
        let n = (el.mean_longitude_rate_deg_per_cy - el.longitude_perihelion_rate_deg_per_cy)
            * DEG_TO_RAD
            / SECONDS_PER_JULIAN_CENTURY;
        // 黄道基準の軌道。昇交点経度 Ω は 0（表の longitude_node）。ω = ϖ − Ω = ϖ。
        state_si_from_mean_anomaly(a, e, inc, 0.0, peri, mean_anomaly, n)
    }

    /// 観測地から見た太陽の地平座標（方位は北から東へ）。
    ///
    /// `delta_t` は TT − UT1（秒）。ΔT の値は呼び出し側が決める（USNO Circular 179 式 (2.9)）。
    ///
    /// Terms: PH-18-054
    pub fn sun_horizontal(
        &self,
        site: &Site,
        t_tt: Time,
        delta_t: Time,
    ) -> Result<SunHorizontal, CosmosError> {
        let c = self.corrections;
        let k = self.constants;
        let (r, v) = self.heliocentric_state_si(t_tt)?;
        let dist = norm(r);
        let s_ecl = aberrated_direction(r, v, c.aberration, k.light_speed);
        let s_eq = mat_vec(&rot1(-k.obliquity_rad), s_ecl);
        let (sun_frame, theta) = if c.precession {
            let sun = mat_vec(
                &precession_matrix_with_obliquity(t_tt, k.obliquity_rad),
                s_eq,
            );
            let theta = if c.sidereal_day {
                gmst_rad_scaled(t_tt, delta_t, k.spin_ratio)
            } else {
                solar_day_rotation_rad_scaled(t_tt, delta_t, k.spin_ratio)
            };
            (sun, theta)
        } else {
            // 歳差を外す検査：J2000 の赤道座標を枠として、恒星時も歳差項を含めない。
            let du = (t_tt.value() - delta_t.value()) / 86_400.0;
            let theta = if c.sidereal_day {
                earth_rotation_turns_scaled(du, k.spin_ratio, true) * std::f64::consts::TAU
            } else {
                solar_day_rotation_rad_scaled(t_tt, delta_t, k.spin_ratio)
            };
            (s_eq, theta)
        };
        let sun_geo = sun_frame.map(|x| x * dist);
        Ok(horizontal(
            site,
            sun_geo,
            theta,
            &Ellipsoid::wgs84(),
            c.parallax,
        ))
    }
}

/// 歳差行列（式 (5.7)、P03）で、J2000 の平均黄道傾斜を `eps0`（rad）に置き換えたもの。
///
/// 式 (5.7) の ωA は ε0 を定数項に持つ（ωA = ε0 + 多項式）。そこで定数項だけを
/// `eps0 − ε0_IAU2006` に置き換え、多項式の変化率（ψA、ωA の残りの項、χA）はそのまま足す。
/// `eps0` が既定の値のとき、[`crate::precession::precession_matrix`] と一致する。
///
/// Terms: PH-18-054
fn precession_matrix_with_obliquity(t_tt: Time, eps0: f64) -> Matrix3 {
    let t = julian_centuries_tt(t_tt);
    let (psi, omega, chi) = precession_angles(t);
    let omega = omega + (eps0 - EPSILON0_ARCSEC * ARCSEC_TO_RAD);
    let p = mat_mul(&rot3(chi), &rot1(-omega));
    let p = mat_mul(&p, &rot3(-psi));
    mat_mul(&p, &rot1(eps0))
}
