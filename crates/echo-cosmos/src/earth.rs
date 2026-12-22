//! 地球の天体量による太陽の位置（T-0073 の本体）。
//!
//! - 軌道：JPL 近似惑星位置（Table 1、EM Bary）の平均要素と、その 1 世紀あたりの変化率
//!   （`data/cosmos/earth_epoch.toml`）。平均近点角 M = L − ϖ。
//! - 歳差：IAU 2000 P03（USNO Circular 179、式 (5.7)、[`crate::precession`]）。
//! - 地球回転：ERA と GMST（USNO Circular 179、式 (2.11)、(2.12)、[`crate::time`]）。
//! - 光行差：観測者の速度 v/c による方向の変化（[`crate::planet::aberrated_direction`]）。
//! - 視差：観測地の位置（WGS 84 の楕円体、測地緯度）による。
//!
//! 入れていないもの（誤差の見積もりは各テストの注記を参照）：章動（約 0.005°）、
//! 惑星の摂動と平均要素の近似（名目 20″）、月による地球の揺れ（約 0.0018°）、
//! 日周光行差（約 0.0001°）、極運動（約 0.0001°）、大気差。
//!
//! Terms: PH-18-002, PH-18-054

use echo_core::units::Time;
use serde::Deserialize;

use crate::planet::{Ellipsoid, Site, SunHorizontal, aberrated_direction, horizontal, norm};
use crate::precession::{ecliptic_to_equatorial_j2000, mat_vec, precession_matrix};
use crate::time::{
    SECONDS_PER_JULIAN_CENTURY, earth_rotation_turns, gmst_rad, julian_centuries_tt,
    solar_day_only_rotation_rad,
};
use crate::{CosmosError, kepler::state_si_from_mean_anomaly};

/// 1 au（m）。IAU 2012 Resolution B2 の定義値。
pub const ASTRONOMICAL_UNIT_M: f64 = 149_597_870_700.0;

const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;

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

/// 地球の天体量のモデル。
///
/// Terms: PH-18-002, PH-18-054
#[derive(Clone, Debug, PartialEq)]
pub struct EarthModel {
    elements: EmbElements,
    /// 検査用の切替。
    pub corrections: EarthCorrections,
}

impl EarthModel {
    /// `data/cosmos/earth_epoch.toml` から作る。
    ///
    /// # Errors
    /// データファイルを読めないとき。
    ///
    /// Terms: PH-18-002
    pub fn new() -> Result<Self, CosmosError> {
        let text = include_str!("../../../data/cosmos/earth_epoch.toml");
        let file: EpochFile = toml::from_str(text).map_err(|e| CosmosError::Data(e.to_string()))?;
        Ok(Self {
            elements: file.emb,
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
        let a = (el.a_au + el.a_rate_au_per_cy * t) * ASTRONOMICAL_UNIT_M;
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
        let (r, v) = self.heliocentric_state_si(t_tt)?;
        let dist = norm(r);
        let s_ecl = aberrated_direction(r, v, c.aberration);
        let s_eq = mat_vec(&ecliptic_to_equatorial_j2000(), s_ecl);
        let (sun_frame, theta) = if c.precession {
            let sun = mat_vec(&precession_matrix(t_tt), s_eq);
            let theta = if c.sidereal_day {
                gmst_rad(t_tt, delta_t)
            } else {
                solar_day_only_rotation_rad(t_tt, delta_t)
            };
            (sun, theta)
        } else {
            // 歳差を外す検査：J2000 の赤道座標を枠として、恒星時も歳差項を含めない。
            let du = (t_tt.value() - delta_t.value()) / 86_400.0;
            let theta = if c.sidereal_day {
                earth_rotation_turns(du) * std::f64::consts::TAU
            } else {
                solar_day_only_rotation_rad(t_tt, delta_t)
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
