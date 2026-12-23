//! 惑星の環（PH-18-039）：ロッシュ限界、光学的厚さの分布による透過。
//!
//! ロッシュ限界（衛星が潮汐で壊れない距離の下限）：
//!
//! - 剛体の衛星：表面の潮汐加速度の差 `2 G M_p s / d³` と自己重力 `(4/3) π G ρ_s s` の釣り合いから
//!   `d = (2 ρ_p / ρ_s)^{1/3} R_p = 2^{1/3} R_p (ρ_p/ρ_s)^{1/3}`（導出は `rigid_roche_limit` の doc）。
//! - 流体の衛星：係数は約 2.44 と教科書に書かれるが、本モジュールでは未確認（`FLUID_ROCHE_COEFFICIENT`
//!   は unverified）。出典（Chandrasekhar, *Ellipsoidal Figures of Equilibrium* (1969) など）の本文を
//!   確認するまで、この係数を出典付きとして使わない。
//!
//! 透過：光学的厚さ τ の層を視線方向の余弦 μ で通るときの透過率 `T = exp(−τ/μ)`。
//!
//! 出典：Roche（1849）、Chandrasekhar（1969）。版と章は要確認。
//!
//! Terms: PH-18-039

use echo_core::units::{Density, Length};

use super::CelestialError;

/// 流体の衛星のロッシュ係数（約 2.44）。**unverified**：出典の本文で未確認。
pub const FLUID_ROCHE_COEFFICIENT: f64 = 2.44;

/// 剛体の衛星のロッシュ限界 `d = (2 ρ_p / ρ_s)^{1/3} R_p`。
///
/// 導出：衛星の表面の一点で、潮汐加速度の差 `2 G M_p s / d³` が自己重力 `G m_s / s² = (4/3) π G ρ_s s` と
/// 釣り合う。`M_p = (4/3) π R_p³ ρ_p` を代入すると `d³ = 2 R_p³ ρ_p / ρ_s`。
///
/// # Errors
/// 密度または半径が正でないとき。
///
/// Terms: PH-18-039
pub fn rigid_roche_limit(
    planet_radius: Length,
    planet_density: Density,
    satellite_density: Density,
) -> Result<Length, CelestialError> {
    let r = planet_radius.value();
    let rho_p = planet_density.value();
    let rho_s = satellite_density.value();
    if !(r > 0.0 && rho_p > 0.0 && rho_s > 0.0) {
        return Err(CelestialError::InvalidParameter(
            "radius and densities must be positive",
        ));
    }
    Ok(Length::new(r * (2.0 * rho_p / rho_s).cbrt()))
}

/// 流体の衛星のロッシュ限界 `d = 2.44 R_p (ρ_p/ρ_s)^{1/3}`（係数は unverified）。
///
/// Terms: PH-18-039
pub fn fluid_roche_limit(
    planet_radius: Length,
    planet_density: Density,
    satellite_density: Density,
) -> Result<Length, CelestialError> {
    let r = planet_radius.value();
    let rho_p = planet_density.value();
    let rho_s = satellite_density.value();
    if !(r > 0.0 && rho_p > 0.0 && rho_s > 0.0) {
        return Err(CelestialError::InvalidParameter(
            "radius and densities must be positive",
        ));
    }
    Ok(Length::new(
        FLUID_ROCHE_COEFFICIENT * r * (rho_p / rho_s).cbrt(),
    ))
}

/// 光学的厚さ τ、視線の余弦 μ（0 < μ ≤ 1）の透過率 `exp(−τ/μ)`。
///
/// Terms: PH-18-039
pub fn transmission(tau: f64, mu: f64) -> Result<f64, CelestialError> {
    if !(tau >= 0.0 && mu > 0.0 && mu <= 1.0) {
        return Err(CelestialError::InvalidParameter(
            "need tau >= 0 and 0 < mu <= 1",
        ));
    }
    Ok((-tau / mu).exp())
}

/// 動径方向の一つの帯（一様な光学的厚さ）。
///
/// 隙間は、どの帯にも含まれない半径として表す。
///
/// Terms: PH-18-039
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RingBand {
    /// 内縁の半径。
    pub inner: Length,
    /// 外縁の半径。
    pub outer: Length,
    /// 光学的厚さ τ（無次元）。
    pub tau: f64,
}

/// 半径 `r` での光学的厚さ（帯の重なりは和）。どの帯にも含まれなければ 0。
///
/// Terms: PH-18-039
pub fn optical_depth_at(bands: &[RingBand], r: Length) -> f64 {
    bands
        .iter()
        .filter(|b| r.value() >= b.inner.value() && r.value() <= b.outer.value())
        .map(|b| b.tau)
        .sum()
}
