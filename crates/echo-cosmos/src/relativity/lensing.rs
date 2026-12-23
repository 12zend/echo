//! 薄い重力レンズ（点質量）：アインシュタイン半径、レンズ方程式、像の位置と倍率。
//!
//! 式の出典：点レンズのレンズ方程式と倍率は Paczyński (1986), ApJ 304, 1 の標準的な式
//! （本文は未確認）。`θ_E = sqrt((4GM/c²) D_ls / (D_l D_s))`、
//! `β = θ − θ_E²/θ`、`μ = (u² + 2)/(u sqrt(u² + 4))`（`u = β/θ_E`）。
//!
//! Terms: PH-18-006

use echo_core::units::{Length, Velocity};

use super::RelativityError;
use super::gravity::gravitational_radius;
use crate::GravitationalParameter;

/// 点質量レンズのアインシュタイン半径（角度、rad）。
///
/// `theta_E = sqrt((4GM/c²) D_ls / (D_l D_s))`。
/// 距離 `d_l`（観測者–レンズ）、`d_s`（観測者–光源）、`d_ls`（レンズ–光源）はすべて正で、
/// `d_s > d_l` が必要。
///
/// Terms: PH-18-006
pub fn einstein_radius(
    gm: GravitationalParameter,
    c: Velocity,
    d_l: Length,
    d_s: Length,
    d_ls: Length,
) -> Result<f64, RelativityError> {
    let rg = gravitational_radius(gm, c)?.value();
    let dl = d_l.value();
    let ds = d_s.value();
    let dls = d_ls.value();
    for (quantity, value) in [("d_l", dl), ("d_s", ds), ("d_ls", dls)] {
        if !value.is_finite() || value <= 0.0 {
            return Err(RelativityError::LengthOutOfRange { quantity, value });
        }
    }
    if !ds.is_finite() || ds <= dl {
        return Err(RelativityError::LengthOutOfRange {
            quantity: "d_s - d_l",
            value: ds - dl,
        });
    }
    let theta_e_sq = 4.0 * rg * dls / (dl * ds);
    Ok(theta_e_sq.sqrt())
}

/// 点レンズの像。
///
/// Terms: PH-18-006
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensImage {
    /// 観測者から見た位置（rad、2 次元の角度平面）。
    pub position_rad: [f64; 2],
    /// 符号付き倍率（パリティを含む。負は反転像）。
    pub signed_magnification: f64,
}

/// 点レンズの像の解。
///
/// Terms: PH-18-006
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointLensImages {
    /// 完全な整列（β = 0）：像は半径 `theta_E` のアインシュタイン環。
    EinsteinRing {
        /// 環の半径（rad）。
        radius_rad: f64,
    },
    /// 光源が整列していない：2 つの像（同じ側に明るい像、反対側に暗い反転像）。
    TwoImages {
        /// 2 つの像。`images[0]` が光源と同じ側（正の倍率）、`images[1]` が反対側。
        images: [LensImage; 2],
    },
}

fn norm2(v: [f64; 2]) -> f64 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

/// 点レンズのレンズ方程式 `β = θ − θ_E² θ / |θ|²` を評価する。
///
/// `theta_e_rad > 0`、`image_angle` は零ベクトルでないこと。
/// 戻り値は光源の角度位置 β（rad、2 次元）。
///
/// Terms: PH-18-006
pub fn lens_equation(image_angle: [f64; 2], theta_e_rad: f64) -> Result<[f64; 2], RelativityError> {
    if !theta_e_rad.is_finite() || theta_e_rad <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "theta_e_rad",
            value: theta_e_rad,
        });
    }
    let r2 = image_angle[0] * image_angle[0] + image_angle[1] * image_angle[1];
    if !r2.is_finite() || r2 <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "image_angle",
            value: r2.sqrt(),
        });
    }
    let factor = theta_e_rad * theta_e_rad / r2;
    Ok([
        image_angle[0] - factor * image_angle[0],
        image_angle[1] - factor * image_angle[1],
    ])
}

/// 点レンズの 2 つの像の符号付き倍率 `(μ₊, μ₋)`（`u = β/θ_E > 0`）。
///
/// `μ± = 1/2 ± (u² + 2)/(2 u sqrt(u² + 4))`。和は 1（面の輝度の保存）。
///
/// Terms: PH-18-006
pub fn magnification_pair(u: f64) -> Result<(f64, f64), RelativityError> {
    if !u.is_finite() || u <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "u",
            value: u,
        });
    }
    let term = (u * u + 2.0) / (2.0 * u * (u * u + 4.0).sqrt());
    Ok((0.5 + term, 0.5 - term))
}

/// 点レンズの全増光率 `μ = (u² + 2) / (u sqrt(u² + 4))`（`u = β/θ_E >= 0`）。
///
/// `u = 0`（完全な整列）では発散するため `f64::INFINITY` を返す。
///
/// Terms: PH-18-006
pub fn point_lens_total_magnification(u: f64) -> Result<f64, RelativityError> {
    if !u.is_finite() || u < 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "u",
            value: u,
        });
    }
    if u == 0.0 {
        return Ok(f64::INFINITY);
    }
    Ok((u * u + 2.0) / (u * (u * u + 4.0).sqrt()))
}

/// 点質量レンズの像と倍率を解析的に求める。
///
/// `source_angle` は観測者から見た光源の角度位置 β（rad、2 次元平面）、
/// `theta_e_rad` はアインシュタイン半径 θ_E（rad）。
/// `|β| = 0` のときは [`PointLensImages::EinsteinRing`]、それ以外は
/// `θ± = (β ± sqrt(β² + 4θ_E²))/2` の 2 像を返す。
///
/// Terms: PH-18-006
pub fn point_lens_images(
    source_angle: [f64; 2],
    theta_e_rad: f64,
) -> Result<PointLensImages, RelativityError> {
    if !theta_e_rad.is_finite() || theta_e_rad <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "theta_e_rad",
            value: theta_e_rad,
        });
    }
    let beta = norm2(source_angle);
    if !beta.is_finite() {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "source_angle",
            value: beta,
        });
    }
    if beta == 0.0 {
        return Ok(PointLensImages::EinsteinRing {
            radius_rad: theta_e_rad,
        });
    }
    let u = beta / theta_e_rad;
    let root = (u * u + 4.0).sqrt();
    let scale_plus = (u + root) * 0.5;
    let scale_minus = (u - root) * 0.5;
    let dir = [source_angle[0] / beta, source_angle[1] / beta];
    let (mu_plus, mu_minus) = magnification_pair(u)?;
    let plus_pos = [
        dir[0] * scale_plus * theta_e_rad,
        dir[1] * scale_plus * theta_e_rad,
    ];
    let minus_pos = [
        dir[0] * scale_minus * theta_e_rad,
        dir[1] * scale_minus * theta_e_rad,
    ];
    Ok(PointLensImages::TwoImages {
        images: [
            LensImage {
                position_rad: plus_pos,
                signed_magnification: mu_plus,
            },
            LensImage {
                position_rad: minus_pos,
                signed_magnification: mu_minus,
            },
        ],
    })
}
