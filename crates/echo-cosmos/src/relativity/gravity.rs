//! 重力による時間の遅れ・赤方偏移・フレーム・ドラッギング（弱場の Schiff 式）。
//!
//! 式の出典：
//! - Schwarzschild 計量の静的時計：`dτ/dt = sqrt(1 − r_s/r)`、赤方偏移
//!   `1+z = sqrt((1−r_s/r_o)/(1−r_s/r_e))`（Schwarzschild 解、標準的な導出）。
//! - 円軌道の時計：`dτ/dt = sqrt(1 − 3GM/(r c²))`（Schwarzschild 測地線の円軌道、
//!   PH-18-008 の T1 式）。
//! - Lense–Thirring / Schiff の陀螺儀の歳差：`Ω = G/(c² r³) [3(J·r̂)r̂ − J]`
//!   （Schiff 1960, PNAS 46, 871。本文は未確認。極軌道平均 `GJ/(2c²r³)` は軌道平均から導出）。
//!
//! Terms: PH-18-005, PH-18-008, PH-18-010, PH-18-011, PH-18-047

use echo_core::units::{AngularMomentum, Frequency, Length, Velocity};

use super::RelativityError;
use crate::GravitationalParameter;

fn validate_c(c: Velocity) -> Result<f64, RelativityError> {
    let cv = c.value();
    if !cv.is_finite() || cv <= 0.0 {
        return Err(RelativityError::NonPositiveSpeedOfLight(cv));
    }
    Ok(cv)
}

/// 重力半径 `r_g = GM / c²`。
///
/// Terms: PH-18-005, PH-18-021
pub fn gravitational_radius(
    gm: GravitationalParameter,
    c: Velocity,
) -> Result<Length, RelativityError> {
    let cv = validate_c(c)?;
    Ok(Length::new(gm.m3_per_s2() / (cv * cv)))
}

/// Schwarzschild 半径 `r_s = 2 GM / c² = 2 r_g`。
///
/// Terms: PH-18-005, PH-18-021
pub fn schwarzschild_radius(
    gm: GravitationalParameter,
    c: Velocity,
) -> Result<Length, RelativityError> {
    Ok(Length::new(2.0 * gravitational_radius(gm, c)?.value()))
}

/// 静的な観測者の時計の進み率 `dτ/dt = sqrt(1 − r_s/r)`。
///
/// 半径 `r` は地平面 `r_s` の外でなければならない。
///
/// Terms: PH-18-008
pub fn static_clock_rate(
    gm: GravitationalParameter,
    r: Length,
    c: Velocity,
) -> Result<f64, RelativityError> {
    let rg = gravitational_radius(gm, c)?.value();
    let rs = 2.0 * rg;
    let rv = r.value();
    if !rv.is_finite() || rv <= rs {
        return Err(RelativityError::RadiusNotOutsideHorizon {
            radius: rv,
            horizon: rs,
        });
    }
    Ok((1.0 - rs / rv).sqrt())
}

/// 弱い重力場の静的な時計の進み率 `dτ/dt ≈ 1 − GM/(r c²)`。
///
/// Terms: PH-18-008
pub fn weak_field_clock_rate(
    gm: GravitationalParameter,
    r: Length,
    c: Velocity,
) -> Result<f64, RelativityError> {
    let rg = gravitational_radius(gm, c)?.value();
    let rv = r.value();
    if !rv.is_finite() || rv <= 0.0 {
        return Err(RelativityError::RadiusOutOfRange {
            radius: rv,
            minimum: 0.0,
        });
    }
    Ok(1.0 - rg / rv)
}

/// 円軌道（Schwarzschild 測地線）の時計の進み率 `dτ/dt = sqrt(1 − 3 GM/(r c²))`。
///
/// `r > 3 GM/c²`（光子球の外）が必要。
///
/// Terms: PH-18-008, PH-18-021
pub fn circular_orbit_clock_rate(
    gm: GravitationalParameter,
    r: Length,
    c: Velocity,
) -> Result<f64, RelativityError> {
    let rg = gravitational_radius(gm, c)?.value();
    let rv = r.value();
    if !rv.is_finite() || rv <= 3.0 * rg {
        return Err(RelativityError::RadiusOutOfRange {
            radius: rv,
            minimum: 3.0 * rg,
        });
    }
    Ok((1.0 - 3.0 * rg / rv).sqrt())
}

/// Schwarzschild 計量での重力赤方偏移 `z = sqrt((1−r_s/r_o)/(1−r_s/r_e)) − 1`。
///
/// `r_emit` は放出点、`r_obs` は観測点の半径。両方とも地平面の外。
/// 放出点が観測点より深いと `z > 0`（赤方偏移）。
///
/// Terms: PH-18-010, PH-18-011
pub fn gravitational_redshift(
    gm: GravitationalParameter,
    r_emit: Length,
    r_obs: Length,
    c: Velocity,
) -> Result<f64, RelativityError> {
    let rg = gravitational_radius(gm, c)?.value();
    let rs = 2.0 * rg;
    let re = r_emit.value();
    let ro = r_obs.value();
    if !re.is_finite() || re <= rs {
        return Err(RelativityError::RadiusNotOutsideHorizon {
            radius: re,
            horizon: rs,
        });
    }
    if !ro.is_finite() || ro <= rs {
        return Err(RelativityError::RadiusNotOutsideHorizon {
            radius: ro,
            horizon: rs,
        });
    }
    let ratio = ((1.0 - rs / ro) / (1.0 - rs / re)).sqrt();
    Ok(ratio - 1.0)
}

/// 弱い重力場の重力赤方偏移 `z ≈ GM/c² (1/r_e − 1/r_o)`。
///
/// Terms: PH-18-010, PH-18-011
pub fn gravitational_redshift_weak(
    gm: GravitationalParameter,
    r_emit: Length,
    r_obs: Length,
    c: Velocity,
) -> Result<f64, RelativityError> {
    let rg = gravitational_radius(gm, c)?.value();
    let re = r_emit.value();
    let ro = r_obs.value();
    if !re.is_finite() || re <= 0.0 {
        return Err(RelativityError::RadiusOutOfRange {
            radius: re,
            minimum: 0.0,
        });
    }
    if !ro.is_finite() || ro <= 0.0 {
        return Err(RelativityError::RadiusOutOfRange {
            radius: ro,
            minimum: 0.0,
        });
    }
    Ok(rg * (1.0 / re - 1.0 / ro))
}

/// Schiff 式による陀螺儀の歳差角速度 `Ω = G/(c² r³) [3(J·r̂)r̂ − J]`。
///
/// `spin` は中心天体の自転角運動量 `J`、`position` は中心からの位置。
/// `gravitational_constant` は万有引力定数 G（CODATA 2022 では 6.67430e-11
/// m³ kg⁻¹ s⁻²）。戻り値の単位は rad s⁻¹（次元は s⁻¹）。
///
/// Terms: PH-18-047
pub fn schiff_gyroscope_precession(
    spin: [AngularMomentum; 3],
    position: [Length; 3],
    gravitational_constant: f64,
    c: Velocity,
) -> Result<[Frequency; 3], RelativityError> {
    let cv = validate_c(c)?;
    if !gravitational_constant.is_finite() || gravitational_constant <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "gravitational_constant",
            value: gravitational_constant,
        });
    }
    let r = [
        position[0].value(),
        position[1].value(),
        position[2].value(),
    ];
    let rnorm = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    if !rnorm.is_finite() || rnorm <= 0.0 {
        return Err(RelativityError::RadiusOutOfRange {
            radius: rnorm,
            minimum: 0.0,
        });
    }
    let rhat = [r[0] / rnorm, r[1] / rnorm, r[2] / rnorm];
    let j = [spin[0].value(), spin[1].value(), spin[2].value()];
    let j_dot_rhat = j[0] * rhat[0] + j[1] * rhat[1] + j[2] * rhat[2];
    let prefactor = gravitational_constant / (cv * cv * rnorm * rnorm * rnorm);
    let mut omega = [0.0; 3];
    for i in 0..3 {
        omega[i] = prefactor * (3.0 * j_dot_rhat * rhat[i] - j[i]);
    }
    Ok([
        Frequency::new(omega[0]),
        Frequency::new(omega[1]),
        Frequency::new(omega[2]),
    ])
}

/// 極軌道を一周平均した Schiff 歳差の大きさ `G J / (2 c² r³)`。
///
/// `spin_magnitude` は `|J|`、`radius` は軌道半径。戻り値は歳差角速度（rad s⁻¹）。
/// 極軌道（軌道面が J を含む）の円軌道で `3(J·r̂)r̂ − J` を一周平均すると
/// `J/2` になることから導く。
///
/// Terms: PH-18-047
pub fn schiff_polar_orbit_average(
    spin_magnitude: AngularMomentum,
    radius: Length,
    gravitational_constant: f64,
    c: Velocity,
) -> Result<Frequency, RelativityError> {
    let cv = validate_c(c)?;
    if !gravitational_constant.is_finite() || gravitational_constant <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "gravitational_constant",
            value: gravitational_constant,
        });
    }
    let r = radius.value();
    if !r.is_finite() || r <= 0.0 {
        return Err(RelativityError::RadiusOutOfRange {
            radius: r,
            minimum: 0.0,
        });
    }
    let omega = gravitational_constant * spin_magnitude.value() / (2.0 * cv * cv * r * r * r);
    Ok(Frequency::new(omega))
}
