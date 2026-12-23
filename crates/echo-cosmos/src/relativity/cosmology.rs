//! 平坦な物質 + 宇宙項（ΛCDM、放射なし）の宇宙膨張：共動距離・角直径距離・光度距離・年齢。
//!
//! `E(z) = sqrt(Ω_m (1+z)³ + Ω_Λ)`、`Ω_m + Ω_Λ = 1`。
//! `D_C(z) = (c/H₀) ∫₀^z dz'/E(z')`、`D_A = D_C/(1+z)`、`D_L = (1+z) D_C`。
//! 年齢は `t₀ = (1/H₀) ∫₀^1 da/[a E_a(a)]` を `a = x²` と置換して
//! `t₀ = (1/H₀) ∫₀^1 2x² dx / sqrt(Ω_m + Ω_Λ x⁶)` で積分する。
//!
//! 出典：Friedmann 方程式（Friedmann 1922）と平坦 ΛCDM の距離の標準的な定義。
//! 数値積分は複合 Simpson 則（刻み h に対して 4 次の収束）。
//! 1 Mpc = 3.0856775814913673 × 10²² m（1 pc = 648000 au / π、au = 149597870700 m の定義から導出）。
//!
//! Terms: PH-18-012

use echo_core::units::{Frequency, Length, Time, Velocity};

use super::RelativityError;

/// 1 メガパーセク（m）。1 pc = 648000 au / π、1 au = 149597870700 m（IAU 2012）。
pub const MPC_IN_METERS: f64 = 3.085_677_581_491_367e22;

/// `km s⁻¹ Mpc⁻¹` のハッブル定数を周波数（s⁻¹）に換算する。
///
/// Terms: PH-18-012
pub fn h0_from_km_s_mpc(value_km_s_mpc: f64) -> Result<Frequency, RelativityError> {
    if !value_km_s_mpc.is_finite() || value_km_s_mpc <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "H0 [km s^-1 Mpc^-1]",
            value: value_km_s_mpc,
        });
    }
    // 1 km s⁻¹ Mpc⁻¹ = 1000 m s⁻¹ / MPC_IN_METERS.
    Ok(Frequency::new(value_km_s_mpc * 1000.0 / MPC_IN_METERS))
}

/// 平坦な物質 + 宇宙項の宇宙モデル。
///
/// Terms: PH-18-012
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlatCosmology {
    /// 現在のハッブル定数 H₀（s⁻¹）。
    pub h0: Frequency,
    /// 光速 c（m s⁻¹）。
    pub c: Velocity,
    /// 物質の密度パラメータ Ω_m。
    pub omega_m: f64,
    /// 宇宙項の密度パラメータ Ω_Λ。
    pub omega_lambda: f64,
}

fn validate_intervals(intervals: usize) -> Result<(), RelativityError> {
    if intervals < 2 || intervals % 2 != 0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "intervals (even, >= 2)",
            value: intervals as f64,
        });
    }
    Ok(())
}

fn simpson<F>(f: &F, a: f64, b: f64, intervals: usize) -> Result<f64, RelativityError>
where
    F: Fn(f64) -> f64,
{
    validate_intervals(intervals)?;
    let n = intervals;
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let x = a + h * i as f64;
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(x);
    }
    Ok(sum * h / 3.0)
}

impl FlatCosmology {
    /// モデルを作る。`H₀ > 0`、`Ω_m >= 0`、`Ω_Λ >= 0`、`Ω_m + Ω_Λ = 1`（1e-9 以内）を検査する。
    ///
    /// Terms: PH-18-012
    pub fn new(
        h0: Frequency,
        c: Velocity,
        omega_m: f64,
        omega_lambda: f64,
    ) -> Result<Self, RelativityError> {
        if !h0.value().is_finite() || h0.value() <= 0.0 {
            return Err(RelativityError::ParameterOutOfRange {
                quantity: "h0",
                value: h0.value(),
            });
        }
        if !c.value().is_finite() || c.value() <= 0.0 {
            return Err(RelativityError::NonPositiveSpeedOfLight(c.value()));
        }
        if !omega_m.is_finite() || omega_m < 0.0 {
            return Err(RelativityError::ParameterOutOfRange {
                quantity: "omega_m",
                value: omega_m,
            });
        }
        if !omega_lambda.is_finite() || omega_lambda < 0.0 {
            return Err(RelativityError::ParameterOutOfRange {
                quantity: "omega_lambda",
                value: omega_lambda,
            });
        }
        let sum = omega_m + omega_lambda;
        if (sum - 1.0).abs() > 1.0e-9 {
            return Err(RelativityError::NotFlatCosmology { sum });
        }
        Ok(Self {
            h0,
            c,
            omega_m,
            omega_lambda,
        })
    }

    fn validate_z(z: f64) -> Result<(), RelativityError> {
        if !z.is_finite() || z < 0.0 {
            return Err(RelativityError::ParameterOutOfRange {
                quantity: "redshift z",
                value: z,
            });
        }
        Ok(())
    }

    /// `E(z) = sqrt(Ω_m (1+z)³ + Ω_Λ)`。
    ///
    /// Terms: PH-18-012
    pub fn e_of_z(&self, z: f64) -> Result<f64, RelativityError> {
        Self::validate_z(z)?;
        let e2 = self.omega_m * (1.0 + z).powi(3) + self.omega_lambda;
        Ok(e2.max(0.0).sqrt())
    }

    /// 赤方偏移 z でのハッブルパラメータ `H(z) = H₀ E(z)`。
    ///
    /// Terms: PH-18-012
    pub fn hubble_parameter(&self, z: f64) -> Result<Frequency, RelativityError> {
        let e = self.e_of_z(z)?;
        Ok(Frequency::new(self.h0.value() * e))
    }

    /// 共動距離 `D_C(z)`。複合 Simpson 則（区間数 1024）で積分する。
    ///
    /// Terms: PH-18-012
    pub fn comoving_distance(&self, z: f64) -> Result<Length, RelativityError> {
        self.comoving_distance_with_intervals(z, 1024)
    }

    /// 共動距離 `D_C(z)` を指定した偶数区間数（Simpson 則）で計算する。
    ///
    /// 区間数 `2N` では刻み `h = z/(2N)` に対して 4 次で収束する。
    ///
    /// Terms: PH-18-012
    pub fn comoving_distance_with_intervals(
        &self,
        z: f64,
        intervals: usize,
    ) -> Result<Length, RelativityError> {
        Self::validate_z(z)?;
        validate_intervals(intervals)?;
        if z == 0.0 {
            return Ok(Length::new(0.0));
        }
        // With x = ln(1 + z') the integrand is smooth over any range of z, so one resolution
        // serves nearby galaxies and the microwave background (z near 1100).
        let integrand = |x: f64| {
            let a = x.exp();
            a / (self.omega_m * a * a * a + self.omega_lambda).sqrt()
        };
        let integral = simpson(&integrand, 0.0, z.ln_1p(), intervals)?;
        let hubble_length = self.c.value() / self.h0.value();
        Ok(Length::new(hubble_length * integral))
    }

    /// 角直径距離 `D_A(z) = D_C(z) / (1 + z)`。
    ///
    /// Terms: PH-18-012
    pub fn angular_diameter_distance(&self, z: f64) -> Result<Length, RelativityError> {
        Self::validate_z(z)?;
        Ok(Length::new(self.comoving_distance(z)?.value() / (1.0 + z)))
    }

    /// 光度距離 `D_L(z) = (1 + z) D_C(z)`。
    ///
    /// Terms: PH-18-012
    pub fn luminosity_distance(&self, z: f64) -> Result<Length, RelativityError> {
        Self::validate_z(z)?;
        Ok(Length::new((1.0 + z) * self.comoving_distance(z)?.value()))
    }

    /// 現在の宇宙年齢 `t₀ = (1/H₀) ∫₀^1 2x² dx / sqrt(Ω_m + Ω_Λ x⁶)`（区間数 1024）。
    ///
    /// `Ω_m = 0`（純粋な de Sitter）では年齢が無限大になるためエラーを返す。
    ///
    /// Terms: PH-18-012
    pub fn age_today(&self) -> Result<Time, RelativityError> {
        self.age_today_with_intervals(1024)
    }

    /// 現在の宇宙年齢を指定した偶数区間数（Simpson 則）で計算する。
    ///
    /// Terms: PH-18-012
    pub fn age_today_with_intervals(&self, intervals: usize) -> Result<Time, RelativityError> {
        validate_intervals(intervals)?;
        if self.omega_m <= 0.0 {
            return Err(RelativityError::ParameterOutOfRange {
                quantity: "age requires omega_m > 0",
                value: self.omega_m,
            });
        }
        let integrand = |x: f64| {
            let denom = (self.omega_m + self.omega_lambda * x.powi(6)).sqrt();
            2.0 * x * x / denom
        };
        let integral = simpson(&integrand, 0.0, 1.0, intervals)?;
        Ok(Time::new(integral / self.h0.value()))
    }
}
