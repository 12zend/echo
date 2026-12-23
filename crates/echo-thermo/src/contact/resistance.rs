//! 真実接触面・接触熱コンダクタンス・接触点（PH-06-038）。
//!
//! Cooper–Mikic–Yovanovich (1969) 型の経験式（カード PH-06-038 の T1）：
//!
//! `h_c = C k_s (m/σ) (P/H_c)^n`
//!
//! ここで `k_s` は二つの材料の調和平均の熱伝導率、`σ` は表面粗さの二乗平均平方根、
//! `m` は傾斜、`P` は接触圧、`H_c` は微小硬さ。カードは書誌と係数が版により
//! 異なるとしているため、`C`・`n` は [`ContactModel`] で呼び出し側が渡す
//! （unverified）。真実接触面積率は塑性接触の近似 `A_c/A = P/H_c`（Bowden &
//! Tabor 型、要確認）として与える。
//!
//! 適用範囲：`σ > 0`、`m > 0`、`0 <= P <= H_c`、`H_c > 0`、`k_s > 0`。
//! 範囲外は [`ContactError`] を返す。
//!
//! Terms: PH-06-038

use echo_core::units::{Area, Length, Pressure};

use super::{Conductivity, ContactError, HeatTransferCoefficient, require_positive};

/// Empirical coefficients and surface parameters of the CMY contact model.
///
/// `coefficient` and `pressure_exponent` correspond to `C` and `n` of
/// `h_c = C k_s (m/σ) (P/H_c)^n`. The literature values are unverified in this
/// task; the caller supplies them explicitly.
///
/// Terms: PH-06-038
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactModel {
    /// RMS surface roughness `σ`, m.
    ///
    /// Terms: PH-06-038
    pub rms_roughness: Length,
    /// Effective surface slope `m` (dimensionless).
    ///
    /// Terms: PH-06-038
    pub slope: f64,
    /// Microhardness `H_c`, Pa.
    ///
    /// Terms: PH-06-038
    pub hardness: Pressure,
    /// Leading coefficient `C` (unverified; card quotes 1.25 for CMY 1969).
    ///
    /// Terms: PH-06-038
    pub coefficient: f64,
    /// Pressure exponent `n` (unverified; card quotes 0.95 for CMY 1969).
    ///
    /// Terms: PH-06-038
    pub pressure_exponent: f64,
}

impl ContactModel {
    fn validate(&self) -> Result<(), ContactError> {
        require_positive(self.rms_roughness.value(), "RMS roughness")?;
        require_positive(self.slope, "surface slope")?;
        require_positive(self.hardness.value(), "microhardness")?;
        require_positive(self.coefficient, "CMY coefficient")?;
        require_positive(self.pressure_exponent, "CMY pressure exponent")?;
        Ok(())
    }
}

/// Harmonic mean of two thermal conductivities, `k_s = 2 k_1 k_2/(k_1 + k_2)`.
///
/// # Errors
///
/// Returns [`ContactError::OutOfRange`] for non-positive conductivities.
///
/// Terms: PH-06-038
pub fn harmonic_mean_conductivity(
    k1: Conductivity,
    k2: Conductivity,
) -> Result<Conductivity, ContactError> {
    require_positive(k1.value(), "conductivity 1")?;
    require_positive(k2.value(), "conductivity 2")?;
    let a = k1.value();
    let b = k2.value();
    Ok(Conductivity::new(2.0 * a * b / (a + b)))
}

/// Contact heat-transfer coefficient `h_c`, W/(m² K).
///
/// `h_c = C k_s (m/σ) (P/H_c)^n`, with `P/H_c <= 1`. The correlation
/// coefficients are supplied in `model` and are unverified (see module doc).
///
/// # Errors
///
/// Returns [`ContactError::OutOfRange`] for invalid properties or pressure
/// outside `0 <= P <= H_c`.
///
/// Terms: PH-06-038
pub fn contact_conductance(
    mean_conductivity: Conductivity,
    pressure: Pressure,
    model: &ContactModel,
) -> Result<HeatTransferCoefficient, ContactError> {
    model.validate()?;
    require_positive(mean_conductivity.value(), "mean thermal conductivity")?;
    let p = pressure.value();
    if p.is_nan() || p < 0.0 {
        return Err(ContactError::OutOfRange {
            quantity: "contact pressure",
            bound: "P >= 0",
        });
    }
    let ratio = p / model.hardness.value();
    if ratio > 1.0 || !ratio.is_finite() {
        return Err(ContactError::OutOfRange {
            quantity: "contact pressure ratio",
            bound: "P / H_c <= 1",
        });
    }
    let h = model.coefficient
        * mean_conductivity.value()
        * (model.slope / model.rms_roughness.value())
        * ratio.powf(model.pressure_exponent);
    Ok(HeatTransferCoefficient::new(h))
}

/// Fraction of apparent area in true contact, `A_c/A = P/H_c`.
///
/// Plastic-asperity approximation (Bowden & Tabor type, unverified details).
///
/// # Errors
///
/// Returns [`ContactError::OutOfRange`] for `H_c <= 0` or `P` outside `[0, H_c]`.
///
/// Terms: PH-06-038
pub fn true_contact_area_fraction(
    pressure: Pressure,
    hardness: Pressure,
) -> Result<f64, ContactError> {
    require_positive(hardness.value(), "microhardness")?;
    let p = pressure.value();
    if p.is_nan() || p < 0.0 || p > hardness.value() {
        return Err(ContactError::OutOfRange {
            quantity: "contact pressure",
            bound: "0 <= P <= H_c",
        });
    }
    Ok(p / hardness.value())
}

/// True contact area `A_c = (P/H_c) A_apparent`, m².
///
/// # Errors
///
/// Propagates [`true_contact_area_fraction`] and checks positive apparent area.
///
/// Terms: PH-06-038
pub fn true_contact_area(
    pressure: Pressure,
    hardness: Pressure,
    apparent_area: Area,
) -> Result<Area, ContactError> {
    require_positive(apparent_area.value(), "apparent area")?;
    let fraction = true_contact_area_fraction(pressure, hardness)?;
    Ok(Area::new(fraction * apparent_area.value()))
}

/// Radius of each of `spot_count` equal circular true-contact spots, m.
///
/// `a = sqrt(A_c / (π N))`. This represents an array of `N` contact spots
/// carrying the true contact area.
///
/// # Errors
///
/// Returns [`ContactError::OutOfRange`] for non-positive area or zero count.
///
/// Terms: PH-06-038
pub fn contact_spot_radius(real_area: Area, spot_count: usize) -> Result<Length, ContactError> {
    require_positive(real_area.value(), "true contact area")?;
    if spot_count == 0 {
        return Err(ContactError::OutOfRange {
            quantity: "contact spot count",
            bound: "N >= 1",
        });
    }
    let radius = (real_area.value() / (core::f64::consts::PI * spot_count as f64)).sqrt();
    Ok(Length::new(radius))
}
