//! 水蒸気の熱力学量：IAPWS-IF97 領域 2（R7-97(2012) §6、式 (15)-(17)）。
//!
//! 無次元の比ギブズ自由エネルギー γ = γ°(π, τ) + γ^r(π, τ)、π = p / p* (p* = 1 MPa)、
//! τ = T* / T (T* = 540 K)、R = 0.461 526 kJ/(kg K)。
//! γ° = ln π + Σ n°_j τ^{J°_j}、γ^r = Σ n_i π^{I_i} (τ - 0.5)^{J_i}。
//! 係数は Table 10（理想気体部分）と Table 11（残差部分）。検査値は Table 15。
//!
//! 適用範囲：273.15 K ≤ T ≤ 1073.15 K、0 < p ≤ 100 MPa。領域 2 と領域 3 の境界
//! （B23 線）は検査していない。飽和線の上の蒸気（T ≤ 647 K）では呼び出し側が保証する。
//! 準安定の蒸気（IF97 式 (18)）は未実装。
//!
//! Terms: PH-06-008, PH-06-009

use echo_core::units::{Density, Pressure, Temperature};

use super::{SpecificEnergy, SpecificHeat, WaterError};

/// Specific gas constant of IF97, J/(kg K).
const R_WATER: f64 = 461.526;
/// Reduced pressure unit p*, Pa.
const P_STAR: f64 = 1.0e6;
/// Reduced temperature unit T*, K.
const T_STAR: f64 = 540.0;
const T_MIN_K: f64 = 273.15;
const T_MAX_K: f64 = 1073.15;
const P_MAX_PA: f64 = 100.0e6;

/// Ideal-gas part exponents `J°_j` and coefficients `n°_j`, R7-97(2012) Table 10 (j = 1..9).
const J0: [f64; 9] = [0.0, 1.0, -5.0, -4.0, -3.0, -2.0, -1.0, 2.0, 3.0];
const N0: [f64; 9] = [
    -0.969_276_865_002_17e1,
    0.100_866_559_680_18e2,
    -0.560_879_112_830_20e-2,
    0.714_527_380_814_55e-1,
    -0.407_104_982_239_28,
    0.142_408_191_714_44e1,
    -0.438_395_113_194_50e1,
    -0.284_086_324_607_72,
    0.212_684_637_533_07e-1,
];

/// Residual part `(I_i, J_i, n_i)`, R7-97(2012) Table 11 (i = 1..43).
const RESIDUAL: [(i32, i32, f64); 43] = [
    (1, 0, -0.177_317_424_732_13e-2),
    (1, 1, -0.178_348_622_923_58e-1),
    (1, 2, -0.459_960_136_963_65e-1),
    (1, 3, -0.575_812_590_834_32e-1),
    (1, 6, -0.503_252_787_279_30e-1),
    (2, 1, -0.330_326_416_702_03e-4),
    (2, 2, -0.189_489_875_163_15e-3),
    (2, 4, -0.393_927_772_433_55e-2),
    (2, 7, -0.437_972_956_505_73e-1),
    (2, 36, -0.266_745_479_140_87e-4),
    (3, 0, 0.204_817_376_923_09e-7),
    (3, 1, 0.438_706_672_844_35e-6),
    (3, 3, -0.322_776_772_385_70e-4),
    (3, 6, -0.150_339_245_421_48e-2),
    (3, 35, -0.406_682_535_626_49e-1),
    (4, 1, -0.788_473_095_593_67e-9),
    (4, 2, 0.127_907_178_522_85e-7),
    (4, 3, 0.482_253_727_185_07e-6),
    (5, 7, 0.229_220_763_376_61e-5),
    (6, 3, -0.167_147_664_510_61e-10),
    (6, 16, -0.211_714_723_213_55e-2),
    (6, 35, -0.238_957_419_341_04e2),
    (7, 0, -0.590_595_643_242_70e-17),
    (7, 11, -0.126_218_088_991_01e-5),
    (7, 25, -0.389_468_424_357_39e-1),
    (8, 8, 0.112_562_113_604_59e-10),
    (8, 36, -0.823_113_408_979_98e1),
    (9, 13, 0.198_097_128_020_88e-7),
    (10, 4, 0.104_069_652_101_74e-18),
    (10, 10, -0.102_347_470_959_29e-12),
    (10, 14, -0.100_181_793_795_11e-8),
    (16, 29, -0.808_829_086_469_85e-10),
    (16, 50, 0.106_930_318_794_09),
    (18, 57, -0.336_622_505_741_71),
    (20, 20, 0.891_858_453_554_21e-24),
    (20, 35, 0.306_293_168_762_32e-12),
    (20, 48, -0.420_024_676_982_08e-5),
    (21, 21, -0.590_560_296_856_39e-25),
    (22, 53, 0.378_269_476_134_57e-5),
    (23, 39, -0.127_686_089_346_81e-14),
    (24, 26, 0.730_876_105_950_61e-28),
    (24, 40, 0.554_147_153_507_78e-16),
    (24, 58, -0.943_697_072_412_10e-6),
];

/// Thermodynamic properties of water vapour at one state.
///
/// Terms: PH-06-008, PH-06-009
#[derive(Debug, Clone, Copy)]
pub struct VaporProperties {
    /// Mass density.
    ///
    /// Terms: PH-06-008
    pub density: Density,
    /// Isobaric heat capacity.
    ///
    /// Terms: PH-06-008
    pub isobaric_heat_capacity: SpecificHeat,
    /// Specific enthalpy on the IF97 reference state (region 1 consistent at the triple point).
    ///
    /// Terms: PH-06-009
    pub enthalpy: SpecificEnergy,
    /// Specific internal energy u = h - p v.
    ///
    /// Terms: PH-06-008
    pub internal_energy: SpecificEnergy,
    /// Specific entropy.
    ///
    /// Terms: PH-06-008
    pub entropy: SpecificHeat,
    /// Specific Gibbs free energy.
    ///
    /// Terms: PH-06-008
    pub gibbs_energy: SpecificEnergy,
}

/// Evaluates the properties of water vapour at `(t, p)` from IF97 region 2.
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside 273.15 K to 1073.15 K and 0 < p <= 100 MPa.
///
/// Terms: PH-06-008, PH-06-009
pub fn properties(t: Temperature, p: Pressure) -> Result<VaporProperties, WaterError> {
    let t_k = t.value();
    let p_pa = p.value();
    if !(T_MIN_K..=T_MAX_K).contains(&t_k) {
        return Err(WaterError::OutOfRange {
            quantity: "water vapour properties",
            bound: "273.15 K <= T <= 1073.15 K",
        });
    }
    if !(p_pa > 0.0 && p_pa <= P_MAX_PA) {
        return Err(WaterError::OutOfRange {
            quantity: "water vapour properties",
            bound: "0 < p <= 100 MPa",
        });
    }
    let pi = p_pa / P_STAR;
    let tau = T_STAR / t_k;

    // Ideal-gas part: gamma0 = ln(pi) + sum n0 tau^J0.
    let mut g0 = pi.ln();
    let mut g0_t = 0.0;
    let mut g0_tt = 0.0;
    for (&j, &n) in J0.iter().zip(N0.iter()) {
        g0 += n * tau.powf(j);
        g0_t += n * j * tau.powf(j - 1.0);
        g0_tt += n * j * (j - 1.0) * tau.powf(j - 2.0);
    }
    let g0_p = 1.0 / pi;

    // Residual part: gammar = sum n pi^I (tau - 0.5)^J.
    let mut gr = 0.0;
    let mut gr_p = 0.0;
    let mut gr_t = 0.0;
    let mut gr_tt = 0.0;
    let d = tau - 0.5;
    for &(i, j, n) in RESIDUAL.iter() {
        let (fi, fj) = (f64::from(i), f64::from(j));
        gr += n * pi.powi(i) * d.powi(j);
        gr_p += n * fi * pi.powi(i - 1) * d.powi(j);
        gr_t += n * fj * pi.powi(i) * d.powi(j - 1);
        gr_tt += n * fj * (fj - 1.0) * pi.powi(i) * d.powi(j - 2);
    }
    let g_pi = g0_p + gr_p;
    let g_tau = g0_t + gr_t;
    let g_tautau = g0_tt + gr_tt;
    let gamma = g0 + gr;

    let rt = R_WATER * t_k;
    // v = (dg/dp)_T = R T gamma_pi / p*.
    let specific_volume = rt * g_pi / P_STAR;
    let enthalpy = rt * tau * g_tau;
    let internal_energy = enthalpy - p_pa * specific_volume;
    let entropy = R_WATER * (tau * g_tau - gamma);
    let cp = -R_WATER * tau * tau * g_tautau;

    Ok(VaporProperties {
        density: Density::new(1.0 / specific_volume),
        isobaric_heat_capacity: SpecificHeat::new(cp),
        enthalpy: SpecificEnergy::new(enthalpy),
        internal_energy: SpecificEnergy::new(internal_energy),
        entropy: SpecificHeat::new(entropy),
        gibbs_energy: SpecificEnergy::new(rt * gamma),
    })
}
