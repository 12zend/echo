//! 湿り空気と凝結（PH-06-045 の T0・T1 の範囲、PH-06-044 の過飽和の判定）。
//!
//! - 湿り空気の状態（分圧、質量分率、露点、密度）：[`air`]。飽和蒸気圧は
//!   [`crate::water::saturation`]（IF97 領域 4）を使う。
//! - 空気と水蒸気の輸送係数（粘度、熱伝導率、水蒸気の拡散係数）：[`transport`]。
//! - 自然対流の相関式（Churchill & Chu 1975）：[`convection`]。
//! - 冷たい壁への凝結の速さと壁の熱収支（ステファン流れを含む）：[`condensation`]。
//!
//! 定数の出典は各定数の doc に書く。本モジュールの係数で、本文の確認が済んでいない
//! 項目（湿球温度の式、飽和蒸気圧の増強係数）は含めていない（`data/thermo/humid_air/README.md`）。
//!
//! Terms: PH-06-045, PH-06-044, PH-06-025

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

pub mod air;
pub mod condensation;
pub mod convection;
pub mod transport;

/// Universal gas constant R, J/(mol K). CODATA 2018 (exact in the SI).
///
/// Terms: PH-06-045
pub const GAS_CONSTANT: f64 = 8.314_462_618;

/// Molar mass of water, kg/mol. IUPAC value 18.0153(3) g/mol.
///
/// Terms: PH-06-045
pub const MOLAR_MASS_WATER: f64 = 0.018_015_3;

/// Molar mass of dry air, kg/mol. CIPM-2007 (NIST), M_a = 28.965 46 g/mol.
///
/// Terms: PH-06-045
pub const MOLAR_MASS_DRY_AIR: f64 = 0.028_965_46;

/// Stefan-Boltzmann constant, W/(m^2 K^4). CODATA 2018 (exact, 5.670 374 419e-8).
///
/// Terms: PH-06-045
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

/// Standard gravity g, m/s^2 (BIPM).
///
/// Terms: PH-06-045
pub const STANDARD_GRAVITY: f64 = 9.806_65;

/// Specific heat capacity of dry air at constant pressure, J/(kg K), at about 300 K.
/// Source: University of Waterloo MHTL property table (Hilsenrath and Touloukian data).
/// Temperature dependence is neglected (要確認).
///
/// Terms: PH-06-045
pub const AIR_HEAT_CAPACITY: f64 = 1006.3;

/// Prandtl number of air, about 300 K (Engineering ToolBox dry-air table, 要確認).
///
/// Terms: PH-06-045
pub const AIR_PRANDTL: f64 = 0.707;

/// Heat flux, W/m^2.
///
/// Terms: PH-06-045
pub type HeatFlux<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Heat transfer coefficient, W/(m^2 K).
///
/// Terms: PH-06-045
pub type HeatTransferCoefficient<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Mass flux, kg/(m^2 s).
///
/// Terms: PH-06-045
pub type MassFlux<T = f64> = Quantity<Dim<N2, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Diffusion coefficient, m^2/s.
///
/// Terms: PH-06-045
pub type Diffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;
