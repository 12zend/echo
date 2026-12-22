//! Adopted constants and layer tables of the U.S. Standard Atmosphere 1976.
//!
//! The values are data in `data/atmos/us1976/` (`constants.toml`, `layers.toml`) with
//! their sources in `data/atmos/us1976/README.md`. They are the standard's own adopted
//! values and are kept apart from the CODATA constants in `params/`.
//!
//! Terms: PH-09-001, PH-09-038

use serde::Deserialize;

/// Adopted single-valued constants of the standard (SI units).
///
/// Terms: PH-09-001
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Us1976Constants {
    /// Universal gas constant R* in J/(mol K) (Table 2: 8.31432e3 N m/(kmol K)).
    pub gas_constant_j_per_mol_k: f64,
    /// Avogadro constant N_A in 1/mol (Table 2: 6.022169e26 /kmol).
    pub avogadro_per_mol: f64,
    /// Boltzmann constant k in J/K (Table 2: 1.380622e-23).
    pub boltzmann_j_per_k: f64,
    /// Sea-level mean molar mass M0 in kg/mol (Section 1.2.4: 28.9644 kg/kmol).
    pub molar_mass_sea_level_kg_per_mol: f64,
    /// Standard gravity g0 = g0' in m/s^2 (Table 2: 9.80665).
    pub g0_m_per_s2: f64,
    /// Earth radius r0 in m (Table 2: 6 356 766 m).
    pub earth_radius_m: f64,
    /// Sea-level pressure P0 in Pa (Table 2: 1.013250e5 Pa).
    pub p0_pa: f64,
    /// Sea-level temperature T0 in K (Table 2: 288.15 K).
    pub t0_k: f64,
}

/// Table of M/M0 against geopotential altitude (Table 8), used above 79 km.
///
/// Terms: PH-09-001
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct MolarMassRatioTable {
    /// Geopotential altitudes in metres, strictly increasing.
    pub h_m: Vec<f64>,
    /// `M / M0` at each altitude.
    pub ratio: Vec<f64>,
}

/// Layer structure of the standard: bases and lapse rates (Table 4), and the M/M0 table.
///
/// Terms: PH-09-038
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct LayerTable {
    /// Base geopotential altitudes `H_b` in metres. Seven layers, so eight values; the last
    /// value is the top of the 0-86 km region (84 852 m).
    pub base_geopotential_m: Vec<f64>,
    /// Molecular-scale lapse rate `L_M,b` in K/m for each of the seven layers.
    pub lapse_k_per_m: Vec<f64>,
    /// M/M0 correction (Table 8).
    pub molar_mass_ratio: MolarMassRatioTable,
}

#[derive(Deserialize)]
struct ConstantsFile {
    constants: Us1976Constants,
}

/// Source text of the constants, embedded at compile time from `data/atmos/us1976/`.
pub(crate) const CONSTANTS_TOML: &str = include_str!("../../../data/atmos/us1976/constants.toml");

/// Source text of the layer table, embedded at compile time from `data/atmos/us1976/`.
pub(crate) const LAYERS_TOML: &str = include_str!("../../../data/atmos/us1976/layers.toml");

/// Parses the constants from their TOML text.
pub(crate) fn parse_constants(text: &str) -> Result<Us1976Constants, String> {
    toml::from_str::<ConstantsFile>(text)
        .map(|f| f.constants)
        .map_err(|e| format!("constants.toml: {e}"))
}

/// Parses the layer table from its TOML text.
pub(crate) fn parse_layers(text: &str) -> Result<LayerTable, String> {
    toml::from_str::<LayerTable>(text).map_err(|e| format!("layers.toml: {e}"))
}
