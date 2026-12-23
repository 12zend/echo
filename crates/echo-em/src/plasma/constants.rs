//! Physical constants used by the plasma modules, in SI units.
//!
//! Source: `params/core/constants.toml` (the same values as the registry).
//! `c`, `h`, `e`, `k_B` are exact SI 2019 definitions; `epsilon_0`, `mu_0`,
//! `m_e`, `m_p` are CODATA 2022 recommended values (NIST).

/// Speed of light in vacuum, m s^-1 (exact). Terms: PH-21-005
pub const SPEED_OF_LIGHT: f64 = 299792458.0;
/// Elementary charge, C (exact). Terms: PH-21-001
pub const ELEMENTARY_CHARGE: f64 = 1.602176634e-19;
/// Boltzmann constant, J K^-1 (exact). Terms: PH-21-001
pub const BOLTZMANN: f64 = 1.380649e-23;
/// Planck constant, J s (exact). Terms: PH-21-001
pub const PLANCK: f64 = 6.62607015e-34;
/// Vacuum permittivity, F m^-1 (CODATA 2022). Terms: PH-21-003
pub const EPSILON_0: f64 = 8.8541878188e-12;
/// Vacuum permeability, N A^-2 (CODATA 2022). Terms: PH-21-008
pub const MU_0: f64 = 1.25663706127e-6;
/// Electron rest mass, kg (CODATA 2022). Terms: PH-21-005
pub const ELECTRON_MASS: f64 = 9.1093837139e-31;
/// Proton rest mass, kg (CODATA 2022). Terms: PH-21-005
pub const PROTON_MASS: f64 = 1.67262192595e-27;
