//! Electrochemistry and batteries (§24, PH-24-001 to PH-24-011, without thermal runaway).
//!
//! Modules:
//! - [`units`]: typed SI quantities used in the public API.
//! - [`constants`]: fundamental constants and the reference state, with sources.
//! - [`nernst`]: Nernst equation and reversible voltages from Gibbs energies.
//! - [`kinetics`]: Butler–Volmer, Tafel and concentration overpotential.
//! - [`diffusion`]: planar diffusion (Cottrell) and the Nernst diffusion layer.
//! - [`double_layer`]: Helmholtz, Gouy–Chapman and Stern double-layer capacitance.
//! - [`particle`]: single-particle diffusion inside an electrode particle (analytic series).
//! - [`cell`]: lumped battery cell (SOC, RC polarization, terminal voltage, heat).
//! - [`fuel_cell`] and [`electrolysis`]: H2/O2 cell and water electrolysis voltage curves.
//! - [`faraday`]: gas production by Faraday's law.
//! - [`self_discharge`]: first-order parasitic discharge with an Arrhenius rate.
//!
//! # Sign convention (common to PH-24-001 to PH-24-011)
//!
//! - The electrode reaction current density `i` (A m⁻²) is positive for **oxidation**.
//!   At the anode (oxidation) `i > 0`; at the cathode (reduction) `i < 0`.
//! - The external cell current `I` (A) is positive for **discharge** (`I > 0`
//!   discharge, `I < 0` charge). During discharge the negative electrode (anode)
//!   carries `+I/A` of oxidation current and the positive electrode carries `−I/A`.
//! - The overpotential is `η = E − E_eq` for each electrode. At the anode
//!   (oxidation) `η > 0` is an activation drive; at the cathode `η < 0`.
//! - Nernst for the reduction `Ox + n e⁻ → Red`:
//!   `E = E° + (RT/nF) ln(a_Ox / a_Red)`.
//! - Terminal voltage: `V = OCV + η₊ − η₋ − I R_int`. During discharge `η₊ < 0`,
//!   `η₋ > 0`, so `V < OCV`; during charge `V > OCV`.
//! - Electrolysis and fuel cells use the same electrode signs. Their functions
//!   document the cell current direction they take.
//!
//! Every public function that returns a physical quantity is typed; `f64` is used
//! only inside the function bodies.

pub mod cell;
pub mod constants;
pub mod diffusion;
pub mod double_layer;
pub mod electrolysis;
pub mod faraday;
pub mod fuel_cell;
pub mod kinetics;
pub mod nernst;
pub mod particle;
pub mod self_discharge;
pub mod units;

/// Errors for inputs outside the validity range of a model or for invalid parameters.
///
/// Terms: PH-24-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ElectrochemError {
    /// A parameter is non-finite, non-positive where positive is required, or otherwise invalid.
    InvalidInput(&'static str),
    /// The model is not valid here (for example, current at or above the limiting current).
    OutsideValidity(&'static str),
}

impl core::fmt::Display for ElectrochemError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::OutsideValidity(msg) => write!(f, "outside validity range: {msg}"),
        }
    }
}

/// Result type of this module.
pub type ElectrochemResult<T> = core::result::Result<T, ElectrochemError>;
