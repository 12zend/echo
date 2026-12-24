//! Tectonics models: plate kinematics, subduction, lithosphere loading, geodynamo and
//! mantle/crust heat transport.
//!
//! All models are deterministic and use SI units (`echo_core::units` where an alias
//! exists, plain SI `f64` with documented units otherwise).
//!
//! Terms: PH-13-001, PH-13-002, PH-13-003, PH-13-006, PH-13-021, PH-13-022,
//! PH-13-023, PH-13-024, PH-13-025, PH-13-040

pub mod convection;
pub mod heat;
pub mod lithosphere;
pub mod magnetism;
pub mod plate;
pub mod subduction;
