//! Surface waves on water: linear dispersion, wind-sea spectra, a seeded linear sea
//! surface with its time evolution, and second-order Stokes waves with a breaking criterion.
//!
//! Scope: linear, inviscid, irrotational potential flow (PH-05-035 T1, PH-05-036 T1,
//! PH-05-037 T1), the wind-sea spectrum and directional spreading (PH-05-037 spectral
//! form), the deep-water second-order Stokes profile (PH-05-037 T1 補正), and the empirical
//! breaking criterion as a judgement only (PH-05-038 T0/T1). Breaking dynamics, the
//! nonlinear free-surface solver (HOS/VOF) and viscous damping are out of scope.
//!
//! Terms: PH-05-035, PH-05-036, PH-05-037, PH-05-038

pub mod breaking;
pub mod dispersion;
pub mod field;
pub mod spectrum;
pub mod stokes;
