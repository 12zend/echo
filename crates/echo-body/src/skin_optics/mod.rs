//! Skin and appearance models for T-0384 (PH-15-033..043, PH-15-051).
//!
//! The module separates the observable models from the lab scenes in
//! `crate::labs::skin_optics`:
//!
//! - [`optics`]: layered skin reflectance from melanin, haemoglobin and bile
//!   pigments, rendered through CIE 1931 into linear sRGB camera patches;
//! - [`wound`]: linear wound-area closure and the Fisher-KPP reaction-diffusion
//!   front;
//! - [`bruise`]: blood resorption and haemoglobin degradation stages;
//! - [`edema`]: Starling filtration and tissue-volume balance;
//! - [`dehydration`]: total body water, loss fraction and plasma/turgor change;
//! - [`sunburn`]: UV erythema dose and melanin response;
//! - [`flushing`]: Poiseuille flow and skin blood-volume fraction;
//! - [`piloerection`]: follicle bump geometry and surface normals;
//! - [`expression`]: linear blendshape facial displacement;
//! - [`wrinkles`]: thin-film buckling wavelength from numerical energy
//!   minimisation;
//! - [`hair`]: hair and nail growth plus the three-state hair-cycle Markov
//!   chain;
//! - [`aging`]: age-dependent tissue properties.
//!
//! Terms: PH-15-033, PH-15-034, PH-15-035, PH-15-036, PH-15-038, PH-15-039,
//! PH-15-040, PH-15-041, PH-15-042, PH-15-043, PH-15-051

pub mod aging;
pub mod bruise;
pub mod dehydration;
pub mod edema;
pub mod expression;
pub mod flushing;
pub mod hair;
pub mod optics;
pub mod piloerection;
pub mod sunburn;
pub mod wound;
pub mod wrinkles;
