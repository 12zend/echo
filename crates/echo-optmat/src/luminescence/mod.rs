//! Luminescence, incandescence and related light-emitting processes.
//!
//! Models for the terms of wave 17, chapter 8:
//! - [`emission`] — spontaneous emission, general luminescence, fluorescence, phosphorescence
//! - [`incandescence`] — grey-body incandescence from Planck's law
//! - [`chem`] — chemiluminescence and bioluminescence reaction kinetics
//! - [`electric`] — electroluminescence (carrier recombination and extraction)
//! - [`photochem`] — photobleaching, photochromism and fluorescent brightening
//! - [`quantum_dot`] — Brus size-dependent emission and the spherical confinement eigenvalue
//! - [`scintillation`] — atmospheric turbulence phase screens, Fried parameter and Fresnel propagation
//!
//! Terms: PH-08-057, PH-08-060, PH-08-061, PH-08-062, PH-08-063, PH-08-064, PH-08-065,
//! PH-08-095, PH-08-097, PH-08-098, PH-08-102, PH-08-109, PH-08-117

pub mod chem;
pub mod electric;
pub mod emission;
pub mod incandescence;
pub mod photochem;
pub mod quantum_dot;
pub mod scintillation;
