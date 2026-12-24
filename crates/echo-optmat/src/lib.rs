//! `echo-optmat` — Optical bridge: physical state -> spectral optical properties (complex refractive index, BSDF, scattering, emission).
//!
//! 担当分野: §8 光学（材料側）（`docs/01_architecture.md` §11）。

pub mod crystals_plasmon;
pub mod labs;
pub mod luminescence;
pub mod nonlinear;
pub mod scattering;

pub mod air;
pub mod bsdf;
pub mod dispersion;
pub mod droplet_optics;
pub mod emission;
pub mod fresnel;
pub mod ice_halo;
pub mod metal;
pub mod microfacet;
pub mod mie;
pub mod molecular;
pub mod natural;
pub mod ocean;
pub mod regolith;
pub mod thinfilm;
pub mod transparent;
pub mod wave_optics;
