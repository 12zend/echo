//! `atmosphere` — Spherical shell atmosphere: polarized multiple scattering of sky light (T-0077).
//!
//! Contents:
//! - [`shell`]: altitude profile, ray–shell geometry, optical depth, delta-tracking walk.
//! - [`aerosol`]: aerosol phase matrix table (`P11, P12, P33, P34`), its sampling, and the
//!   aerosol scattering as a second scatterer (T-0083).
//! - [`frame`]: Stokes reference frames (scattering plane, meridian) and frame rotations.
//! - [`trace`]: `trace_sky`, the backward polarized path tracer with next-event estimation.
//!
//! Conventions: `data/validation/rayleigh_tables/README.md` (Japanese). Summary: the scattering
//! plane is the Q reference at each vertex, the meridian of the observed beam is the Q reference
//! of the observer, and `S3 = 2 Im(E1 E2*)` with `e2 = p × e1` (ADR-0005).
//!
//! Not covered: refraction by the atmosphere, spectral MIS, and the direct view of the sun disk
//! (see `trace` docs). The ozone cross section enters per node, evaluated by the caller at the node
//! temperature.
//!
//! Terms: PH-08-021, PH-08-093, PH-08-106, PH-09-001

pub mod aerosol;
pub mod frame;
pub mod refraction;
pub mod shell;
pub mod space;
pub mod trace;

pub use aerosol::{AerosolError, AerosolPhase};
pub use shell::{AtmosphereNode, ShellError, SphericalAtmosphere, Walk};
pub use trace::{Observer, SkyEstimate, SkySettings, SunBeam, sun_transmittance, trace_sky};
