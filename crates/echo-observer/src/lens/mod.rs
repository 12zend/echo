//! Sequential spherical lens: prescription, paraxial trace and real-ray trace
//! (`docs/02_light_transport_and_observer.md` §4.1).
//!
//! Conventions:
//! - Light travels in +z. Surface `i` has its vertex on the axis at `z_i`, with
//!   `z_0 = 0` and `z_{i+1} = z_i + thickness_i`.
//! - The radius `R` is signed. `R > 0` means the centre of curvature lies on the
//!   +z side of the vertex. `R = 0` is a plane.
//! - The object-side and image-side media are air with `n = 1`. The air index is
//!   fixed at 1 here; the Edlén formula is a later addition.
//! - Only spherical surfaces are supported. Aspheric surfaces are a later wave.
//!
//! Prescriptions are TOML files under `data/optics/lenses/`. Glass names refer to
//! files under `data/optics/glass/` (for example `N-BK7` → `N-BK7.toml`), and
//! `"air"` denotes the air medium.
//!
//! Terms: PH-08-041, PH-08-042, PH-08-047

pub mod paraxial;
pub mod trace;

use std::fmt;
use std::fs;
use std::path::Path;

use echo_core::units::Length;
use echo_optmat::dispersion::{Glass, GlassError};
use serde::Deserialize;

pub use paraxial::Paraxial;
pub use trace::{Ray, TraceOutcome};

/// Error for lens prescriptions and evaluation.
///
/// Terms: PH-08-047
#[derive(Debug)]
pub enum LensError {
    /// The prescription file could not be read.
    Io(std::io::Error),
    /// The prescription is not valid TOML or lacks required fields.
    Parse(toml::de::Error),
    /// A glass file could not be loaded or evaluated.
    Glass(GlassError),
    /// The prescription is structurally invalid (no surfaces, stop out of range).
    Invalid(&'static str),
    /// A surface has an invalid parameter. Holds the surface index and the reason.
    InvalidSurface(usize, &'static str),
}

impl fmt::Display for LensError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "failed to read lens file: {e}"),
            Self::Parse(e) => write!(f, "failed to parse lens file: {e}"),
            Self::Glass(e) => write!(f, "glass error: {e}"),
            Self::Invalid(what) => write!(f, "invalid lens: {what}"),
            Self::InvalidSurface(i, what) => write!(f, "invalid surface {i}: {what}"),
        }
    }
}

impl std::error::Error for LensError {}

impl From<std::io::Error> for LensError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<toml::de::Error> for LensError {
    fn from(e: toml::de::Error) -> Self {
        Self::Parse(e)
    }
}

impl From<GlassError> for LensError {
    fn from(e: GlassError) -> Self {
        Self::Glass(e)
    }
}

/// The medium that follows a surface (the one on its +z side).
#[derive(Clone, Debug, PartialEq)]
pub enum Medium {
    /// Air with `n = 1`.
    Air,
    /// A transparent glass with Sellmeier dispersion.
    Glass(Glass),
}

/// One spherical refracting surface of a sequential lens.
///
/// Terms: PH-08-041
#[derive(Clone, Debug, PartialEq)]
pub struct Surface {
    /// Signed radius of curvature. Zero means a plane.
    pub radius: Length<f64>,
    /// Axial distance from this vertex to the next vertex. Ignored for the last surface.
    pub thickness: Length<f64>,
    /// Medium on the +z side of this surface.
    pub medium_after: Medium,
    /// Clear semi-aperture (lens barrel or stop radius).
    pub semi_aperture: Length<f64>,
}

/// A sequential lens: surfaces in the order that light meets them.
///
/// Terms: PH-08-041, PH-08-042
#[derive(Clone, Debug, PartialEq)]
pub struct Lens {
    name: String,
    surfaces: Vec<Surface>,
    aperture_stop: usize,
}

#[derive(Deserialize)]
struct RawLens {
    name: String,
    aperture_stop: usize,
    #[serde(rename = "surface")]
    surfaces: Vec<RawSurface>,
}

#[derive(Deserialize)]
struct RawSurface {
    radius_m: f64,
    #[serde(default)]
    thickness_m: f64,
    glass: String,
    semi_aperture_m: f64,
}

impl Lens {
    /// Builds a lens from surfaces that are already in memory.
    ///
    /// Checks that the list is non-empty, that `aperture_stop` is in range, and
    /// that each surface has finite, consistent parameters. A sphere needs a
    /// semi-aperture smaller than `|R|`, or the cap is not a single hemisphere.
    ///
    /// Terms: PH-08-041
    pub fn from_parts(
        name: impl Into<String>,
        surfaces: Vec<Surface>,
        aperture_stop: usize,
    ) -> Result<Self, LensError> {
        if surfaces.is_empty() {
            return Err(LensError::Invalid("no surfaces"));
        }
        if aperture_stop >= surfaces.len() {
            return Err(LensError::Invalid("aperture stop index out of range"));
        }
        let last = surfaces.len() - 1;
        for (i, s) in surfaces.iter().enumerate() {
            let r = s.radius.value();
            let a = s.semi_aperture.value();
            if !r.is_finite() {
                return Err(LensError::InvalidSurface(i, "radius is not finite"));
            }
            if !(a.is_finite() && a > 0.0) {
                return Err(LensError::InvalidSurface(
                    i,
                    "semi-aperture must be positive",
                ));
            }
            if r != 0.0 && a >= r.abs() {
                return Err(LensError::InvalidSurface(
                    i,
                    "semi-aperture must be smaller than |radius|",
                ));
            }
            if i < last {
                let t = s.thickness.value();
                if !(t.is_finite() && t >= 0.0) {
                    return Err(LensError::InvalidSurface(i, "thickness must be >= 0"));
                }
            }
        }
        Ok(Self {
            name: name.into(),
            surfaces,
            aperture_stop,
        })
    }

    /// Loads a prescription TOML file. Glass names are resolved to
    /// `glass_dir/<name>.toml`.
    ///
    /// Terms: PH-08-041
    pub fn load(path: &Path, glass_dir: &Path) -> Result<Self, LensError> {
        let text = fs::read_to_string(path)?;
        let raw: RawLens = toml::from_str(&text)?;
        let mut surfaces = Vec::with_capacity(raw.surfaces.len());
        for s in raw.surfaces {
            let medium_after = if s.glass == "air" {
                Medium::Air
            } else {
                Medium::Glass(Glass::load(&glass_dir.join(format!("{}.toml", s.glass)))?)
            };
            surfaces.push(Surface {
                radius: Length::new(s.radius_m),
                thickness: Length::new(s.thickness_m),
                medium_after,
                semi_aperture: Length::new(s.semi_aperture_m),
            });
        }
        Self::from_parts(raw.name, surfaces, raw.aperture_stop)
    }

    /// Prescription name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Surfaces in the order light meets them.
    pub fn surfaces(&self) -> &[Surface] {
        &self.surfaces
    }

    /// Index of the aperture-stop surface.
    pub fn aperture_stop(&self) -> usize {
        self.aperture_stop
    }

    /// Refractive indices at wavelength `lambda`.
    ///
    /// Element 0 is the object-side medium (air). Element `i + 1` is the medium
    /// after surface `i`. The result has `surfaces().len() + 1` entries.
    ///
    /// Terms: PH-08-038
    pub fn refractive_indices(&self, lambda: Length<f64>) -> Result<Vec<f64>, LensError> {
        let mut n = Vec::with_capacity(self.surfaces.len() + 1);
        n.push(1.0);
        for s in &self.surfaces {
            n.push(match &s.medium_after {
                Medium::Air => 1.0,
                Medium::Glass(g) => g.refractive_index(lambda)?,
            });
        }
        Ok(n)
    }
}
