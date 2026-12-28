//! Moves surfaces and volumes that were made in a frame of their own.
//!
//! Terms: PH-08-002

use std::sync::Arc;

use super::surface::Extended;
use super::{ToLocal, Volume};
use crate::integrator::{Material, SpectralSurface};

impl Extended {
    /// The surface after a move; `map` takes the world to the frame it was made in.
    ///
    /// Terms: PH-08-002
    pub fn placed(mut self, map: &ToLocal) -> Self {
        let frame = match &mut self {
            Self::Film(s) => &mut s.to_local,
            Self::Coat(s) => &mut s.to_local,
            Self::Grating(s) => {
                // The pitch is a property of the material: a larger disc has more tracks.
                &mut s.to_local
            }
            Self::Sheet(s) => &mut s.to_local,
            Self::Real(s) => &mut s.to_local,
            Self::Fluorescent(_) | Self::Retro(_) | Self::Regolith(_) => return self,
        };
        *frame = frame.after(map);
        self
    }
}

impl Material {
    /// The material after a move; `map` takes the world to the frame it was made in.
    ///
    /// Terms: PH-08-002
    pub fn placed(mut self, map: &ToLocal) -> Self {
        if let SpectralSurface::Extended(e) = &self.surface {
            self.surface = SpectralSurface::Extended(Arc::new((**e).clone().placed(map)));
        }
        if let Some(t) = &mut self.thermal {
            t.to_local = t.to_local.after(map);
        }
        if let Some(s) = &mut self.shine {
            s.to_local = s.to_local.after(map);
        }
        self
    }
}

impl Volume {
    /// The volume with `factor` times the coefficients and the emission. A model at the scale `s`
    /// keeps the look of the original with `factor = 1/s`.
    ///
    /// Terms: PH-08-026
    pub fn thinned(self, factor: f64) -> Self {
        self.with_strength(factor)
    }
}
