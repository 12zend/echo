//! Spectral surface model: maps a wavelength to a single-wavelength [`Bsdf`].
//!
//! The path tracer evaluates the surface at each hero wavelength. Spectral albedo, complex
//! index `n(λ) + i k(λ)`, and the Sellmeier index of a transparent glass are all functions
//! of wavelength; the roughness `alpha` is shared by all wavelengths (it is a geometric
//! property of the surface, not a spectral one).
//!
//! Convention: the frame of [`Bsdf`] has its normal on the side the arriving ray comes
//! from. For a dielectric, `front_face` tells whether that side is the exterior medium (the
//! side the outward normal points to; index 1, vacuum, when no exterior is given) or the
//! interior medium `glass` (the other side).
//!
//! Terms: PH-08-038, PH-08-085, PH-08-086

use std::sync::Arc;

use echo_core::spectral::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, Spectrum};
use echo_core::units::Length;
use echo_optmat::bsdf::Bsdf;
use echo_optmat::bsdf::multiscatter::{ConductorFresnel, Multiscatter};
use echo_optmat::dispersion::{Glass, GlassError};
use echo_optmat::fresnel::ComplexIor;

use super::extended::Extended;

/// How a rough (`alpha > 0`) conductor or dielectric scatters inside its microsurface.
///
/// `Multiple` (the default) is the random walk of Heitz et al. 2016 ([`Multiscatter`]); it
/// keeps the energy that single scattering loses between microfacets. `Single` is the
/// one-bounce GGX lobe ([`Bsdf::RoughConductor`], [`Bsdf::RoughDielectric`]), kept for
/// comparison. Smooth surfaces and Lambert surfaces ignore this setting.
///
/// Terms: PH-08-084
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scattering {
    /// Single scattering (the GGX lobe of [`Bsdf`]).
    Single,
    /// Multiple scattering (the random walk of [`Multiscatter`]).
    #[default]
    Multiple,
}

/// Surface of a primitive as a function of wavelength.
///
/// `alpha == 0` selects the smooth (specular) lobe; `alpha > 0` the GGX rough lobe, scattered
/// as set by [`Scattering`].
///
/// Terms: PH-08-085, PH-08-038, PH-08-084
#[derive(Clone, Debug, PartialEq)]
pub enum SpectralSurface {
    /// Ideal diffuse reflector with spectral albedo in `[0, 1]`.
    Lambert {
        /// Spectral hemispherical albedo (dimensionless).
        albedo: Spectrum,
    },
    /// Metal-like conductor with spectral complex index `n(λ) + i k(λ)`.
    Conductor {
        /// Real part of the index (dimensionless).
        n: Spectrum,
        /// Extinction coefficient (dimensionless, `k >= 0`).
        k: Spectrum,
        /// GGX width (`alpha = 0` for a smooth conductor).
        alpha: f64,
        /// Single or multiple scattering of the rough lobe.
        scattering: Scattering,
    },
    /// Transparent dielectric interface between two media. `glass` is the medium on the
    /// side opposite to the outward normal, `exterior` the medium on the side it points to.
    Dielectric {
        /// Interior medium (validity range checked at construction).
        glass: Glass,
        /// GGX width (`alpha = 0` for a smooth interface).
        alpha: f64,
        /// Exterior medium (validity range checked at construction). `None` is vacuum,
        /// index 1.
        exterior: Option<Glass>,
        /// Single or multiple scattering of the rough lobe.
        scattering: Scattering,
    },
    /// Films, coats, gratings, dyes, sheets, retroreflectors and dust, computed by
    /// [`super::extended`].
    ///
    /// Terms: PH-08-052, PH-08-058
    Extended(Arc<Extended>),
}

impl SpectralSurface {
    /// Lambertian surface with spectral albedo.
    ///
    /// Terms: PH-08-085
    pub fn lambert(albedo: Spectrum) -> Self {
        Self::Lambert { albedo }
    }

    /// Conductor with spectral complex index.
    ///
    /// Terms: PH-08-011
    pub fn conductor(n: Spectrum, k: Spectrum, alpha: f64) -> Self {
        Self::Conductor {
            n,
            k,
            alpha,
            scattering: Scattering::default(),
        }
    }

    /// The same surface with the rough lobe scattered as `scattering`. Has no effect on smooth
    /// or Lambert surfaces.
    ///
    /// Terms: PH-08-084
    pub fn with_scattering(mut self, scattering: Scattering) -> Self {
        match &mut self {
            Self::Conductor {
                scattering: current,
                ..
            }
            | Self::Dielectric {
                scattering: current,
                ..
            } => *current = scattering,
            Self::Lambert { .. } | Self::Extended(_) => {}
        }
        self
    }

    /// Dielectric between `glass` and vacuum (index 1 on the outside).
    ///
    /// Fails if the glass validity range does not cover the whole sampled range
    /// `[LAMBDA_MIN_NM, LAMBDA_MAX_NM]`, so that [`Self::bsdf_at`] cannot fail for any
    /// hero wavelength.
    ///
    /// Terms: PH-08-038
    pub fn dielectric(glass: Glass, alpha: f64) -> Result<Self, GlassError> {
        Self::dielectric_between(glass, None, alpha)
    }

    /// Dielectric interface between the interior medium `glass` and the exterior medium
    /// `exterior` (`None`: vacuum). `glass` is on the side opposite to the outward normal of
    /// the primitive, `exterior` on the side the normal points to.
    ///
    /// Both materials must cover the sampled range, as in [`Self::dielectric`].
    ///
    /// Terms: PH-08-008, PH-08-038
    pub fn dielectric_between(
        glass: Glass,
        exterior: Option<Glass>,
        alpha: f64,
    ) -> Result<Self, GlassError> {
        check_range(&glass)?;
        if let Some(ext) = &exterior {
            check_range(ext)?;
        }
        Ok(Self::Dielectric {
            glass,
            alpha,
            exterior,
            scattering: Scattering::default(),
        })
    }

    /// Refractive index of the interior medium of a dielectric at `lambda`, `None` for other
    /// surfaces.
    ///
    /// Terms: PH-08-038
    pub fn dielectric_index(&self, lambda: Length) -> Option<f64> {
        match self {
            Self::Dielectric { glass, .. } => Some(
                glass
                    .refractive_index(lambda)
                    .expect("validity range is checked at construction"),
            ),
            _ => None,
        }
    }

    /// Refractive index of the exterior medium of a dielectric at `lambda` (1 for vacuum),
    /// `None` for other surfaces.
    ///
    /// Terms: PH-08-008
    pub fn exterior_index(&self, lambda: Length) -> Option<f64> {
        match self {
            Self::Dielectric { exterior, .. } => Some(match exterior {
                Some(ext) => ext
                    .refractive_index(lambda)
                    .expect("validity range is checked at construction"),
                None => 1.0,
            }),
            _ => None,
        }
    }

    /// Relative index `n_interior / n_exterior` of a dielectric at `lambda`, `None` for other
    /// surfaces. Refraction and the Fresnel terms depend on this ratio only.
    ///
    /// Terms: PH-08-008
    pub fn relative_index(&self, lambda: Length) -> Option<f64> {
        let n_in = self.dielectric_index(lambda)?;
        let n_out = self.exterior_index(lambda)?;
        Some(n_in / n_out)
    }

    /// Whether the surface scatters into Dirac deltas only (a smooth conductor or dielectric).
    ///
    /// Terms: PH-08-085
    pub fn is_specular(&self) -> bool {
        match self {
            Self::Lambert { .. } | Self::Extended(_) => false,
            Self::Conductor { alpha, .. } | Self::Dielectric { alpha, .. } => *alpha == 0.0,
        }
    }

    /// Multiple-scattering model of a rough surface at `lambda`, `None` when the surface is
    /// smooth, Lambert, or set to [`Scattering::Single`]. Its conventions are those of
    /// [`Self::bsdf_at`] (the index on the `front_face` side is `eta_i`).
    ///
    /// Terms: PH-08-084
    pub fn multiscatter_at(&self, lambda: Length, front_face: bool) -> Option<Multiscatter> {
        match self {
            Self::Lambert { .. } | Self::Extended(_) => None,
            Self::Conductor {
                n,
                k,
                alpha,
                scattering,
            } => (*alpha > 0.0 && *scattering == Scattering::Multiple).then(|| {
                let ior = ComplexIor::new(n.eval(lambda), k.eval(lambda));
                Multiscatter::conductor(ConductorFresnel::Complex(ior), *alpha)
            }),
            Self::Dielectric {
                alpha, scattering, ..
            } => {
                if *alpha <= 0.0 || *scattering != Scattering::Multiple {
                    return None;
                }
                let n_in = self.dielectric_index(lambda)?;
                let n_out = self.exterior_index(lambda)?;
                let (eta_i, eta_t) = if front_face {
                    (n_out, n_in)
                } else {
                    (n_in, n_out)
                };
                Some(Multiscatter::dielectric(eta_i, eta_t, *alpha))
            }
        }
    }

    /// Single-wavelength BSDF at `lambda`.
    ///
    /// `front_face` is true when the arriving ray comes from the side the geometric normal
    /// points to. For a dielectric this side is the outside medium (index 1).
    ///
    /// For a rough surface with [`Scattering::Multiple`] this is the single-scattering lobe
    /// (for comparison); the integrator uses [`Self::multiscatter_at`] there.
    ///
    /// Terms: PH-08-085, PH-08-038
    pub fn bsdf_at(&self, lambda: Length, front_face: bool) -> Bsdf {
        match self {
            Self::Lambert { albedo } => Bsdf::Lambert {
                albedo: albedo.eval(lambda),
            },
            // The extended tracer resolves these itself.
            Self::Extended(_) => Bsdf::Lambert { albedo: 0.0 },
            Self::Conductor { n, k, alpha, .. } => {
                let ior = ComplexIor::new(n.eval(lambda), k.eval(lambda));
                if *alpha > 0.0 {
                    Bsdf::RoughConductor { ior, alpha: *alpha }
                } else {
                    Bsdf::SmoothConductor { ior }
                }
            }
            Self::Dielectric { alpha, .. } => {
                let n_in = self
                    .dielectric_index(lambda)
                    .expect("dielectric surface has an index");
                let n_out = self
                    .exterior_index(lambda)
                    .expect("dielectric surface has an index");
                let (eta_i, eta_t) = if front_face {
                    (n_out, n_in)
                } else {
                    (n_in, n_out)
                };
                if *alpha > 0.0 {
                    Bsdf::RoughDielectric {
                        eta_i,
                        eta_t,
                        alpha: *alpha,
                    }
                } else {
                    Bsdf::SmoothDielectric { eta_i, eta_t }
                }
            }
        }
    }
}

/// Checks that a material covers the whole sampled range of wavelengths.
fn check_range(glass: &Glass) -> Result<(), GlassError> {
    glass.refractive_index(Length::new(LAMBDA_MIN_NM * 1e-9))?;
    glass.refractive_index(Length::new(LAMBDA_MAX_NM * 1e-9))?;
    Ok(())
}
