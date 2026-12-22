//! Integrator-side scene: primitives with a spectral surface and self-emission, a uniform
//! environment, and optional half-space clipping of a shape (for open shells).
//!
//! Terms: PH-08-001, PH-08-002, PH-08-007

use std::sync::Arc;

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};

use super::sun::SunDisk;
use super::surface::SpectralSurface;
use crate::geometry::{Hit, Mesh, Ray, Shape};
use crate::volume::MediumSpec;

/// Surface attributes used by the path tracer.
///
/// The surface maps a wavelength to a single-wavelength BSDF (see [`SpectralSurface`]). The
/// self-emission `emission` is kept separately from the BSDF: it is a uniform spectral
/// radiance leaving the surface on both sides (the side that is seen is the only one a
/// camera path reaches, so the choice is not observable in closed scenes).
///
/// Terms: PH-08-007, PH-08-085
#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    /// Wavelength-dependent surface model.
    pub surface: SpectralSurface,
    /// Uniform spectral radiance emitted by the surface (zero for a passive surface).
    pub emission: SpectralRadiance,
    /// Participating medium filling the inside of the surface (`None`: no medium inside).
    /// A ray entering the surface from outside continues in this medium; a ray leaving it
    /// continues in the scene's ambient medium (see [`Scene::set_ambient_medium`]).
    ///
    /// Terms: PH-08-093
    pub interior: Option<MediumSpec>,
    /// Participating medium on the outside of the surface (`None`: the scene's ambient medium).
    /// A ray leaving the surface from inside continues in this medium. A ray arriving from
    /// outside is not affected: it keeps the medium it travels in.
    ///
    /// Terms: PH-08-093
    pub exterior: Option<MediumSpec>,
}

impl Material {
    /// Passive Lambertian surface with the given spectral albedo.
    ///
    /// Terms: PH-08-007
    pub fn lambertian(reflectance: Spectrum) -> Self {
        Self::surface(SpectralSurface::lambert(reflectance))
    }

    /// Passive surface with an arbitrary spectral model.
    ///
    /// Terms: PH-08-085
    pub fn surface(surface: SpectralSurface) -> Self {
        Self {
            surface,
            emission: SpectralRadiance::new(0.0),
            interior: None,
            exterior: None,
        }
    }

    /// Fills the inside of the surface with a participating medium.
    ///
    /// Terms: PH-08-093
    pub fn with_interior(mut self, medium: MediumSpec) -> Self {
        self.interior = Some(medium);
        self
    }

    /// Puts a participating medium on the outside of the surface. A ray leaving the surface from
    /// inside continues in this medium instead of the ambient one.
    ///
    /// Terms: PH-08-093
    pub fn with_exterior(mut self, medium: MediumSpec) -> Self {
        self.exterior = Some(medium);
        self
    }

    /// Adds a uniform self-emission to this material.
    ///
    /// Terms: PH-08-085
    pub fn with_emission(mut self, emission: SpectralRadiance) -> Self {
        self.emission = emission;
        self
    }
}

/// Half-space `(p - point) · normal >= 0` that a hit point must satisfy to count.
///
/// Used to cut a sphere into an open shell. Hits outside the half-space are ignored and the
/// next intersection of the same shape is tried.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipHalfSpace {
    /// A point on the boundary plane, in metres.
    pub point: Vec3<f64>,
    /// Unit normal pointing into the kept half-space.
    pub normal: Vec3<f64>,
}

impl ClipHalfSpace {
    /// Half-space kept on the side `normal` points to.
    ///
    /// Terms: PH-08-002
    pub fn new(point: Vec3<f64>, normal: Vec3<f64>) -> Self {
        Self {
            point,
            normal: normal.normalized(),
        }
    }

    fn contains(&self, p: Vec3<f64>) -> bool {
        (p - self.point).dot(self.normal) >= 0.0
    }
}

/// Geometry of a primitive: an analytic shape or a triangle mesh with its BVH.
///
/// The path tracer uses the geometric normal of a hit for every event (scattering, refraction,
/// shadow rays). The interpolated shading normal of a mesh is not used, because it would break
/// the energy conservation and reciprocity that the reference integrators rely on.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, PartialEq)]
pub enum PrimitiveShape {
    /// Closed-form shape.
    Analytic(Shape),
    /// Triangle mesh, shared between primitives.
    Mesh(Arc<Mesh>),
}

impl PrimitiveShape {
    /// Nearest hit of the shape in `ray`'s interval, with the geometric normal.
    ///
    /// Terms: PH-08-002
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        match self {
            Self::Analytic(shape) => shape.intersect(ray),
            Self::Mesh(mesh) => mesh.intersect(ray).map(|m| m.hit),
        }
    }
}

impl From<Shape> for PrimitiveShape {
    fn from(shape: Shape) -> Self {
        Self::Analytic(shape)
    }
}

impl From<Mesh> for PrimitiveShape {
    fn from(mesh: Mesh) -> Self {
        Self::Mesh(Arc::new(mesh))
    }
}

/// A shape with its material and an optional clip.
///
/// Terms: PH-08-002, PH-08-007
#[derive(Debug, Clone, PartialEq)]
pub struct Primitive {
    /// Geometry in metres.
    pub shape: PrimitiveShape,
    /// Surface attributes.
    pub material: Material,
    /// Optional half-space restriction of the shape's surface.
    pub clip: Option<ClipHalfSpace>,
}

impl Primitive {
    /// Unclipped primitive. `shape` is an analytic [`Shape`] or a [`Mesh`].
    ///
    /// Terms: PH-08-002
    pub fn new(shape: impl Into<PrimitiveShape>, material: Material) -> Self {
        Self {
            shape: shape.into(),
            material,
            clip: None,
        }
    }

    /// Restricts the primitive to a half-space.
    ///
    /// Terms: PH-08-002
    pub fn clipped(mut self, clip: ClipHalfSpace) -> Self {
        self.clip = Some(clip);
        self
    }

    /// Nearest admissible hit of this primitive in `ray`'s interval.
    ///
    /// For a clipped shape, rejected hits are skipped by moving `t_min` just past them.
    ///
    /// Terms: PH-08-002
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        let mut query = *ray;
        loop {
            let hit = self.shape.intersect(&query)?;
            match &self.clip {
                Some(clip) if !clip.contains(hit.point) => {
                    // The next root along the ray is strictly farther than `hit.t`.
                    // `hit.t >= 0`, so incrementing the bit pattern moves to the next float.
                    query.t_min = f64::from_bits(hit.t.to_bits() + 1);
                    if query.t_min > query.t_max {
                        return None;
                    }
                }
                _ => return Some(hit),
            }
        }
    }
}

/// Scene for the path tracer: primitives plus a uniform environment.
///
/// Rays that miss every primitive see the environment radiance. Linear search (BVH later).
///
/// Terms: PH-08-002, PH-08-001
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    primitives: Vec<Primitive>,
    environment: SpectralRadiance,
    /// Wavelength-dependent environment radiance, when set (overrides `environment`).
    environment_spectrum: Option<Spectrum>,
    sun: Option<SunDisk>,
    ambient: Option<MediumSpec>,
}

impl Scene {
    /// Empty scene under a uniform environment of spectral radiance `environment`.
    ///
    /// Terms: PH-08-001
    pub fn new(environment: SpectralRadiance) -> Self {
        Self {
            primitives: Vec::new(),
            environment,
            environment_spectrum: None,
            sun: None,
            ambient: None,
        }
    }

    /// Sets the medium that fills all space outside the primitives' interiors. It is infinite:
    /// a ray in it escapes only through an unattenuated wavelength (σ_t = 0).
    ///
    /// Terms: PH-08-093
    pub fn set_ambient_medium(&mut self, medium: MediumSpec) {
        self.ambient = Some(medium);
    }

    /// The ambient medium, if any.
    ///
    /// Terms: PH-08-093
    pub fn ambient_medium(&self) -> Option<&MediumSpec> {
        self.ambient.as_ref()
    }

    /// Adds the solar disk as a directional, wavelength-dependent light source.
    ///
    /// The disk is not a primitive: it is sampled by next-event estimation and is seen by
    /// rays that escape the scene inside its cone.
    ///
    /// Terms: PH-08-087
    pub fn set_sun(&mut self, sun: SunDisk) {
        self.sun = Some(sun);
    }

    /// The solar disk, if the scene has one.
    ///
    /// Terms: PH-08-087
    pub fn sun(&self) -> Option<&SunDisk> {
        self.sun.as_ref()
    }

    /// Adds a primitive.
    ///
    /// Terms: PH-08-002
    pub fn push(&mut self, primitive: Primitive) {
        self.primitives.push(primitive);
    }

    /// Replaces the uniform environment by a spectral one: the radiance seen by a ray that
    /// escapes is `spectrum(λ)` at its hero wavelength (the same unit as the uniform value).
    ///
    /// Terms: PH-08-001
    pub fn set_environment(&mut self, spectrum: Spectrum) {
        self.environment_spectrum = Some(spectrum);
    }

    /// Uniform environment spectral radiance (the value used when no spectrum is set).
    ///
    /// Terms: PH-08-001
    pub fn environment(&self) -> SpectralRadiance {
        self.environment
    }

    /// Environment spectral radiance at `lambda`: the spectrum set by
    /// [`Self::set_environment`], or the uniform value.
    ///
    /// Terms: PH-08-001
    pub fn environment_at(&self, lambda: Length) -> SpectralRadiance {
        match &self.environment_spectrum {
            Some(spectrum) => SpectralRadiance::new(spectrum.eval(lambda)),
            None => self.environment,
        }
    }

    /// Nearest hit over all primitives, with the hit primitive.
    ///
    /// Terms: PH-08-002
    pub fn intersect(&self, ray: &Ray) -> Option<(Hit, &Primitive)> {
        let mut query = *ray;
        let mut best: Option<(Hit, &Primitive)> = None;
        for primitive in &self.primitives {
            if let Some(hit) = primitive.intersect(&query) {
                query.t_max = hit.t;
                best = Some((hit, primitive));
            }
        }
        best
    }
}
