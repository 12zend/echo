//! Integrator-side scene: primitives with a spectral surface and self-emission, a uniform
//! environment, and optional half-space clipping of a shape (for open shells).
//!
//! Terms: PH-08-001, PH-08-002, PH-08-007

use std::sync::{Arc, OnceLock};

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};

use super::environment::EnvironmentMap;
use super::extended::{Bender, Haze, Lights, Shine, Thermal, Volume};
use super::sun::SunDisk;
use super::surface::SpectralSurface;
use super::texture::{Mask, SpectralMap};
use crate::geometry::{Bvh, ConvexSolid, Herd, Hit, Mesh, Ray, RaySetup, Shape};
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
    /// Image that multiplies the reflectance of a Lambertian surface (`None`: 1). Other surfaces
    /// ignore it.
    ///
    /// Terms: PH-08-007
    pub reflectance_map: Option<SpectralMap>,
    /// Image that multiplies `emission` (`None`: 1).
    ///
    /// Terms: PH-08-085
    pub emission_map: Option<SpectralMap>,
    /// Emitted radiance over wavelength, added to `emission`.
    ///
    /// Terms: PH-08-061
    pub emission_spectrum: Option<Spectrum>,
    /// Glow of the hot surface.
    ///
    /// Terms: PH-08-059
    pub thermal: Option<Thermal>,
    /// Light that changes from place to place, added to the rest.
    ///
    /// Terms: PH-08-061
    pub shine: Option<Shine>,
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
            reflectance_map: None,
            emission_map: None,
            emission_spectrum: None,
            thermal: None,
            shine: None,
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

    /// Multiplies the Lambertian reflectance by an image.
    ///
    /// Terms: PH-08-007
    pub fn with_reflectance_map(mut self, map: SpectralMap) -> Self {
        self.reflectance_map = Some(map);
        self
    }

    /// Multiplies the self-emission by an image.
    ///
    /// Terms: PH-08-085
    pub fn with_emission_map(mut self, map: SpectralMap) -> Self {
        self.emission_map = Some(map);
        self
    }

    /// Adds light with a spectrum, in the unit of [`SpectralRadiance`].
    ///
    /// Terms: PH-08-061
    pub fn with_emission_spectrum(mut self, spectrum: Spectrum) -> Self {
        self.emission_spectrum = Some(spectrum);
        self
    }

    /// Makes the surface glow by its temperature.
    ///
    /// Terms: PH-08-059
    pub fn with_thermal(mut self, thermal: Thermal) -> Self {
        self.thermal = Some(thermal);
        self
    }

    /// Adds light given by a formula of the place and the wavelength.
    ///
    /// Terms: PH-08-061
    pub fn with_shine(mut self, shine: Shine) -> Self {
        self.shine = Some(shine);
        self
    }

    /// Whether only the extended tracer can compute the material.
    fn is_extended(&self) -> bool {
        matches!(self.surface, SpectralSurface::Extended(_))
            || self.emission_spectrum.is_some()
            || self.thermal.is_some()
            || self.shine.is_some()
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
    /// Many copies of a few meshes.
    Many(Arc<Herd>),
}

impl PrimitiveShape {
    /// Nearest hit of the shape in `ray`'s interval, with the geometric normal.
    ///
    /// Terms: PH-08-002
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        match self {
            Self::Analytic(shape) => shape.intersect(ray),
            Self::Mesh(mesh) => mesh.intersect(ray).map(|m| m.hit),
            Self::Many(herd) => herd.intersect(ray),
        }
    }
}

impl From<Shape> for PrimitiveShape {
    fn from(shape: Shape) -> Self {
        Self::Analytic(shape)
    }
}

impl From<Herd> for PrimitiveShape {
    fn from(herd: Herd) -> Self {
        Self::Many(Arc::new(herd))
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
    /// Convex solids whose interior removes the hits of this primitive (T-0071): a water surface
    /// does not exist inside the ice that floats in it.
    ///
    /// Terms: PH-08-002
    pub excluded: Vec<ConvexSolid>,
    /// Image that removes parts of a mesh (T-0300).
    ///
    /// Terms: PH-08-002
    pub masks: Vec<Mask>,
}

impl Primitive {
    /// Whether every hit of the shape stops a straight ray.
    fn is_opaque(&self) -> bool {
        self.clip.is_none()
            && self.excluded.is_empty()
            && self.masks.is_empty()
            && match &self.material.surface {
                SpectralSurface::Lambert { .. } | SpectralSurface::Conductor { .. } => true,
                SpectralSurface::Dielectric { .. } => false,
                SpectralSurface::Extended(e) => !e.is_straight(),
            }
    }

    /// Unclipped primitive. `shape` is an analytic [`Shape`] or a [`Mesh`].
    ///
    /// Terms: PH-08-002
    pub fn new(shape: impl Into<PrimitiveShape>, material: Material) -> Self {
        Self {
            shape: shape.into(),
            material,
            clip: None,
            excluded: Vec::new(),
            masks: Vec::new(),
        }
    }

    /// Restricts the primitive to a half-space.
    ///
    /// Terms: PH-08-002
    pub fn clipped(mut self, clip: ClipHalfSpace) -> Self {
        self.clip = Some(clip);
        self
    }

    /// Removes the hits strictly inside `solid` from this primitive (see [`Self::excluded`]).
    ///
    /// Terms: PH-08-002
    pub fn excluding(mut self, solid: ConvexSolid) -> Self {
        self.excluded.push(solid);
        self
    }

    /// Keeps only the part of the mesh that `mask` selects.
    ///
    /// Terms: PH-08-002
    pub fn masked(mut self, mask: Mask) -> Self {
        self.masks.push(mask);
        self
    }

    /// Reflectance factor of the image at a hit reached along `dir`, `None` without an image.
    pub(crate) fn reflectance_factor<const N: usize>(
        &self,
        point: Vec3<f64>,
        dir: Vec3<f64>,
        lambdas: &[Length; N],
    ) -> Option<[f64; N]> {
        let map = self.material.reflectance_map.as_ref()?;
        matches!(self.material.surface, SpectralSurface::Lambert { .. })
            .then(|| map.eval(&self.shape, point, dir, lambdas))
    }

    /// Nearest admissible hit of this primitive in `ray`'s interval.
    ///
    /// Rejected hits (outside the clip half-space, or inside an excluded solid) are skipped by
    /// moving `t_min` just past them.
    ///
    /// Terms: PH-08-002
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        let mut query = *ray;
        loop {
            let (hit, hidden) = match &self.shape {
                PrimitiveShape::Mesh(mesh) if !self.masks.is_empty() => {
                    let m = mesh.intersect(&query)?;
                    let tri = m.triangle as usize;
                    let kept = self.masks.iter().all(|k| k.keeps(mesh, tri, m.hit.point));
                    (m.hit, !kept)
                }
                shape => (shape.intersect(&query)?, false),
            };
            let clipped = self.clip.as_ref().is_some_and(|c| !c.contains(hit.point));
            let excluded = self.excluded.iter().any(|s| s.contains_strictly(hit.point));
            if !clipped && !excluded && !hidden {
                return Some(hit);
            }
            // The next root along the ray is strictly farther than `hit.t`.
            // `hit.t >= 0`, so incrementing the bit pattern moves to the next float.
            query.t_min = f64::from_bits(hit.t.to_bits() + 1);
            if query.t_min > query.t_max {
                return None;
            }
        }
    }
}

/// An opening (window) through which the environment is seen: a parallelogram
/// `origin + a edge_u + b edge_v`, `a, b` in `[0, 1]`, with no surface of its own. Rays that
/// pass through it escape (they miss every primitive), and the path tracer samples its points
/// for next-event estimation of the environment (T-0064, PH-08-001).
///
/// Terms: PH-08-001, PH-08-087
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Portal {
    /// Corner of the parallelogram, in metres.
    pub origin: Vec3<f64>,
    /// First edge vector, in metres.
    pub edge_u: Vec3<f64>,
    /// Second edge vector, in metres.
    pub edge_v: Vec3<f64>,
}

impl Portal {
    /// Parallelogram with corner `origin` and edges `edge_u`, `edge_v`.
    ///
    /// Terms: PH-08-001
    pub fn new(origin: Vec3<f64>, edge_u: Vec3<f64>, edge_v: Vec3<f64>) -> Self {
        Self {
            origin,
            edge_u,
            edge_v,
        }
    }

    /// Area in square metres.
    ///
    /// Terms: PH-08-001
    pub fn area(&self) -> f64 {
        self.edge_u.cross(self.edge_v).norm()
    }

    /// Distance `t > 0` at which the ray `x + t d` (`d` unit) crosses the parallelogram, if it
    /// does. Crossings at the boundary count as inside.
    ///
    /// Terms: PH-08-001
    pub fn crossing(&self, x: Vec3<f64>, d: Vec3<f64>) -> Option<f64> {
        let n = self.edge_u.cross(self.edge_v);
        let denom = d.dot(n);
        if denom == 0.0 {
            return None;
        }
        let t = (self.origin - x).dot(n) / denom;
        if t <= 0.0 {
            return None;
        }
        let q = x + d * t - self.origin;
        let nn = n.dot(n);
        let a = q.cross(self.edge_v).dot(n) / nn;
        let b = self.edge_u.cross(q).dot(n) / nn;
        const EPS: f64 = 1e-12;
        let inside = (-EPS..=1.0 + EPS).contains(&a) && (-EPS..=1.0 + EPS).contains(&b);
        inside.then_some(t)
    }
}

/// Scene for the path tracer: primitives plus a uniform environment.
///
/// Rays that miss every primitive see the environment radiance.
///
/// Terms: PH-08-002, PH-08-001
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    primitives: Vec<Primitive>,
    environment: SpectralRadiance,
    /// Wavelength-dependent environment radiance, when set (overrides `environment`).
    environment_spectrum: Option<Spectrum>,
    environment_map: Option<EnvironmentMap>,
    sun: Option<SunDisk>,
    ambient: Option<MediumSpec>,
    portals: Vec<Portal>,
    volumes: Vec<Volume>,
    benders: Vec<Bender>,
    haze: Option<Haze>,
    /// Whether some surface lets a straight ray through.
    clear: bool,
    /// Set by [`Self::use_extended`] or by the content.
    extended: bool,
    polarizing: bool,
    /// Holds curtains.
    veiled: bool,
    lights: Cache,
    top: TopCache,
}

/// Boxes around the meshes in one tree, so that a ray only asks those it comes near. Made at the first
/// use.
#[derive(Debug, Clone)]
struct Top {
    tree: Bvh,
    /// Primitive of each box.
    boxed: Vec<u32>,
    /// Primitives without a box: planes, balls and the like.
    loose: Vec<u32>,
}

impl Top {
    fn new(primitives: &[Primitive]) -> Self {
        let (mut corners, mut boxed, mut loose) = (Vec::new(), Vec::new(), Vec::new());
        for (i, p) in primitives.iter().enumerate() {
            let bounds = match &p.shape {
                PrimitiveShape::Mesh(m) => m.bounds(),
                PrimitiveShape::Many(h) => h.bounds(),
                PrimitiveShape::Analytic(_) => {
                    loose.push(i as u32);
                    continue;
                }
            };
            // A mesh without triangles is never hit.
            if let Some((lo, hi)) = bounds {
                corners.push([lo, hi, lo]);
                boxed.push(i as u32);
            }
        }
        Self {
            tree: Bvh::single(&corners),
            boxed,
            loose,
        }
    }
}

/// See [`Top`].
#[derive(Debug, Clone, Default)]
struct TopCache(OnceLock<Arc<Top>>);

impl PartialEq for TopCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Table of the lamps, made at the first use.
#[derive(Debug, Clone, Default)]
struct Cache(OnceLock<Arc<Lights>>);

impl PartialEq for Cache {
    /// The table follows from the scene, so it never tells two scenes apart.
    fn eq(&self, _: &Self) -> bool {
        true
    }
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
            environment_map: None,
            sun: None,
            ambient: None,
            portals: Vec::new(),
            volumes: Vec::new(),
            benders: Vec::new(),
            haze: None,
            clear: false,
            extended: false,
            polarizing: false,
            veiled: false,
            lights: Cache::default(),
            top: TopCache::default(),
        }
    }

    fn top(&self) -> &Top {
        self.top
            .0
            .get_or_init(|| Arc::new(Top::new(&self.primitives)))
    }

    /// Adds a cloud, smoke, a flame or another density field.
    ///
    /// Terms: PH-08-026
    pub fn add_volume(&mut self, mut volume: Volume) {
        if let Some(sun) = &self.sun {
            volume.face(sun.direction());
        }
        self.volumes.push(volume);
        self.extended = true;
        self.lights = Cache::default();
    }

    /// The density fields.
    ///
    /// Terms: PH-08-026
    pub fn volumes(&self) -> &[Volume] {
        &self.volumes
    }

    /// Adds a region with curved rays.
    ///
    /// Terms: PH-18-006, PH-08-025
    pub fn add_bender(&mut self, bender: Bender) {
        self.benders.push(bender);
        self.extended = true;
    }

    /// The regions with curved rays.
    pub fn benders(&self) -> &[Bender] {
        &self.benders
    }

    /// Sets the air between things: see [`Haze`].
    ///
    /// Terms: PH-08-023, PH-09-023
    pub fn set_haze(&mut self, haze: Haze) {
        self.haze = Some(haze);
        self.extended = true;
    }

    /// The air between things.
    pub fn haze(&self) -> Option<&Haze> {
        self.haze.as_ref()
    }

    /// Uses the tracer of [`super::extended`] even for ordinary content. It samples lamps directly,
    /// which the ordinary tracer does not.
    ///
    /// Terms: PH-08-085
    pub fn use_extended(&mut self) {
        self.extended = true;
    }

    /// Whether the scene is computed by the tracer of [`super::extended`].
    pub fn is_extended(&self) -> bool {
        self.extended
    }

    /// Whether the unpolarized result depends on the polarization inside the scene (polarizers).
    pub(crate) fn needs_polarization(&self) -> bool {
        self.polarizing
    }

    /// Lamps for next-event estimation.
    pub(crate) fn lights(&self) -> Arc<Lights> {
        self.lights
            .0
            .get_or_init(|| Arc::new(Lights::new(self)))
            .clone()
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
        self.volumes
            .iter_mut()
            .for_each(|v| v.face(sun.direction()));
        self.sun = Some(sun);
    }

    /// The solar disk, if the scene has one.
    ///
    /// Terms: PH-08-087
    pub fn sun(&self) -> Option<&SunDisk> {
        self.sun.as_ref()
    }

    /// Adds an opening through which the environment is seen.
    ///
    /// Terms: PH-08-001
    pub fn add_portal(&mut self, portal: Portal) {
        self.portals.push(portal);
    }

    /// The primitives in insertion order. The manifold search identifies a chain element by its
    /// index in this list (T-0095).
    ///
    /// Terms: PH-08-051
    pub fn primitives(&self) -> &[Primitive] {
        &self.primitives
    }

    /// The openings of the scene.
    ///
    /// Terms: PH-08-001
    pub fn portals(&self) -> &[Portal] {
        &self.portals
    }

    /// Point on the openings, chosen with probability proportional to area (`u_select` in
    /// `[0, 1)`) and uniform on the chosen parallelogram (`a`, `b` in `[0, 1)`). Its area density
    /// is `1 / total_area` for every opening.
    ///
    /// Terms: PH-08-001
    pub fn sample_portal_point(&self, u_select: f64, a: f64, b: f64) -> Option<Vec3<f64>> {
        let total = self.total_portal_area();
        if total <= 0.0 {
            return None;
        }
        let mut target = u_select * total;
        let last = self.portals.len() - 1;
        for (k, portal) in self.portals.iter().enumerate() {
            let area = portal.area();
            // The last opening also takes the rounding remainder.
            if target < area || k == last {
                return Some(portal.origin + portal.edge_u * a + portal.edge_v * b);
            }
            target -= area;
        }
        None
    }

    /// Total area of the openings, in square metres.
    ///
    /// Terms: PH-08-001
    pub fn total_portal_area(&self) -> f64 {
        self.portals.iter().map(Portal::area).sum()
    }

    /// Solid-angle density of the direction `dir` (unit) from `x` under the opening sampling:
    /// the sum over the openings that the ray crosses of `t² / (A_total |cos|)`, where `t` is the
    /// distance to the crossing and `cos` the angle with the opening's normal. Zero when no
    /// opening is crossed.
    ///
    /// Terms: PH-08-001
    pub fn portal_solid_angle_pdf(&self, x: Vec3<f64>, dir: Vec3<f64>) -> f64 {
        let total = self.total_portal_area();
        if total <= 0.0 {
            return 0.0;
        }
        self.portals
            .iter()
            .filter_map(|portal| {
                let t = portal.crossing(x, dir)?;
                let cos = (portal.edge_u.cross(portal.edge_v).normalized().dot(dir)).abs();
                (cos > 0.0).then(|| t * t / (total * cos))
            })
            .sum()
    }

    /// Whether curtains hang in the scene.
    pub(crate) fn is_veiled(&self) -> bool {
        self.veiled
    }

    /// Whether a part of an opening lies above the plane through `x` with the normal `n`.
    pub(crate) fn portal_above(&self, x: Vec3<f64>, n: Vec3<f64>) -> bool {
        self.portals.iter().any(|p| {
            let near = p.origin - x;
            [
                near,
                near + p.edge_u,
                near + p.edge_v,
                near + p.edge_u + p.edge_v,
            ]
            .iter()
            .any(|c| c.dot(n) > 1e-6)
        })
    }

    /// Adds a primitive.
    ///
    /// Terms: PH-08-002
    pub fn push(&mut self, primitive: Primitive) {
        self.extended |= primitive.material.is_extended();
        self.veiled |= matches!(
            &primitive.material.surface,
            SpectralSurface::Extended(e) if e.is_veil()
        );
        self.polarizing |= matches!(
            &primitive.material.surface,
            SpectralSurface::Extended(e) if e.is_polarizing()
        );
        self.clear |= !primitive.is_opaque();
        self.lights = Cache::default();
        self.top = TopCache::default();
        self.primitives.push(primitive);
    }

    /// Replaces the uniform environment by a spectral one: the radiance seen by a ray that
    /// escapes is `spectrum(λ)` at its hero wavelength (the same unit as the uniform value).
    ///
    /// Terms: PH-08-001
    pub fn set_environment(&mut self, spectrum: Spectrum) {
        self.environment_spectrum = Some(spectrum);
    }

    /// Replaces the environment by a table that depends on the direction and the wavelength
    /// (T-0080). It overrides the uniform and the spectral environment.
    ///
    /// Terms: PH-08-024, PH-08-106
    pub fn set_environment_map(&mut self, map: EnvironmentMap) {
        self.environment_map = Some(map);
    }

    /// The direction-dependent environment, if one is set.
    ///
    /// Terms: PH-08-024
    pub fn environment_map(&self) -> Option<&EnvironmentMap> {
        self.environment_map.as_ref()
    }

    /// Environment spectral radiance seen in direction `dir` (unit, from the scene towards the
    /// sky) at wavelength `lambda`: the environment map when one is set, otherwise
    /// [`Self::environment_at`].
    ///
    /// Terms: PH-08-024, PH-08-001
    pub fn environment_radiance_at(&self, lambda: Length, dir: Vec3<f64>) -> SpectralRadiance {
        match &self.environment_map {
            Some(map) => map.radiance(lambda, dir),
            None => self.environment_at(lambda),
        }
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
        let (hit, i) = self.intersect_indexed(ray)?;
        Some((hit, &self.primitives[i]))
    }

    /// Whether an opaque surface is in the way of a ray. Stops at the first one.
    ///
    /// Terms: PH-08-087
    pub(crate) fn is_blocked(&self, ray: &Ray) -> bool {
        let blocks = |i: u32| {
            let p = &self.primitives[i as usize];
            p.is_opaque()
                && match &p.shape {
                    PrimitiveShape::Mesh(m) => m.blocks(ray),
                    PrimitiveShape::Many(h) => h.blocks(ray),
                    PrimitiveShape::Analytic(s) => s.intersect(ray).is_some(),
                }
        };
        let top = self.top();
        if top.loose.iter().any(|&i| blocks(i)) {
            return true;
        }
        let mut met = false;
        top.tree.visit(&RaySetup::new(ray), ray.t_max, |k, _| {
            met = met || blocks(top.boxed[top.tree.order()[k] as usize]);
            // No box is left on an empty interval.
            met.then_some(f64::NEG_INFINITY)
        });
        met
    }

    /// Whether there are surfaces that are not [`Primitive::is_opaque`].
    pub(crate) fn has_clear(&self) -> bool {
        self.clear
    }

    /// As [`Self::intersect`], with the index of the primitive.
    pub(crate) fn intersect_indexed(&self, ray: &Ray) -> Option<(Hit, usize)> {
        let mut query = *ray;
        let mut best: Option<(Hit, usize)> = None;
        // Of equal hits the last primitive counts, in whatever order they are met.
        let mut offer = |i: u32, query: &mut Ray| {
            let i = i as usize;
            let hit = self.primitives[i].intersect(query)?;
            if best.is_some_and(|(b, j)| hit.t == b.t && i < j) {
                return None;
            }
            query.t_max = hit.t;
            best = Some((hit, i));
            Some(hit.t)
        };
        let top = self.top();
        for &i in &top.loose {
            offer(i, &mut query);
        }
        let limit = query.t_max;
        top.tree.visit(&RaySetup::new(ray), limit, |k, _| {
            offer(top.boxed[top.tree.order()[k] as usize], &mut query)
        });
        best
    }
}
