//! Integrator-side scene: primitives with a spectral surface and self-emission, a uniform
//! environment, and optional half-space clipping of a shape (for open shells).
//!
//! Terms: PH-08-001, PH-08-002, PH-08-007

use std::sync::Arc;

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};

use super::environment::EnvironmentMap;
use super::sun::SunDisk;
use super::surface::SpectralSurface;
use super::texture::{Mask, SpectralMap};
use crate::geometry::{ConvexSolid, Hit, Mesh, Ray, Shape};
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
    #[inline]
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        if self.clip.is_none() && self.excluded.is_empty() && self.masks.is_empty() {
            return self.shape.intersect(ray);
        }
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
/// Rays that miss every primitive see the environment radiance. Linear search (BVH later).
///
/// Terms: PH-08-002, PH-08-001
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    primitives: Vec<Primitive>,
    /// Padded AABB `(lo, hi)` for each finite primitive (`None` for infinite planes).
    bounds: Vec<Option<([f64; 3], [f64; 3])>>,
    environment: SpectralRadiance,
    /// Wavelength-dependent environment radiance, when set (overrides `environment`).
    environment_spectrum: Option<Spectrum>,
    environment_map: Option<EnvironmentMap>,
    sun: Option<SunDisk>,
    ambient: Option<MediumSpec>,
    portals: Vec<Portal>,
}

/// Computes a conservative padded AABB for finite primitive shapes.
fn primitive_bounds(shape: &PrimitiveShape) -> Option<([f64; 3], [f64; 3])> {
    let pad = |mut lo: [f64; 3], mut hi: [f64; 3]| -> ([f64; 3], [f64; 3]) {
        for k in 0..3 {
            let scale = lo[k].abs().max(hi[k].abs()).max(1.0);
            let p = 1e-9 * scale + 1e-12;
            lo[k] -= p;
            hi[k] += p;
        }
        (lo, hi)
    };
    match shape {
        PrimitiveShape::Analytic(Shape::Sphere(s)) => {
            let c = [s.center.x, s.center.y, s.center.z];
            let r = s.radius;
            Some(pad(
                [c[0] - r, c[1] - r, c[2] - r],
                [c[0] + r, c[1] + r, c[2] + r],
            ))
        }
        PrimitiveShape::Analytic(Shape::Plane(_)) => None,
        PrimitiveShape::Analytic(Shape::Triangle(t)) => {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for v in &t.v {
                for (k, c) in [v.x, v.y, v.z].into_iter().enumerate() {
                    lo[k] = lo[k].min(c);
                    hi[k] = hi[k].max(c);
                }
            }
            Some(pad(lo, hi))
        }
        PrimitiveShape::Analytic(Shape::Cylinder(c)) => {
            let top = c.base + c.axis * c.height;
            let lo = [
                c.base.x.min(top.x) - c.radius,
                c.base.y.min(top.y) - c.radius,
                c.base.z.min(top.z) - c.radius,
            ];
            let hi = [
                c.base.x.max(top.x) + c.radius,
                c.base.y.max(top.y) + c.radius,
                c.base.z.max(top.z) + c.radius,
            ];
            Some(pad(lo, hi))
        }
        PrimitiveShape::Analytic(Shape::Annulus(a)) => {
            let c = [a.center.x, a.center.y, a.center.z];
            let r = a.outer_radius;
            Some(pad(
                [c[0] - r, c[1] - r, c[2] - r],
                [c[0] + r, c[1] + r, c[2] + r],
            ))
        }
        PrimitiveShape::Analytic(Shape::Torus(t)) => {
            let c = [t.center.x, t.center.y, t.center.z];
            let r = t.major_radius + t.minor_radius;
            Some(pad(
                [c[0] - r, c[1] - r, c[2] - r],
                [c[0] + r, c[1] + r, c[2] + r],
            ))
        }
        PrimitiveShape::Mesh(mesh) => mesh.bounds().map(|(lo, hi)| pad(lo, hi)),
    }
}

#[inline]
fn ray_hits_aabb(
    origin: [f64; 3],
    dir: [f64; 3],
    inv_dir: [f64; 3],
    lo: [f64; 3],
    hi: [f64; 3],
    mut t0: f64,
    mut t1: f64,
) -> bool {
    for k in 0..3 {
        if dir[k] == 0.0 {
            if origin[k] < lo[k] || origin[k] > hi[k] {
                return false;
            }
            continue;
        }
        let mut a = (lo[k] - origin[k]) * inv_dir[k];
        let mut b = (hi[k] - origin[k]) * inv_dir[k];
        if a > b {
            core::mem::swap(&mut a, &mut b);
        }
        if a > t0 {
            t0 = a;
        }
        if b < t1 {
            t1 = b;
        }
        if t0 > t1 {
            return false;
        }
    }
    true
}

impl Scene {
    /// Empty scene under a uniform environment of spectral radiance `environment`.
    ///
    /// Terms: PH-08-001
    pub fn new(environment: SpectralRadiance) -> Self {
        Self {
            primitives: Vec::new(),
            bounds: Vec::new(),
            environment,
            environment_spectrum: None,
            environment_map: None,
            sun: None,
            ambient: None,
            portals: Vec::new(),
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

    /// Adds a primitive.
    ///
    /// Terms: PH-08-002
    pub fn push(&mut self, primitive: Primitive) {
        self.bounds.push(primitive_bounds(&primitive.shape));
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
        let mut query = *ray;
        let origin = [ray.origin.x, ray.origin.y, ray.origin.z];
        let dir = [ray.dir.x, ray.dir.y, ray.dir.z];
        let inv_dir = [1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]];
        let mut best: Option<(Hit, &Primitive)> = None;
        for (primitive, bound) in self.primitives.iter().zip(&self.bounds) {
            if let Some((lo, hi)) = *bound {
                if !ray_hits_aabb(origin, dir, inv_dir, lo, hi, query.t_min, query.t_max) {
                    continue;
                }
            }
            if let Some(hit) = primitive.intersect(&query) {
                query.t_max = hit.t;
                best = Some((hit, primitive));
            }
        }
        best
    }
}
