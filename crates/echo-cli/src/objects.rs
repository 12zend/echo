//! Cup, water and ice of the scene (T-0063). The cup's analytic faces come from
//! [`echo_light::geometry::CupSpec::surfaces`], which works in its own frame with `z` up. The scene
//! is `y` up, so every cup-frame quantity passes through [`CupFrame`], the only place where the two
//! frames meet.
//!
//! Frame map. A cup-frame point `(x, y, z)` is the world point `base + (x, z, -y)`. The matrix
//! `(x, y, z) ↦ (x, z, -y)` is a proper rotation (determinant +1): it keeps the orientation of the
//! meshes and the sides of the faces, so no normal has to be flipped. A reflection would not.
//!
//! Interfaces. The water-glass wall is one face per area with glass inside and water outside, and
//! the free surface is a disc of water below and air above (see `CupSpec::surfaces`). Each face
//! gets the medium of the region on each side as its `interior` (the side opposite the normal) and
//! `exterior` (the side the normal points to), so the water absorption applies at every boundary
//! that faces water: the glass wall, the glass base, the free surface and the ice below the surface.
//! Glass and air carry no absorption here.
//!
//! The ice is cut at the free surface: the part below is in water, the part above in air. The
//! water surface is excluded inside every ice cube, so the surface is the one of the water.
//!
//! Terms: PH-08-002, PH-08-010, PH-08-051, PH-03-030

use echo_core::math::Vec3;
use echo_light::geometry::{
    Annulus, ConvexSolid, CupRegion, CupSpec, Cylinder, HalfSpace, Mesh, Shape, Torus,
    irregular_cube,
};
use echo_light::integrator::{ClipHalfSpace, Material, Primitive, Scene, SpectralSurface};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;

use crate::config::{CupSection, IceSection};
use crate::{CliError, err};

/// Number of angular segments used by the revolved reference meshes of the cup. The analytic
/// faces do not depend on it; it is fixed so that the cup's spec is complete.
const CUP_SEGMENTS: usize = 96;

/// Map from the cup frame (`z` up, base on the axis) to the scene (`y` up).
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CupFrame {
    base: Vec3<f64>,
}

impl CupFrame {
    /// Frame whose origin is the centre of the outer base, at world point `base`.
    ///
    /// Terms: PH-08-002
    pub fn new(base: [f64; 3]) -> Self {
        Self {
            base: Vec3::new(base[0], base[1], base[2]),
        }
    }

    /// World point of a cup-frame point.
    ///
    /// Terms: PH-08-002
    pub fn point(&self, p: Vec3<f64>) -> Vec3<f64> {
        self.base + self.direction(p)
    }

    /// World direction (or normal) of a cup-frame vector. Translation does not apply to it.
    ///
    /// Terms: PH-08-002
    pub fn direction(&self, d: Vec3<f64>) -> Vec3<f64> {
        Vec3::new(d.x, d.z, -d.y)
    }

    /// The shape moved to the world frame. Only the analytic shapes of the cup are mapped; the
    /// others are not produced by [`CupSpec::surfaces`].
    ///
    /// Terms: PH-08-002
    pub fn shape(&self, shape: &Shape) -> Result<Shape, CliError> {
        Ok(match shape {
            Shape::Cylinder(c) => Shape::Cylinder(Cylinder {
                base: self.point(c.base),
                axis: self.direction(c.axis),
                ..*c
            }),
            Shape::Torus(t) => Shape::Torus(Torus {
                center: self.point(t.center),
                axis: self.direction(t.axis),
                ..*t
            }),
            Shape::Annulus(a) => Shape::Annulus(Annulus {
                center: self.point(a.center),
                normal: self.direction(a.normal),
                ..*a
            }),
            other => {
                return Err(CliError(format!(
                    "cup frame map: unexpected shape {other:?}"
                )));
            }
        })
    }

    /// The convex solid moved to the world frame. A half-space `n · x ≤ o` becomes
    /// `(R n) · x' ≤ o + (R n) · base`, with `x' = base + R x`.
    ///
    /// Terms: PH-08-002, PH-08-051
    pub fn solid(&self, solid: &ConvexSolid) -> Result<ConvexSolid, CliError> {
        let half_spaces: Vec<HalfSpace> = solid
            .half_spaces()
            .iter()
            .map(|h| {
                let n = self.direction(h.normal);
                HalfSpace::new(n, h.offset + n.dot(self.base))
            })
            .collect();
        ConvexSolid::from_half_spaces(&half_spaces).map_err(err)
    }
}

/// The cup's spec from its scene section.
///
/// Terms: PH-08-002
pub fn cup_spec(c: &CupSection) -> CupSpec {
    CupSpec {
        outer_radius: c.outer_radius_m,
        inner_radius: c.inner_radius_m,
        height: c.height_m,
        bottom_thickness: c.bottom_thickness_m,
        rim_radius: c.rim_radius_m,
        segments: CUP_SEGMENTS,
    }
}

/// Optical data of one cup: the wall glass, and the water and ice when present.
pub struct CupOptics {
    /// Glass of the wall (and of the base).
    pub glass: Glass,
    /// Water: refractive index (IAPWS R9-97 at the scene's temperature and density).
    pub water: Option<Glass>,
    /// Water absorption (Segelstein 1981), `sigma_a` in m⁻¹, no scattering.
    pub water_medium: Option<MediumSpec>,
    /// Ice: refractive index (Warren & Brandt 2008).
    pub ice: Option<Glass>,
    /// Ice absorption (Warren & Brandt 2008), `sigma_a` in m⁻¹, no scattering.
    pub ice_medium: Option<MediumSpec>,
}

/// The ice cube of `section` in the cup frame, floating at the free surface `fill` of its water.
/// Its height is the Archimedes height for the density ratio (see
/// [`ConvexSolid::height_for_submerged_fraction`]); the attitude is the cube's own. The shape is a
/// test dimension, not a physical ice cube.
///
/// Terms: PH-03-030, PH-08-051
pub fn floating_ice_cup_frame(
    section: &IceSection,
    fill: f64,
    water_density: f64,
) -> Result<ConvexSolid, CliError> {
    let cube = irregular_cube(
        section.side_m,
        section.seed,
        section.jitter,
        section.chamfer,
    )
    .map_err(err)?;
    let fraction = section.density_kg_m3 / water_density;
    let h = cube.height_for_submerged_fraction(fraction).map_err(err)?;
    let (x, y) = (section.position_m[0], section.position_m[1]);
    cube.translated(Vec3::new(x, y, fill - h)).map_err(err)
}

/// Region → medium (the absorption on that side). Glass and air have none.
fn medium_of(region: CupRegion, optics: &CupOptics) -> Option<MediumSpec> {
    match region {
        CupRegion::Water => optics.water_medium.clone(),
        CupRegion::Glass | CupRegion::Air => None,
    }
}

/// Region → index of refraction on that side. `None` is air.
fn index_of(region: CupRegion, optics: &CupOptics) -> Result<Option<Glass>, CliError> {
    Ok(match region {
        CupRegion::Air => None,
        CupRegion::Glass => Some(optics.glass.clone()),
        CupRegion::Water => Some(
            optics
                .water
                .clone()
                .ok_or_else(|| CliError("cup face touches water but the cup has none".into()))?,
        ),
    })
}

/// The ice of a cup in the world frame, the same cubes for the cup faces (their exclusions) and
/// for the ice primitives.
///
/// Terms: PH-08-051
pub struct WorldIce {
    /// Convex solid in world metres.
    pub solid: ConvexSolid,
    /// Its part below the free surface: water outside.
    pub below: ClipHalfSpace,
    /// Its part above the free surface: air outside.
    pub above: ClipHalfSpace,
}

/// Adds the faces of one cup with a sharp outer base edge, filled to `fill` (or empty), to
/// `scene`. See [`add_cup_rounded`].
///
/// Terms: PH-08-002, PH-08-051
pub fn add_cup(
    scene: &mut Scene,
    frame: &CupFrame,
    spec: &CupSpec,
    fill: Option<f64>,
    optics: &CupOptics,
    ice: &[WorldIce],
) -> Result<(), CliError> {
    add_cup_rounded(scene, frame, spec, 0.0, fill, optics, ice)
}

/// Adds the faces of one cup, filled to `fill` (or empty), to `scene`, with the outer edge
/// between the wall and the base rounded by `base_round` (`0` for a sharp edge). The water
/// surface and the glass faces are excluded inside each ice cube, so no interface exists where
/// the ice is.
///
/// Terms: PH-08-002, PH-08-051
pub fn add_cup_rounded(
    scene: &mut Scene,
    frame: &CupFrame,
    spec: &CupSpec,
    base_round: f64,
    fill: Option<f64>,
    optics: &CupOptics,
    ice: &[WorldIce],
) -> Result<(), CliError> {
    let surfaces = spec
        .surfaces_rounded(fill, base_round)
        .map_err(|e| CliError(format!("cup geometry: {e:?}")))?;
    for face in surfaces.faces {
        let shape = frame.shape(&face.shape)?;
        let surface = SpectralSurface::dielectric_between(
            index_of(face.inside, optics)?
                .ok_or_else(|| CliError("cup face with air inside".into()))?,
            index_of(face.outside, optics)?,
            0.0,
        )
        .map_err(err)?;
        let mut material = Material::surface(surface);
        if let Some(m) = medium_of(face.inside, optics) {
            material = material.with_interior(m);
        }
        if let Some(m) = medium_of(face.outside, optics) {
            material = material.with_exterior(m);
        }
        let mut primitive = Primitive::new(shape, material);
        for w in ice {
            primitive = primitive.excluding(w.solid.clone());
        }
        scene.push(primitive);
    }
    for w in ice {
        let mesh = Mesh::new(w.solid.mesh());
        let ice_glass = optics
            .ice
            .clone()
            .ok_or_else(|| CliError("ice without ice optics".into()))?;
        let ice_medium = optics.ice_medium.clone();
        let water = optics
            .water
            .clone()
            .ok_or_else(|| CliError("ice needs water".into()))?;
        // Below the free surface: ice inside, water outside.
        let mut below = Material::surface(
            SpectralSurface::dielectric_between(ice_glass.clone(), Some(water), 0.0)
                .map_err(err)?,
        );
        if let Some(m) = &ice_medium {
            below = below.with_interior(m.clone());
        }
        if let Some(m) = &optics.water_medium {
            below = below.with_exterior(m.clone());
        }
        scene.push(Primitive::new(mesh.clone(), below).clipped(w.below));
        // Above it: ice inside, air outside.
        let mut above = Material::surface(
            SpectralSurface::dielectric_between(ice_glass, None, 0.0).map_err(err)?,
        );
        if let Some(m) = ice_medium {
            above = above.with_interior(m);
        }
        scene.push(Primitive::new(mesh, above).clipped(w.above));
    }
    Ok(())
}

/// Builds the world-frame ice of a cup: each cube floats at the free surface `fill`.
///
/// Terms: PH-08-051, PH-03-030
pub fn world_ice(
    frame: &CupFrame,
    sections: &[IceSection],
    fill: f64,
    water_density: f64,
    inner_radius: f64,
) -> Result<Vec<WorldIce>, CliError> {
    let mut out = Vec::new();
    for s in sections {
        let local = floating_ice_cup_frame(s, fill, water_density)?;
        // The ice must stay off the wall: its vertices inside the cavity with a margin.
        for p in local.vertices() {
            let radial = (p.x * p.x + p.y * p.y).sqrt();
            if radial >= inner_radius {
                return Err(CliError(format!(
                    "ice at {:?} touches the wall (radial {radial} m, inner radius {inner_radius} m)",
                    s.position_m
                )));
            }
        }
        let solid = frame.solid(&local)?;
        let below = frame.point(Vec3::new(0.0, 0.0, fill));
        out.push(WorldIce {
            solid,
            below: ClipHalfSpace::new(below, frame.direction(Vec3::new(0.0, 0.0, -1.0))),
            above: ClipHalfSpace::new(below, frame.direction(Vec3::new(0.0, 0.0, 1.0))),
        });
    }
    // The cubes must not overlap.
    for (i, a) in out.iter().enumerate() {
        for (j, b) in out.iter().enumerate() {
            if i != j
                && a.solid
                    .vertices()
                    .iter()
                    .any(|p| b.solid.contains_strictly(*p))
            {
                return Err(CliError(format!("ice cubes {i} and {j} overlap")));
            }
        }
    }
    Ok(out)
}

/// Points that bound the cup and its ice in the world frame: the eight corners of the cup's
/// bounding box, and every vertex of the ice. The cup is inside its box, the ice is a convex hull.
///
/// Terms: PH-08-051
pub fn bounding_points(
    frame: &CupFrame,
    outer_radius: f64,
    height: f64,
    ice: &[WorldIce],
) -> Vec<Vec3<f64>> {
    let r = outer_radius;
    let mut points = Vec::new();
    for x in [-r, r] {
        for y in [-r, r] {
            for z in [0.0, height] {
                points.push(frame.point(Vec3::new(x, y, z)));
            }
        }
    }
    for w in ice {
        points.extend_from_slice(w.solid.vertices());
    }
    points
}
