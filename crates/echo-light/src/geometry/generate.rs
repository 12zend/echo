//! Procedural mesh generators: icosphere, surfaces of revolution, a drinking-glass cross-section
//! and the water body and surface inside it.
//!
//! Units: all lengths are in metres. Dimensions in the cup tests are test fixtures, not
//! measured values of any particular glass.
//!
//! Faceting: a surface of revolution with `n` segments is a polyhedral approximation. Its
//! volume and area converge to the smooth values with error `O(n^-2)`.
//!
//! Terms: PH-08-002

use std::collections::HashMap;

use echo_core::math::Vec3;

use super::curved::{Annulus, Cylinder, Orientation, Torus};
use super::mesh::{MeshError, TriangleMesh};
use super::shape::Shape;

/// Largest icosphere subdivision level accepted (20 * 4^6 = 81 920 triangles).
const MAX_SUBDIVISIONS: u32 = 6;
/// Chords per quarter arc at a rounded rim corner. The chord polygon deviates from the arc by a
/// relative area `O(n^-2)`; 64 keeps that below about 1e-6 of the glass volume.
const ARC_SEGMENTS: usize = 64;
/// Consecutive profile points closer than this (metres) are merged.
const PROFILE_MERGE_TOLERANCE: f64 = 1e-12;

/// Icosphere of `radius` metres with `subdivisions` levels of edge-midpoint refinement.
///
/// Level 0 is the regular icosahedron (20 faces). Each level splits every face into four and
/// projects new vertices onto the sphere. The result is a closed, outward-wound mesh.
///
/// Terms: PH-08-002
pub fn icosphere(radius: f64, subdivisions: u32) -> Result<TriangleMesh, MeshError> {
    if (radius.is_nan() || radius <= 0.0) || subdivisions > MAX_SUBDIVISIONS {
        return Err(MeshError::InvalidParameter);
    }
    let phi = (1.0 + 5f64.sqrt()) / 2.0;
    let raw = [
        (-1.0, phi, 0.0),
        (1.0, phi, 0.0),
        (-1.0, -phi, 0.0),
        (1.0, -phi, 0.0),
        (0.0, -1.0, phi),
        (0.0, 1.0, phi),
        (0.0, -1.0, -phi),
        (0.0, 1.0, -phi),
        (phi, 0.0, -1.0),
        (phi, 0.0, 1.0),
        (-phi, 0.0, -1.0),
        (-phi, 0.0, 1.0),
    ];
    let mut vertices: Vec<Vec3<f64>> = raw
        .iter()
        .map(|&(x, y, z)| Vec3::new(x, y, z).normalized())
        .collect();
    let mut triangles: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..subdivisions {
        let mut midpoint: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next = Vec::with_capacity(triangles.len() * 4);
        let mut mid = |a: u32, b: u32, vertices: &mut Vec<Vec3<f64>>| -> u32 {
            let key = (a.min(b), a.max(b));
            *midpoint.entry(key).or_insert_with(|| {
                let p = (vertices[a as usize] + vertices[b as usize]).normalized();
                vertices.push(p);
                (vertices.len() - 1) as u32
            })
        };
        for [a, b, c] in triangles {
            let ab = mid(a, b, &mut vertices);
            let bc = mid(b, c, &mut vertices);
            let ca = mid(c, a, &mut vertices);
            next.push([a, ab, ca]);
            next.push([b, bc, ab]);
            next.push([c, ca, bc]);
            next.push([ab, bc, ca]);
        }
        triangles = next;
    }
    let vertices = vertices.into_iter().map(|p| p * radius).collect();
    let mut mesh = TriangleMesh::new(vertices, triangles)?;
    orient_outward(&mut mesh);
    Ok(mesh)
}

/// Surface of revolution of a closed profile loop in the `(r, z)` half-plane.
///
/// `profile` lists `(r, z)` points in metres with `r >= 0`, in order; the loop closes from the
/// last point back to the first. It is swept about the z axis through `segments` equal angles.
/// Profile points on the axis (`r = 0`) become single shared vertices, so the sweep gives no
/// degenerate triangles there. Consecutive duplicate points are merged.
///
/// The triangle winding is chosen so the signed volume is positive, which makes the normals
/// outward for any simple loop regardless of its traversal direction.
///
/// Terms: PH-08-002
pub fn revolve(profile: &[(f64, f64)], segments: usize) -> Result<TriangleMesh, MeshError> {
    if segments < 3 || profile.len() < 3 || profile.iter().any(|&(r, _)| r.is_nan() || r < 0.0) {
        return Err(MeshError::InvalidParameter);
    }
    let profile = merge_duplicates(profile);
    if profile.len() < 3 {
        return Err(MeshError::InvalidParameter);
    }
    let n = profile.len();
    let mut vertices: Vec<Vec3<f64>> = Vec::new();
    // Vertex index per (profile point, segment); axis points use only segment 0's slot.
    let mut index = vec![0u32; n * segments];
    for (i, &(r, z)) in profile.iter().enumerate() {
        if r == 0.0 {
            vertices.push(Vec3::new(0.0, 0.0, z));
            index[i * segments] = (vertices.len() - 1) as u32;
        } else {
            for k in 0..segments {
                let theta = std::f64::consts::TAU * k as f64 / segments as f64;
                vertices.push(Vec3::new(r * theta.cos(), r * theta.sin(), z));
                index[i * segments + k] = (vertices.len() - 1) as u32;
            }
        }
    }
    let slot = |i: usize, k: usize| -> u32 {
        if profile[i].0 == 0.0 {
            index[i * segments]
        } else {
            index[i * segments + k % segments]
        }
    };
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        if profile[i].0 == 0.0 && profile[j].0 == 0.0 {
            continue;
        }
        for k in 0..segments {
            let a = slot(i, k);
            let b = slot(j, k);
            let c = slot(j, k + 1);
            let d = slot(i, k + 1);
            for tri in [[a, b, c], [a, c, d]] {
                if tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2] {
                    triangles.push(tri);
                }
            }
        }
    }
    let mut mesh = TriangleMesh::new(vertices, triangles)?;
    orient_outward(&mut mesh);
    Ok(mesh)
}

/// Dimensions of a drinking glass (open top, solid base) in metres.
///
/// The cross-section is `r` from `0` to `outer_radius` at the base, and the wall spans
/// `inner_radius..outer_radius` up to `height`. The rim is rounded with radius `rim_radius`
/// at both the outer and inner top corners.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CupSpec {
    /// Outer radius at the wall, in metres.
    pub outer_radius: f64,
    /// Inner radius of the cavity, in metres.
    pub inner_radius: f64,
    /// Outer height from the base to the rim, in metres.
    pub height: f64,
    /// Thickness of the solid base, in metres.
    pub bottom_thickness: f64,
    /// Rim rounding radius, in metres. `0` gives sharp corners; at most half the wall thickness.
    pub rim_radius: f64,
    /// Number of angular segments of the sweep (at least 3).
    pub segments: usize,
}

impl CupSpec {
    fn validate(&self) -> Result<(), MeshError> {
        let wall = self.outer_radius - self.inner_radius;
        let ok = self.inner_radius > 0.0
            && wall > 0.0
            && self.height > self.bottom_thickness
            && self.bottom_thickness > 0.0
            && self.rim_radius >= 0.0
            && self.rim_radius <= 0.5 * wall
            && self.segments >= 3;
        if ok {
            Ok(())
        } else {
            Err(MeshError::InvalidParameter)
        }
    }

    /// Cross-section of the glass solid as a closed `(r, z)` loop.
    ///
    /// Terms: PH-08-002
    pub fn glass_profile(&self) -> Result<Vec<(f64, f64)>, MeshError> {
        self.validate()?;
        let (ro, ri, h, t, rho) = (
            self.outer_radius,
            self.inner_radius,
            self.height,
            self.bottom_thickness,
            self.rim_radius,
        );
        let mut p = vec![(0.0, 0.0), (ro, 0.0), (ro, h - rho)];
        // Outer top corner: quarter circle from (ro, h - rho) to (ro - rho, h).
        for q in 0..=ARC_SEGMENTS {
            let phi = std::f64::consts::FRAC_PI_2 * q as f64 / ARC_SEGMENTS as f64;
            p.push((ro - rho + rho * phi.cos(), h - rho + rho * phi.sin()));
        }
        // Inner top corner: quarter circle from (ri + rho, h) to (ri, h - rho).
        for q in 0..=ARC_SEGMENTS {
            let phi = std::f64::consts::FRAC_PI_2
                + std::f64::consts::FRAC_PI_2 * q as f64 / ARC_SEGMENTS as f64;
            p.push((ri + rho + rho * phi.cos(), h - rho + rho * phi.sin()));
        }
        p.push((ri, t));
        p.push((0.0, t));
        Ok(p)
    }

    /// Closed glass mesh (outer wall, rim, inner wall and base).
    ///
    /// Terms: PH-08-002
    pub fn glass_mesh(&self) -> Result<TriangleMesh, MeshError> {
        revolve(&self.glass_profile()?, self.segments)
    }

    /// Closed mesh of the water filling the cavity up to `fill_height` metres above the
    /// outside base. Its top face is the water surface, a disc of radius `inner_radius`.
    ///
    /// Terms: PH-08-002
    pub fn water_mesh(&self, fill_height: f64) -> Result<TriangleMesh, MeshError> {
        self.validate()?;
        if fill_height.is_nan() || fill_height <= self.bottom_thickness || fill_height > self.height
        {
            return Err(MeshError::InvalidParameter);
        }
        let (ri, t) = (self.inner_radius, self.bottom_thickness);
        let profile = [(0.0, t), (ri, t), (ri, fill_height), (0.0, fill_height)];
        revolve(&profile, self.segments)
    }

    /// Exact curved surfaces of the glass, and of the water when `fill_height` is given.
    ///
    /// Unlike [`CupSpec::glass_mesh`], the faces are analytic (cylinders, annuli and torus
    /// segments), so the refraction at the glass is not affected by facets. The glass
    /// profile is the one of [`CupSpec::glass_profile`]. The bottom edge is sharp; use
    /// [`CupSpec::surfaces_rounded`] for a rounded outer bottom edge.
    ///
    /// The glass/water interface is one face per area: the inner wall below the water line is
    /// a single face with glass inside and water outside, and the inner base is one disc. The
    /// water line is at `fill_height` in `(bottom_thickness, height - rim_radius]`, so the
    /// water never meets the rim. Each face's normal points into its `outside` region.
    ///
    /// Terms: PH-08-002
    pub fn surfaces(&self, fill_height: Option<f64>) -> Result<CupSurfaces, MeshError> {
        self.surfaces_rounded(fill_height, 0.0)
    }

    /// As [`CupSpec::surfaces`], with the outer edge between the wall and the base rounded by a
    /// quarter circle of radius `base_round` (a meridian arc of the glass, in the same torus
    /// form as the rim). `base_round = 0` gives exactly the faces of [`CupSpec::surfaces`].
    ///
    /// The arc is centred at `(ro - base_round, base_round)` in the `(r, z)` plane. The outer
    /// wall starts at `z = base_round` and the outer base is the disc of radius
    /// `ro - base_round`. The water and the inner faces are unchanged. `base_round` must not
    /// exceed the bottom thickness or the wall thickness, so the arc stays inside the solid
    /// base and the wall; this keeps the arc away from the cavity and from the water.
    ///
    /// Terms: PH-08-002, PH-08-051
    pub fn surfaces_rounded(
        &self,
        fill_height: Option<f64>,
        base_round: f64,
    ) -> Result<CupSurfaces, MeshError> {
        self.validate()?;
        let (ro, ri, h, t, rho) = (
            self.outer_radius,
            self.inner_radius,
            self.height,
            self.bottom_thickness,
            self.rim_radius,
        );
        let rb = base_round;
        if rb.is_nan() || rb < 0.0 || rb > t.min(ro - ri) {
            return Err(MeshError::InvalidParameter);
        }
        let top_wall = h - rho;
        if let Some(f) = fill_height {
            if f.is_nan() || f <= t || f > top_wall {
                return Err(MeshError::InvalidParameter);
            }
        }
        let z = Vec3::new(0.0, 0.0, 1.0);
        let origin = Vec3::zero();
        let (glass, air) = (CupRegion::Glass, CupRegion::Air);
        let water_line = fill_height.unwrap_or(t);
        let below_region = if fill_height.is_some() {
            CupRegion::Water
        } else {
            CupRegion::Air
        };

        let mut faces = Vec::new();
        let mut push = |shape: Shape, inside: CupRegion, outside: CupRegion| {
            faces.push(CupFace {
                shape,
                inside,
                outside,
            });
        };
        // Outer wall, from the base to the start of the outer rounding.
        push(
            Shape::Cylinder(Cylinder::new(
                Vec3::new(0.0, 0.0, rb),
                z,
                ro,
                top_wall - rb,
                Orientation::Outward,
            )),
            glass,
            air,
        );
        if rb > 0.0 {
            // Outer bottom edge: quarter tube from the outer equator down to the base.
            push(
                Shape::Torus(Torus::new(
                    Vec3::new(0.0, 0.0, rb),
                    z,
                    ro - rb,
                    rb,
                    (-std::f64::consts::FRAC_PI_2, 0.0),
                    Orientation::Outward,
                )),
                glass,
                air,
            );
        }
        if rho > 0.0 {
            // Outer rim: quarter tube from the outer equator up to the top.
            push(
                Shape::Torus(Torus::new(
                    Vec3::new(0.0, 0.0, top_wall),
                    z,
                    ro - rho,
                    rho,
                    (0.0, std::f64::consts::FRAC_PI_2),
                    Orientation::Outward,
                )),
                glass,
                air,
            );
            // Inner rim: quarter tube from the top down to the inner wall.
            push(
                Shape::Torus(Torus::new(
                    Vec3::new(0.0, 0.0, top_wall),
                    z,
                    ri + rho,
                    rho,
                    (std::f64::consts::FRAC_PI_2, std::f64::consts::PI),
                    Orientation::Outward,
                )),
                glass,
                air,
            );
        }
        // Flat top of the rim, present when the wall is wider than twice the rounding.
        if ro - rho > ri + rho {
            push(
                Shape::Annulus(Annulus::new(Vec3::new(0.0, 0.0, h), z, ri + rho, ro - rho)),
                glass,
                air,
            );
        }
        // Inner wall below the water line (glass/water), then above it (glass/air).
        if water_line > t {
            push(
                Shape::Cylinder(Cylinder::new(
                    Vec3::new(0.0, 0.0, t),
                    z,
                    ri,
                    water_line - t,
                    Orientation::Inward,
                )),
                glass,
                below_region,
            );
        }
        if top_wall > water_line {
            push(
                Shape::Cylinder(Cylinder::new(
                    Vec3::new(0.0, 0.0, water_line),
                    z,
                    ri,
                    top_wall - water_line,
                    Orientation::Inward,
                )),
                glass,
                air,
            );
        }
        // Inner base: glass below, water (or air) above.
        push(
            Shape::Annulus(Annulus::new(Vec3::new(0.0, 0.0, t), z, 0.0, ri)),
            glass,
            below_region,
        );
        // Outer base, facing down, up to the start of the rounded edge.
        push(
            Shape::Annulus(Annulus::new(origin, -z, 0.0, ro - rb)),
            glass,
            air,
        );
        if let Some(f) = fill_height {
            // Free water surface: water below, air above.
            push(
                Shape::Annulus(Annulus::new(Vec3::new(0.0, 0.0, f), z, 0.0, ri)),
                CupRegion::Water,
                air,
            );
        }
        Ok(CupSurfaces { faces })
    }
}

/// Material-free name of the region on one side of a cup surface.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CupRegion {
    /// Air, the medium surrounding the cup.
    Air,
    /// The glass wall.
    Glass,
    /// The water filling the cavity.
    Water,
}

/// One analytic surface of a cup with the regions on both of its sides.
///
/// The normal of `shape` points into `outside`, and `inside` is on the other side.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CupFace {
    /// Geometry of the face.
    pub shape: Shape,
    /// Region the face bounds on the side opposite its normal.
    pub inside: CupRegion,
    /// Region on the side the normal points to.
    pub outside: CupRegion,
}

/// All analytic faces of a cup, each labelled with its two regions.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, PartialEq)]
pub struct CupSurfaces {
    /// The faces. Together they bound the glass, and the water when present.
    pub faces: Vec<CupFace>,
}

/// Flat disc at height `z` (metres) of `radius`, normal `+z`, as a triangle fan.
///
/// An open surface: `is_closed` is `false`. Used for a free water surface.
///
/// Terms: PH-08-002
pub fn disc(radius: f64, z: f64, segments: usize) -> Result<TriangleMesh, MeshError> {
    if (radius.is_nan() || radius <= 0.0) || segments < 3 {
        return Err(MeshError::InvalidParameter);
    }
    let mut vertices = vec![Vec3::new(0.0, 0.0, z)];
    for k in 0..segments {
        let theta = std::f64::consts::TAU * k as f64 / segments as f64;
        vertices.push(Vec3::new(radius * theta.cos(), radius * theta.sin(), z));
    }
    let n = segments as u32;
    let triangles = (0..n)
        .map(|k| [0, 1 + k, 1 + (k + 1) % n])
        .collect::<Vec<_>>();
    TriangleMesh::new(vertices, triangles)
}

/// Reverses all windings if the signed volume is negative.
fn orient_outward(mesh: &mut TriangleMesh) {
    if mesh.signed_volume() < 0.0 {
        mesh.flip_winding();
    }
}

fn merge_duplicates(profile: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let close = |a: (f64, f64), b: (f64, f64)| {
        (a.0 - b.0).abs() <= PROFILE_MERGE_TOLERANCE && (a.1 - b.1).abs() <= PROFILE_MERGE_TOLERANCE
    };
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(profile.len());
    for &p in profile {
        if out.last().is_none_or(|&q| !close(p, q)) {
            out.push(p);
        }
    }
    while out.len() > 1 && close(out[0], out[out.len() - 1]) {
        out.pop();
    }
    out
}
