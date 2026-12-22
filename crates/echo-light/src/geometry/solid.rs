//! Convex polyhedra given by half-spaces (T-0071): the closed triangle mesh, the exact volume, the
//! height at which a floating body submerges a given volume fraction, and a seeded irregular cube.
//!
//! A half-space `n · x <= d` (unit outward `n`) defines the solid as the intersection of all of
//! them. Vertices are the feasible triple intersections of the planes; each facet is the set of
//! vertices on its plane, ordered counter-clockwise seen from outside. The volume is the sum of
//! `d · area / 3` over the facets (the divergence theorem, valid for any origin).
//!
//! Geometry is in metres. The "up" direction for floating is `+z`.
//!
//! Terms: PH-08-002, PH-03-030

use echo_core::math::Vec3;
use echo_core::rng::Rng;

use super::mesh::TriangleMesh;

/// Stream of the random numbers of [`irregular_cube`], distinct from the light tracer streams.
const STREAM_SOLID: u32 = 9;

/// Half-space `normal · x <= offset` with a unit outward `normal`.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalfSpace {
    /// Unit outward normal (dimensionless).
    pub normal: Vec3<f64>,
    /// Signed distance of the boundary plane from the origin, in metres.
    pub offset: f64,
}

impl HalfSpace {
    /// Half-space `normal · x <= offset`; `normal` is normalized.
    ///
    /// Terms: PH-08-002
    pub fn new(normal: Vec3<f64>, offset: f64) -> Self {
        Self {
            normal: normal.normalized(),
            offset,
        }
    }
}

/// Errors of [`ConvexSolid`].
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolidError {
    /// The half-spaces have no common point.
    Empty,
    /// The solid is unbounded, or a facet has fewer than three vertices (the mesh is not closed).
    NotClosed,
    /// A generator parameter is out of range.
    BadParameter,
}

impl std::fmt::Display for SolidError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "the half-spaces have no common point"),
            Self::NotClosed => write!(f, "the solid is unbounded or a facet is degenerate"),
            Self::BadParameter => write!(f, "generator parameter out of range"),
        }
    }
}

impl std::error::Error for SolidError {}

/// A bounded convex polyhedron, stored by its non-redundant facets and its vertices.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, PartialEq)]
pub struct ConvexSolid {
    /// Every half-space that bounds the solid as given (redundant ones included).
    half_spaces: Vec<HalfSpace>,
    /// Corners of the solid, in metres.
    vertices: Vec<Vec3<f64>>,
    /// Facets: index into `half_spaces` and the vertex loop, counter-clockwise seen from outside.
    facets: Vec<(usize, Vec<usize>)>,
}

impl ConvexSolid {
    /// Solid bounded by `half_spaces`. Redundant half-spaces (touching at most an edge or a
    /// vertex) are accepted and dropped from the facets.
    ///
    /// Terms: PH-08-002
    pub fn from_half_spaces(half_spaces: &[HalfSpace]) -> Result<Self, SolidError> {
        let hs: Vec<HalfSpace> = half_spaces
            .iter()
            .map(|h| HalfSpace::new(h.normal, h.offset))
            .collect();
        let scale = hs.iter().fold(1e-3_f64, |m, h| m.max(h.offset.abs()));
        let tol = 1e-11 * scale;

        // Feasible triple intersections.
        let mut vertices: Vec<Vec3<f64>> = Vec::new();
        for i in 0..hs.len() {
            for j in i + 1..hs.len() {
                for k in j + 1..hs.len() {
                    let (a, b, c) = (hs[i], hs[j], hs[k]);
                    let (bc, ca, ab) = (
                        b.normal.cross(c.normal),
                        c.normal.cross(a.normal),
                        a.normal.cross(b.normal),
                    );
                    let det = a.normal.dot(bc);
                    if det.abs() < 1e-12 {
                        continue;
                    }
                    let x = (bc * a.offset + ca * b.offset + ab * c.offset) * (1.0 / det);
                    if hs.iter().all(|h| h.normal.dot(x) <= h.offset + tol) {
                        let known = vertices
                            .iter()
                            .any(|p| (*p - x).norm() <= 1e3 * tol.max(1e-12));
                        if !known {
                            vertices.push(x);
                        }
                    }
                }
            }
        }
        if vertices.is_empty() {
            return Err(SolidError::Empty);
        }

        // Facets: the vertices on each plane, sorted counter-clockwise around its centroid.
        let mut facets = Vec::new();
        for (m, h) in hs.iter().enumerate() {
            let on: Vec<usize> = (0..vertices.len())
                .filter(|&q| (h.normal.dot(vertices[q]) - h.offset).abs() <= 1e3 * tol.max(1e-12))
                .collect();
            if on.len() < 3 {
                continue;
            }
            let centre = on
                .iter()
                .fold(Vec3::new(0.0, 0.0, 0.0), |acc, &q| acc + vertices[q])
                * (1.0 / on.len() as f64);
            let seed = if h.normal.x.abs() < 0.9 {
                Vec3::new(1.0, 0.0, 0.0)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            let u = (seed - h.normal * seed.dot(h.normal)).normalized();
            let v = h.normal.cross(u);
            let mut ordered = on.clone();
            ordered.sort_by(|&p, &q| {
                let ap = (vertices[p] - centre)
                    .dot(v)
                    .atan2((vertices[p] - centre).dot(u));
                let aq = (vertices[q] - centre)
                    .dot(v)
                    .atan2((vertices[q] - centre).dot(u));
                ap.total_cmp(&aq)
            });
            facets.push((m, ordered));
        }

        let solid = Self {
            half_spaces: hs,
            vertices,
            facets,
        };
        // A bounded solid has a closed mesh: every edge is shared by exactly two facets.
        if solid.facets.is_empty() || !solid.mesh().is_closed() {
            return Err(SolidError::NotClosed);
        }
        Ok(solid)
    }

    /// The half-spaces the solid was built from.
    ///
    /// Terms: PH-08-002
    pub fn half_spaces(&self) -> &[HalfSpace] {
        &self.half_spaces
    }

    /// Corners of the solid, in metres.
    ///
    /// Terms: PH-08-002
    pub fn vertices(&self) -> &[Vec3<f64>] {
        &self.vertices
    }

    /// Closed triangle mesh with outward winding (fan triangulation of each facet).
    ///
    /// Terms: PH-08-002
    pub fn mesh(&self) -> TriangleMesh {
        let mut triangles = Vec::new();
        for (_, loop_) in &self.facets {
            for k in 1..loop_.len() - 1 {
                triangles.push([loop_[0] as u32, loop_[k] as u32, loop_[k + 1] as u32]);
            }
        }
        TriangleMesh::new(self.vertices.clone(), triangles)
            .expect("indices of a convex solid are in range")
    }

    /// Volume in m³, `Σ d · area / 3` over the facets.
    ///
    /// Terms: PH-08-002
    pub fn volume(&self) -> f64 {
        self.facets
            .iter()
            .map(|(m, loop_)| {
                let h = self.half_spaces[*m];
                let p = &self.vertices;
                let area: f64 = (1..loop_.len() - 1)
                    .map(|k| {
                        let a = p[loop_[0]];
                        0.5 * (p[loop_[k]] - a).cross(p[loop_[k + 1]] - a).norm()
                    })
                    .sum();
                h.offset * area / 3.0
            })
            .sum()
    }

    /// `true` when `x` lies strictly inside every half-space.
    ///
    /// Terms: PH-08-002
    pub fn contains_strictly(&self, x: Vec3<f64>) -> bool {
        self.half_spaces.iter().all(|h| h.normal.dot(x) < h.offset)
    }

    /// The solid moved by `shift` (metres).
    ///
    /// Terms: PH-08-002
    pub fn translated(&self, shift: Vec3<f64>) -> Result<Self, SolidError> {
        let hs: Vec<HalfSpace> = self
            .half_spaces
            .iter()
            .map(|h| HalfSpace::new(h.normal, h.offset + h.normal.dot(shift)))
            .collect();
        Self::from_half_spaces(&hs)
    }

    /// Volume of the part of the solid below the plane `z = height`.
    ///
    /// Terms: PH-08-002
    pub fn volume_below(&self, height: f64) -> Result<f64, SolidError> {
        // At or beyond the extreme vertices the cut is empty or the whole solid (and a plane
        // coinciding with a facet would make the cut degenerate).
        let z_min = self
            .vertices
            .iter()
            .map(|p| p.z)
            .fold(f64::INFINITY, f64::min);
        let z_max = self
            .vertices
            .iter()
            .map(|p| p.z)
            .fold(f64::NEG_INFINITY, f64::max);
        if height <= z_min {
            return Ok(0.0);
        }
        if height >= z_max {
            return Ok(self.volume());
        }
        let mut hs = self.half_spaces.clone();
        hs.push(HalfSpace::new(Vec3::new(0.0, 0.0, 1.0), height));
        match Self::from_half_spaces(&hs) {
            Ok(cut) => Ok(cut.volume()),
            Err(SolidError::Empty) => Ok(0.0),
            Err(e) => Err(e),
        }
    }

    /// Height `z` of the horizontal plane that leaves the fraction `fraction` of the volume
    /// below it. For a body floating in a fluid, `fraction = ρ_body / ρ_fluid` (Archimedes), and
    /// the body is then in equilibrium at this height. The attitude is given: stability of the
    /// attitude is not decided here.
    ///
    /// Terms: PH-03-030
    pub fn height_for_submerged_fraction(&self, fraction: f64) -> Result<f64, SolidError> {
        if !(0.0..1.0).contains(&fraction) || fraction == 0.0 {
            return Err(SolidError::BadParameter);
        }
        let volume = self.volume();
        let z_min = self
            .vertices
            .iter()
            .map(|p| p.z)
            .fold(f64::INFINITY, f64::min);
        let z_max = self
            .vertices
            .iter()
            .map(|p| p.z)
            .fold(f64::NEG_INFINITY, f64::max);
        let target = fraction * volume;
        // V(z) is continuous and nondecreasing from 0 to the full volume: bisection.
        let (mut lo, mut hi) = (z_min, z_max);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if self.volume_below(mid)? < target {
                lo = mid;
            } else {
                hi = mid;
            }
            if hi - lo <= f64::EPSILON * hi.abs().max(lo.abs()) {
                break;
            }
        }
        Ok(0.5 * (lo + hi))
    }
}

/// Seeded irregular cube: six facets close to the faces of a cube of side `side`, with random
/// tilts and offsets of relative size `jitter`, and the eight corners cut by planes at relative
/// depth `chamfer` (`0 < chamfer < 1`). The result depends only on `seed`.
///
/// The dimensions are for tests and are not a physical object.
///
/// Terms: PH-08-002
pub fn irregular_cube(
    side: f64,
    seed: u64,
    jitter: f64,
    chamfer: f64,
) -> Result<ConvexSolid, SolidError> {
    if !(side > 0.0 && (0.0..0.5).contains(&jitter) && chamfer > 0.0 && chamfer < 1.0) {
        return Err(SolidError::BadParameter);
    }
    let rng = Rng::new(seed, STREAM_SOLID);
    let u = |k: u32| 2.0 * rng.uniform_f64(0, 0, k) - 1.0;
    let half = 0.5 * side;
    let mut hs = Vec::new();
    let axes = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    let mut k = 0;
    for axis in axes {
        for sign in [1.0, -1.0] {
            let tilt = Vec3::new(u(k), u(k + 1), u(k + 2)) * (0.2 * jitter);
            let normal = axis * sign + tilt;
            let offset = half * (1.0 + jitter * u(k + 3));
            hs.push(HalfSpace::new(normal, offset));
            k += 4;
        }
    }
    let corner_offset = half * 3.0_f64.sqrt();
    for sx in [1.0, -1.0] {
        for sy in [1.0, -1.0] {
            for sz in [1.0, -1.0] {
                let diagonal = Vec3::new(sx, sy, sz) * (1.0 / 3.0_f64.sqrt());
                let normal = diagonal + Vec3::new(u(k), u(k + 1), u(k + 2)) * (0.05 * jitter);
                let depth = chamfer * (1.0 + 0.5 * u(k + 3).abs());
                hs.push(HalfSpace::new(
                    normal,
                    corner_offset * (1.0 - depth.min(0.9)),
                ));
                k += 4;
            }
        }
    }
    ConvexSolid::from_half_spaces(&hs)
}
