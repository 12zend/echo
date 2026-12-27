//! `geometry`: rays, analytic shapes, triangle meshes with a BVH, robust ray offsets and
//! direction sampling.
//!
//! 担当分野: §8 光学（光線近似）。用語 PH-08-001（光の伝搬）、PH-08-002（幾何光学）。
//! Positions are in metres (SI). Ray directions are unit vectors.

mod bvh;
mod curved;
mod generate;
mod herd;
mod mesh;
mod offset;
mod ray;
mod sampling;
mod scene;
mod shape;
mod solid;

pub(crate) use bvh::Bvh;
pub use curved::{Annulus, Cylinder, Orientation, Torus};
pub use generate::{CupFace, CupRegion, CupSpec, CupSurfaces, disc, icosphere, revolve};
pub use herd::{Copy as HerdCopy, Herd};
pub(crate) use mesh::RaySetup;
pub use mesh::{Mesh, MeshError, MeshHit, TriangleMesh};
pub use offset::offset_ray_origin;
pub use ray::{Hit, Ray};
pub use sampling::{
    CosineSample, SurfaceSample, UNIFORM_SPHERE_PDF, cosine_hemisphere, cosine_hemisphere_pdf,
    sample_sphere_surface, uniform_sphere_direction,
};
pub use scene::Scene;
pub use shape::{Plane, Shape, Sphere, Triangle};
pub use solid::{ConvexSolid, HalfSpace, SolidError, irregular_cube};
