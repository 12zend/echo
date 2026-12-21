//! `geometry`: rays, analytic shapes, robust ray offsets and direction sampling.
//!
//! 担当分野: §8 光学（光線近似）。用語 PH-08-001（光の伝搬）、PH-08-002（幾何光学）。
//! Positions are in metres (SI). Ray directions are unit vectors.

mod offset;
mod ray;
mod sampling;
mod scene;
mod shape;

pub use offset::offset_ray_origin;
pub use ray::{Hit, Ray};
pub use sampling::{
    CosineSample, SurfaceSample, UNIFORM_SPHERE_PDF, cosine_hemisphere, cosine_hemisphere_pdf,
    sample_sphere_surface, uniform_sphere_direction,
};
pub use scene::Scene;
pub use shape::{Plane, Shape, Sphere, Triangle};
