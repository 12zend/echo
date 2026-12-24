//! Images on meshes (T-0300): a spectral factor on the reflectance of a Lambertian surface or on
//! the emission, and a mask that removes parts of a surface.
//!
//! A reflectance of the Lambertian lobe is a factor of every contribution of the vertex, so the
//! integrators multiply the throughput by the image's value once, at the hit. Primitives without
//! an image take the same code path as before, with the same numbers.
//!
//! The image stores three linear components `c_k`. Their meaning is given by the spectra `B_k`:
//! the value is `Σ_k c_k B_k(λ)`. The caller chooses `B_k` (for example a basis of reflectances of the
//! RGB primaries) and is responsible for a sum in `[0, 1]` when it scales a reflectance.
//!
//! Terms: PH-08-007, PH-08-085

use std::sync::Arc;

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::Length;

use super::scene::PrimitiveShape;
use crate::geometry::{Mesh, Ray};

/// Addressing outside `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Wrap {
    /// Tile.
    #[default]
    Repeat,
    /// Tile, mirrored every other time.
    Mirror,
    /// Extend the edge.
    Clamp,
}

/// Linear four-component image, row-major from the top. `v = 0` is the top edge.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    width: usize,
    height: usize,
    texels: Vec<[f32; 4]>,
}

impl Image {
    /// Image of `width × height` texels; `None` when the count does not fit or is zero.
    ///
    /// Terms: PH-08-007
    pub fn new(width: usize, height: usize, texels: Vec<[f32; 4]>) -> Option<Self> {
        (width > 0 && height > 0 && texels.len() == width * height).then_some(Self {
            width,
            height,
            texels,
        })
    }
}

/// An image placed on the triangles of a mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    /// Image.
    pub image: Arc<Image>,
    /// Coordinates at the corners of each triangle, in the order of the mesh.
    pub uvs: Arc<Vec<[[f32; 2]; 3]>>,
    /// Rows of the affine map applied to the coordinates.
    pub transform: [[f64; 3]; 2],
    /// Addressing in `u` and `v`.
    pub wrap: [Wrap; 2],
}

impl Placement {
    /// Bilinear value at the point `p` of triangle `tri`.
    fn at(&self, mesh: &Mesh, tri: usize, p: Vec3<f64>) -> [f64; 4] {
        let m = mesh.mesh();
        let [a, b, c] = m.triangles[tri].map(|i| m.vertices[i as usize]);
        let n = (b - a).cross(c - a);
        let nn = n.norm_sq();
        let w1 = (p - a).cross(c - a).dot(n) / nn;
        let w2 = (b - a).cross(p - a).dot(n) / nn;
        let w = [1.0 - w1 - w2, w1, w2];
        let t = &self.uvs[tri];
        let uv: [f64; 2] = std::array::from_fn(|k| (0..3).map(|i| f64::from(t[i][k]) * w[i]).sum());
        let [u, v] = self.transform.map(|r| r[0] * uv[0] + r[1] * uv[1] + r[2]);
        if !(u.is_finite() && v.is_finite()) {
            return [0.0; 4];
        }
        let i = &*self.image;
        let (x, y) = (u * i.width as f64 - 0.5, v * i.height as f64 - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let texel = |dx: i64, dy: i64| {
            let x = wrap(x0 as i64 + dx, i.width as i64, self.wrap[0]);
            let y = wrap(y0 as i64 + dy, i.height as i64, self.wrap[1]);
            i.texels[y * i.width + x].map(f64::from)
        };
        let (p, q, r, s) = (texel(0, 0), texel(1, 0), texel(0, 1), texel(1, 1));
        std::array::from_fn(|k| {
            (p[k] * (1.0 - fx) + q[k] * fx) * (1.0 - fy) + (r[k] * (1.0 - fx) + s[k] * fx) * fy
        })
    }
}

fn wrap(i: i64, n: i64, mode: Wrap) -> usize {
    (match mode {
        Wrap::Repeat => i.rem_euclid(n),
        Wrap::Clamp => i.clamp(0, n - 1),
        Wrap::Mirror => {
            let m = i.rem_euclid(2 * n);
            m.min(2 * n - 1 - m)
        }
    }) as usize
}

/// Spectral factor `Σ_k c_k(uv) B_k(λ)`.
///
/// Terms: PH-08-007, PH-08-085
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralMap {
    /// Image and coordinates.
    pub placement: Placement,
    /// Spectra of the three components.
    pub basis: Arc<[Spectrum; 3]>,
}

impl SpectralMap {
    /// Value at the hit `point` of a ray that travelled along `dir`. The triangle is found by repeating the
    /// last micrometre of the ray.
    pub(crate) fn eval<const N: usize>(
        &self,
        shape: &PrimitiveShape,
        point: Vec3<f64>,
        dir: Vec3<f64>,
        lambdas: &[Length; N],
    ) -> [f64; N] {
        let PrimitiveShape::Mesh(mesh) = shape else {
            return [1.0; N];
        };
        let back = 1e-6 * (1.0 + point.x.abs().max(point.y.abs()).max(point.z.abs()));
        let mut ray = Ray::new(point - dir * back, dir);
        ray.t_max = 2.0 * back;
        let Some(hit) = mesh.intersect(&ray) else {
            // Rounding at an edge of the mesh. Black keeps the energy bound.
            return [0.0; N];
        };
        let c = self.placement.at(mesh, hit.triangle as usize, point);
        lambdas.map(|l| (0..3).map(|k| c[k].max(0.0) * self.basis[k].eval(l)).sum())
    }
}

/// Keeps the part of a mesh where one component of an image lies in `[min, max)`.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, PartialEq)]
pub struct Mask {
    /// Image and coordinates.
    pub placement: Placement,
    /// Component (0–3).
    pub channel: usize,
    /// Smallest value that is kept.
    pub min: f64,
    /// Values from here on are removed.
    pub max: f64,
}

impl Mask {
    pub(crate) fn keeps(&self, mesh: &Mesh, tri: usize, p: Vec3<f64>) -> bool {
        (self.min..self.max).contains(&self.placement.at(mesh, tri, p)[self.channel])
    }
}
