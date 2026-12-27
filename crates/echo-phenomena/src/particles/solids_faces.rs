//! Crystals as the space inside their faces: normals from the lattice, polygons from the planes.
//!
//! Terms: PH-22-001

use std::f64::consts::PI;

use echo_light::integrator::extended::grain::Pattern;
use echo_light::integrator::{Material, Primitive};

use crate::rgb;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{Kit, fractal, grain, term};

/// Plane with an outward unit normal and its distance from the centre of the crystal, m.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Face {
    pub(crate) n: V,
    pub(crate) d: f64,
}

/// Edges of a unit cell. `c` is along `y`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Lattice {
    a: V,
    b: V,
    c: V,
}

impl Lattice {
    pub(crate) fn cubic() -> Self {
        Self {
            a: v(1.0, 0.0, 0.0),
            b: v(0.0, 0.0, -1.0),
            c: v(0.0, 1.0, 0.0),
        }
    }

    /// Hexagonal axes with the ratio `c/a`.
    pub(crate) fn hexagonal(ratio: f64) -> Self {
        let h = 0.75f64.sqrt();
        Self {
            a: v(1.0, 0.0, 0.0),
            b: v(-0.5, 0.0, -h),
            c: v(0.0, ratio, 0.0),
        }
    }

    /// Normal of the face with the Miller indices: a vector of the reciprocal lattice.
    ///
    /// Terms: PH-22-001
    pub(crate) fn normal(&self, [h, k, l]: [f64; 3]) -> V {
        (self.b.cross(self.c) * h + self.c.cross(self.a) * k + self.a.cross(self.b) * l)
            .normalized()
    }
}

/// Part of a polygon with `p · n ≤ d`.
pub(crate) fn clip(poly: &[V], n: V, d: f64) -> Vec<V> {
    let mut out = Vec::with_capacity(poly.len() + 1);
    for (i, &p) in poly.iter().enumerate() {
        let q = poly[(i + 1) % poly.len()];
        let (a, b) = (p.dot(n) - d, q.dot(n) - d);
        if a <= 0.0 {
            out.push(p);
        }
        if (a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0) {
            out.push(p + (q - p) * (a / (a - b)));
        }
    }
    out
}

/// Polygons of the body inside all faces, anticlockwise from outside; empty for a face that is not there.
pub(crate) fn polygons(faces: &[Face]) -> Vec<Vec<V>> {
    let far = 10.0 * faces.iter().map(|f| f.d.abs()).fold(0.0, f64::max);
    faces
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let a = crate::shapes::perpendicular(f.n);
            let b = f.n.cross(a);
            let mut p: Vec<V> = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
                .map(|(s, t)| f.n * f.d + (a * s + b * t) * far)
                .to_vec();
            for (j, g) in faces.iter().enumerate() {
                if i != j && p.len() > 2 {
                    p = clip(&p, g.n, g.d);
                }
            }
            if p.len() > 2 { p } else { Vec::new() }
        })
        .collect()
}

/// Flat polygon as triangles.
pub(crate) fn fan(s: &mut Surf, poly: &[V]) {
    let base = s.v.len() as u32;
    s.v.extend_from_slice(poly);
    for i in 1..poly.len().saturating_sub(1) as u32 {
        s.push(base, base + i, base + i + 1);
    }
}

/// Polygon cut across `along` at the places `knots`.
pub(crate) fn strips(poly: &[V], along: V, knots: &[f64]) -> Vec<Vec<V>> {
    let mut rest = poly.to_vec();
    let mut out = Vec::new();
    for &k in knots {
        if rest.len() < 3 {
            break;
        }
        let low = clip(&rest, along, k);
        if low.len() > 2 {
            out.push(low);
        }
        rest = clip(&rest, along * -1.0, -k);
    }
    if rest.len() > 2 {
        out.push(rest);
    }
    out
}

/// Whether a face of one of two convex bodies lies between them.
pub(crate) fn apart(a: &[Vec<V>], b: &[Vec<V>]) -> bool {
    let beyond = |a: &[Vec<V>], b: &[Vec<V>]| {
        a.iter().filter(|p| p.len() > 2).any(|p| {
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            b.iter().flatten().all(|&q| (q - p[0]).dot(n) >= 0.0)
        })
    };
    beyond(a, b) || beyond(b, a)
}

/// Lump of rock: half axes `size`, broken faces and hollows from noise.
pub(crate) fn lump(seed: u64, at: V, size: V) -> Surf {
    let mut s = Surf::grid(160, 90, true, |u, w| {
        let (sp, cp) = (std::f64::consts::TAU * u).sin_cos();
        let (st, ct) = (std::f64::consts::PI * (1.0 - w)).sin_cos();
        let d = v(st * cp, ct, -st * sp);
        // Broken stone has corners: a rounded box more than an egg.
        let box_like = 1.0 / (d.x.abs().powi(4) + d.y.abs().powi(4) + d.z.abs().powi(4)).powf(0.25);
        let r = box_like.min(1.22)
            * (0.9 + 0.22 * noise(seed, d * 2.1, 2) + 0.12 * noise(seed + 1, d * 7.0, 4));
        v(d.x * size.x * r, d.y * size.y * r, d.z * size.z * r)
    });
    s.map(|p| {
        let q = p + at;
        v(q.x, q.y.max(0.0), q.z)
    });
    s
}

/// Rock of small mineral grains between the tones `from` and `to`, for a hand specimen.
pub(crate) fn rock(from: [f64; 3], to: [f64; 3], seed: u32) -> Result<Material, String> {
    let mid = [0, 1, 2].map(|k| 0.55 * from[k] + 0.45 * to[k]);
    Kit {
        tones: [from, mid, to].map(rgb::reflectance).to_vec(),
        tone: grain(
            0.45,
            (0.0, 1.0),
            vec![
                term(Pattern::GrainTone, 0.0016, 0.5, seed),
                fractal([0.02; 3], 5, 0.35, seed + 1),
            ],
        ),
        index: 1.5,
        alpha: grain(
            0.45,
            (0.15, 0.9),
            vec![term(Pattern::GrainTone, 0.0016, 0.3, seed + 2)],
        ),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![
                term(Pattern::Grains, 0.0016, 4.0e-4, seed),
                fractal([0.008; 3], 5, 7.0e-4, seed + 3),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Cloth or paper that lies under a specimen and rises behind it, for a photograph in a studio. `size` is
/// the half width, m; the specimen stands on `y = 0`.
pub(crate) fn backdrop(size: f64, m: Material) -> Result<Primitive, String> {
    let r = 0.5 * size;
    let s = Surf::grid(1, 48, false, |u, w| {
        let x = 3.0 * size * (2.0 * u - 1.0);
        // Front to the bend, the bend, and up.
        let (y, z) = if w < 0.25 {
            (0.0, 2.0 * size - 3.0 * size * w / 0.25)
        } else if w < 0.75 {
            let a = PI * (w - 0.25);
            (r * (1.0 - a.cos()), -size - r * a.sin())
        } else {
            (r + 2.0 * size * (w - 0.75) / 0.25, -size - r)
        };
        v(x, y + 2.0e-5, z)
    });
    s.round(m)
}
