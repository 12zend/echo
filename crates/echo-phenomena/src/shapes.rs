//! Triangle meshes for the catalogue.

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_light::geometry::{Mesh, TriangleMesh};
use echo_light::integrator::{Material, Primitive};

pub(crate) type V = Vec3<f64>;

pub(crate) fn v(x: f64, y: f64, z: f64) -> V {
    Vec3::new(x, y, z)
}

/// Triangles under construction.
#[derive(Debug, Clone, Default)]
pub(crate) struct Surf {
    pub(crate) v: Vec<V>,
    pub(crate) t: Vec<[u32; 3]>,
}

impl Surf {
    /// Grid of `nu × nw` cells over `f(u, w)`, `u, w` in `[0, 1]`. The front looks along
    /// `∂f/∂u × ∂f/∂w`. `wrap` joins the ends of `u`.
    pub(crate) fn grid(nu: usize, nw: usize, wrap: bool, f: impl Fn(f64, f64) -> V) -> Self {
        let cols = if wrap { nu } else { nu + 1 };
        let mut s = Self::default();
        for j in 0..=nw {
            for i in 0..cols {
                s.v.push(f(i as f64 / nu as f64, j as f64 / nw as f64));
            }
        }
        for j in 0..nw {
            for i in 0..nu {
                let k = (i + 1) % cols;
                let at = |i: usize, j: usize| (j * cols + i) as u32;
                let (a, b, c, d) = (at(i, j), at(k, j), at(k, j + 1), at(i, j + 1));
                s.push(a, b, c);
                s.push(a, c, d);
            }
        }
        s
    }

    /// Adds a triangle unless two corners coincide.
    pub(crate) fn push(&mut self, a: u32, b: u32, c: u32) {
        let [p, q, r] = [a, b, c].map(|i| self.v[i as usize]);
        if (q - p).cross(r - p).norm() > 0.0 {
            self.t.push([a, b, c]);
        }
    }

    pub(crate) fn add(&mut self, o: Self) {
        let n = self.v.len() as u32;
        self.v.extend(o.v);
        self.t.extend(o.t.into_iter().map(|t| t.map(|i| i + n)));
    }

    /// Surface of revolution about `y` of the profile `(r, y)`; the outside is on the right of the
    /// direction of travel when it goes up.
    pub(crate) fn lathe(profile: &[(f64, f64)], segments: usize) -> Self {
        let n = profile.len() - 1;
        Self::grid(segments, n, true, |u, w| {
            let (r, y) = profile[(w * n as f64).round() as usize];
            let (s, c) = (2.0 * PI * u).sin_cos();
            v(r * c, y, -r * s)
        })
    }

    /// Heights `y = h(x, z)` on the rectangle `|x| ≤ a, |z| ≤ b`, front up.
    pub(crate) fn heights(
        (a, b): (f64, f64),
        (nx, nz): (usize, usize),
        h: impl Fn(f64, f64) -> f64,
    ) -> Self {
        Self::grid(nx, nz, false, |u, w| {
            let (x, z) = (a * (2.0 * u - 1.0), b * (1.0 - 2.0 * w));
            v(x, h(x, z), z)
        })
    }

    /// Box with the corners `lo` and `hi`.
    pub(crate) fn cuboid(lo: V, hi: V) -> Self {
        let c = |k: u32| {
            let s = |b: u32, a: f64, z: f64| if k >> b & 1 == 1 { z } else { a };
            v(s(0, lo.x, hi.x), s(1, lo.y, hi.y), s(2, lo.z, hi.z))
        };
        let mut s = Self {
            v: (0..8).map(c).collect(),
            t: Vec::new(),
        };
        for [a, b, c, d] in [
            [0, 4, 6, 2],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 2, 3, 1],
            [4, 5, 7, 6],
        ] {
            s.push(a, b, c);
            s.push(a, c, d);
        }
        s
    }

    /// Tube of the radius `r(i)` along `path`, with closed ends.
    pub(crate) fn tube(path: &[V], sides: usize, r: impl Fn(usize) -> f64) -> Self {
        let mut s = Self::default();
        if path.len() < 2 {
            return s;
        }
        let n = path.len();
        let tangent =
            |i: usize| (path[(i + 1).min(n - 1)] - path[i.saturating_sub(1)]).normalized();
        let mut side = perpendicular(tangent(0));
        for (i, p) in path.iter().enumerate() {
            let t = tangent(i);
            // Parallel transport keeps the tube free of twists.
            let d = side - t * side.dot(t);
            side = if d.norm() > 1e-9 {
                d.normalized()
            } else {
                perpendicular(t)
            };
            let up = t.cross(side);
            for k in 0..sides {
                let (sin, cos) = (2.0 * PI * k as f64 / sides as f64).sin_cos();
                s.v.push(*p + (side * cos + up * sin) * r(i));
            }
        }
        let at = |i: usize, k: usize| (i * sides + k % sides) as u32;
        for i in 0..n - 1 {
            for k in 0..sides {
                s.push(at(i, k), at(i, k + 1), at(i + 1, k + 1));
                s.push(at(i, k), at(i + 1, k + 1), at(i + 1, k));
            }
        }
        for k in 1..sides - 1 {
            s.push(at(0, 0), at(0, k + 1), at(0, k));
            s.push(at(n - 1, 0), at(n - 1, k), at(n - 1, k + 1));
        }
        s
    }

    /// Box with the edges cut off by `cut`: no edge of a real thing is sharp.
    pub(crate) fn block(lo: V, hi: V, cut: f64) -> Self {
        let (c, h) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
        let cut = cut.min(0.4 * h.x.min(h.y).min(h.z));
        let mut s = Self::default();
        // Each corner has three points, one on each face.
        for k in 0..8u32 {
            let g = |b: u32| if k >> b & 1 == 1 { 1.0 } else { -1.0 };
            let p = v(g(0) * h.x, g(1) * h.y, g(2) * h.z);
            let q = v(g(0) * cut, g(1) * cut, g(2) * cut);
            s.v.push(c + v(p.x, p.y - q.y, p.z - q.z));
            s.v.push(c + v(p.x - q.x, p.y, p.z - q.z));
            s.v.push(c + v(p.x - q.x, p.y - q.y, p.z));
        }
        let mut face = |points: &[u32]| {
            let a = points
                .iter()
                .fold(v(0.0, 0.0, 0.0), |m, &i| m + s.v[i as usize])
                * (1.0 / points.len() as f64);
            for i in 1..points.len() - 1 {
                let t = [points[0], points[i], points[i + 1]];
                let [x, y, z] = t.map(|i| s.v[i as usize]);
                // Convex body: outwards is away from its middle.
                if (y - x).cross(z - x).dot(a - c) >= 0.0 {
                    s.t.push(t);
                } else {
                    s.t.push([t[0], t[2], t[1]]);
                }
            }
        };
        let at = |k: u32, axis: u32| 3 * k + axis;
        for axis in 0..3u32 {
            let (b, d) = ((axis + 1) % 3, (axis + 2) % 3);
            for side in 0..2u32 {
                let k = |x: u32, y: u32| side << axis | x << b | y << d;
                face(&[
                    at(k(0, 0), axis),
                    at(k(1, 0), axis),
                    at(k(1, 1), axis),
                    at(k(0, 1), axis),
                ]);
            }
            // Edges along the axis.
            for (x, y) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                let k = |z: u32| z << axis | x << b | y << d;
                face(&[at(k(0), b), at(k(1), b), at(k(1), d), at(k(0), d)]);
            }
        }
        for k in 0..8 {
            face(&[at(k, 0), at(k, 1), at(k, 2)]);
        }
        s
    }

    /// Normals of the smooth surface that the triangles stand for. Points in one place count as one.
    fn normals(&self) -> Vec<V> {
        let key = |p: V| [p.x, p.y, p.z].map(|x| (x + 0.0).to_bits());
        let mut sum: std::collections::HashMap<[u64; 3], V> = std::collections::HashMap::new();
        for t in &self.t {
            let [a, b, c] = t.map(|i| self.v[i as usize]);
            let n = (b - a).cross(c - a);
            for p in [a, b, c] {
                let e = sum.entry(key(p)).or_insert(v(0.0, 0.0, 0.0));
                *e = *e + n;
            }
        }
        self.v
            .iter()
            .map(|p| match sum.get(&key(*p)) {
                Some(n) if n.norm() > 0.0 => n.normalized(),
                _ => v(0.0, 1.0, 0.0),
            })
            .collect()
    }

    /// Mesh with smooth shading.
    pub(crate) fn mesh(self, smooth: bool) -> Result<Mesh, String> {
        let n = smooth.then(|| self.normals());
        let mut m = TriangleMesh::new(self.v, self.t).map_err(|e| format!("{e:?}"))?;
        if let Some(n) = n {
            m = m.with_normals(n).map_err(|e| format!("{e:?}"))?;
        }
        Ok(Mesh::new(m))
    }

    /// Smooth surface with a material.
    pub(crate) fn round(self, material: Material) -> Result<Primitive, String> {
        Ok(Primitive::new(self.mesh(true)?, material))
    }

    pub(crate) fn map(&mut self, f: impl Fn(V) -> V) {
        self.v.iter_mut().for_each(|p| *p = f(*p));
    }

    pub(crate) fn with(self, material: Material) -> Result<Primitive, String> {
        let m = TriangleMesh::new(self.v, self.t).map_err(|e| format!("{e:?}"))?;
        Ok(Primitive::new(Mesh::new(m), material))
    }
}

/// Unit vector across `n`.
pub(crate) fn perpendicular(n: V) -> V {
    let a = if n.x.abs() < 0.6 {
        v(1.0, 0.0, 0.0)
    } else {
        v(0.0, 1.0, 0.0)
    };
    n.cross(a).normalized()
}

/// Smooth value noise in `[-1, 1]` with octaves, from a seed.
pub(crate) fn noise(seed: u64, p: V, octaves: u32) -> f64 {
    let hash = |i: i64, j: i64, k: i64, o: u32| -> f64 {
        let rng = echo_core::rng::Rng::new(seed, 0x50_48_45 + o);
        rng.uniform_f64(
            (i as u32).wrapping_mul(0x9E37) ^ (k as u32).rotate_left(16),
            j as u32,
            k as u32,
        ) * 2.0
            - 1.0
    };
    let (mut sum, mut a, mut q, mut total) = (0.0, 1.0, p, 0.0);
    for o in 0..octaves {
        let b = [q.x.floor(), q.y.floor(), q.z.floor()];
        let f = [q.x - b[0], q.y - b[1], q.z - b[2]].map(|t| t * t * (3.0 - 2.0 * t));
        let mut s = 0.0;
        for c in 0..8 {
            let d = [c & 1, c >> 1 & 1, c >> 2 & 1];
            let w: f64 = (0..3)
                .map(|a| if d[a] == 1 { f[a] } else { 1.0 - f[a] })
                .product();
            s += w * hash(
                b[0] as i64 + d[0],
                b[1] as i64 + d[1],
                b[2] as i64 + d[2],
                o,
            );
        }
        sum += a * s;
        total += a;
        a *= 0.5;
        q = q * 2.03 + v(17.1, 5.3, 9.7);
    }
    sum / total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(s: Surf) -> (bool, f64) {
        let m = TriangleMesh::new(s.v, s.t).unwrap();
        (m.is_closed(), m.signed_volume())
    }

    #[test]
    fn solids_are_closed_and_wound_outwards() {
        let (closed, vol) = volume(Surf::cuboid(v(0.0, 0.0, 0.0), v(1.0, 2.0, 3.0)));
        assert!(closed && (vol - 6.0).abs() < 1e-12);
        let path: Vec<V> = (0..20).map(|i| v(0.1 * f64::from(i), 0.0, 0.0)).collect();
        let (closed, vol) = volume(Surf::tube(&path, 64, |_| 0.2));
        assert!(
            closed && (vol / (PI * 0.04 * 1.9) - 1.0).abs() < 0.01,
            "{vol}"
        );
        let ground = Surf::heights((1.0, 1.0), (2, 2), |_, _| 0.0);
        let [a, b, c] = ground.t[0].map(|i| ground.v[i as usize]);
        assert!((b - a).cross(c - a).y > 0.0);
    }
}
