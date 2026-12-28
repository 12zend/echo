//! Meshes of the plain shapes, centred on the origin.
//!
//! Boxes and cylinders have slightly round edges like things that were made: an edge without a radius never
//! catches the light.

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::sync::{Arc, Mutex};

use echo_studio::doc::MeshData;

/// Steps around round shapes.
const AROUND: usize = 96;
/// Steps from pole to pole.
const ALONG: usize = 48;
/// Largest radius of an edge, m. A choice, about that of sanded wood and cast parts.
const EDGE: f64 = 0.003;
/// Radius of an edge at most as a part of the smallest side.
const EDGE_PART: f64 = 0.04;
/// Steps of half an edge.
const EDGE_STEPS: usize = 3;

type Key = (String, [u64; 3]);

/// Mesh of a shape of the menu with the given width, height and depth, m. The same shape is the same mesh.
///
/// # Errors
/// Fails for sizes that are not positive.
pub fn mesh(shape: &str, size: [f64; 3]) -> Result<Arc<MeshData>, String> {
    static KEPT: Mutex<Option<HashMap<Key, Arc<MeshData>>>> = Mutex::new(None);
    if size
        .iter()
        .any(|x| !x.is_finite() || !(1e-6..=1e7).contains(x))
    {
        return Err("大きさは 0 より大きくしてください（0.000001〜10000000 m）".into());
    }
    let key = (shape.to_string(), size.map(f64::to_bits));
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let kept = kept.get_or_insert_default();
    if let Some(m) = kept.get(&key) {
        return Ok(m.clone());
    }
    if kept.len() > 256 {
        // Those that a scene still shows stay the same mesh.
        kept.retain(|_, m| Arc::strong_count(m) > 1);
    }
    let m = Arc::new(build(shape, size));
    kept.insert(key, m.clone());
    Ok(m)
}

/// Point of a surface: position, normal, texture coordinates.
type Point = ([f64; 3], [f64; 3], [f64; 2]);

#[derive(Default)]
struct Builder {
    out: MeshData,
    ids: HashMap<[u32; 3], u32>,
    normals: Vec<[[f32; 3]; 3]>,
    uvs: Vec<[[f32; 2]; 3]>,
}

impl Builder {
    fn id(&mut self, p: [f64; 3]) -> u32 {
        // Points of a seam become one, so that the surface is closed.
        let p = p.map(|x| if x.abs() < 1e-12 { 0.0 } else { x as f32 });
        let n = self.out.positions.len() as u32;
        *self.ids.entry(p.map(f32::to_bits)).or_insert_with(|| {
            self.out.positions.push(p);
            n
        })
    }

    fn triangle(&mut self, t: [Point; 3]) {
        let i = t.map(|p| self.id(p.0));
        if i[0] == i[1] || i[1] == i[2] || i[2] == i[0] {
            return;
        }
        self.out.triangles.push(i);
        self.normals.push(t.map(|p| {
            let l = p.1.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
            p.1.map(|x| (x / l) as f32)
        }));
        self.uvs.push(t.map(|p| p.2.map(|x| x as f32)));
    }

    /// Corners counter-clockwise from outside.
    fn quad(&mut self, q: [Point; 4]) {
        self.triangle([q[0], q[1], q[2]]);
        self.triangle([q[0], q[2], q[3]]);
    }

    /// Flat polygon around its middle.
    fn fan(&mut self, points: &[[f64; 3]], normal: [f64; 3], uv: impl Fn([f64; 3]) -> [f64; 2]) {
        for i in 1..points.len() - 1 {
            let t = [points[0], points[i], points[i + 1]];
            self.triangle(t.map(|p| (p, normal, uv(p))));
        }
    }

    /// Surface of revolution about `y`. The outline goes from the top to the bottom, each point with its
    /// radius, height and normal; `a` and `b` stretch it along x and z.
    fn turn(&mut self, line: &[([f64; 2], [f64; 2])], a: f64, b: f64) {
        let last = (line.len() - 1) as f64;
        self.turn_with(line, a, b, |i| i as f64 / last);
    }

    /// The same with the second texture coordinate of each point of the outline.
    fn turn_with(
        &mut self,
        line: &[([f64; 2], [f64; 2])],
        a: f64,
        b: f64,
        v: impl Fn(usize) -> f64,
    ) {
        let at = |i: usize, k: usize| -> Point {
            let ([r, y], [nr, ny]) = line[i];
            let f = TAU * (k % AROUND) as f64 / AROUND as f64;
            let (c, s) = (f.cos(), f.sin());
            (
                [a * r * c, y, b * r * s],
                [nr * c / a, ny, nr * s / b],
                [1.0 - k as f64 / AROUND as f64, v(i)],
            )
        };
        for i in 0..line.len() - 1 {
            for k in 0..AROUND {
                self.quad([at(i, k), at(i, k + 1), at(i + 1, k + 1), at(i + 1, k)]);
            }
        }
    }

    fn disc(&mut self, a: f64, b: f64, y: f64, up: bool) {
        let mut ring: Vec<[f64; 3]> = (0..AROUND)
            .map(|k| {
                let f = TAU * k as f64 / AROUND as f64;
                [a * f.cos(), y, b * f.sin()]
            })
            .collect();
        if up {
            ring.reverse();
        }
        let n = [0.0, if up { 1.0 } else { -1.0 }, 0.0];
        self.fan(&ring, n, |p| [0.5 + 0.5 * p[0] / a, 0.5 + 0.5 * p[2] / b]);
    }

    fn done(mut self) -> MeshData {
        self.out.normals = Some(self.normals);
        self.out.uvs = Some(self.uvs);
        self.out
    }
}

/// Radius of the edges of a thing of this size.
fn edge(size: [f64; 3]) -> f64 {
    EDGE.min(EDGE_PART * size[0].min(size[1]).min(size[2]))
}

fn build(shape: &str, [w, h, d]: [f64; 3]) -> MeshData {
    let mut m = Builder::default();
    let (a, b, y) = (0.5 * w, 0.5 * d, 0.5 * h);
    // Height and radius of a half circle, from the pole to the equator or on to the other pole.
    let arc = |from: f64, to: f64, steps: usize| {
        (0..=steps).map(move |i| {
            let f = from + (to - from) * i as f64 / steps as f64;
            (f.sin(), f.cos())
        })
    };
    let half = 0.25 * TAU;
    match shape {
        "ball" => {
            let line: Vec<_> = arc(0.0, 2.0 * half, ALONG)
                .map(|(s, c)| ([s, y * c], [s, c / y]))
                .collect();
            m.turn(&line, a, b);
        }
        "cylinder" => {
            // Edge of radius `e` where the smaller radius is `r`.
            let (e, r) = (edge([w, h, d]), a.min(b));
            let mut line: Vec<_> = arc(0.0, half, 2 * EDGE_STEPS)
                .map(|(s, c)| ([1.0 - (e - e * s) / r, y - e + e * c], [s * r, c]))
                .collect();
            let under: Vec<_> = line
                .iter()
                .rev()
                .map(|&([s, h], [n, c])| ([s, -h], [n, -c]))
                .collect();
            line.extend(under);
            m.turn_with(&line, a, b, |i| 0.5 - line[i].0[1] / h);
            let k = line[0].0[0];
            m.disc(a * k, b * k, y, true);
            m.disc(a * k, b * k, -y, false);
        }
        "cone" => {
            let n = [1.0, 1.0 / h];
            m.turn(&[([0.0, y], n), ([1.0, -y], n)], a, b);
            m.disc(a, b, -y, false);
        }
        "capsule" => {
            // The ends are half balls as high as the smaller radius, or half the height.
            let r = a.min(b).min(y);
            let mut line: Vec<_> = arc(0.0, half, ALONG / 2)
                .map(|(s, c)| ([s, y - r + r * c], [s, c / r]))
                .collect();
            let under: Vec<_> = line
                .iter()
                .rev()
                .map(|&([s, h], [n, c])| ([s, -h], [n, -c]))
                .collect();
            line.extend(under);
            m.turn(&line, a, b);
        }
        "torus" => {
            // The height is the thickness of the ring.
            let t = y.min(0.5 * a.min(b));
            let (ra, rb) = (a - t, b - t);
            let at = |i: usize, k: usize| -> Point {
                let f = TAU * (k % AROUND) as f64 / AROUND as f64;
                let g = TAU * (i % ALONG) as f64 / ALONG as f64;
                let out = [g.cos() * f.cos(), g.sin(), g.cos() * f.sin()];
                (
                    [
                        ra * f.cos() + t * out[0],
                        t * out[1],
                        rb * f.sin() + t * out[2],
                    ],
                    out,
                    [
                        1.0 - k as f64 / AROUND as f64,
                        1.0 - i as f64 / ALONG as f64,
                    ],
                )
            };
            for i in 0..ALONG {
                for k in 0..AROUND {
                    m.quad([at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)]);
                }
            }
        }
        "pyramid" => {
            let ring = [[a, -y, b], [a, -y, -b], [-a, -y, -b], [-a, -y, b]];
            for i in 0..4 {
                let (p, q) = (ring[i], ring[(i + 1) % 4]);
                let n = if i % 2 == 0 {
                    [(p[0] + q[0]).signum() * h, a, 0.0]
                } else {
                    [0.0, b, (p[2] + q[2]).signum() * h]
                };
                m.triangle([
                    ([0.0, y, 0.0], n, [0.5, 0.0]),
                    (p, n, [0.0, 1.0]),
                    (q, n, [1.0, 1.0]),
                ]);
            }
            let under = [ring[3], ring[2], ring[1], ring[0]];
            m.fan(&under, [0.0, -1.0, 0.0], |p| {
                [0.5 + p[0] / w, 0.5 - p[2] / d]
            });
        }
        // A sheet has a width and a height and looks along z.
        "sheet" => m.quad([
            ([-a, -y, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
            ([a, -y, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
            ([a, y, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
            ([-a, y, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
        ]),
        _ => {
            let half = [a, y, b];
            let e = edge([w, h, d]);
            // Lines across a face: side of the inner box, and tangent of the angle from the normal.
            let steps: Vec<[f64; 2]> = (0..=EDGE_STEPS)
                .map(|i| {
                    [
                        -1.0,
                        -(0.125 * TAU * (1.0 - i as f64 / EDGE_STEPS as f64)).tan(),
                    ]
                })
                .collect();
            let steps: Vec<[f64; 2]> = steps
                .iter()
                .copied()
                .chain(steps.iter().rev().map(|s| s.map(|x| 0.0 - x)))
                .collect();
            for axis in 0..3 {
                for side in [-1.0, 1.0] {
                    // Right and up as seen from outside, so that pictures stand upright.
                    let mut n = [0.0; 3];
                    n[axis] = side;
                    let (right, up) = match axis {
                        0 => ([0.0, 0.0, -side], [0.0, 1.0, 0.0]),
                        1 => ([1.0, 0.0, 0.0], [0.0, 0.0, -side]),
                        _ => ([side, 0.0, 0.0], [0.0, 1.0, 0.0]),
                    };
                    let p = |i: usize, k: usize| -> Point {
                        let (u, v) = (steps[i], steps[k]);
                        // Corner of the inner box, and the way from there.
                        let core: [f64; 3] = std::array::from_fn(|x| {
                            (half[x] - e) * (n[x] + u[0] * right[x] + v[0] * up[x])
                        });
                        let way: [f64; 3] =
                            std::array::from_fn(|x| n[x] + u[1] * right[x] + v[1] * up[x]);
                        // The same sum for the faces that share the point.
                        let mut parts = way.map(|x| x * x);
                        parts.sort_by(f64::total_cmp);
                        let l = parts.iter().sum::<f64>().sqrt();
                        let at: [f64; 3] = std::array::from_fn(|x| core[x] + e * (way[x] / l));
                        let along =
                            |to: [f64; 3]| -> f64 { (0..3).map(|x| to[x] * at[x] / half[x]).sum() };
                        (at, way, [0.5 + 0.5 * along(right), 0.5 - 0.5 * along(up)])
                    };
                    for i in 0..steps.len() - 1 {
                        for k in 0..steps.len() - 1 {
                            m.quad([p(i, k), p(i + 1, k), p(i + 1, k + 1), p(i, k + 1)]);
                        }
                    }
                }
            }
        }
    }
    m.done()
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    #[test]
    fn shapes_are_closed_and_have_their_volume() {
        for (shape, size, volume) in [
            ("box", [1.0, 2.0, 3.0], 6.0),
            ("ball", [2.0, 1.0, 3.0], PI),
            ("cylinder", [2.0, 3.0, 1.0], 1.5 * PI),
            ("cone", [2.0, 3.0, 2.0], PI),
            ("capsule", [1.0, 3.0, 1.0], 0.5 * PI + PI / 6.0),
            ("torus", [3.0, 1.0, 3.0], 0.5 * PI * PI),
            ("pyramid", [2.0, 3.0, 1.0], 2.0),
        ] {
            let m = mesh(shape, size).unwrap();
            assert!(m.is_closed(), "{shape}");
            let v = m.volume_area().0;
            assert!((v / volume - 1.0).abs() < 5e-3, "{shape}: {v} {volume}");
            let [lo, hi] = m.bounds().unwrap();
            for i in 0..3 {
                assert!(
                    (f64::from(hi[i] - lo[i]) - size[i]).abs() < 1e-3 * size[i],
                    "{shape}"
                );
            }
            // The shading normals look the same way as the triangles.
            let normals = m.normals.as_ref().unwrap();
            for (t, n) in m.triangles.iter().zip(normals) {
                let [a, b, c] = t.map(|i| glam::Vec3::from(m.positions[i as usize]));
                let flat = (b - a).cross(c - a).normalize();
                for n in n {
                    assert!(flat.dot(glam::Vec3::from(*n)) > 0.5, "{shape} {flat} {n:?}");
                }
            }
        }
        assert!(!mesh("sheet", [1.0; 3]).unwrap().is_closed());
        assert!(mesh("box", [0.0, 1.0, 1.0]).is_err());
        let again = [
            mesh("ball", [1.0; 3]).unwrap(),
            mesh("ball", [1.0; 3]).unwrap(),
        ];
        assert!(Arc::ptr_eq(&again[0], &again[1]));
    }
}
