//! Parts that the entries of this section share: vessels with liquids in them, a glass thermometer, printed
//! faces, and a table by a window.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_core::spectral::Spectrum;
use echo_core::units::Length;
use echo_light::geometry::{HerdCopy, Mesh, TriangleMesh};
use echo_light::integrator::texture::{Image, Mask, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;
use rayon::prelude::*;

use crate::shapes::{Surf, V, v};
use crate::stuff::{Kit, fractal, grain};
use crate::{Cx, Parts, library, rgb};

pub(super) const SEED: crate::Input = crate::input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);
/// Choice of the surroundings.
pub(super) const BACKDROP: crate::Input =
    crate::input("backdrop", "机と明かり（0 か 1）", "1", 1.0, 0.0, 1.0);
/// Zero of the Celsius scale, K.
pub(super) const ZERO: f64 = 273.15;

pub(super) fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

pub(super) fn mix(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

pub(super) fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Even numbers of the item `i` in the set `set`.
pub(super) fn dice(rng: &Rng, i: usize, set: u32) -> impl Fn(u32) -> f64 + '_ {
    move |k| rng.uniform_f64(i as u32, set, k)
}

// ---------------------------------------------------------------- shapes

pub(super) fn moved(mut s: Surf, by: V) -> Surf {
    s.map(|p| p + by);
    s
}

/// Turned about `y` by `turn` and moved.
pub(super) fn put(mut s: Surf, turn: f64, to: V) -> Surf {
    let (a, b) = turn.sin_cos();
    s.map(|q| to + v(q.x * b + q.z * a, q.y, q.z * b - q.x * a));
    s
}

/// Body of revolution about `y` laid with its axis along `to`, its origin at `at`.
pub(super) fn along(mut s: Surf, at: V, to: V) -> Surf {
    let m = crate::places::upright(to.normalized(), 0.0);
    s.map(|q| at + m.mul_vec(q));
    s
}

/// Ball stretched to the half axes `h` around `c`.
pub(super) fn ball(c: V, h: V, n: usize) -> Surf {
    let profile: Vec<(f64, f64)> = (0..=n)
        .map(|i| {
            let (s, c) = (PI * (i as f64 / n as f64 - 0.5)).sin_cos();
            (if i % n == 0 { 0.0 } else { c }, s)
        })
        .collect();
    let mut s = Surf::lathe(&profile, 2 * n);
    s.map(|p| c + v(p.x * h.x, p.y * h.y, p.z * h.z));
    s
}

/// Closed round disc or can between the heights `lo` and `hi` with edges cut off by `cut`.
pub(super) fn can(r: f64, lo: f64, hi: f64, cut: f64, sides: usize) -> Vec<Surf> {
    vec![
        Surf::lathe(&[(0.0, lo), (r - cut, lo)], sides),
        Surf::lathe(&[(r - cut, lo), (r, lo + cut)], sides),
        Surf::lathe(&[(r, lo + cut), (r, hi - cut)], sides),
        Surf::lathe(&[(r, hi - cut), (r - cut, hi)], sides),
        Surf::lathe(&[(r - cut, hi), (0.0, hi)], sides),
    ]
}

/// Mesh with the normals of the smooth surface, from parts with sharp seams between them.
pub(super) fn joined(parts: Vec<Surf>) -> Result<Mesh, String> {
    let (mut p, mut t, mut n) = (Vec::new(), Vec::new(), Vec::new());
    for s in parts.into_iter().filter(|s| !s.t.is_empty()) {
        let m = s.mesh(true)?;
        let m = m.mesh();
        let first = p.len() as u32;
        p.extend_from_slice(&m.vertices);
        t.extend(m.triangles.iter().map(|t| t.map(|i| i + first)));
        n.extend_from_slice(m.normals.as_ref().ok_or("normals")?);
    }
    Ok(Mesh::new(
        TriangleMesh::new(p, t)
            .map_err(text)?
            .with_normals(n)
            .map_err(text)?,
    ))
}

/// Primitive from parts with sharp seams.
pub(super) fn solid(parts: Vec<Surf>, m: Material) -> Result<Primitive, String> {
    Ok(Primitive::new(joined(parts)?, m))
}

/// The parts of a smooth surface below and above the height `y`; the shading goes on across the cut.
pub(super) fn sliced(s: Surf, y: f64) -> Result<[Option<Mesh>; 2], String> {
    let whole = s.mesh(true)?;
    let whole = whole.mesh();
    let normals = whole.normals.as_ref().ok_or("normals")?;
    let mut out = [
        (Vec::new(), Vec::new(), Vec::new()),
        (Vec::new(), Vec::new(), Vec::new()),
    ];
    for t in &whole.triangles {
        let c = t.map(|i| (whole.vertices[i as usize], normals[i as usize]));
        for (side, part) in out.iter_mut().enumerate() {
            let sign = if side == 0 { -1.0 } else { 1.0 };
            let mut ring: Vec<(V, V)> = Vec::with_capacity(4);
            for k in 0..3 {
                let (a, b) = (c[k], c[(k + 1) % 3]);
                let (da, db) = (sign * (a.0.y - y), sign * (b.0.y - y));
                if da >= 0.0 {
                    ring.push(a);
                }
                if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
                    let t = da / (da - db);
                    ring.push((a.0 + (b.0 - a.0) * t, (a.1 + (b.1 - a.1) * t).normalized()));
                }
            }
            let first = part.0.len() as u32;
            for k in 1..ring.len().saturating_sub(1) {
                let (p, q, r) = (ring[0].0, ring[k].0, ring[k + 1].0);
                if (q - p).cross(r - p).norm() > 1e-18 {
                    part.1.push([first, first + k as u32, first + k as u32 + 1]);
                }
            }
            for (p, n) in ring {
                part.0.push(p);
                part.2.push(n);
            }
        }
    }
    let mut made = out.into_iter().map(|(p, t, n)| -> Result<_, String> {
        if t.is_empty() {
            return Ok(None);
        }
        let m = TriangleMesh::new(p, t).map_err(text)?;
        Ok(Some(Mesh::new(m.with_normals(n).map_err(text)?)))
    });
    Ok([made.next().ok_or("side")??, made.next().ok_or("side")??])
}

// ---------------------------------------------------------------- clear things

/// Clear body of the same index at all wavelengths, so that a picture needs fewer paths; the fringes of
/// dispersion are left out.
pub(super) fn plain(n: f64) -> Glass {
    Glass::from_function("plain", [0.3, 0.9], move |_| n)
}

/// The index of a measured medium at 550 nm for all wavelengths.
pub(super) fn still(id: &str) -> Result<Glass, String> {
    Ok(plain(
        library::clear(id)?
            .refractive_index(Length::new(550e-9))
            .map_err(text)?,
    ))
}

/// Smooth face of a clear body: `inside` lies behind the normal, `outside` is air when it is not given.
pub(super) fn clear(inside: Glass, outside: Option<Glass>, medium: Option<MediumSpec>) -> Material {
    let m = Material::surface(SpectralSurface::Dielectric {
        glass: inside,
        alpha: 0.0,
        exterior: outside,
        scattering: Scattering::Single,
    });
    match medium {
        Some(spec) => m.with_interior(spec),
        None => m,
    }
}

/// The same with a medium in front of the face as well.
pub(super) fn between(m: Material, front: Option<MediumSpec>) -> Material {
    match front {
        Some(spec) => m.with_exterior(spec),
        None => m,
    }
}

/// Absorption and scattering coefficients (1/m) against the wavelength in nm.
pub(super) fn medium(
    a: impl Fn(f64) -> f64,
    s: impl Fn(f64) -> f64,
    g: f64,
) -> Result<MediumSpec, String> {
    let of = |f: &dyn Fn(f64) -> f64| rgb::sampled(|l| f(l.value() * 1e9));
    MediumSpec::new(of(&a), of(&s), g).map_err(text)
}

/// Many copies of a few shapes. A copy at no real place, or of no real size, would vanish from the picture
/// without a word, and spoil the tree of the boxes: it is an error here.
pub(super) fn herd(
    meshes: Vec<Arc<Mesh>>,
    copies: Vec<HerdCopy>,
    m: Material,
) -> Result<Primitive, String> {
    let real = |c: &HerdCopy| {
        let r = c.rotation.mul_vec(v(1.0, 1.0, 1.0));
        let sum = c.position.x + c.position.y + c.position.z + r.x + r.y + r.z;
        sum.is_finite() && c.scale.is_finite() && c.scale > 0.0 && (c.mesh as usize) < meshes.len()
    };
    match copies.iter().position(|c| !real(c)) {
        Some(i) => Err(format!("copy {i} of {} has no real place", copies.len())),
        None => Ok(crate::places::herd(meshes, copies, m)),
    }
}

/// Sheet of clean window glass: it takes a little light and shows no reflections.
pub(super) fn pane() -> Material {
    crate::surfaces::sheet_of(
        echo_light::integrator::extended::surface::SheetKind::Filter(rgb::reflectance([
            0.9, 0.92, 0.91,
        ])),
    )
}

/// Fluid in a vessel, up to the height `top`.
#[derive(Clone)]
pub(super) struct Layer {
    pub(super) top: f64,
    pub(super) index: f64,
    pub(super) medium: Option<MediumSpec>,
}

/// Places on a liquid surface, `(x, z)`, where something else stands.
pub(super) type Holes<'a> = &'a (dyn Fn(f64, f64) -> bool + Sync);

/// Vessel of glass, round about `y`.
pub(super) struct Vessel {
    /// Radius and height of the inner face, from the middle of the bottom to the rim; a vessel that is closed
    /// at the top ends at the axis.
    pub(super) inner: Vec<(f64, f64)>,
    /// Thickness of the wall, m.
    pub(super) wall: f64,
}

/// Length over which a water surface climbs a wall, m, and the height of the climb at a contact angle of 20°.
pub(super) const CLIMB: (f64, f64) = (2.7e-3, 3.1e-3);

impl Vessel {
    /// Straight glass with a round corner at the bottom, standing on `y = 0`.
    pub(super) fn beaker(r: f64, high: f64, wall: f64, corner: f64) -> Self {
        let mut inner = vec![(0.0, wall)];
        inner.extend((0..=10).map(|i| {
            let (s, c) = (0.5 * PI * f64::from(i) / 10.0).sin_cos();
            (r - corner + corner * s, wall + corner - corner * c)
        }));
        inner.push((r, high));
        Self { inner, wall }
    }

    /// Flask with a slanted side (Erlenmeyer).
    pub(super) fn conical(r: f64, neck: f64, high: f64, wall: f64) -> Self {
        let mut inner = vec![(0.0, wall)];
        let corner = 0.16 * r;
        let shoulder = 0.68 * high;
        let lean = ((r - neck) / (shoulder - corner)).atan();
        let steps = 12;
        for i in 0..=steps {
            let a = (0.5 * PI + lean) * f64::from(i) / f64::from(steps);
            inner.push((
                r - corner + corner * a.sin(),
                wall + corner - corner * a.cos(),
            ));
        }
        // Round passage from the slope to the neck.
        let bend = 0.6 * neck;
        for i in 0..=steps {
            let a = lean * (1.0 - f64::from(i) / f64::from(steps));
            inner.push((
                neck + bend * (1.0 - a.cos()),
                shoulder + bend * (lean.sin() - a.sin()) - bend * lean.sin(),
            ));
        }
        inner.push((neck, high));
        Self { inner, wall }
    }

    /// Radius of the inner face at the height `y`, on the lower branch.
    pub(super) fn radius(&self, y: f64) -> f64 {
        for w in self.inner.windows(2) {
            if w[0].1 < y && w[1].1 >= y {
                return w[0].0 + (w[1].0 - w[0].0) * (y - w[0].1) / (w[1].1 - w[0].1);
            }
        }
        0.0
    }

    /// Inner face between two heights.
    fn between(&self, lo: f64, hi: f64) -> Vec<(f64, f64)> {
        let mut out: Vec<(f64, f64)> = Vec::new();
        for (i, w) in self.inner.windows(2).enumerate() {
            let (a, b) = (w[0], w[1]);
            let at = |y: f64| {
                let t = if b.1 == a.1 {
                    0.0
                } else {
                    (y - a.1) / (b.1 - a.1)
                };
                (a.0 + (b.0 - a.0) * t, y)
            };
            if i == 0 && a.1 >= lo {
                out.push(a);
            }
            if a.1 < lo && b.1 > lo {
                out.push(at(lo));
            }
            if b.1 > hi {
                if a.1 <= hi {
                    out.push(at(hi));
                }
                break;
            }
            if b.1 >= lo {
                out.push(b);
            }
        }
        out.dedup_by(|a, b| (a.0 - b.0).abs() + (a.1 - b.1).abs() < 1e-9);
        out
    }

    fn outer(&self) -> Vec<(f64, f64)> {
        let p = &self.inner;
        let n = p.len();
        let way = |a: (f64, f64), b: (f64, f64)| {
            let l = (b.0 - a.0).hypot(b.1 - a.1).max(1e-12);
            ((b.1 - a.1) / l, -(b.0 - a.0) / l)
        };
        (0..n)
            .map(|i| {
                let a = way(p[i.max(1) - 1], p[i.max(1)]);
                let b = way(p[i.min(n - 2)], p[i.min(n - 2) + 1]);
                let s = (a.0 + b.0, a.1 + b.1);
                let l = s.0.hypot(s.1).max(1e-9);
                let r = if p[i].0 == 0.0 {
                    0.0
                } else {
                    p[i].0 + self.wall * s.0 / l
                };
                (r, p[i].1 + self.wall * s.1 / l)
            })
            .collect()
    }

    /// Glass and fluids. The fluids touch the glass and each other without a layer of air between them; the
    /// uppermost one climbs the wall. `holes` tells where other things pierce the surface at the top.
    pub(super) fn filled(
        &self,
        layers: &[Layer],
        holes: Option<Holes>,
    ) -> Result<Vec<Primitive>, String> {
        const SIDES: usize = 144;
        let glass = still("N-BK7")?;
        let closed = self.inner.last().is_some_and(|p| p.0 == 0.0);
        let mut parts = Vec::new();
        let mut from = f64::NEG_INFINITY;
        let count = layers.len();
        for (i, layer) in layers.iter().enumerate() {
            let last = i + 1 == count;
            let full = layer.top == f64::INFINITY;
            let climbs = last && !full;
            let edge = if climbs {
                layer.top + CLIMB.1
            } else {
                layer.top
            };
            let wet = self.between(from, edge);
            if wet.len() > 1 {
                parts.push(Surf::lathe(&wet, SIDES).round(clear(
                    plain(layer.index),
                    Some(glass.clone()),
                    layer.medium.clone(),
                ))?);
            }
            from = edge;
            if full {
                break;
            }
            let r = self.radius(edge);
            let profile: Vec<(f64, f64)> = (0..=60)
                .map(|k| {
                    let t = f64::from(k) / 60.0;
                    let q = r * (1.0 - t * t);
                    let up = if climbs {
                        CLIMB.1 * (-(r - q) / CLIMB.0).exp()
                    } else {
                        0.0
                    };
                    (q, layer.top + up)
                })
                .collect();
            let face = Surf::lathe(&profile, SIDES);
            let above = layers.get(i + 1);
            let m = between(
                clear(
                    plain(layer.index),
                    above.map(|l| plain(l.index)),
                    layer.medium.clone(),
                ),
                above.and_then(|l| l.medium.clone()),
            );
            parts.push(match holes {
                Some(h) if climbs => pierced(face, r, h, m)?,
                _ => face.round(m)?,
            });
        }
        // Glass: its inner face is bare only above the fluids.
        let outer = self.outer();
        let mut shell = outer.clone();
        if !closed {
            let (a, b) = (outer[outer.len() - 1], self.inner[self.inner.len() - 1]);
            for i in 1..8 {
                let (s, c) = (PI * f64::from(i) / 8.0).sin_cos();
                shell.push((
                    0.5 * (a.0 + b.0) + 0.5 * (a.0 - b.0) * c,
                    b.1 + 0.5 * self.wall * s,
                ));
            }
        }
        let mut faces = vec![shell];
        let mut dry = if from.is_infinite() && count > 0 {
            Vec::new()
        } else {
            self.between(from, f64::INFINITY)
        };
        dry.reverse();
        if dry.len() > 1 {
            faces.push(dry);
        }
        let shell = joined(faces.iter().map(|f| Surf::lathe(f, SIDES)).collect())?;
        parts.push(Primitive::new(shell, clear(glass, None, None)));
        Ok(parts)
    }
}

/// Level face of the radius `r` without the places that `holes` names.
pub(super) fn pierced(s: Surf, r: f64, holes: Holes, m: Material) -> Result<Primitive, String> {
    const N: usize = 1600;
    let texels = (0..N * N)
        .into_par_iter()
        .map(|i| {
            let at = |k: usize| 1.02 * r * (2.0 * (k as f64 + 0.5) / N as f64 - 1.0);
            let open = holes(at(i % N), at(i / N));
            [1.0, 1.0, 1.0, if open { 0.0 } else { 1.0 }]
        })
        .collect();
    let place = |i: u32| {
        let p = s.v[i as usize];
        [p.x, p.z].map(|x| (0.5 + 0.5 * x / (1.02 * r)) as f32)
    };
    let placement = Placement {
        image: Arc::new(Image::new(N, N, texels).ok_or("mask")?),
        uvs: Arc::new(s.t.iter().map(|t| t.map(place)).collect()),
        transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        wrap: [Wrap::Clamp; 2],
    };
    Ok(s.round(m)?.masked(Mask {
        placement,
        channel: 3,
        min: 0.5,
        max: 2.0,
    }))
}

// ---------------------------------------------------------------- printed faces

/// Smooth paint or plastic of the colour `c`.
pub(super) fn paint(c: [f64; 3], alpha: f64) -> Result<Material, String> {
    crate::surfaces::coat(rgb::reflectance(c), "N-BK7", Vec::new(), alpha)
}

/// Nearly white ground that takes its colour from a picture: a little uneven over the length `size`, with a
/// face of the index `index` and the roughness `alpha`, and hills of the height `relief` over that length.
pub(super) fn canvas(
    size: f64,
    index: f64,
    alpha: f64,
    relief: f64,
    seed: u32,
) -> Result<Material, String> {
    Kit {
        tones: vec![rgb::reflectance([0.8; 3]), rgb::reflectance([0.995; 3])],
        tone: grain(0.6, (0.0, 1.0), vec![fractal([size; 3], 5, 0.5, seed)]),
        index,
        alpha: grain(
            alpha,
            (0.02, 0.9),
            vec![fractal([size; 3], 3, 0.2 * alpha, seed + 1)],
        ),
        relief: (relief > 0.0).then(|| {
            grain(
                0.0,
                (-1.0, 1.0),
                vec![fractal([size; 3], 5, relief, seed + 2)],
            )
        }),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Surface that takes the colours of a picture with `n` texels, `pixel(u, w)` over the unit square; `at`
/// gives the place of a point of the surface on it.
pub(super) fn pictured(
    s: Surf,
    n: [usize; 2],
    pixel: impl Fn(f64, f64) -> [f64; 3] + Sync,
    at: impl Fn(V) -> [f64; 2],
    m: Material,
) -> Result<Primitive, String> {
    let texels = (0..n[0] * n[1])
        .into_par_iter()
        .map(|i| {
            let c = pixel(
                ((i % n[0]) as f64 + 0.5) / n[0] as f64,
                ((i / n[0]) as f64 + 0.5) / n[1] as f64,
            );
            [c[0] as f32, c[1] as f32, c[2] as f32, 1.0]
        })
        .collect();
    let basis: [Spectrum; 3] = std::array::from_fn(|k| rgb::sampled(|l| rgb::basis_at(l)[k]));
    let place = |i: u32| at(s.v[i as usize]).map(|x| x as f32);
    let map = SpectralMap {
        placement: Placement {
            image: Arc::new(Image::new(n[0], n[1], texels).ok_or("image")?),
            uvs: Arc::new(s.t.iter().map(|t| t.map(place)).collect()),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        },
        basis: Arc::new(basis),
    };
    s.round(m.with_reflectance_map(map))
}

/// Strokes of a sign, in a box 0.6 wide and 1 high.
fn strokes(c: char) -> Vec<Vec<(f64, f64)>> {
    let arc = |x: f64, y: f64, rx: f64, ry: f64, from: f64, to: f64| -> Vec<(f64, f64)> {
        (0..=14)
            .map(|i| {
                let a = (from + (to - from) * f64::from(i) / 14.0).to_radians();
                (x + rx * a.cos(), y + ry * a.sin())
            })
            .collect()
    };
    match c {
        '0' => vec![arc(0.3, 0.5, 0.26, 0.5, 0.0, 360.0)],
        '1' => vec![vec![(0.12, 0.8), (0.34, 1.0), (0.34, 0.0)]],
        '2' => {
            let mut a = arc(0.3, 0.73, 0.26, 0.27, 170.0, -30.0);
            a.extend([(0.04, 0.0), (0.58, 0.0)]);
            vec![a]
        }
        '3' => vec![
            arc(0.28, 0.76, 0.24, 0.24, 150.0, -90.0),
            arc(0.28, 0.26, 0.28, 0.26, 90.0, -150.0),
        ],
        '4' => vec![vec![(0.44, 0.0), (0.44, 1.0), (0.02, 0.3), (0.6, 0.3)]],
        '5' => {
            let mut a = vec![(0.54, 1.0), (0.1, 1.0), (0.06, 0.55)];
            a.extend(arc(0.28, 0.32, 0.28, 0.32, 120.0, -150.0));
            vec![a]
        }
        '6' => vec![
            arc(0.3, 0.3, 0.26, 0.3, 0.0, 360.0),
            vec![(0.05, 0.36), (0.14, 0.72), (0.44, 1.0)],
        ],
        '7' => vec![vec![(0.03, 1.0), (0.57, 1.0), (0.2, 0.0)]],
        '8' => vec![
            arc(0.3, 0.76, 0.22, 0.24, 0.0, 360.0),
            arc(0.3, 0.26, 0.27, 0.26, 0.0, 360.0),
        ],
        '9' => vec![
            arc(0.3, 0.7, 0.26, 0.3, 0.0, 360.0),
            vec![(0.55, 0.64), (0.46, 0.28), (0.16, 0.0)],
        ],
        '-' => vec![vec![(0.08, 0.5), (0.52, 0.5)]],
        '°' => vec![arc(0.3, 0.86, 0.14, 0.14, 0.0, 360.0)],
        'C' => vec![arc(0.34, 0.5, 0.3, 0.5, 50.0, 310.0)],
        _ => Vec::new(),
    }
}

/// Written sign or number, ready to be asked for its ink.
pub(super) struct Word {
    lines: Vec<[(f64, f64); 2]>,
    high: f64,
    half: f64,
}

impl Word {
    /// `words` in letters `high` tall.
    pub(super) fn new(words: &str, high: f64) -> Self {
        let mut lines = Vec::new();
        let n = words.chars().count() as f64;
        for (i, c) in words.chars().enumerate() {
            let x = 0.8 * i as f64 - 0.4 * n + 0.1;
            for s in strokes(c) {
                lines.extend(
                    s.windows(2)
                        .map(|w| [(w[0].0 + x, w[0].1 - 0.5), (w[1].0 + x, w[1].1 - 0.5)]),
                );
            }
        }
        Self {
            lines,
            high,
            half: 0.4 * n * high + 0.2 * high,
        }
    }

    /// Whether there is ink at `(x, y)` from the middle of the word.
    pub(super) fn ink(&self, x: f64, y: f64) -> bool {
        if x.abs() > self.half || y.abs() > self.high {
            return false;
        }
        let (x, y) = (x / self.high, y / self.high);
        self.lines.iter().any(|[a, b]| {
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let t = (((x - a.0) * dx + (y - a.1) * dy) / (dx * dx + dy * dy).max(1e-12))
                .clamp(0.0, 1.0);
            (x - a.0 - t * dx).hypot(y - a.1 - t * dy) < 0.075
        })
    }
}

// ---------------------------------------------------------------- thermometer

/// Glass thermometer that stands upright: a solid rod with a white strip at its back, a red thread and a bulb.
pub(super) struct Stem {
    /// Lowest point, m.
    pub(super) foot: V,
    /// Length, m.
    pub(super) long: f64,
    /// Temperature shown, °C.
    pub(super) reading: f64,
    /// Ends of the scale, °C.
    pub(super) range: (f64, f64),
    /// Height above the foot where the scale begins and ends, m.
    pub(super) scale: (f64, f64),
    /// Direction from which it is read, turned from `+z` about `y`.
    pub(super) turn: f64,
}

/// Radius of the rod, m.
pub(super) const STEM: f64 = 0.0032;

impl Stem {
    /// Height of the end of the thread above the foot, m.
    ///
    /// Terms: PH-06-010
    pub(super) fn mark(&self, celsius: f64) -> f64 {
        let t = (celsius - self.range.0) / (self.range.1 - self.range.0);
        self.scale.0 + (self.scale.1 - self.scale.0) * t
    }

    /// Whether the rod stands at `(x, z)`.
    pub(super) fn covers(&self, x: f64, z: f64) -> bool {
        (x - self.foot.x).hypot(z - self.foot.z) < STEM
    }

    /// The parts; `wet` is the level and the liquid that the foot stands in.
    pub(super) fn parts(&self, wet: Option<(f64, f64)>) -> Result<Vec<Primitive>, String> {
        let (r, round) = (STEM, 0.0030);
        let mut line: Vec<(f64, f64)> = (0..=10)
            .map(|i| {
                let (s, c) = (0.5 * PI * f64::from(i) / 10.0).sin_cos();
                (if i == 0 { 0.0 } else { r * s }, round * (1.0 - c))
            })
            .collect();
        line.push((r, 0.5 * self.long));
        line.extend((0..=10).map(|i| {
            let (s, c) = (0.5 * PI * f64::from(i) / 10.0).sin_cos();
            (
                if i == 10 { 0.0 } else { r * c },
                self.long - round * (1.0 - s),
            )
        }));
        let rod = put(Surf::lathe(&line, 48), 0.0, self.foot);
        let glass = still("N-BK7")?;
        let mut parts = Vec::new();
        match wet {
            None => parts.push(rod.round(clear(glass, None, None))?),
            Some((level, index)) => {
                let [below, above] = sliced(rod, level)?;
                if let Some(m) = below {
                    parts.push(Primitive::new(
                        m,
                        clear(glass.clone(), Some(plain(index)), None),
                    ));
                }
                if let Some(m) = above {
                    parts.push(Primitive::new(m, clear(glass, None, None)));
                }
            }
        }
        // The liquid is dyed alcohol.
        let red = paint([0.62, 0.012, 0.012], 0.05)?;
        let top = self.mark(self.reading).clamp(0.012, self.long - 0.006);
        let thread = Surf::tube(
            &[v(0.0, 0.009, 0.0), v(0.0, 0.5 * top, 0.0), v(0.0, top, 0.0)],
            14,
            |_| 0.00042,
        );
        let bulb = ball(v(0.0, 0.0068, 0.0), v(0.0021, 0.0050, 0.0021), 14);
        for s in [thread, bulb] {
            parts.push(put(s, 0.0, self.foot).round(red.clone())?);
        }
        // White strip with the scale.
        let (lo, hi) = (0.016, self.long - 0.006);
        let half = 1.15;
        let q = 0.74 * r;
        let strip = Surf::grid(24, 1, false, |a, b| {
            let (s, c) = (half * (1.0 - 2.0 * a)).sin_cos();
            v(-q * s, lo + (hi - lo) * b, -q * c)
        });
        let wide = 2.0 * half * q;
        let step = if self.range.1 - self.range.0 > 60.0 {
            10.0
        } else {
            5.0
        };
        let marks: Vec<(f64, Word)> = (0..)
            .map(|i| (self.range.0 / step).ceil() * step + step * f64::from(i))
            .take_while(|t| *t <= self.range.1 + 1e-9)
            .map(|t| (t, Word::new(&format!("{t:.0}"), 0.0015)))
            .collect();
        let foot = self.foot;
        let turn = self.turn;
        let degree = (self.scale.1 - self.scale.0) / (self.range.1 - self.range.0);
        let strip = pictured(
            put(strip, turn, foot),
            [160, 6000],
            |a, b| {
                let (x, y) = ((a - 0.5) * wide, lo + (hi - lo) * b);
                let t = self.range.0 + (y - self.scale.0) / degree;
                let near = t.round();
                let mut c = [0.86, 0.86, 0.83];
                if t > self.range.0 - 0.5 && t < self.range.1 + 0.5 {
                    let long = if (near % step).abs() < 0.1 {
                        0.62
                    } else if (near % 5.0).abs() < 0.1 {
                        0.42
                    } else {
                        0.28
                    };
                    if (t - near).abs() * degree < 0.00011 && x > 0.0 && x < 0.5 * long * wide {
                        c = [0.03; 3];
                    }
                    if marks
                        .iter()
                        .any(|(t, w)| w.ink(x + 0.25 * wide, y - self.mark(*t)))
                    {
                        c = [0.03; 3];
                    }
                }
                c
            },
            |p| {
                let p = p - foot;
                let (s, c) = turn.sin_cos();
                let (x, z) = (p.x * c - p.z * s, p.x * s + p.z * c);
                [0.5 + x.atan2(-z) / (2.0 * half), (p.y - lo) / (hi - lo)]
            },
            Material::lambertian(crate::flat(0.92)),
        )?;
        parts.push(strip);
        Ok(parts)
    }
}

/// Gas burner of the catalogue on a heavy foot at `at`; its mouth is 9 cm above.
pub(super) fn burner(cx: &Cx, at: V) -> Result<Parts, String> {
    let mut parts = crate::find("gas_burner")
        .ok_or("no such entry")?
        .build(cx.params, &[], 0.0)?;
    // The bent light of its hot gas would need the air of the scene.
    parts.benders.clear();
    parts.sources.clear();
    parts.obstacles.clear();
    let foot = [
        (0.0, 0.0),
        (0.040, 0.0),
        (0.042, 0.002),
        (0.042, 0.008),
        (0.036, 0.012),
        (0.018, 0.016),
        (0.013, 0.022),
        (0.012, 0.030),
        (0.0085, 0.031),
    ];
    parts
        .primitives
        .push(Surf::lathe(&foot, 96).round(crate::stuff::glaze(
            [0.05, 0.055, 0.06],
            0.35,
            302,
        )?)?);
    let hose: Vec<V> = (0..=50)
        .map(|i| {
            let t = f64::from(i) / 50.0;
            v(
                -0.010 - 0.50 * t,
                0.022 - 0.0165 * smooth(0.05, 0.3, t),
                -0.10 * t * t + 0.02 * (6.0 * t).sin() * t,
            )
        })
        .collect();
    parts
        .primitives
        .push(Surf::tube(&hose, 24, |_| 0.0055).round(paint([0.33, 0.085, 0.035], 0.35)?)?);
    parts.placed(&crate::Placement {
        position: at,
        ..crate::Placement::default()
    })
}

// ---------------------------------------------------------------- light and place

/// Spectral radiance of daylight-white light (D65) with the luminance `nits` (cd/m²), W m⁻² sr⁻¹ m⁻¹.
pub(super) fn white(nits: f64) -> Spectrum {
    let y: f64 = (360..=830)
        .map(|nm| {
            let l = Length::new(f64::from(nm) * 1e-9);
            683.0 * rgb::d65(l) * echo_core::spectral::cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum();
    rgb::sampled(|l| nits * rgb::d65(l) / y)
}

/// Shining parallelogram around `c` with the half sides `a` and `b`; it shines along `a × b`.
pub(super) fn panel(c: V, a: V, b: V, light: Spectrum) -> Result<Primitive, String> {
    Surf::grid(1, 1, false, |u, w| {
        c + a * (2.0 * u - 1.0) + b * (2.0 * w - 1.0)
    })
    .with(Material::lambertian(crate::flat(0.8)).with_emission_spectrum(light))
}

/// Surroundings of small things.
pub(super) struct Desk {
    /// Boards of the table.
    pub(super) wood: Material,
    /// Paint of the wall behind.
    pub(super) wall: [f64; 3],
    /// Distance of the wall behind the origin, m.
    pub(super) back: f64,
    /// Luminance of the window at the left and of the ceiling, cd/m².
    pub(super) nits: (f64, f64),
}

impl Desk {
    pub(super) fn new() -> Result<Self, String> {
        Ok(Self {
            wood: crate::stuff::oak(0.35, 301)?,
            wall: [0.42, 0.42, 0.40],
            back: 0.9,
            nits: (3000.0, 1100.0),
        })
    }

    /// Table with its top at `y = 0` by a large soft window: light that has to find its way through glass and
    /// water comes from a wide face here. The window has a cross of bars, that shows in reflections.
    pub(super) fn around(self, cx: &Cx, mut parts: Parts) -> Result<Parts, String> {
        if cx.get("backdrop") < 0.5 {
            return Ok(parts);
        }
        let rng = Rng::new(17, 0x57A6);
        let z = -self.back;
        let (meshes, copies) = crate::places::boards(
            &rng,
            1,
            ([-1.1, z + 0.12], [1.1, 0.7]),
            0.0,
            (0.145, 9.0, 0.03),
        )?;
        let mut wall = Surf::cuboid(v(-3.0, -1.0, z - 0.1), v(3.0, 2.6, z));
        wall.add(Surf::cuboid(v(2.4, -1.0, z), v(2.5, 2.6, 2.5)));
        wall.add(Surf::cuboid(v(-3.0, -1.0, z), v(3.0, -0.9, 2.5)));
        let mut bars = Surf::default();
        for (y, w) in [(0.60, 0.022), (1.15, 0.022)] {
            bars.add(Surf::cuboid(v(-1.47, y - w, -0.85), v(-1.42, y + w, 1.05)));
        }
        for c in [-0.22, 0.42] {
            bars.add(Surf::cuboid(
                v(-1.47, 0.18, c - 0.022),
                v(-1.42, 1.72, c + 0.022),
            ));
        }
        parts.primitives.extend([
            herd(meshes, copies, self.wood)?,
            wall.with(crate::stuff::plaster(self.wall, 18)?)?,
            bars.with(crate::surfaces::matte([0.6, 0.59, 0.56]))?,
            panel(
                v(-1.5, 0.95, 0.1),
                v(0.0, 0.0, -0.95),
                v(-0.02, 0.77, 0.0),
                white(self.nits.0),
            )?,
            panel(
                v(0.0, 2.2, 0.4),
                v(0.0, 0.0, 1.8),
                v(2.0, 0.0, 0.0),
                white(self.nits.1),
            )?,
        ]);
        Ok(parts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_filled_beaker_leaves_no_gap() {
        let b = Vessel::beaker(0.03, 0.10, 0.002, 0.005);
        // The inner face below the level, and the rest, add up to the whole.
        let low = b.between(f64::NEG_INFINITY, 0.05);
        let high = b.between(0.05, f64::INFINITY);
        assert_eq!(low.last(), high.first());
        assert!((b.radius(0.05) - 0.03).abs() < 1e-12);
        let out = b.outer();
        assert!((out[out.len() - 1].0 - 0.032).abs() < 1e-9 && out[0].1.abs() < 1e-9);
    }

    #[test]
    fn a_copy_without_a_place_is_refused() {
        let one = |x: f64, scale: f64| {
            let s = crate::places::shared(ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 6), true);
            let c = HerdCopy {
                mesh: 0,
                rotation: crate::places::upright(v(0.0, 1.0, 0.0), 0.0),
                scale,
                position: v(x, 0.0, 0.0),
            };
            herd(
                vec![s.expect("ball")],
                vec![c],
                crate::surfaces::matte([0.5; 3]),
            )
        };
        assert!(one(0.0, 1.0).is_ok());
        assert!(one(f64::NAN, 1.0).is_err() && one(0.0, f64::NAN).is_err());
        assert!(one(f64::INFINITY, 1.0).is_err());
    }

    #[test]
    fn a_cut_ball_keeps_its_area() {
        let s = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 60);
        let area = |m: &Mesh| {
            let m = m.mesh();
            m.triangles
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|i| m.vertices[i as usize]);
                    0.5 * (b - a).cross(c - a).norm()
                })
                .sum::<f64>()
        };
        let [a, b] = sliced(s, 0.4).unwrap();
        // Archimedes: the area of a zone is 2πR times its height.
        assert!((area(&b.unwrap()) / (2.0 * PI * 0.6) - 1.0).abs() < 2e-3);
        assert!((area(&a.unwrap()) / (2.0 * PI * 1.4) - 1.0).abs() < 2e-3);
    }

    #[test]
    fn a_thread_ends_at_its_mark() {
        let s = Stem {
            foot: v(0.0, 0.0, 0.0),
            long: 0.2,
            reading: 0.0,
            range: (-10.0, 50.0),
            scale: (0.03, 0.18),
            turn: 0.0,
        };
        assert!((s.mark(20.0) - 0.105).abs() < 1e-12);
    }
}
