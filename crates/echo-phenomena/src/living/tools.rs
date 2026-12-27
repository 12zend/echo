//! Parts that the living things share: painted sheets, bodies from implicit shapes, skin and leaves.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use echo_body::skin_optics::optics::SkinState;
use echo_core::spectral::Spectrum;
use echo_core::units::Length;
use echo_light::integrator::extended::grain::{Grain, Term};
use echo_light::integrator::texture::{Image, Mask, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_optmat::dispersion::Glass;
use rayon::prelude::*;

use crate::rgb;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{Kit, fractal, grain};

pub(super) const SEED: crate::Input = crate::input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(super) fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

pub(super) fn mix(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

pub(super) fn times(a: [f64; 3], k: f64) -> [f64; 3] {
    a.map(|x| x * k)
}

pub(super) fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bell of the width `w` around `m`.
pub(super) fn bell(x: f64, m: f64, w: f64) -> f64 {
    (-((x - m) / w).powi(2)).exp()
}

/// Picture of `n` texels from a colour (and whether there is anything) over the unit square.
pub(super) fn image(
    n: [usize; 2],
    f: impl Fn(f64, f64) -> [f64; 4] + Sync,
) -> Result<Arc<Image>, String> {
    let texels = (0..n[0] * n[1])
        .into_par_iter()
        .map(|i| {
            let at = |i: usize, n: usize| (i as f64 + 0.5) / n as f64;
            f(at(i % n[0], n[0]), at(i / n[0], n[1])).map(|x| x.clamp(0.0, 1.0) as f32)
        })
        .collect();
    Ok(Arc::new(Image::new(n[0], n[1], texels).ok_or("image")?))
}

/// The same without holes.
pub(super) fn picture(
    n: [usize; 2],
    f: impl Fn(f64, f64) -> [f64; 3] + Sync,
) -> Result<Arc<Image>, String> {
    image(n, |a, b| {
        let c = f(a, b);
        [c[0], c[1], c[2], 1.0]
    })
}

pub(super) fn basis() -> Arc<[Spectrum; 3]> {
    static BASIS: OnceLock<Arc<[Spectrum; 3]>> = OnceLock::new();
    BASIS
        .get_or_init(|| {
            Arc::new(std::array::from_fn(|k| {
                rgb::sampled(|l| rgb::basis_at(l)[k])
            }))
        })
        .clone()
}

/// Sheets with places on a picture.
#[derive(Default)]
pub(super) struct Sheets {
    pub(super) s: Surf,
    uvs: Vec<[[f32; 2]; 3]>,
}

impl Sheets {
    /// Adds the sheet `f(u, w)` of `n` cells that shows the part `part` (corner and size) of the picture.
    pub(super) fn add(
        &mut self,
        n: [usize; 2],
        part: [f64; 4],
        f: impl Fn(f64, f64) -> V,
    ) -> &mut Self {
        let g = Surf::grid(n[0], n[1], false, f);
        let place = |i: u32| {
            let i = i as usize;
            let (a, b) = (
                (i % (n[0] + 1)) as f64 / n[0] as f64,
                (i / (n[0] + 1)) as f64 / n[1] as f64,
            );
            [
                (part[0] + part[2] * a) as f32,
                (part[1] + part[3] * b) as f32,
            ]
        };
        self.uvs.extend(g.t.iter().map(|t| t.map(place)));
        self.s.add(g);
        self
    }

    /// Surface with the picture on it. `cut` removes what the picture leaves empty.
    pub(super) fn made(
        self,
        image: &Arc<Image>,
        material: Material,
        cut: bool,
    ) -> Result<Primitive, String> {
        let placement = Placement {
            image: image.clone(),
            uvs: Arc::new(self.uvs),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        };
        let map = SpectralMap {
            placement: placement.clone(),
            basis: basis(),
        };
        let p = Primitive::new(self.s.mesh(true)?, material.with_reflectance_map(map));
        Ok(if cut {
            p.masked(Mask {
                placement,
                channel: 3,
                min: 0.5,
                max: 2.0,
            })
        } else {
            p
        })
    }
}

/// The whole picture.
pub(super) const ALL: [f64; 4] = [0.0, 0.0, 1.0, 1.0];

/// One sheet with a picture of its own.
pub(super) fn sheet(
    n: [usize; 2],
    f: impl Fn(f64, f64) -> V,
    pixels: [usize; 2],
    colour: impl Fn(f64, f64) -> [f64; 3] + Sync,
    material: Material,
) -> Result<Primitive, String> {
    let mut s = Sheets::default();
    s.add(n, ALL, f);
    s.made(&picture(pixels, colour)?, material, false)
}

/// Sheet that gives off the light `lamp` in the colours of a picture.
pub(super) fn glowing(
    n: [usize; 2],
    f: impl Fn(f64, f64) -> V,
    pixels: [usize; 2],
    colour: impl Fn(f64, f64) -> [f64; 3] + Sync,
    lamp: Spectrum,
) -> Result<Primitive, String> {
    let mut s = Sheets::default();
    s.add(n, ALL, f);
    let map = SpectralMap {
        placement: Placement {
            image: picture(pixels, colour)?,
            uvs: Arc::new(s.uvs),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        },
        basis: basis(),
    };
    let m = Material::lambertian(crate::flat(0.0))
        .with_emission_spectrum(lamp)
        .with_emission_map(map);
    Ok(Primitive::new(s.s.mesh(false)?, m))
}

/// Any surface with the picture `colour` thrown on it along z: `lo..hi` in x and y is the unit square.
pub(super) fn projected(
    s: Surf,
    (lo, hi): (V, V),
    pixels: [usize; 2],
    colour: impl Fn(f64, f64) -> [f64; 3] + Sync,
    material: Material,
) -> Result<Primitive, String> {
    let at = |p: V| [(p.x - lo.x) / (hi.x - lo.x), (p.y - lo.y) / (hi.y - lo.y)];
    let place = |i: u32| at(s.v[i as usize]).map(|x| x as f32);
    let uvs = s.t.iter().map(|t| t.map(place)).collect();
    let image = picture(pixels, |a, b| {
        colour(lo.x + (hi.x - lo.x) * a, lo.y + (hi.y - lo.y) * b)
    })?;
    Sheets { s, uvs }.made(&image, material, false)
}

/// Any surface whose points have a place `at` on a chart of colours over the unit square.
pub(super) fn charted(
    s: Surf,
    at: &[[f64; 2]],
    chart: impl Fn(f64, f64) -> [f64; 3] + Sync,
    material: Material,
) -> Result<Primitive, String> {
    const N: [usize; 2] = [256, 128];
    let q = |x: f64, n: usize| (x * n as f64 - 0.5) / (n - 1) as f64;
    let image = picture(N, |a, b| chart(q(a, N[0]), q(b, N[1])))?;
    let place = |i: u32| -> [f32; 2] {
        let p = at[i as usize];
        std::array::from_fn(|k| {
            ((p[k].clamp(0.0, 1.0) * (N[k] - 1) as f64 + 0.5) / N[k] as f64) as f32
        })
    };
    let uvs = s.t.iter().map(|t| t.map(place)).collect();
    Sheets { s, uvs }.made(&image, material, false)
}

/// Nearly white ground that a picture colours. `vary` is how much its brightness changes over `size` (m).
pub(super) fn ground(
    vary: f64,
    size: f64,
    index: f64,
    alpha: Grain,
    relief: Vec<Term>,
    seed: u32,
) -> Kit {
    Kit {
        tones: vec![
            rgb::reflectance([1.0 - vary; 3]),
            rgb::reflectance([0.995; 3]),
        ],
        tone: grain(0.6, (0.0, 1.0), vec![fractal([size; 3], 4, 0.5, seed)]),
        index,
        alpha,
        relief: (!relief.is_empty()).then(|| grain(0.0, (-1.0, 1.0), relief)),
        through: 0.0,
        lying: false,
    }
}

/// Leaf or petal coloured by a picture; `through` of the diffuse light leaves at the back.
pub(super) fn blade_ground(
    alpha: f64,
    relief: f64,
    through: f64,
    seed: u32,
) -> Result<Material, String> {
    let mut k = ground(
        0.12,
        0.006,
        1.42,
        grain(
            alpha,
            (0.1, 0.8),
            vec![fractal([0.01; 3], 3, 0.25 * alpha, seed + 1)],
        ),
        vec![fractal([0.004; 3], 3, relief, seed + 2)],
        seed,
    );
    k.through = through;
    k.made()
}

/// Surface `f = 0` of the body `f > 0` in the box `lo..hi` with cells of the side `h`: one point in each
/// cell that the surface crosses, at the mean of the crossings of its edges (surface nets, Gibson 1998).
pub(super) fn iso(lo: V, hi: V, h: f64, f: impl Fn(V) -> f64 + Sync) -> Surf {
    let n = [hi.x - lo.x, hi.y - lo.y, hi.z - lo.z].map(|s| (s / h).ceil().max(1.0) as usize + 1);
    let at = |i: usize, j: usize, k: usize| (k * n[1] + j) * n[0] + i;
    let node = |i: usize, j: usize, k: usize| lo + v(i as f64, j as f64, k as f64) * h;
    let mut values = vec![0f32; n[0] * n[1] * n[2]];
    values
        .par_chunks_mut(n[0] * n[1])
        .enumerate()
        .for_each(|(k, slab)| {
            for (q, x) in slab.iter_mut().enumerate() {
                let y = f(node(q % n[0], q / n[0], k)) / h;
                *x = if y == 0.0 { 1e-6 } else { y as f32 };
            }
        });
    let cells: Vec<(usize, V)> = (0..n[2] - 1)
        .into_par_iter()
        .flat_map_iter(|k| {
            let values = &values;
            (0..n[1] - 1).flat_map(move |j| {
                (0..n[0] - 1).filter_map(move |i| {
                    let c: [f32; 8] = std::array::from_fn(|b| {
                        values[at(i + (b & 1), j + (b >> 1 & 1), k + (b >> 2 & 1))]
                    });
                    let inside = c.iter().filter(|x| **x > 0.0).count();
                    if inside == 0 || inside == 8 {
                        return None;
                    }
                    let (mut sum, mut all) = (v(0.0, 0.0, 0.0), 0.0);
                    for a in 0..8usize {
                        for axis in 0..3 {
                            let b = a | 1 << axis;
                            if b == a || (c[a] > 0.0) == (c[b] > 0.0) {
                                continue;
                            }
                            let mut p = [a & 1, a >> 1 & 1, a >> 2 & 1].map(|x| x as f64);
                            p[axis] = f64::from(c[a] / (c[a] - c[b]));
                            sum = sum + v(p[0], p[1], p[2]);
                            all += 1.0;
                        }
                    }
                    Some((at(i, j, k), node(i, j, k) + sum * (h / all)))
                })
            })
        })
        .collect();
    let mut s = Surf::default();
    let mut index = HashMap::with_capacity(cells.len());
    for (cell, p) in &cells {
        index.insert(*cell, s.v.len() as u32);
        s.v.push(*p);
    }
    let step = [1, n[0], n[0] * n[1]];
    // The list is already in the order of the cells.
    for (cell, _) in cells {
        let c = [cell % n[0], cell / n[0] % n[1], cell / (n[0] * n[1])];
        for axis in 0..3 {
            let (b, d) = ((axis + 1) % 3, (axis + 2) % 3);
            if c[b] == 0 || c[d] == 0 {
                continue;
            }
            let (p, q) = (values[cell] > 0.0, values[cell + step[axis]] > 0.0);
            if p == q {
                continue;
            }
            let ring = [
                cell,
                cell - step[b],
                cell - step[b] - step[d],
                cell - step[d],
            ];
            let Some(r) = ring
                .iter()
                .map(|c| index.get(c).copied())
                .collect::<Option<Vec<u32>>>()
            else {
                continue;
            };
            if p {
                s.push(r[0], r[1], r[2]);
                s.push(r[0], r[2], r[3]);
            } else {
                s.push(r[0], r[2], r[1]);
                s.push(r[0], r[3], r[2]);
            }
        }
    }
    s
}

/// Union of two bodies (positive inside) whose seam is rounded over the length `k`.
pub(super) fn blend(a: f64, b: f64, k: f64) -> f64 {
    let t = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + 0.25 * t * t * k
}

/// The body `a` without `b`, the edge rounded over `k`.
pub(super) fn carve(a: f64, b: f64, k: f64) -> f64 {
    -blend(-a, b, k)
}

/// Depth inside of a round rod from `a` to `b` whose radius goes from `ra` to `rb`.
pub(super) fn rod(p: V, a: V, b: V, ra: f64, rb: f64) -> f64 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.dot(d).max(1e-30)).clamp(0.0, 1.0);
    ra + (rb - ra) * t - (p - a - d * t).norm()
}

/// About the depth inside of an ellipsoid with the half axes `h`.
pub(super) fn egg(p: V, c: V, h: V) -> f64 {
    let q = p - c;
    let a = v(q.x / h.x, q.y / h.y, q.z / h.z).norm();
    let b = v(q.x / (h.x * h.x), q.y / (h.y * h.y), q.z / (h.z * h.z)).norm();
    if b < 1e-12 {
        return h.x.min(h.y).min(h.z);
    }
    a * (1.0 - a) / b
}

/// Colours of skin for any amount of melanin and blood, from [`SkinState`].
///
/// Terms: PH-15-039
pub(super) struct Skin {
    table: Vec<[f64; 3]>,
}

const SKIN: [usize; 3] = [14, 26, 26];

impl Skin {
    pub(super) fn new() -> &'static Self {
        static TABLE: OnceLock<Skin> = OnceLock::new();
        TABLE.get_or_init(|| {
            let [a, b, c] = SKIN;
            let table = (0..a * b * c)
                .into_par_iter()
                .map(|i| {
                    let q = |i: usize, n: usize| i as f64 / (n - 1) as f64;
                    let mut s = SkinState::resting();
                    s.melanin = 8.0 * q(i % a, a).powi(2);
                    s.oxy_hemoglobin = 0.6 * q(i / a % b, b).powi(2);
                    s.deoxy_hemoglobin = 0.6 * q(i / (a * b), c).powi(2);
                    s.linear_srgb().map(|x| x.clamp(0.0, 1.0))
                })
                .collect();
            Skin { table }
        })
    }

    /// Linear sRGB for the melanin (1 is fair) and the share of the volume that is red and blue blood.
    pub(super) fn at(&self, melanin: f64, red: f64, blue: f64) -> [f64; 3] {
        let [a, b, c] = SKIN;
        let cell = |x: f64, n: usize| {
            let x = x.clamp(0.0, 1.0).sqrt() * (n - 1) as f64;
            let i = (x as usize).min(n - 2);
            (i, x - i as f64)
        };
        let (p, q, r) = (
            cell(melanin / 8.0, a),
            cell(red / 0.6, b),
            cell(blue / 0.6, c),
        );
        let mut out = [0.0; 3];
        for k in 0..8 {
            let g = |bit: usize, t: (usize, f64)| {
                if k >> bit & 1 == 1 {
                    (t.0 + 1, t.1)
                } else {
                    (t.0, 1.0 - t.1)
                }
            };
            let (x, y, z) = (g(0, p), g(1, q), g(2, r));
            let c = self.table[x.0 + a * (y.0 + b * z.0)];
            (0..3).for_each(|i| out[i] += c[i] * x.1 * y.1 * z.1);
        }
        out
    }
}

/// Outer layer of the skin with its fine lines, coloured by a picture. `oil` from 0 to 1 makes it shine.
pub(super) fn skin_ground(oil: f64, fine: f64, seed: u32) -> Kit {
    ground(
        0.10,
        0.003,
        1.45,
        grain(
            0.52 - 0.25 * oil,
            (0.15, 0.8),
            vec![fractal([0.004; 3], 3, 0.10, seed + 1)],
        ),
        vec![
            // Furrows cross in all directions, about 0.4 mm apart.
            crate::stuff::term(
                echo_light::integrator::extended::grain::Pattern::Cracks { width: 0.25 },
                0.0009,
                -2.6e-5 * fine,
                seed + 2,
            ),
            fractal([0.0007; 3], 3, 2.2e-5 * fine, seed + 3),
        ],
        seed,
    )
}

/// Leaf from the point `base` along `dir` with the upper side `up`.
pub(super) struct Lamina {
    pub(super) base: V,
    pub(super) dir: V,
    pub(super) up: V,
    pub(super) long: f64,
    /// Half of the widest width.
    pub(super) half: f64,
    /// Angle by which the tip hangs down against the base.
    pub(super) bend: f64,
    /// Slope of the halves against the midrib; positive makes a trough.
    pub(super) fold: f64,
    /// Height of the waves of the edge.
    pub(super) wave: f64,
    pub(super) seed: u64,
}

impl Lamina {
    /// Point at `u` across and `w` along; `width` is the half width over the widest along the leaf.
    pub(super) fn at(&self, u: f64, w: f64, width: impl Fn(f64) -> f64) -> V {
        let b = if self.bend.abs() < 1e-4 {
            1e-4
        } else {
            self.bend
        };
        let side = self.dir.cross(self.up).normalized();
        let up = side.cross(self.dir).normalized();
        let (s, c) = (b * w).sin_cos();
        let mid = self.base + self.dir * (self.long * s / b) + up * (self.long * (c - 1.0) / b);
        let n = up * c + self.dir * s;
        let x = 2.0 * u - 1.0;
        let out = x * self.half * width(w).max(0.0);
        let lift = self.fold * out.abs()
            + self.wave * x * x * noise(self.seed, v(3.0 * w, x.signum(), self.seed as f64), 2);
        mid + side * out + n * lift
    }
}

/// How much of a vein lies at a point of a leaf with a midrib: `u` from −1 to 1 across, `w` along.
pub(super) fn pinnate(u: f64, w: f64, pairs: f64, slant: f64) -> f64 {
    let a = u.abs();
    let rib = (1.0 - a / (0.045 * (1.15 - w))).clamp(0.0, 1.0);
    // Side veins bow towards the tip.
    let x = pairs * (w - slant * a.powf(1.25)) + if u > 0.0 { 0.5 } else { 0.0 };
    let d = (x - x.round()).abs() / pairs;
    let vein = (1.0 - d / (0.0085 * (1.25 - a))).clamp(0.0, 1.0) * f64::from(u8::from(x > 0.2));
    rib.max(0.75 * vein)
}

/// Turned about `y` by `turn` and moved.
pub(super) fn spun(p: V, turn: f64, to: V) -> V {
    let (s, c) = turn.sin_cos();
    to + v(p.x * c + p.z * s, p.y, p.z * c - p.x * s)
}

/// Straight standing direction leaning by `lean` towards the azimuth `a`.
pub(super) fn heading(a: f64, lean: f64) -> V {
    v(lean.sin() * a.cos(), lean.cos(), lean.sin() * a.sin())
}

/// Ball stretched to the half axes `h` around `c`.
pub(super) fn ball(c: V, h: V, n: usize) -> Surf {
    let mut s = Surf::lathe(
        &(0..=n)
            .map(|i| {
                let (s, c) = (PI * (i as f64 / n as f64 - 0.5)).sin_cos();
                (if i % n == 0 { 0.0 } else { c }, s)
            })
            .collect::<Vec<_>>(),
        2 * n,
    );
    s.map(|p| c + v(p.x * h.x, p.y * h.y, p.z * h.z));
    s
}

/// Glass or water with the index at 550 nm for all colours, so that the tracer can follow several wavelengths
/// along one path.
pub(super) fn still(id: &str) -> Result<Glass, String> {
    let n = crate::library::clear(id)?
        .refractive_index(Length::new(550e-9))
        .map_err(text)?;
    Ok(Glass::from_function(id, [0.3, 0.9], move |_| n))
}

/// Boundary of a clear body; `outside` is air when it is not given.
pub(super) fn liquid(inside: Glass, outside: Option<Glass>) -> Material {
    Material::surface(SpectralSurface::Dielectric {
        glass: inside,
        alpha: 0.0,
        exterior: outside,
        scattering: Scattering::Single,
    })
}

/// Face of a bubble seen from the water.
pub(super) fn gas_in_water() -> Result<Material, String> {
    let gas = Glass::from_function("gas", [0.3, 0.9], |_| 1.0003);
    Ok(liquid(gas, Some(still("water")?)))
}
