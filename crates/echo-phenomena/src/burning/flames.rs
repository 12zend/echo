//! Turbulent flames and smoke for the fires of this module, and surroundings that suit them.
//!
//! The size and the speed of a flame come from the laws of fire plumes: Heskestad (1984) for the height,
//! McCaffrey (1979) for the speed, Cetegen & Ahmed (1993) for the rhythm. The folds of the flame are noise
//! that rises with the gas at that speed, so the shapes are stretched and move as the gas does; the single
//! tongue is chance, not a solution of the equations of motion.
//!
//! Terms: PH-12-006, PH-12-009

use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use echo_core::rng::Rng;
use echo_core::spectral::{Spectrum, cie1931_2deg};
use echo_core::units::{Length, Quantity, SpectralRadiance};
use echo_light::integrator::extended::Volume;
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive, PrimitiveShape};
use echo_light::volume::heterogeneous::Lattice;
use rayon::prelude::*;

use crate::air::{PALE, SOOT};
use crate::fields::cloud;
use crate::fire::sooty;
use crate::places::{boards, herd};
use crate::shapes::{Surf, V, v};
use crate::{Cx, flat, phases, rgb, stuff};

pub(super) fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

pub(super) fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Noise from a table of random values, for fields with millions of nodes. Repeats after 64 units.
pub(super) struct Chaos(Vec<f32>);

const SIDE: usize = 64;

/// The table; `seed`s shift the place where it is read.
pub(super) fn chaos() -> &'static Chaos {
    static TABLE: OnceLock<Chaos> = OnceLock::new();
    TABLE.get_or_init(|| {
        let rng = Rng::new(12, 0xF1A3E);
        Chaos(
            (0..SIDE.pow(3) as u32)
                .into_par_iter()
                .map(|i| (2.0 * rng.uniform_f64(i, 0, 0) - 1.0) as f32)
                .collect(),
        )
    })
}

impl Chaos {
    /// Smooth value in `[-1, 1]`.
    pub(super) fn at(&self, p: V) -> f64 {
        let split = |x: f64| {
            let b = x.floor();
            let f = x - b;
            (
                (b as i64).rem_euclid(SIDE as i64) as usize,
                f * f * f * (f * (6.0 * f - 15.0) + 10.0),
            )
        };
        let ((i, a), (j, b), (k, c)) = (split(p.x), split(p.y), split(p.z));
        let next = |i: usize| (i + 1) % SIDE;
        let (ii, jj, kk) = (next(i), next(j), next(k));
        let g = |i: usize, j: usize, k: usize| f64::from(self.0[i + SIDE * (j + SIDE * k)]);
        let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let plane = |k: usize| {
            mix(
                mix(g(i, j, k), g(ii, j, k), a),
                mix(g(i, jj, k), g(ii, jj, k), a),
                b,
            )
        };
        mix(plane(k), plane(kk), c)
    }

    /// Sum of octaves, about `[-1, 1]`. `tall` is how much faster the detail grows along `y`.
    pub(super) fn sum(&self, p: V, octaves: u32, tall: f64) -> f64 {
        let (mut q, mut a, mut sum, mut all) = (p, 1.0, 0.0, 0.0);
        for _ in 0..octaves {
            sum += a * self.at(q);
            all += a;
            a *= 0.55;
            q = v(2.03 * q.x + 7.3, 2.03 * tall * q.y + 3.1, 2.03 * q.z + 11.7);
        }
        // The sum of independent values is narrower than one of them.
        1.4 * sum / all
    }
}

/// Place in the table of the seed `seed`.
pub(super) fn shift(seed: u64) -> V {
    let s = seed as f64;
    v(
        (17.31 * s) % 64.0,
        (29.77 * s + 5.0) % 64.0,
        (41.13 * s + 9.0) % 64.0,
    )
}

/// Height (m) of the flames of `power` W from a fire `wide` m across: Heskestad (1984).
///
/// Terms: PH-12-006
pub(super) fn flame_height(power: f64, wide: f64) -> f64 {
    0.235 * (power * 1e-3).powf(0.4) - 1.02 * wide
}

/// Puffs per second of a fire `wide` m across: `1.5/√D` (Cetegen & Ahmed 1993).
///
/// Terms: PH-12-006
pub(super) fn puffing(wide: f64) -> f64 {
    1.5 / wide.sqrt()
}

/// Speed (m/s) of the gas in the flame at the height `y`: McCaffrey (1979), `6.8 √y`.
pub(super) fn climb(y: f64) -> f64 {
    6.8 * y.max(0.0).sqrt()
}

/// Time that the gas took to the height `y`, `∫ dy/u`.
///
/// Terms: PH-12-006
pub(super) fn age(y: f64) -> f64 {
    2.0 * y.max(0.0).sqrt() / 6.8
}

/// One fire: a bed of the half width `r` with flames `tall` m high.
#[derive(Clone, Copy)]
pub(super) struct Blaze {
    pub(super) r: f64,
    pub(super) tall: f64,
    pub(super) time: f64,
    pub(super) seed: u64,
}

impl Blaze {
    /// Richness of the gas at `p` (feet of the flame at `y = 0`): 0 at the sheet where fuel and air burn,
    /// positive inside. `out` is the distance from the middle of the bed over `r`.
    ///
    /// Terms: PH-12-004, PH-12-006
    pub(super) fn richness(&self, p: V, out: impl Fn(V) -> f64) -> f64 {
        if p.y < 0.0 || p.y > 2.2 * self.tall {
            return -1.0;
        }
        let (c, o) = (chaos(), shift(self.seed));
        let beat = puffing(2.0 * self.r) * 2.0;
        // Eddies as large as the narrower of bed and flame.
        let e = 0.8 * self.r.min(0.5 * self.tall);
        let s = (age(p.y) - self.time) * beat;
        let q = v(p.x / e, s, p.z / e);
        let up = (p.y / self.r).min(2.5) * 0.45;
        let warp = v(c.at(q * 0.7 + o), 0.0, c.at(q * 0.7 + o * 1.7)) * (up * e);
        let p2 = p + warp;
        let h = p.y / self.tall;
        // Air drawn in at the foot narrows the flame.
        let neck = 1.0 + 0.9 * smooth(0.0, 1.6 * self.r, p.y);
        let d = out(p2) * neck;
        let n = c.sum(v(p2.x / e, s, p2.z / e) * 1.3 + o, 4, 1.35);
        (1.0 - h).min(1.0) - d * d + (0.35 + 0.55 * h) * n * 1.5
    }
}

/// Soot (volume share at the most `ppm` parts in a million) and temperature (K) that go with a richness;
/// `h` is the height over that of the flame. Flames are thin sheets of hot soot around cooler gas.
///
/// Terms: PH-12-009
pub(super) fn sheet(rich: f64, h: f64, ppm: f64, hot: f64) -> (f64, f64) {
    if rich <= -0.12 {
        return (0.0, 300.0);
    }
    let skin = (-((rich - 0.10) / 0.10).powi(2)).exp();
    let inside = 0.30 * smooth(0.05, 0.3, rich);
    // Soot needs time to form: the foot is pale. It burns off towards the tips.
    let grown = smooth(0.0, 0.22, h);
    let share = ppm * 1e-6 * (skin + inside) * (0.10 + 0.90 * grown);
    let heat = 1.0 - (((rich - 0.06) / 0.55).abs()).min(1.0);
    let kelvin = hot - 430.0 * (1.0 - heat) - 170.0 * smooth(0.5, 1.6, h);
    (share, kelvin)
}

/// Two fields on the same lattice from one function.
pub(super) fn pair(
    lo: V,
    hi: V,
    n: usize,
    f: impl Fn(V) -> (f64, f64) + Sync,
) -> Result<(Lattice, Lattice), String> {
    let s = hi - lo;
    let h = s.x.max(s.y).max(s.z) / (n - 1) as f64;
    let dims = [s.x, s.y, s.z].map(|a| ((a / h).round() as usize + 1).max(2));
    let both: Vec<(f64, f64)> = (0..dims.iter().product::<usize>())
        .into_par_iter()
        .map(|i| {
            let k = [i % dims[0], i / dims[0] % dims[1], i / (dims[0] * dims[1])];
            f(lo + v(k[0] as f64, k[1] as f64, k[2] as f64) * h)
        })
        .collect();
    let of = |values: Vec<f64>| Lattice::new(lo, Length::new(h), dims, values).map_err(text);
    Ok((
        of(both.iter().map(|b| b.0).collect())?,
        of(both.iter().map(|b| b.1).collect())?,
    ))
}

/// Glowing soot from a function that gives the share and the temperature.
pub(super) fn burning(
    cx: &Cx,
    (lo, hi): (V, V),
    n: usize,
    f: impl Fn(V) -> (f64, f64) + Sync,
) -> Result<Volume, String> {
    let (share, kelvin) = pair(lo, hi, n, f)?;
    sooty(cx, share, kelvin)
}

/// Kinds of smoke.
#[derive(Clone, Copy)]
pub(super) enum Smoke {
    /// From flames.
    Black,
    /// From wood or paper that smoulders, or from wax.
    Pale,
}

/// Smoke of the density `f` (g/m³).
///
/// Terms: PH-12-012, PH-12-034
pub(super) fn smoke(
    kind: Smoke,
    (lo, hi): (V, V),
    n: usize,
    f: impl Fn(V) -> f64 + Sync,
) -> Result<Volume, String> {
    let (extinction, white) = match kind {
        Smoke::Black => SOOT,
        Smoke::Pale => PALE,
    };
    let field = crate::fields::tabulate(lo, hi, n, f)?;
    cloud(
        field,
        flat(extinction * (1.0 - white)),
        flat(extinction * white),
        phases::hg(0.6)?,
    )
}

/// Spectrum of the shape `shape` (nm) with the luminance `nits` (cd/m²).
fn scaled(nits: f64, shape: impl Fn(Length) -> f64) -> Spectrum {
    let y: f64 = (360..=830)
        .map(|nm| {
            let l = Length::new(f64::from(nm) * 1e-9);
            683.0 * shape(l) * cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum();
    rgb::sampled(|l| nits * shape(l) / y)
}

/// Light of a lamp at `kelvin` with the luminance `nits`.
pub(super) fn lamp(cx: &Cx, nits: f64, kelvin: f64) -> Result<Spectrum, String> {
    let k = cx.planck()?;
    let at =
        |l| echo_optmat::emission::planck::spectral_radiance(&k, l, Quantity::new(kelvin)).value();
    Ok(scaled(nits, at))
}

/// Daylight of the linear sRGB tint `c` with the luminance `nits`.
pub(super) fn daylight(nits: f64, c: [f64; 3]) -> Spectrum {
    let tint = rgb::reflectance(c);
    scaled(nits, |l| rgb::d65(l) * tint.eval(l))
}

/// Lamp panel with the middle `at`, that looks to `to`; half sides `half`.
pub(super) fn panel(at: V, to: V, half: f64, light: Spectrum) -> Result<Primitive, String> {
    let n = (to - at).normalized();
    let a = crate::shapes::perpendicular(n);
    let b = n.cross(a);
    Surf::grid(1, 1, false, |u, w| {
        at + a * (half * (2.0 * u - 1.0)) + b * (half * (2.0 * w - 1.0))
    })
    .with(Material::lambertian(flat(0.5)).with_emission_spectrum(light))
}

/// Table of boards in front of a plaster wall, in the light of one shaded lamp of the luminance `nits` that
/// hangs at the upper left.
pub(super) fn desk(
    cx: &Cx,
    nits: f64,
    size: f64,
    wall: [f64; 3],
) -> Result<Vec<Primitive>, String> {
    let rng = Rng::new(31, 0xDE5C);
    let (meshes, copies) = boards(
        &rng,
        3,
        ([-3.0 * size, -1.3 * size], [3.0 * size, 1.6 * size]),
        0.0,
        (0.14, 9.0, 0.03),
    )?;
    let back = Surf::cuboid(
        v(-4.0 * size, -1.0, -2.6 * size),
        v(4.0 * size, 3.0 * size, -2.5 * size),
    );
    Ok(vec![
        herd(meshes, copies, stuff::walnut(0.35, 811)?),
        back.with(stuff::plaster(wall, 812)?)?,
        panel(
            v(-1.7, 2.2, 0.7) * size,
            v(0.0, 0.0, 0.0),
            0.45 * size,
            lamp(cx, nits, 4600.0)?,
        )?,
        // Dim light of the rest of the room.
        panel(
            v(1.5, 2.8, 3.0) * size,
            v(0.0, 0.0, 0.0),
            1.4 * size,
            lamp(cx, 0.06 * nits, 5600.0)?,
        )?,
    ])
}

/// Sky after sunset as a dome: `nits` at the zenith, `glow` times as much and warmer along the horizon.
/// Its colours are a plain sketch of a twilight, not a computed atmosphere.
pub(super) fn dusk(nits: f64, glow: f64, far: f64) -> Result<Primitive, String> {
    const N: usize = 512;
    const LOW: f64 = -0.12;
    let height = |t: f64| LOW + (0.5 * PI - LOW) * t;
    let texels = (0..N)
        .map(|i| {
            let up = height((i as f64 + 0.5) / N as f64).max(0.0);
            let (warm, wide) = ((-up / 0.11).exp(), (-up / 0.35).exp());
            let c = [
                0.38 + 0.54 * warm + 0.08 * wide,
                0.47 + 0.08 * warm + 0.10 * wide,
                0.72 - 0.37 * warm,
            ];
            let bright = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            let level = (1.0 + (glow - 1.0) * (0.6 * warm + 0.4 * wide)) / bright;
            let c = c.map(|x| (level * x) as f32);
            [c[0], c[1], c[2], 1.0]
        })
        .collect();
    let dome = Surf::grid(48, 24, true, |u, w| {
        let (se, ce) = height(w).sin_cos();
        let (sa, ca) = (2.0 * PI * u).sin_cos();
        v(ce * ca, se, ce * sa) * far
    });
    let row =
        |i: u32| ((dome.v[i as usize].y / far).clamp(-1.0, 1.0).asin() - LOW) / (0.5 * PI - LOW);
    let uvs = dome
        .t
        .iter()
        .map(|t| t.map(|i| [0.5, row(i) as f32]))
        .collect();
    let white = daylight(nits, [1.0; 3]);
    let map = SpectralMap {
        placement: Placement {
            image: Arc::new(Image::new(1, N, texels).ok_or("sky")?),
            uvs: Arc::new(uvs),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        },
        basis: Arc::new(std::array::from_fn(|k| {
            rgb::sampled(|l| white.eval(l) * rgb::basis_at(l)[k])
        })),
    };
    dome.with(
        Material::lambertian(flat(0.0))
            .with_emission(SpectralRadiance::new(1.0))
            .with_emission_map(map),
    )
}

/// Keeps only the copies of herds whose place `keep` accepts, and leaves other things as they are.
pub(super) fn thin_out(list: Vec<Primitive>, keep: impl Fn(V) -> bool) -> Vec<Primitive> {
    list.into_iter()
        .map(|mut p| {
            if let PrimitiveShape::Many(h) = &p.shape {
                let left = h
                    .copies()
                    .iter()
                    .filter(|c| keep(c.position))
                    .copied()
                    .collect();
                p.shape = echo_light::geometry::Herd::new(h.meshes().to_vec(), left).into();
            }
            p
        })
        .collect()
}

/// Glowing specks that fly with the smoke: short streaks along their way during the exposure.
///
/// Terms: PH-12-026
pub(super) fn embers(
    cx: &Cx,
    specks: impl Iterator<Item = (V, V, f64, f64)>,
) -> Result<Vec<Primitive>, String> {
    const STEPS: usize = 5;
    let mut groups: Vec<Surf> = vec![Surf::default(); STEPS];
    for (at, way, r, kelvin) in specks {
        let k = (((kelvin - 1000.0) / 100.0).max(0.0) as usize).min(STEPS - 1);
        let mid = at + way * 0.5 + crate::shapes::perpendicular(way) * (0.06 * way.norm());
        groups[k].add(Surf::tube(&[at, mid, at + way], 4, |_| r));
    }
    let k = cx.planck()?;
    groups
        .into_iter()
        .enumerate()
        .filter(|(_, s)| !s.t.is_empty())
        .map(|(i, s)| {
            let t = Quantity::new(1050.0 + 100.0 * i as f64);
            let light = rgb::sampled(|l| {
                0.8 * echo_optmat::emission::planck::spectral_radiance(&k, l, t).value()
            });
            s.with(Material::lambertian(flat(0.0)).with_emission_spectrum(light))
        })
        .collect()
}

/// Surface whose colour (linear sRGB) is the picture `at(u, w)` on `n` texels; `uv` is the place of every
/// vertex in it.
pub(super) fn pictured(
    s: Surf,
    uv: &[[f64; 2]],
    n: [usize; 2],
    at: impl Fn(f64, f64) -> [f64; 3] + Sync,
    material: Material,
) -> Result<Primitive, String> {
    let mut list = glowing(s, uv, n, at, [material.clone(), material], |_| false)?;
    list.pop().ok_or_else(|| "empty".into())
}

/// The same with a second material for the triangles whose first corner is `hot`, so that only these count as
/// lamps. The shading runs smoothly across the seam.
pub(super) fn glowing(
    s: Surf,
    uv: &[[f64; 2]],
    n: [usize; 2],
    at: impl Fn(f64, f64) -> [f64; 3] + Sync,
    materials: [Material; 2],
    hot: impl Fn(V) -> bool,
) -> Result<Vec<Primitive>, String> {
    let texels = (0..n[0] * n[1])
        .into_par_iter()
        .map(|i| {
            let c = at(
                ((i % n[0]) as f64 + 0.5) / n[0] as f64,
                ((i / n[0]) as f64 + 0.5) / n[1] as f64,
            );
            let c = c.map(|x| x.clamp(0.0, 1.0) as f32);
            [c[0], c[1], c[2], 1.0]
        })
        .collect();
    let image = Arc::new(Image::new(n[0], n[1], texels).ok_or("picture")?);
    let basis: Arc<[Spectrum; 3]> = Arc::new(std::array::from_fn(|k| {
        rgb::sampled(|l| rgb::basis_at(l)[k])
    }));
    let whole = s.mesh(true)?;
    let whole = whole.mesh();
    let normals = whole.normals.clone().ok_or("normals")?;
    let mut parts: [Vec<[u32; 3]>; 2] = [Vec::new(), Vec::new()];
    for t in &whole.triangles {
        parts[usize::from(hot(whole.vertices[t[0] as usize]))].push(*t);
    }
    let mut list = Vec::new();
    for (t, m) in parts.into_iter().zip(materials) {
        if t.is_empty() {
            continue;
        }
        let uvs = Arc::new(
            t.iter()
                .map(|t| t.map(|i| uv[i as usize].map(|x| x as f32)))
                .collect(),
        );
        // Only the points in use, so that the box around the part is its own.
        let mut names = vec![u32::MAX; whole.vertices.len()];
        let mut used = Vec::new();
        let t = t
            .into_iter()
            .map(|t| {
                t.map(|i| {
                    let name = &mut names[i as usize];
                    if *name == u32::MAX {
                        used.push(i as usize);
                        *name = used.len() as u32 - 1;
                    }
                    *name
                })
            })
            .collect();
        let mesh = echo_light::geometry::TriangleMesh::new(
            used.iter().map(|&i| whole.vertices[i]).collect(),
            t,
        )
        .map_err(text)?
        .with_normals(used.iter().map(|&i| normals[i]).collect())
        .map_err(text)?;
        let map = SpectralMap {
            placement: Placement {
                image: image.clone(),
                uvs,
                transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                wrap: [Wrap::Clamp; 2],
            },
            basis: basis.clone(),
        };
        list.push(Primitive::new(
            echo_light::geometry::Mesh::new(mesh),
            m.with_reflectance_map(map),
        ));
    }
    Ok(list)
}

/// Below this temperature (K) a surface does not count as a lamp: it is a thousand times dimmer than an ember.
pub(super) const DIM: f64 = 800.0;

/// White ground for a [`pictured`] surface: the picture gives the colour, this the gloss and the relief.
pub(super) fn blank(
    alpha: f64,
    relief: Vec<echo_light::integrator::extended::grain::Term>,
    through: f64,
) -> Result<Material, String> {
    stuff::Kit {
        tones: vec![rgb::reflectance([0.99; 3]), rgb::reflectance([1.0; 3])],
        tone: stuff::grain(0.5, (0.0, 1.0), vec![]),
        index: 1.4,
        alpha: stuff::grain(alpha, (0.02, 1.0), vec![]),
        relief: (!relief.is_empty()).then(|| stuff::grain(0.0, (-1.0, 1.0), relief)),
        through,
        lying: false,
    }
    .made()
}

/// Linear mixture of colours.
pub(super) fn mix(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

/// Smoke from a few places in air that is hardly moving: grains are carried from where they left, so that
/// the smoke lies in sheets which the air winds up. The air rises at `speed` and rolls more and more with the
/// height; `rolls` is the size of the rolls. The rolls are chance and are carried along; how the smoke lies
/// in them is computed.
///
/// Terms: PH-05-054, PH-05-006
pub(super) struct Wisp {
    pub(super) speed: f64,
    pub(super) rolls: f64,
    /// Height at which the rolls are as fast as the rise.
    pub(super) calm: f64,
    /// Smoke, g/s, of the whole source.
    pub(super) rate: f64,
    /// Seconds since the smoke began, and since it ended (0: still going).
    pub(super) since: (f64, f64),
    pub(super) time: f64,
    pub(super) seed: u64,
}

impl Wisp {
    fn wind(&self, p: V, t: f64, foot: f64) -> V {
        let c = chaos();
        let o = shift(self.seed);
        let s = 1.0 / self.rolls;
        let up = 0.55 * self.speed * t;
        let at = |x: f64, y: f64, k: f64| c.at(v(x * s, (y - up) * s, k) + o);
        let e = 0.05 * self.rolls;
        let k = self.speed * self.rolls * 0.9 * smooth(0.0, 1.0, (p.y - foot) / self.calm);
        let (a, b) = (p.z * s * 0.6 + 3.3, p.x * s * 0.6 + 19.1);
        let d = |f: &dyn Fn(f64) -> f64| (f(e) - f(-e)) / (2.0 * e);
        let ux = d(&|h| at(p.x, p.y + h, a));
        let uz = d(&|h| at(p.z, p.y + h, b));
        let uy = -d(&|h| at(p.x + h, p.y, a)) - d(&|h| at(p.z + h, p.y, b));
        v(k * ux, self.speed + 0.6 * k * uy, k * uz)
    }

    /// Smoke in the box `lo..hi`, from grains that leave at `source(u, w)` with `u, w` in `[0, 1]`.
    pub(super) fn drift(
        &self,
        kind: Smoke,
        (lo, hi): (V, V),
        n: usize,
        count: u32,
        source: impl Fn(f64, f64) -> V + Sync,
    ) -> Result<Volume, String> {
        let s = hi - lo;
        let h = s.x.max(s.y).max(s.z) / (n - 1) as f64;
        let dims = [s.x, s.y, s.z].map(|a| ((a / h).round() as usize + 1).max(2));
        let rng = Rng::new(self.seed, 0x5310);
        let longest = (1.6 * s.y / self.speed).min(self.since.0 - self.since.1);
        let steps = 90;
        let ends: Vec<V> = (0..count)
            .into_par_iter()
            .map(|i| {
                let u = |k| rng.uniform_f64(i, 0, k);
                let old = self.since.1 + longest.max(0.0) * u(0);
                let mut p = source(u(1), u(2));
                let foot = p.y;
                let dt = old / f64::from(steps);
                for j in 0..steps {
                    let t = self.time - old + (f64::from(j) + 0.5) * dt;
                    let half = p + self.wind(p, t, foot) * (0.5 * dt);
                    p = p + self.wind(half, t, foot) * dt;
                }
                // Diffusion of the fine smoke itself is far slower than this blur of a node.
                let g = |k| (u(k) + u(k + 1) - 1.0) * 0.6 * h;
                p + v(g(3), g(5), g(7))
            })
            .collect();
        // Mass of a grain over the volume of a node, g/m³.
        let one = (self.rate * longest.max(0.0) / f64::from(count) / h.powi(3)) as f32;
        let mut values = vec![0f32; dims.iter().product()];
        for p in ends {
            let q = (p - lo) * (1.0 / h);
            if q.x < 0.0 || q.y < 0.0 || q.z < 0.0 {
                continue;
            }
            let i = [q.x as usize, q.y as usize, q.z as usize];
            if (0..3).any(|k| i[k] + 1 >= dims[k]) {
                continue;
            }
            let f = [q.x.fract(), q.y.fract(), q.z.fract()];
            for c in 0..8usize {
                let d = [c & 1, c >> 1 & 1, c >> 2];
                let w: f64 = (0..3)
                    .map(|k| if d[k] == 1 { f[k] } else { 1.0 - f[k] })
                    .product();
                values[i[0] + d[0] + dims[0] * (i[1] + d[1] + dims[1] * (i[2] + d[2]))] +=
                    one * w as f32;
            }
        }
        let (extinction, white) = match kind {
            Smoke::Black => SOOT,
            Smoke::Pale => PALE,
        };
        let field = Lattice::new(
            lo,
            Length::new(h),
            dims,
            values.into_iter().map(f64::from).collect(),
        )
        .map_err(text)?;
        cloud(
            field,
            flat(extinction * (1.0 - white)),
            flat(extinction * white),
            phases::hg(0.6)?,
        )
    }
}

/// Table that hides its first argument's height: a temperature that depends on `x` and `z` only.
pub(super) fn flat_heat(
    cx: &Cx,
    lo: [f64; 2],
    hi: [f64; 2],
    cell: f64,
    kelvin: impl Fn(f64, f64) -> f64 + Sync,
) -> Result<echo_light::integrator::extended::Thermal, String> {
    let n: [usize; 2] = std::array::from_fn(|k| ((hi[k] - lo[k]) / cell).ceil() as usize + 1);
    let dims = [n[0], 2, n[1]];
    let values = (0..n[0] * 2 * n[1])
        .into_par_iter()
        .map(|i| {
            kelvin(
                lo[0] + (i % n[0]) as f64 * cell,
                lo[1] + (i / (2 * n[0])) as f64 * cell,
            )
        })
        .collect();
    let field =
        Lattice::new(v(lo[0], 0.0, lo[1]), Length::new(cell), dims, values).map_err(text)?;
    let mut heat = crate::surfaces::glow(
        cx,
        echo_light::integrator::extended::ScalarField::Grid(Arc::new(field)),
    )?;
    heat.to_local = echo_light::integrator::extended::ToLocal {
        linear: echo_core::math::Mat3::from_rows([[1.0, 0.0, 0.0], [0.0; 3], [0.0, 0.0, 1.0]]),
        translation: v(0.0, 0.5 * cell, 0.0),
    };
    Ok(heat)
}

/// Light of excited CH and C2 in a hydrocarbon flame (bands at 431, 473, 516 and 563 nm), whose integral over
/// the wavelength is `total`; `green` is the weight of C2 against CH. The weights are rough and unverified.
///
/// Terms: PH-12-010
pub(super) fn radicals(field: Lattice, total: f64, green: f64) -> Result<Volume, String> {
    let list = [
        (431.4, 4.5, 1.0),
        (473.7, 5.0, 0.25 * green),
        (516.5, 5.0, 0.8 * green),
        (563.5, 6.0, 0.35 * green),
    ];
    let sum: f64 = list.iter().map(|b| b.2).sum();
    let light = rgb::sampled(|l| {
        let nm = l.value() * 1e9;
        list.iter()
            .map(|&(c, s, w): &(f64, f64, f64)| {
                total * w / sum * (-0.5 * ((nm - c) / s).powi(2)).exp()
                    / (s * 1e-9 * (2.0 * PI).sqrt())
            })
            .sum()
    });
    let field = Arc::new(field);
    Ok(
        cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?.with_emission(
            echo_light::integrator::extended::VolumeEmission::Field(field, light),
        ),
    )
}

/// A small steady flame around a wick, a stick or a port.
#[derive(Clone, Copy)]
pub(super) struct Tongue {
    /// Largest radius, m.
    pub(super) r: f64,
    pub(super) tall: f64,
    /// Soot, parts in a million.
    pub(super) ppm: f64,
    pub(super) hot: f64,
}

impl Tongue {
    /// Soot share, temperature and blue light (0 to 1) at `p`, with the foot of the flame at the origin. The
    /// outline is a drop fitted by eye to photographs of candles; soot forms from a fifth of the height on
    /// and fills the tip.
    ///
    /// Terms: PH-12-005, PH-12-008
    pub(super) fn at(&self, p: V) -> (f64, f64, f64) {
        let h = p.y / self.tall;
        if !(0.0..1.0).contains(&h) {
            return (0.0, 300.0, 0.0);
        }
        let line = ((h + 0.06) / 0.34).powf(0.55) * ((1.0 - h) / 0.72).powf(1.05);
        let deep = 1.0 - p.x.hypot(p.z) / (self.r * line).max(1e-9);
        if deep < -0.35 {
            return (0.0, 300.0, 0.0);
        }
        let skin = (-((deep - 0.22) / 0.16).powi(2)).exp();
        let full = smooth(0.0, 0.30, deep) * (0.22 + 0.78 * smooth(0.30, 0.75, h));
        let share =
            self.ppm * 1e-6 * skin.max(full) * smooth(0.10, 0.55, h) * smooth(-0.04, 0.16, deep);
        let kelvin =
            self.hot - 330.0 * smooth(0.15, 0.9, deep) * (1.0 - h) - 220.0 * smooth(0.80, 1.0, h);
        let blue = (-(deep / 0.11).powi(2)).exp() * smooth(0.50, 0.10, h) * smooth(0.0, 0.03, h);
        (share, kelvin, blue)
    }
}

/// Volumes of steady flames from a function like [`Tongue::at`].
pub(super) fn lit(
    cx: &Cx,
    (lo, hi): (V, V),
    n: usize,
    blue: f64,
    f: impl Fn(V) -> (f64, f64, f64) + Sync,
) -> Result<Vec<Volume>, String> {
    let soot = burning(cx, (lo, hi), n, |p| {
        let (s, t, _) = f(p);
        (s, t)
    })?;
    let field = crate::fields::tabulate(lo, hi, n, |p| f(p).2)?;
    Ok(vec![soot, radicals(field, blue, 0.6)?])
}
