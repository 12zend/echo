//! Ground, water and trees under the skies of this module.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_light::geometry::{HerdCopy, Mesh, Ray};
use echo_light::integrator::extended::grain::Grain;
use echo_light::integrator::{Material, Primitive, PrimitiveShape};
use rayon::prelude::*;

use super::heaven::FAR;
use crate::places::{herd, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, rgb, stuff};

/// Ground around the origin out to the dome, with rings that grow with the distance from `first` metres.
pub(super) fn land(first: f64, height: impl Fn(f64, f64) -> f64 + Sync) -> Surf {
    let mut s = Surf::grid(400, 420, true, |u, w| {
        let r = 1.02 * FAR * (first / (1.02 * FAR)).powf(w);
        let r = if w >= 1.0 { 0.0 } else { r };
        let (sin, cos) = (2.0 * PI * u).sin_cos();
        v(r * cos, 0.0, -r * sin)
    });
    s.v.par_iter_mut().for_each(|p| p.y = height(p.x, p.z));
    s
}

/// Low hills: level near the origin, `high` metres further out, and level again far away.
pub(super) fn rolling(seed: u64, high: f64, near: f64) -> impl Fn(f64, f64) -> f64 + Sync + Clone {
    move |x, z| {
        let r = x.hypot(z);
        let q = v(x, 0.0, z);
        let out = ((r - near) / (4.0 * near)).clamp(0.0, 1.0);
        let end = (1.0 - (r - 30e3) / 30e3).clamp(0.0, 1.0);
        out * end * high * (0.3 + noise(seed, q * (1.0 / 2600.0), 5)).max(-0.1)
            + 0.02 * noise(seed + 1, q * 0.7, 4) * (1.0 - out)
    }
}

/// Rough water: the slopes of the waves follow the wind (m/s) with the mean square 0.003 + 0.00512 U
/// (Cox & Munk 1954); the lengths of the ripples are a fractal.
pub(super) fn sea(wind: f64, seed: u32) -> Result<Material, String> {
    let slope = (0.5 * (0.003 + 0.00512 * wind)).sqrt();
    stuff::Kit {
        tones: vec![
            rgb::reflectance([0.002, 0.010, 0.016]),
            rgb::reflectance([0.004, 0.018, 0.024]),
        ],
        tone: stuff::grain(
            0.5,
            (0.0, 1.0),
            vec![stuff::fractal([300.0; 3], 4, 0.4, seed)],
        ),
        index: 1.34,
        alpha: Grain::even(0.05),
        relief: Some(stuff::grain(
            0.0,
            (-10.0, 10.0),
            vec![
                stuff::fractal([9.0; 3], 5, 3.5 * slope, seed + 1),
                stuff::fractal([0.8; 3], 3, 0.3 * slope, seed + 2),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Shapes and materials of the trees of the catalogue, about 10 m high.
pub(super) struct Grove {
    parts: Vec<(Arc<Mesh>, Material)>,
}

impl Grove {
    /// Trees with `leaves` leaves; none for the bare ones of winter.
    pub(super) fn new(cx: &Cx, leaves: f64) -> Result<Self, String> {
        let made = crate::find("tree").ok_or("no tree")?.build(
            cx.params,
            &[("height".into(), 10.0), ("leaves".into(), leaves)],
            0.0,
        )?;
        let parts = made
            .primitives
            .into_iter()
            .filter_map(|p| match p.shape {
                PrimitiveShape::Many(h) => {
                    let m = h.meshes()[0].clone();
                    (!m.mesh().triangles.is_empty()).then(|| (m, p.material.clone()))
                }
                _ => None,
            })
            .collect();
        Ok(Self { parts })
    }

    /// Trees at the places, with a size each.
    pub(super) fn at(&self, seed: u64, places: &[(V, f64)]) -> Vec<Primitive> {
        let rng = Rng::new(seed, 0x7E5);
        self.parts
            .iter()
            .map(|(mesh, m)| {
                let copies = places
                    .iter()
                    .enumerate()
                    .map(|(i, (p, size))| HerdCopy {
                        mesh: 0,
                        rotation: upright(
                            v(0.0, 1.0, 0.0),
                            2.0 * PI * rng.uniform_f64(i as u32, 0, 0),
                        ),
                        scale: *size,
                        position: *p,
                    })
                    .collect();
                herd(vec![mesh.clone()], copies, m.clone())
            })
            .collect()
    }
}

/// Places of `count` trees in clumps between the distances `near` and `far` on a ground.
pub(super) fn copse(
    seed: u64,
    count: u32,
    (near, far): (f64, f64),
    ground: &impl Fn(f64, f64) -> f64,
) -> Vec<(V, f64)> {
    let rng = Rng::new(seed, 0xC095);
    (0..20 * count)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let r = (near * near + (far * far - near * near) * u(0)).sqrt();
            let (s, c) = (2.0 * PI * u(1)).sin_cos();
            let p = v(r * c, 0.0, r * s);
            let wooded = noise(seed + 3, p * (6.0 / far), 3) > 0.05 + 0.3 * u(2);
            wooded.then(|| (v(p.x, ground(p.x, p.z) - 0.05, p.z), 0.6 + 0.7 * u(3)))
        })
        .take(count as usize)
        .collect()
}

/// Height of a mesh at a place, by a ray from above.
pub(super) fn foot(p: &[Primitive], x: f64, z: f64) -> f64 {
    let ray = Ray::new(v(x, 1e4, z), v(0.0, -1.0, 0.0));
    p.iter()
        .filter_map(|p| match &p.shape {
            PrimitiveShape::Mesh(m) => m.intersect(&ray).map(|h| 1e4 - h.hit.t),
            _ => None,
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

/// The meadow of the catalogue with hills of the height `high` behind it up to the horizon, and `trees`
/// trees.
pub(super) fn fields(cx: &Cx, seed: u64, high: f64, trees: u32) -> Result<Vec<Primitive>, String> {
    let near = crate::find("meadow").ok_or("no meadow")?.build(
        cx.params,
        &[("seed".into(), seed as f64), ("clearing".into(), 0.0)],
        0.0,
    )?;
    let mut out = near.primitives;
    let grown = if trees > 0 {
        let ground = |x: f64, z: f64| foot(&out[..2], x, z);
        let places = copse(seed, trees, (40.0, 420.0), &ground);
        Grove::new(cx, 30_000.0)?.at(seed, &places)
    } else {
        Vec::new()
    };
    out.extend(grown);
    out.push(ridges(seed, high)?);
    Ok(out)
}

/// Hills from 5.5 km on.
fn ridges(seed: u64, high: f64) -> Result<Primitive, String> {
    let mut s = Surf::grid(700, 120, true, |u, w| {
        let r = 1.02 * FAR * (5500.0 / (1.02 * FAR)).powf(w);
        let (sin, cos) = (2.0 * PI * u).sin_cos();
        let q = v(r * cos, 0.0, -r * sin);
        let out = ((r - 5500.0) / 3000.0).clamp(0.0, 1.0);
        let end = (1.0 - (r - 40e3) / 30e3).clamp(0.0, 1.0);
        let y = high * end * (0.35 + noise(seed + 40, q * (1.0 / 3500.0), 6));
        q + v(0.0, (y + 40.0) * out - 40.0, 0.0)
    });
    s.t.retain(|t| t[0] != t[1]);
    s.round(stuff::hillside(61)?)
}
