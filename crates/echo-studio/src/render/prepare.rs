//! Imported parts to primitives of the existing path tracer.
//!
//! Images, cut-outs and metal masks go to the tracer as they are
//! ([`echo_light::integrator::texture`]). The tracer works with flat triangles and with one of
//! Lambertian, metal or dielectric per primitive, so the rest is moved into the geometry:
//!
//! - smooth shading: the triangles are divided and the new points moved onto the curved surface that
//!   the vertex normals describe (Boubekeur & Alexa 2008, Phong tessellation with weight ½, which is
//!   exact to second order on a sphere);
//! - a part that is metal in places becomes two primitives on one mesh with complementary masks;
//! - clear sheets: an open surface gets a thickness, so that it is a real pane.
//!
//! Gloss over a diffuse base and normal maps have no counterpart and are left out; the import
//! report says so.
//!
//! Terms: PH-08-002, PH-08-007, PH-08-008, PH-08-011

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_light::geometry::{Herd, HerdCopy, Mesh, TriangleMesh};
use echo_light::integrator::extended::ToLocal;
use echo_light::integrator::texture::{Image, Mask, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material as Surface, Primitive, PrimitiveShape, SpectralSurface};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;
use echo_phenomena::surfaces::Body;
use glam::{DAffine3, DMat3, DQuat, DVec3};

use super::build::{emission_spectrum, flat_emission, luminance};
use super::texture::Cache;
use crate::doc::{
    BaseColor, ClearKind, ColorSpace, Document, EmissionColor, Interior, Material, MeshData,
    MetalKind, Scalar, TexUse, WrapMode,
};
use crate::own::Look;
use crate::phenomena::Finish;
use crate::{library, rgb};

/// Most triangles of a part after division.
const MAX_TRIANGLES: usize = 600_000;
/// Thickness given to a clear sheet, m (common window glass is 3 mm).
pub const SHEET: f64 = 3e-3;
/// Below this roughness a surface is a perfect mirror or window.
const SMOOTH: f32 = 0.03;

#[derive(Clone, Copy)]
struct Corner {
    p: DVec3,
    n: DVec3,
    uv: [f32; 2],
    c: [f32; 4],
}

type Tri = [Corner; 3];

fn corners(data: &MeshData, at: DAffine3) -> Vec<Tri> {
    let mirror = at.matrix3.determinant() < 0.0;
    let turn = at.matrix3.inverse().transpose();
    data.triangles
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let p = t.map(|k| {
                at.transform_point3(glam::Vec3::from(data.positions[k as usize]).as_dvec3())
            });
            let mut out: Tri = std::array::from_fn(|k| Corner {
                p: p[k],
                n: data.normals.as_ref().map_or(DVec3::ZERO, |n| {
                    (turn * glam::Vec3::from(n[i][k]).as_dvec3()).normalize_or_zero()
                }),
                uv: data.uvs.as_ref().map_or([0.0; 2], |u| u[i][k]),
                c: data.colors.as_ref().map_or([1.0; 4], |c| c[i][k]),
            });
            if mirror {
                out.swap(1, 2);
            }
            out
        })
        .collect()
}

fn key(p: DVec3) -> [u64; 3] {
    p.to_array().map(|x| (x + 0.0).to_bits())
}

/// Cuts every triangle into four. A point on an edge moves off the chord only when the triangles at
/// that edge agree on its normals, so that a closed surface stays closed at creases.
fn divide(tris: &[Tri], curved: bool) -> Vec<Tri> {
    type Edge = ([u64; 3], [u64; 3]);
    let edge = |a: &Corner, b: &Corner| -> Edge {
        let (x, y) = (key(a.p), key(b.p));
        if x <= y { (x, y) } else { (y, x) }
    };
    // Point of each edge, or `None` where the sides disagree.
    let mut points: HashMap<Edge, (DVec3, [DVec3; 2])> = HashMap::new();
    let mut crease: std::collections::HashSet<Edge> = std::collections::HashSet::new();
    if curved {
        for t in tris {
            for k in 0..3 {
                let (mut a, mut b) = (t[k], t[(k + 1) % 3]);
                if key(a.p) > key(b.p) {
                    std::mem::swap(&mut a, &mut b);
                }
                let e = edge(&a, &b);
                let m = (a.p + b.p) * 0.5;
                let lift = |c: &Corner| c.n * (c.p - m).dot(c.n);
                let p = m + (lift(&a) + lift(&b)) * 0.25;
                let old = points.entry(e).or_insert((p, [a.n, b.n]));
                if old.1[0].distance_squared(a.n) > 1e-6 || old.1[1].distance_squared(b.n) > 1e-6 {
                    crease.insert(e);
                }
            }
        }
    }
    let middle = |a: &Corner, b: &Corner| {
        let e = edge(a, b);
        // The same order of the sum from both sides, for bitwise equal points.
        let (x, y) = if key(a.p) <= key(b.p) { (a, b) } else { (b, a) };
        let p = match points.get(&e) {
            Some(q) if !crease.contains(&e) => q.0,
            _ => (x.p + y.p) * 0.5,
        };
        Corner {
            p,
            n: (x.n + y.n).normalize_or_zero(),
            uv: std::array::from_fn(|k| 0.5 * (a.uv[k] + b.uv[k])),
            c: std::array::from_fn(|k| 0.5 * (a.c[k] + b.c[k])),
        }
    };
    tris.iter()
        .flat_map(|t| {
            let [a, b, c] = *t;
            let (ab, bc, ca) = (middle(&a, &b), middle(&b, &c), middle(&c, &a));
            [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        })
        .collect()
}

/// Mesh of the given triangles with shared vertices, and the indices of the triangles it kept.
fn mesh<'a>(
    tris: impl Iterator<Item = &'a [DVec3; 3]>,
) -> Result<Option<(Mesh, Vec<usize>)>, String> {
    let mut ids: HashMap<[u64; 3], u32> = HashMap::new();
    let (mut vertices, mut list, mut kept) = (Vec::new(), Vec::new(), Vec::new());
    for (i, t) in tris.enumerate() {
        if (t[1] - t[0]).cross(t[2] - t[0]).length_squared() == 0.0 {
            continue;
        }
        list.push(t.map(|p| {
            *ids.entry(key(p)).or_insert_with(|| {
                vertices.push(Vec3::new(p.x, p.y, p.z));
                vertices.len() as u32 - 1
            })
        }));
        kept.push(i);
    }
    if list.is_empty() {
        return Ok(None);
    }
    TriangleMesh::new(vertices, list)
        .map(|m| Some((Mesh::new(m), kept)))
        .map_err(|e| format!("形状が不正です: {e:?}"))
}

/// Mesh as it is, placed in the world.
pub fn plain(data: &MeshData, at: DAffine3) -> Result<Mesh, String> {
    let t: Vec<_> = corners(data, at).iter().map(|t| t.map(|c| c.p)).collect();
    mesh(t.iter())?
        .map(|m| m.0)
        .ok_or_else(|| "三角形がありません".into())
}

/// Closed pane of thickness `d` behind an open surface.
fn slab(tris: &[Tri], d: f64) -> Vec<[DVec3; 3]> {
    let mut normal: HashMap<[u64; 3], DVec3> = HashMap::new();
    let mut edges: HashMap<([u64; 3], [u64; 3]), i32> = HashMap::new();
    for t in tris {
        let n = (t[1].p - t[0].p).cross(t[2].p - t[0].p).normalize_or_zero();
        for k in 0..3 {
            *normal.entry(key(t[k].p)).or_default() += n;
            *edges
                .entry((key(t[k].p), key(t[(k + 1) % 3].p)))
                .or_default() += 1;
        }
    }
    let back = |p: DVec3| p - normal[&key(p)].normalize_or(DVec3::Y) * d;
    let mut out = Vec::with_capacity(tris.len() * 2);
    for t in tris {
        let [a, b, c] = t.map(|c| c.p);
        out.push([a, b, c]);
        out.push([back(a), back(c), back(b)]);
        for (x, y) in [(a, b), (b, c), (c, a)] {
            if !edges.contains_key(&(key(y), key(x))) {
                out.push([x, back(x), back(y)]);
                out.push([x, back(y), y]);
            }
        }
    }
    out
}

fn medium(i: &Interior) -> Result<MediumSpec, String> {
    let c = i.color.map(|x| f64::from(x).clamp(1e-6, 1.0));
    let d = f64::from(i.distance).max(1e-6);
    let s = f64::from(i.scattering).max(0.0);
    MediumSpec::new(
        rgb::sampled(|l| (-rgb::mix(c, rgb::basis_at(l)).clamp(1e-6, 1.0).ln() / d).max(0.0)),
        rgb::sampled(|_| s),
        f64::from(i.g).clamp(-0.99, 0.99),
    )
    .map_err(|e| e.to_string())
}

/// GGX width of a roughness.
fn alpha(roughness: f32) -> f64 {
    if roughness < SMOOTH {
        0.0
    } else {
        f64::from(roughness.min(1.0)).powi(2)
    }
}

fn metal(m: &Material, color: [f32; 3], roughness: f32) -> Result<Surface, String> {
    let (n, k) = match &m.metal {
        MetalKind::Measured(id) => library::metal(id)?,
        MetalKind::FromColor => {
            let c = color.map(f64::from);
            let at = |l| ior_from_f0(rgb::mix(c, rgb::basis_at(l)));
            (rgb::sampled(|l| at(l).0), rgb::sampled(|l| at(l).1))
        }
    };
    Ok(Surface::surface(SpectralSurface::conductor(
        n,
        k,
        alpha(roughness),
    )))
}

/// `(n, k)` with the normal-incidence reflectance `r` (Gulbrandsen 2014, "Artist Friendly Metallic Fresnel",
/// JCGT 3(4)). A reflectance leaves one free parameter, the position of `n` between its limits
/// `(1 − r) / (1 + r)` and `(1 + √r) / (1 − √r)`; 0.9 towards the smaller one is near the
/// free-electron metals, whose `n` lies below 1.
pub fn ior_from_f0(r: f64) -> (f64, f64) {
    const EDGE: f64 = 0.9;
    let r = r.clamp(0.0, 0.999);
    let s = r.sqrt();
    let n = EDGE * (1.0 - r) / (1.0 + r) + (1.0 - EDGE) * (1.0 + s) / (1.0 - s);
    let k2 = (r * (n + 1.0).powi(2) - (n - 1.0).powi(2)) / (1.0 - r);
    (n, k2.max(0.0).sqrt())
}

fn clear(m: &Material, roughness: f32) -> Result<Surface, String> {
    let glass = match &m.clear {
        ClearKind::Constant(n) => {
            let n = f64::from(*n).clamp(1.0, 4.0);
            Glass::from_function("constant", [0.3, 0.9], move |_| n)
        }
        ClearKind::Measured(id) => library::clear(id)?,
    };
    let s = SpectralSurface::dielectric(glass, alpha(roughness)).map_err(|e| e.to_string())?;
    let s = Surface::surface(s);
    Ok(match &m.interior {
        Some(i) => s.with_interior(medium(i)?),
        None => s,
    })
}

/// Material of the infinite ground: matte or metal, without images.
pub fn ground(m: &Material, params: &echo_params::ParamSet) -> Result<Surface, String> {
    if let Some(look) = &m.own {
        if look.is_solid() {
            return Err("光が中を通る素材は、地面には使えません".into());
        }
        let far = |i: u32| Vec3::new(f64::from(i % 65) - 32.0, 0.0, f64::from(i / 65) - 32.0);
        let samples: Vec<_> = (0..65 * 65).map(|i| far(i) * 0.5).collect();
        return look.surface(params, &samples);
    }
    if let Some(f) = &m.finish {
        let finish = echo_phenomena::surfaces::find(&f.id)
            .ok_or_else(|| format!("仕上げ {} はない", f.id))?;
        if finish.clear {
            return Err(format!("{} は地面には使えません", finish.label));
        }
        let far = Vec3::new(1e4, 0.0, 1e4);
        return finish.build(
            params,
            &crate::phenomena::pairs(&f.inputs),
            0.0,
            &echo_phenomena::surfaces::Body {
                lo: far * -1.0,
                hi: far,
            },
        );
    }
    match &m.base {
        BaseColor::Measured(id) => Ok(Surface::lambertian(library::surface(id)?)),
        BaseColor::Rgb { color, .. } if m.metallic.value > 0.5 => {
            metal(m, *color, m.roughness.value)
        }
        BaseColor::Rgb { color, .. } => {
            Ok(Surface::lambertian(rgb::reflectance(color.map(f64::from))))
        }
    }
}

/// The reflectance basis of [`rgb`] as spectra.
fn rgb_basis() -> Arc<[Spectrum; 3]> {
    static B: OnceLock<Arc<[Spectrum; 3]>> = OnceLock::new();
    B.get_or_init(|| {
        Arc::new(std::array::from_fn(|k| {
            rgb::sampled(|l| rgb::basis_at(l)[k])
        }))
    })
    .clone()
}

fn placement(image: Arc<Image>, t: &TexUse, uvs: &Arc<Vec<[[f32; 2]; 3]>>) -> Placement {
    Placement {
        image,
        uvs: uvs.clone(),
        transform: t.transform.map(|r| r.map(f64::from)),
        wrap: t.wrap.map(|w| match w {
            WrapMode::Repeat => Wrap::Repeat,
            WrapMode::Mirror => Wrap::Mirror,
            WrapMode::Clamp => Wrap::Clamp,
        }),
    }
}

/// Surfaces of the catalogue by their finish and the box of their body, each in the frame of the body: a
/// body that moves keeps its surface.
#[derive(Default)]
pub struct Finishes(Mutex<Vec<(Finish, Body, Surface)>>, Mutex<Vec<Own>>);

/// Material of a program on a mesh, in the frame of the mesh.
type Own = (Arc<Look>, Arc<MeshData>, Surface);

impl Finishes {
    /// Most surfaces that are kept.
    const KEEP: usize = 512;

    fn get(
        &self,
        f: &Finish,
        body: Body,
        params: &echo_params::ParamSet,
    ) -> Result<Surface, String> {
        let near = |a: Vec3<f64>, b: Vec3<f64>| (a - b).norm() < 1e-7;
        let same = |b: &Body| near(b.lo, body.lo) && near(b.hi, body.hi);
        let mut list = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = list.iter().position(|e| e.0 == *f && same(&e.1)) {
            let e = list.remove(i);
            let s = e.2.clone();
            list.push(e);
            return Ok(s);
        }
        let finish = echo_phenomena::surfaces::find(&f.id)
            .ok_or_else(|| format!("仕上げ「{}」はこの版にありません", f.id))?;
        let s = finish.build(params, &crate::phenomena::pairs(&f.inputs), 0.0, &body)?;
        if list.len() >= Self::KEEP {
            list.remove(0);
        }
        list.push((f.clone(), body, s.clone()));
        Ok(s)
    }
}

/// Material of a program on a mesh.
fn own(
    look: &Arc<Look>,
    data: &Arc<MeshData>,
    finishes: &Finishes,
    params: &echo_params::ParamSet,
) -> Result<Surface, String> {
    if look.is_solid() && !data.is_closed() {
        return Err("光が中を通る素材は、閉じた形にだけ使えます".into());
    }
    let mut list = finishes.1.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = list
        .iter()
        .position(|e| Arc::ptr_eq(&e.1, data) && (Arc::ptr_eq(&e.0, look) || e.0 == *look))
    {
        let e = list.remove(i);
        let s = e.2.clone();
        list.push(e);
        return Ok(s);
    }
    // Middles and corners of the triangles, some thousands.
    let step = (data.triangles.len() / 4000).max(1);
    let samples: Vec<Vec3<f64>> = data
        .triangles
        .iter()
        .step_by(step)
        .flat_map(|t| {
            let p = t.map(|i| glam::Vec3::from(data.positions[i as usize]).as_dvec3());
            [(p[0] + p[1] + p[2]) / 3.0, p[0], (p[0] + p[1]) * 0.5]
        })
        .map(|p| Vec3::new(p.x, p.y, p.z))
        .collect();
    let s = look.surface(params, &samples)?;
    if list.len() >= Finishes::KEEP {
        list.remove(0);
    }
    list.push((look.clone(), data.clone(), s.clone()));
    Ok(s)
}

/// Part with a finish of the catalogue. The pattern belongs to the body and goes with it. Bodies with
/// different `piece` are cut from different places of the material.
fn finished(
    f: &Finish,
    data: &MeshData,
    at: DAffine3,
    piece: u64,
    finishes: &Finishes,
    params: &echo_params::ParamSet,
) -> Result<Vec<Primitive>, String> {
    let finish = echo_phenomena::surfaces::find(&f.id)
        .ok_or_else(|| format!("仕上げ「{}」はこの版にありません", f.id))?;
    if finish.clear && !data.is_closed() {
        return Err(format!(
            "仕上げ「{}」は光が中を通るので、閉じた形にだけ使えます",
            finish.label
        ));
    }
    let mesh = plain(data, at)?;
    // From the world to the frame of the body: without its turn and its place, with its size.
    let cut = [0.754_877_666, 0.569_840_291, 0.430_159_709];
    let cut = DVec3::from_array(cut.map(|k| 8.0 * (piece as f64 * k).fract()));
    let map = if f.id == "soap" {
        // The film drains along gravity, whichever way the body is turned.
        DAffine3::IDENTITY
    } else {
        let (_, turn, place) = at.to_scale_rotation_translation();
        let back = turn.inverse();
        DAffine3::from_rotation_translation(back, cut - back * place)
    };
    let v = |p: DVec3| Vec3::new(p.x, p.y, p.z);
    let (lo, hi) =
        mesh.mesh()
            .vertices
            .iter()
            .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| {
                let p = map.transform_point3(DVec3::new(p.x, p.y, p.z));
                (lo.min(p), hi.max(p))
            });
    let body = Body {
        lo: v(lo),
        hi: v(hi),
    };
    let rows = map.matrix3.transpose().to_cols_array_2d();
    let surface = finishes.get(f, body, params)?.placed(&ToLocal {
        linear: echo_core::math::Mat3::from_rows(rows),
        translation: v(map.translation),
    });
    Ok(vec![Primitive::new(mesh, surface)])
}

/// Whether the material is metal without images and light of its own, and not a mirror: then nothing but the
/// shape depends on the place. Mirrors stay as they are, because the sun is traced through their points.
pub fn bare_metal(m: &Material) -> bool {
    m.finish.is_none()
        && m.own.is_none()
        && m.emission.is_none()
        && m.metallic.value > 0.5
        && m.roughness.value >= SMOOTH
        && m.transmission.value <= 0.5
        && m.clone().textures_mut().is_empty()
}

/// Place of a mesh.
pub fn copy(turn: DQuat, place: DVec3) -> HerdCopy {
    let rows = DMat3::from_quat(turn).transpose().to_cols_array_2d();
    HerdCopy {
        mesh: 0,
        rotation: echo_core::math::Mat3::from_rows(rows),
        scale: 1.0,
        position: Vec3::new(place.x, place.y, place.z),
    }
}

/// The primitive of [`bare_metal`] at a place.
pub fn placed(p: &Primitive, at: HerdCopy) -> Primitive {
    let mut p = p.clone();
    if let PrimitiveShape::Mesh(m) = &p.shape {
        p.shape = Herd::new(vec![m.clone()], vec![at]).into();
    }
    p
}

/// Primitives of a part of the object `piece`.
pub fn primitives(
    doc: &Document,
    (cache, finishes): (&Cache, &Finishes),
    piece: u64,
    data: &Arc<MeshData>,
    m: &Material,
    at: DAffine3,
) -> Result<Vec<Primitive>, String> {
    let mut tris = corners(data, at);
    if tris.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(f) = &m.finish {
        let params = crate::phenomena::params(&doc.world.changes)?;
        return finished(f, data, at, piece, finishes, &params);
    }
    let has_uv = data.uvs.is_some();
    // Mean of a scalar over the image it uses.
    let mean = |s: &Scalar| match &s.texture {
        Some((t, ch)) if has_uv => {
            let v = cache.mean(&doc.images[t.image], t.space);
            let v = v[usize::from(*ch).min(3)];
            s.value * if s.invert { 1.0 - v } else { v }
        }
        _ => s.value,
    };
    let roughness = mean(&m.roughness);
    let is_clear = m.own.is_none() && mean(&m.transmission) > 0.5 && mean(&m.metallic) < 0.5;

    // One degree between neighbours is smooth to the eye.
    let smooth = data.normals.is_some();
    let bend = tris
        .iter()
        .filter(|_| smooth)
        .flat_map(|t| (0..3).map(move |k| t[k].n.angle_between(t[(k + 1) % 3].n)))
        .filter(|a| a.is_finite())
        .fold(0.0, f64::max);
    let mut levels = if bend > 0.02 {
        (bend / 0.0175).log2().ceil().clamp(0.0, 5.0) as u32
    } else {
        0
    };
    while levels > 0 && tris.len() * 4 <= MAX_TRIANGLES {
        tris = divide(&tris, smooth);
        levels -= 1;
    }

    let points: Vec<[DVec3; 3]> = if is_clear && m.thin {
        slab(&tris, SHEET)
    } else {
        tris.iter().map(|t| t.map(|c| c.p)).collect()
    };
    let Some((shape, kept)) = mesh(points.iter())? else {
        return Ok(Vec::new());
    };
    if let Some(look) = &m.own {
        let params = crate::phenomena::params(&doc.world.changes)?;
        let surface = own(look, data, finishes, &params)?;
        return Ok(vec![Primitive::new(
            shape,
            surface.placed(&crate::own::into_frame(&at)),
        )]);
    }
    if is_clear {
        let surface = clear(m, if m.thin { 0.0 } else { roughness })?;
        return Ok(vec![Primitive::new(shape, surface)]);
    }
    let uvs = Arc::new(
        kept.iter()
            .map(|&i| tris[i].map(|c| c.uv))
            .collect::<Vec<_>>(),
    );
    let shape = PrimitiveShape::Mesh(Arc::new(shape));

    // Cut-out.
    let mut masks = Vec::new();
    if let (Some((t, ch)), true) = (&m.opacity.texture, has_uv) {
        let limit = m.cutoff.unwrap_or(0.5) / m.opacity.value.max(1e-6);
        masks.push(Mask {
            placement: placement(cache.get(&doc.images[t.image], t.space), t, &uvs),
            channel: usize::from(*ch).min(3),
            min: f64::from(limit),
            max: f64::INFINITY,
        });
    }

    // Base colour, and emission.
    let (color, texture) = match &m.base {
        BaseColor::Rgb { color, texture } => (
            color.map(|c| c.clamp(0.0, 1.0)),
            texture.as_ref().filter(|_| has_uv),
        ),
        BaseColor::Measured(_) => ([0.0; 3], None),
    };
    let map = |t: &TexUse, factor: [f32; 3]| {
        let k = factor.map(f64::from);
        let basis = rgb_basis();
        SpectralMap {
            placement: placement(cache.get(&doc.images[t.image], t.space), t, &uvs),
            basis: Arc::new(std::array::from_fn(|i| {
                rgb::sampled(|l| basis[i].eval(l) * k[i])
            })),
        }
    };
    let emission = m.emission.as_ref().map(|e| {
        let (image, t) = match &e.texture {
            Some(t) if has_uv => (cache.get(&doc.images[t.image], t.space), t.clone()),
            _ => (Arc::new(white()), TexUse::new(0, ColorSpace::Linear)),
        };
        let level = flat_emission(f64::from(e.luminance));
        (level, emission_map(placement(image, &t, &uvs), e.color))
    });
    let matte = || -> Result<Surface, String> {
        Ok(match (&m.base, texture) {
            (BaseColor::Measured(id), _) => Surface::lambertian(library::surface(id)?),
            (_, Some(t)) => {
                Surface::lambertian(rgb::sampled(|_| 1.0)).with_reflectance_map(map(t, color))
            }
            _ if data.colors.is_some() => {
                // One texel per triangle: the mean of its vertex colours.
                let list: Vec<[f32; 4]> = kept
                    .iter()
                    .map(|&i| {
                        let t = &tris[i];
                        std::array::from_fn(|k| {
                            ((t[0].c[k] + t[1].c[k] + t[2].c[k]) / 3.0).clamp(0.0, 1.0)
                                * color.get(k).copied().unwrap_or(1.0)
                        })
                    })
                    .collect();
                Surface::lambertian(rgb::sampled(|_| 1.0)).with_reflectance_map(per_triangle(list)?)
            }
            _ => Surface::lambertian(rgb::reflectance(color.map(f64::from))),
        })
    };
    let metallic = || {
        // A metal has one pair of constants: the mean colour of the image.
        let c = texture.map_or([1.0; 4], |t| cache.mean(&doc.images[t.image], t.space));
        metal(m, std::array::from_fn(|k| color[k] * c[k]), roughness)
    };

    let mut out = Vec::new();
    let mut push = |surface: Surface, extra: Option<Mask>| {
        let surface = match &emission {
            Some((level, map)) => surface.with_emission(*level).with_emission_map(map.clone()),
            None => surface,
        };
        let mut p = Primitive::new(shape.clone(), surface);
        p.masks = masks.iter().cloned().chain(extra).collect();
        out.push(p);
    };
    match &m.metallic.texture {
        Some((t, ch)) if has_uv && m.metallic.value > 0.5 => {
            let part = |min: f64, max: f64| Mask {
                placement: placement(cache.get(&doc.images[t.image], t.space), t, &uvs),
                channel: usize::from(*ch).min(3),
                min,
                max,
            };
            let limit = 0.5 / f64::from(m.metallic.value);
            push(metallic()?, Some(part(limit, f64::INFINITY)));
            push(matte()?, Some(part(f64::NEG_INFINITY, limit)));
        }
        _ if m.metallic.value > 0.5 => push(metallic()?, None),
        _ => push(matte()?, None),
    }
    Ok(out)
}

fn white() -> Image {
    Image::new(1, 1, vec![[1.0; 4]]).expect("one texel")
}

/// Turns the renderer's flat emission into one with the given colour and the same luminance.
fn emission_map(placement: Placement, color: EmissionColor) -> SpectralMap {
    let zero = || rgb::sampled(|_| 0.0);
    let flat = luminance(&rgb::sampled(|_| 1.0));
    let relative =
        |c: EmissionColor| emission_spectrum(c, flat).unwrap_or_else(|_| rgb::sampled(|_| 1.0));
    let basis = match color {
        // The image's colours filter the light: its mean value as a grey factor.
        EmissionColor::Blackbody(_) => {
            let s = relative(color);
            std::array::from_fn(|k| {
                let w = [0.2126, 0.7152, 0.0722][k];
                rgb::sampled(|l| s.eval(l) * w)
            })
        }
        EmissionColor::Rgb(c) => {
            // Component `k` alone: the primary's share of the colour's luminance.
            let y = f64::from(crate::import::luma(c));
            if y <= 0.0 {
                [zero(), zero(), zero()]
            } else {
                std::array::from_fn(|k| {
                    let mut one = [0.0; 3];
                    one[k] = 1.0;
                    let share = f64::from(crate::import::luma(one) * c[k]) / y;
                    let s = relative(EmissionColor::Rgb(one));
                    rgb::sampled(|l| s.eval(l) * share)
                })
            }
        }
    };
    SpectralMap {
        placement,
        basis: Arc::new(basis),
    }
}

/// Emission of a lamp's mesh: `luminance` cd/m² with the spectrum of `color`.
pub fn glow(surface: Surface, mesh: &Mesh, color: EmissionColor, cd_m2: f64) -> Surface {
    let uvs = Arc::new(vec![[[0.5; 2]; 3]; mesh.mesh().triangles.len()]);
    let t = TexUse::new(0, ColorSpace::Linear);
    surface
        .with_emission(flat_emission(cd_m2))
        .with_emission_map(emission_map(placement(Arc::new(white()), &t, &uvs), color))
}

/// Map with one colour per triangle.
fn per_triangle(mut list: Vec<[f32; 4]>) -> Result<SpectralMap, String> {
    let n = list.len();
    let w = (n as f64).sqrt().ceil() as usize;
    let h = n.div_ceil(w);
    list.resize(w * h, [0.0; 4]);
    let uvs = (0..n)
        .map(|i| {
            // Texel centres, where the interpolation returns the texel itself.
            [[
                ((i % w) as f32 + 0.5) / w as f32,
                ((i / w) as f32 + 0.5) / h as f32,
            ]; 3]
        })
        .collect();
    let image = Image::new(w, h, list).ok_or("頂点色を画像にできません")?;
    let t = TexUse::new(0, ColorSpace::Linear);
    Ok(SpectralMap {
        placement: placement(Arc::new(image), &t, &Arc::new(uvs)),
        basis: rgb_basis(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::build::lamp_mesh;

    fn ball() -> MeshData {
        let mut m = lamp_mesh(crate::doc::LampShape::Ball(1.0));
        m.normals = Some(
            m.triangles
                .iter()
                .map(|t| t.map(|i| m.positions[i as usize]))
                .collect(),
        );
        m
    }

    #[test]
    fn dividing_a_smooth_ball_approaches_the_sphere() {
        let mut t = corners(&ball(), DAffine3::IDENTITY);
        for _ in 0..2 {
            t = divide(&t, true);
        }
        let g: Vec<_> = t.iter().map(|t| t.map(|c| c.p)).collect();
        let m = mesh(g.iter()).unwrap().unwrap().0;
        assert!(m.mesh().is_closed());
        let v = m.mesh().signed_volume() / (4.0 / 3.0 * std::f64::consts::PI);
        assert!((v - 1.0).abs() < 1e-3, "{v}");
        assert!(g.iter().flatten().all(|p| (p.length() - 1.0).abs() < 1e-3));
    }

    #[test]
    fn a_crease_stays_closed_and_a_sheet_becomes_a_pane() {
        // Flat-shaded ball: every edge is a crease.
        let mut m = lamp_mesh(crate::doc::LampShape::Ball(1.0));
        m.normals = Some(
            m.triangles
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|i| glam::Vec3::from(m.positions[i as usize]));
                    [(b - a).cross(c - a).normalize().to_array(); 3]
                })
                .collect(),
        );
        let t = divide(&corners(&m, DAffine3::IDENTITY), true);
        let g: Vec<_> = t.iter().map(|t| t.map(|c| c.p)).collect();
        assert!(mesh(g.iter()).unwrap().unwrap().0.mesh().is_closed());

        let sheet = lamp_mesh(crate::doc::LampShape::Panel([1.0, 2.0]));
        let s = slab(&corners(&sheet, DAffine3::IDENTITY), 0.01);
        let s = mesh(s.iter()).unwrap().unwrap().0;
        assert!(s.mesh().is_closed());
        assert!((s.mesh().signed_volume() - 0.02).abs() < 1e-6);
    }

    #[test]
    fn metal_index_reproduces_the_colour() {
        use echo_optmat::fresnel::{ComplexIor, energy};
        for r in [0.02, 0.3, 0.64, 0.97] {
            let (n, k) = ior_from_f0(r);
            let got = energy(ComplexIor::real(1.0), ComplexIor::new(n, k), 0.0).reflectance();
            assert!((got - r).abs() < 1e-9, "{r}: {got}");
        }
    }
}
