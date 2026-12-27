//! Parts that the entries of this section share.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_core::spectral::Spectrum;
use echo_core::units::Length;
use echo_light::geometry::{HerdCopy, Mesh, TriangleMesh};
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;
use rayon::prelude::*;

use crate::shapes::{Surf, V, v};
use crate::stuff::{Kit, fractal, grain};
use crate::{Cx, Parts, library, rgb};

pub(super) fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

pub(super) fn gravity(cx: &Cx) -> Result<f64, String> {
    cx.si("env.planet.surface_gravity")
}

pub(super) fn mix(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

pub(super) fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Normal deviate from two even ones.
pub(super) fn normal(a: f64, b: f64) -> f64 {
    (-2.0 * a.max(1e-300).ln()).sqrt() * (2.0 * PI * b).cos()
}

/// Even numbers of the item `i` in the set `set`.
pub(super) fn dice(rng: &Rng, i: usize, set: u32) -> impl Fn(u32) -> f64 + '_ {
    move |k| rng.uniform_f64(i as u32, set, k)
}

/// Clear body with one index for all colours, so that a picture needs fewer paths; the fringes of
/// dispersion are left out.
pub(super) fn still(id: &str) -> Result<Glass, String> {
    let n = library::clear(id)?
        .refractive_index(Length::new(550e-9))
        .map_err(text)?;
    Ok(Glass::from_function(id, [0.3, 0.9], move |_| n))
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

/// Absorption (1/m) that leaves the colour `left` of white light after the way `depth` (m).
pub(super) fn tint(left: [f64; 3], depth: f64) -> Result<MediumSpec, String> {
    let a = rgb::sampled(|l| -rgb::mix(left, rgb::basis_at(l)).clamp(1e-4, 1.0).ln() / depth);
    MediumSpec::new(a, crate::flat(0.0), 0.0).map_err(text)
}

/// Turned about `y` by `turn` and moved.
pub(super) fn put(mut s: Surf, turn: f64, to: V) -> Surf {
    let (a, b) = turn.sin_cos();
    s.map(|q| to + v(q.x * b + q.z * a, q.y, q.z * b - q.x * a));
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

/// The same thing in one place, unturned.
pub(super) fn copy(mesh: usize, at: V, scale: f64) -> HerdCopy {
    HerdCopy {
        mesh: mesh as u32,
        rotation: echo_core::math::Mat3::identity(),
        scale,
        position: at,
    }
}

/// Smooth paint or plastic of the colour `c`.
pub(super) fn paint(c: [f64; 3], alpha: f64) -> Result<Material, String> {
    crate::surfaces::coat(rgb::reflectance(c), "N-BK7", Vec::new(), alpha)
}

/// Nearly white ground that takes its colour from a picture: a little uneven over the length `size`, with a
/// face of the index `index` and the roughness `alpha`, and hills of the height `relief` over that length.
pub(super) fn canvas(size: f64, index: f64, alpha: f64, relief: f64, seed: u32) -> Kit {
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
}

/// Table of colours with `n` texels, `pixel(u, w)` over the unit square.
pub(super) fn image(
    n: [usize; 2],
    pixel: impl Fn(f64, f64) -> [f64; 3] + Sync,
) -> Result<Arc<Image>, String> {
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
    Ok(Arc::new(Image::new(n[0], n[1], texels).ok_or("image")?))
}

/// The picture laid on the surface, whose points have the places `at` on it.
pub(super) fn laid(image: Arc<Image>, s: &Surf, at: impl Fn(V) -> [f64; 2]) -> SpectralMap {
    let basis: Arc<[Spectrum; 3]> = Arc::new(std::array::from_fn(|k| {
        rgb::sampled(|l| rgb::basis_at(l)[k])
    }));
    let place = |i: u32| at(s.v[i as usize]).map(|x| x as f32);
    SpectralMap {
        placement: Placement {
            image,
            uvs: Arc::new(s.t.iter().map(|t| t.map(place)).collect()),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        },
        basis,
    }
}

/// Surface that takes the colours of a picture; `at` gives the place of a point on it.
pub(super) fn pictured(
    s: Surf,
    n: [usize; 2],
    pixel: impl Fn(f64, f64) -> [f64; 3] + Sync,
    at: impl Fn(V) -> [f64; 2],
    m: Material,
) -> Result<Primitive, String> {
    let map = laid(image(n, pixel)?, &s, at);
    s.round(m.with_reflectance_map(map))
}

/// Meshes, copies and the material of a herd.
pub(super) type Herded = (Vec<Arc<Mesh>>, Vec<HerdCopy>, Material);

/// Shares of a mesh and its material of an entry of the catalogue, to be used elsewhere.
pub(super) fn borrowed(cx: &Cx, id: &str, given: &[(&str, f64)]) -> Result<Vec<Herded>, String> {
    let given: Vec<(String, f64)> = given.iter().map(|(k, x)| ((*k).to_string(), *x)).collect();
    let parts = crate::find(id)
        .ok_or("no such entry")?
        .build(cx.params, &given, 0.0)?;
    Ok(parts
        .primitives
        .into_iter()
        .filter_map(|p| match p.shape {
            echo_light::integrator::PrimitiveShape::Many(h) => {
                Some((h.meshes().to_vec(), h.copies().to_vec(), p.material))
            }
            _ => None,
        })
        .collect())
}

/// Everything of an entry of the catalogue.
pub(super) fn place(cx: &Cx, id: &str, given: &[(&str, f64)]) -> Result<Parts, String> {
    let given: Vec<(String, f64)> = given.iter().map(|(k, x)| ((*k).to_string(), *x)).collect();
    crate::find(id)
        .ok_or("no such entry")?
        .build(cx.params, &given, 0.0)
}

/// Mesh with the normals of the smooth surface, from a list of parts with sharp seams between them.
pub(super) fn joined(parts: Vec<Surf>) -> Result<Mesh, String> {
    let (mut p, mut t, mut n) = (Vec::new(), Vec::new(), Vec::new());
    for s in parts {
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

/// White light of the luminance `nits` seen through a filter of the colour `c`.
pub(super) fn glowing(c: [f64; 3], nits: f64) -> Material {
    let (w, c) = (white(nits), rgb::reflectance(c));
    Material::lambertian(crate::flat(0.0))
        .with_emission_spectrum(rgb::sampled(|l| w.eval(l) * c.eval(l)))
}

/// Large panel at the height `y` that looks down, of the luminance `nits`: the light of a room.
pub(super) fn ceiling(y: f64, half: f64, nits: f64) -> Result<Primitive, String> {
    let s = Surf::grid(1, 1, false, |a, b| {
        v(half * (2.0 * b - 1.0), y, half * (2.0 * a - 1.0))
    });
    s.with(Material::lambertian(crate::flat(0.8)).with_emission_spectrum(white(nits)))
}

/// Sheet of clean window glass: it takes a little light and shows no reflections.
pub(super) fn pane() -> Material {
    crate::surfaces::sheet_of(
        echo_light::integrator::extended::surface::SheetKind::Filter(rgb::reflectance([
            0.9, 0.92, 0.91,
        ])),
    )
}

/// Upright rectangle in the plane `z`, front to the viewer.
pub(super) fn upright_sheet(x: (f64, f64), y: (f64, f64), z: f64) -> Surf {
    Surf::grid(1, 1, false, |a, b| {
        v(x.0 + (x.1 - x.0) * a, y.0 + (y.1 - y.0) * b, z)
    })
}

/// Choice of the surroundings.
pub(super) const BACKDROP: crate::Input =
    crate::input("backdrop", "机と明かり（0 か 1）", "1", 1.0, 0.0, 1.0);

/// Table by a large soft window, for small things: light that has to find its way through glass and water
/// comes from a wide face here. The top of the table is at `y = 0`.
pub(super) fn stage(cx: &Cx, mut parts: Parts, table: Material) -> Result<Parts, String> {
    if cx.get("backdrop") < 0.5 {
        return Ok(parts);
    }
    let rng = Rng::new(17, 0x57A6);
    let (meshes, copies) = crate::places::boards(
        &rng,
        1,
        ([-1.1, -0.75], [1.1, 0.7]),
        0.0,
        (0.145, 9.0, 0.03),
    )?;
    let panel = |c: V, a: V, b: V, nits: f64| {
        Surf::grid(1, 1, false, |u, w| {
            c + a * (2.0 * u - 1.0) + b * (2.0 * w - 1.0)
        })
        .with(Material::lambertian(crate::flat(0.8)).with_emission_spectrum(white(nits)))
    };
    let mut wall = Surf::cuboid(v(-3.0, -1.0, -1.5), v(3.0, 2.6, -1.4));
    wall.add(Surf::cuboid(v(2.4, -1.0, -1.5), v(2.5, 2.6, 2.5)));
    wall.add(Surf::cuboid(v(-3.0, -1.0, -1.5), v(3.0, -0.9, 2.5)));
    parts.primitives.extend([
        crate::places::herd(meshes, copies, table),
        wall.with(crate::stuff::plaster([0.42, 0.41, 0.38], 18)?)?,
        // Window at the left, looking to the right and a little down, and a pale ceiling.
        panel(
            v(-1.5, 0.95, 0.1),
            v(0.0, 0.0, -0.9),
            v(-0.16, 0.75, 0.0),
            4000.0,
        )?,
        panel(v(0.0, 2.2, 0.4), v(0.0, 0.0, 1.8), v(2.0, 0.0, 0.0), 700.0)?,
    ]);
    Ok(parts)
}
