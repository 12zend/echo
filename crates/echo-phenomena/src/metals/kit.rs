//! Parts that the entries of this section share: a workshop, images in an eyepiece, coloured faces.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::spectral::{Spectrum, cie1931_2deg};
use echo_core::units::Length;
use echo_light::geometry::{Mesh, TriangleMesh};
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_optmat::dispersion::Glass;
use rayon::prelude::*;

use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::stuff::{Kit, fractal, grain};
use crate::{Parts, rgb};

pub(super) const SEED: crate::Input = crate::input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(super) fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

pub(super) fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(super) fn mix(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

/// Body with one index for all colours, so that a path keeps its four wavelengths.
pub(super) fn even(n: f64) -> Glass {
    Glass::from_function("even", [0.3, 0.9], move |_| n)
}

/// Smooth face between `inside` (behind the normal) and `outside` (`None`: air).
pub(super) fn face(inside: f64, outside: Option<f64>) -> Material {
    Material::surface(SpectralSurface::Dielectric {
        glass: even(inside),
        alpha: 0.0,
        exterior: outside.map(even),
        scattering: Scattering::Single,
    })
}

/// Turned about `y` by `turn` and moved.
pub(super) fn put(mut s: Surf, turn: f64, to: V) -> Surf {
    let (a, b) = turn.sin_cos();
    s.map(|q| to + v(q.x * b + q.z * a, q.y, q.z * b - q.x * a));
    s
}

/// Body with smooth parts and sharp seams between them.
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

/// Spectral radiance of daylight-white light (D65) with the luminance `nits` (cd/m²).
pub(super) fn white(nits: f64) -> Spectrum {
    let y: f64 = (360..=830)
        .map(|nm| {
            let l = Length::new(f64::from(nm) * 1e-9);
            683.0 * rgb::d65(l) * cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum();
    rgb::sampled(|l| nits * rgb::d65(l) / y)
}

/// Panel `c ± a ± b` that shines with `nits` along `a × b`.
pub(super) fn panel(c: V, a: V, b: V, nits: f64) -> Result<Primitive, String> {
    Surf::grid(1, 1, false, |u, w| {
        c + a * (2.0 * u - 1.0) + b * (2.0 * w - 1.0)
    })
    .with(Material::lambertian(crate::flat(0.8)).with_emission_spectrum(white(nits)))
}

/// Table of linear sRGB reflectances over the unit square.
fn image(n: [usize; 2], f: impl Fn(f64, f64) -> [f64; 3] + Sync) -> Result<Arc<Image>, String> {
    let texels = (0..n[0] * n[1])
        .into_par_iter()
        .map(|i| {
            let at = |i: usize, n: usize| (i as f64 + 0.5) / n as f64;
            let c = f(at(i % n[0], n[0]), at(i / n[0], n[1])).map(|x| x.clamp(0.0, 1.0) as f32);
            [c[0], c[1], c[2], 1.0]
        })
        .collect();
    Ok(Arc::new(Image::new(n[0], n[1], texels).ok_or("image")?))
}

fn map(image: Arc<Image>, uvs: Vec<[[f32; 2]; 3]>) -> SpectralMap {
    SpectralMap {
        placement: Placement {
            image,
            uvs: Arc::new(uvs),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        },
        basis: Arc::new(std::array::from_fn(|k| {
            rgb::sampled(|l| rgb::basis_at(l)[k])
        })),
    }
}

/// Surface in the colours of a picture with `n` texels; `at` gives the place of a point on it, 0 to 1.
pub(super) fn coloured(
    s: Surf,
    n: [usize; 2],
    colour: impl Fn(f64, f64) -> [f64; 3] + Sync,
    at: impl Fn(V) -> [f64; 2],
    m: Material,
) -> Result<Primitive, String> {
    let place = |i: u32| at(s.v[i as usize]).map(|x| x as f32);
    let uvs = s.t.iter().map(|t| t.map(place)).collect();
    s.round(m.with_reflectance_map(map(image(n, colour)?, uvs)))
}

/// White ground for [`coloured`]: index and roughness of its face, relief (m) over the length `size`.
pub(super) fn canvas(
    size: f64,
    index: f64,
    alpha: f64,
    relief: f64,
    seed: u32,
) -> Result<Material, String> {
    Kit {
        tones: vec![rgb::reflectance([0.86; 3]), rgb::reflectance([0.995; 3])],
        tone: grain(0.6, (0.0, 1.0), vec![fractal([size; 3], 5, 0.5, seed)]),
        index,
        alpha: grain(
            alpha,
            (0.03, 0.9),
            vec![fractal([size; 3], 4, 0.25 * alpha, seed + 1)],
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

/// Radius of the image in the eyepiece, m.
const FIELD: f64 = 0.010;
const UP: f64 = 0.012;
/// Pixels along a side of the image.
pub(super) const N: usize = 1200;
pub(super) const EYEPIECE: View = View::new([0.0, UP, 0.12], [0.0, UP, 0.0], 9.9, Light::Void);

/// Image of a microscope behind the field stop, 20 mm wide as the eyepiece shows it. `f` is the light at a
/// place, −1 to 1 from the middle, `y` up, 1 for a perfect mirror under the lamp.
pub(super) fn eyepiece(f: impl Fn(f64, f64) -> [f64; 3] + Sync) -> Result<Parts, String> {
    let s = Surf::grid(1, 1, false, |a, b| {
        v(FIELD * (2.0 * a - 1.0), UP + FIELD * (2.0 * b - 1.0), 0.0)
    });
    let uvs =
        s.t.iter()
            .map(|t| t.map(|i| [(i % 2) as f32, (i / 2) as f32]))
            .collect();
    let image = image([N, N], |a, b| {
        let (x, y) = (2.0 * a - 1.0, 2.0 * b - 1.0);
        let w = smooth(1.0, 0.994, x.hypot(y));
        if w > 0.0 {
            f(x, y).map(|c| c * w)
        } else {
            [0.0; 3]
        }
    })?;
    // Luminance of the image of a bright-field microscope: a few hundred cd/m² (setting).
    let m = Material::lambertian(crate::flat(0.0))
        .with_emission_spectrum(white(500.0))
        .with_emission_map(map(image, uvs));
    Ok(vec![s.with(m)?].into())
}

/// Share of the light of a full cone of the aperture `na` that comes back into the same lens from a mirror
/// face with the slope `s`: the overlap of two equal circles that the reflection moves apart by `sin 2θ`.
///
/// Terms: PH-08-011
pub(super) fn bright_field(s: f64, na: f64) -> f64 {
    let u = (2.0 * s.abs().atan()).sin() / (2.0 * na);
    if u >= 1.0 || s.abs() >= 1.0 {
        return 0.0;
    }
    2.0 / PI * (u.acos() - u * (1.0 - u * u).sqrt())
}

/// Surface `f = 0` of the body `f > 0` in the box `lo..hi` with cells of the side `h`: one point in each
/// cell that the surface crosses, at the mean of the crossings of its edges (surface nets, Gibson 1998).
pub(super) fn iso(lo: V, hi: V, h: f64, f: impl Fn(V) -> f64 + Sync) -> Surf {
    let n = [hi.x - lo.x, hi.y - lo.y, hi.z - lo.z].map(|s| (s / h).ceil().max(1.0) as usize + 1);
    let at = |c: [usize; 3]| (c[2] * n[1] + c[1]) * n[0] + c[0];
    let place = |q: usize| [q % n[0], q / n[0] % n[1], q / (n[0] * n[1])];
    let node = |c: [usize; 3]| lo + v(c[0] as f64, c[1] as f64, c[2] as f64) * h;
    let values: Vec<f32> = (0..n[0] * n[1] * n[2])
        .into_par_iter()
        .map(|q| {
            let y = f(node(place(q))) / h;
            if y == 0.0 { 1e-6 } else { y as f32 }
        })
        .collect();
    let points: Vec<(usize, V)> = (0..values.len())
        .into_par_iter()
        .filter_map(|q| {
            let c = place(q);
            if (0..3).any(|k| c[k] + 1 >= n[k]) {
                return None;
            }
            let corner = |b: usize| [c[0] + (b & 1), c[1] + (b >> 1 & 1), c[2] + (b >> 2 & 1)];
            let val: [f32; 8] = std::array::from_fn(|b| values[at(corner(b))]);
            if val.iter().all(|x| *x > 0.0) || val.iter().all(|x| *x <= 0.0) {
                return None;
            }
            let (mut sum, mut all) = (v(0.0, 0.0, 0.0), 0.0);
            for a in 0..8usize {
                for axis in 0..3 {
                    let b = a | 1 << axis;
                    if b == a || (val[a] > 0.0) == (val[b] > 0.0) {
                        continue;
                    }
                    let mut p = [a & 1, a >> 1 & 1, a >> 2 & 1].map(|x| x as f64);
                    p[axis] = f64::from(val[a] / (val[a] - val[b]));
                    sum = sum + v(p[0], p[1], p[2]);
                    all += 1.0;
                }
            }
            Some((q, node(c) + sum * (h / all)))
        })
        .collect();
    let mut s = Surf::default();
    let mut index = vec![u32::MAX; values.len()];
    for (q, p) in &points {
        index[*q] = s.v.len() as u32;
        s.v.push(*p);
    }
    let step = [1, n[0], n[0] * n[1]];
    for (q, _) in points {
        let c = place(q);
        for axis in 0..3 {
            let (b, d) = ((axis + 1) % 3, (axis + 2) % 3);
            if c[b] == 0 || c[d] == 0 {
                continue;
            }
            let (inside, next) = (values[q] > 0.0, values[q + step[axis]] > 0.0);
            if inside == next {
                continue;
            }
            let r = [q, q - step[b], q - step[b] - step[d], q - step[d]].map(|c| index[c]);
            if r.contains(&u32::MAX) {
                continue;
            }
            let r = if inside { r } else { [r[0], r[3], r[2], r[1]] };
            s.push(r[0], r[1], r[2]);
            s.push(r[0], r[2], r[3]);
        }
    }
    s
}

/// Cells around points strewn one to a unit square, moved from its middle by up to `loose` halves. Distance to
/// the nearest border (about), and the number of the cell.
pub(super) fn cells(rng: &echo_core::rng::Rng, set: u32, x: f64, y: f64, loose: f64) -> (f64, u32) {
    let (i, j) = (x.floor() as i64, y.floor() as i64);
    let point = |i: i64, j: i64| {
        let k = ((i as u32) & 0xFFFF) << 16 | ((j as u32) & 0xFFFF);
        let u = |c| 0.5 + loose * (rng.uniform_f64(k, set, c) - 0.5);
        ([i as f64 + u(0), j as f64 + u(1)], k)
    };
    let mut best = ([0.0; 2], 0, f64::INFINITY);
    for a in -2..=2 {
        for b in -2..=2 {
            let (p, k) = point(i + a, j + b);
            let d = (p[0] - x).hypot(p[1] - y);
            if d < best.2 {
                best = (p, k, d);
            }
        }
    }
    let (o, own, _) = best;
    let mut edge = f64::INFINITY;
    for a in -2..=2 {
        for b in -2..=2 {
            let (p, k) = point(i + a, j + b);
            if k != own {
                let d = [p[0] - o[0], p[1] - o[1]];
                let l = d[0].hypot(d[1]);
                let m = [0.5 * (p[0] + o[0]) - x, 0.5 * (p[1] + o[1]) - y];
                edge = edge.min((m[0] * d[0] + m[1] * d[1]) / l);
            }
        }
    }
    (edge, own)
}

/// Corner of a workshop: a top of the material `table` at `y = 0`, a painted wall behind, a wide window at the left
/// and a pale ceiling, for things that stand on a bench. `size` is the half width of the bench, m, `nits` the light of
/// the window. The room is a setting, not part of the phenomenon.
pub(super) fn workshop(
    mut parts: Parts,
    table: Material,
    size: f64,
    nits: f64,
) -> Result<Parts, String> {
    let s = size;
    let (back, side) = (-1.3 * s, 2.6 * s);
    let mut wall = Surf::cuboid(v(-3.0 * s, -s, back - 0.1), v(side, 3.2 * s, back));
    wall.add(Surf::cuboid(
        v(side, -s, back - 0.1),
        v(side + 0.1, 3.2 * s, 4.0 * s),
    ));
    wall.add(Surf::cuboid(
        v(-3.0 * s, -s, back),
        v(side, -s + 0.02, 4.0 * s),
    ));
    // Face to the back, behind the camera, so that shiny things have a room to show.
    wall.add(Surf::cuboid(
        v(-3.0 * s, -s, 4.0 * s),
        v(side, 3.2 * s, 4.0 * s + 0.1),
    ));
    let top = Surf::block(
        v(-1.5 * s, -0.04, back + 0.02 * s),
        v(1.5 * s, 0.0, 1.4 * s),
        0.003,
    );
    parts.primitives.extend([
        top.with(table)?,
        wall.with(crate::stuff::plaster([0.36, 0.36, 0.34], 881)?)?,
        panel(
            v(-2.4 * s, 1.3 * s, 0.5 * s),
            v(0.0, 0.0, -1.3 * s),
            v(-0.2 * s, 1.0 * s, 0.0),
            nits,
        )?,
        panel(
            v(0.0, 3.1 * s, 1.2 * s),
            v(0.0, 0.0, 2.4 * s),
            v(2.4 * s, 0.0, 0.0),
            0.16 * nits,
        )?,
    ]);
    Ok(parts)
}

/// Linear sRGB of a sample with the reflectance `r` in daylight.
pub(super) fn seen(r: &Spectrum) -> [f64; 3] {
    let (mut xyz, mut y) = ([0.0; 3], 0.0);
    for nm in (380..=780).step_by(5) {
        let l = Length::new(f64::from(nm) * 1e-9);
        let (c, e) = (cie1931_2deg().eval(l), rgb::d65(l));
        y += c[1] * e;
        (0..3).for_each(|k| xyz[k] += c[k] * e * r.eval(l));
    }
    echo_observer::output::xyz_to_linear_srgb(xyz.map(|x| x / y)).map(|x| x.max(0.0))
}

/// Wall of glass without bending of the light: a film so thin that it sends back about the 8 % of two faces of glass
/// in all colours.
pub(super) fn wall() -> Material {
    crate::surfaces::bare(vec![crate::surfaces::layer(
        |_| 1.52,
        echo_light::integrator::extended::ScalarField::Uniform(5.0e-8),
    )])
}
