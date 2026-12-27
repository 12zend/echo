//! Frost, boiling, cooking, stains, crystals: chemistry and heat at home.
//!
//! The entries compute a field (degree of a reaction, water content, thickness of a film) over a surface and
//! turn it into colour with the optics of the layer: Kubelka and Munk for scattering layers, Beer and Lambert
//! for clear ones.
//!
//! Terms: PH-27-001, PH-27-021, PH-11-016

mod bread;
mod food;
mod stains;

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::spectral::Spectrum;
use echo_light::integrator::extended::grain::{Grain, Term};
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;

use crate::gallery::Setting;
use crate::shapes::{Surf, V, v};
use crate::stuff::{Kit, fractal, grain};
use crate::surfaces::{bare, layer};
use crate::{Phenomenon, library, rgb, surfaces};

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    food::FRIED_EGG,
    food::CARAMEL,
    food::CUT_APPLE,
    food::CHOCOLATE_BLOOM,
    bread::BREAD_DOUGH,
    bread::DEEP_FRY,
    bread::MOLDY_BREAD,
    stains::CURLED_PAPER,
    stains::WET_CLOTH,
    stains::INK_STAIN,
    stains::WICKING,
    stains::DUSTY_SHELF,
    stains::SOAP_CLEAN,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("fried_egg", Setting::Place("room")),
    ("caramel", Setting::Place("room")),
    ("cut_apple", Setting::Place("room")),
    ("chocolate_bloom", Setting::Place("room")),
    ("bread_dough", Setting::Place("room")),
    ("deep_fry", Setting::Place("room")),
    ("moldy_bread", Setting::Place("room")),
    ("curled_paper", Setting::Place("room")),
    ("wet_cloth", Setting::Place("room")),
    ("ink_stain", Setting::Place("room")),
    ("wicking", Setting::Place("room")),
    ("dusty_shelf", Setting::Place("room")),
    ("soap_clean", Setting::Place("room")),
];

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Wavelengths (nm) that stand for red, green and blue in the colour of a layer.
const RGB: [f64; 3] = [610.0, 550.0, 465.0];

fn mix(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Reflectance of a layer that scatters `sd` (coefficient times depth) and swallows nothing, over a ground of
/// the reflectance `under` (Kubelka & Munk 1931).
fn over(under: f64, sd: f64) -> f64 {
    let q = (1.0 - under) * sd;
    (under + q) / (1.0 + q)
}

/// Nearly white ground whose colour comes from a chart: `vary` is how much its brightness changes from
/// place to place over the length `size`.
fn ground(vary: f64, size: f64, index: f64, alpha: Grain, relief: Vec<Term>, seed: u32) -> Kit {
    Kit {
        tones: vec![
            rgb::reflectance([1.0 - vary; 3]),
            rgb::reflectance([0.995; 3]),
        ],
        tone: grain(0.6, (0.0, 1.0), vec![fractal([size; 3], 5, 0.5, seed)]),
        index,
        alpha,
        relief: (!relief.is_empty()).then(|| grain(0.0, (-1.0, 1.0), relief)),
        through: 0.0,
        lying: false,
    }
}

/// Surface whose colour follows computed values: `at` gives every point its place on a `chart` over the unit
/// square, and `kind` the material. The shading of the whole is smooth across the materials.
fn charted(
    s: Surf,
    at: &[[f64; 2]],
    chart: impl Fn(f64, f64) -> [f64; 3],
    kind: impl Fn(usize) -> usize,
    materials: Vec<Material>,
) -> Result<Vec<Primitive>, String> {
    const N: [usize; 2] = [192, 64];
    let texels = (0..N[0] * N[1])
        .map(|i| {
            let q = |i: usize, n: usize| i as f64 / (n - 1) as f64;
            let c = chart(q(i % N[0], N[0]), q(i / N[0], N[1]));
            let c = c.map(|x| x.clamp(0.0, 1.0) as f32);
            [c[0], c[1], c[2], 1.0]
        })
        .collect();
    let image = Arc::new(Image::new(N[0], N[1], texels).ok_or("chart")?);
    let basis: Arc<[Spectrum; 3]> = Arc::new(std::array::from_fn(|k| {
        rgb::sampled(|l| rgb::basis_at(l)[k])
    }));
    let place = |i: u32| -> [f32; 2] {
        let p = at[i as usize];
        std::array::from_fn(|k| {
            ((p[k].clamp(0.0, 1.0) * (N[k] - 1) as f64 + 0.5) / N[k] as f64) as f32
        })
    };
    let mut triangles: Vec<Vec<[u32; 3]>> = vec![Vec::new(); materials.len()];
    for t in &s.t {
        triangles[kind(t[0] as usize).min(materials.len() - 1)].push(*t);
    }
    let whole = s.mesh(true)?;
    let whole = whole.mesh();
    let normals = whole.normals.clone().ok_or("normals")?;
    let mut out = Vec::new();
    for (t, m) in triangles.into_iter().zip(materials) {
        if t.is_empty() {
            continue;
        }
        let uvs = Arc::new(t.iter().map(|t| t.map(place)).collect());
        // Only the points in use, so that the box around the part is its own.
        let mut names = std::collections::HashMap::new();
        let mut used = Vec::new();
        let t = t
            .into_iter()
            .map(|t| {
                t.map(|i| {
                    *names.entry(i).or_insert_with(|| {
                        used.push(i as usize);
                        used.len() as u32 - 1
                    })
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
        out.push(Primitive::new(
            echo_light::geometry::Mesh::new(mesh),
            m.with_reflectance_map(map),
        ));
    }
    Ok(out)
}

/// Thin wall of glass that light crosses without a change of direction, `thick` metres.
fn pane(thick: f64) -> Result<Material, String> {
    let g = library::clear("N-BK7")?;
    Ok(bare(vec![layer(
        move |l| g.refractive_index(l).unwrap_or(f64::NAN),
        ScalarField::Uniform(thick),
    )]))
}

/// Clear body of the same index at all wavelengths.
fn plain(name: &str, n: f64) -> Glass {
    Glass::from_function(name, [0.3, 0.9], move |_| n)
}

/// Smooth boundary of a liquid or a bubble: `inside` lies behind the normal, `outside` is air when it is not
/// given.
fn liquid(inside: Glass, outside: Option<Glass>, medium: Option<MediumSpec>) -> Material {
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

/// Absorption and scattering coefficients (1/m) against the wavelength in nm.
fn medium(
    a: impl Fn(f64) -> f64,
    s: impl Fn(f64) -> f64,
    g: f64,
) -> Result<MediumSpec, String> {
    let of = |f: &dyn Fn(f64) -> f64| rgb::sampled(|l| f(l.value() * 1e9));
    MediumSpec::new(of(&a), of(&s), g).map_err(text)
}

/// Tumbler with the inner radius `r`, filled up to `level` above the table. Light passes from glass to liquid
/// without a layer of air between them, and the liquid climbs a little at the wall (contact angle 20°).
fn tumbler(
    r: f64,
    high: f64,
    wall: f64,
    level: f64,
    medium: Option<MediumSpec>,
) -> Result<Vec<Primitive>, String> {
    let (foot, round) = (0.006, 0.004);
    // Inner face from the middle of the bottom to the rim.
    let bend = |i: u32| {
        let (s, c) = (0.5 * PI * f64::from(i) / 8.0).sin_cos();
        (r - round + round * s, foot + round - round * c)
    };
    let climb = 2.7e-3 * (2.0 * (1.0 - 20f64.to_radians().sin())).sqrt();
    let edge = level + climb;
    let wet = level > foot + round + 0.001 && edge < high - 0.001;
    let mut inner = vec![(0.0, foot)];
    inner.extend((0..=8).map(bend));
    let mut dry = Vec::new();
    if wet {
        inner.push((r, edge));
        dry.push((r, edge));
    } else {
        dry.clone_from(&inner);
    }
    let mut shell = vec![(0.0, 0.0), (r + wall - 0.0015, 0.0), (r + wall, 0.0015), (r + wall, high)];
    shell.extend((1..8).map(|i| {
        let (s, c) = (PI * f64::from(i) / 8.0).sin_cos();
        (r + 0.5 * wall + 0.5 * wall * c, high + 0.5 * wall * s)
    }));
    shell.push((r, high));
    shell.extend(dry.iter().rev().copied());
    let mut parts = vec![Surf::lathe(&shell, 160).round(surfaces::clear("N-BK7")?)?];
    if wet {
        let water = library::clear("water")?;
        // The liquid seen from the glass: its outside is on the side of the glass.
        let side = Surf::lathe(&inner, 160);
        parts.push(side.round(liquid(
            water.clone(),
            Some(library::clear("N-BK7")?),
            medium.clone(),
        ))?);
        let top: Vec<(f64, f64)> = (0..=40)
            .map(|i| {
                let q = r * (1.0 - (f64::from(i) / 40.0).powi(2));
                (q, level + climb * (-(r - q) / 2.7e-3).exp())
            })
            .collect();
        parts.push(Surf::lathe(&top, 160).round(liquid(water, None, medium))?);
    }
    Ok(parts)
}

/// Turned about `y` by `turn`, tipped about `x` by `tip` before that, and moved.
fn put(mut s: Surf, turn: f64, tip: f64, to: V) -> Surf {
    let ((a, b), (c, d)) = (turn.sin_cos(), tip.sin_cos());
    s.map(|p| {
        let q = v(p.x, p.y * d - p.z * c, p.y * c + p.z * d);
        to + v(q.x * b + q.z * a, q.y, q.z * b - q.x * a)
    });
    s
}

/// Ball stretched to the half axes `h` around `c`.
fn ball(c: V, h: V, n: usize) -> Surf {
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
