//! Parts that the liquids share: surfaces of implicit bodies, colour maps on meshes, dyes and tanks.

use std::collections::HashMap;

use echo_core::units::Length;
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;
use rayon::prelude::*;

use crate::ground::sorted;
use crate::rgb;
use crate::shapes::{Surf, V, v};

pub(super) fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Surface `f = 0` of the body `f > 0` in the box `lo..hi` with cells of the side `h`: one point in each
/// cell that the surface crosses, at the mean of the crossings of its edges (surface nets, Gibson 1998).
/// The body must end inside of the box to be closed.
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
                            let t = f64::from(c[a] / (c[a] - c[b]));
                            let mut p = [a & 1, a >> 1 & 1, a >> 2 & 1].map(|x| x as f64);
                            p[axis] = t;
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
    for (cell, p) in cells {
        index.insert(cell, s.v.len() as u32);
        s.v.push(p);
    }
    let step = [1, n[0], n[0] * n[1]];
    let mut keys: Vec<usize> = index.keys().copied().collect();
    keys.sort_unstable();
    for cell in keys {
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

/// Union of two bodies (positive inside, in metres) whose seam is rounded over the length `k`.
pub(super) fn blend(a: f64, b: f64, k: f64) -> f64 {
    let t = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + 0.25 * t * t * k
}

/// Depth inside of a round rod from `a` to `b` whose radius goes from `ra` to `rb`.
pub(super) fn rod(p: V, a: V, b: V, ra: f64, rb: f64) -> f64 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.dot(d).max(1e-30)).clamp(0.0, 1.0);
    ra + (rb - ra) * t - (p - a - d * t).norm()
}

/// Mesh whose material depends on the place: `tone` (0 to 1) picks one of `levels` materials for each
/// triangle.
pub(super) fn painted(
    parts: &mut Vec<Primitive>,
    s: &Surf,
    levels: usize,
    tone: impl Fn(V) -> f64,
    material: impl Fn(f64) -> Result<Material, String>,
) -> Result<(), String> {
    let split = sorted(s, levels, |[a, b, c]| {
        let t = tone((a + b + c) * (1.0 / 3.0));
        ((t * levels as f64) as usize).min(levels - 1)
    });
    for (i, s) in split.into_iter().enumerate() {
        if !s.t.is_empty() {
            parts.push(s.with(material((i as f64 + 0.5) / levels as f64)?)?);
        }
    }
    Ok(())
}

/// Absorption (1/m) of a liquid through which white light keeps the linear sRGB colour `left` after the
/// way `depth`.
pub(super) fn tint(left: [f64; 3], depth: f64) -> impl Fn(Length) -> f64 {
    move |l| -rgb::mix(left, rgb::basis_at(l)).clamp(1e-4, 1.0).ln() / depth
}

/// Clear liquid of the index `n` and an absorption (1/m), in air. The index is the same for all colours, so
/// that a picture needs fewer paths; the fringes of dispersion are left out.
pub(super) fn liquid(n: f64, absorption: impl Fn(Length) -> f64) -> Result<Material, String> {
    let m = MediumSpec::new(rgb::sampled(absorption), crate::flat(0.0), 0.0).map_err(text)?;
    Ok(Material::surface(SpectralSurface::Dielectric {
        glass: Glass::from_function("liquid", [0.3, 0.9], move |_| n),
        alpha: 0.0,
        exterior: None,
        scattering: Scattering::Single,
    })
    .with_interior(m))
}

/// Window glass with one index for all colours.
pub(super) fn plain_glass() -> Result<Material, String> {
    liquid(1.517, |_| 0.0)
}

/// Water at 20 °C with one index for all colours.
pub(super) fn plain_water() -> Result<Material, String> {
    liquid(1.333, |_| 0.0)
}

/// Tank of glass that is open at the top, with the inside `lo..hi` filled with water up to `level`.
pub(super) fn tank(lo: V, hi: V, wall: f64, level: f64) -> Result<Vec<Primitive>, String> {
    let gap = 2e-5;
    let mut glass = Surf::default();
    let (a, b) = (lo - v(wall, wall, wall), hi + v(wall, 0.0, wall));
    let cut = 0.15 * wall;
    for (p, q) in [
        (a, v(b.x, lo.y - gap, b.z)),
        (v(a.x, lo.y, a.z), v(b.x, hi.y, lo.z)),
        (v(a.x, lo.y, hi.z), v(b.x, hi.y, b.z)),
        (v(a.x, lo.y, lo.z + gap), v(lo.x, hi.y, hi.z - gap)),
        (v(hi.x, lo.y, lo.z + gap), v(b.x, hi.y, hi.z - gap)),
    ] {
        glass.add(Surf::block(p, q, cut));
    }
    let water = Surf::cuboid(lo + v(gap, gap, gap), v(hi.x - gap, level, hi.z - gap));
    Ok(vec![
        glass.with(plain_glass()?)?,
        water.with(plain_water()?)?,
    ])
}

/// Light pad for photographs of clear liquids: a white diffuser of 1000 cd/m², as sold for tracing.
pub(super) fn light_pad(lo: V, hi: V) -> Result<Primitive, String> {
    let light = rgb::sampled(|l| 1.4e7 * rgb::d65(l) / 100.0);
    Surf::block(lo, hi, 0.0008)
        .with(Material::lambertian(crate::flat(0.8)).with_emission_spectrum(light))
}

#[cfg(test)]
mod tests {
    use super::*;
    use echo_light::geometry::TriangleMesh;
    use std::f64::consts::PI;

    #[test]
    fn implicit_ball_is_closed_and_has_its_volume() {
        let r = 1.0;
        let s = iso(v(-1.2, -1.2, -1.2), v(1.2, 1.2, 1.2), 0.05, |p| {
            r - p.norm()
        });
        let m = TriangleMesh::new(s.v, s.t).unwrap();
        assert!(m.is_closed());
        assert!((m.signed_volume() / (4.0 / 3.0 * PI) - 1.0).abs() < 0.01);
    }

    #[test]
    fn a_tinted_liquid_keeps_its_colour_after_the_depth() {
        let a = tint([0.8, 0.5, 0.1], 0.02);
        let l = Length::new(560e-9);
        let t = (-a(l) * 0.02).exp();
        assert!((t - rgb::mix([0.8, 0.5, 0.1], rgb::basis_at(l))).abs() < 1e-12);
    }
}
