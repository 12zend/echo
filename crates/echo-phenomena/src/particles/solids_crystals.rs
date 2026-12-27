//! Crystals with their faces: quartz, fluorite and pyrite on rock.
//!
//! Terms: PH-22-001

use std::f64::consts::PI;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_light::integrator::{Material, Scattering, SpectralSurface};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;

use super::faces::{Face, Lattice, apart, backdrop, fan, lump, polygons, rock, strips};
use crate::gallery::{Light, View};
use crate::places::upright;
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::band;
use crate::{Cx, Group, Parts, Phenomenon, input, rgb, stuff};

type Polys = Vec<Vec<V>>;

/// `n² = 1 + Σ B λ²/(λ² − C)` with an added constant; `C` in µm².
fn sellmeier(add: f64, terms: [(f64, f64); 3], l: Length) -> f64 {
    let x = (l.value() * 1e6).powi(2);
    (1.0 + add + terms.iter().map(|(b, c)| b * x / (x - c)).sum::<f64>()).sqrt()
}

/// Ordinary index of quartz (Ghosh 1999, *Opt. Commun.* 163, 95; coefficients from memory, unverified). The
/// extraordinary index is higher by 0.009 and is left out.
pub(super) fn quartz_index(l: Length) -> f64 {
    let t = [
        (1.070_440_83, 0.010_058_599_7),
        (1.102_022_42, 100.0),
        (0.0, 0.0),
    ];
    sellmeier(0.286_041_41, t, l)
}

/// Index of fluorite (Malitson 1963, *Appl. Opt.* 2, 1103; coefficients from memory, unverified).
pub(super) fn fluorite_index(l: Length) -> f64 {
    let t = [
        (0.567_588_8, 0.050_263_605 * 0.050_263_605),
        (0.471_091_4, 0.100_390_9 * 0.100_390_9),
        (3.848_472_3, 34.649_040 * 34.649_040),
    ];
    sellmeier(0.0, t, l)
}

/// Sodium line. The clear crystals have one index for all colours, that at this line: their prisms are too
/// weak for visible spectra at this size.
pub(super) const SODIUM: Length = Length::new(589.3e-9);

/// Clear crystal with an absorption (1/m) and a scattering (1/m) by fine inclusions.
pub(super) fn gem(
    name: &str,
    index: f64,
    absorbs: impl Fn(Length) -> f64,
    scatters: f64,
) -> Result<Material, String> {
    let glass = Glass::from_function(name, [0.3, 0.9], move |_| index);
    let m = Material::surface(SpectralSurface::Dielectric {
        glass,
        alpha: 0.0,
        exterior: None,
        scattering: Scattering::Single,
    });
    let medium = MediumSpec::new(rgb::sampled(absorbs), crate::flat(scatters), 0.6)
        .map_err(|e| format!("{e:?}"))?;
    Ok(m.with_interior(medium))
}

/// Pyrite. Reflectance rising from 0.38 in the violet to 0.55 in the red (values of the kind of the COM
/// tables for ore minerals, unverified); the index is held at 2.9 and `k` follows from them.
fn pyrite() -> Result<Material, String> {
    let r = [
        (360.0, 0.36),
        (420.0, 0.40),
        (460.0, 0.45),
        (500.0, 0.49),
        (546.0, 0.52),
        (589.0, 0.535),
        (650.0, 0.545),
        (830.0, 0.55),
    ];
    let n = 2.9f64;
    let k = r.map(|(l, r)| {
        (
            l,
            ((r * (n + 1.0).powi(2) - (n - 1.0).powi(2)) / (1.0 - r)).sqrt(),
        )
    });
    Ok(Material::surface(SpectralSurface::Conductor {
        n: crate::flat(n),
        k: crate::spectrum(&k)?,
        alpha: 0.012,
        scattering: Scattering::Single,
    }))
}

/// Faces of a cube with uneven growth, and one corner cleaved along {111}.
pub(super) fn cube(half: f64, uneven: impl Fn(u32) -> f64, cleaved: bool) -> Vec<Face> {
    let lattice = Lattice::cubic();
    let mut f: Vec<Face> = (0..6u32)
        .map(|i| {
            let mut m = [0.0; 3];
            m[i as usize / 2] = if i % 2 == 0 { 1.0 } else { -1.0 };
            Face {
                n: lattice.normal(m),
                d: half * (1.0 + 0.12 * (uneven(i) - 0.5)),
            }
        })
        .collect();
    if cleaved {
        f.push(Face {
            n: lattice.normal([1.0, -1.0, 1.0]),
            d: half * 1.42,
        });
    }
    f
}

pub(super) fn turned(p: Polys, r: &Mat3<f64>, at: V) -> Polys {
    p.into_iter()
        .map(|f| f.into_iter().map(|q| r.mul_vec(q) + at).collect())
        .collect()
}

pub(super) fn surf(p: &Polys) -> Surf {
    let mut s = Surf::default();
    p.iter().for_each(|f| fan(&mut s, f));
    s
}

/// Cell of quartz, Å.
const QUARTZ: [f64; 2] = [4.913, 5.405];

/// Faces of quartz: the prism {10-10}, the rhombohedra r {10-11} and z {01-11} at the upper end. The faces
/// of the prism grow at slightly different speeds, z faster than r, so that it gets smaller.
pub(super) fn quartz(radius: f64, length: f64, u: impl Fn(u32) -> f64) -> Vec<Face> {
    let l = Lattice::hexagonal(QUARTZ[1] / QUARTZ[0]);
    // Around the axis: r and z in turn.
    let round = [
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
        [1.0, -1.0],
    ];
    let mut f = vec![Face {
        n: v(0.0, -1.0, 0.0),
        d: 0.0,
    }];
    let tilt = l.normal([1.0, 0.0, 1.0]).y;
    for (i, [h, k]) in round.into_iter().enumerate() {
        let j = i as u32;
        f.push(Face {
            n: l.normal([h, k, 0.0]),
            d: radius * (0.82 + 0.36 * u(j)),
        });
        let slow = if i % 2 == 0 { 0.0 } else { 0.35 * radius };
        f.push(Face {
            n: l.normal([h, k, 1.0]),
            d: (length + slow + radius * 0.5 * (u(j + 6) - 0.5)) * tilt,
        });
    }
    f
}

/// Quartz with the fine steps that run across its prism faces: the width changes along the axis.
pub(super) fn striated_quartz(
    radius: f64,
    length: f64,
    seed: u64,
    u: impl Fn(u32) -> f64,
) -> Polys {
    let step = 0.05 * radius;
    let knots: Vec<f64> = (1..=(1.6 * length / step) as usize)
        .map(|i| {
            let i = i as f64;
            step * (i + 0.7 * noise(seed, v(3.7 * i, 0.5, 0.5), 1))
        })
        .collect();
    let width = |y: f64| {
        let q = v(y / radius * 2.0, 0.3, 0.7);
        1.0 + 0.012 * noise(seed + 5, q, 4)
    };
    polygons(&quartz(radius, length, u))
        .iter()
        .flat_map(|p| strips(p, v(0.0, 1.0, 0.0), &knots))
        .map(|f| {
            f.into_iter()
                .map(|q| {
                    let w = width(q.y);
                    v(q.x * w, q.y, q.z * w)
                })
                .collect()
        })
        .collect()
}

/// Cube of pyrite. Growth alternates between {100} and {210}, whose edge runs along one cube axis only on
/// each face: the lines on neighbouring faces are at right angles, and the crystal has no fourfold axis.
fn pyrite_cube(half: f64, seed: u64, uneven: impl Fn(u32) -> f64) -> Polys {
    let l = Lattice::cubic();
    let slope = {
        let c = l.normal([1.0, 0.0, 0.0]).dot(l.normal([2.0, 1.0, 0.0]));
        (1.0 - c * c).sqrt() / c
    };
    let mut out = Vec::new();
    for (i, p) in polygons(&cube(half, uneven, false)).iter().enumerate() {
        // (100) has its lines along c, (010) along a, (001) along b.
        let across = match i / 2 {
            0 => l.normal([0.0, 1.0, 0.0]),
            1 => l.normal([0.0, 0.0, 1.0]),
            _ => l.normal([1.0, 0.0, 0.0]),
        };
        let mut m = [0.0; 3];
        m[i / 2] = if i % 2 == 0 { 1.0 } else { -1.0 };
        let n = l.normal(m);
        // Flat steps joined by short slopes of {210}.
        let rng = Rng::new(seed, 210 + i as u32);
        let (mut x, mut depth, mut knots) = (-1.3 * half, 0.0, vec![(-1.3 * half, 0.0)]);
        let mut j = 0;
        while x < 1.3 * half {
            let u = |k| rng.uniform_f64(j, 0, k);
            x += half * (0.008 + 0.16 * u(0).powi(3));
            knots.push((x, depth));
            let next = half * 0.014 * u(1) * u(2);
            x += (next - depth).abs() / slope + 1e-6 * half;
            depth = next;
            knots.push((x, depth));
            j += 1;
        }
        let at = |x: f64| {
            let k = knots
                .partition_point(|q| q.0 <= x)
                .clamp(1, knots.len() - 1);
            let (a, b) = (knots[k - 1], knots[k]);
            a.1 + (b.1 - a.1) * ((x - a.0) / (b.0 - a.0)).clamp(0.0, 1.0)
        };
        let cuts: Vec<f64> = knots.iter().map(|k| k.0).collect();
        out.extend(strips(p, across, &cuts).into_iter().map(|f| {
            f.into_iter()
                .map(|q| q - n * at(q.dot(across)))
                .collect::<Vec<V>>()
        }));
    }
    out
}

/// Height of a lump above the point `x`, `z`, and its outward direction there.
fn top(s: &Surf, x: f64, z: f64) -> f64 {
    s.v.iter()
        .filter(|p| (p.x - x).hypot(p.z - z) < 0.004)
        .map(|p| p.y)
        .fold(0.0, f64::max)
}

fn crystal_shapes(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x2201);
    let size = cx.get("size");
    let mut parts = Vec::new();
    let mut bodies: [Vec<Polys>; 4] = std::array::from_fn(|_| Vec::new());

    // Quartz: a group of prisms that spread from one place.
    let stone = lump(seed + 11, v(-0.068, 0.010, 0.0), v(0.038, 0.016, 0.028));
    let mut taken: Vec<Polys> = Vec::new();
    for i in 0..200u32 {
        let u = |k: u32| rng.uniform_f64(i, 0, k);
        if taken.len() > 17 {
            break;
        }
        let first = i == 0;
        let out = if first { 0.0 } else { 0.2 + 0.8 * u(20).sqrt() };
        let turn = 2.0 * PI * u(21);
        let (x, z) = (-0.068 + 0.026 * out * turn.cos(), 0.018 * out * turn.sin());
        let lean = out * (0.55 + 0.35 * u(22));
        let axis = v(lean * turn.cos(), 1.0, lean * turn.sin());
        let r = if first {
            0.0085
        } else {
            0.0028 + 0.0045 * u(23)
        };
        let long = if first {
            0.062
        } else {
            r * (3.2 + 3.5 * u(24))
        };
        let p = striated_quartz(r, long, seed + 100 + u64::from(i), u);
        let foot = v(x, top(&stone, x, z) - 0.006, z);
        let p = turned(p, &upright(axis, 2.0 * PI * u(25)), foot);
        if taken.iter().all(|q| apart(q, &p)) {
            taken.push(p);
        }
    }
    bodies[0] = taken;
    parts.push(stone.round(rock([0.36, 0.33, 0.29], [0.72, 0.70, 0.66], 3)?)?);

    // Fluorite and pyrite: cubes on rock.
    for (kind, x0, big, first) in [(1usize, 0.004, 0.0145, 31u32), (3, 0.072, 0.0125, 61)] {
        let stone = lump(
            seed + 12 + kind as u64,
            v(x0, 0.009, 0.0),
            v(0.032, 0.015, 0.026),
        );
        let mut taken: Vec<(usize, Polys)> = Vec::new();
        for i in 0..400u32 {
            let u = |k: u32| rng.uniform_f64(i, first, k);
            if taken.len() > 16 {
                break;
            }
            let half = if i < 1 {
                big
            } else {
                big * (0.2 + 0.45 * u(10))
            };
            let out = if i < 1 { 0.0 } else { u(11).sqrt() };
            let turn = 2.0 * PI * u(12);
            let (x, z) = if i < 1 {
                (x0 - 0.008, -0.004)
            } else {
                (x0 + 0.027 * out * turn.cos(), 0.022 * out * turn.sin())
            };
            let tilt = if i < 1 { 0.18 } else { 0.8 * out };
            let axis = v(tilt * turn.cos(), 1.0, tilt * turn.sin());
            let which = if kind == 1 && i % 3 == 2 { 2 } else { kind };
            let p = if kind == 3 {
                pyrite_cube(half, seed + 300 + u64::from(i), u)
            } else {
                polygons(&cube(half, u, i % 3 == 0))
            };
            let y = top(&stone, x, z) + 0.45 * half;
            let p = turned(p, &upright(axis, 0.5 + 2.0 * PI * u(13)), v(x, y, z));
            if p.iter().flatten().any(|q| q.y < 0.0005) {
                continue;
            }
            if taken.iter().all(|(_, q)| apart(q, &p)) {
                taken.push((which, p));
            }
        }
        for (which, p) in taken {
            bodies[which].push(p);
        }
        let (from, to) = if kind == 1 {
            ([0.42, 0.36, 0.29], [0.75, 0.70, 0.62])
        } else {
            ([0.13, 0.13, 0.13], [0.34, 0.33, 0.31])
        };
        parts.push(stone.round(rock(from, to, 5 + kind as u32)?)?);
    }

    let (violet, yellow) = (band(575.0, 55.0), band(400.0, 30.0));
    let (red, blue) = (band(690.0, 60.0), band(420.0, 35.0));
    let colour = cx.get("colour");
    let materials = [
        gem("quartz", quartz_index(SODIUM), |_| 0.4, 1.5)?,
        gem(
            "fluorite",
            fluorite_index(SODIUM),
            |l| colour * (32.0 * violet.eval(l) + 6.0 * yellow.eval(l) + 1.0),
            4.0,
        )?,
        gem(
            "fluorite",
            fluorite_index(SODIUM),
            |l| colour * (30.0 * red.eval(l) + 26.0 * blue.eval(l) + 1.0),
            4.0,
        )?,
        pyrite()?,
    ];
    for (list, m) in bodies.iter().zip(materials) {
        // Each clear body is one closed mesh of its own.
        for p in list {
            parts.push(surf(p).with(m.clone())?);
        }
    }
    parts.push(backdrop(
        0.35,
        stuff::linen([0.47, 0.47, 0.46], 0.0005, 9)?,
    )?);
    let mut parts: Parts = parts.into();
    for p in &mut parts.primitives {
        *p = scaled(p, size)?;
    }
    Ok(parts)
}

fn scaled(
    p: &echo_light::integrator::Primitive,
    k: f64,
) -> Result<echo_light::integrator::Primitive, String> {
    let one = Parts::from(vec![p.clone()]).placed(&crate::Placement {
        scale: k,
        ..crate::Placement::default()
    })?;
    one.primitives.into_iter().next().ok_or("empty".into())
}

/// Quartz, fluorite and pyrite.
pub(in crate::particles) const SHAPES: Phenomenon = Phenomenon {
    id: "crystal_shapes",
    label: "結晶の形（水晶・蛍石・黄鉄鉱）",
    group: Group::Earth,
    terms: &["PH-22-001"],
    about: "面の向きを単位格子とミラー指数から求める。水晶は六角柱 {10-10} と錐面 {10-11}・{01-11}、蛍石は立方体と {111} の欠け、黄鉄鉱は {100} と {210} が交互に育った条線のある立方体で、隣の面の条線は直交する。結晶の置き方・大きさ・面ごとの育つ速さは乱数、母岩は決まった形に乱れを足したもの。蛍石の色の強さは代表値（未照合）。水晶の複屈折と、二つの透明な石の分散（色による屈折率の差）は入れない",
    inputs: &[
        input("size", "大きさの倍率", "1", 1.0, 0.2, 5.0),
        input("colour", "蛍石の色の濃さ", "1", 1.0, 0.0, 4.0),
        input("seed", "並びの種", "1", 1.0, 0.0, 999.0),
    ],
    duration: None,
    view: View::new(
        [0.015, 0.125, 0.33],
        [0.002, 0.027, 0.0],
        27.5,
        Light::Studio,
    ),
    build: crystal_shapes,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn angle(a: V, b: V) -> f64 {
        a.dot(b).clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// Goniometer angles of quartz in the mineralogy books: m∧r = 38°13′, r∧r′ = 85°46′, r∧z = 46°16′.
    #[test]
    fn quartz_has_its_goniometer_angles() {
        let f = quartz(1.0, 5.0, |_| 0.5);
        // 0 is the base, then m and r or z in turn.
        let (m, r, z, r2) = (f[1].n, f[2].n, f[4].n, f[6].n);
        assert!((angle(m, r) - 38.217).abs() < 0.05, "{}", angle(m, r));
        assert!((angle(r, z) - 46.27).abs() < 0.05, "{}", angle(r, z));
        assert!((angle(r, r2) - 85.77).abs() < 0.05, "{}", angle(r, r2));
        assert!((angle(f[1].n, f[3].n) - 60.0).abs() < 1e-9);
    }

    /// The polygons close: the volume by the divergence theorem is that of the box.
    #[test]
    fn cubes_are_closed() {
        let p = polygons(&cube(0.5, |_| 0.5, false));
        let volume: f64 = p
            .iter()
            .flat_map(|f| (1..f.len() - 1).map(move |i| f[0].dot(f[i].cross(f[i + 1])) / 6.0))
            .sum();
        assert!((volume - 1.0).abs() < 1e-12, "{volume}");
    }

    /// Sodium line: quartz 1.5442, fluorite 1.4338 (handbook values).
    #[test]
    fn indices_at_the_sodium_line() {
        let l = Length::new(589.3e-9);
        assert!((quartz_index(l) - 1.5442).abs() < 3e-4);
        assert!((fluorite_index(l) - 1.4338).abs() < 3e-4);
    }
}
