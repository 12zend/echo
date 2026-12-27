//! Wood that warps and splits, chips off a lathe, a smashed brick and a worn step.

use std::f64::consts::PI;

use echo_continuum::fracture_modes::fragmentation::rosin_rammler_quantile;
use echo_continuum::fracture_modes::machining::{
    chip_thickness_ratio, friction_angle, merchant_shear_angle,
};
use echo_continuum::granular_flow::erosion::shear_erosion_rate;
use echo_continuum::granular_flow::wear::wear_field;
use echo_continuum::porous_drying::hygroscopic_strain;
use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Force, Length, Pressure};
use echo_light::integrator::Material;
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::extended::grain::{Grain, Pattern};

use super::text;
use crate::places::upright;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{Kit, fractal, grain, term};
use crate::surfaces::{oxide_thickness, oxidised};
use crate::{Cx, Parts, Placement, rgb, stuff};

/// Shrinkage of oak per share of water lost, along the rings and across them (Kollmann & Côté give about
/// 0.32 and 0.18 % per %, unverified).
pub(super) const ALONG: f64 = 0.32;
pub(super) const ACROSS: f64 = 0.18;

/// Bend (1/m, positive when the edges rise) of a board at the distance `x` from the middle. The rings are
/// circles about a point `pith` below the lower face. `lost` is the loss of water, `more` how much more the
/// upper face lost.
pub(super) fn cup(x: f64, t: f64, pith: f64, lost: f64, more: f64) -> Result<f64, String> {
    let shrink = |y: f64| -> Result<f64, String> {
        // Tangent of the ring against the width of the board.
        let h = pith + y;
        let c2 = h * h / (x * x + h * h);
        let beta = ACROSS + (ALONG - ACROSS) * c2;
        let dry = lost + more * (y / t - 0.5);
        Ok(hygroscopic_strain(beta, Dimensionless::new(-dry))
            .map_err(text)?
            .value())
    };
    // Least-squares slope of the strain through the thickness: the bend without a moment.
    let n = 24;
    let (mut a, mut b) = (0.0, 0.0);
    for i in 0..n {
        let y = t * (f64::from(i) + 0.5) / f64::from(n);
        let d = y - 0.5 * t;
        a += d * shrink(y)?;
        b += d * d;
    }
    Ok(-a / b)
}

/// Board along `x` with the middle of its lower face at the origin, bent across. The material has its pith
/// on the axis of its own frame.
fn plank(long: f64, wide: f64, t: f64, bend: &[f64], twist: f64) -> Surf {
    let m = bend.len() - 1;
    // Middle line of the section from the bends.
    let ds = wide / m as f64;
    let (mut z, mut y, mut a) = (0.0, 0.0, 0.0f64);
    let start: f64 = -bend.iter().take(m / 2).sum::<f64>() * ds;
    a += start;
    let mut line = vec![(z, y, a)];
    for k in bend.iter().take(m) {
        a += k * ds;
        z += a.cos() * ds;
        y += a.sin() * ds;
        line.push((z, y, a));
    }
    let mid = line[m / 2];
    let low = line.iter().fold(f64::INFINITY, |m, p| m.min(p.1));
    let cut = 0.0012;
    // Around the section: up one side and back, with broken edges.
    let mut around: Vec<(V, V)> = Vec::new();
    let point = |i: usize, h: f64, inset: f64| {
        let (z, y, a) = line[i];
        let side = if i == 0 {
            inset
        } else if i == m {
            -inset
        } else {
            0.0
        };
        let q = v(
            0.0,
            y - low + h * a.cos() + side * a.sin(),
            z - mid.0 - h * a.sin() + side * a.cos(),
        );
        (q, v(0.0, h, (i as f64 / m as f64 - 0.5) * wide))
    };
    around.push(point(0, cut, 0.0));
    around.push(point(0, t - cut, 0.0));
    (0..=m).for_each(|i| around.push(point(i, t, cut)));
    around.push(point(m, t - cut, 0.0));
    around.push(point(m, cut, 0.0));
    (0..=m).rev().for_each(|i| around.push(point(i, 0.0, cut)));
    let n = around.len();
    let nx = 60;
    let mut s = Surf::grid(n, nx, true, |u, w| {
        let p = around[(u * n as f64).round() as usize % n].0;
        let x = long * (w - 0.5);
        v(x, p.y + twist * (x / long + 0.5) * (p.z / wide + 0.5), p.z)
    });
    s.t.iter_mut().for_each(|t| t.swap(1, 2));
    // Ends: strips from the lower to the upper face.
    for (x, flip) in [(-0.5 * long, true), (0.5 * long, false)] {
        let base = s.v.len() as u32;
        let rise = |p: V| v(x, p.y + twist * (x / long + 0.5) * (p.z / wide + 0.5), p.z);
        for i in 0..=m {
            s.v.push(rise(point(i, 0.0, cut).0));
            s.v.push(rise(point(i, t, cut).0));
        }
        for i in 0..m as u32 {
            let q = base + 2 * i;
            let (a, b, c, d) = (q, q + 1, q + 3, q + 2);
            if flip {
                s.push(a, c, b);
                s.push(a, d, c);
            } else {
                s.push(a, b, c);
                s.push(a, c, d);
            }
        }
    }
    s
}

/// Moves a part whose material has the pith of the tree on its axis.
fn moved(s: Surf, m: Material, offset: V, turn: f64, to: V) -> Result<Parts, String> {
    let mut s = s;
    s.map(|p| p + offset);
    let (a, b) = turn.sin_cos();
    let rotation = Mat3::from_rows([[b, 0.0, a], [0.0, 1.0, 0.0], [-a, 0.0, b]]);
    Parts::from(vec![s.with(m)?]).placed(&Placement {
        rotation,
        position: to - rotation.mul_vec(offset),
        scale: 1.0,
    })
}

pub(super) fn warped_board(cx: &Cx) -> Result<Parts, String> {
    let (wide, t) = (1e-2 * cx.get("width"), 1e-3 * cx.get("thickness"));
    let pith = 1e-3 * cx.get("pith");
    let scale = cx.si("continuum.hygroscopic.expansion.scale")?;
    let (lost, more) = (
        1e-2 * cx.get("dry") * scale,
        1e-2 * cx.get("gradient") * scale,
    );
    let m = 80;
    let bends = |pith: f64, off: f64| {
        (0..=m)
            .map(|i| {
                let x = wide * (f64::from(i) / f64::from(m) - 0.5) + off;
                cup(x, t, pith, lost, more)
            })
            .collect::<Result<Vec<f64>, String>>()
    };
    let long = 0.40;
    let warped = plank(long, wide, t, &bends(pith, 0.0)?, 0.006 * (lost / 0.18));
    // Quarter-sawn: the pith lies far off to one side, and the rings stand upright.
    let far = 0.30;
    let quarter = plank(long, 0.6 * wide, t, &bends(1e-3, far)?, 0.0);
    let grey = |seed| stuff::wood([0.44, 0.29, 0.16], [0.24, 0.135, 0.065], 0.0, seed);
    let mut out = moved(
        warped,
        grey(801)?,
        v(0.0, pith, 0.0),
        0.10,
        v(0.02, 1e-4, 0.0),
    )?;
    let flat = moved(
        quarter,
        grey(811)?,
        v(0.0, 0.0, far),
        -0.05,
        v(0.06, 1e-4, -0.25),
    )?;
    out.primitives.extend(flat.primitives);
    Ok(out)
}

pub(super) fn split_wood(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x5711);
    let r = 0.5e-2 * cx.get("diameter");
    let long = 1e-2 * cx.get("length");
    // A crack leaves the fibre where the way along it costs more than the jump: the tougher across, the
    // fewer jumps (one step per `ratio` hundredths of the area; count chosen after photographs).
    let jumps = (90.0 / cx.get("ratio")).round() as usize;
    let steps: Vec<(f64, f64, f64)> = (0..jumps as u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            (r * (2.0 * u(0) - 1.0), long * u(1), 0.004 * (u(2) - 0.5))
        })
        .collect();
    let outline = |a: f64, x: f64| {
        // Not quite round, with ridges of bark.
        r * (1.0 + 0.05 * noise(seed, v(1.3 * a.cos(), 1.3 * a.sin(), 0.6 * x), 2))
    };
    // Height of the split over the plane through the pith: fibres run along x.
    let face = |z: f64, x: f64| {
        let wavy = 0.006 * noise(seed + 1, v(z / 0.05, x / 0.35, 0.0), 2);
        let fibre = 0.0026 * noise(seed + 2, v(z / 0.006, x / 0.09, 0.0), 4)
            + 0.0005 * noise(seed + 3, v(z / 0.0011, x / 0.05, 1.0), 2);
        let step: f64 = steps
            .iter()
            .filter(|(c, from, _)| (z - c).abs() < 0.006 && x > *from)
            .map(|s| s.2 * (1.0 - ((z - s.0) / 0.006).powi(2)))
            .sum();
        wavy + fibre + step
    };
    let mut parts = Vec::new();
    let height = 0.34;
    for side in [1.0f64, -1.0] {
        let (na, nx) = (150, 260);
        // Bark: the half circle on the side of ±y.
        let bark = Surf::grid(na, nx, false, |u, w| {
            let a = side * PI * u;
            let x = long * w;
            let d = outline(a, x)
                + 0.0035
                + 0.004 * noise(seed + 5, v(a * r / 0.016, x / 0.06, side), 3);
            let (s, c) = a.sin_cos();
            // Down to the ragged split at both ends of the half circle.
            let y = d * s;
            let z = d * c;
            let near = (1.0 - (u * (1.0 - u) * 30.0).min(1.0)).powi(2);
            v(x, y + near * face(z, x), z)
        });
        let split = Surf::grid(360, 300, false, |u, w| {
            let x = long * w;
            let a = if u < 0.5 { PI } else { 0.0 };
            let z = (outline(a, x) + 0.0035) * (2.0 * u - 1.0);
            v(x, face(z, x), z)
        });
        // Sawn ends.
        let mut ends = Surf::default();
        for x in [0.0, long] {
            let mut e = Surf::grid(na, 30, false, |u, w| {
                let a = side * PI * u;
                let d = (outline(a, x) + 0.003) * (1.0 - w);
                let (s, c) = a.sin_cos();
                let near = (1.0 - (u * (1.0 - u) * 30.0).min(1.0)).powi(2);
                v(x, d * s + near * face(d * c, x), d * c)
            });
            if (x > 0.0) != (side > 0.0) {
                e.t.iter_mut().for_each(|t| t.swap(1, 2));
            }
            ends.add(e);
        }
        let fix = |mut s: Surf, flip: bool| {
            if flip {
                s.t.iter_mut().for_each(|t| t.swap(1, 2));
            }
            s
        };
        // Upright: x goes up. One half leans, the other has fallen over a little farther.
        let lean = if side > 0.0 { 0.20 } else { -0.30 };
        let stand = {
            let (s, c) = f64::sin_cos(lean);
            // x → up, y → left and right, z → to the camera.
            let raise = Mat3::from_rows([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]);
            let tilt = Mat3::from_rows([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]);
            let turn = 0.55 * side;
            let (a, b) = turn.sin_cos();
            Mat3::from_rows([[b, 0.0, a], [0.0, 1.0, 0.0], [-a, 0.0, b]]) * (tilt * raise)
        };
        let at = Placement {
            rotation: stand,
            position: v(side * 0.035, height, 0.0),
            scale: 1.0,
        };
        // The lower edge rests on the block.
        let low = [0.0, side * r]
            .iter()
            .map(|&y| at.point(v(0.0, y, 0.0)).y)
            .fold(f64::INFINITY, f64::min);
        let at = Placement {
            position: at.position + v(0.0, height - low, 0.0),
            ..at
        };
        let wood = |s| stuff::wood([0.66, 0.46, 0.27], [0.45, 0.26, 0.13], 0.0, s);
        let mut own = vec![
            fix(split, side > 0.0).round(wood(821)?)?,
            ends.with(wood(821)?)?,
        ];
        own.push(fix(bark, side > 0.0).round(turned_bark(831)?)?);
        parts.extend(Parts::from(own).placed(&at)?.primitives);
    }
    // Chopping block: a piece of an old stem with its rings on top.
    let block = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.215, 0.0),
            (0.205, 0.10),
            (0.2, 0.25),
            (0.197, height - 0.006),
            (0.19, height),
            (0.0, height),
        ],
        160,
    );
    let mut skin = Surf::default();
    let mut top = Surf::default();
    for t in &block.t {
        let p = t.map(|i| block.v[i as usize]);
        let s = if p.iter().all(|q| q.y > height - 1e-9) {
            &mut top
        } else {
            &mut skin
        };
        let k = s.v.len() as u32;
        s.v.extend(p);
        s.push(k, k + 1, k + 2);
    }
    skin.map(|p| {
        let k = 1.0 + 0.05 * noise(seed + 9, v(p.x * 9.0, p.y * 2.0, p.z * 9.0), 3);
        v(p.x * k, p.y, p.z * k)
    });
    top.map(|p| {
        let k = 1.0 + 0.05 * noise(seed + 9, v(p.x * 9.0, p.y * 2.0, p.z * 9.0), 3);
        v(p.x * k, p.y, p.z * k)
    });
    parts.push(skin.round(stuff::bark(841)?)?);
    // Rings lie about the axis of the stem: build it along x and raise it.
    let raise = Mat3::from_rows([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
    let down = raise.transpose();
    top.map(|p| down.mul_vec(p));
    let old = stuff::wood([0.36, 0.28, 0.19], [0.2, 0.14, 0.09], 0.0, 851)?;
    parts.extend(
        Parts::from(vec![top.with(old)?])
            .placed(&Placement {
                rotation: raise,
                ..Placement::default()
            })?
            .primitives,
    );
    Ok(parts.into())
}

/// Bark of a stem that lies along `x`.
fn turned_bark(seed: u32) -> Result<Material, String> {
    let ridge = |weight: f64| echo_light::integrator::extended::grain::Term {
        pattern: Pattern::Cracks { width: 0.4 },
        size: [0.05, 0.012, 0.012],
        weight,
        seed,
    };
    Kit {
        tones: vec![
            rgb::reflectance([0.21, 0.165, 0.12]),
            rgb::reflectance([0.12, 0.088, 0.06]),
            rgb::reflectance([0.035, 0.024, 0.017]),
        ],
        tone: grain(
            0.2,
            (0.0, 1.0),
            vec![ridge(0.55), fractal([0.2, 0.05, 0.05], 6, 0.25, seed + 1)],
        ),
        index: 1.4,
        alpha: Grain::even(0.75),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![ridge(-2.5e-3), fractal([0.012; 3], 4, 8.0e-4, seed + 2)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Angle of the shear plane (rad) and thickness (m) of a chip cut `cut` deep.
pub(super) fn chip(cx: &Cx, cut: f64, rake: f64) -> Result<(f64, f64), String> {
    let mu = cx.si("continuum.fracture_modes.cutting_friction_coefficient")?;
    let beta = friction_angle(Dimensionless::new(mu)).map_err(text)?;
    let rake = Dimensionless::new(rake);
    let phi = merchant_shear_angle(rake, beta).map_err(text)?;
    let ratio = chip_thickness_ratio(phi, rake).map_err(text)?;
    Ok((phi.value(), cut / ratio.value()))
}

pub(super) fn chips(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xC419);
    let (_, thick) = chip(cx, 1e-3 * cx.get("cut"), cx.get("rake").to_radians())?;
    let wide = 1e-3 * cx.get("width");
    let curl = 1e-3 * cx.get("curl");
    let mut tones = [Surf::default(), Surf::default(), Surf::default()];
    let mut taken: Vec<(V, f64)> = Vec::new();
    for i in 0..cx.count("pieces") as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let r = curl * (0.6 + 0.8 * u(0));
        let turns = 1.2 + 6.5 * u(1) * u(2).sqrt();
        // The coils of a chip stand a little apart.
        let pitch = wide * (1.12 + 0.5 * u(3));
        let n = (turns * 90.0) as usize;
        // Teeth on the free side: segments as long as the chip is thick.
        let tooth = 1.1 * thick;
        let mut s = Surf::grid(20, n, true, |a, w| {
            let turn = 2.0 * PI * turns * w;
            let open = 1.0 + 0.22 * w + 0.07 * noise(seed + 3, v(turn * 0.3, f64::from(i), 0.0), 2);
            let r = r * open;
            // Section: a flat loop, smooth inside of the coil, toothed outside.
            let a = 4.0 * a;
            let (h, q) = match a as u32 {
                0 => (0.0, a),
                1 => (a - 1.0, 1.0),
                2 => (1.0, 3.0 - a),
                _ => (4.0 - a, 0.0),
            };
            let saw = ((turn * r / tooth).fract() - 0.5) * 0.45;
            let ragged = 0.05 * wide * noise(seed + 4, v(turn * 6.0, f64::from(i), q), 2);
            // Inside of the coil is the free side of the chip.
            let d = r + thick * (h + if h < 0.5 { saw * (1.0 - 2.0 * h) } else { 0.0 });
            let along = pitch * turn / (2.0 * PI) + wide * (q - 0.5) + ragged * (2.0 * q - 1.0);
            let taper = (12.0 * w).min(1.0).min(12.0 * (1.0 - w)).max(0.15);
            v(along - 0.5 * pitch * turns, d * turn.cos(), d * turn.sin())
                + v((1.0 - taper) * wide * (0.5 - q), 0.0, 0.0)
        });
        let long = 0.5 * pitch * turns + 0.5 * wide;
        let yaw = 2.0 * PI * u(5);
        let tilt = 0.25 * (u(6) - 0.5);
        let size = long.max(r);
        let mut at = v(0.0, 0.0, 0.0);
        for k in 0..300 {
            let w = |c| rng.uniform_f64(i, 10 + k, c);
            let q = 0.052 * w(0).sqrt() * (1.0 + k as f64 / 150.0);
            let a = 2.0 * PI * w(1);
            at = v(1.25 * q * a.cos(), 0.0, q * a.sin());
            // Coils lie side by side, seen as discs along their axis.
            if taken
                .iter()
                .all(|(c, d)| (*c - at).norm() > 0.62 * (d + size))
            {
                break;
            }
        }
        taken.push((at, size));
        let (sy, cy) = yaw.sin_cos();
        let (st, ct) = f64::sin_cos(tilt);
        s.map(|p| {
            let p = v(p.x * ct - p.y * st, p.x * st + p.y * ct, p.z);
            v(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy)
        });
        let low = s.v.iter().fold(f64::INFINITY, |m, p| m.min(p.y));
        s.map(|p| v(p.x + at.x, p.y - low, p.z + at.z));
        tones[(u(7) * 3.0) as usize].add(s);
    }
    let mut parts = Vec::new();
    for (k, s) in tones.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        // No two chips were equally hot.
        let kelvin = 273.15 + cx.get("heat") * [0.86, 1.0, 1.12][k];
        let film = ScalarField::Uniform(oxide_thickness(cx, kelvin, 6.0)?);
        parts.push(s.round(oxidised("Fe", "Fe2O3", film, 0.2)?)?);
    }
    Ok(parts.into())
}

/// Convex body: a box cut by planes, as polygons.
fn carved(half: V, planes: &[(V, f64)]) -> Surf {
    let b = Surf::cuboid(half * -1.0, half);
    let mut faces: Vec<Vec<V>> =
        b.t.chunks(2)
            .map(|t| {
                let i = |k: u32| b.v[k as usize];
                vec![i(t[0][0]), i(t[0][1]), i(t[0][2]), i(t[1][2])]
            })
            .collect();
    for &(n, d) in planes {
        let mut rim: Vec<V> = Vec::new();
        for f in &mut faces {
            let mut out = Vec::new();
            for (i, &a) in f.iter().enumerate() {
                let b = f[(i + 1) % f.len()];
                let (x, y) = (d - n.dot(a), d - n.dot(b));
                if x >= 0.0 {
                    out.push(a);
                }
                if (x >= 0.0) != (y >= 0.0) {
                    let c = a + (b - a) * (x / (x - y));
                    out.push(c);
                    rim.push(c);
                }
            }
            *f = out;
        }
        faces.retain(|f| f.len() >= 3);
        if rim.len() >= 3 {
            let m = rim.iter().fold(v(0.0, 0.0, 0.0), |m, p| m + *p) * (1.0 / rim.len() as f64);
            let a = crate::shapes::perpendicular(n);
            let b = n.cross(a);
            let angle = |p: &V| (*p - m).dot(b).atan2((*p - m).dot(a));
            rim.sort_by(|p, q| angle(p).total_cmp(&angle(q)));
            rim.dedup_by(|p, q| (*p - *q).norm() < 1e-9);
            if rim.len() >= 3 {
                faces.push(rim);
            }
        }
    }
    let mut s = Surf::default();
    for f in faces {
        let k = s.v.len() as u32;
        s.v.extend(&f);
        for i in 1..f.len() as u32 - 1 {
            s.push(k, k + i, k + i + 1);
        }
    }
    s
}

/// Volume of a closed surface, m³.
#[cfg(test)]
pub(super) fn volume(s: &Surf) -> f64 {
    s.t.iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| s.v[i as usize]);
            a.dot(b.cross(c)) / 6.0
        })
        .sum()
}

/// Sizes (m) of pieces that together have the volume `whole`. The share of the mass below a size follows
/// Rosin and Rammler; pieces below `least` are dust.
pub(super) fn sizes(whole: f64, typical: f64, n: f64, least: f64) -> Result<Vec<f64>, String> {
    // Slices of the same mass, each filled with pieces of its own size.
    let slices = 80;
    let mut out = Vec::new();
    let mut left = 0.0;
    for i in (0..slices).rev() {
        let p = (f64::from(i) + 0.5) / f64::from(slices);
        let x = rosin_rammler_quantile(
            Dimensionless::new(p),
            Length::new(typical),
            Dimensionless::new(n),
        )
        .map_err(text)?
        .value();
        // A piece fills half of the cube around it.
        let one = 0.5 * x.powi(3);
        left += whole / f64::from(slices);
        if x < least {
            continue;
        }
        while left >= one {
            out.push(x);
            left -= one;
        }
    }
    Ok(out)
}

pub(super) fn crushed_brick(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xB41C);
    let whole = 0.21 * 0.10 * 0.065;
    let list = sizes(
        whole,
        1e-3 * cx.get("size") * cx.si("continuum.fracture_modes.fragmentation_size_scale")?,
        cx.si("continuum.fracture_modes.fragmentation_exponent")?,
        8.0e-4,
    )?;
    let reach = 1e-2 * cx.get("spread");
    let (mut big, mut small) = (Surf::default(), Surf::default());
    let mut taken: Vec<(V, f64)> = Vec::new();
    let place = |i: u32, x: f64, taken: &mut Vec<(V, f64)>| {
        let mut at = v(0.0, 0.0, 0.0);
        for k in 0..60 {
            let w = |c| rng.uniform_f64(i, 100 + k, c);
            // Small pieces fly farther.
            let far = reach * (0.55 + 0.9 * (1.0 - (x / 0.03).min(1.0)));
            let q = far * (-2.0 * (1.0 - 0.98 * w(0)).ln()).sqrt() * (0.6 + 0.01 * f64::from(k));
            let a = 2.0 * PI * w(1);
            at = v(q * a.cos(), 0.0, q * a.sin());
            if taken.iter().all(|(c, d)| (*c - at).norm() > 0.5 * (d + x)) {
                break;
            }
        }
        if x > 4e-3 {
            taken.push((at, x));
        }
        at
    };
    // Chips below the smallest of the list: many, with little mass.
    let dust = 2600u32;
    let count = list.len() as u32;
    for i in 0..count + dust {
        let u = |k| rng.uniform_f64(i, 0, k);
        let x = if i < count {
            list[i as usize]
        } else {
            8.0e-4 + 2.6e-3 * u(40).powi(4)
        };
        let half = v(1.0, 0.62 + 0.3 * u(0), 0.72 + 0.3 * u(1)) * (0.5 * x);
        let cuts = if x > 4e-3 { 7 } else { 3 };
        let planes: Vec<(V, f64)> = (0..cuts)
            .map(|k| {
                let c = |j| rng.uniform_f64(i, 1 + k, j);
                let z = 2.0 * c(0) - 1.0;
                let a = 2.0 * PI * c(1);
                let s = (1.0 - z * z).sqrt();
                (v(s * a.cos(), z, s * a.sin()), x * (0.30 + 0.16 * c(2)))
            })
            .collect();
        let mut s = carved(half, &planes);
        let axis = v(u(5) - 0.5, 1.6, u(6) - 0.5);
        let m = upright(axis, 2.0 * PI * u(7));
        s.map(|p| m.mul_vec(p));
        let low = s.v.iter().fold(f64::INFINITY, |m, p| m.min(p.y));
        let at = place(i, x, &mut taken);
        s.map(|p| p + at - v(0.0, low, 0.0));
        if x > 4e-3 {
            big.add(s);
        } else {
            small.add(s);
        }
    }
    let clay = Kit {
        tones: vec![
            rgb::reflectance([0.2, 0.062, 0.034]),
            rgb::reflectance([0.36, 0.12, 0.062]),
            rgb::reflectance([0.5, 0.22, 0.13]),
        ],
        tone: grain(
            0.45,
            (0.0, 1.0),
            vec![
                fractal([0.05; 3], 6, 0.3, 861),
                term(Pattern::GrainTone, 0.0016, 0.25, 862),
            ],
        ),
        index: 1.4,
        alpha: Grain::even(0.8),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![
                fractal([0.007; 3], 5, 9.0e-4, 863),
                term(Pattern::Grains, 0.0012, 1.6e-4, 864),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()?;
    let mut parts = Vec::new();
    for s in [big, small] {
        if !s.t.is_empty() {
            parts.push(s.with(clay.clone())?);
        }
    }
    Ok(parts.into())
}

/// Depth (m) that `walks` steps take off the middle of a lane with the spread `sigma` (m) on a tread of the
/// depth `tread` (m).
pub(super) fn trodden(walks: f64, sigma: f64, tread: f64) -> Result<f64, String> {
    // One step: 700 N on limestone (hardness 1.2 GPa) with 8 mm of sliding and grit under the sole.
    // Coefficient of abrasive wear 2e-3 (order of magnitude, unverified).
    let w = wear_field(
        Dimensionless::new(2.0e-3),
        Force::new(700.0),
        Pressure::new(1.2e9),
        Length::new(0.008),
        Length::new(0.05),
        41,
        4,
    )
    .map_err(text)?;
    Ok(walks * w.removed_volume.value() / (tread * sigma * (2.0 * PI).sqrt()))
}

pub(super) fn worn_step(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x57E9);
    let (tread, rise, half) = (0.31, 0.165, 0.72);
    let years = cx.get("years");
    let walks = cx.get("people") * 365.25 * years;
    let sigma = 0.15;
    // Up on one side and down on the other.
    let deep = 0.5 * trodden(walks, sigma, tread)?;
    // Rain that runs over the hollow: a few hours a year above the threshold (unverified numbers).
    let rate = shear_erosion_rate(
        1.0e-6,
        Pressure::new(3.0),
        Pressure::new(1.0),
        Dimensionless::new(1.0),
    )
    .map_err(text)?;
    let washed = rate.value() / 2600.0 * 100.0 * 3600.0 * years * 0.25;
    let count = cx.count("steps");
    let mut stones = Surf::default();
    let (nx, ns) = (260usize, 90usize);
    for i in 0..count {
        let u = |k| rng.uniform_f64(i as u32, 0, k);
        let front = -(i as f64) * tread;
        let top = (i as f64 + 1.0) * rise;
        // Each step is one or two blocks.
        let joint = half * (0.9 * u(0) - 0.45);
        let worn = deep * (0.8 + 0.4 * u(1));
        let depth = |x: f64, s: f64| {
            let lane = |c: f64| (-0.5 * ((x - c) / sigma).powi(2)).exp();
            // The ball of the foot lands near the edge.
            let near = 0.45 + 0.95 * (-(s / 0.13).powi(2)).exp();
            let feet = worn * near * (lane(-0.19 + 0.05 * u(2)) + lane(0.2 + 0.05 * u(3)));
            feet + washed * (feet / worn.max(1e-9)).min(1.0)
        };
        for (a, b) in [(-half, joint - 0.002), (joint + 0.002, half)] {
            let tilt = 0.006 * (rng.uniform_f64(i as u32, 1, u32::from(a < joint)) - 0.5);
            let s = Surf::grid(nx, ns, false, |p, w| {
                let x = a + (b - a) * p;
                // Up the riser, over the nose, back along the tread.
                let long = rise + tread + 0.03;
                let q = w * long;
                let nose = 0.012 + 0.45 * depth(x, 0.0);
                let nose = nose.min(0.06);
                let (y, z) = if q < rise - nose {
                    (top - rise + q, 0.0)
                } else if q < rise + nose {
                    let t = 0.5 * PI * (q - rise + nose) / (2.0 * nose);
                    (top - nose + nose * t.sin(), -nose + nose * t.cos())
                } else {
                    (top, -(q - rise))
                };
                let lost = depth(x, -z) * ((y - (top - rise)) / rise).clamp(0.0, 1.0).powi(2);
                let block = f64::from(u8::from(a < joint - 0.01)) * 7.0 + i as f64 * 3.0;
                let rough = 0.0035
                    * noise(seed, v(x * 14.0, y * 14.0 + block, z * 14.0), 5)
                    * (1.0 - 0.6 * (lost / 0.02).min(1.0));
                let edge = ((x - a).min(b - x) / 0.012).clamp(0.0, 1.0);
                let round = 0.008 * (1.0 - edge).powi(2);
                v(
                    x,
                    y - lost + rough - round * f64::from(u8::from(q > rise - nose))
                        + tilt * (x - a),
                    front + z + 0.6 * rough - round * f64::from(u8::from(q <= rise - nose)),
                )
            });
            stones.add(s);
        }
    }
    // Walls at both sides, of the same stone in rough blocks.
    let mut walls = Surf::default();
    let far = -(count as f64) * tread - 1.2;
    let high = count as f64 * rise + 0.75;
    for side in [-1.0f64, 1.0] {
        let mut z = 0.35;
        let mut k = 0u32;
        let mut row = 0.0;
        while row < high {
            let t = 0.16 + 0.07 * rng.uniform_f64(k, 5, 0);
            while z > far {
                k += 1;
                let u = |c| rng.uniform_f64(k, if side > 0.0 { 6 } else { 7 }, c);
                let l = 0.22 + 0.3 * u(0);
                let out = half + 0.004 + 0.012 * u(1);
                walls.add(Surf::block(
                    v(
                        (side * out).min(side * (out + 0.3)),
                        row + 0.004,
                        z - l + 0.004,
                    ),
                    v(
                        (side * out).max(side * (out + 0.3)),
                        row + t - 0.004,
                        z - 0.004,
                    ),
                    0.009,
                ));
                z -= l;
            }
            z = 0.35;
            row += t;
        }
    }
    // Landing at the top.
    let end = -(count as f64) * tread;
    let landing = Surf::cuboid(
        v(-half, 0.0, end - 1.2),
        v(half, count as f64 * rise - 0.004, end - 0.02),
    );
    let mortar = Surf::cuboid(v(-half - 0.28, 0.0, far), v(-half - 0.03, high, 0.33));
    let mut filler = mortar;
    filler.add(Surf::cuboid(
        v(half + 0.03, 0.0, far),
        v(half + 0.28, high, 0.33),
    ));
    filler.add(landing);
    Ok(vec![
        stones.round(smooth_stone(871)?)?,
        walls.with(stuff::stone("rock_limestone", 881)?)?,
        filler.with(stuff::concrete(891)?)?,
    ]
    .into())
}

/// Limestone polished by feet: smoother than a rock in the field.
fn smooth_stone(seed: u32) -> Result<Material, String> {
    let c = crate::library::surface("rock_limestone")?;
    let times = |k: f64| rgb::sampled(|l| (c.eval(l) * k).min(1.0));
    Kit {
        tones: vec![times(0.55), times(0.9), times(1.2)],
        tone: grain(
            0.5,
            (0.0, 1.0),
            vec![
                fractal([0.3; 3], 8, 0.32, seed),
                term(Pattern::GrainTone, 0.002, 0.12, seed + 1),
            ],
        ),
        index: 1.5,
        alpha: grain(
            0.42,
            (0.22, 0.8),
            vec![fractal([0.2; 3], 5, 0.16, seed + 2)],
        ),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.02; 3], 5, 2.6e-4, seed + 3)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}
