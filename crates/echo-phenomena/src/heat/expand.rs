//! Things that grow with heat: the gap at the joint of two rails.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Temperature;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::grain::Grain;
use echo_light::integrator::{Material, Primitive};
use echo_thermo::equilibrium::expansion::steel;

use crate::metals::grimy;
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, Kit, fractal, grain};
use crate::surfaces::metal;
use crate::{Cx, Parts, rgb};

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Gap (m) at the joint of rails of the length `long` (m) that were laid with the gap `laid_gap`
/// at `laid` °C, at the rail temperature `now` °C. The strain of steel comes from its
/// quasi-harmonic model; a closed gap stays closed and the rail is compressed instead.
pub(super) fn rail_gap(long: f64, laid: f64, laid_gap: f64, now: f64) -> Result<f64, String> {
    let s = steel();
    let k = |c: f64| Temperature::new(c + 273.15);
    let strain = s.linear_strain(k(laid), k(now)).map_err(text)?.value();
    Ok((laid_gap - long * strain).max(0.0))
}

/// Old rust of a track, darkened by brake dust and oil, in blotches and streaks (colours unverified).
fn old_rust(tones: [[f64; 3]; 4], alpha: f64, seed: u32) -> Result<Material, String> {
    Kit {
        tones: tones.iter().map(|&c| rgb::reflectance(c)).collect(),
        tone: grain(
            0.45,
            (0.0, 1.0),
            vec![
                fractal([0.11, 0.05, 0.05], 5, 0.38, seed),
                fractal([0.012; 3], 4, 0.34, seed + 1),
                fractal([0.0022; 3], 2, 0.22, seed + 3),
            ],
        ),
        index: 1.5,
        alpha: grain(
            alpha,
            (0.2, 0.9),
            vec![fractal([0.03; 3], 4, 0.25 * alpha, seed + 4)],
        ),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![
                fractal([0.007; 3], 4, 3.5e-4, seed + 2),
                fractal([0.0012; 3], 2, 8e-5, seed + 5),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Outline of a flat-bottom rail of 50 kg/m, (across, up) in m, from the middle of the foot round the
/// right side to the middle of the head: 153 mm high, head 65 mm, web 15 mm, foot 127 mm (JIS E 1101,
/// rounded).
pub(super) fn half_rail() -> Vec<[f64; 2]> {
    let mut p = vec![[0.0, 0.0], [0.062, 0.0], [0.0635, 0.0015], [0.0635, 0.010]];
    p.push([0.0625, 0.0115]);
    p.extend([[0.045, 0.0150], [0.027, 0.0195]]);
    // Fillet from foot to web.
    for k in 1..=6 {
        let a = 0.42 * PI * f64::from(k) / 6.0;
        p.push([0.027 - 0.0185 * a.sin(), 0.0195 + 0.020 * (1.0 - a.cos())]);
    }
    p.extend([[0.0075, 0.050], [0.0075, 0.090]]);
    for k in 1..=5 {
        let a = 0.42 * PI * f64::from(k) / 5.0;
        p.push([0.0075 + 0.012 * (1.0 - a.cos()), 0.090 + 0.014 * a.sin()]);
    }
    p.extend([
        [0.0300, 0.1085],
        [0.0322, 0.1100],
        [0.0325, 0.1125],
        [0.0325, 0.1390],
    ]);
    // Gauge corner of 13 mm and the crown of 300 mm.
    for k in 1..=6 {
        let a = 0.45 * PI * f64::from(k) / 6.0;
        p.push([0.0325 - 0.0115 * (1.0 - a.cos()), 0.1390 + 0.0122 * a.sin()]);
    }
    for k in (0..8).rev() {
        let x = 0.0205 * f64::from(k) / 8.0;
        p.push([x, 0.1530 - x * x / 0.6]);
    }
    p
}

/// Rail from `a` to `b` along `x` with its middle at `z` and its foot at `y`; ends are cut square.
fn rail(a: f64, b: f64, y: f64, z: f64, seed: u64) -> Surf {
    let half = half_rail();
    let mut round: Vec<[f64; 2]> = half.clone();
    round.extend(half.iter().rev().skip(1).map(|p| [-p[0], p[1]]));
    let n = round.len() - 1;
    // Fine near the joint, long pieces far from it.
    let near = if a.abs() < b.abs() { a } else { b };
    let far = a + b - near;
    let at = |i: usize, w: f64| {
        let [q, h] = round[i.min(n)];
        let x = near + (far - near) * w.powi(3);
        // Wheels beat the ends of a joint down by about a millimetre.
        let low = if h > 0.1 {
            1.1e-3 * (-(x - near).abs() / 0.05).exp()
        } else {
            0.0
        };
        let p = v(x, h, q);
        let rough = 2.5e-4 * noise(seed, p * 60.0, 2);
        v(x, y + h - low + rough, z + q)
    };
    let mut s = Surf::grid(n, 90, false, |u, w| at((u * n as f64).round() as usize, w));
    // The cut face, a fan of strips between the two sides.
    let m = half.len() - 1;
    let face = Surf::grid(6, m, false, |u, w| {
        let k = (w * m as f64).round() as usize;
        let [q, h] = half[k];
        let low = if h > 0.1 { 1.1e-3 } else { 0.0 };
        v(near, y + h - low, z + q * (2.0 * u - 1.0))
    });
    if far < near {
        // Turned over, so that the sides look outwards.
        s.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    // Sides look away from the middle of the rail.
    let mut out = s;
    let mut face = face;
    if far > near {
        face.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    out.add(face);
    out
}

/// Stone broken in a crusher: a ball cut by planes.
fn crushed(rng: &Rng, k: u32) -> Surf {
    let planes: Vec<(V, f64)> = (0..13)
        .map(|i| {
            let u = |s| rng.uniform_f64(k, 20 + i, s);
            let y = 2.0 * u(0) - 1.0;
            let (sin, cos) = (2.0 * PI * u(1)).sin_cos();
            let flat = (1.0 - y * y).sqrt();
            (v(flat * cos, y, flat * sin), 0.48 + 0.36 * u(2))
        })
        .collect();
    let u = |s| rng.uniform_f64(k, 40, s);
    let size = v(1.0 + 0.35 * u(0), 0.62 + 0.25 * u(1), 0.8 + 0.25 * u(2));
    let mut s = Surf::lathe(
        &(0..=18)
            .map(|i| {
                let (sin, cos) = (PI * (f64::from(i) / 18.0 - 0.5)).sin_cos();
                (if i % 18 == 0 { 0.0 } else { cos }, sin)
            })
            .collect::<Vec<_>>(),
        30,
    );
    s.map(|p| {
        let n = p.normalized();
        let r = planes
            .iter()
            .map(|(m, d)| d / n.dot(*m).max(1e-3))
            .fold(1.0, f64::min);
        let q = n * (r * (1.0 + 0.035 * noise(600 + u64::from(k), n * 3.0, 3)));
        v(q.x * size.x, q.y * size.y, q.z * size.z)
    });
    s
}

/// Creosoted sleeper across the track at `x`: worn round at its edges, split along its grain.
fn sleeper(x: f64, top: f64, fine: bool, id: u64) -> Surf {
    let (nx, nz) = if fine { (170, 420) } else { (24, 60) };
    let (half, long) = (0.105, 1.05);
    // Depth of the checks that open along the grain as wood dries.
    let check = |q: f64, z: f64| {
        let wander = 0.006 * noise(id + 40, v(0.0, 0.0, z * 2.2), 3);
        let line = noise(id, v((q + wander) * 34.0, 0.0, z * 1.1), 2);
        let open = (1.0 - (line / 0.055).abs()).max(0.0);
        let long = (0.6 + 1.6 * noise(id + 80, v(q * 9.0, 0.0, z * 1.7), 2)).clamp(0.0, 1.0);
        0.013 * open.sqrt() * long
    };
    Surf::grid(nz, nx, false, |b, a| {
        // Down the one side, over the top, down the other.
        let z = long * (2.0 * b - 1.0);
        let t = 2.0 * a - 1.0;
        let (q, y) = if t.abs() > 0.62 {
            (
                half * t.signum(),
                top - 0.012 - (t.abs() - 0.62) / 0.38 * 0.13,
            )
        } else {
            let q = half * t / 0.62;
            let e = ((half - q.abs()) / 0.012).min(1.0);
            (
                q,
                top - 0.012 * (1.0 - (1.0 - (1.0 - e).powi(2)).max(0.0).sqrt()),
            )
        };
        let p = v(q, y, z);
        let worn = 0.0035 * noise(id + 7, v(q * 9.0, y * 9.0, z * 2.0), 3)
            + 0.0009 * noise(id + 9, v(q * 190.0, y * 190.0, z * 5.0), 2);
        let deep = if t.abs() < 0.6 { check(q, z) } else { 0.0 };
        v(x + p.x + 0.4 * worn, p.y + worn - deep, p.z)
    })
}

/// Colour of a weathered sleeper: silver-grey fibres over black tar, along `z`.
fn tarred(seed: u32) -> Result<Material, String> {
    Kit {
        tones: [
            [0.024, 0.020, 0.017],
            [0.085, 0.073, 0.061],
            [0.175, 0.155, 0.132],
            [0.30, 0.275, 0.24],
        ]
        .iter()
        .map(|&c| rgb::reflectance(c))
        .collect(),
        tone: grain(
            0.42,
            (0.0, 1.0),
            vec![
                fractal([0.10, 0.10, 0.35], 4, 0.36, seed),
                fractal([0.0035, 0.0035, 0.12], 4, 0.42, seed + 1),
            ],
        ),
        index: 1.5,
        alpha: Grain::even(0.62),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.003, 0.003, 0.10], 4, 7e-4, seed + 2)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Triangles of `s` whose middle passes `test`, and the others.
fn parted(s: Surf, test: impl Fn(V) -> bool) -> [Surf; 2] {
    let mut out = [Surf::default(), Surf::default()];
    for o in &mut out {
        o.v.clone_from(&s.v);
    }
    for t in &s.t {
        let m = (s.v[t[0] as usize] + s.v[t[1] as usize] + s.v[t[2] as usize]) * (1.0 / 3.0);
        out[usize::from(!test(m))].t.push(*t);
    }
    out
}

/// Bed of crushed stone between and beside the sleepers.
fn ballast(rng: &Rng, xs: &[f64], top: f64) -> Result<Vec<Primitive>, String> {
    let meshes = (0..14)
        .map(|k| shared(crushed(rng, k), false))
        .collect::<Result<Vec<_>, _>>()?;
    // Dark andesite, grey granite, and stones that are brown with the dust of brakes and rails
    // (colours unverified).
    let looks = [
        [
            [0.035, 0.034, 0.034],
            [0.085, 0.082, 0.078],
            [0.16, 0.15, 0.14],
        ],
        [
            [0.08, 0.074, 0.067],
            [0.17, 0.155, 0.14],
            [0.30, 0.28, 0.25],
        ],
        [
            [0.045, 0.032, 0.024],
            [0.105, 0.072, 0.050],
            [0.19, 0.14, 0.10],
        ],
    ];
    let height = |x: f64, z: f64| {
        // Lower between the rails, a shoulder outside, then down to the path.
        let out = (z.abs() - 1.45).max(0.0);
        top - 0.045 + 0.028 * noise(620, v(x * 2.1, 0.0, z * 2.1), 3) - (0.55 * out).min(0.42)
    };
    let mut herds: Vec<Vec<HerdCopy>> = vec![Vec::new(); looks.len()];
    let step = 0.031;
    let (x0, x1, z0, z1) = (-3.6_f64, 2.6_f64, -3.4_f64, 1.75_f64);
    let (nx, nz) = (((x1 - x0) / step) as u32, ((z1 - z0) / step) as u32);
    for layer in 0..3u32 {
        for k in 0..nx * nz {
            let u = |i| rng.uniform_f64(k, 50 + layer, i);
            let x = x0 + (f64::from(k % nx) + 1.2 * u(0)) * step;
            let z = z0 + (f64::from(k / nx) + 1.2 * u(1)) * step;
            let size = 0.013 + 0.022 * u(2).powf(1.6);
            let wood = xs
                .iter()
                .any(|&s| (x - s).abs() < 0.105 + 0.5 * size && z.abs() < 1.05 + 0.5 * size);
            let y = height(x, z) - 0.020 * f64::from(layer) + 0.010 * (u(3) - 0.5);
            // A few lie on the sleepers.
            let stray = wood && layer == 0 && u(9) > 0.988 && (z.abs() - 0.566).abs() > 0.13;
            if wood && !stray {
                continue;
            }
            let (y, size) = if stray {
                (top + 0.33 * size, 0.6 * size)
            } else {
                (y, size)
            };
            // Rust and brake dust fall beside the rails.
            let dusty = (-((z.abs() - 0.566) / 0.30).powi(2)).exp();
            let pick = u(4);
            let look = if u(10) < 0.18 + 0.62 * dusty {
                2
            } else {
                usize::from(pick > 0.52)
            };
            herds[look].push(HerdCopy {
                mesh: (u(5) * 14.0) as u32 % 14,
                rotation: upright(v(1.5 * (u(6) - 0.5), 1.0, 1.5 * (u(7) - 0.5)), 6.3 * u(8)),
                scale: size,
                position: v(x, y, z),
            });
        }
    }
    let mut out = Vec::new();
    for (k, (copies, tones)) in herds.into_iter().zip(looks).enumerate() {
        let m = grimy(&tones, 0.028, 0.6, 5e-4, 630 + 7 * k as u32)?;
        out.push(herd(meshes.clone(), copies, m));
    }
    // Fines under the stones, and the stony path beside the track.
    let bed = Surf::heights((4.6, 4.6), (300, 300), |x, z| {
        height(x, z) - 0.030 + 0.012 * noise(621, v(x, 0.0, z) * 3.0, 3)
    });
    out.push(bed.round(stuff::gravel_bed(0.035, 622)?)?);
    Ok(out)
}

pub(super) fn rail_joint(cx: &Cx) -> Result<Parts, String> {
    let gap = rail_gap(
        cx.get("length"),
        cx.get("laid"),
        cx.get("gap") * 1e-3,
        cx.get("rail"),
    )?;
    let gauge = 1.067;
    let far = 9.0;
    let (sleeper_top, plate) = (0.10, 0.012);
    let foot = sleeper_top + plate;
    let (mut steel, mut plates, mut bolts) = (Surf::default(), Surf::default(), Surf::default());
    let rng = Rng::new(7, 0x0606);
    for (n, side) in [-0.5, 0.5].into_iter().enumerate() {
        let z = side * (gauge + 0.065);
        steel.add(rail(-far, -0.5 * gap, foot, z, 640));
        steel.add(rail(0.5 * gap, far, foot, z, 641));
        // Joint bars on both sides of the web, with four bolts through them.
        for w in [-1.0, 1.0] {
            let face = z + w * 0.0070;
            // The bar leans on the slopes under the head and on the foot, hollow in the middle.
            let line = [
                [0.0, 0.026],
                [0.026, 0.021],
                [0.027, 0.028],
                [0.018, 0.040],
                [0.014, 0.052],
                [0.014, 0.082],
                [0.018, 0.094],
                [0.023, 0.100],
                [0.022, 0.1065],
                [0.0, 0.1035],
            ];
            let m = line.len() - 1;
            // Fine enough for the ragged edge of the grease.
            let mut bar = Surf::grid(8 * m, 240, false, |u, q| {
                let at = u * m as f64 + 1e-9;
                let (i, f) = (
                    (at as usize).min(m - 1),
                    at - (at as usize).min(m - 1) as f64,
                );
                let [d, h]: [f64; 2] =
                    std::array::from_fn(|k| line[i][k] * (1.0 - f) + line[i + 1][k] * f);
                let x = 0.30 * (2.0 * q - 1.0);
                let rough = 3e-4 * noise(650, v(x, h, d) * 50.0, 2);
                v(x, foot + h + rough, face + w * (d + rough))
            });
            if w > 0.0 {
                bar.t.iter_mut().for_each(|t| t.swap(1, 2));
            }
            plates.add(bar);
            for e in [-1.0, 1.0] {
                let mut end = Surf::grid(1, m / 2, false, |u, q| {
                    let k = (q * (m / 2) as f64).round() as usize;
                    let [d, h] = if u < 0.5 { line[k] } else { line[m - k] };
                    v(0.30 * e, foot + h, face + w * d)
                });
                if e * w < 0.0 {
                    end.t.iter_mut().for_each(|t| t.swap(1, 2));
                }
                plates.add(end);
            }
            for (k, x) in [-0.22, -0.08, 0.08, 0.22].into_iter().enumerate() {
                let u =
                    |i| rng.uniform_f64((8 * n + k) as u32 + if w > 0.0 { 4 } else { 0 }, 60, i);
                let out = face + w * 0.0135;
                // Spring washer, square nut, and the threaded end that stands out of it.
                let mut round = Surf::lathe(
                    &[
                        (0.019, 0.0),
                        (0.020, 0.001),
                        (0.020, 0.005),
                        (0.011, 0.0055),
                    ],
                    40,
                );
                let stick = 0.012 + 0.010 * u(0);
                let mut thread = vec![(0.0112, 0.004)];
                thread.extend((0..=24).map(|i| {
                    let h = 0.026 + stick * f64::from(i) / 24.0;
                    (if i % 2 == 0 { 0.0113 } else { 0.0101 }, h)
                }));
                thread.extend([(0.0085, 0.028 + stick), (0.0, 0.0285 + stick)]);
                round.add(Surf::lathe(&thread, 32));
                let mut nut = Surf::block(
                    v(-0.0175, 0.0055, -0.0175),
                    v(0.0175, 0.0265, 0.0175),
                    0.003,
                );
                let (sin, cos) = (6.0 * u(1)).sin_cos();
                nut.map(|p| v(p.x * cos + p.z * sin, p.y, p.z * cos - p.x * sin));
                round.add(nut);
                // `(x, −w z, w y)` is a turn about `x`: nothing is mirrored.
                round.map(|p| v(x + p.x, foot + 0.067 - w * p.z, out + w * p.y));
                bolts.add(round);
            }
        }
    }
    // Sleepers of creosoted wood, two of them close under the joint.
    let mut wood = Surf::default();
    let mut ties = Surf::default();
    let mut xs: Vec<f64> = vec![-0.25, 0.25];
    for k in 1..15 {
        xs.push(0.25 + 0.6 * f64::from(k));
        xs.push(-0.25 - 0.6 * f64::from(k));
    }
    xs.retain(|x| x.abs() < far);
    for (i, x) in xs.iter_mut().enumerate() {
        let u = |k| rng.uniform_f64(i as u32, 0, k) - 0.5;
        *x += 0.03 * u(0);
        let low = 0.004 * u(1);
        let mut s = sleeper(0.0, sleeper_top + low, x.abs() < 1.6, 660 + i as u64);
        let skew = 0.02 * u(2);
        let at = *x;
        s.map(|p| v(p.x + at + skew * p.z, p.y, p.z + 0.03 * u(3)));
        wood.add(s);
        for side in [-0.5, 0.5] {
            let z = side * (gauge + 0.065);
            ties.add(Surf::block(
                v(at - 0.08, sleeper_top - 0.006, z - 0.115),
                v(at + 0.08, foot, z + 0.115),
                0.002,
            ));
            // Dog spikes hold the foot of the rail, one on either side, driven in askew.
            for w in [-1.0, 1.0] {
                let u =
                    |k: u32| rng.uniform_f64(i as u32, 3, k + if w * side > 0.0 { 6 } else { 0 });
                let mut head = Surf::block(v(-0.011, 0.0, -0.024), v(0.011, 0.013, 0.013), 0.004);
                head.add(Surf::block(
                    v(-0.008, -0.05, -0.006),
                    v(0.008, 0.006, 0.010),
                    0.002,
                ));
                let (tilt, up) = (0.25 * (u(0) - 0.5), 0.012 + 0.010 * u(1) * u(1));
                let dx = -w * 0.045 + 0.01 * (u(2) - 0.5);
                head.map(|p| {
                    let (px, pz) = if w > 0.0 { (p.x, p.z) } else { (-p.x, -p.z) };
                    v(
                        at + dx + px,
                        foot + up + p.y + tilt * p.z,
                        z + w * 0.074 + pz,
                    )
                });
                ties.add(head);
            }
        }
    }
    let mut parts = ballast(&rng, &xs, sleeper_top)?;
    // Wheels keep a band on top of the head bright; its edges fray, and the beaten ends are dull.
    let crown = |p: V| {
        let z = (p.z.abs() - 0.5 * (gauge + 0.065)) + 0.004;
        let edge = 0.0215 + 0.0025 * noise(645, v(p.x * 9.0, 0.0, p.z * 30.0), 3);
        p.y > foot + 0.148 && z.abs() < edge && p.x.abs() > 0.5 * gap + 2e-4
    };
    let [bright, rusty] = parted(steel, crown);
    // Oil of the joint and the dirt that sticks to it.
    let oily = |p: V| {
        let d = (p.x / 0.27).powi(2) + ((p.y - foot - 0.05) / 0.075).powi(2);
        d + 1.1 * noise(646, p * 14.0, 4) < 0.62
    };
    let rust = old_rust(
        [
            [0.045, 0.029, 0.021],
            [0.115, 0.063, 0.038],
            [0.20, 0.108, 0.060],
            [0.31, 0.185, 0.105],
        ],
        0.62,
        62,
    )?;
    let grease = old_rust(
        [
            [0.010, 0.009, 0.008],
            [0.022, 0.017, 0.014],
            [0.050, 0.034, 0.024],
            [0.10, 0.063, 0.040],
        ],
        0.36,
        72,
    )?;
    let mut all = rusty;
    all.add(plates);
    all.add(ties);
    let [dark, all] = parted(all, oily);
    let [dark_nuts, nuts] = parted(bolts, |p| p.x.abs() < 0.15);
    parts.extend([
        all.with(rust.clone())?,
        dark.with(grease.clone())?,
        nuts.with(rust)?,
        dark_nuts.with(grease)?,
        bright.round(metal("Fe", 0.2)?)?,
        wood.round(tarred(61)?)?,
    ]);
    // Grass begins beside the line, lower than the bed.
    let field = crate::find("meadow")
        .ok_or("no meadow")?
        .build(cx.params, &[("clearing".into(), 3.1)], 0.0)?
        .placed(&crate::Placement {
            position: v(0.6, -0.42, 1.0),
            ..crate::Placement::default()
        })?;
    parts.extend(field.primitives);
    Ok(parts.into())
}
