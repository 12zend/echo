//! Falling drops, paint that runs, stone under acid rain, and rain that soaks into the ground.

use std::f64::consts::PI;

use echo_atmos::upper_and_chemistry::{acid_strong_hydrogen, ph_from_hydrogen};
use echo_core::rng::Rng;
use echo_core::units::{Length, Time, Velocity};
use echo_fluid::dispersed::raindrop_terminal_velocity;
use echo_hydro::river::infiltration::GreenAmpt;
use echo_hydro::river::kinematic::KinematicPlane;
use echo_hydro::shallow_water::ManningRoughness;
use echo_light::geometry::HerdCopy;

use super::kit::{Jar, WATER, facing, slab};
use super::tools::{plain_water, text, tint};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{coat, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb, stuff};

/// Surface tension of water at 20 °C, N/m.
const TENSION: f64 = 0.0728;

fn legendre(n: usize, x: f64) -> f64 {
    let (mut a, mut b) = (1.0, x);
    if n == 0 {
        return a;
    }
    for k in 1..n {
        let k = k as f64;
        (a, b) = (b, ((2.0 * k + 1.0) * x * b - k * a) / (k + 1.0));
    }
    b
}

/// Pressure of the air on a falling ball over that of the stream, `mu` the cosine of the angle from the front:
/// smooth flow up to 70° (`1 − 9/4 sin²`), an even wake of −0.4 behind (measured on balls at Reynolds numbers of
/// some thousands; rounded, unverified).
fn push(mu: f64) -> f64 {
    let free = 1.0 - 2.25 * (1.0 - mu * mu);
    if mu > (70f64).to_radians().cos() {
        free.max(-0.98)
    } else {
        -0.4
    }
}

/// Amplitudes of the bulges of the order 2 to 7 of a drop of the radius `r` in a stream of the dynamic pressure
/// `q`: surface tension pushes a bulge back with `σ (n−1)(n+2) δ / r`. The order 1 is the weight and the drag,
/// which hold each other.
///
/// Terms: PH-05-086
fn bulges(r: f64, q: f64) -> Vec<f64> {
    (2..=7)
        .map(|n| {
            let m = 4000;
            let c: f64 = (0..m)
                .map(|i| -1.0 + 2.0 * (f64::from(i) + 0.5) / f64::from(m))
                .map(|x| push(x) * legendre(n, x) * 2.0 / f64::from(m))
                .sum();
            let n = n as f64;
            -(2.0 * n + 1.0) / 2.0 * c * q * r / (TENSION * (n - 1.0) * (n + 2.0))
        })
        .collect()
}

/// Outline of the drop from its foot to its top, as distances from its middle at the angles from the front.
fn drop_radius(b: &[f64], angle: f64) -> f64 {
    1.0 + b
        .iter()
        .enumerate()
        .map(|(k, b)| b * legendre(k + 2, angle.cos()))
        .sum::<f64>()
}

fn drops(cx: &Cx) -> Result<Parts, String> {
    let mut s = Surf::default();
    let high = 1.42;
    let sizes = [0.0010, 0.0020, 0.0035, 1e-3 * cx.get("largest")];
    let mut x = -0.0088;
    for (k, d) in sizes.into_iter().enumerate() {
        let r = 0.5 * d;
        let u = raindrop_terminal_velocity(Length::new(d))
            .map_err(text)?
            .value();
        let b = bulges(r, 0.5 * 1.204 * u * u);
        x += r;
        let at = v(x, high + [0.0016, -0.0012, 0.0010, -0.0004][k], 0.0);
        let mut one = Surf::lathe(
            &(0..=72)
                .map(|i| {
                    let a = PI * f64::from(i) / 72.0;
                    let q = r * drop_radius(&b, a);
                    (q * a.sin().max(0.0), -q * a.cos())
                })
                .collect::<Vec<_>>(),
            96,
        );
        one.map(|p| p + at);
        s.add(one);
        x += r + 0.0024;
    }
    Ok(vec![s.round(plain_water()?)?].into())
}

/// Finger length over the way of the front: fingers run on while the front between them nearly stops
/// (Huppert 1982 saw fronts of silicone oil come to rest between fingers). Representative.
const FINGER: f64 = 0.42;

/// How far a stripe of the cross-section `area` has run down after `time`: behind the front the film is
/// `√(ν x / g t)` thick, and the front lies where that holds all of the paint (Huppert 1982).
///
/// Terms: PH-05-085
fn run(area: f64, g: f64, nu: f64, time: f64) -> f64 {
    (9.0 * area * area * g * time / (4.0 * nu)).cbrt()
}

fn running(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")? * cx.get("tilt").to_radians().sin();
    let (rho, mu) = (1200.0, cx.get("viscosity"));
    let area = 1e-4 * cx.get("paint");
    let time = cx.time.max(0.02);
    let nu = mu / rho;
    let front = run(area, g, nu, time);
    let sigma = 0.03;
    // Distance of the fingers: 7.5 (√A σ / ρ g)^(1/3) (Huppert 1982; cited from memory, unverified).
    let apart = 7.5 * (area.sqrt() * sigma / (rho * g)).cbrt();
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xFA11);
    let half = 0.15;
    let count = (2.0 * half / apart).round().max(1.0);
    // They show once the front has run some of their distances.
    let grown = ((front - apart) / (2.0 * apart)).clamp(0.0, 1.0);
    let reach = move |z: f64| {
        let q = (z + half) / (2.0 * half) * count + 0.25 * noise(seed, v(z * 30.0, 0.0, 0.0), 2);
        let own = |k: f64| 0.7 + 0.6 * rng.uniform_f64(k as i64 as u32, 0, 0);
        let k = q.floor();
        let t = q - k;
        // Round tips, sharp notches between them.
        let tip = (1.0 - (2.0 * t - 1.0).powi(2)).max(0.0).powf(0.6);
        1.0 + FINGER * grown * (1.6 * tip * own(k) - 1.0)
    };
    let edge = (sigma / (rho * g)).sqrt();
    let thick = move |x: f64, z: f64| {
        let end = front * reach(z);
        let ahead = end - x;
        if ahead <= 0.0 || x < 0.0 {
            return 0.0;
        }
        // Film of Huppert behind the front, round within a capillary length of its edges.
        let film = (nu * x / (g * time)).sqrt();
        let film = film * if x > front { (end / front).sqrt() } else { 1.0 };
        let film = film.min(0.004);
        let side = (half - z.abs() + 0.002 * noise(seed + 2, v(x * 60.0, 0.0, 0.0), 2)).max(0.0);
        // Distance to the edge in the plane, by the slope of the front line.
        let e = 5e-4;
        let slope = front * (reach(z + e) - reach(z - e)) / (2.0 * e);
        let near = (ahead / (1.0 + slope * slope).sqrt()).min(side);
        let q = (near / (1.2 * edge)).min(1.0);
        film * (1.0 - (1.0 - q).powi(2)).max(0.0).sqrt()
            * (1.0 + 0.25 * (-((near / edge) - 1.0).powi(2)).exp())
    };
    // Board leaning on its foot; `x` runs down along it from near its top.
    let (long, lean) = (0.42, (90.0 - cx.get("tilt")).to_radians());
    let (sin, cos) = lean.sin_cos();
    let place = move |x: f64, h: f64, z: f64| {
        let up = long - x;
        v(z, up * cos + h * sin + 0.004, -up * sin + h * cos)
    };
    let start = 0.045;
    let far = (front * (1.0 + 1.1 * FINGER) + 0.004).min(long - start - 0.002);
    let (nx, nz) = (620, 760);
    let mut paint = Surf::default();
    let at = |i: usize, j: usize| {
        let x = far * i as f64 / nx as f64;
        let z = (half + 0.004) * (2.0 * j as f64 / nz as f64 - 1.0);
        (x, z, thick(x, z))
    };
    let row = nz + 1;
    for i in 0..=nx {
        for j in 0..=nz {
            let (x, z, h) = at(i, j);
            paint
                .v
                .push(place(start + x, if h > 0.0 { h } else { -2e-4 }, z));
        }
    }
    for i in 0..nx {
        for j in 0..nz {
            let [a, b, c, d] = [
                i * row + j,
                i * row + j + 1,
                (i + 1) * row + j,
                (i + 1) * row + j + 1,
            ]
            .map(|k| k as u32);
            paint.t.push([a, c, b]);
            paint.t.push([b, c, d]);
        }
    }
    let paint = facing(paint, v(0.0, sin, cos));
    let mut board = slab([-0.19, 0.0, -0.012], [0.19, long + 0.012, 0.0], 0.0015);
    board.map(|p| {
        let (up, h) = (p.y, p.z);
        v(p.x, up * cos + h * sin + 0.004, -up * sin + h * cos)
    });
    // Two legs behind the board.
    let mut legs = Surf::default();
    for x in [-0.13, 0.13] {
        let top = place(0.06, -0.012, x);
        legs.add(Surf::tube(&[v(x, 0.004, top.z - 0.12), top], 16, |_| 0.005));
    }
    Ok(vec![
        board.with(stuff::glaze([0.80, 0.80, 0.78], 0.25, 5501)?)?,
        paint.round(coat(
            rgb::reflectance([0.03, 0.20, 0.45]),
            "water",
            Vec::new(),
            0.0,
        )?)?,
        legs.with(stuff::pine(0.0, 5502)?)?,
    ]
    .into())
}

/// Thickness of limestone (m) that a metre of rain takes away, and the pH of the rain. Water that meets the air
/// dissolves about 0.5 mol of calcite for a cubic metre at 25 °C (textbook), and each strong acid takes a
/// carbonate to bicarbonate.
///
/// Terms: PH-09-059
fn dissolved(acid: f64) -> Result<(f64, f64), String> {
    // Henry and first constant of CO₂ at 25 °C, mol/(L atm) and mol/L (textbook, rounded).
    let h = acid_strong_hydrogen(4.2e-4, 0.034, 4.45e-7, 0.5 * acid, 0.0).map_err(text)?;
    let volume = 0.100_09 / 2710.0;
    Ok(((0.5 + 1e3 * acid) * volume, ph_from_hydrogen(h)))
}

/// Relief of a rose in stone: height (m) over the plaque at `x, y` within its radius `r`.
fn rose(r: f64, x: f64, y: f64) -> f64 {
    let (d, a) = (x.hypot(y) / r, y.atan2(x));
    let mut h: f64 = 0.0;
    // Rings of petals, each over the one outside it.
    for (k, (out, n, high)) in [(0.90, 8.0, 0.16), (0.66, 8.0, 0.24), (0.43, 5.0, 0.32)]
        .into_iter()
        .enumerate()
    {
        let t = (a / (2.0 * PI) * n + 0.5 * k as f64).rem_euclid(1.0) * 2.0 - 1.0;
        let end = out * (1.0 - 0.28 * t.abs().powf(2.6));
        if d < end {
            let q = d / end;
            let vein =
                0.018 * (1.0 - (t.abs() * 14.0).min(1.0)) + 0.010 * (t * 9.0 * PI).cos().powi(8);
            let dish = 1.0 - 0.45 * (1.0 - t * t) * (1.0 - q) - 0.25 * t.abs().powi(4);
            h = h.max(high * r * (0.55 + 0.45 * q) * dish - vein * r * (q * 3.0).min(1.0));
        }
    }
    if d < 0.17 {
        let bud = 0.42 * r * (1.0 - (d / 0.17).powi(2) * 0.35);
        let drill = 0.035 * r * ((x * 60.0 / r).sin() * (y * 60.0 / r).sin()).max(0.0);
        h = h.max(bud - drill);
    }
    // Rim.
    let rim = 1.0 - ((d - 1.04) / 0.07).powi(2);
    h.max(0.20 * r * rim.max(0.0).sqrt())
}

/// The surface after stone of the thickness `gone` has been taken away everywhere, square to the surface.
fn worn(field: &[f64], n: usize, cell: f64, gone: f64) -> Vec<f64> {
    use rayon::prelude::*;
    let reach = (gone / cell).ceil() as i64;
    let ball: Vec<(i64, i64, f64)> = (-reach..=reach)
        .flat_map(|j| (-reach..=reach).map(move |i| (i, j)))
        .filter_map(|(i, j)| {
            let d2 = ((i * i + j * j) as f64) * cell * cell;
            (d2 <= gone * gone).then(|| (i, j, (gone * gone - d2).sqrt()))
        })
        .collect();
    (0..n * n)
        .into_par_iter()
        .map(|k| {
            let (i, j) = ((k % n) as i64, (k / n) as i64);
            ball.iter()
                .map(|(a, b, h)| {
                    let x = (i + a).clamp(0, n as i64 - 1) as usize;
                    let y = (j + b).clamp(0, n as i64 - 1) as usize;
                    field[y * n + x] - h
                })
                .fold(f64::INFINITY, f64::min)
        })
        .collect()
}

fn acid(cx: &Cx) -> Result<Parts, String> {
    let (each, _) = dissolved(1e-6 * cx.get("acid"))?;
    let gone = each * cx.get("rain") * cx.get("years");
    let seed = cx.count("seed") as u64;
    let r = 0.125;
    let half = 0.17;
    let n = 420usize;
    let cell = 2.0 * half / (n - 1) as f64;
    let fresh: Vec<f64> = (0..n * n)
        .map(|k| {
            let x = (k % n) as f64 * cell - half;
            let y = (k / n) as f64 * cell - half;
            rose(r, x, y)
        })
        .collect();
    let mut parts = Vec::new();
    for (side, depth) in [(-1.0, 0.0), (1.0, gone)] {
        let mut h = if depth > 0.0 {
            worn(&fresh, n, cell, depth)
        } else {
            fresh.clone()
        };
        if depth > 0.0 {
            // Shells and hard veins of the stone stand out as the rest goes: a tenth of the loss.
            for (k, h) in h.iter_mut().enumerate() {
                let p = v((k % n) as f64 * cell, (k / n) as f64 * cell, 0.0);
                *h += 0.10 * depth * noise(seed, p * 140.0, 5)
                    + 0.12 * depth * noise(seed + 1, v(p.x * 6.0, p.y * 55.0, 0.0), 3);
            }
        }
        let mut s = Surf::grid(n - 1, n - 1, false, |a, b| {
            let i = (a * (n - 1) as f64).round() as usize;
            let j = (b * (n - 1) as f64).round() as usize;
            v(
                -half + a * 2.0 * half + side * 0.20,
                0.62 + b * 2.0 * half,
                h[j * n + i],
            )
        });
        s = facing(s, v(0.0, 0.0, 1.0));
        // Under a ledge the stone keeps its tool marks and its dirt; rain washes the other clean.
        let c = if side < 0.0 {
            [0.42, 0.385, 0.325]
        } else {
            [0.60, 0.575, 0.51]
        };
        parts.push(s.round(limestone(
            c,
            if side < 0.0 { 0.42 } else { 0.16 },
            5511_u32.wrapping_add_signed(side as i32),
        )?)?);
        // Frame around the plaque, cut in at its edge.
        let wall = -depth;
        let mut f = Surf::default();
        let (x, o) = (side * 0.20, 0.197);
        for (lo, hi) in [
            ([x - o, 0.36, -0.3], [x - half, 1.0, 0.03 + wall]),
            ([x + half, 0.36, -0.3], [x + o, 1.0, 0.03 + wall]),
            ([x - half, 0.36, -0.3], [x + half, 0.62, 0.03 + wall]),
            ([x - half, 0.96, -0.3], [x + half, 1.0, 0.03 + wall]),
        ] {
            f.add(slab(lo, hi, 0.002 + 0.5 * depth));
        }
        parts.push(f.with(limestone(
            c,
            if side < 0.0 { 0.36 } else { 0.14 },
            5515_u32.wrapping_add_signed(side as i32),
        )?)?);
    }
    // Courses of the wall, and the ledge that shelters the left stone.
    let mut blocks = Surf::default();
    for row in 0..5 {
        let y = [0.0, 0.18, 1.003, 1.20, 1.40][row];
        let top = [0.177, 0.357, 1.197, 1.397, 1.62][row];
        for k in -4..4 {
            let x = 0.42 * f64::from(k) + 0.21 * (row % 2) as f64;
            blocks.add(slab([x + 0.0015, y, -0.3], [x + 0.4185, top, 0.028], 0.004));
        }
    }
    for k in 0..4 {
        for s in [-1.0, 1.0] {
            let x = s * (0.40 + 0.42 * f64::from(k));
            let (a, b) = if s < 0.0 {
                (x - 0.4185, x - 0.0015)
            } else {
                (x + 0.0015, x + 0.4185)
            };
            for (y, t) in [(0.36, 0.677), (0.68, 1.0)] {
                blocks.add(slab([a, y, -0.3], [b, t, 0.028], 0.004));
            }
        }
    }
    parts.push(blocks.with(limestone([0.53, 0.50, 0.435], 0.22, 5518)?)?);
    let mut ledge = slab([-0.52, 1.02, -0.1], [-0.008, 1.075, 0.30], 0.006);
    ledge.add(slab([-0.50, 0.985, -0.1], [-0.02, 1.02, 0.17], 0.01));
    parts.push(ledge.with(limestone([0.50, 0.47, 0.41], 0.25, 5519)?)?);
    Ok(parts.into())
}

fn limestone(
    c: [f64; 3],
    dirt: f64,
    seed: u32,
) -> Result<echo_light::integrator::Material, String> {
    use echo_light::integrator::extended::grain::{Grain, Pattern};
    stuff::Kit {
        tones: [0.22, 0.62, 1.0, 1.12]
            .iter()
            .map(|k| rgb::reflectance(c.map(|x| x * k)))
            .collect(),
        tone: stuff::grain(
            0.90 - dirt,
            (0.0, 1.0),
            vec![
                stuff::fractal([0.16, 0.30, 0.16], 7, 0.30, seed),
                stuff::fractal([0.012; 3], 5, 0.16, seed + 20),
                stuff::term(Pattern::GrainTone, 0.0011, 0.10, seed + 40),
            ],
        ),
        index: 1.3,
        alpha: Grain::even(0.75),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![
                stuff::fractal([0.010; 3], 6, 6e-4, seed + 60),
                stuff::term(Pattern::Grains, 0.0011, 1.5e-4, seed + 40),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Rain that has gone into the ground (m) after `time`: all of it at first, later what the ground can take
/// (Green & Ampt 1911).
///
/// Terms: PH-10-031
fn soaked(k: f64, suction: f64, room: f64, rain: f64, time: f64) -> Result<f64, String> {
    let ground = GreenAmpt::new(Velocity::new(k), Length::new(suction), room).map_err(text)?;
    if rain <= k {
        return Ok(rain * time);
    }
    // The surface ponds when the ground takes no more than falls; from then on as if it had always been wet.
    let ponded = k * suction * room / (rain - k);
    let start = ponded / rain;
    if time <= start {
        return Ok(rain * time);
    }
    let (mut lo, mut hi) = (0.0, 1e9);
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if ground
            .cumulative_infiltration(Time::new(m))
            .map_err(text)?
            .value()
            < ponded
        {
            lo = m;
        } else {
            hi = m;
        }
    }
    Ok(ground
        .cumulative_infiltration(Time::new(lo + time - start))
        .map_err(text)?
        .value())
}

fn soaking(cx: &Cx) -> Result<Parts, String> {
    let rain = cx.get("rain") * 1e-3 / 3600.0;
    let time = 60.0 * cx.get("minutes") + cx.time;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x501);
    let mut parts = Vec::new();
    let mut metal_parts = Surf::default();
    let (wide, deep, tall) = (0.17, 0.10, 0.30);
    let slope = 0.06;
    let (foot, long) = (0.10, 2.0 * wide);
    // Sand, and loam: conductivity, suction (Rawls, Brakensiek & Miller 1983, rounded, unverified) and room.
    for (side, k, suction, room) in [
        (-1.0, 3.3e-5, 0.050, 0.30),
        (
            1.0,
            0.1 * cx.si("hydro.s10b.k_sat")?,
            0.089,
            cx.si("hydro.s10b.moisture_deficit")?,
        ),
    ] {
        let x0 = side * 0.20;
        let inside = soaked(k, suction, room, rain, time)?;
        let front = (inside / room).min(tall - 0.02);
        let lid = |x: f64, z: f64| {
            // High on the outer side, low towards the spout in the middle.
            foot + tall + slope * side * (x - x0) + 0.0025 * noise(seed + 2, v(x, 0.0, z) * 45.0, 3)
        };
        // Block of soil: its front face against the glass, its top.
        let (nx, ny) = (300, 260);
        let mut face = Surf::grid(nx, ny, false, |a, b| {
            let x = x0 + wide * (2.0 * a - 1.0);
            let z = 0.5 * deep - 2e-4;
            v(x, foot + 0.006 + (lid(x, z) - foot - 0.006) * b, z)
        });
        face = facing(face, v(0.0, 0.0, 1.0));
        let mut top = Surf::grid(260, 90, false, |a, b| {
            let (x, z) = (x0 + wide * (2.0 * a - 1.0), deep * (b - 0.5) * 0.998);
            v(x, lid(x, z), z)
        });
        top = facing(top, v(0.0, 1.0, 0.0));
        face.add(top);
        let split = crate::ground::sorted(&face, 2, |[a, b, c]| {
            let m = (a + b + c) * (1.0 / 3.0);
            // The front runs a little ahead along roots and coarse seams.
            let d = lid(m.x, m.z) - m.y;
            usize::from(
                d < front * (1.0 + 0.13 * noise(seed + 4, v(m.x * 22.0, 0.0, side), 4)) + 1e-4,
            )
        });
        let paints: [_; 2] = if side < 0.0 {
            [
                stuff::sand("sand_del2_dry", 5521)?,
                stuff::sand("sand_del2_wet", 5521)?,
            ]
        } else {
            [stuff::soil(0.0, 5522)?, stuff::soil(1.0, 5522)?]
        };
        for (s, m) in split.into_iter().zip(paints) {
            if !s.t.is_empty() {
                parts.push(s.with(m)?);
            }
        }
        // What does not soak in runs off along the slope and over the spout into a jar.
        let excess = (rain - k * (1.0 + suction * room / inside.max(1e-6))).max(0.0);
        let mut off = (rain * time - inside).max(0.0) * long * deep;
        if excess > 0.0 {
            let plane = KinematicPlane::new(
                Length::new(long),
                slope,
                ManningRoughness::new(0.03),
                Velocity::new(excess),
            )
            .map_err(text)?;
            // The film on the way does not count as run off yet.
            let film: f64 = (0..50)
                .map(|i| {
                    plane
                        .analytic_steady_depth(Length::new(long * (f64::from(i) + 0.5) / 50.0))
                        .value()
                })
                .sum::<f64>()
                * long
                / 50.0
                * deep;
            off = (off - film).max(0.0);
            // Water stands in the hollows of the wet ground.
            let mut skin = Surf::grid(200, 60, false, |a, b| {
                let (x, z) = (x0 + wide * (2.0 * a - 1.0), deep * (b - 0.5) * 0.99);
                let down = 0.5 * long - side * (x - x0);
                let h = plane
                    .analytic_steady_depth(Length::new(down.max(0.0)))
                    .value();
                v(x, foot + tall + slope * side * (x - x0) + h, z)
            });
            skin = facing(skin, v(0.0, 1.0, 0.0));
            parts.push(skin.round(super::common::water(
                rgb::reflectance([0.075, 0.052, 0.033]),
                0.02,
                2e-4,
                0.02,
                5524,
            )?)?);
        }
        let inner = 0.021;
        let level = 0.004 + off / (PI * inner * inner);
        let jx = side * 0.0245;
        let jar = Jar {
            inner,
            wall: 0.0016,
            base: 0.004,
            tall: 0.24,
            level: level.clamp(0.0046, 0.235),
            n: WATER,
        };
        // Fine grains colour what runs off.
        parts.extend(jar.standing(v(jx, 0.0, 0.085), |l| tint([0.80, 0.74, 0.62], 0.04)(l))?);
        // Spout from the low end of the box to the jar.
        let low = foot + tall - slope * wide;
        let sx = side * (0.20 - wide);
        let spout: Vec<V> = (0..=16)
            .map(|i| {
                let t = f64::from(i) / 16.0;
                v(
                    sx + (jx - sx) * t,
                    low - 0.004 - 0.045 * t - 0.03 * t * t,
                    0.02 + 0.055 * t,
                )
            })
            .collect();
        metal_parts.add(Surf::tube(&spout, 24, |_| 0.0055));
        // Frame of the box, behind and below and at the sides.
        for (lo, hi) in [
            (
                [x0 - wide - 0.008, foot - 0.008, -0.5 * deep - 0.008],
                [x0 + wide + 0.008, foot + 0.006, 0.5 * deep + 0.006],
            ),
            (
                [x0 - wide - 0.008, foot, -0.5 * deep - 0.008],
                [x0 + wide + 0.008, foot + tall + 0.05, -0.5 * deep],
            ),
        ] {
            metal_parts.add(slab(lo, hi, 0.0008));
        }
        for x in [x0 - wide - 0.008, x0 + wide] {
            let outer = (x - x0) * side > 0.0;
            let y = foot + tall + if outer { 0.05 } else { -slope * wide - 0.001 };
            metal_parts.add(slab(
                [x, foot, -0.5 * deep],
                [x + 0.008, y, 0.5 * deep + 0.004],
                0.0008,
            ));
        }
        // Gravel on the floor, not to lie on the table.
        for x in [x0 - 0.11, x0 + 0.11] {
            metal_parts.add(slab(
                [x - 0.015, 0.0, -0.04],
                [x + 0.015, foot - 0.007, 0.04],
                0.001,
            ));
        }
        // A few stones on the ground.
        let stone = shared(super::kit::ball(v(0.0, 0.0, 0.0), 1.0, 10), true)?;
        let copies: Vec<HerdCopy> = (0..26u32)
            .map(|i| {
                let u = |n| rng.uniform_f64(i, if side < 0.0 { 1 } else { 2 }, n);
                let (x, z) = (
                    x0 + wide * 0.95 * (2.0 * u(0) - 1.0),
                    0.45 * deep * (2.0 * u(1) - 1.0),
                );
                HerdCopy {
                    mesh: 0,
                    rotation: upright(v(u(2) - 0.5, 1.0, u(3) - 0.5), 6.0 * u(4)),
                    scale: 0.0012 + 0.0035 * u(5).powi(3),
                    position: v(x, lid(x, z), z),
                }
            })
            .collect();
        parts.push(herd(
            vec![stone],
            copies,
            stuff::stone("rock_limestone", 5523)?,
        ));
    }
    parts.push(super::kit::side_light()?);
    parts.push(metal_parts.with(metal("Al", 0.25)?)?);
    Ok(parts.into())
}

const SEED: crate::Input = input("seed", "むらの種", "1", 1.0, 0.0, 999.0);

pub(super) const DROPS: Phenomenon = Phenomenon {
    id: "raindrop_shapes",
    label: "落ちる雨粒の形",
    group: Group::Water,
    terms: &["PH-05-086"],
    about: "落ちている雨粒を止めて見たところ。小さい粒は丸く、大きい粒ほど下から風に押されて底が平たくなる（しずくの形ではない）。落ちる速さは測定の式、形は風の圧力と表面張力の釣り合いを、丸からの小さなずれとして解く。球の後ろ側の圧力は代表値。粒の揺れは入れない。粒の中には景色が逆さに映る",
    inputs: &[input(
        "largest",
        "いちばん大きい粒の直径",
        "mm",
        5.0,
        1.0,
        5.6,
    )],
    duration: None,
    view: View::new(
        [0.0, 1.42, 0.052],
        [0.0, 1.4205, 0.0],
        24.0,
        Light::Day(38.0, 60.0),
    ),
    build: drops,
};

pub(super) const PAINT: Phenomenon = Phenomenon {
    id: "running_paint",
    label: "板を流れ落ちるペンキ",
    group: Group::Water,
    terms: &["PH-05-085"],
    about: "立てた板の上のほうに横一筋に置いたペンキが、重さで薄くのびながら流れ落ちる。先は初めまっすぐで、やがて同じくらいの間隔の指に分かれる。膜の厚さと先の位置は、薄い膜の流れの解（ハパートの解）、指の間隔は表面張力と重さの式（未照合）。指の長さと形は代表値と乱数で、指が伸びる流れは解かない。端の丸みは表面張力の長さで決める",
    inputs: &[
        input(
            "paint",
            "1 m の幅あたりのペンキの断面積",
            "cm²",
            2.0,
            0.5,
            5.0,
        ),
        input("viscosity", "粘度", "Pa·s", 2.0, 0.2, 20.0),
        input("tilt", "板の傾き", "°", 75.0, 10.0, 89.0),
        SEED,
    ],
    duration: Some(12.0),
    view: View::new([0.12, 0.30, 0.62], [0.0, 0.215, -0.03], 36.0, Light::Studio),
    build: running,
};

pub(super) const STONE: Phenomenon = Phenomenon {
    id: "acid_rain_stone",
    label: "雨に溶けた石の彫刻",
    group: Group::Earth,
    terms: &["PH-09-059"],
    about: "同じ形に彫った石灰岩の花。左はひさしの下で雨に当たらず、右は長い年月の雨で細かい彫りが溶けて丸くなった。溶ける厚さは、雨が運び去れる炭酸カルシウムの量と、酸性雨の酸の量から求め、どこも表面に垂直に同じ厚さだけ減るとした。硬い所が残るでこぼこは代表値と乱数。すすや、乾いた空気の酸による傷みは計算に入れない",
    inputs: &[
        input("years", "年月", "年", 300.0, 0.0, 800.0),
        input("rain", "1 年の雨", "m", 1.2, 0.1, 4.0),
        input("acid", "雨の中の強い酸", "µmol/L", 60.0, 0.0, 1000.0),
        SEED,
    ],
    duration: None,
    view: View::new(
        [0.10, 0.92, 1.30],
        [0.0, 0.80, 0.0],
        38.0,
        Light::Day(42.0, 50.0),
    ),
    build: acid,
};

pub(super) const SOAK: Phenomenon = Phenomenon {
    id: "rain_on_soils",
    label: "しみ込む雨と流れ出る雨",
    group: Group::Earth,
    terms: &["PH-10-030", "PH-10-031"],
    about: "左は砂、右は細かい土を入れた箱に、同じ強さの雨を降らせた後、手前の板を外したところ。砂は雨を全部吸い、ぬれた所が深くまで届いて地下水になる。細かい土は吸いきれず、残りが表面を流れてびんにたまる。しみ込む量はグリーン・アンプトの式、流れの深さは斜面の流れの式。土の通しやすさは代表値。ぬれた境のむらと粒の配置は乱数",
    inputs: &[
        input("rain", "雨の強さ", "mm/時", 40.0, 1.0, 100.0),
        input("minutes", "降った時間", "分", 60.0, 1.0, 240.0),
        SEED,
    ],
    duration: Some(600.0),
    view: View::new([0.05, 0.42, 0.98], [0.0, 0.225, 0.0], 37.0, Light::Studio),
    build: soaking,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Against the ratio of the axes fitted to measured drops.
    #[test]
    fn drops_are_as_flat_as_measured() {
        for d in [0.001, 0.002, 0.0035, 0.005] {
            let u = raindrop_terminal_velocity(Length::new(d)).unwrap().value();
            let b = bulges(0.5 * d, 0.602 * u * u);
            let tall = drop_radius(&b, 0.0) + drop_radius(&b, PI);
            let wide = (0..=180)
                .map(|i| PI * f64::from(i) / 180.0)
                .map(|a| 2.0 * drop_radius(&b, a) * a.sin())
                .fold(0.0, f64::max);
            let want = echo_fluid::dispersed::raindrop_axis_ratio(Length::new(d))
                .unwrap()
                .value()
                .min(1.0);
            assert!(
                (tall / wide - want).abs() < 0.06,
                "{d}: {} {want}",
                tall / wide
            );
            // The foot is flatter than the top.
            assert!(drop_radius(&b, 0.0) < drop_radius(&b, PI));
        }
    }

    /// The front moves as fast as a film of its thickness flows on a wall (the solution of Nusselt in the crate).
    #[test]
    fn paint_runs_as_fast_as_its_film() {
        use echo_core::units::{Acceleration, Density, Dimensionless, Quantity};
        use echo_fluid::thin_film::lubrication::{FilmProperties, nusselt_mean_velocity};
        let (area, g, nu, t) = (2e-4, 9.80665, 2.0 / 1200.0, 6.0);
        let x = run(area, g, nu, t);
        let h = (nu * x / (g * t)).sqrt();
        let film = FilmProperties::new(
            Density::new(1200.0),
            Quantity::new(2.0),
            Quantity::new(0.03),
            Acceleration::new(g),
            Dimensionless::new(0.5 * PI),
        )
        .unwrap();
        let want = nusselt_mean_velocity(&film, Length::new(h))
            .unwrap()
            .value();
        let got = (run(area, g, nu, t + 1e-4) - run(area, g, nu, t - 1e-4)) / 2e-4;
        assert!((got / want - 1.0).abs() < 1e-5, "{got} {want}");
        assert!((2.0 / 3.0 * h * x / area - 1.0).abs() < 1e-9);
    }

    /// Rain in balance with the air has the pH 5.6, and takes some 20 µm of limestone with each metre.
    #[test]
    fn clean_rain_and_limestone() {
        let (each, ph) = dissolved(0.0).unwrap();
        assert!((ph - 5.6).abs() < 0.05, "{ph}");
        // 18.8 µm/m of rain (Lipfert 1989, cited from memory).
        assert!((each / 18.8e-6 - 1.0).abs() < 0.1, "{each}");
        let (_, ph) = dissolved(1e-4).unwrap();
        assert!((ph - 4.0).abs() < 0.02);
    }

    /// A ball loses its radius, a flat face goes back.
    #[test]
    fn stone_goes_square_to_its_surface() {
        let (n, cell) = (121, 1e-3);
        let r = 0.03;
        let ball: Vec<f64> = (0..n * n)
            .map(|k| {
                let (x, y) = ((k % n) as f64 - 60.0, (k / n) as f64 - 60.0);
                let d2 = (x * x + y * y) * cell * cell;
                if d2 < r * r { (r * r - d2).sqrt() } else { 0.0 }
            })
            .collect();
        let w = worn(&ball, n, cell, 0.01);
        assert!((w[60 * n + 60] - 0.02).abs() < 1e-6);
        assert!((w[60 * n + 70] - (0.0004f64 - 0.0001).sqrt()).abs() < 5e-4);
        assert!((w[0] + 0.01).abs() < 1e-9);
    }

    /// Rain on ground that takes it all, and the equation of Green and Ampt after ponding.
    #[test]
    fn rain_soaks_in() {
        let rain = 40e-3 / 3600.0;
        assert!((soaked(3.3e-5, 0.05, 0.3, rain, 3600.0).unwrap() - 0.04).abs() < 1e-12);
        let (k, s) = (1e-6, 0.089 * 0.2);
        let f = soaked(k, 0.089, 0.2, rain, 3600.0).unwrap();
        // F − Fp − s ln((s + F)/(s + Fp)) = k (t − tp).
        let fp = k * s / (rain - k);
        let left = f - fp - s * ((s + f) / (s + fp)).ln();
        assert!(
            (left / (k * (3600.0 - fp / rain)) - 1.0).abs() < 1e-3,
            "{left}"
        );
    }
}
