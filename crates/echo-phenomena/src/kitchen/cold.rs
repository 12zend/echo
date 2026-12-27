//! Water from the air on cold glass: as frost on a window and as drops on a glass of ice water.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Length, Pressure, Quantity, Temperature};
use echo_fluid::phase_change::sublimation::{frost_deposition_flux, frost_point};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Primitive;
use echo_thermo::humid::air::MoistAir;
use echo_thermo::humid::condensation::{CondensingWall, solve_surface_balance};

use super::{ball, liquid, medium, pane, smooth, still, text, tumbler};
use crate::gallery::{Light, View};
use crate::ice::around;
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, Kit, fractal, grain};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

/// Inner face of a single pane (°C) and the frost it gathers, kg m⁻² s⁻¹.
///
/// Terms: PH-05-024
fn window(room: f64, outside: f64, humidity: f64) -> Result<(f64, f64), String> {
    // Heat transfer with radiation inside 8 and outside 23 W m⁻² K⁻¹, 3 mm of glass (ISO 6946 values).
    let (inner, outer, glass) = (8.0, 23.0, 1.0 / 0.003);
    let through = 1.0 / (1.0 / inner + 1.0 / outer + 1.0 / glass);
    let face = room - through * (room - outside) / inner;
    let vapour = humidity
        * echo_fluid::phase_change::sublimation::water_saturation_pressure(Temperature::new(
            room + 273.15,
        ))
        .map_err(text)?
        .value();
    let frosty = frost_point(Pressure::new(vapour)).map_or(true, |t| t.value() - 273.15 > face);
    if face >= -0.1 || !frosty {
        return Ok((face, 0.0));
    }
    // The part of the transfer that is convection, 3 W m⁻² K⁻¹, carries vapour too (Lewis relation).
    let j = frost_deposition_flux(
        Temperature::new(face + 273.15),
        Temperature::new(room + 273.15),
        Pressure::new(vapour),
        Quantity::new(3.0 / 1200.0),
    )
    .map_err(text)?;
    Ok((face, j.value().max(0.0)))
}

/// Tip of a growing blade of ice.
#[derive(Clone, Copy)]
struct Tip {
    at: [f64; 2],
    way: f64,
    turn: f64,
    level: u32,
    id: u32,
    parent: u32,
    walked: f64,
    last: f64,
    side: f64,
    born: f64,
}

fn frost_window(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xF057);
    let (_, flux) = window(cx.get("room"), cx.get("outside"), cx.get("humidity") * 1e-2)?;
    // Frost of 300 kg/m³ thickens at `flux/300`. The tips stand in moist air and run ahead 300 times as
    // fast (order of magnitude, unverified).
    let thicken = flux / 300.0;
    let speed = 300.0 * thicken;
    let reach = speed * cx.time;
    let (w, h) = (0.30, 0.24);
    let (lo, hi) = ([-0.5 * w, 0.0], [0.5 * w, h]);
    let step = 3.5e-4;
    let cell = 3.0e-4;
    let (nx, ny) = ((w / cell) as usize + 2, (h / cell) as usize + 2);
    let mut owner = vec![0u32; nx * ny];
    let slot = |p: [f64; 2]| {
        let i = ((p[0] - lo[0]) / cell) as usize;
        let j = ((p[1] - lo[1]) / cell) as usize;
        i.min(nx - 1) + nx * j.min(ny - 1)
    };
    let mut tips: Vec<Tip> = Vec::new();
    let mut next = 1u32;
    // Stem of each blade.
    let mut stem = vec![0u32];
    // Scratches and dirt at the edges and a few on the pane start the stems; the glass is coldest below.
    for i in 0..34u32 {
        let u = |k| rng.uniform_f64(i, 1, k);
        let (at, way) = match i {
            0..=15 => ([lo[0] + w * u(0), 0.001], PI * (0.25 + 0.5 * u(1))),
            16..=20 => ([lo[0] + 0.001, 0.7 * h * u(0)], PI * (u(1) - 0.5) * 0.6),
            21..=25 => (
                [hi[0] - 0.001, 0.7 * h * u(0)],
                PI * (1.0 + 0.6 * (u(1) - 0.5)),
            ),
            _ => (
                [lo[0] + w * u(0), h * (0.15 + 0.7 * u(2) * u(2))],
                2.0 * PI * u(1),
            ),
        };
        tips.push(Tip {
            at,
            way,
            turn: 11.0 * (u(3) - 0.5),
            level: 0,
            id: next,
            parent: 0,
            walked: 0.0,
            last: 0.0,
            side: if u(4) > 0.5 { 1.0 } else { -1.0 },
            born: 0.10 * u(5),
        });
        stem.push(0);
        next += 1;
    }
    let mut blades: Vec<([f64; 2], [f64; 2], u32, f64)> = Vec::new();
    let mut grown = 0.0;
    while grown < reach && blades.len() < 330_000 && !tips.is_empty() {
        let mut more = Vec::new();
        tips.retain_mut(|t| {
            // Side blades grow in the shade of the stem, a little slower.
            let pace = [1.0, 0.72, 0.5, 0.36][t.level as usize];
            if grown < t.born {
                return true;
            }
            t.way += t.turn * step * pace
                + 0.05 * (rng.uniform_f64(t.id, 9, (t.walked / step) as u32) - 0.5);
            let d = step * pace;
            let to = [t.at[0] + d * t.way.cos(), t.at[1] + d * t.way.sin()];
            if !(0..2).all(|k| to[k] > lo[k] && to[k] < hi[k]) {
                return false;
            }
            let ahead = [to[0] + cell * t.way.cos(), to[1] + cell * t.way.sin()];
            for q in [to, ahead] {
                let o = owner[slot(q)];
                // The own side blades do not stop a stem, and the stem lets a side blade begin.
                let kin = stem[o as usize] == t.id
                    || t.walked < 5.0 * cell && (o == t.parent || stem[o as usize] == t.parent);
                if o != 0 && o != t.id && !kin {
                    return false;
                }
            }
            owner[slot(to)] = t.id;
            blades.push((t.at, to, t.level, grown));
            t.at = to;
            t.walked += d;
            let gap = [1.15e-3, 0.95e-3, 0.9e-3, 1.0][t.level as usize];
            if t.level < 3 && t.walked - t.last > gap && t.walked > 1.5 * gap {
                t.last = t.walked;
                t.side = -t.side;
                for s in [t.side, -t.side] {
                    // Ice branches at 60°.
                    more.push(Tip {
                        way: t.way + s * PI / 3.0,
                        turn: -s * [9.0, 6.0, 0.0, 0.0][t.level as usize],
                        level: t.level + 1,
                        id: next,
                        parent: t.id,
                        walked: 0.0,
                        last: 0.0,
                        born: grown,
                        ..*t
                    });
                    stem.push(t.id);
                    next += 1;
                }
            }
            true
        });
        tips.extend(more);
        grown += step;
    }
    let mut ice = Surf::default();
    for (a, b, level, when) in &blades {
        let age = (reach - when) / speed.max(1e-12);
        // A blade widens and thickens after its tip has passed.
        let wide =
            (0.7e-4 + 14.0 * thicken * age).min([1.8e-4, 1.3e-4, 1.0e-4, 0.8e-4][*level as usize]);
        let high = (3.0e-5 + 2.0 * thicken * age).min(2.6e-4);
        let d = [b[0] - a[0], b[1] - a[1]];
        let l = d[0].hypot(d[1]).max(1e-12);
        let n = [-d[1] / l * wide, d[0] / l * wide];
        let s = ice.v.len() as u32;
        for p in [a, b] {
            ice.v.push(v(p[0] + n[0], p[1] + n[1], 0.0));
            ice.v.push(v(p[0], p[1], high));
            ice.v.push(v(p[0] - n[0], p[1] - n[1], 0.0));
        }
        for [i, j, k] in [[1, 0, 3], [1, 3, 4], [2, 1, 4], [2, 4, 5]] {
            ice.push(s + i, s + j, s + k);
        }
    }
    let mut parts: Vec<Primitive> = Vec::new();
    // Between the ferns a thin haze of small grains covers the glass when it is cold long enough.
    if !ice.t.is_empty() {
        ice.map(|p| p + v(0.0, 0.0, 4.0e-5));
        let white = Kit {
            tones: vec![
                rgb::reflectance([0.80, 0.85, 0.89]),
                rgb::reflectance([0.94, 0.955, 0.965]),
            ],
            tone: grain(0.6, (0.0, 1.0), vec![fractal([0.003; 3], 3, 0.6, 602)]),
            index: 1.31,
            alpha: grain(0.30, (0.08, 0.6), vec![fractal([0.002; 3], 2, 0.2, 603)]),
            relief: None,
            // Light that meets the thin blades mostly goes on.
            through: 0.62,
            lying: false,
        };
        parts.push(ice.with(white.made()?)?);
    }
    let glass = Surf::grid(1, 1, false, |u, q| v(lo[0] + w * u, h * q, 0.0));
    parts.push(glass.with(pane(3.0e-3)?)?);
    // Sash around the pane.
    let mut wood = Surf::default();
    let bar = |a: V, b: V| Surf::block(a, b, 0.003);
    let (d, t) = (0.022, 0.045);
    for (a, b) in [
        (v(lo[0] - t, -t, -d), v(hi[0] + t, 0.0, d)),
        (v(lo[0] - t, h, -d), v(hi[0] + t, h + t, d)),
        (v(lo[0] - t, 0.0, -d), v(lo[0], h, d)),
        (v(hi[0], 0.0, -d), v(hi[0] + t, h, d)),
        (
            v(lo[0] - t - 0.5, -t - 0.012, -d),
            v(hi[0] + t + 0.5, -t, 0.11),
        ),
    ] {
        wood.add(bar(a, b));
    }
    parts.push(wood.with(stuff::glaze([0.66, 0.65, 0.61], 0.3, 605)?)?);
    // Winter outside: snow, a dark wood, and the walls of the room beside the window.
    let ground = -1.6;
    let mut snow = around(0.02, ground, 3000.0);
    snow.map(|p| p + v(0.0, 0.0, -0.1));
    parts.push(snow.with(stuff::snow(606)?)?);
    let mut firs = Surf::default();
    for i in 0..150u32 {
        let u = |k| rng.uniform_f64(i, 4, k);
        let tall = 7.0 + 8.0 * u(0);
        let at = v(
            -60.0 + 0.8 * f64::from(i) + 2.0 * u(1),
            ground,
            -38.0 - 26.0 * u(2),
        );
        let mut s = Surf::lathe(
            &(0..=18)
                .map(|j| {
                    let q = f64::from(j) / 18.0;
                    let r = 0.20
                        * tall
                        * (1.0 - q)
                        * (0.72 + 0.28 * (f64::from(j % 3) / 2.0 - 1.0).abs());
                    (if j == 18 { 0.0 } else { r }, tall * (0.06 + 0.94 * q))
                })
                .collect::<Vec<_>>(),
            14,
        );
        s.map(|p| p * (1.0 + 0.13 * noise(u64::from(i), p * 1.4, 3)));
        s.map(|p| p + at);
        firs.add(s);
    }
    parts.push(firs.with(stuff::leaf(
        &[[0.012, 0.020, 0.013], [0.035, 0.050, 0.030]],
        607,
    )?)?);
    let mut wall = Surf::default();
    for (a, b) in [
        (v(-3.0, -2.0, -0.10), v(lo[0] - t, 2.0, 0.0)),
        (v(hi[0] + t, -2.0, -0.10), v(3.0, 2.0, 0.0)),
        (v(lo[0] - t, h + t, -0.10), v(hi[0] + t, 2.0, 0.0)),
        (v(lo[0] - t, -2.0, -0.10), v(hi[0] + t, -t, 0.0)),
        (v(-3.0, 2.0, -0.1), v(3.0, 2.1, 4.0)),
    ] {
        wall.add(Surf::cuboid(a, b));
    }
    parts.push(wall.with(stuff::plaster([0.62, 0.58, 0.51], 608)?)?);
    let mut all: Parts = parts.into();
    for p in &mut all.primitives {
        let up = crate::Placement {
            position: v(0.0, 0.06, 0.0),
            ..crate::Placement::default()
        };
        let one = Parts::from(vec![p.clone()]).placed(&up)?;
        *p = one.primitives.into_iter().next().ok_or("empty")?;
    }
    Ok(all)
}

pub(super) const FROST_WINDOW: Phenomenon = Phenomenon {
    id: "frost_window",
    label: "窓に育つ霜の花",
    group: Group::Water,
    terms: &["PH-05-024"],
    about: "部屋の水蒸気が、霜点より冷えたガラスの内側で直接氷になる。積もる速さは気温と湿度から計算し、枝は 60° に分かれて、ほかの枝に当たると止まる。先の速さは代表値、始まる場所と曲がり方は乱数",
    inputs: &[
        input("outside", "外の気温", "°C", -18.0, -50.0, 5.0),
        input("room", "部屋の気温", "°C", 12.0, -5.0, 25.0),
        input("humidity", "部屋の湿度", "%", 65.0, 5.0, 100.0),
        SEED,
    ],
    duration: Some(8.0 * 3600.0),
    view: View::new(
        [0.015, 0.17, 0.33],
        [0.0, 0.165, 0.0],
        40.0,
        Light::Bare(14.0, -62.0),
    ),
    build: frost_window,
};

// ---------------------------------------------------------------- cold drink

/// Volume of a drop over the area of its foot times the radius of the foot, for a contact angle.
fn fullness(angle: f64) -> f64 {
    let (s, c) = angle.sin_cos();
    (1.0 - c).powi(2) * (2.0 + c) / (3.0 * s.powi(3))
}

/// Water on the outside (kg/m²) and share of the ice left after `seconds`.
///
/// Terms: PH-06-045, PH-05-020, PH-05-021, PH-27-021
fn sweat(room: f64, humidity: f64, seconds: f64, ice: f64) -> Result<(f64, f64), String> {
    let air = MoistAir::new(
        Temperature::new(room + 273.15),
        Pressure::new(101_325.0),
        humidity,
    )
    .map_err(text)?;
    let area = 0.021;
    let (mut dew, mut left, mut warm) = (0.0f64, ice, 0.4f64);
    let n = 240;
    let dt = seconds / f64::from(n);
    for _ in 0..n {
        let wall = CondensingWall {
            height: Length::new(0.09),
            thickness: Length::new(0.002),
            conductivity: Quantity::new(1.0),
            emissivity: 0.9,
            inner_temperature: Temperature::new(273.15 + warm),
            radiant_temperature: Temperature::new(room + 273.15),
        };
        let b = solve_surface_balance(&air, &wall).map_err(text)?;
        dew = (dew + b.condensation_rate.value() * dt).max(0.0);
        let heat = b.conducted_flux.value() * area * dt;
        if left > 0.0 {
            left = (left - heat / 3.337e5).max(0.0);
        } else {
            warm = (warm + heat / (0.25 * 4186.0)).min(room - 0.5);
        }
    }
    Ok((dew, if ice > 0.0 { left / ice } else { 0.0 }))
}

fn cold_glass(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xD12);
    let (r, high, wall) = (0.032, 0.118, 0.002);
    let level = 0.098;
    let ice = 0.08;
    let (dew, left) = sweat(cx.get("room"), cx.get("humidity") * 1e-2, cx.time, ice)?;
    let mut parts = tumbler(r, high, wall, level, None)?;
    // Four cubes that shrink evenly, just under the surface.
    let side = (ice * left / 4.0 / 917.0).cbrt();
    if side > 1e-3 {
        let mut cubes = Surf::default();
        let half = 0.5 * side * 1.07;
        for i in 0..4u32 {
            let u = |k| rng.uniform_f64(i, 2, k);
            let row = f64::from(i / 2);
            let a = PI * (f64::from(i % 2) + 0.5 * row) + 0.5 * u(0);
            let mut s = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 40);
            s.map(|p| {
                let m = (p.x.abs().powi(5) + p.y.abs().powi(5) + p.z.abs().powi(5)).powf(-0.2);
                p * (half * m * (1.0 + 0.035 * noise(seed + u64::from(i), p * 1.7, 2)))
            });
            // Neighbours keep clear of each other and of the wall.
            let q = (0.72 * side).min(r - 0.0005 - 0.72 * side).max(0.0);
            let rot = upright(
                v(0.25 * (u(1) - 0.5), 1.0, 0.25 * (u(2) - 0.5)),
                a + 0.3 * u(3),
            );
            let at = v(
                q * a.cos(),
                level - 0.0012 - 0.56 * side - row * 1.13 * side,
                q * a.sin(),
            );
            s.map(|p| rot.mul_vec(p) + at);
            cubes.add(s);
        }
        parts.push(cubes.round(liquid(
            still("ice")?,
            Some(still("water")?),
            // Small bubbles frozen into the ice.
            Some(medium(|_| 0.0, |_| 9.0, 0.7)?),
        ))?);
    }
    // Drops cover about 55 % of cold glass once they touch and merge (Beysens & Knobler 1986); their mean
    // size follows from the water per area. A drop slides when it is wider than about 3 mm.
    let angle = 65f64.to_radians();
    let share = 0.55;
    let mean = dew / 1000.0 / (share * fullness(angle));
    let slide = 1.6e-3;
    let around_glass = 2.0 * PI * (r + wall);
    let (foot, top) = (0.004, level + 0.004);
    let mut drops: Vec<HerdCopy> = Vec::new();
    if mean > 1.0e-5 {
        let size = |t: f64| mean * (0.35 + 2.3 * t * t);
        let cell = (2.0 * size(1.0)).max(2e-4);
        let (cu, cy) = (
            (around_glass / cell).ceil() as i64,
            ((top - foot) / cell).ceil() as i64,
        );
        let mut grid: Vec<Vec<[f64; 3]>> = vec![Vec::new(); (cu * cy) as usize];
        // Tracks of drops that ran down.
        let runs = ((size(1.0) / slide - 0.8).max(0.0) * 16.0).min(24.0) as u32;
        let tracks: Vec<(f64, f64, f64)> = (0..runs)
            .map(|i| {
                let u = |k| rng.uniform_f64(i, 7, k);
                (
                    around_glass * u(0),
                    foot + (top - foot) * (0.35 + 0.6 * u(1)),
                    foot + 0.5 * (top - foot) * u(2) * u(2),
                )
            })
            .collect();
        let bend =
            |i: usize, y: f64| 0.0014 * noise(seed + 70 + i as u64, v(y * 60.0, 0.0, 0.0), 2);
        let place = |s: f64, y: f64, scale: f64, mesh: u32, drops: &mut Vec<HerdCopy>| {
            let a = s / (r + wall);
            let out = v(a.cos(), 0.0, a.sin());
            let (up, side) = (v(0.0, 1.0, 0.0), v(0.0, 1.0, 0.0).cross(out));
            // Local y points away from the glass, local z upwards.
            let x = side * -1.0;
            drops.push(HerdCopy {
                mesh,
                rotation: echo_core::math::Mat3::from_rows([
                    [x.x, out.x, up.x],
                    [x.y, out.y, up.y],
                    [x.z, out.z, up.z],
                ]),
                scale,
                position: out * (r + wall) + v(0.0, y, 0.0),
            });
        };
        for (i, t) in tracks.iter().enumerate() {
            let q = slide * 1.05;
            let s = t.0 + bend(i, t.2);
            place(s, t.2, q, 3, &mut drops);
            let c = ((s.rem_euclid(around_glass) / cell) as i64).min(cu - 1);
            let j = (((t.2 - foot) / cell) as i64).clamp(0, cy - 1);
            grid[(c + cu * j) as usize].push([s.rem_euclid(around_glass), t.2, q]);
        }
        let mut covered = 0.0;
        let area = around_glass * (top - foot);
        let tries = (6.0 * area / (PI * mean * mean)).min(500_000.0) as u32;
        for i in 0..tries {
            if covered > share * area {
                break;
            }
            let u = |k| rng.uniform_f64(i, 3, k);
            // Large ones first, small ones into the gaps.
            let t = (1.0 - f64::from(i) / f64::from(tries)).powf(1.5) * (0.6 + 0.4 * u(0));
            let q = size(t).min(slide);
            let (s, y) = (around_glass * u(1), foot + (top - foot) * u(2));
            // Glass above the drink is hardly cold.
            if y > level - 0.002 && u(3) < smooth(level - 0.002, top, y) {
                continue;
            }
            let swept = tracks
                .iter()
                .enumerate()
                .any(|(i, t)| y < t.1 && y > t.2 && (s - t.0 - bend(i, y)).abs() < 0.8 * slide);
            if swept && q > 0.12 * slide {
                continue;
            }
            let (c, j) = ((s / cell) as i64, ((y - foot) / cell) as i64);
            let free = (-1..=1).all(|a| {
                (-1..=1).all(|b| {
                    let (c, j) = ((c + a).rem_euclid(cu), j + b);
                    j < 0
                        || j >= cy
                        || grid[(c + cu * j) as usize].iter().all(|o| {
                            let ds = (o[0] - s).abs();
                            let ds = ds.min(around_glass - ds);
                            ds.hypot(o[1] - y) > 0.98 * (o[2] + q)
                        })
                })
            });
            if !free {
                continue;
            }
            covered += PI * q * q;
            grid[(c.min(cu - 1) + cu * j.min(cy - 1)) as usize].push([s, y, q]);
            place(s, y, q, i % 3, &mut drops);
        }
    }
    if !drops.is_empty() {
        let meshes = (0..4u64)
            .map(|k| {
                let mut s = Surf::lathe(
                    &(0..=9)
                        .map(|i| {
                            let a = angle * (1.0 - f64::from(i) / 9.0);
                            (
                                if i == 9 { 0.0 } else { a.sin() / angle.sin() },
                                (a.cos() - angle.cos()) / angle.sin(),
                            )
                        })
                        .collect::<Vec<_>>(),
                    20,
                );
                s.map(|p| {
                    let wob =
                        1.0 + if k < 3 { 0.10 } else { 0.03 } * noise(90 + k, v(p.x, 0.0, p.z), 2);
                    // The weight makes the lower side fuller.
                    let sag = 1.0 - 0.14 * p.z;
                    v(
                        p.x * wob,
                        p.y * sag,
                        p.z * wob * if k == 3 { 1.25 } else { 1.0 },
                    )
                });
                shared(s, true)
            })
            .collect::<Result<Vec<_>, _>>()?;
        parts.push(herd(meshes, drops, liquid(still("water")?, None, None)));
    }
    // Coaster.
    let mat = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.047, 0.0),
            (0.0485, 0.0015),
            (0.0485, 0.0038),
            (0.047, 0.005),
            (0.0, 0.005),
        ],
        120,
    );
    for p in &mut parts {
        let up = crate::Placement {
            position: v(0.0, 0.0051, 0.0),
            ..crate::Placement::default()
        };
        let one = Parts::from(vec![p.clone()]).placed(&up)?;
        *p = one.primitives.into_iter().next().ok_or("empty")?;
    }
    parts.push(mat.with(stuff::pine(0.0, 611)?)?);
    super::nook(cx, parts.into())
}

pub(super) const COLD_GLASS: Phenomenon = Phenomenon {
    id: "cold_glass",
    label: "汗をかく氷水のコップ",
    group: Group::Water,
    terms: &["PH-27-021", "PH-06-045", "PH-05-020", "PH-05-021"],
    about: "冷えた外側に部屋の水蒸気が付く量と、氷が融ける量を、熱と水蒸気の釣り合いから計算する。粒の大きさは水の量から、覆う割合は 55 %。大きい粒は流れ落ちて筋を残す。氷は水面のすぐ下に沈めて描く。粒の場所は乱数",
    inputs: &[
        input("room", "部屋の気温", "°C", 28.0, 5.0, 40.0),
        input("humidity", "部屋の湿度", "%", 65.0, 5.0, 98.0),
        SEED,
        super::BACKDROP,
    ],
    duration: Some(3600.0),
    view: View::new(
        [0.020, 0.150, 0.300],
        [0.000, 0.094, 0.000],
        30.0,
        super::CLOUDY,
    ),
    build: cold_glass,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// A single pane is 5.8 times as good a conductor as a square metre of a wall with U = 1: at −18 °C
    /// outside its inner face is far below zero; in mild weather it stays clear.
    #[test]
    fn frost_needs_a_cold_pane() {
        let (face, j) = window(12.0, -18.0, 0.65).unwrap();
        assert!((face - (12.0 - 5.81 * 30.0 / 8.0)).abs() < 0.2, "{face}");
        // 6.93 g/m³ in the air (65 % of 10.66) against 2.17 over ice at the pane.
        assert!((j / (2.5e-3 * 4.76e-3) - 1.0).abs() < 0.1, "{j}");
        assert_eq!(window(20.0, 5.0, 0.5).unwrap().1, 0.0);
        assert_eq!(window(12.0, -18.0, 0.10).unwrap().1, 0.0);
    }

    /// Half a ball has the volume `2/3 r` over its foot.
    #[test]
    fn drops_hold_the_dew() {
        assert!((fullness(0.5 * PI) - 2.0 / 3.0).abs() < 1e-12);
        let (damp, left) = sweat(28.0, 0.65, 1800.0, 0.08).unwrap();
        let (dry, _) = sweat(28.0, 0.12, 1800.0, 0.08).unwrap();
        assert_eq!(dry, 0.0);
        // By hand: natural convection of 7 W m⁻² K⁻¹ brings 7·10⁻⁵ kg m⁻² s⁻¹ of water, and with the radiation
        // about 510 W/m² of heat: 58 g of ice in half an hour.
        assert!((damp / 0.126 - 1.0).abs() < 0.3, "{damp}");
        assert!((left - 22.0 / 80.0).abs() < 0.15, "{left}");
    }
}
