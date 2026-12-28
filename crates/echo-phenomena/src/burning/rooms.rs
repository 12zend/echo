//! Fires in rooms: the layer of smoke under the ceiling and flashover, and the blast of flame when a door is
//! opened on a fire that has used up its air. For looking at and for fire safety.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_light::integrator::Primitive;

use super::flames::{
    Blaze, Smoke, blank, burning, chaos, dusk, flame_height, lamp, mix, panel, pictured, sheet,
    shift, smoke, smooth,
};
use crate::gallery::{Light, View};
use crate::home::{Hanging, curtain};
use crate::places::{boards, herd};
use crate::shapes::{Surf, V, v};
use crate::stuff::{self, fractal};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

const G: f64 = 9.806_65;
const CP: f64 = 1005.0;
/// Outside air: temperature (K) and density (kg/m³).
const T0: f64 = 293.15;
const RHO: f64 = 1.204;

/// Room with one opening: width, depth, height; width and height of the opening, m.
#[derive(Clone, Copy)]
pub(super) struct Box4 {
    pub(super) room: [f64; 3],
    pub(super) open: [f64; 2],
}

/// State of the hot layer under the ceiling.
#[derive(Clone, Copy, Debug)]
pub(super) struct Layer {
    /// Heat of the fire, W.
    pub(super) power: f64,
    /// Temperature, K, and height of the lower edge, m.
    pub(super) kelvin: f64,
    pub(super) edge: f64,
    /// Soot, g/m³.
    pub(super) soot: f64,
    /// Time at which the layer reached 600 °C, s.
    pub(super) flash: Option<f64>,
}

/// Air that a plume draws in up to the height `z`, kg/s: Zukoski (1981).
///
/// Terms: PH-12-034
pub(super) fn drawn(power: f64, z: f64) -> f64 {
    let s = RHO * CP * T0 * (G * z).sqrt() * z * z;
    0.21 * RHO * (G * z).sqrt() * z * z * (power / s).cbrt()
}

/// Two zones: a fire that grows as `growth · t²` fills the room with smoke from the ceiling down; the smoke
/// leaves through the upper part of the opening. When the layer is hotter than 600 °C everything burns.
///
/// Terms: PH-12-021, PH-12-034
pub(super) fn zones(b: Box4, growth: f64, yields: f64, time: f64) -> Layer {
    let floor = b.room[0] * b.room[1];
    let high = b.room[2];
    let round = 2.0 * (b.room[0] + b.room[1]);
    let (mut mass, mut heat, mut soot) = (1e-3, 0.0, 0.0);
    let mut flash: Option<f64> = None;
    let dt = 0.05;
    let state = |mass: f64, heat: f64| {
        let t = T0 + heat / (CP * mass);
        let deep = (mass * t / (RHO * T0) / floor).min(high - 0.25);
        (t, high - deep)
    };
    // Air through the opening limits the fire: 1500 kW per m^(5/2) (Kawagoe; Babrauskas 1980).
    let most = 1.5e6 * b.open[0] * b.open[1].powf(1.5);
    let mut power = 0.0;
    for i in 0..(time / dt) as usize {
        let t = i as f64 * dt;
        power = (growth * t * t).min(most);
        if let Some(f) = flash {
            power += (most - power).max(0.0) * smooth(0.0, 12.0, t - f);
        }
        let (kelvin, edge) = state(mass, heat);
        if flash.is_none() && kelvin > 873.0 {
            flash = Some(t);
        }
        let air = drawn((0.7 * power).max(1.0), edge.max(0.1));
        let gap = (b.open[1] - edge).max(0.0);
        let out = 2.0 / 3.0
            * 0.7
            * b.open[0]
            * RHO
            * (T0 / kelvin).sqrt()
            * (2.0 * G * (kelvin - T0) / kelvin).max(0.0).sqrt()
            * gap.powf(1.5);
        let wall = 30.0 * (floor + round * (high - edge)) * (kelvin - T0);
        let share = (out / mass).min(1.0 / dt);
        mass += dt * (air - share * mass);
        heat += dt * (0.7 * power - wall - share * heat);
        // Heat of combustion 20 MJ/kg.
        soot += dt * (yields * power / 2.0e7 * 1e3 - share * soot);
    }
    let (kelvin, edge) = state(mass, heat);
    Layer {
        power,
        kelvin,
        edge,
        soot: soot / (floor * (high - edge)),
        flash,
    }
}

const ROOM: Box4 = Box4 {
    room: [3.8, 3.0, 2.4],
    open: [2.7, 2.02],
};

fn room_fire(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let rng = Rng::new(seed, 0x4F1E);
    let t = cx.time;
    let layer = zones(ROOM, cx.get("growth"), cx.get("yield"), t);
    let after = layer.flash.map_or(-1.0, |f| t - f);
    let all = smooth(0.0, 6.0, after);
    let [wide, deep, high] = ROOM.room;
    let (hw, open) = (0.5 * wide, ROOM.open);
    let mut primitives: Vec<Primitive> = Vec::new();
    // Walls: soot settles where the smoke has been.
    let stained = move |y: f64, k: f64, a: f64| {
        let line = layer.edge + 0.05 * c.sum(v(a * 1.6, k, 0.0) + o, 3, 1.0);
        let dark = smooth(line - 0.10, line + 0.35, y) * (layer.soot * 0.55 + t / 420.0).min(0.80)
            + 0.55 * all;
        let blot = 0.10 * c.sum(v(a * 2.3, y * 2.3, k), 4, 1.0);
        mix(
            [0.60, 0.565, 0.49],
            [0.030, 0.027, 0.025],
            dark + blot * dark,
        )
    };
    let rough = || blank(0.6, vec![fractal([0.004; 3], 4, 8e-5, 941)], 0.0);
    let mut side = |o1: V, eu: V, ew: V, k: f64| -> Result<(), String> {
        let s = Surf::grid(8, 8, false, |a, b| o1 + eu * a + ew * b);
        let uv: Vec<[f64; 2]> = (0..s.v.len())
            .map(|i| [(i % 9) as f64 / 8.0, (i / 9) as f64 / 8.0])
            .collect();
        primitives.push(pictured(
            s,
            &uv,
            [512, 512],
            |a, b| stained((o1 + ew * b).y, k, eu.norm() * a),
            rough()?,
        )?);
        Ok(())
    };
    side(
        v(-hw, 0.0, -deep),
        v(wide, 0.0, 0.0),
        v(0.0, high, 0.0),
        1.0,
    )?;
    side(v(-hw, 0.0, 0.0), v(0.0, 0.0, -deep), v(0.0, high, 0.0), 2.0)?;
    side(v(hw, 0.0, -deep), v(0.0, 0.0, deep), v(0.0, high, 0.0), 3.0)?;
    // Ceiling.
    {
        let s = Surf::grid(8, 8, false, |a, b| {
            v(-hw + wide * a, high, -deep + deep * b)
        });
        let uv: Vec<[f64; 2]> = (0..s.v.len())
            .map(|i| [(i % 9) as f64 / 8.0, (i / 9) as f64 / 8.0])
            .collect();
        primitives.push(pictured(
            s,
            &uv,
            [256, 256],
            |a, b| mix(stained(high, a * 9.0, b * 3.0), [0.015; 3], 0.4 * all),
            rough()?,
        )?);
    }
    // Front of the test building: blocks with the wide opening.
    let mut front = Surf::default();
    let thick = 0.16;
    let edge = 0.5 * open[0];
    front.add(Surf::cuboid(v(-3.6, 0.0, 0.0), v(-edge, 3.1, thick)));
    front.add(Surf::cuboid(v(edge, 0.0, 0.0), v(3.6, 3.1, thick)));
    front.add(Surf::cuboid(v(-edge, open[1], 0.0), v(edge, 3.1, thick)));
    primitives.push(front.with(stuff::concrete(942)?)?);
    let (fm, fc) = boards(&rng, 1, ([-hw, -deep], [hw, 0.0]), 0.0, (0.12, 1.6, 0.02))?;
    primitives.push(herd(fm, fc, stuff::pine(0.5, 943)?));
    let ground = Surf::heights((14.0, 14.0), (120, 120), |x, z| {
        -0.02 + 0.006 * c.sum(v(x, 0.0, z) * 0.8, 3, 1.0)
    });
    primitives.push(moved(ground, v(0.0, 0.0, 14.05)).round(stuff::concrete(944)?)?);
    // Sofa along the back wall.
    // Cloth and varnish darken under the hot layer (from 150 °C to 500 °C, unverified).
    let char = smooth(420.0, 770.0, layer.kelvin).max(all);
    let cloth =
        |c: [f64; 3], s: u32| stuff::upholstery(mix(c, [0.02, 0.018, 0.016], 0.85 * char), s);
    let mut sofa = Surf::default();
    let base = v(-0.55, 0.0, -deep + 0.08);
    for (a, b, cut) in [
        (v(-0.98, 0.10, 0.0), v(0.98, 0.34, 0.88), 0.03),
        (v(-0.98, 0.10, 0.0), v(0.98, 0.84, 0.24), 0.07),
        (v(-1.12, 0.10, 0.0), v(-0.94, 0.62, 0.90), 0.05),
        (v(0.94, 0.10, 0.0), v(1.12, 0.62, 0.90), 0.05),
    ] {
        sofa.add(Surf::block(base + a, base + b, cut));
    }
    for k in 0..3 {
        let x = -0.93 + 0.62 * f64::from(k);
        let pad = Surf::grid(28, 28, false, |a, b| {
            let (p, q) = (2.0 * a - 1.0, 1.0 - 2.0 * b);
            let puff = ((1.0 - p.powi(6)) * (1.0 - q.powi(6))).max(0.0).powf(0.35);
            v(x + 0.31 + 0.305 * p, 0.33 + 0.15 * puff, 0.54 + 0.33 * q)
        });
        sofa.add(moved(pad, base));
        let back = Surf::grid(28, 28, false, |a, b| {
            let (p, q) = (2.0 * a - 1.0, 2.0 * b - 1.0);
            let puff = ((1.0 - p.powi(6)) * (1.0 - q.powi(6))).max(0.0).powf(0.35);
            v(x + 0.31 + 0.305 * p, 0.66 + 0.22 * q, 0.22 + 0.15 * puff)
        });
        sofa.add(moved(back, base));
    }
    primitives.push(sofa.with(cloth([0.16, 0.22, 0.25], 945)?)?);
    // Low table, rug, shelf with books, curtain, picture.
    let mut table = Surf::block(v(-0.95, 0.36, -1.35), v(0.05, 0.395, -0.80), 0.006);
    for (x, z) in [(-0.90, -1.30), (0.0, -1.30), (-0.90, -0.85), (0.0, -0.85)] {
        table.add(Surf::block(
            v(x - 0.025, 0.0, z - 0.025),
            v(x + 0.025, 0.36, z + 0.025),
            0.004,
        ));
    }
    let mut shelf = Surf::default();
    let (sx, sz) = (1.08, -deep + 0.02);
    for y in [0.0, 0.42, 0.84, 1.26, 1.66] {
        shelf.add(Surf::block(
            v(sx, y, sz),
            v(sx + 0.74, y + 0.026, sz + 0.27),
            0.003,
        ));
    }
    for x in [sx - 0.026, sx + 0.74] {
        shelf.add(Surf::block(
            v(x, 0.0, sz),
            v(x + 0.026, 1.69, sz + 0.27),
            0.003,
        ));
    }
    table.add(shelf);
    primitives.push(table.with(if all > 0.5 {
        matte([0.03, 0.026, 0.023])
    } else {
        stuff::walnut(0.4, 946)?
    })?);
    let mut books: [Surf; 4] = std::array::from_fn(|_| Surf::default());
    for (row, y) in [0.026, 0.446, 0.866, 1.286].into_iter().enumerate() {
        let mut x = sx + 0.02;
        let mut i = 0;
        while x < sx + 0.62 {
            let u = |k| rng.uniform_f64(i + 60 * row as u32, 3, k);
            let w = 0.016 + 0.03 * u(0);
            let h = 0.20 + 0.13 * u(1);
            if u(3) > 0.12 {
                books[(u(2) * 4.0) as usize % 4].add(Surf::block(
                    v(x, y, sz + 0.03),
                    v(x + w, y + h, sz + 0.17 + 0.05 * u(4)),
                    0.002,
                ));
            }
            x += w + 0.002;
            i += 1;
        }
    }
    for (b, col) in books.into_iter().zip([
        [0.32, 0.06, 0.05],
        [0.07, 0.14, 0.26],
        [0.48, 0.42, 0.30],
        [0.08, 0.17, 0.10],
    ]) {
        if !b.t.is_empty() {
            primitives.push(b.with(matte(mix(col, [0.02; 3], 0.9 * all)))?);
        }
    }
    let rug = Surf::heights((1.15, 0.62), (60, 40), |x, z| {
        0.010 + 0.002 * c.sum(v(x * 5.0, 0.0, z * 5.0), 2, 1.0)
    });
    primitives.push(moved(rug, v(-0.40, 0.0, -1.05)).round(cloth([0.36, 0.10, 0.07], 947)?)?);
    // Curtain at the left wall, until it has burnt.
    if after < 2.0 {
        let mut s = curtain(
            &Hanging {
                top: (-1.25, -0.35),
                hem: (-1.28, -0.32),
                y: (2.15, 0.25),
                fullness: 1.9,
                pleat: 0.12,
                z: 0.07,
            },
            seed + 5,
        );
        s.map(|p| v(-hw + 0.05 + p.z, p.y, p.x * 1.0 - 0.55));
        primitives.push(s.round(cloth([0.42, 0.36, 0.24], 948)?)?);
    }
    let frame = Surf::block(v(-1.05, 1.22, -deep), v(-0.35, 1.72, -deep + 0.025), 0.004);
    primitives.push(frame.with(stuff::glaze(
        mix([0.35, 0.30, 0.22], [0.03; 3], char),
        0.3,
        949,
    )?)?);
    // The fire on the sofa, its flames along the ceiling, and flames everywhere after flashover.
    let hot = cx.get("temperature");
    let ppm = cx.get("soot");
    let seat = v(0.10, 0.46, -deep + 0.58);
    let across = (layer.power / 1.0e6 * 4.0 / PI).sqrt().clamp(0.16, 1.5);
    let tall = flame_height(layer.power.max(3e4), across).max(0.25);
    let fire = Blaze {
        r: 0.5 * across,
        tall,
        time: t,
        seed,
    };
    let roof = high - 0.42;
    let mut volumes = vec![burning(
        cx,
        (v(-hw + 0.01, 0.0, -deep + 0.01), v(hw - 0.01, 3.7, 1.1)),
        230,
        |p| {
            if p.z > 0.0 && (p.x.abs() > edge || p.y > 3.6)
                || (p.z <= 0.0 && p.y > high - 0.005)
                || (p.z > -0.02 && p.z < thick && p.y > open[1] - 0.01)
            {
                return (0.0, 300.0);
            }
            let q = p - seat;
            let y = q.y + 0.10;
            let mut rich = if q.y > -0.10 && p.y < roof + 0.2 {
                fire.richness(v(q.x, y, q.z), |q| q.x.hypot(1.15 * q.z) / fire.r)
            } else {
                -1.0
            };
            let mut h = y / tall;
            // What does not burn below the ceiling burns along it.
            let left = tall - (high - seat.y);
            if left > 0.0 && p.y > roof - 0.25 && p.z < 0.0 {
                let far = q.x.hypot(q.z);
                let w = v(
                    1.6 * p.x - 1.2 * t * q.x / far.max(0.2),
                    2.4 * p.y,
                    1.6 * p.z - 1.2 * t * q.z / far.max(0.2),
                );
                let n = c.sum(w + o, 5, 1.0);
                let sheet_ = 0.9 - ((high - 0.02 - p.y) / 0.34).powi(2) - far / (1.6 * left + 0.3)
                    + 0.95 * n;
                if sheet_ > rich {
                    rich = sheet_;
                    h = 0.7;
                }
            }
            if all > 0.0 {
                // Everything gives off gas; it burns where air reaches it, below the smoke and at the opening.
                let w = v(1.5 * p.x, 0.85 * p.y - 2.6 * t, 1.5 * p.z + 0.8 * t);
                let n = c.sum(w + o * 1.3, 5, 1.1);
                let low = smooth(0.0, 0.3, p.y);
                let r = (-0.18 + 0.32 * all + 0.10 * low + 1.25 * n) * all
                    - 1.3 * smooth(0.0, 0.8, p.z - 0.25 * (p.y - 1.0))
                    - 0.9 * smooth(1.0, 0.2, p.y) * smooth(-0.4, 0.2, p.z)
                    - 1.5 * smooth(1.9, 3.6, p.y) * smooth(-0.1, 0.1, p.z);
                if r > rich {
                    rich = r;
                    h = 0.5;
                }
            }
            sheet(rich, h, ppm, hot)
        },
    )?];
    let dense = layer.soot.min(1.2);
    volumes.push(smoke(
        Smoke::Black,
        (
            v(-hw + 0.005, 0.3, -deep + 0.005),
            v(hw - 0.005, high - 0.002, 1.6),
        ),
        120,
        |p| {
            // The smoke rolls out under the lintel and rises outside.
            let n = c.sum(
                v(1.7 * p.x, 2.6 * p.y - 0.15 * t, 1.7 * p.z - 0.55 * t) + o,
                4,
                1.0,
            );
            if p.z > -0.02 {
                let gap = (open[1] - layer.edge).max(0.0);
                if gap <= 0.0 || p.x.abs() > edge {
                    return 0.0;
                }
                let lift = 0.9 * p.z;
                let y = p.y - lift;
                let inside = smooth(layer.edge - 0.05, layer.edge + 0.15, y + 0.12 * n);
                if p.z < thick && p.y > open[1] {
                    return 0.0;
                }
                let top = smooth(
                    open[1] + 0.10 * p.z,
                    open[1] - 0.10 + 0.05 * p.z,
                    y - 0.15 * n,
                );
                return dense * inside * top * (0.8 + 1.1 * n).max(0.0) * smooth(1.55, 0.7, p.z);
            }
            let line = layer.edge + 0.07 * n;
            dense * smooth(line - 0.05, line + 0.12, p.y) * (1.0 + 0.45 * n)
        },
    )?);
    // Light of the evening and of a lamp in front of the building.
    primitives.push(dusk(cx.get("sky"), 3.0, 4000.0)?);
    primitives.push(panel(
        v(2.6, 3.4, 5.5),
        v(0.0, 0.8, -1.0),
        0.35,
        lamp(cx, cx.get("lamp"), 4600.0)?,
    )?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

fn moved(mut s: Surf, by: V) -> Surf {
    s.map(|p| p + by);
    s
}

pub(super) const ROOM_FIRE: Phenomenon = Phenomenon {
    id: "room_fire",
    label: "部屋の火災とフラッシュオーバー",
    group: Group::Fire,
    terms: &["PH-12-021", "PH-12-034", "PH-12-009"],
    about: "時間の 2 乗で大きくなるソファの火が、天井の下に黒い煙の層をためる。煙の量、温度、下の縁の高さは、上下二つの層に分けた熱と質量の収支で解く。層が 600 °C を超えると部屋の物が一斉に燃える（フラッシュオーバー）。炎と煙の細かい形は乱数、壁の汚れ方は決まった式",
    inputs: &[
        input("growth", "火の育つ速さ", "W/s²", 190.0, 3.0, 400.0),
        input("yield", "すすになる割合", "kg/kg", 0.012, 0.0, 0.2),
        input("temperature", "炎の温度", "K", 1480.0, 1200.0, 1800.0),
        input("soot", "炎の中のすす", "ppm", 1.1, 0.0, 10.0),
        input("sky", "空の明るさ", "cd/m²", 25.0, 0.0, 4000.0),
        input("lamp", "外の明かりの輝度", "cd/m²", 22000.0, 0.0, 200000.0),
        SEED,
    ],
    duration: Some(170.0),
    view: View::new([0.45, 1.35, 4.1], [-0.05, 1.12, -0.6], 42.0, Light::Void),
    build: room_fire,
};

/// Speed of the cool air that flows into a hot room along the floor when the door is opened, m/s:
/// `0.44 √(β g h)` with `β` the difference of density (Fleischmann & McGrattan 1999, unverified).
///
/// Terms: PH-12-022
pub(super) fn inflow(kelvin: f64, high: f64) -> f64 {
    0.44 * ((kelvin - T0) / kelvin * G * high).sqrt()
}

/// Lumps like a cauliflower: rounded outwards, with sharp creases between them.
pub(super) fn lumps(p: V, octaves: u32) -> f64 {
    let c = chaos();
    let (mut q, mut a, mut sum, mut all) = (p, 1.0, 0.0, 0.0);
    for _ in 0..octaves {
        sum += a * c.at(q).abs();
        all += a;
        a *= 0.52;
        q = v(2.07 * q.x + 5.1, 2.07 * q.y + 13.7, 2.07 * q.z + 2.9);
    }
    2.6 * sum / all - 0.55
}

/// Soot share and temperature inside a cloud of burning gas; `level` is 0 at its face and grows inwards, and
/// `patch` is noise that says where it still burns at the face.
pub(super) fn cloud_of_fire(level: f64, patch: f64, ppm: f64, hot: f64) -> (f64, f64) {
    if level <= 0.0 {
        return (0.0, 300.0);
    }
    let share = ppm * 1e-6 * smooth(0.0, 0.12, level);
    let burning = smooth(-0.55, 0.65, patch + 0.9 * level);
    (share, 880.0 + (hot - 880.0) * burning)
}

fn backdraft(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let t = cx.time;
    let door = [0.95, 2.05];
    let deep = 4.0;
    let kelvin = cx.get("room") + 273.15;
    let speed = inflow(kelvin, door[1]);
    // Fresh air runs to the back of the room, mixes with the hot gas and lights at the embers; the flame then
    // runs back to the door through the mixture (speed of a wrinkled flame, unverified).
    let lit = deep / speed;
    let burst = lit + deep / cx.get("flame");
    let since = t - burst;
    let mut primitives: Vec<Primitive> = Vec::new();
    // House front of bricks with a door and a window.
    let (left, right, high) = (-4.6, 4.2, 3.1);
    let hd = 0.5 * door[0];
    let window = [(-2.75, -1.45), (0.95, 2.05)];
    let mut wall = Surf::default();
    let w = 0.24;
    let mut slab =
        |x0: f64, x1: f64, y0: f64, y1: f64| wall.add(Surf::cuboid(v(x0, y0, -w), v(x1, y1, 0.0)));
    slab(hd, right, 0.0, high);
    slab(-hd, hd, door[1], high);
    slab(window[0].1, -hd, 0.0, high);
    slab(left, window[0].0, 0.0, high);
    slab(window[0].0, window[0].1, 0.0, window[1].0);
    slab(window[0].0, window[0].1, window[1].1, high);
    primitives.push(wall.with(stuff::bricks(951)?)?);
    let mut trim = Surf::default();
    let f = 0.07;
    for (a, b) in [
        (v(-hd - f, 0.0, -0.05), v(-hd, door[1] + f, 0.03)),
        (v(hd, 0.0, -0.05), v(hd + f, door[1] + f, 0.03)),
        (v(-hd, door[1], -0.05), v(hd, door[1] + f, 0.03)),
        (
            v(window[0].0 - 0.05, 0.89, -0.08),
            v(window[0].1 + 0.05, 0.95, 0.09),
        ),
        (
            v(window[0].0, 0.95, -0.12),
            v(window[0].0 + 0.06, 2.05, -0.05),
        ),
        (
            v(window[0].1 - 0.06, 0.95, -0.12),
            v(window[0].1, 2.05, -0.05),
        ),
        (v(window[0].0, 1.99, -0.12), v(window[0].1, 2.05, -0.05)),
        (v(window[0].0, 0.95, -0.12), v(window[0].1, 1.01, -0.05)),
        (v(-2.13, 1.01, -0.11), v(-2.07, 1.99, -0.06)),
        (
            v(left - 0.25, high, -0.4),
            v(right + 0.25, high + 0.12, 0.42),
        ),
    ] {
        trim.add(Surf::block(a, b, 0.006));
    }
    primitives.push(trim.with(stuff::glaze([0.58, 0.57, 0.53], 0.3, 952)?)?);
    // Panes dark with soot; the gutter; the open door.
    primitives.push(
        Surf::cuboid(v(window[0].0, 0.95, -0.095), v(window[0].1, 2.05, -0.09))
            .with(stuff::glaze([0.018, 0.016, 0.015], 0.03, 953)?)?,
    );
    let gutter = Surf::tube(
        &[
            v(left - 0.3, high + 0.07, 0.48),
            v(right + 0.3, high + 0.09, 0.48),
        ],
        16,
        |_| 0.055,
    );
    primitives.push(gutter.round(metal("Al", 0.4)?)?);
    let swing = 1.95 * smooth(-0.05, 0.6, t);
    let (sn, co) = swing.sin_cos();
    let hinge = v(hd, 0.0, 0.0);
    let mut leaf = Surf::block(
        v(-door[0], 0.012, -0.045),
        v(0.0, door[1] - 0.008, 0.0),
        0.004,
    );
    for (y0, y1) in [(0.18, 0.92), (1.08, 1.88)] {
        leaf.add(Surf::block(
            v(-door[0] + 0.13, y0, -0.052),
            v(-0.13, y1, 0.007),
            0.012,
        ));
    }
    leaf.map(|p| hinge + v(p.x * co - p.z * sn, p.y, p.x * sn + p.z * co));
    primitives.push(leaf.with(stuff::glaze([0.055, 0.11, 0.085], 0.25, 954)?)?);
    // Roof.
    let mut roof = Surf::default();
    for j in 0..14 {
        let q = f64::from(j);
        let (y, z) = (high + 0.12 + 0.13 * q, 0.42 - 0.26 * q);
        roof.add(Surf::block(
            v(left - 0.25, y, z - 0.33),
            v(right + 0.25, y + 0.028, z),
            0.006,
        ));
        roof.add(Surf::cuboid(
            v(left - 0.25, y - 0.12, z - 0.33),
            v(right + 0.25, y + 0.01, z - 0.12),
        ));
    }
    primitives.push(roof.with(stuff::stone("rock_basalt_fresh", 955)?)?);
    // Dark room behind the door.
    let mut shell = Surf::default();
    for (a, b) in [
        (v(left, 0.0, -deep - 0.2), v(right, high, -deep)),
        (v(left, 0.0, -deep), v(-2.9, high, -w)),
        (v(1.6, 0.0, -deep), v(right, high, -w)),
        (v(-2.9, 2.5, -deep), v(1.6, high, -w)),
        (v(-2.9, -0.1, -deep), v(1.6, 0.0, 0.0)),
    ] {
        shell.add(Surf::cuboid(a, b));
    }
    primitives.push(shell.with(stuff::plaster([0.05, 0.045, 0.04], 956)?)?);
    // Yard with a paved path and grass at its sides.
    let yard = Surf::heights((30.0, 30.0), (300, 300), |x, z| {
        0.02 * c.sum(v(x * 0.3, 0.0, z * 0.3), 3, 1.0) - 0.05
    });
    primitives.push(moved(yard, v(0.0, 0.0, 6.0)).round(stuff::turf(957)?)?);
    let rng = Rng::new(3, 0xBACD);
    let mut slabs = Surf::default();
    for i in 0..5 {
        for j in 0..18 {
            let u = |k| rng.uniform_f64(i, j, k);
            let (x, z) = (-1.5 + 0.6 * f64::from(i), 0.02 + 0.6 * f64::from(j));
            let y = 0.012 * (u(0) - 0.5);
            slabs.add(Surf::block(
                v(x + 0.006, -0.08, z + 0.006),
                v(x + 0.594, y, z + 0.594),
                0.006,
            ));
        }
    }
    primitives.push(slabs.with(stuff::concrete(958)?)?);
    primitives.push(dusk(cx.get("sky"), 5.0, 4000.0)?);
    let mut volumes = Vec::new();
    // Smoke that puffs out at the top of the door while the air goes in below, and is thrown ahead later.
    let outflow = speed;
    let reach = 3.4;
    let push = if since > 0.0 {
        2.6 * (1.0 - (-since / 0.25).exp())
    } else {
        0.0
    };
    let opened = smooth(0.05, 0.6, t);
    volumes.push(smoke(
        Smoke::Black,
        (v(-3.0, 0.7, -0.24), v(3.0, 6.0, 5.6)),
        130,
        |p| {
            if p.z < 0.0 && (p.x.abs() > hd || p.y > door[1]) {
                return 0.0;
            }
            // Out of the door, then up along the wall.
            let z = p.z.max(0.0);
            let far = z / (0.55 + push);
            let rise_ = door[1] - 0.45 + 1.5 * far.min(1.6).powf(1.3);
            let thick = 0.42 + 0.35 * far;
            let side = hd * (0.95 + 0.55 * far);
            let n = lumps(
                v(1.5 * p.x, 1.5 * p.y - 0.8 * t, 1.5 * p.z - outflow * t) + o,
                4,
            );
            let up = (p.y - rise_) / (thick + (p.y - rise_).max(0.0) * 0.75);
            let lvl = 1.0 - (p.x / side).powi(2) - up * up - (far / 1.7).powi(4) + 0.95 * n;
            // Older smoke has climbed the wall.
            let climb = {
                let y = p.y - door[1];
                let w = 0.5 + 0.30 * y.max(0.0);
                1.0 - (p.x / w).powi(2)
                    - ((p.z - 0.45 - 0.18 * y) / (0.35 + 0.18 * y.max(0.0))).powi(2)
                    - (y / (1.2 + 1.1 * t)).max(0.0).powi(4)
                    + 0.9 * n
            } * f64::from(u8::from(p.y > door[1] - 0.3));
            1.1 * opened * smooth(0.0, 0.35, lvl.max(climb)) * f64::from(u8::from(z <= reach))
        },
    )?);
    if t > lit {
        // Glow of the flame that runs through the room towards the door.
        let run = (cx.get("flame") * (t - lit)).min(deep);
        let hot = cx.get("temperature");
        let ppm = cx.get("soot");
        volumes.push(burning(
            cx,
            (v(-2.4, 0.02, -deep + 0.05), v(1.5, 2.45, -0.02)),
            110,
            |p| {
                if p.z > -w && (p.x.abs() > hd || p.y > door[1]) {
                    return (0.0, 300.0);
                }
                let n = lumps(p * 1.5 + v(0.0, 0.0, -3.0 * t) + o, 4);
                let lvl = run - (p.z + deep + 0.3) + 0.8 * n;
                let (s, k) = cloud_of_fire(
                    lvl,
                    c.sum(p * 2.6 + v(0.0, 0.0, -4.0 * t), 3, 1.0),
                    ppm,
                    hot,
                );
                (0.6 * s, k)
            },
        )?);
        if since > 0.0 {
            // Unburnt gas is pushed out and burns in the open: a ball on a neck of flame that slows down and
            // rises.
            let far = 4.4 * (1.0 - (-since / 0.42).exp());
            let size = 0.55 + 1.55 * (1.0 - (-since / 0.38).exp());
            let mid = v(
                0.05,
                1.25 + 0.9 * since * since.min(1.0) + 0.35 * size,
                far.max(0.2),
            );
            let age = smooth(2.2, 0.8, since);
            volumes.push(burning(
                cx,
                (v(-3.0, 0.0, 0.0), v(3.0, 6.0, 6.8)),
                210,
                |p| {
                    let q = p - mid;
                    let drift = v(0.0, -1.6 * since, -2.4 * since);
                    let n = lumps((p + drift) * (1.75 / size.sqrt()) + o, 5);
                    let ball = 1.0 - v(q.x, 1.05 * q.y, 0.9 * q.z).norm() / size;
                    let s = (p.z / mid.z).clamp(0.0, 1.0);
                    let line = 1.10 + (mid.y - 1.10) * s * s;
                    let r = 0.50 + (0.75 * size - 0.50) * s;
                    let neck = if p.z <= mid.z {
                        1.0 - (p.x / (r * 0.95)).hypot((p.y - line) / (r * 1.65))
                    } else {
                        -1.0
                    };
                    let lvl = ball.max(neck) + 0.55 * n;
                    let patch = c.sum((p + drift) * (2.8 / size.sqrt()) + o * 1.5, 4, 1.0);
                    let (share, k) = cloud_of_fire(lvl, patch - 0.8 * (1.0 - age), ppm, hot);
                    (share, k)
                },
            )?);
        }
    }
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const BACKDRAFT: Phenomenon = Phenomenon {
    id: "backdraft",
    label: "戸を開けた部屋から噴き出す炎（バックドラフト）",
    group: Group::Fire,
    terms: &["PH-12-022"],
    about: "酸素の足りない火災の部屋の戸を開けると、冷たい空気が床に沿って流れ込み（速さは温度差と戸の高さから求める）、奥で混ざって火がつき、押し出されたガスが戸の外で火の玉になる。着火と噴き出しの時刻は計算、火の玉の広がり方と凹凸は決まった式と乱数。見た目だけを扱う",
    inputs: &[
        input("room", "部屋の温度", "°C", 400.0, 100.0, 900.0),
        input("flame", "部屋の中の炎の速さ", "m/s", 6.0, 1.0, 30.0),
        input("temperature", "炎の温度", "K", 1620.0, 1200.0, 1900.0),
        input("soot", "炎の中のすす", "ppm", 0.9, 0.0, 10.0),
        input("sky", "夕空の明るさ", "cd/m²", 420.0, 0.0, 4000.0),
        SEED,
    ],
    duration: Some(8.0),
    view: View::new([-4.6, 1.75, 11.0], [-0.15, 1.95, 0.8], 38.0, Light::Void),
    build: backdraft,
};
