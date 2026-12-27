//! Fires outdoors: a fire that creeps through the litter of a wood, and a whirl of fire.

use std::f64::consts::PI;

use echo_chem::flame_phenomena::free_vortex_speed;
use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_light::geometry::Ray;
use echo_light::integrator::{Material, Primitive};
use rayon::prelude::*;

use super::flames::{
    Blaze, DIM, Smoke, age, burning, chaos, climb, dusk, embers, flat_heat, sheet, shift, smoke,
    smooth, text, thin_out,
};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::stuff::{Kit, fractal, grain};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb};

/// Heights of the ground of a place, read from its first primitive on a square grid.
struct Lie {
    lo: [f64; 2],
    step: f64,
    n: [usize; 2],
    y: Vec<f64>,
}

impl Lie {
    fn new(ground: &Primitive, lo: [f64; 2], hi: [f64; 2], step: f64) -> Self {
        let n: [usize; 2] = std::array::from_fn(|k| ((hi[k] - lo[k]) / step).ceil() as usize + 2);
        let y = (0..n[0] * n[1])
            .into_par_iter()
            .map(|i| {
                let (x, z) = (
                    lo[0] + (i % n[0]) as f64 * step,
                    lo[1] + (i / n[0]) as f64 * step,
                );
                let ray = Ray::new(v(x, 50.0, z), v(0.0, -1.0, 0.0));
                ground.intersect(&ray).map_or(0.0, |h| 50.0 - h.t)
            })
            .collect();
        Self { lo, step, n, y }
    }

    fn at(&self, x: f64, z: f64) -> f64 {
        let q = |a: f64, k: usize| {
            let t = ((a - self.lo[k]) / self.step).clamp(0.0, (self.n[k] - 2) as f64);
            (t as usize, t - t.floor())
        };
        let ((i, a), (j, b)) = (q(x, 0), q(z, 1));
        let y = |i: usize, j: usize| self.y[i + j * self.n[0]];
        (y(i, j) * (1.0 - a) + y(i + 1, j) * a) * (1.0 - b)
            + (y(i, j + 1) * (1.0 - a) + y(i + 1, j + 1) * a) * b
    }
}

/// Ground after the fire: black char with pale ash in patches.
///
/// Terms: PH-12-024, PH-12-025
fn scorched(seed: u32) -> Result<Material, String> {
    Kit {
        tones: vec![
            rgb::reflectance([0.012, 0.011, 0.010]),
            rgb::reflectance([0.035, 0.031, 0.028]),
            rgb::reflectance([0.24, 0.23, 0.22]),
        ],
        tone: grain(
            0.30,
            (0.0, 1.0),
            vec![
                fractal([0.7; 3], 4, 0.45, seed),
                fractal([0.04; 3], 4, 0.55, seed + 1),
            ],
        ),
        index: 1.4,
        alpha: grain(0.6, (0.3, 0.9), vec![]),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.05; 3], 5, 0.012, seed + 2)],
        )),
        through: 0.0,
        lying: true,
    }
    .made()
}

/// Flames of a line fire: Byram (1959), `L = 0.0775 I^0.46` with the intensity in kW/m.
///
/// Terms: PH-12-023
pub(super) fn byram(intensity: f64) -> f64 {
    0.0775 * (intensity * 1e-3).powf(0.46)
}

/// Heat of wood litter, J/kg; typical, unverified.
pub(super) const LITTER_HEAT: f64 = 18.0e6;

/// Part of a mesh whose triangles have their first corner where `keep` holds.
fn cut(mut s: Surf, keep: impl Fn(V) -> bool) -> Surf {
    let t = std::mem::take(&mut s.t);
    s.t = t.into_iter().filter(|t| keep(s.v[t[0] as usize])).collect();
    s
}

fn wildfire(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let speed = cx.get("speed") / 60.0;
    let intensity = LITTER_HEAT * cx.get("litter") * speed;
    let tall = byram(intensity);
    // The litter at one place flames for about half a minute (unverified).
    let deep = (0.5 * 25.0 * speed).max(0.12);
    let woods = crate::find("woods").ok_or("woods")?;
    let mut parts = woods.build(cx.params, &[("gap".into(), 4.2)], 0.0)?;
    let c = chaos();
    let o = shift(seed);
    // The front runs towards the camera, ahead where the litter is dry.
    let front = move |x: f64| {
        -3.2 + speed * cx.time
            + 0.08 * x
            + 1.5 * c.at(v(0.22 * x, 0.3, 0.0) + o)
            + 0.35 * c.at(v(1.1 * x, 0.7, 0.0) + o)
    };
    let lie = Lie::new(&parts.primitives[0], [-13.0, -17.0], [13.0, 3.0], 0.25);
    let rng = Rng::new(seed, 0xF12E);
    // Litter and grass are gone behind the front; the ground and the trees stay.
    let trees: Vec<Primitive> = parts.primitives.drain(..3).collect();
    let floor = thin_out(parts.primitives, |p| {
        p.x.abs() > 12.8 || p.z < -16.8 || p.z > front(p.x) - 0.3 * deep
    });
    let mut primitives = trees;
    primitives.extend(floor);
    let burnt = |p: V| front(p.x) - p.z + 0.25 * c.sum(v(p.x, 0.0, p.z) * 3.0, 3, 1.0);
    let mut black = Surf::heights((12.8, 10.0), (560, 420), |_, _| 0.0);
    black.map(|p| {
        let z = p.z - 7.0;
        v(p.x, lie.at(p.x, z) + 0.012, z)
    });
    let black = cut(black, |p| burnt(p) > 0.0);
    // Embers glow on behind the flames and go out in the next minutes.
    let ground = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let since = burnt(p) / speed;
        if since < 0.0 {
            return 300.0;
        }
        let lump = c.sum(p * 5.0 + o, 4, 1.0) + 0.45 * c.at(p * 0.8);
        300.0 + 1050.0 * smooth(0.02, 0.62, lump - since / 420.0)
    };
    let heat = flat_heat(cx, [-12.8, -17.0], [12.8, 3.0], 0.035, ground)?;
    let cool = cut(black.clone(), |p| ground(p.x, p.z) <= DIM);
    let warm = cut(black, |p| ground(p.x, p.z) > DIM);
    primitives.push(cool.round(scorched(820)?)?);
    if !warm.t.is_empty() {
        primitives.push(warm.round(scorched(820)?.with_thermal(heat))?);
    }
    let line = Blaze {
        r: deep,
        tall,
        time: cx.time,
        seed,
    };
    let hot = cx.get("temperature");
    let flames = burning(
        cx,
        (v(-9.0, -0.35, -6.3), v(9.0, 1.9 * tall + 0.4, 0.3)),
        460,
        |p| {
            let y = p.y - lie.at(p.x, p.z);
            // Fuel lies in heaps: the flames are higher here and lower there.
            let much = 0.75 + 0.75 * c.at(v(0.75 * p.x, 5.5, 0.4 * p.z) + o);
            if much < 0.12 {
                return (0.0, 300.0);
            }
            let q = v(p.x, y / much, p.z);
            let rich = line.richness(q, |q| (q.z - front(q.x) + 0.5 * deep).abs() / deep);
            sheet(rich, q.y / tall, cx.get("soot"), hot)
        },
    )?;
    // Smoke between the trunks.
    let veil = smoke(
        Smoke::Pale,
        (v(-13.0, -0.4, -20.0), v(13.0, 9.0, 2.0)),
        110,
        |p| {
            let back = smooth(2.0, -5.0, p.z - front(p.x));
            let puff = c.sum(
                v(0.35 * p.x, 0.30 * p.y - 0.25 * cx.time, 0.35 * p.z) + o,
                4,
                1.0,
            );
            cx.get("smoke") * back * (0.35 + 1.5 * puff).max(0.0) * (-(p.y - 2.0).abs() / 5.0).exp()
        },
    )?;
    let sparks = (0..150u32).map(|i| {
        let u = |k| rng.uniform_f64(i, 1, k);
        let x = 14.0 * (u(0) - 0.5);
        let y = 0.3 + 4.0 * u(2) * u(3);
        let at = v(x, y, front(x) - 0.3 + 1.2 * (u(5) - 0.5));
        // A fiftieth of a second.
        let way = v(0.6 * (u(6) - 0.5), 0.4 + 1.6 * u(7), 0.6 * (u(8) - 0.5)) * 0.02;
        (at, way, 0.0008 + 0.0012 * u(9), 1050.0 + 350.0 * u(10))
    });
    primitives.extend(embers(cx, sparks)?);
    primitives.push(dusk(cx.get("sky"), 5.0, 2900.0)?);
    Ok(Parts {
        primitives,
        volumes: vec![flames, veil],
        ..Parts::default()
    })
}

pub(super) const WILDFIRE: Phenomenon = Phenomenon {
    id: "wildfire",
    label: "林の下草を燃え広がる火",
    group: Group::Fire,
    terms: &["PH-12-023", "PH-12-006", "PH-12-025"],
    about: "落ち葉の量と広がる速さから火の強さを求め、Byram の式で炎の高さを決める。通った跡は落ち葉が消えて炭と灰になり、おき火が数分かけて消える。火の線の曲がり、炎の一つ一つの形、煙の濃淡は乱数",
    inputs: &[
        input("speed", "広がる速さ", "m/分", 1.6, 0.2, 10.0),
        input("litter", "落ち葉の量", "kg/m²", 0.6, 0.1, 3.0),
        input("temperature", "炎の温度", "K", 1500.0, 1200.0, 1800.0),
        input("soot", "すすの量", "ppm", 1.6, 0.0, 10.0),
        input("smoke", "煙の濃さ", "g/m³", 0.03, 0.0, 0.5),
        input("sky", "夕空の明るさ", "cd/m²", 1200.0, 0.0, 4000.0),
        input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(20.0),
    view: View::new([0.6, 1.9, 5.6], [0.0, 1.35, -3.0], 58.0, Light::Void),
    build: wildfire,
};

fn fire_whirl(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (core, tall) = (cx.get("core"), cx.get("height"));
    let turning = 2.0 * PI * core * cx.get("speed");
    let wind = |r: f64| {
        free_vortex_speed(turning, Length::new(r.max(core)))
            .map(|u| u.value() * (r / core).min(1.0))
    };
    // Inside the core the gas turns like a solid body.
    let omega = wind(core).map_err(text)? / core;
    let (c, o) = (chaos(), shift(seed));
    let t = cx.time;
    let axis = move |y: f64| {
        let q = (y / tall).max(0.0);
        v(
            c.at(v(1.1 * q, 0.2, 0.35 * t) + o) * 0.16 * q.sqrt(),
            0.0,
            c.at(v(1.1 * q, 9.2, 0.35 * t) + o) * 0.16 * q.sqrt(),
        ) * tall
    };
    let meadow = crate::find("meadow").ok_or("meadow")?;
    let parts = meadow.build(cx.params, &[("height".into(), 14.0)], 0.0)?;
    let burnt = |x: f64, z: f64| {
        5.2 * core + 2.2 * core * c.sum(v(0.5 * x, 0.1, 0.5 * z) + o, 3, 1.0) - x.hypot(z)
    };
    let wide = 9.0 * core;
    let lie = Lie::new(
        &parts.primitives[0],
        [-wide - 1.0; 2],
        [wide + 1.0; 2],
        0.25,
    );
    let mut primitives = thin_out(parts.primitives, |p| burnt(p.x, p.z) < 0.05);
    let black = Surf::heights((wide, wide), (420, 420), |x, z| lie.at(x, z) + 0.012);
    primitives.push(cut(black, |p| burnt(p.x, p.z) > 0.0).round(scorched(830)?)?);
    let hot = cx.get("temperature");
    // Flames wound around the axis. The gas at a height went round for as long as it took to climb there.
    let half = 3.0 * core + 0.12 * tall;
    let column = burning(
        cx,
        (v(-half, 0.0, -half), v(half, 1.35 * tall, half)),
        400,
        |p| {
            let q = p - axis(p.y);
            let (s, co) = (omega * (age(p.y) - t)).sin_cos();
            // Wide at the foot where the air rushes in, then slim.
            let h = p.y / tall;
            let grown = 0.62 + 1.3 * (-p.y / (0.8 * core)).exp() + 0.35 * h;
            let w = v(q.x * co - q.z * s, 0.0, q.x * s + q.z * co) * (1.0 / (0.55 * core));
            // Two or three ropes of flame, folded finely by the shear.
            let n = c.sum(v(w.x, 2.0 * p.y / climb(p.y).max(1.0), w.z) + o, 5, 1.2);
            let r = q.x.hypot(q.z) / (core * grown);
            let rich = (1.0 - h) * 0.95 - r * r + (0.65 + 0.35 * h) * 1.35 * n;
            sheet(rich, h.max(0.12), cx.get("soot"), hot)
        },
    )?;
    // Low flames of the grass, drawn in towards the middle.
    let low = 0.55 * core;
    let ring = Blaze {
        r: 0.5 * core,
        tall: 1.3 * low,
        time: t,
        seed: seed + 7,
    };
    let reach = 8.0 * core;
    let skirt = burning(
        cx,
        (v(-reach, -0.1, -reach), v(reach, 2.6 * low, reach)),
        330,
        |p| {
            let y = p.y - lie.at(p.x, p.z);
            let r = p.x.hypot(p.z).max(1e-3);
            // The flames lean inwards and along the turning wind.
            let (ux, uz) = (p.x / r, p.z / r);
            let q = v(p.x + y * (ux - uz), y, p.z + y * (uz + ux));
            let edge = burnt(q.x, q.z);
            let much = 0.8 + 0.9 * c.at(v(0.9 * q.x, 3.3, 0.9 * q.z) + o);
            if much < 0.1 {
                return (0.0, 300.0);
            }
            let rich = ring.richness(v(q.x, y / much, q.z), |_| {
                (edge - 0.3 * core).abs() / (0.45 * core)
            });
            sheet(rich, y / low, cx.get("soot"), hot)
        },
    )?;
    let cloud = smoke(
        Smoke::Black,
        (
            v(-0.4 * tall, 0.55 * tall, -0.4 * tall),
            v(0.4 * tall, 2.6 * tall, 0.4 * tall),
        ),
        150,
        |p| {
            let q = p - axis(p.y);
            let h = p.y / tall;
            let r = q.x.hypot(q.z) / (core * (0.9 + 1.3 * (h - 0.5).max(0.0)));
            let (s, co) = (0.35 * omega * (age(p.y) - t)).sin_cos();
            let w = v(q.x * co - q.z * s, 0.0, q.x * s + q.z * co) * (0.8 / core);
            let n = c.sum(v(w.x, 0.3 * p.y / core - 1.5 * t, w.z) + o, 4, 1.1);
            0.06 * smooth(0.6, 1.0, h)
                * smooth(2.6, 1.7, h)
                * (1.0 - r * r * 0.5 + 1.3 * n).clamp(0.0, 1.0)
        },
    )?;
    let rng = Rng::new(seed, 0x3417);
    let sparks = (0..260u32).map(|i| {
        let u = |k| rng.uniform_f64(i, 1, k);
        let y = 1.3 * tall * u(0);
        let r = core * (0.6 + 2.6 * u(1) * u(1)) * (0.7 + y / tall);
        let a = 2.0 * PI * u(2) - omega * 0.4 * t;
        let at = axis(y) + v(r * a.cos(), y + 0.1, r * a.sin());
        let round = wind(r).unwrap_or(0.0);
        let way = v(a.sin() * round, 0.6 * climb(y), -a.cos() * round) * 0.012;
        (at, way, 0.002 + 0.003 * u(3), 1050.0 + 350.0 * u(4))
    });
    primitives.extend(embers(cx, sparks)?);
    primitives.push(dusk(cx.get("sky"), 6.0, 5500.0)?);
    Ok(Parts {
        primitives,
        volumes: vec![column, skirt, cloud],
        ..Parts::default()
    })
}

pub(super) const FIRE_WHIRL: Phenomenon = Phenomenon {
    id: "fire_whirl",
    label: "火災旋風",
    group: Group::Fire,
    terms: &["PH-12-020", "PH-12-006"],
    about: "渦の芯は剛体のように、外側は自由渦の速さで回る。火の中のガスは McCaffrey の式の速さで昇る間に回るので、炎が縄のようによじれる。炎の高さと芯の太さは入力。炎の細かい形、軸の揺れ、草の燃えた範囲は乱数",
    inputs: &[
        input("height", "炎の高さ", "m", 8.0, 1.0, 60.0),
        input("core", "芯の半径", "m", 0.5, 0.05, 8.0),
        input("speed", "芯の縁の風", "m/s", 9.0, 0.5, 60.0),
        input("temperature", "炎の温度", "K", 1550.0, 1200.0, 1900.0),
        input("soot", "すすの量", "ppm", 1.4, 0.0, 10.0),
        input("sky", "夕空の明るさ", "cd/m²", 130.0, 0.0, 4000.0),
        input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(3.0),
    view: View::new([0.0, 1.7, 17.5], [0.0, 4.6, 0.0], 40.0, Light::Void),
    build: fire_whirl,
};
