//! Grains that melt together, break, settle, cake and harden.
//!
//! Terms: PH-04-054, PH-04-027, PH-04-055, PH-13-028, PH-04-061, PH-04-067

use std::f64::consts::PI;

use echo_continuum::granular_flow::caking::capillary_force_spheres;
use echo_continuum::porous_drying::{HydrationKinetics, SinteringViscous};
use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Length, Quantity, Temperature, Time};
use echo_geo::slope::consolidation::Consolidation;
use echo_light::geometry::HerdCopy;

use super::kit::{SEED, canvas, coloured, face, iso, mix, put, smooth, text, workshop};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, stuff};

// ---------------------------------------------------------------- sintered beads

/// Neck ÷ radius of beads of the radius `a` (m) after `minutes`, as long as the law holds (0.3 at most).
pub(super) fn neck(cx: &Cx, a: f64, minutes: f64) -> Result<f64, String> {
    let law = SinteringViscous::new(
        0.3 * cx.si("continuum.sintering.surface_energy.scale")?,
        Length::new(a),
        10f64.powf(cx.get("viscosity")) * cx.si("continuum.sintering.viscosity.scale")?,
    )
    .map_err(text)?;
    Ok(law
        .neck_radius(Time::new(60.0 * minutes))
        .map_or(0.3, |x| x.value() / a))
}

/// Balls of the radius 1 that fell into a round mould of the radius `wide`, up to the height `high`: each rests on the
/// floor or on three others.
pub(super) fn packed(wide: f64, high: f64, rng: &Rng) -> Vec<V> {
    let mut balls = vec![v(0.2, 1.0, 0.1)];
    let mut free: Vec<(f64, V)> = Vec::new();
    let mut count = 0u32;
    let apart = |balls: &[V], p: V| balls.iter().all(|b| (*b - p).norm() > 2.0 - 1e-6);
    let inside = |p: V| p.x.hypot(p.z) <= wide - 1.0 && p.y <= high - 1.0 && p.y >= 1.0 - 1e-9;
    let mut last = 0;
    loop {
        // Places that the newest ball opens.
        let new = balls[last];
        let near: Vec<V> = balls[..last]
            .iter()
            .copied()
            .filter(|b| (*b - new).norm() < 4.0)
            .collect();
        let mut add = |p: V, free: &mut Vec<(f64, V)>| {
            if inside(p) && apart(&balls, p) {
                count += 1;
                free.push((p.y + 0.55 * rng.uniform_f64(count, 7, 0), p));
            }
        };
        if new.y < 1.0 + 1e-6 {
            for k in 0..6 {
                let a = PI / 3.0 * f64::from(k) + 6.0 * rng.uniform_f64(last as u32, 8, 0);
                add(new + v(a.cos(), 0.0, a.sin()) * 2.02, &mut free);
            }
        }
        for (i, a) in near.iter().enumerate() {
            for b in &near[i + 1..] {
                // Point at the distance 2 from three middles.
                let (e, f) = (*a - new, *b - new);
                let n = e.cross(f);
                let nn = n.dot(n);
                if nn < 1e-6 || (e - f).norm() > 4.0 {
                    continue;
                }
                let c = (n.cross(e) * f.dot(f) + f.cross(n) * e.dot(e)) * (0.5 / nn);
                let h = 4.0 - c.dot(c);
                if h <= 0.0 {
                    continue;
                }
                let up = n * ((h / nn).sqrt() * n.y.signum());
                add(new + c + up, &mut free);
            }
        }
        free.retain(|(_, p)| apart(&balls, *p));
        let Some(best) = (0..free.len()).min_by(|&i, &j| free[i].0.total_cmp(&free[j].0)) else {
            return balls;
        };
        balls.push(free.swap_remove(best).1);
        last = balls.len() - 1;
    }
}

fn sintered_beads(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0x0454);
    let a = 0.5e-3 * cx.get("bead");
    let q = neck(cx, a, cx.get("minutes"))?;
    // As the necks grow the middles come nearer: x²/4a from each side keeps the glass in the neck.
    let near = 1.0 - 0.25 * q * q;
    let balls: Vec<V> = packed(11.0, 7.5, &rng).iter().map(|p| *p * near).collect();
    // Balls by cells of the side 2.
    let n = 14i32;
    let slot = |x: f64| (x / 2.0).floor() as i32;
    let mut grid = vec![Vec::new(); (n * n * n) as usize];
    let at = |i: i32, j: i32, k: i32| {
        let ok = (0..n).contains(&i) && (0..n).contains(&j) && (0..n).contains(&k);
        ok.then_some((((i * n) + j) * n + k) as usize)
    };
    for (i, b) in balls.iter().enumerate() {
        if let Some(s) = at(slot(b.x) + n / 2, slot(b.y) + 1, slot(b.z) + n / 2) {
            grid[s].push(i);
        }
    }
    // Two spheres that overlap by x²/2a, joined with this rounding, meet in a neck of the radius x.
    let k = q * q;
    let solid = |p: V| {
        let c = [slot(p.x) + n / 2, slot(p.y) + 1, slot(p.z) + n / 2];
        let mut d = 0.6f64;
        for i in -1..=1 {
            for j in -1..=1 {
                for l in -1..=1 {
                    let Some(s) = at(c[0] + i, c[1] + j, c[2] + l) else {
                        continue;
                    };
                    for &b in &grid[s] {
                        let e = (p - balls[b]).norm() - 1.0;
                        let h = (k - (d - e).abs()).max(0.0);
                        d = d.min(e) - if k > 0.0 { 0.25 * h * h / k } else { 0.0 };
                    }
                }
            }
        }
        -d
    };
    let mut disc = iso(v(-11.2, 0.0, -11.2), v(11.2, 7.6, 11.2), 0.135, solid);
    // The disc leans on a few of the beads it was made of.
    let tilt = upright(v(-0.10, 0.88, 0.46), 0.3);
    disc.map(|p| tilt.mul_vec(p * a));
    let low = disc.v.iter().fold(f64::INFINITY, |m, p| m.min(p.y));
    disc.map(|p| p - v(0.0, low, 0.0));
    let ball = echo_light::geometry::icosphere(1.0, 4).map_err(text)?;
    let ball = shared(
        Surf {
            v: ball.vertices,
            t: ball.triangles,
        },
        true,
    )?;
    let mut loose: Vec<V> = Vec::new();
    for i in 0..1200u32 {
        let u = |c| rng.uniform_f64(i, 1, c);
        let (r, t) = (0.0068 * u(0).sqrt(), 2.0 * PI * u(1));
        let p = v(0.0125 + r * t.cos(), a, 0.0070 + 0.7 * r * t.sin());
        if loose.iter().all(|b| (*b - p).norm() > 2.0 * a) && loose.len() < 70 {
            loose.push(p);
        }
    }
    let copies = loose
        .iter()
        .map(|p| HerdCopy {
            mesh: 0,
            rotation: Mat3::identity(),
            scale: a,
            position: *p,
        })
        .collect();
    workshop(
        vec![
            disc.round(face(1.52, None))?,
            herd(vec![ball], copies, face(1.52, None)),
        ]
        .into(),
        stuff::glaze([0.055, 0.065, 0.080], 0.35, 891)?,
        0.35,
        4500.0,
    )
}

pub(super) const SINTERED: Phenomenon = Phenomenon {
    id: "sintered_beads",
    label: "焼き固めたガラスの粒",
    group: Group::Matter,
    terms: &["PH-04-054"],
    about: "ガラスの小さな玉を型に入れ、溶ける手前の温度に置いた円板（ろ過に使うフィルター）。表面を減らそうとする力でガラスがゆっくり流れ、触れた所に首ができて玉どうしがつながる。隙間は残る。右の玉は焼く前のもの。首の太さはフレンケルの式で、時間の平方根で太る（式が使える半径の 0.3 倍で止める）。玉の中心は首に入ったガラスの分だけ近づく。玉は、床か 3 個の玉の上に落ち着く場所を順に選んで詰めた。粘さは入力で、温度との関係は入れていない。表面張力 0.3 N/m は代表値（未照合）",
    inputs: &[
        input("minutes", "焼いた時間", "分", 25.0, 0.0, 600.0),
        input(
            "viscosity",
            "ガラスの粘度（10 の何乗）",
            "log Pa s",
            7.0,
            4.0,
            13.0,
        ),
        input("bead", "玉の直径", "mm", 1.2, 0.5, 2.0),
        SEED,
    ],
    duration: None,
    view: View::new(
        [0.006, 0.026, 0.041],
        [0.003, 0.0045, 0.0015],
        34.0,
        Light::Void,
    ),
    build: sintered_beads,
};

// ---------------------------------------------------------------- crushed rock

/// Size (m) below which 80 % of the mass lies after `energy` (J/kg) went into pieces of the size `from` (Bond 1952).
pub(super) fn bond_size(work: f64, energy: f64, from: f64) -> f64 {
    // 10/√P − 10/√F with the sizes in micrometres.
    let q = energy / (10.0 * work) + 1.0 / (from * 1e6).sqrt();
    1e-6 / (q * q)
}

/// Lump cut from a ball by random planes.
fn chip(rng: &Rng, set: u32, cuts: u32) -> Surf {
    let planes: Vec<(V, f64)> = (0..cuts)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, set, k);
            let (c, a) = (2.0 * u(0) - 1.0, 2.0 * PI * u(1));
            let s = (1.0 - c * c).sqrt();
            (v(s * a.cos(), c, s * a.sin()), 0.42 + 0.35 * u(2))
        })
        .collect();
    let mut s = Surf::grid(28, 16, true, |u, w| {
        let (a, b) = (2.0 * PI * u, PI * w);
        v(b.sin() * a.cos(), b.cos(), b.sin() * a.sin())
    });
    s.map(|d| {
        let r = planes.iter().fold(1.0f64, |r, (n, h)| {
            let c = n.dot(d);
            if c > 1e-6 { r.min(h / c) } else { r }
        });
        d * r * (1.0 + 0.03 * noise(u64::from(set), d * 5.0, 2))
    });
    s
}

fn crushed_rock(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x0427);
    let time = cx.time;
    let g = cx.si("env.planet.surface_gravity")?;
    let from = 0.12;
    let density = 2700.0;
    let mass = density * 0.45 * from * from * from;
    let work = cx.si("continuum.fracture_modes.bond_work_index")?;
    let most = bond_size(work, cx.get("energy"), from)
        * cx.si("continuum.fracture_modes.fragmentation_size_scale")?;
    let n = cx.get("exponent");
    let scale = most / 5f64.ln().powf(1.0 / n);
    let below = |d: f64| 1.0 - (-(d / scale).powf(n)).exp();
    // Pieces in classes of size from 0.6 mm up. Volume of a chip of the size d: 0.45 d³.
    let kinds = 6;
    let meshes = (0..kinds)
        .map(|i| shared(chip(&rng, 20 + i, 11), false))
        .collect::<Result<Vec<_>, _>>()?;
    let mut copies = Vec::new();
    let mut size = (0.9 * from).min(4.0 * scale);
    let mut id = 0u32;
    let mut left = 0.0;
    while size > 6.0e-4 {
        let next = size / 1.25;
        let m = mass * (below(size) - below(next)) + left;
        let one = density * 0.45 * (size * next).sqrt().powi(3);
        let count = (m / one).floor();
        left = m - count * one;
        for _ in 0..(count as u32).min(24_000) {
            id += 1;
            let u = |k| rng.uniform_f64(id, 0, k);
            let d = next + (size - next) * u(0);
            // Thrown out from the last blow; the small ones get faster and roll on less.
            let a = 2.0 * PI * u(1);
            let speed = 0.9 * (0.010 / (d + 0.004)).powf(0.3) * (0.15 + 1.6 * u(2) * u(3));
            let start = v(
                0.045 * u(4).sqrt() * a.cos(),
                0.05 * u(5),
                0.045 * u(4).sqrt() * a.sin(),
            );
            let up = 1.6 * u(6) * speed.min(1.5);
            let rest = 0.40 * d + 0.030 * (1.0 - u(4)).powi(2) * u(7);
            // Time in the air.
            let fall = (up + (up * up + 2.0 * g * (start.y - rest).max(0.0)).sqrt()) / g;
            let t = time.min(fall);
            let y = (start.y + up * t - 0.5 * g * t * t).max(rest);
            let spin = 9.0 * speed * t;
            let turn = upright(
                v(u(8) - 0.5, 0.25 + 0.5 * u(9), u(10) - 0.5),
                2.0 * PI * u(11) + spin,
            );
            copies.push(HerdCopy {
                mesh: id % kinds,
                rotation: turn,
                scale: 0.5 * d,
                position: v(
                    start.x + speed * a.cos() * t,
                    y,
                    start.z + speed * a.sin() * t,
                ),
            });
        }
        size = next;
    }
    // Dust: finer than 30 µm, with the scattering of grains of 8 µm radius. One part in twenty of it leaves the
    // stones and flies (order of magnitude, unverified).
    let dust = 0.05 * mass * below(3.0e-5);
    let (wide, up) = (0.09 + 0.16 * time.sqrt(), 0.05 + 0.17 * time.sqrt());
    // Stokes fall of 16 µm grains: 2 cm/s.
    let sink = 2.0 * (8.0e-6f64).powi(2) * density * g / (9.0 * 1.8e-5) * time;
    let drift = 0.10 * time;
    let shape = |p: V| {
        let q = v((p.x - drift) / wide, (p.y + sink) / up, p.z / wide);
        let curl = v(p.x - drift, p.y - 0.12 * time, p.z) * 11.0;
        let turb = (0.55 + 1.7 * noise(seed + 3, curl, 5)).max(0.0);
        (-q.dot(q) * 1.1).exp() * turb * smooth(0.0, 0.01, p.y)
    };
    let hi = 0.75;
    let lattice = tabulate(v(-hi, 0.0, -hi), v(hi, 0.8, hi), 96, shape)?;
    let cell = 0.03;
    let mut all = 0.0;
    for i in 0..50 {
        for j in 0..27 {
            for k in 0..50 {
                all += shape(v(
                    -hi + cell * (f64::from(i) + 0.5),
                    cell * (f64::from(j) + 0.5),
                    -hi + cell * (f64::from(k) + 0.5),
                ));
            }
        }
    }
    let per = 3.0 * 2.0 / (4.0 * density * 8.0e-6) * dust / (all * cell.powi(3)).max(1e-9);
    // Hammer that did it.
    let mut head = Surf::block(v(-0.075, 0.0, -0.030), v(0.075, 0.060, 0.030), 0.006);
    let turn = 0.5;
    let to = v(-0.26, 0.0, 0.16);
    head = put(head, turn, to);
    let dir = v(turn.sin(), 0.0, turn.cos());
    let handle = Surf::tube(
        &(0..=20)
            .map(|i| {
                let t = f64::from(i) / 20.0;
                to + v(0.0, 0.032 - 0.016 * t, 0.0) + dir * (-0.045 + 0.85 * t)
            })
            .collect::<Vec<_>>(),
        24,
        |i| if i < 3 { 0.014 } else { 0.0155 },
    );
    Ok(Parts {
        primitives: vec![
            herd(meshes, copies, stuff::stone("rock_limestone", 901)?),
            head.with(metal("Fe", 0.36)?)?,
            handle.round(stuff::pine(0.25, 902)?)?,
        ],
        volumes: vec![cloud(lattice, flat(0.0), flat(per), phases::hg(0.7)?)?],
        ..Parts::default()
    })
}

pub(super) const CRUSHED_ROCK: Phenomenon = Phenomenon {
    id: "crushed_rock",
    label: "砕いた石と舞う粉",
    group: Group::Matter,
    terms: &["PH-04-027"],
    about: "こぶし 2 つ分の石灰岩を大きなハンマーで何度も打ち、最後の一打ちのあと。大小の破片が飛んで落ち、細かい粉が煙のように漂う。加えたエネルギーから破片の大きさをボンドの粉砕の式で求め、大きさの分布はロジン・ラムラーの式、質量は元の石と合わせてある。0.6 mm までの破片を 1 つずつ置き、0.03 mm より細かい粉のうち 20 分の 1 が舞うとして雲にした（間の砂は置いていない）。分布の幅 0.8 と 20 分の 1 は代表値（未照合）。破片の形、飛ぶ向きと速さ、粉の雲の形と広がりは決めた式と乱数。破片どうしはぶつからず、重なることがある",
    inputs: &[
        input("energy", "加えたエネルギー", "J/kg", 1800.0, 50.0, 20000.0),
        input("exponent", "大きさのそろい方", "1", 0.8, 0.5, 2.0),
        SEED,
    ],
    duration: Some(3.0),
    view: View::new([0.30, 0.42, 0.85], [0.0, 0.06, 0.02], 38.0, Light::Studio),
    build: crushed_rock,
};

// ---------------------------------------------------------------- ground that settles

const YEAR: f64 = 3.156e7;

/// Settlement (m) of a bed of clay `years` after the water below it was pumped down.
pub(super) fn settled(cx: &Cx, years: f64) -> Result<f64, String> {
    if years <= 0.0 {
        return Ok(0.0);
    }
    let thick = cx.get("clay");
    // The water leaves at both faces: the longest way is half of the bed. Soft clay: 1 m² a year and 5e-7 1/Pa
    // (typical, unverified).
    let bed = Consolidation::new(
        Quantity::new(cx.si("continuum.consolidation.permeability.scale")? / YEAR),
        Quantity::new(0.5 * thick),
    )
    .map_err(text)?;
    // Each metre that the water falls puts its weight on the grains.
    let load = 1000.0 * cx.si("env.planet.surface_gravity")? * cx.get("drawdown");
    Ok(bed
        .settlement(
            Quantity::new(thick),
            Quantity::new(load),
            Quantity::new(5.0e-7),
            Quantity::new(years * YEAR),
        )
        .map_err(text)?
        .value())
}

fn risen_well(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x1328);
    let years = cx.get("years");
    let down = settled(cx, years)?;
    // Ground is y = 0 today; the pipe stands on the firm sand below and kept its height.
    let r = 0.16;
    let slab = down;
    let mut parts = Vec::new();
    // Rust: the longer a height has been in the air, the more. Under the old ground the steel was in wet clay.
    let rust = |u: f64, w: f64| {
        let y = -0.05 + w * (slab + 0.67);
        let a = 2.0 * PI * u;
        let q = v(a.cos() * r, y * 0.35, a.sin() * r);
        let n = noise(seed + 1, q * 11.0, 5);
        let fine = noise(seed + 2, v(a.cos() * r, y, a.sin() * r) * 90.0, 4);
        let deep = mix([0.17, 0.066, 0.030], [0.060, 0.030, 0.020], 0.5 + 0.9 * n);
        let bright = mix(deep, [0.30, 0.13, 0.050], smooth(0.05, 0.5, fine));
        // Mud that clung to it as the ground went down.
        let mud = smooth(0.35, 0.0, y + 0.10 * n);
        mix(bright, [0.20, 0.155, 0.105], 0.75 * mud)
    };
    // The seam of the lathe: angle from the place.
    let tall = slab + 0.67;
    let at = |p: V| {
        let a = (p.z.atan2(p.x) / (2.0 * PI)).rem_euclid(1.0);
        [a, (p.y + 0.05) / tall]
    };
    let mut fine = Surf::grid(160, 60, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        v(r * c, -0.05 + tall * (1.0 - w), r * s)
    });
    fine.t.iter_mut().for_each(|t| t.swap(1, 2));
    parts.push(coloured(
        fine,
        [900, 1400],
        rust,
        at,
        canvas(0.006, 1.6, 0.6, 1.6e-4, 921)?,
    )?);
    // Collar of concrete that was poured on the ground around the pipe; it hangs on it now.
    let (half, thick) = (0.52, 0.16);
    let mut collar = Surf::block(v(-half, slab - thick, -half), v(half, slab, half), 0.012);
    collar.map(|p| {
        // Its lower side took the print of the earth.
        let low = smooth(slab - thick + 0.01, slab - thick, p.y);
        p - v(
            0.0,
            0.02 * low * (0.5 + noise(seed + 3, v(p.x, 0.0, p.z) * 7.0, 3)),
            0.0,
        )
    });
    parts.push(collar.with(stuff::concrete(922)?)?);
    // Head of the pump: flange, elbow and valve.
    let top = slab + 0.62;
    let mut head = Surf::lathe(
        &[
            (0.0, top - 0.02),
            (0.235, top - 0.02),
            (0.235, top + 0.012),
            (0.17, top + 0.014),
            (0.17, top + 0.05),
            (0.0, top + 0.05),
        ],
        120,
    );
    for i in 0..8 {
        let a = 2.0 * PI * (f64::from(i) + 0.5) / 8.0;
        head.add(put(
            Surf::lathe(&[(0.016, 0.0), (0.016, 0.018), (0.0, 0.018)], 6),
            a,
            v(0.205 * a.cos(), top + 0.012, 0.205 * a.sin()),
        ));
    }
    let bend: Vec<V> = (0..=24)
        .map(|i| {
            let a = 0.5 * PI * f64::from(i) / 24.0;
            v(0.17 * (1.0 - a.cos()), top + 0.05 + 0.17 * a.sin(), 0.0)
        })
        .chain((1..=8).map(|i| v(0.17 + 0.05 * f64::from(i), top + 0.22, 0.0)))
        .collect();
    head.add(Surf::tube(&bend, 48, |_| 0.062));
    let mut plate = Surf::lathe(&[(0.0, 0.0), (0.10, 0.0), (0.10, 0.03), (0.0, 0.03)], 64);
    let m = upright(v(1.0, 0.0, 0.0), 0.0);
    plate.map(|p| m.mul_vec(p) + v(0.57, top + 0.22, 0.0));
    head.add(plate);
    parts.push(head.round(stuff::glaze([0.05, 0.15, 0.22], 0.35, 923)?)?);
    // Soil: a dish towards the pipe, which drags on it, and an open gap around it.
    let height = |x: f64, z: f64| {
        let q = x.hypot(z);
        let p = v(x, 0.0, z);
        let lumps = 0.035 * noise(seed + 4, p * 1.3, 4) + 0.012 * noise(seed + 5, p * 9.0, 4);
        let gap = -0.10
            * smooth(
                r + 0.035,
                r + 0.012,
                q + 0.012 * noise(seed + 6, p * 9.0, 2),
            );
        // Rings of cracks where the ground bends over.
        let ring = |at: f64| {
            let d = q + 0.10 * noise(seed + 7, p * 2.2, 4) - at;
            -0.055
                * (-(d / 0.010).powi(2)).exp()
                * smooth(-0.05, 0.25, noise(seed + 8, p * 1.7, 2) + 0.25)
        };
        lumps * smooth(r, 0.6, q)
            + gap
            + if down > 0.05 {
                ring(0.95) + ring(1.55)
            } else {
                0.0
            }
    };
    let ground = Surf::grid(900, 330, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let q = r - 0.005 + 900.0 * (1.0 - w).powi(7) + 2.4 * (1.0 - w);
        v(q * c, height(q * c, -q * s), -q * s)
    });
    parts.push(ground.round(stuff::soil(0.15, 924)?)?);
    // Grass in tufts, away from the trodden ring.
    let mut blade = Surf::grid(1, 5, false, |u, w| {
        let t = 1.0 - w;
        v((2.0 * u - 1.0) * 0.028 * (1.0 - t).sqrt(), t, 0.35 * t * t)
    });
    let mut other = blade.clone();
    other.t.iter_mut().for_each(|t| t.swap(1, 2));
    blade.add(other);
    let mesh = shared(blade, false)?;
    let mut copies = Vec::new();
    for i in 0..90_000u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let (q, a) = (0.55 + 13.0 * u(0).powf(1.3), 2.0 * PI * u(1));
        let p = v(q * a.cos(), 0.0, q * a.sin());
        if noise(seed + 9, p * 1.4, 4) + 0.12 * (q - 1.6).min(2.0) < 0.02 {
            continue;
        }
        let spread = 0.03;
        let (x, z) = (p.x + spread * (u(2) - 0.5), p.z + spread * (u(3) - 0.5));
        copies.push(HerdCopy {
            mesh: 0,
            rotation: upright(
                v(0.5 * (u(4) - 0.5), 1.0, 0.5 * (u(5) - 0.5)),
                2.0 * PI * u(6),
            ),
            scale: 0.06 + 0.14 * u(7),
            position: v(x, height(x, z) - 0.005, z),
        });
    }
    parts.push(herd(vec![mesh], copies, stuff::grass(925)?));
    Ok(parts.into())
}

pub(super) const RISEN_WELL: Phenomenon = Phenomenon {
    id: "risen_well",
    label: "地盤が沈んで抜け上がった井戸",
    group: Group::Earth,
    terms: &["PH-04-055", "PH-13-028"],
    about: "地下水をくみ上げた土地で、厚い粘土の層から水がゆっくり絞り出されて地面が沈んだ。井戸の鋼管は下の固い砂に立っているので動かず、昔は地面にあったコンクリートの台が宙に浮いて見える。沈む量は、水位の低下で粒にかかる重さと、粘土の縮みやすさ・水の抜ける遅さから、テルツァーギの圧密の式で求める。年数を変えると、初めは速く、だんだん遅く沈む。粘土の値は軟らかい粘土の代表値（未照合）。錆や泥の色、地面の割れ目、草は決めた値と乱数",
    inputs: &[
        input("years", "くみ上げ始めてから", "年", 40.0, 0.0, 200.0),
        input("drawdown", "水位の低下", "m", 12.0, 0.0, 40.0),
        input("clay", "粘土の厚さ", "m", 18.0, 2.0, 50.0),
        SEED,
    ],
    duration: None,
    view: View::new(
        [1.55, 1.35, 3.6],
        [0.06, 0.78, 0.0],
        38.0,
        Light::Bare(38.0, 145.0),
    ),
    build: risen_well,
};

// ---------------------------------------------------------------- caked salt

/// Height (m) that an upright face of caked grains of the size `d` (m) can have before it falls, with the water of
/// damp air in the contacts.
pub(super) fn stands(cx: &Cx, d: f64) -> Result<f64, String> {
    // Below 75 % of moisture salt stays dry: nothing holds the grains (saturated brine; unverified).
    if cx.get("humidity") < 75.0 {
        return Ok(0.0);
    }
    let half = Length::new(0.5 * d);
    let force = capillary_force_spheres(
        half,
        half,
        Quantity::new(
            cx.si("continuum.granular_flow.caking_surface_tension")?
                * cx.si("continuum.granular_flow.caking_surface_tension_scale")?,
        ),
        Dimensionless::new(cx.si("continuum.granular_flow.caking_contact_angle")?),
    )
    .map_err(text)?
    .value();
    // Rumpf 1962: strength of a heap from the force in one contact. 40 % of it is air.
    let strength = 1.1 * (0.6 / 0.4) * force / (d * d);
    let g = cx.si("env.planet.surface_gravity")?;
    Ok(2.0 * strength / (0.6 * 2160.0 * g))
}

fn caked_salt(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x0461);
    let d = 1e-3 * cx.get("grain");
    let high = 0.032;
    let holds = stands(cx, d)? > high;
    let (hx, hz) = (0.030, 0.021);
    // A block that slid out of its tin, with a corner broken away; or the same salt as a loose cone.
    let tan = 32f64.to_radians().tan();
    let block = |p: V| {
        let q = p - v(-0.012, 0.0, -0.006);
        let c = 0.004;
        let e = [(q.x.abs() - hx + c).max(0.0), (q.z.abs() - hz + c).max(0.0)];
        let round = c - e[0].hypot(e[1]);
        let side = round.min(hx - q.x.abs()).min(hz - q.z.abs());
        let broken = (v(0.030, 0.034, 0.024) - q).dot(v(0.62, 0.42, 0.66)) - 0.021
            + 0.0035 * noise(seed + 1, p * 130.0, 4);
        side.min(high - q.y).min(broken)
    };
    // Volume of the block kept in the cone.
    let radius = (3.0 * 4.0 * hx * hz * high / (PI * tan)).cbrt();
    let cone = |p: V, r: f64, c: V| {
        let q = (p - c).x.hypot((p - c).z);
        ((r - q) * tan
            - p.y
            - 0.0008 * (q / 0.002).min(1.0) * (1.0 + noise(seed + 2, p * 240.0, 3)))
            * 0.85
    };
    let crumbs = v(0.034, 0.0, 0.022);
    let body = |p: V| {
        let main = if holds {
            block(p)
        } else {
            cone(p, radius, v(-0.008, 0.0, -0.004))
        };
        let pile = if holds { cone(p, 0.0135, crumbs) } else { -1.0 };
        main.max(pile)
    };
    let core = iso(
        v(-0.062, -0.001, -0.055),
        v(0.055, 0.036, 0.050),
        9.0e-4,
        |p| body(p) - 0.55 * d,
    );
    // Grains over the face of the body: one to each square of the size of a grain.
    let mut copies = Vec::new();
    let mut id = 0u32;
    let mut place = |p: V, copies: &mut Vec<HerdCopy>| {
        id += 1;
        let u = |k| rng.uniform_f64(id, 0, k);
        copies.push(HerdCopy {
            mesh: id % 3,
            rotation: upright(
                v(u(0) - 0.5, u(1) - 0.5, u(2) - 0.5) + v(1e-3, 0.0, 0.0),
                2.0 * PI * u(3),
            ),
            scale: 0.5 * d * (0.75 + 0.5 * u(4)),
            position: p,
        });
    };
    let mut k = 0u32;
    for t in &core.t {
        let [a, b, c] = t.map(|i| core.v[i as usize]);
        let n = (b - a).cross(c - a);
        let area = 0.5 * n.norm();
        if area < 1e-12 || (a.y + b.y + c.y) < 3e-4 {
            continue;
        }
        k += 1;
        let want = 1.5 * area / (d * d);
        let count = want.floor() as u32 + u32::from(rng.uniform_f64(k, 1, 0) < want.fract());
        for i in 0..count {
            let u = |c| rng.uniform_f64(k, 2 + i, c);
            let (mut s, mut w) = (u(0), u(1));
            if s + w > 1.0 {
                (s, w) = (1.0 - s, 1.0 - w);
            }
            let out = n.normalized() * (0.40 * d * (2.0 * u(2) - 0.6));
            place(a + (b - a) * s + (c - a) * w + out, &mut copies);
        }
    }
    // Grains that rolled away.
    for i in 0..1500u32 {
        let u = |c| rng.uniform_f64(i, 9, c);
        let (q, a) = (0.010 + 0.045 * u(0).powi(2), 2.0 * PI * u(1));
        let p = crumbs + v(q * a.cos(), 0.42 * d, 0.7 * q * a.sin());
        if body(p) < 0.0 {
            place(p, &mut copies);
        }
    }
    let cube = |seed: u32| {
        let u = |k| 0.9 + 0.35 * (rng.uniform_f64(seed, 77, k) - 0.5);
        let (a, b, c) = (u(0), u(1), u(2));
        shared(Surf::block(v(-a, -b, -c), v(a, b, c), 0.13), false)
    };
    let meshes = vec![cube(1)?, cube(2)?, cube(3)?];
    // Tin spoon.
    let mut spoon = Surf::grid(96, 24, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let q = 1.0 - w;
        v(0.017 * q * c, 0.0055 * q * q + 0.0012, -0.012 * q * s)
    });
    let mut under = spoon.clone();
    under.map(|p| p - v(0.0, 7e-4, 0.0));
    under.t.iter_mut().for_each(|t| t.swap(1, 2));
    spoon.add(under);
    let line: Vec<V> = (0..=30)
        .map(|i| {
            let t = f64::from(i) / 30.0;
            v(
                0.0155 + 0.095 * t,
                0.0062 + 0.010 * (PI * 0.75 * t).sin(),
                0.0,
            )
        })
        .collect();
    spoon.add(Surf::tube(&line, 20, |i| 0.0017 + 0.00006 * i as f64));
    let spoon = put(spoon, -0.35, v(0.012, 0.0, 0.052));
    let parts = vec![
        core.round(matte([0.86, 0.86, 0.85]))?,
        herd(meshes, copies, face(1.544, None)),
        spoon.round(metal("Fe", 0.10)?)?,
    ];
    workshop(parts.into(), stuff::walnut(0.5, 931)?, 0.35, 3000.0)
}

pub(super) const CAKED_SALT: Phenomenon = Phenomenon {
    id: "caked_salt",
    label: "湿気で固まった塩",
    group: Group::Matter,
    terms: &["PH-04-061"],
    about: "しけた台所の缶から出した塩。空気の湿り気が 75 % を超えると塩の粒は水を吸い、触れた所に濃い塩水の橋ができて粒を引き寄せる。乾くと橋が結晶になって、缶の形のまま固まり、まっすぐな壁が立つ。粒の間の力は表面張力の式、かたまりの強さはルンプの式で求め、壁が自分の重さに耐えなければ、右の手前の山と同じ崩れた山になる。乾いた空気ではさらさらのまま。乾いて結晶になった橋の強さは入れておらず、実際はもっと硬い。山の傾き 32° と 75 % は代表値（未照合）。見えているのは表面の粒で、中は白い塊で代用。欠けた形と粒の向きは乱数",
    inputs: &[
        input("humidity", "空気の湿り気", "%", 85.0, 10.0, 100.0),
        input("grain", "粒の大きさ", "mm", 0.42, 0.25, 1.5),
        SEED,
    ],
    duration: None,
    view: View::new(
        [0.030, 0.085, 0.150],
        [0.004, 0.012, 0.004],
        35.0,
        Light::Void,
    ),
    build: caked_salt,
};

// ---------------------------------------------------------------- fresh concrete

/// Share of the cement that has reacted after `hours` at the temperature of the room.
pub(super) fn reacted(cx: &Cx, hours: f64) -> Result<f64, String> {
    if hours <= 0.0 {
        return Ok(0.0);
    }
    let law = HydrationKinetics::new(
        Time::new(28800.0 * cx.si("continuum.hydration.time_constant.scale")?),
        2.0,
        40_000.0,
        Temperature::new(293.15),
    )
    .map_err(text)?;
    let pace = law
        .time_constant(
            Temperature::new(273.15 + cx.get("celsius")),
            cx.gas_constant()?,
        )
        .map_err(text)?;
    Ok(law
        .degree_of_hydration(Time::new(3600.0 * hours), pace)
        .map_err(text)?
        .value())
}

/// Strength (Pa) by the share `x` of the space that the products fill (Powers: 234 MPa · x³; unverified).
pub(super) fn strength(reacted: f64, water: f64) -> f64 {
    let x = 0.68 * reacted / (0.32 * reacted + water);
    234.0e6 * x.powi(3)
}

/// Depth (m) to which a round-ended bar of the radius `r` sinks under `newton`: the paste holds 3 times its strength
/// on the area it touches, on top of the stiffness of the fresh mix.
pub(super) fn dent(newton: f64, r: f64, strength: f64) -> f64 {
    // Fresh concrete that was levelled: some kilopascals (unverified).
    let hold = 3.0 * (strength + 4.0e3);
    let area = newton / hold;
    // Cap of a sphere: 2πRd up to the half ball, then the wall of the bar does not help.
    (area / (2.0 * PI * r)).min(0.045)
}

fn hardening_concrete(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let hours = cx.get("hours");
    let water = cx.get("water");
    let (hx, hz, top) = (0.30, 0.20, 0.10);
    let r = 0.012;
    // One mark every hour from the first on.
    let marks: Vec<(f64, f64, f64)> = (0..8)
        .take_while(|i| f64::from(*i) < hours)
        .map(|i| {
            let s = strength(reacted(cx, f64::from(i))?, water);
            Ok((
                -0.228 + 0.065 * f64::from(i),
                0.055,
                dent(cx.get("push"), r, s),
            ))
        })
        .collect::<Result<_, String>>()?;
    let height = |x: f64, z: f64| {
        let q = v(x, 0.0, z);
        // Strokes of the trowel.
        let bow = z + 0.25 * (x + 0.1).powi(2) + 0.01 * noise(seed, q * 9.0, 2);
        let mut y = 3.0e-4 * noise(seed + 1, v(x * 4.0, 0.0, bow * 60.0), 3)
            + 6.0e-4 * noise(seed + 2, q * 14.0, 3);
        // A few pits where bubbles broke.
        for &(a, b, d) in &marks {
            let l = (x - a).hypot(z - b);
            if l < r && d > 0.0 {
                let ball = d.min(r);
                // Round end, and the straight wall above it.
                let cut = (r * r - l * l).sqrt() - (r - ball);
                if cut > 0.0 {
                    y -= cut + (d - ball).max(0.0);
                }
            } else if d > 0.001 {
                // Mix that was pushed aside.
                y += 0.16 * d.min(0.012) * (-((l - r) / 0.006).powi(2)).exp();
            }
        }
        y
    };
    let slab = Surf::heights((hx, hz), (1100, 740), |x, z| top + height(x, z));
    // Water that came up has gone after some hours; then the face dries from dark to pale over days.
    let bled = smooth(3.0, 0.5, hours);
    let dry = smooth(10.0, 200.0, hours);
    let paint = |u: f64, w: f64| {
        let (x, z) = ((2.0 * u - 1.0) * hx, (2.0 * w - 1.0) * hz);
        let q = v(x, 0.0, z);
        let edge = (hx - x.abs()).min(hz - z.abs());
        // The edges dry first.
        let d = (dry
            + 0.35 * smooth(0.05, 0.0, edge) * smooth(4.0, 30.0, hours)
            + 0.25 * noise(seed + 4, q * 6.0, 5))
        .clamp(0.0, 1.0);
        let c = mix([0.105, 0.105, 0.098], [0.40, 0.395, 0.375], d);
        c.map(|c| {
            c * (1.0 + 0.28 * noise(seed + 5, q * 420.0, 4) + 0.18 * noise(seed + 6, q * 25.0, 4))
        })
    };
    let at = |p: V| [(p.x + hx) / (2.0 * hx), (p.z + hz) / (2.0 * hz)];
    let alpha = 0.62 - 0.38 * bled - 0.12 * (1.0 - dry);
    let mut form = Surf::default();
    let t = 0.018;
    let up = top + 0.006;
    for (a, b) in [
        (v(-hx - t, 0.0, hz), v(hx + t, up, hz + t)),
        (v(-hx - t, 0.0, -hz - t), v(hx + t, up, -hz)),
        (v(-hx - t, 0.0, -hz), v(-hx, up, hz)),
        (v(hx, 0.0, -hz), v(hx + t, up, hz)),
    ] {
        form.add(Surf::block(a, b, 0.001));
    }
    // The bar that makes the marks.
    let mut bar = Surf::lathe(
        &(0..=12)
            .map(|i| {
                let a = 0.5 * PI * f64::from(i) / 12.0;
                (r * a.sin(), r * (1.0 - a.cos()))
            })
            .chain([(r, 0.30), (0.0, 0.30)])
            .collect::<Vec<_>>(),
        64,
    );
    // Its tip lies on the slab, its shaft on the rear board.
    let m = upright(v(0.25, 0.0445, -1.0), 0.0);
    bar.map(|p| m.mul_vec(p) + v(0.20, top + r, -0.065));
    Ok(vec![
        coloured(
            slab,
            [1800, 1200],
            paint,
            at,
            canvas(0.0011, 1.45, alpha, 4.0e-5, 941)?,
        )?,
        form.with(stuff::pine(0.05, 942)?)?,
        bar.round(metal("Fe", 0.22)?)?,
    ]
    .into())
}

pub(super) const HARDENING: Phenomenon = Phenomenon {
    id: "hardening_concrete",
    label: "固まっていくコンクリート",
    group: Group::Matter,
    terms: &["PH-04-067"],
    about: "型枠に打ったコンクリートに、1 時間ごとに同じ力で丸い鉄の棒を押しつけた跡。左が打ってすぐ、右へ 1 時間ずつ。セメントが水と反応して固まるので、跡はだんだん浅くなり、やがて付かなくなる。反応した割合は時間と温度の式、強さは反応でできたものが隙間を埋める割合の 3 乗（パワーズの式、係数は未照合）、跡の深さは、触れる面が強さの 3 倍を支えるとして求める。寒いと固まるのが遅い。表面の水の光りが消える時刻、乾いて白くなる速さ、打ってすぐの硬さは決めた値（未照合）。こての跡とむらは乱数",
    inputs: &[
        input("hours", "打ってからの時間", "h", 9.0, 0.0, 700.0),
        input("celsius", "温度", "°C", 20.0, 2.0, 45.0),
        input("water", "水 ÷ セメント", "1", 0.55, 0.3, 0.8),
        input("push", "棒を押す力", "N", 60.0, 5.0, 500.0),
        SEED,
    ],
    duration: None,
    view: View::new([0.10, 0.56, 0.62], [0.0, 0.085, 0.0], 38.0, Light::Studio),
    build: hardening_concrete,
};
