//! Patterns that grow, and living things.

use std::f64::consts::PI;

use echo_body::skin_optics::piloerection::{cone_height, follicle_tilt};
use echo_complex::collective::vicsek::{Vicsek, VicsekParams};
use echo_complex::reaction_diffusion::{Barkley, GrayScott, Grid, Kinetics, ReactionDiffusion};
use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Length, Quantity, Time, Velocity};
use echo_light::integrator::{Material, Primitive};
use echo_thermo::phase_field::solidification::{PureMeltParams, PureMeltSim};

use crate::gallery::{Light, View};
use crate::shapes::{Surf, noise, perpendicular, v};
use crate::surfaces::{self, Body, coat, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, library, rgb};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Runs a pair of substances on `n × n` cells and returns one of them, row by row.
fn react<K: Kinetics>(
    n: usize,
    (h, dt, steps): (f64, f64, usize),
    (du, dv): (f64, f64),
    kinetics: K,
    start: impl Fn(usize, usize) -> [f64; 2],
    species: usize,
) -> Result<Vec<f64>, String> {
    let grid = Grid::new(n, n, Length::new(h)).map_err(text)?;
    let mut s = ReactionDiffusion::new(grid, Quantity::new(du), Quantity::new(dv), kinetics);
    for j in 0..n {
        for i in 0..n {
            s.set(i, j, start(i, j));
        }
    }
    for _ in 0..steps {
        s.step(Time::new(dt));
    }
    let f = s.field(species);
    Ok((0..n * n).map(|k| f.get(k % n, k / n)).collect())
}

/// Value between the cells of a square table, `x` and `z` in cells.
fn between(f: &[f64], n: usize, x: f64, z: f64) -> f64 {
    let (x, z) = (
        x.clamp(0.0, n as f64 - 1.001),
        z.clamp(0.0, n as f64 - 1.001),
    );
    let (i, j) = (x as usize, z as usize);
    let (a, b) = (x - i as f64, z - j as f64);
    let at = |i: usize, j: usize| f[i + n * j];
    (at(i, j) * (1.0 - a) + at(i + 1, j) * a) * (1.0 - b)
        + (at(i, j + 1) * (1.0 - a) + at(i + 1, j + 1) * a) * b
}

/// Splits a surface into bands of a value at the middle of each triangle and paints them from `a` to `b`.
fn painted(
    s: &Surf,
    bands: usize,
    share: impl Fn(Vec3<f64>) -> f64,
    paint: impl Fn(f64) -> Result<Material, String>,
) -> Result<Vec<Primitive>, String> {
    let mut parts = vec![Vec::new(); bands];
    for t in &s.t {
        let m = t
            .iter()
            .fold(v(0.0, 0.0, 0.0), |m, &i| m + s.v[i as usize] * (1.0 / 3.0));
        let k = (share(m).clamp(0.0, 1.0) * bands as f64) as usize;
        parts[k.min(bands - 1)].push(*t);
    }
    parts
        .into_iter()
        .enumerate()
        .filter(|(_, t)| !t.is_empty())
        .map(|(k, t)| {
            let part = Surf { v: s.v.clone(), t };
            part.with(paint(k as f64 / (bands - 1).max(1) as f64)?)
        })
        .collect()
}

fn mix(a: [f64; 3], b: [f64; 3], k: f64) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * k)
}

fn turing(cx: &Cx) -> Result<Parts, String> {
    let n = 130;
    let rng = Rng::new(cx.count("seed") as u64, 0x7012);
    let seeds: Vec<[f64; 2]> = (0..14)
        .map(|i| [rng.uniform_f64(i, 0, 0), rng.uniform_f64(i, 0, 1)].map(|x| x * n as f64))
        .collect();
    let f = react(
        n,
        (1.0, 1.0, (cx.get("age") * 1000.0) as usize),
        (0.16, 0.08),
        GrayScott {
            feed: cx.get("feed"),
            kill: cx.get("kill"),
        },
        |i, j| {
            let near = seeds
                .iter()
                .any(|s| (s[0] - i as f64).hypot(s[1] - j as f64) < 4.0);
            if near { [0.5, 0.35] } else { [1.0, 0.0] }
        },
        1,
    )?;
    let most = f.iter().copied().fold(1e-9, f64::max);
    // The substance builds the thing up, as calcium builds a coral.
    let half = 0.5 * cx.get("size") * 1e-2;
    let m = 450;
    let share = |x: f64, z: f64| {
        let c = |t: f64| (t / half + 1.0) * 0.5 * (n as f64 - 1.0);
        let s = (between(&f, n, c(x), c(z)) / most).clamp(0.0, 1.0);
        s * s * (3.0 - 2.0 * s)
    };
    let s = Surf::heights((half, half), (m, m), |x, z| {
        half * (0.1 + 0.09 * share(x, z))
    });
    let parts = painted(
        &s,
        8,
        |p| share(p.x, p.z),
        |k| {
            coat(
                rgb::reflectance(mix([0.02, 0.05, 0.09], [0.85, 0.5, 0.16], k)),
                "N-BK7",
                Vec::new(),
                0.25,
            )
        },
    )?;
    Ok(parts.into())
}

fn spiral_waves(cx: &Cx) -> Result<Parts, String> {
    let n = 160;
    let dt = 0.02;
    let f = react(
        n,
        (0.4, dt, (cx.time / dt) as usize),
        (1.0, 0.0),
        Barkley {
            a: 0.75,
            b: cx.get("threshold"),
            eps: 0.02,
        },
        // A wave with a loose end: excited on one side, still tired on another.
        |i, j| {
            [
                if i < n / 2 { 1.0 } else { 0.0 },
                if j < n / 2 { 0.375 } else { 0.0 },
            ]
        },
        1,
    )?;
    let r = 0.045;
    let share = |p: Vec3<f64>| {
        let c = |t: f64| (t / r + 1.0) * 0.5 * (n as f64 - 1.0);
        (between(&f, n, c(p.x), c(p.z)) / 0.7).clamp(0.0, 1.0)
    };
    let liquid = Surf::grid(420, 210, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let q = (r - 1e-5) * (1.0 - b);
        v(q * c, 0.006, -q * s)
    });
    // Ferroin: red when reduced, pale blue when the wave has oxidised it.
    let mut parts = painted(&liquid, 10, share, |k| {
        coat(
            rgb::reflectance(mix([0.42, 0.05, 0.015], [0.3, 0.5, 0.72], k)),
            "water",
            Vec::new(),
            0.0,
        )
    })?;
    let dish = [
        (0.0, 0.0),
        (r + 0.0015, 0.0),
        (r + 0.0015, 0.014),
        (r, 0.014),
        (r, 0.0015),
        (0.0, 0.0015),
    ];
    parts.push(Surf::lathe(&dish, 128).with(surfaces::clear("N-BK7")?)?);
    Ok(parts.into())
}

fn dendrite(cx: &Cx) -> Result<Parts, String> {
    // Karma and Rappel (1998), Phys. Rev. E 57, 4323: units of the width and the relaxation time of the
    // interface, `D = 0.6267 λ`, which takes the kinetic delay out.
    let n = 260;
    let lambda = 3.191;
    let one = Quantity::new;
    let mut p = PureMeltParams {
        dx: Length::new(0.8),
        dt: Time::new(0.04),
        w0: Length::new(1.0),
        tau: Time::new(1.0),
        diffusivity: Quantity::new(0.6267 * lambda),
        lambda: one(lambda),
        anisotropy: one(cx.get("anisotropy")),
    };
    let dt = 0.98 * PureMeltSim::stable_time_step(&p);
    p.dt = Time::new(dt);
    let cold = -cx.get("undercooling");
    let middle = n as f64 / 2.0;
    let d = |k: usize| ((k / n) as f64 - middle).hypot((k % n) as f64 - middle) * 0.8;
    let phi = (0..n * n)
        .map(|k| ((5.0 - d(k)) / 2f64.sqrt()).tanh())
        .collect();
    let u = (0..n * n)
        .map(|k| if d(k) < 5.0 { 0.0 } else { cold })
        .collect();
    let mut sim = PureMeltSim::new(n, n, p, phi, u).map_err(text)?;
    for _ in 0..(cx.time / dt) as usize {
        sim.step();
    }
    let f = sim.phi().to_vec();
    let half = 0.01;
    let m = 520;
    let solid = |x: f64, z: f64| {
        let c = |t: f64| (t / half + 1.0) * 0.5 * (n as f64 - 1.0);
        between(&f, n, c(x), c(z))
    };
    let s = Surf::heights((half, half), (m, m), |x, z| {
        // A flat crystal, thicker where it has been solid for longer: near the middle of its arms.
        let k = solid(x, z);
        if k < 0.0 {
            0.0
        } else {
            6e-4 * k.min(1.0).sqrt()
        }
    });
    let parts = painted(
        &s,
        2,
        |p| if solid(p.x, p.z) > 0.0 { 1.0 } else { 0.0 },
        |k| {
            if k > 0.5 {
                metal("Ag", 0.12)
            } else {
                Ok(matte([0.03, 0.04, 0.07]))
            }
        },
    )?;
    Ok(parts.into())
}

fn flock(cx: &Cx) -> Result<Parts, String> {
    let count = cx.count("count").max(1);
    let side = cx.get("field");
    let speed = cx.get("speed");
    let dt = 0.1;
    let mut flock = Vicsek::new(
        VicsekParams {
            count,
            box_length: Length::new(side),
            speed: Velocity::new(speed),
            interaction_radius: Length::new(cx.get("sight")),
            noise_amplitude: cx.get("noise"),
            dt: Time::new(dt),
        },
        cx.count("seed") as u64,
    )
    .map_err(text)?;
    for _ in 0..((cx.time + 30.0) / dt) as usize {
        flock.step();
    }
    let rng = Rng::new(cx.count("seed") as u64, 0xB12D);
    let span = cx.get("span");
    let mut birds = Surf::default();
    for (i, ((x, y), a)) in flock.positions().iter().zip(flock.angles()).enumerate() {
        let u = |k| rng.uniform_f64(i as u32, 0, k);
        // Wings beat with a period of about a quarter of a second, each bird in its own time.
        let beat = 0.7 * (2.0 * PI * (cx.time * 4.0 + u(0))).sin();
        let (s, c) = a.sin_cos();
        let (ahead, right) = (v(c, 0.0, s), v(-s, 0.0, c));
        let up = v(0.0, 1.0, 0.0);
        // The model is flat; the birds fly in a layer.
        let at = v(
            x.value() - 0.5 * side,
            12.0 + 0.18 * side * (u(1) - 0.5),
            y.value() - 0.5 * side,
        );
        let p = |f: f64, r: f64, h: f64| at + (ahead * f + right * r + up * h) * span;
        birds.add(Surf::tube(
            &[
                p(0.35, 0.0, 0.0),
                p(0.2, 0.0, 0.0),
                p(-0.1, 0.0, 0.0),
                p(-0.35, 0.0, 0.0),
            ],
            8,
            |k| span * [0.015, 0.06, 0.055, 0.02][k],
        ));
        for side in [-1.0, 1.0] {
            let tip = p(-0.08, 0.5 * side * beat.cos(), 0.5 * beat.sin());
            let elbow = p(0.12, 0.24 * side, 0.18 * beat.sin() + 0.02);
            for (t, w) in [(0.0, 1.0), (0.012, -1.0)] {
                let k = birds.v.len() as u32;
                let d = up * (t * span);
                birds.v.extend(
                    [
                        p(0.14, 0.03 * side, 0.0),
                        elbow,
                        tip,
                        p(-0.1, 0.2 * side, 0.08 * beat.sin()),
                        p(-0.12, 0.03 * side, 0.0),
                    ]
                    .map(|q| q - d),
                );
                for f in [[0, 1, 4], [1, 3, 4], [1, 2, 3]] {
                    let [a, b, c] = f.map(|i: u32| i + k);
                    birds
                        .t
                        .push(if w * side > 0.0 { [a, b, c] } else { [a, c, b] });
                }
            }
        }
        birds.add(Surf::cuboid(v(-1e-4, 0.0, -1e-4), v(1e-4, 1e-4, 1e-4)));
        let k = birds.v.len();
        birds.v[k - 8..].iter_mut().for_each(|q| *q = *q + at);
    }
    Ok(vec![birds.with(matte([0.04, 0.035, 0.03]))?].into())
}

fn goosebumps(cx: &Cx) -> Result<Parts, String> {
    let half = 0.5e-2 * cx.get("size");
    let cold = cx.get("activation").clamp(0.0, 1.0);
    let rng = Rng::new(cx.count("seed") as u64, 0x6005);
    let gap = 2.4e-3;
    let n = (2.0 * half / gap) as i32 + 1;
    let mut pores = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let u = |k| rng.uniform_f64((i + j * n) as u32, 0, k) - 0.5;
            let x = (f64::from(i) + 0.5 * f64::from(j % 2) + 0.35 * u(0)) * gap - half;
            let z = (f64::from(j) + 0.35 * u(1)) * gap - half;
            if x.abs() < 0.96 * half && z.abs() < 0.96 * half {
                pores.push((x, z, 1.0 + 0.5 * u(2)));
            }
        }
    }
    let q = Length::new;
    let (deep, wide) = (6e-3, 0.8e-3);
    let height = |x: f64, z: f64| {
        let mut y = deep;
        for (a, b, k) in &pores {
            let d = (x - a).hypot(z - b);
            if d < wide {
                let c = cone_height(q(0.45e-3 * cold * k), q(wide), q(d)).value();
                // The tip of the cone is round.
                y += c * (1.0 - 0.3 * (-(d / (0.25 * wide)).powi(2)).exp());
            }
        }
        y + 2.0e-5 * noise(7, v(x, 0.0, z) * 3000.0, 3)
    };
    let m = 420;
    let mut s = Surf::heights((half, half), (m, m), height);
    // Closed body: the light goes through the skin.
    let row = m as u32 + 1;
    let floor = s.v.len() as u32;
    let mut edge: Vec<u32> = (0..=m as u32).collect();
    edge.extend((1..row).map(|j| j * row + row - 1));
    edge.extend((0..m as u32).rev().map(|i| m as u32 * row + i));
    edge.extend((1..m as u32).rev().map(|j| j * row));
    s.v.extend(
        edge.iter()
            .map(|&i| {
                let p = s.v[i as usize];
                v(p.x, 0.0, p.z)
            })
            .collect::<Vec<_>>(),
    );
    s.v.push(v(0.0, 0.0, 0.0));
    let c = s.v.len() as u32 - 1;
    let k = edge.len() as u32;
    for (i, &a) in edge.iter().enumerate() {
        let (i, j) = (i as u32, (i as u32 + 1) % k);
        let b = edge[j as usize];
        s.t.push([a, floor + i, floor + j]);
        s.t.push([a, floor + j, b]);
        s.t.push([c, floor + j, floor + i]);
    }
    let body = Body {
        lo: v(-half, 0.0, -half),
        hi: v(half, deep, half),
    };
    let skin = surfaces::find("skin")
        .ok_or("no skin")?
        .build(cx.params, &[], 0.0, &body)?;
    // Hairs lie flat and stand up when the muscles pull.
    let lean = 1.2 - follicle_tilt(cold, 1.0);
    let mut hairs = Surf::default();
    for (i, (a, b, k)) in pores.iter().enumerate() {
        let u = |c| rng.uniform_f64(i as u32, 1, c) - 0.5;
        let root = v(*a, height(*a, *b) - 1e-4, *b);
        let tilt = lean + 0.25 * u(0);
        let along = v(1.0, 0.0, 0.5 + 0.5 * u(1)).normalized();
        let long = 0.006 * k;
        let path: Vec<Vec3<f64>> = (0..=6)
            .map(|j| {
                let t = f64::from(j) / 6.0;
                let bend = tilt * (0.7 + 0.5 * t);
                root + (along * bend.sin() + v(0.0, bend.cos(), 0.0)) * (long * t)
            })
            .collect();
        hairs.add(Surf::tube(&path, 5, |j| 2.2e-5 * (1.0 - 0.12 * j as f64)));
    }
    Ok(vec![s.with(skin)?, hairs.with(matte([0.12, 0.07, 0.035]))?].into())
}

fn sprouts(cx: &Cx) -> Result<Parts, String> {
    // Bastien, Bohr, Moulia & Douady (2013), PNAS 110, 755: each piece bends towards the light by the angle
    // it still has to turn, and straightens itself, `∂C/∂t = −β sin(θ − θ_L) − γ C`.
    let hours = cx.time / 3600.0;
    let light = cx.get("light").to_radians();
    let (beta, gamma) = (cx.get("sense"), cx.get("straighten"));
    let rng = Rng::new(cx.count("seed") as u64, 0x5901);
    let (mut stems, mut leaves) = (Surf::default(), Surf::default());
    let n = 40;
    for i in 0..cx.count("count") as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let long = 0.045 * (0.75 + 0.5 * u(0));
        let foot = v(0.09 * (u(1) - 0.5), 0.0, 0.07 * (u(2) - 0.5));
        let ds = long / n as f64;
        let mut bend = vec![0.0; n];
        let first = 0.15 * (u(3) - 0.5);
        let dt = 0.02;
        for _ in 0..(hours / dt) as usize {
            let mut angle = first;
            for c in &mut bend {
                angle += *c * ds;
                *c += dt * (-beta / long * (angle - light).sin() - gamma * *c);
            }
        }
        let mut angle = first;
        let mut p = foot;
        let mut path = vec![p];
        for c in &bend {
            angle += c * ds;
            p = p + v(angle.sin(), angle.cos(), 0.0) * ds;
            path.push(p);
        }
        stems.add(Surf::tube(&path, 10, |_| 0.0008));
        // Two seed leaves across the end of the stem.
        let up = v(angle.sin(), angle.cos(), 0.0);
        let turn = 2.0 * PI * u(4);
        let a = perpendicular(up);
        let b = up.cross(a);
        for s in [0.0, PI] {
            let (sn, cs) = (turn + s).sin_cos();
            let out = a * cs + b * sn;
            let side = up.cross(out);
            let (l, w) = (0.009, 0.0035);
            for face in [1.0, -1.0] {
                let mut leaf = Surf::grid(12, 14, false, |x, t| {
                    let width = w * (PI * (0.04 + 0.96 * t)).sin().max(0.0).powf(0.7);
                    let lift = 0.35 * l * t * (1.0 - 0.4 * t);
                    p + out * (l * t)
                        + side * (width * face * (2.0 * x - 1.0))
                        + up * (lift + 0.0001 * face)
                });
                leaf.t.retain(|t| t[0] != t[1]);
                leaves.add(leaf);
            }
        }
    }
    let soil = Surf::heights((0.07, 0.055), (140, 110), |x, z| {
        0.002 * noise(3, v(x, 0.0, z) * 220.0, 4) + 0.001
    });
    let pot = Surf::cuboid(v(-0.074, -0.02, -0.059), v(0.074, -0.002, 0.059));
    let lift = 0.02;
    let mut parts = Vec::new();
    for (mut s, m) in [
        (stems, matte([0.45, 0.6, 0.22])),
        (
            leaves,
            Material::lambertian(library::surface("grass_lawn_green")?),
        ),
        (soil, crate::stuff::soil(0.7, 41)?),
        (pot, crate::stuff::plaster([0.46, 0.2, 0.11], 42)?),
    ] {
        s.map(|p| p + v(0.0, lift, 0.0));
        parts.push(s.with(m)?);
    }
    Ok(parts.into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "turing_pattern",
        label: "反応と拡散が作る模様",
        group: Group::Pattern,
        terms: &["PH-19-007", "PH-11-030", "PH-19-006"],
        about: "二つの物質の反応と広がり方の差で、斑点や迷路が自然にできる（グレイ・スコットの式）",
        inputs: &[
            input("feed", "供給の速さ", "1", 0.037, 0.01, 0.08),
            input("kill", "消える速さ", "1", 0.06, 0.04, 0.07),
            input("age", "経った時間", "千歩", 4.0, 0.1, 20.0),
            input("size", "一辺", "cm", 20.0, 1.0, 200.0),
            SEED,
        ],
        duration: None,
        view: View::new([0.0, 0.19, 0.2], [0.0, 0.01, 0.01], 44.0, Light::Studio),
        build: turing,
    },
    Phenomenon {
        id: "spiral_waves",
        label: "BZ 反応の渦巻き",
        group: Group::Pattern,
        terms: &["PH-19-031", "PH-11-032", "PH-11-031"],
        about: "切れた波の端が巻いて渦になる。時間の単位は反応の単位で、秒ではない",
        inputs: &[input("threshold", "興奮しにくさ", "1", 0.02, 0.0, 0.1)],
        duration: Some(80.0),
        view: View::new([0.0, 0.13, 0.09], [0.0, 0.004, 0.003], 38.0, Light::Studio),
        build: spiral_waves,
    },
    Phenomenon {
        id: "dendrite",
        label: "枝を伸ばす結晶",
        group: Group::Pattern,
        terms: &["PH-06-048", "PH-06-026", "PH-06-023"],
        about: "冷えすぎた液の中で、出っ張った先ほど熱を逃がして速く伸びる。四方に伸びる立方晶。厚みは描くための値",
        inputs: &[
            input("undercooling", "冷えすぎの度合い", "1", 0.75, 0.3, 0.8),
            input("anisotropy", "向きによる差", "1", 0.05, 0.0, 0.06),
        ],
        duration: Some(400.0),
        view: View::new([0.0, 0.021, 0.016], [0.0, 0.0, 0.001], 40.0, Light::Studio),
        build: dendrite,
    },
    Phenomenon {
        id: "flock",
        label: "鳥の群れ",
        group: Group::Life,
        terms: &["PH-19-010", "PH-19-009"],
        about: "近くの鳥と向きを合わせるだけで群れがそろう（ビチェックのモデル）。高さは乱数で、鳥どうしの衝突は扱わない",
        inputs: &[
            input("count", "羽数", "1", 260.0, 1.0, 1500.0),
            input("speed", "飛ぶ速さ", "m/s", 10.0, 1.0, 25.0),
            input("sight", "見る距離", "m", 5.0, 0.5, 30.0),
            input("noise", "向きの乱れ", "rad", 0.35, 0.0, 3.1),
            input("field", "空の一辺", "m", 60.0, 10.0, 500.0),
            input("span", "翼を広げた幅", "m", 0.9, 0.1, 3.0),
            SEED,
        ],
        duration: Some(20.0),
        view: View::new(
            [0.0, 1.7, 42.0],
            [0.0, 12.0, 0.0],
            48.0,
            Light::Day(35.0, 140.0),
        ),
        build: flock,
    },
    Phenomenon {
        id: "goosebumps",
        label: "鳥肌",
        group: Group::Life,
        terms: &["PH-15-040", "PH-08-081"],
        about: "毛の根元の筋肉が縮むと、皮膚が盛り上がり毛が立つ",
        inputs: &[
            input("activation", "筋肉の縮み", "1", 1.0, 0.0, 1.0),
            input("size", "一辺", "cm", 3.0, 1.0, 8.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [-0.012, 0.018, 0.03],
            [0.0, 0.0065, 0.002],
            34.0,
            Light::Studio,
        ),
        build: goosebumps,
    },
    Phenomenon {
        id: "sprouts",
        label: "光に向かって曲がる芽",
        group: Group::Life,
        terms: &["PH-14-059"],
        about: "茎の各部分が光の向きとの差に応じて曲がり、同時に自分の曲がりを戻す。伸びる長さは変えない",
        inputs: &[
            input("light", "光の来る向き（真上から）", "°", 70.0, -90.0, 90.0),
            input("sense", "光に応じる強さ", "1/時", 0.8, 0.0, 5.0),
            input("straighten", "まっすぐに戻る強さ", "1/時", 0.25, 0.0, 5.0),
            input("count", "本数", "1", 24.0, 1.0, 80.0),
            SEED,
        ],
        duration: Some(43200.0),
        view: View::new([0.03, 0.09, 0.22], [0.0, 0.04, 0.0], 36.0, Light::Overcast),
        build: sprouts,
    },
];
