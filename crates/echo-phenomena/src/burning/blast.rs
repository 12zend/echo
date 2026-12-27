//! What a blast looks like from far away: the shell of dense air that bends the light, the dust that it
//! sweeps up, and the burst of burning dust out of a silo. Only the look is modelled; nothing here says how an
//! explosion comes about or how strong a charge is.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::{Bender, ToLocal};
use echo_light::integrator::{Primitive, PrimitiveShape};

use super::flames::{blank, burning, chaos, dusk, mix, pictured, shift, smooth};
use super::rooms::{cloud_of_fire, lumps};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::places::{herd, upright};
use crate::shapes::{Surf, V, v};
use crate::stuff::{self, fractal};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, phases, rgb};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

/// Mach number of a spherical shock that has come to `r`, for the distance `scale` at which it has become
/// weak: `M² = 1 + (scale/r)³`. Close in this is the law of Sedov and Taylor (`r ∝ t^(2/5)`), far out a sound
/// wave.
///
/// Terms: PH-12-032
pub(super) fn mach(r: f64, scale: f64) -> f64 {
    (1.0 + (scale / r).powi(3)).sqrt()
}

/// Radius after the time `t`, by integrating `dr/dt = c M(r)`.
///
/// Terms: PH-12-032
pub(super) fn radius(t: f64, scale: f64, sound: f64) -> f64 {
    // Start on the similarity solution `r = (5/2 c s^(3/2) t)^(2/5)`.
    let early = 1e-4 * scale / sound;
    let mut r = (2.5 * sound * scale.powf(1.5) * early.min(t.max(1e-12))).powf(0.4);
    let n = 2000;
    let span = (t - early).max(0.0);
    // Steps that grow with the time.
    let at = |i: u32| span * (f64::from(i) / f64::from(n)).powi(3);
    for i in 0..n {
        let dt = at(i + 1) - at(i);
        let half = r + 0.5 * dt * sound * mach(r, scale);
        r += dt * sound * mach(half, scale);
    }
    r
}

/// Density behind a shock over that before it (Rankine and Hugoniot, `γ = 1.4`).
///
/// Terms: PH-12-032
pub(super) fn squeeze(mach: f64) -> f64 {
    let m = mach * mach;
    2.4 * m / (0.4 * m + 2.0)
}

/// Trees of the catalogue, many of them, at the places `at` with the scale `.1`.
fn trees(cx: &Cx, at: &[(V, f64)]) -> Result<Vec<Primitive>, String> {
    let one = crate::find("tree").ok_or("tree")?;
    let parts = one.build(cx.params, &[], 0.0)?;
    let rng = Rng::new(9, 0x7EE5);
    Ok(parts
        .primitives
        .into_iter()
        .map(|p| match &p.shape {
            PrimitiveShape::Many(h) => {
                let copies = at
                    .iter()
                    .enumerate()
                    .map(|(i, &(position, scale))| HerdCopy {
                        mesh: 0,
                        rotation: upright(
                            v(0.0, 1.0, 0.0),
                            2.0 * PI * rng.uniform_f64(i as u32, 0, 0),
                        ),
                        scale,
                        position,
                    })
                    .collect();
                herd(h.meshes().to_vec(), copies, p.material.clone())
            }
            _ => p,
        })
        .collect())
}

/// Dust of soil: extinction 1/m at the density 1.
fn dust(
    field: echo_light::volume::heterogeneous::Lattice,
    extinction: f64,
    c: [f64; 3],
) -> Result<echo_light::integrator::extended::Volume, String> {
    let kept = rgb::reflectance(c);
    cloud(
        field,
        rgb::sampled(|l| extinction * (1.0 - kept.eval(l))),
        rgb::sampled(|l| extinction * kept.eval(l)),
        phases::hg(0.45)?,
    )
}

fn blast_wave(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let sound = 343.0;
    let scale = cx.get("scale");
    let ball = cx.get("ball");
    let t = cx.time.max(1e-3);
    let r = radius(t, scale, sound);
    let jump = squeeze(mach(r, scale));
    // Hills far away, a field of dry soil and grass, a line of trees and a fence.
    let land = Surf::grid(360, 200, true, |u, w| {
        let far = if w >= 1.0 {
            0.0
        } else {
            6000.0 * (0.4f64 / 6000.0).powf(w)
        };
        let (s, co) = (2.0 * PI * u).sin_cos();
        let (x, z) = (far * co, -far * s);
        let hill = smooth(130.0, 1500.0, far)
            * (150.0 + 200.0 * c.sum(v(x / 900.0, 1.0, z / 900.0) + o, 5, 1.0)).max(0.0);
        let near = 0.35 * c.sum(v(x / 28.0, 2.0, z / 28.0) + o, 4, 1.0) * smooth(4.0, 40.0, far);
        v(x, hill + near, z)
    });
    let level = |x: f64, z: f64| {
        0.35 * c.sum(v(x / 28.0, 2.0, z / 28.0) + o, 4, 1.0) * smooth(4.0, 40.0, x.hypot(z))
    };
    let mut near = land.clone();
    let mut far = land;
    let split = |s: &mut Surf, inner: bool| {
        let t = std::mem::take(&mut s.t);
        s.t = t
            .into_iter()
            .filter(|t| (s.v[t[2] as usize].x.hypot(s.v[t[2] as usize].z) < 260.0) == inner)
            .collect();
    };
    split(&mut near, true);
    split(&mut far, false);
    let spots: Vec<[f64; 2]> = near
        .v
        .iter()
        .map(|p| [p.x, p.z].map(|x| 0.5 + 0.5 * x / 260.0))
        .collect();
    let mut primitives = vec![
        pictured(
            near,
            &spots,
            [2400, 2400],
            // Dry soil with patches of dead and of green grass, and the ruts of a track.
            |a, b| {
                let (x, z) = (260.0 * (2.0 * a - 1.0), 260.0 * (2.0 * b - 1.0));
                let n = c.sum(v(x * 0.11, 0.0, z * 0.11) + o, 6, 1.0);
                let m = c.sum(v(x * 0.045, 5.0, z * 0.045) + o, 5, 1.0);
                let soil = mix([0.20, 0.145, 0.095], [0.33, 0.255, 0.175], 0.5 + 0.8 * m);
                let grass = mix([0.26, 0.22, 0.10], [0.085, 0.115, 0.035], 0.5 + 1.1 * m);
                let road = z + 0.10 * x - 28.0 + 3.0 * c.at(v(x * 0.02, 0.0, 7.0));
                let rut = smooth(0.55, 0.25, (road.abs() - 0.8).abs());
                mix(soil, grass, smooth(-0.12, 0.22, n) * (1.0 - rut))
            },
            blank(0.8, vec![fractal([0.35; 3], 5, 0.03, 961)], 0.0)?,
        )?,
        far.round(stuff::hillside(962)?)?,
    ];
    let rng = Rng::new(seed, 0xB1A5);
    let mut line: Vec<(V, f64)> = (0..150u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let x = -170.0 + 340.0 * (f64::from(i) + u(0)) / 150.0;
            let z = -95.0 - 45.0 * u(1) + 0.0012 * x * x;
            (v(x, level(x, z) - 0.1, z), 0.9 + 1.0 * u(2))
        })
        .collect();
    // Open wood on the slopes behind.
    let slope = |x: f64, z: f64| {
        let far = x.hypot(z);
        level(x, z)
            + smooth(130.0, 1500.0, far)
                * (150.0 + 200.0 * c.sum(v(x / 900.0, 1.0, z / 900.0) + o, 5, 1.0)).max(0.0)
    };
    line.extend((0..2600u32).filter_map(|i| {
        let u = |k| rng.uniform_f64(i, 5, k);
        let far = 160.0 + 900.0 * u(0).powf(0.8);
        let a = 0.55 * (2.0 * u(1) - 1.0);
        let (x, z) = (far * a.sin(), -far * a.cos());
        let clear = c.sum(v(x / 60.0, 3.0, z / 60.0) + o, 3, 1.0) < -0.15;
        (!clear).then(|| (v(x, slope(x, z) - 0.4, z), 0.8 + 1.1 * u(2)))
    }));
    primitives.extend(trees(cx, &line)?);
    let mut posts = Surf::default();
    for i in -26..=26 {
        let u = |k| rng.uniform_f64((i + 90) as u32, 1, k);
        let (x, z) = (4.0 * f64::from(i), -62.0);
        let y = level(x, z);
        posts.add(Surf::block(
            v(x - 0.06, y - 0.2, z - 0.06),
            v(x + 0.06 + 0.03 * u(0), y + 1.25 + 0.1 * u(1), z + 0.06),
            0.01,
        ));
    }
    for h in [0.55, 1.05] {
        for i in -26..26 {
            let p = |i: i32| {
                let x = 4.0 * f64::from(i);
                v(x, level(x, -62.0) + h, -61.93)
            };
            posts.add(Surf::tube(&[p(i), p(i + 1)], 6, |_| 0.035));
        }
    }
    primitives.push(posts.with(stuff::pine(0.0, 963)?)?);
    let mid = v(0.0, 0.9, 0.0);
    // Dense air just behind the front, thin air farther in. The ground mirrors the wave.
    let mut benders = Vec::new();
    let box_ = r * 1.03 + 0.6;
    let shell = tabulate(v(-box_, 0.0, -box_), v(box_, box_, box_), 116, |p| {
        let q = (p - v(0.0, 0.0, 0.0)).norm() / r;
        // The front itself is far thinner than a node.
        let front = smooth(1.004, 0.990, q);
        let behind = jump * q.powi(9).max(0.18) - 1.0;
        // n − 1 = 2.26e-4 m³/kg · ρ.
        2.26e-4 * 1.204 * (1.0 + behind * front * smooth(0.45, 0.75, q))
    })?;
    benders.push(Bender::Index {
        to_local: ToLocal {
            linear: Mat3::identity(),
            translation: v(0.0, 0.0, 0.0),
        },
        field: Arc::new(shell),
    });
    // Wind behind the front strips the ground: a low skirt of dust that is higher the longer it has blown.
    let wind = |q: f64| smooth(0.25, 0.85, q) * smooth(1.0, 0.985, q);
    let skirt = tabulate(v(-r, -0.4, -r), v(r, 0.16 * r + 1.0, r), 260, |p| {
        let q = p.x.hypot(p.z) / r;
        if q > 1.0 {
            return 0.0;
        }
        let y = p.y - level(p.x, p.z);
        let high = 0.10 + 0.10 * r * (1.0 - q).powf(0.8) * smooth(0.0, 0.5, q);
        let a = p.z.atan2(p.x);
        let n = lumps(
            v(p.x * 0.55, p.y * 0.8, p.z * 0.55) * (12.0 / r.max(6.0))
                + v(2.0 * a.cos(), 0.0, 2.0 * a.sin())
                + o,
            4,
        );
        wind(q)
            * smooth(1.0, 0.35, y / (high * (1.0 + 0.8 * n)).max(0.05))
            * smooth(-0.35, 0.9, n)
            * smooth(0.99, 0.6, q)
    })?;
    let mut volumes = vec![dust(skirt, 0.30, [0.80, 0.68, 0.50])?];
    // Fireball: grows quickly, then cools from the outside and turns to dark smoke.
    let grown = ball * (1.0 - (-t / 0.006).exp()) * (1.0 + 0.5 * t.sqrt());
    let cool = smooth(-0.01, 0.10, t);
    let hot = cx.get("temperature");
    let lift = 0.5 * 9.0 * t * t;
    let span = 1.75 * grown;
    volumes.push(burning(
        cx,
        (v(-span, 0.0, -span), v(span, 1.9 * grown + lift, span)),
        190,
        |p| {
            let q = p - mid - v(0.0, 0.25 * grown + lift, 0.0);
            let k = 2.1 / grown.max(0.3);
            let out = v(q.x, q.y * if q.y < 0.0 { 0.8 } else { 1.0 }, q.z);
            let dir = out * (1.0 / out.norm().max(1e-6));
            // Jets that shot out first stand out as fingers.
            let spikes = 0.28 * c.sum(dir * 3.1 + o, 3, 1.0);
            let lvl = 1.0 - out.norm() / (grown * (1.0 + spikes)) + 0.42 * lumps(q * k + o, 5);
            let patch = c.sum(q * (1.7 * k) + o * 1.4, 4, 1.0) - 1.05 * cool;
            let (s, kelvin) = cloud_of_fire(lvl, patch, cx.get("soot"), hot);
            // The smoke at the face is cold.
            (
                s,
                300.0 + (kelvin - 300.0) * (1.0 - 0.55 * cool * smooth(0.45, 0.0, lvl)),
            )
        },
    )?);
    Ok(Parts {
        primitives,
        volumes,
        benders,
        ..Parts::default()
    })
}

pub(super) const BLAST_WAVE: Phenomenon = Phenomenon {
    id: "blast_wave",
    label: "爆風の殻と舞い上がる土ぼこり",
    group: Group::Fire,
    terms: &["PH-12-032"],
    about: "遠くから見た爆風。衝撃波は、近くでは Sedov と Taylor の相似則、遠くでは音速に近づく速さで広がる。すぐ後ろの濃い空気が光を曲げ、背景の木立がずれて見える。土ぼこりと火の玉の形は決まった式と乱数。見た目だけを扱い、爆発の強さは距離の目安でしか表さない",
    inputs: &[
        input("scale", "爆風が弱まる距離の目安", "m", 30.0, 3.0, 300.0),
        input("ball", "火の玉の半径", "m", 3.4, 0.5, 60.0),
        input("temperature", "火の玉の温度", "K", 1900.0, 1200.0, 2600.0),
        input("soot", "すすの量", "ppm", 1.2, 0.0, 10.0),
        SEED,
    ],
    duration: Some(0.024),
    view: View::new(
        [6.0, 7.5, 128.0],
        [0.0, 8.6, 0.0],
        17.0,
        Light::Bare(34.0, 152.0),
    ),
    build: blast_wave,
};

fn dust_explosion(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let t = cx.time.max(0.0);
    let mut primitives: Vec<Primitive> = Vec::new();
    // Three silos of corrugated steel with cone roofs, a bridge above them, a lift tower.
    let (r, high) = (3.1, 11.5);
    let places = [-7.4, 0.0, 7.4];
    let steel = |k: u32| stuff::glaze([0.42, 0.43, 0.43], 0.34, k);
    for (k, x) in places.into_iter().enumerate() {
        let mut s = Surf::grid(260, 340, true, |u, w| {
            let y = high * w;
            let (sn, co) = (2.0 * PI * u).sin_cos();
            // Waves of 105 mm along the height, a seam every 1.05 m.
            let wave = 0.022 * (2.0 * PI * y / 0.24).cos();
            let seam = if (y / 1.05).fract() < 0.03 { 0.02 } else { 0.0 };
            v((r + wave + seam) * co, y, -(r + wave + seam) * sn)
        });
        for i in 0..18 {
            let (sn, co) = (2.0 * PI * f64::from(i) / 18.0).sin_cos();
            let q = v((r + 0.05) * co, 0.0, (r + 0.05) * sn);
            s.add(Surf::tube(&[q, q + v(0.0, high, 0.0)], 6, |_| 0.055));
        }
        s.map(|p| p + v(x, 0.0, 0.0));
        primitives.push(s.with(steel(971 + k as u32)?)?);
        // The roof of the middle silo has been thrown open: panels made to give way.
        let open = k == 1;
        let mut roof = Surf::default();
        for i in 0..24 {
            let (a, b) = (
                2.0 * PI * f64::from(i) / 24.0,
                2.0 * PI * f64::from(i + 1) / 24.0,
            );
            let at = |a: f64, q: f64, up: f64| {
                v(
                    q * a.cos(),
                    high + 1.75 * (1.0 - q / (r + 0.12)) + up,
                    -q * a.sin(),
                )
            };
            let gone = open && c.at(v(f64::from(i) * 0.9, 4.4, 0.0) + o) > -0.45;
            if gone {
                // Bent up around its lower edge.
                let turn = 1.9 * smooth(0.0, 0.10, t);
                let hinge = at(0.5 * (a + b), r, 0.0);
                let out = v((0.5 * (a + b)).cos(), 0.0, -(0.5 * (a + b)).sin());
                let mut leaf = Surf {
                    v: vec![
                        at(a, r + 0.12, 0.0),
                        at(b, r + 0.12, 0.0),
                        at(b, 1.5, 0.0),
                        at(a, 1.5, 0.0),
                    ],
                    ..Surf::default()
                };
                leaf.map(|p| {
                    let d = p - hinge;
                    let (inn, up) = (-d.dot(out), d.y);
                    let side = d - out * d.dot(out) - v(0.0, d.y, 0.0);
                    let (sn, co) = turn.sin_cos();
                    hinge + side - out * (inn * co - up * sn) + v(0.0, inn * sn + up * co, 0.0)
                });
                leaf.push(0, 1, 2);
                leaf.push(0, 2, 3);
                roof.add(leaf);
            } else {
                let mut leaf = Surf {
                    v: vec![
                        at(a, r + 0.12, 0.0),
                        at(b, r + 0.12, 0.0),
                        at(b, 0.35, 0.0),
                        at(a, 0.35, 0.0),
                    ],
                    ..Surf::default()
                };
                leaf.push(0, 1, 2);
                leaf.push(0, 2, 3);
                roof.add(leaf);
                let rib = [at(a, r + 0.12, 0.03), at(a, 0.35, 0.03)];
                roof.add(Surf::tube(&rib, 6, |_| 0.03));
            }
        }
        if !open {
            roof.add(Surf::lathe(
                &[(0.42, high + 1.5), (0.42, high + 1.85), (0.0, high + 1.95)],
                32,
            ));
        }
        roof.map(|p| p + v(x, 0.0, 0.0));
        primitives.push(roof.with(steel(975 + k as u32)?)?);
    }
    let mut frame = Surf::default();
    let tower = -13.2;
    for (x, z) in [(-0.9, -0.9), (0.9, -0.9), (-0.9, 0.9), (0.9, 0.9)] {
        frame.add(Surf::block(
            v(tower + x - 0.07, 0.0, z - 0.07),
            v(tower + x + 0.07, 17.0, z + 0.07),
            0.01,
        ));
    }
    for j in 0..9 {
        let y = 1.8 * f64::from(j) + 0.6;
        for (a, b) in [
            (v(-0.9, y, 0.9), v(0.9, y + 1.8, 0.9)),
            (v(0.9, y, 0.9), v(-0.9, y + 1.8, 0.9)),
            (v(0.9, y, 0.9), v(0.9, y + 1.8, -0.9)),
            (v(-0.9, y, 0.9), v(0.9, y, 0.9)),
            (v(0.9, y, 0.9), v(0.9, y, -0.9)),
        ] {
            let k = v(tower, 0.0, 0.0);
            frame.add(Surf::tube(&[a + k, b + k], 6, |_| 0.04));
        }
    }
    // Chutes from the head of the lift to the two silos beside the middle one.
    frame.add(Surf::block(
        v(tower - 1.3, 16.6, -1.2),
        v(tower + 1.3, 18.8, 1.2),
        0.03,
    ));
    frame.add(Surf::tube(
        &[v(tower + 1.0, 16.9, 0.0), v(places[0], high + 1.8, 0.0)],
        20,
        |_| 0.20,
    ));
    primitives.push(frame.with(stuff::glaze([0.28, 0.30, 0.31], 0.45, 979)?)?);
    // Low store at the right and the yard.
    let mut shed = Surf::default();
    for i in 0..60 {
        let x = 12.6 + 0.2 * f64::from(i);
        shed.add(Surf::cuboid(v(x, 0.0, -5.0), v(x + 0.12, 4.2, 2.0)));
        shed.add(Surf::cuboid(v(x + 0.12, 0.0, -5.0), v(x + 0.2, 4.2, 1.96)));
    }
    primitives.push(shed.with(stuff::glaze([0.20, 0.26, 0.24], 0.4, 980)?)?);
    primitives.push(
        Surf::block(v(12.3, 4.2, -5.4), v(24.9, 4.45, 2.4), 0.02).with(stuff::glaze(
            [0.30, 0.29, 0.28],
            0.4,
            981,
        )?)?,
    );
    let yard = Surf::heights((60.0, 60.0), (200, 200), |x, z| {
        0.05 * c.sum(v(x * 0.12, 0.0, z * 0.12), 4, 1.0) - 0.05
    });
    primitives.push(yard.round(stuff::asphalt(982)?)?);
    let land = Surf::grid(240, 120, true, |u, w| {
        let far = 5000.0 * (50.0f64 / 5000.0).powf(w);
        let (s, co) = (2.0 * PI * u).sin_cos();
        let (x, z) = (far * co, -far * s);
        v(
            x,
            smooth(200.0, 2500.0, far)
                * 60.0
                * (0.4 + c.sum(v(x / 900.0, 1.0, z / 900.0) + o, 4, 1.0)).max(0.0)
                - 0.12,
            z,
        )
    });
    primitives.push(land.round(stuff::turf(983)?)?);
    let rng = Rng::new(seed, 0xD057);
    let line: Vec<(V, f64)> = (0..46u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let x = -110.0 + 220.0 * (f64::from(i) + u(0)) / 46.0;
            (v(x, -0.2, -75.0 - 25.0 * u(1)), 0.7 + 0.7 * u(2))
        })
        .collect();
    primitives.extend(trees(cx, &line)?);
    primitives.push(dusk(cx.get("sky"), 4.0, 4500.0)?);
    // Panels of the roof that fly off.
    let mut bits = Surf::default();
    for i in 0..22u32 {
        let u = |k| rng.uniform_f64(i, 2, k);
        let a = 2.0 * PI * u(0);
        let (vx, vy) = (3.0 + 9.0 * u(1), 9.0 + 9.0 * u(2));
        let at = v(
            1.2 * a.cos() + vx * a.cos() * t,
            high + 1.0 + vy * t - 4.9 * t * t,
            1.2 * a.sin() + vx * a.sin() * t,
        );
        if at.y < 0.2 {
            continue;
        }
        let s = 0.12 + 0.30 * u(3);
        let turn = upright(v(u(4) - 0.5, u(5) - 0.5, u(6) - 0.5), 9.0 * u(7) + 6.0 * t);
        let mut plate = Surf::block(v(-s, -0.006, -0.6 * s), v(s, 0.006, 0.6 * s), 0.001);
        plate.map(|p| at + turn.mul_vec(v(p.x, p.y + 0.25 * p.x * p.x / s, p.z)));
        bits.add(plate);
    }
    if !bits.t.is_empty() {
        primitives.push(bits.with(metal("Al", 0.35)?)?);
    }
    primitives.push(
        Surf::lathe(&[(r - 0.03, 0.1), (r - 0.03, high)], 64).with(matte([0.10, 0.08, 0.06]))?,
    );
    // The burning cloud shoots up out of the opening, slows down and mushrooms; the dust that has not burnt
    // hangs around it.
    let top = 12.5 * (1.0 - (-t / 0.55).exp());
    let size = 1.6 + 3.6 * (1.0 - (-t / 0.50).exp());
    let base = high + 0.2;
    let mid = v(0.3, base + top, 0.0);
    let fade = smooth(0.7, 2.6, t);
    let shape = move |p: V, grow: f64| {
        let q = p - mid;
        let roll = v(0.0, -4.5 * t, 0.0);
        let n = lumps((p + roll) * (1.5 / size.sqrt() / 1.6) + o, 5);
        let ball = 1.0 - v(q.x, 1.10 * q.y, q.z).norm() / (size * grow);
        let s = ((p.y - base) / top.max(0.1)).clamp(0.0, 1.0);
        let width = (1.9 + (0.62 * size - 1.9) * s) * grow;
        let stem = if p.y <= mid.y {
            1.0 - p.x.hypot(p.z) / width
        } else {
            -1.0
        };
        ball.max(stem) + 0.50 * n
    };
    let span = 1.75 * size + 0.5;
    let (lo, hi) = (
        v(-span, high - 1.0, -span),
        v(span, base + top + 1.7 * size, span),
    );
    let hot = cx.get("temperature");
    let mut volumes = Vec::new();
    if t > 0.0 {
        volumes.push(burning(cx, (lo, hi), 240, |p| {
            if p.y < high + 0.6 && p.x.hypot(p.z) > r - 0.15 {
                return (0.0, 300.0);
            }
            let k = 1.0 / size.sqrt();
            let patch = c.sum((p + v(0.0, -4.5 * t, 0.0)) * (1.5 * k) + o * 1.4, 5, 1.0);
            let lvl = shape(p, 1.0);
            cloud_of_fire(lvl, patch - 1.15 * fade, cx.get("soot"), hot)
        })?);
        let veil = tabulate(lo, hi, 150, |p| {
            if p.y < high + 0.6 && p.x.hypot(p.z) > r - 0.15 {
                return 0.0;
            }
            smooth(0.0, 0.5, shape(p, 1.22)) * (0.25 + 0.75 * fade)
        })?;
        volumes.push(dust(veil, 0.9, [0.62, 0.50, 0.36])?);
    }
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const DUST_EXPLOSION: Phenomenon = Phenomenon {
    id: "dust_explosion",
    label: "穀物の貯蔵塔の粉じん爆発",
    group: Group::Fire,
    terms: &["PH-11-055", "PH-11-024"],
    about: "空気に舞った粉が一気に燃え、屋根の板を押し開けて炎が噴き上がる。事故を遠くから見た姿だけを扱い、起きる条件は計算しない。火の柱と玉の広がりは決まった式、凹凸と板の飛び方は乱数。明るさは熱い粒の熱放射",
    inputs: &[
        input("temperature", "炎の温度", "K", 1580.0, 1200.0, 2000.0),
        input("soot", "光る粒の量", "ppm", 0.35, 0.0, 5.0),
        input("sky", "夕空の明るさ", "cd/m²", 700.0, 0.0, 4000.0),
        SEED,
    ],
    duration: Some(2.4),
    view: View::new([13.0, 2.0, 46.0], [0.8, 12.3, 0.0], 40.0, Light::Void),
    build: dust_explosion,
};
