//! Flows of a laboratory made visible: vanes in a vortex, bubbles over a plate, dye in a pipe and between
//! cylinders, ribbons before a fan.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Length, Quantity};
use echo_fluid::jets_plumes::{JetPoint, integrate_jet};
use echo_fluid::rheology::{Consistency, PowerLaw, pipe_flow_power_law};
use echo_fluid::wake::blasius::{BlasiusProfile, solve};
use echo_fluid::wake::vorticity::lamb_oseen_azimuthal_velocity;
use echo_light::geometry::HerdCopy;

use super::kit::{GLYCEROL, Jar, Plane, about_y, ball, face, filled_tube, slab};
use super::tools::{light_pad, tank, text, tint};
use crate::fields::{cloud, stretched, tabulate};
use crate::gallery::{Light, View};
use crate::places::{herd, shared};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::metal;
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

/// Vortex of the circulation `gamma` whose core has the radius `core` now.
#[derive(Clone, Copy)]
struct Whirl {
    gamma: f64,
    core: f64,
}

impl Whirl {
    /// Velocity in the plane, turning from `x` to `y`.
    fn at(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        let r = x.hypot(y).max(1e-9);
        let u = lamb_oseen_azimuthal_velocity(
            Length::new(r),
            Quantity::new(self.gamma),
            Length::new(self.core),
        )
        .value();
        [-u * y / r, u * x / r]
    }

    /// How fast a cross of two vanes with arms of the length `arm` turns at `p`: the drag along the arms has no
    /// moment about the middle.
    ///
    /// Terms: PH-05-006
    fn spin(&self, p: [f64; 2], heading: f64, arm: f64) -> f64 {
        let middle = self.at(p);
        let (mut moment, mut inertia) = (0.0, 0.0);
        for k in 0..4 {
            let (s, c) = (heading + 0.5 * PI * f64::from(k)).sin_cos();
            for i in 0..8 {
                let q = arm * (f64::from(i) + 0.5) / 8.0;
                let u = self.at([p[0] + q * c, p[1] + q * s]);
                moment += q * ((u[1] - middle[1]) * c - (u[0] - middle[0]) * s);
                inertia += q * q;
            }
        }
        moment / inertia
    }
}

/// Where a float that starts at the distance `r` from the axis is after `time`, and how far it has turned.
fn drifted(start: Whirl, nu: f64, r: f64, arm: f64, time: f64) -> ([f64; 2], f64) {
    let steps = 60 + (time * 40.0) as usize;
    let dt = time / steps as f64;
    let (mut p, mut turn) = ([r, 0.0], 0.0);
    for i in 0..steps {
        let t = (i as f64 + 0.5) * dt;
        let now = Whirl {
            core: (start.core * start.core + 4.0 * nu * t).sqrt(),
            ..start
        };
        let a = now.at(p);
        let half = [p[0] + 0.5 * dt * a[0], p[1] + 0.5 * dt * a[1]];
        let u = now.at(half);
        turn += dt * now.spin(half, turn, arm);
        p = [p[0] + dt * u[0], p[1] + dt * u[1]];
    }
    (p, turn)
}

const WATER_NU: f64 = 1.004e-6;

fn vanes(cx: &Cx) -> Result<Parts, String> {
    let start = Whirl {
        gamma: 1e-4 * cx.get("circulation"),
        core: 1e-2 * cx.get("core"),
    };
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x7A4E);
    let (radius, level) = (0.17, 0.050);
    // Enamelled basin.
    let basin = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.80 * radius, 0.0),
            (radius + 0.004, 0.018),
            (radius + 0.006, 0.066),
            (radius + 0.013, 0.068),
            (radius + 0.013, 0.0705),
            (radius + 0.003, 0.0700),
            (radius, 0.062),
            (radius, 0.020),
            (0.78 * radius, 0.004),
            (0.0, 0.004),
        ],
        160,
    );
    let inside = radius - 3e-5;
    let water = Surf::lathe(
        &[
            (0.0, 0.0041),
            (0.779 * radius, 0.0041),
            (inside, 0.0201),
            (inside, level),
            (0.0, level),
        ],
        160,
    );
    let arm = 0.016;
    let (mut cork, mut white, mut red) = (Surf::default(), Surf::default(), Surf::default());
    let list = [0.0, 0.058, 0.092, 0.121, 0.143];
    let floats: Vec<[f64; 2]> = list
        .iter()
        .enumerate()
        .map(|(k, &r)| {
            let (p, turn) = drifted(start, WATER_NU, r, arm, cx.time);
            // Each float was put on its own spoke, with the red vane to the right.
            let (s, c) = (1.9 * k as f64 + 0.35).sin_cos();
            let q = [p[0] * c - p[1] * s, p[0] * s + p[1] * c];
            // From above, `x` to `y` of the flow is `x` to `−z` of the scene.
            let to = about_y(turn);
            let at = v(q[0], level, -q[1]);
            let add = |mut part: Surf, into: &mut Surf| {
                part.map(|p| to.mul_vec(p) + at);
                into.add(part);
            };
            add(
                Surf::lathe(
                    &[
                        (0.0, -0.0022),
                        (0.0078, -0.0022),
                        (0.0082, -0.0018),
                        (0.0082, 0.0022),
                        (0.0078, 0.0026),
                        (0.0, 0.0026),
                    ],
                    40,
                ),
                &mut cork,
            );
            let thick = 0.0005;
            for (lo, hi, paint) in [
                ([0.0006, -0.0085, -thick], [arm, 0.009, thick], true),
                ([-arm, -0.0085, -thick], [-0.0006, 0.009, thick], false),
                ([-thick, -0.0085, -arm], [thick, 0.009, arm], false),
            ] {
                add(
                    slab(lo, hi, 0.0001),
                    if paint { &mut red } else { &mut white },
                );
            }
            q
        })
        .collect();
    // Ground pepper on the water moves with it.
    let dot = shared(ball(v(0.0, 0.0, 0.0), 1.0, 6), true)?;
    let grains: Vec<HerdCopy> = (0..2600u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let r = 0.97 * radius * u(0).sqrt();
            let (p, _) = drifted(start, WATER_NU, r, arm, cx.time * u(2).min(0.01));
            let (s, c) = (2.0 * PI * u(1)).sin_cos();
            let q = [p[0] * c - p[1] * s, p[0] * s + p[1] * c];
            floats
                .iter()
                .all(|f| (f[0] - q[0]).hypot(f[1] - q[1]) > 0.0085)
                .then(|| HerdCopy {
                    mesh: 0,
                    rotation: about_y(0.0),
                    scale: 2.2e-4 + 2.6e-4 * u(3).powi(3),
                    position: v(q[0], level, -q[1]),
                })
        })
        .collect();
    Ok(vec![
        basin.round(stuff::glaze([0.50, 0.60, 0.64], 0.05, 5101)?)?,
        // Its face, over the pale floor of the basin that shows through.
        water.with(super::common::water(
            rgb::reflectance([0.34, 0.47, 0.51]),
            0.05,
            1.5e-5,
            0.0,
            5106,
        )?)?,
        cork.with(stuff::wood(
            [0.55, 0.38, 0.22],
            [0.33, 0.2, 0.1],
            0.0,
            5102,
        )?)?,
        white.with(stuff::glaze([0.82, 0.82, 0.80], 0.2, 5103)?)?,
        red.with(stuff::glaze([0.70, 0.04, 0.03], 0.2, 5104)?)?,
        herd(
            vec![dot],
            grains,
            stuff::glaze([0.05, 0.035, 0.025], 0.5, 5105)?,
        ),
    ]
    .into())
}

/// Laminar layer on a plate in water: speed `(u, w)` at the distance `x` from the edge and `y` from the plate.
///
/// Terms: PH-05-008
fn layer(p: &BlasiusProfile, speed: f64, nu: f64, x: f64, y: f64) -> (f64, f64) {
    let eta = y * (speed / (nu * x)).sqrt();
    let last = p.eta.len() - 1;
    let q = (eta / p.eta[1]).min(last as f64);
    let i = (q as usize).min(last - 1);
    let t = q - i as f64;
    let mix = |a: &[f64]| a[i] + (a[i + 1] - a[i]) * t;
    let (f, fp) = (mix(&p.f), mix(&p.fp));
    // Beyond the table the stream is even: η f′ − f keeps its last value.
    let rest = if eta > p.eta[last] {
        p.eta[last] * p.fp[last] - p.f[last]
    } else {
        eta * fp - f
    };
    (speed * fp, 0.5 * (nu * speed / x).sqrt() * rest)
}

/// Place after `age` of a bubble that left the wire at `(x, y)`.
fn carried(p: &BlasiusProfile, speed: f64, (x, y): (f64, f64), age: f64) -> (f64, f64) {
    let steps = 24 + (age * 20.0) as usize;
    let dt = age / steps as f64;
    let mut q = (x, y);
    for _ in 0..steps {
        let a = layer(p, speed, WATER_NU, q.0, q.1);
        let b = layer(
            p,
            speed,
            WATER_NU,
            q.0 + 0.5 * dt * a.0,
            q.1 + 0.5 * dt * a.1,
        );
        q = (q.0 + dt * b.0, q.1 + dt * b.1);
    }
    q
}

fn plate(cx: &Cx) -> Result<Parts, String> {
    let speed = 1e-2 * cx.get("speed");
    let period = cx.get("period");
    let wire = 1e-2 * cx.get("wire");
    let seed = cx.count("seed") as u64;
    let profile = solve(10.0, 2000);
    let (long, tall) = (0.150, 0.062);
    let floor = 0.034;
    let fine = 2.5e-4;
    let mut sheet = Plane::new([wire - 0.002, 0.0], [wire + long, tall], fine);
    // The current through the wire is on for a third of each period.
    let (rows, ages) = (520, 14);
    let first = (cx.time / period).fract() * period;
    let last = long / (0.02 * speed);
    let mut k = 0;
    loop {
        let begun = first + f64::from(k) * period;
        k += 1;
        if begun > last.min(60.0 * period) {
            break;
        }
        for r in 0..rows {
            let y = tall * ((f64::from(r) + 0.5) / f64::from(rows)).powf(1.5);
            let share = 1.5 * (y / tall).powf(1.0 / 3.0);
            for a in 0..ages {
                let age = begun - (f64::from(a) + 0.5) / f64::from(ages) * period / 3.0;
                if age <= 0.0 {
                    continue;
                }
                let q = carried(&profile, speed, (wire, y), age);
                // Bubbles come off the wire unevenly.
                let lump = 1.0 + 0.55 * noise(seed, v(y * 2400.0, begun * 3.0, 0.0), 3);
                sheet.splat(q.0, q.1, share * lump.max(0.0));
                if q.0 > wire + long {
                    break;
                }
            }
        }
    }
    // Amount per cell where the stream is even, as 1.
    let even = f64::from(rows) / (tall / fine) * f64::from(ages) / (speed * period / 3.0 / fine);
    sheet.values.iter_mut().for_each(|x| *x /= even);
    let left = -0.052;
    let shift = left - wire;
    // Hydrogen bubbles of about the width of the wire, 0.05 mm, in a sheet 0.4 mm thick.
    let half = 4e-4;
    let volume = stretched(
        (
            v(left - 0.002, floor, -half),
            v(left + long, floor + tall, half),
        ),
        [610, 250, 5],
        |p| sheet.at(p.x - shift, p.y - floor) * (1.0 - (p.z / half).powi(2)),
        flat(0.0),
        flat(cx.get("bubbles")),
        phases::hg(0.3)?,
    )?;
    let (lo, hi) = (v(-0.16, 0.006, -0.05), v(0.16, 0.135, 0.05));
    let mut parts = tank(lo, hi, 0.006, 0.122)?;
    // Plate of black acrylic with a sharp edge upstream, out of the picture, on two feet.
    let mut board = slab(
        [-0.155, floor - 0.006, -0.046],
        [0.155, floor, 0.046],
        0.0004,
    );
    for x in [-0.13, 0.13] {
        board.add(slab(
            [x - 0.004, 0.0062, -0.04],
            [x + 0.004, floor - 0.0062, 0.04],
            0.0004,
        ));
    }
    parts.push(board.with(stuff::glaze([0.012, 0.012, 0.013], 0.04, 5111)?)?);
    let wires = Surf::tube(&[v(left, floor, 0.0), v(left, 0.16, 0.0)], 12, |_| 6e-5);
    parts.push(wires.with(metal("Fe", 0.2)?)?);
    let arm = Surf::tube(
        &[
            v(left, 0.16, 0.0),
            v(left - 0.02, 0.165, -0.02),
            v(left - 0.02, 0.165, -0.09),
        ],
        14,
        |_| 0.0012,
    );
    parts.push(arm.round(metal("Cu", 0.15)?)?);
    // Black cloth behind the tank.
    parts.push(
        slab([-0.4, 0.0, -0.13], [0.4, 0.4, -0.125], 0.001)
            .with(stuff::velvet([0.012, 0.012, 0.014], 5112)?)?,
    );
    Ok(Parts {
        primitives: parts,
        volumes: vec![volume],
        ..Parts::default()
    })
}

const PIPE: f64 = 8e-3;
const GLYCEROL_DENSITY: f64 = 1250.0;

/// Mean speed (m/s) in the pipe under the pressure gradient `g` (Pa/m).
///
/// Terms: PH-05-028
fn pumped(viscosity: f64, g: f64) -> Result<f64, String> {
    let law = PowerLaw {
        consistency: Consistency::new(viscosity),
        exponent: 1.0,
    };
    let q = pipe_flow_power_law(&law, Quantity::new(g), Length::new(PIPE)).map_err(text)?;
    Ok(q.value() / (PI * PIPE * PIPE))
}

fn pipe(cx: &Cx) -> Result<Parts, String> {
    let gradient = cx.get("gradient");
    let mean = pumped(cx.get("viscosity"), gradient)?;
    let g = cx.si("env.planet.surface_gravity")?;
    let (long, y) = (0.46, 0.060);
    let (a, b) = (v(-0.5 * long, y, 0.0), v(0.5 * long, y, 0.0));
    let wall = 1.5e-3;
    let mut parts = filled_tube(a, b, PIPE, wall, GLYCEROL)?;
    // Open tubes show the pressure: it falls evenly along the pipe and is that of the air at its end.
    let outlet = 0.29;
    let mut collars = Surf::default();
    for k in 0..5 {
        let x = -0.16 + 0.08 * f64::from(k);
        let high = gradient * (outlet - x) / (GLYCEROL_DENSITY * g);
        let foot = y + PIPE + wall + 0.004;
        let top = 0.225;
        let r = 2.2e-3;
        let level = (y + high).min(top - 0.005);
        // Glass around the column up to its level, and empty above it.
        let mut shell = Surf::lathe(
            &[
                (0.0, foot),
                (r + 1e-3, foot),
                (r + 1e-3, top),
                (r, top),
                (r, level),
            ],
            40,
        );
        let mut column = Surf::lathe(&[(0.0, foot + 2e-4), (r, foot + 2e-4), (r, level)], 40);
        let mut lid = Surf::lathe(
            &[
                (r, level),
                (0.7 * r, level - 7e-4),
                (0.35 * r, level - 1.1e-3),
                (0.0, level - 1.2e-3),
            ],
            40,
        );
        for s in [&mut shell, &mut column, &mut lid] {
            s.map(|p| p + v(x, 0.0, 0.0));
        }
        // A little dye in the columns, as is usual.
        let dye = tint([0.80, 0.12, 0.05], 0.004);
        parts.push(shell.round(face(super::kit::GLASS, None, |_| 0.0)?)?);
        parts.push(column.with(face(GLYCEROL, Some(super::kit::GLASS), &dye)?)?);
        parts.push(lid.round(face(GLYCEROL, None, &dye)?)?);
        let mut collar = Surf::lathe(
            &[
                (0.0, y + PIPE + 0.2 * wall),
                (0.0052, y + PIPE + 0.2 * wall),
                (0.0052, foot + 0.007),
                (r + 1.05e-3, foot + 0.007),
                (r + 1.05e-3, foot - 1e-4),
                (0.0, foot - 1e-4),
            ],
            40,
        );
        collar.map(|p| p + v(x, 0.0, 0.0));
        collars.add(collar);
    }
    for x in [a.x, b.x] {
        collars.add(Surf::tube(
            &[v(x - 0.014, y, 0.0), v(x + 0.014, y, 0.0)],
            48,
            |_| PIPE + wall + 0.003,
        ));
    }
    parts.push(collars.with(stuff::glaze([0.03, 0.03, 0.032], 0.3, 5121)?)?);
    // Hoses to the pump.
    let mut hoses = Surf::default();
    for s in [-1.0, 1.0] {
        let path: Vec<V> = (0..=40)
            .map(|i| {
                let t = f64::from(i) / 40.0;
                v(
                    s * (0.5 * long + 0.012 + 0.16 * t),
                    y - (y - 0.007) * (3.0 * t * t - 2.0 * t * t * t),
                    -0.10 * t * t,
                )
            })
            .collect();
        hoses.add(Surf::tube(&path, 24, |_| 0.007));
    }
    parts.push(hoses.round(stuff::glaze([0.62, 0.58, 0.48], 0.25, 5122)?)?);
    // Wooden stands.
    let mut stands = Surf::default();
    for x in [-0.12, 0.12] {
        stands.add(slab(
            [x - 0.008, 0.0, -0.03],
            [x + 0.008, y - PIPE - wall, 0.03],
            0.001,
        ));
        for z in [-1.0, 1.0] {
            stands.add(slab(
                [
                    x - 0.008,
                    y - PIPE - wall,
                    z * (PIPE + wall + 0.003) - 0.0028,
                ],
                [x + 0.008, y + 0.003, z * (PIPE + wall + 0.003) + 0.0028],
                0.0006,
            ));
        }
    }
    parts.push(stands.with(stuff::pine(0.3, 5123)?)?);
    // Board behind the pipe, painted white.
    parts.push(
        slab([-0.29, 0.0, -0.062], [0.29, 0.25, -0.055], 0.001).with(stuff::glaze(
            [0.80, 0.80, 0.77],
            0.35,
            5124,
        )?)?,
    );
    // Dyed liquid came in at the left all at once: each circle of the front runs at its own speed.
    let tip = 2.0 * mean * cx.time;
    let start = -0.215;
    let end = (start + tip + 0.01).min(0.5 * long);
    let volume = stretched(
        (v(-0.5 * long, y - PIPE, -PIPE), v(end, y + PIPE, PIPE)),
        [600, 49, 49],
        |p| {
            let r2 = ((p.y - y).powi(2) + p.z * p.z) / (PIPE * PIPE);
            if r2 > 1.0 {
                return 0.0;
            }
            let edge = start + tip * (1.0 - r2);
            ((edge - p.x) / 1.2e-3 + 0.5).clamp(0.0, 1.0)
        },
        rgb::sampled(tint([0.02, 0.10, 0.55], 0.008)),
        flat(0.0),
        phases::hg(0.0)?,
    )?;
    Ok(Parts {
        primitives: parts,
        volumes: vec![volume],
        ..Parts::default()
    })
}

/// Inner and outer radius of the gap between the cylinders, m.
const GAP: (f64, f64) = (0.024, 0.038);

/// Share of the turn of the inner cylinder that the liquid at `r` has made when creeping flow fills the gap:
/// the moment `r³ dω/dr` is the same everywhere.
///
/// Terms: PH-05-049
fn share(r: f64) -> f64 {
    let (a, b) = GAP;
    (a * a / (r * r)) * (b * b - r * r) / (b * b - a * a)
}

/// Turns of the crank at `time`: forth for one half of the course and back for the other.
fn crank(time: f64, turns: f64, half: f64) -> f64 {
    let t = (time / half).clamp(0.0, 2.0);
    turns * if t < 1.0 { t } else { 2.0 - t }
}

fn unmixing(cx: &Cx) -> Result<Parts, String> {
    let turns = crank(cx.time, cx.get("turns"), 12.0);
    let (a, b) = GAP;
    let (base, level, wall) = (0.006, 0.108, 0.003);
    let jar = Jar {
        inner: b,
        wall,
        base,
        tall: 0.120,
        level,
        n: GLYCEROL,
    };
    let mut parts = jar.build(|_| 0.0)?;
    // The inner cylinder: white plastic with a black line, on the axle of the crank.
    let turned = about_y(2.0 * PI * turns);
    let mut rod = Surf::lathe(
        &[
            (0.0, base + 0.002),
            (a - 0.001, base + 0.002),
            (a, base + 0.003),
            (a, 0.129),
            (a - 0.001, 0.130),
            (0.0, 0.130),
        ],
        128,
    );
    rod.map(|p| turned.mul_vec(p));
    parts.push(rod.round(stuff::glaze([0.80, 0.80, 0.78], 0.15, 5131)?)?);
    let mut crank = Surf::tube(&[v(0.0, 0.13, 0.0), v(0.0, 0.152, 0.0)], 24, |_| 0.003);
    crank.add(Surf::tube(
        &[v(-0.004, 0.152, 0.0), v(0.045, 0.152, 0.0)],
        24,
        |_| 0.003,
    ));
    crank.map(|p| turned.mul_vec(p));
    parts.push(crank.round(metal("Cr", 0.12)?)?);
    let mut knob = Surf::lathe(
        &[
            (0.0, 0.150),
            (0.005, 0.150),
            (0.0065, 0.158),
            (0.0065, 0.176),
            (0.004, 0.181),
            (0.0, 0.182),
        ],
        40,
    );
    knob.map(|p| turned.mul_vec(p + v(0.042, 0.0, 0.0)));
    parts.push(knob.round(stuff::walnut(0.7, 5132)?)?);
    parts.push(light_pad(v(-0.12, 0.0, -0.095), v(0.12, 0.20, -0.088))?);
    // Three drops of dyed glycerol, put in with a syringe.
    let middle = 0.5 * (a + b);
    let drop = 0.5e-3 * cx.get("drop");
    let n = 2.0 * PI * turns;
    let mut volumes = Vec::new();
    for (k, (angle, y, colour)) in [
        (1.95, 0.083, [0.75, 0.03, 0.04]),
        (1.57, 0.060, [0.03, 0.45, 0.10]),
        (1.19, 0.037, [0.03, 0.12, 0.70]),
    ]
    .into_iter()
    .enumerate()
    {
        let (s, c): (f64, f64) = f64::sin_cos(angle);
        let at = [middle * c, middle * s];
        let field = tabulate(
            v(-b, y - drop - 1e-3, -b),
            v(b, y + drop + 1e-3, b),
            300,
            |p| {
                let r = p.x.hypot(p.z);
                if r <= a || r >= b {
                    return 0.0;
                }
                // Back to where this liquid was at the start: from above, the crank goes from x to −z.
                let back = p.z.atan2(p.x) + n * share(r);
                let (s, c) = back.sin_cos();
                let q = v(r * c - at[0], p.y - y, r * s - at[1]);
                let wobble = 1.0 + 0.08 * noise(77 + k as u64, q * 300.0, 2);
                ((drop * wobble - q.norm()) / 5e-4 + 0.5).clamp(0.0, 1.0)
            },
        )?;
        volumes.push(cloud(
            field,
            rgb::sampled(tint(colour, 0.0016)),
            flat(0.0),
            phases::hg(0.0)?,
        )?);
    }
    Ok(Parts {
        primitives: parts,
        volumes,
        ..Parts::default()
    })
}

/// Speed of the air `x` metres in front of a fan, `r` from the axis.
///
/// Terms: PH-05-031
fn breeze(jet: &[JetPoint], x: f64, r: f64) -> f64 {
    let k = jet.partition_point(|p| p.x < x).clamp(1, jet.len() - 1);
    let (a, b) = (&jet[k - 1], &jet[k]);
    let t = ((x - a.x) / (b.x - a.x)).clamp(0.0, 1.0);
    let (wide, w) = (
        a.half_width + (b.half_width - a.half_width) * t,
        a.center_speed + (b.center_speed - a.center_speed) * t,
    );
    // Even over the blades, with a blurred edge.
    w / (1.0 + ((r - wide) / (0.12 * wide)).exp())
}

/// Angle of a ribbon of `weight` (N/m²) below the level in the wind `u`: its weight across the ribbon is held by
/// the drag on the slant, `½ ρ u² C sin² φ = weight cos φ`.
fn droop(u: f64, weight: f64, density: f64) -> f64 {
    let push = 0.5 * density * u * u * 1.2;
    let (mut lo, mut hi) = (0.0, 0.5 * PI);
    for _ in 0..50 {
        let mid: f64 = 0.5 * (lo + hi);
        if push * mid.sin().powi(2) < weight * mid.cos() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn fan(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let density = cx.si("fluid.jets_plumes.jet_density")?;
    let speed = cx.get("speed");
    let (radius, y) = (0.095, 0.155);
    let alpha = cx.si("fluid.jets_plumes.entrainment_coefficient")?;
    let flux = density * PI * radius * radius * speed * speed;
    let jet = integrate_jet(flux, density, alpha, 0.0, radius, 1.2, 240).map_err(text)?;
    let seed = cx.count("seed") as u64;
    let place = v(0.0, y, 0.0);
    // The fan blows towards +x; its cage of wire.
    let mut cage = Surf::default();
    for (x, r) in [
        (0.018, 1.0),
        (-0.034, 1.0),
        (0.026, 0.62),
        (0.028, 0.25),
        (0.024, 0.82),
        (0.0275, 0.43),
    ] {
        let rr = (radius + 0.012) * r;
        let path: Vec<V> = (0..=96)
            .map(|i| {
                let (s, c) = (2.0 * PI * f64::from(i) / 96.0).sin_cos();
                place + v(x, rr * c, rr * s)
            })
            .collect();
        cage.add(Surf::tube(
            &path,
            8,
            |_| if r == 1.0 { 0.0018 } else { 0.0009 },
        ));
    }
    for i in 0..36 {
        let (s, c) = (2.0 * PI * f64::from(i) / 36.0).sin_cos();
        let path: Vec<V> = (0..=24)
            .map(|k| {
                let t = f64::from(k) / 24.0;
                // From the hub in front, over the rim, to the hub at the back.
                let (x, r) = if t < 0.4 {
                    let q = t / 0.4;
                    (0.028 - 0.010 * q * q, 0.14 + 0.86 * q)
                } else if t < 0.6 {
                    (0.018 - 0.052 * (t - 0.4) / 0.2, 1.0)
                } else {
                    let q = (t - 0.6) / 0.4;
                    (-0.034 - 0.016 * q, 1.0 - 0.7 * q)
                };
                place + v(x, (radius + 0.012) * r * c, (radius + 0.012) * r * s)
            })
            .collect();
        cage.add(Surf::tube(&path, 6, |_| 0.0008));
    }
    // Blades: they turn 25 times a second and the shutter of a camera is short.
    let mut blades = Surf::default();
    let turn = 2.0 * PI * 25.0 * cx.time;
    for b in 0..4 {
        let at = turn + 0.5 * PI * f64::from(b);
        let mut s = Surf::grid(20, 16, false, |p, q| {
            let r = 0.018 + (radius - 0.018) * q;
            let wide = 1.1 - 0.35 * q;
            let a = at + wide * (p - 0.5) + 0.35 * q;
            // Pitch that throws the air back at the same speed all over.
            let x = -0.012 + 0.020 * (0.5 - p) + 0.004 * (PI * p).sin();
            place + v(x, r * a.cos(), r * a.sin())
        });
        let back: Vec<V> = s.v.iter().map(|p| *p - v(0.0012, 0.0, 0.0)).collect();
        let n = s.v.len() as u32;
        let t = s.t.clone();
        s.v.extend(back);
        s.t.extend(t.iter().map(|&[a, b, c]| [a + n, c + n, b + n]));
        blades.add(s);
    }
    let mut body = Surf::tube(
        &[
            place - v(0.085, 0.0, 0.0),
            place - v(0.080, 0.0, 0.0),
            place - v(0.036, 0.0, 0.0),
            place + v(0.004, 0.0, 0.0),
        ],
        48,
        |i| [0.020, 0.032, 0.036, 0.018][i],
    );
    body.add(Surf::tube(
        &[place + v(0.0262, 0.0, 0.0), place + v(0.031, 0.0, 0.0)],
        40,
        |i| [0.016, 0.0135][i],
    ));
    let mut leg = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.074, 0.0),
            (0.076, 0.006),
            (0.060, 0.016),
            (0.016, 0.026),
            (0.011, 0.040),
            (0.011, y - 0.02),
            (0.0, y - 0.02),
        ],
        72,
    );
    leg.map(|p| p - v(0.055, 0.0, 0.0));
    body.add(leg);
    // Ribbons tied to the front of the cage.
    let weight = 1e-3 * cx.get("paper") * g;
    let long = 0.30;
    let colours = [[0.72, 0.05, 0.04], [0.85, 0.55, 0.04], [0.05, 0.28, 0.62]];
    let mut ribbons = vec![Surf::default(); 3];
    for k in 0..7u32 {
        let q = f64::from(k) / 6.0 - 0.5;
        let (z, up) = (1.45 * q * radius, 0.55 * radius * (1.0 - (2.4 * q).powi(2)));
        let foot = place + v(0.030, up, z);
        let n = 90;
        let step = long / f64::from(n);
        let mut p = foot;
        let mut path = Vec::new();
        for i in 0..=n {
            let s = f64::from(i) * step;
            let r = (p.y - y).hypot(p.z);
            let u = breeze(&jet, p.x.max(0.0), r);
            let down = droop(u, weight, density);
            // Waves run along a flag at about half the wind, longer than a tenth of it; their height is a
            // representative value.
            let wave = 0.12;
            let phase = 2.0 * PI * (s - 0.5 * speed * cx.time) / wave + 1.9 * f64::from(k);
            let grow = (s / long).powf(0.8)
                * (1.0 + 0.4 * noise(seed + 9, v(f64::from(k), s * 9.0, cx.time * 6.0), 2));
            let sway = 0.42 * grow * phase.cos();
            let twist = 0.9
                * grow
                * noise(
                    seed + 3,
                    v(3.0 * f64::from(k), s * 14.0 - 2.0 * cx.time, 0.0),
                    2,
                );
            path.push((p, twist));
            // The air of the jet spreads and takes the ribbon along.
            let out = v(0.0, p.y - y, p.z) * (2.0 * alpha / radius);
            let d = v(down.cos(), -down.sin() + sway * down.cos(), 0.35 * sway) + out;
            p = p + d.normalized() * step;
        }
        let wide = 0.0045;
        let band = Surf::grid(path.len() - 1, 2, false, |a, b| {
            let i = (a * (path.len() - 1) as f64).round() as usize;
            let (p, twist) = path[i];
            p + v(0.0, twist.sin(), twist.cos()) * (wide * (2.0 * b - 1.0))
        });
        ribbons[k as usize % 3].add(band);
    }
    let mut parts = vec![
        cage.round(metal("Cr", 0.08)?)?,
        blades.round(stuff::glaze([0.10, 0.22, 0.24], 0.12, 5141)?)?,
        body.round(stuff::glaze([0.70, 0.71, 0.66], 0.12, 5142)?)?,
    ];
    for (s, c) in ribbons.into_iter().zip(colours) {
        parts.push(s.round(stuff::leaf_of_paper(c, 5143)?)?);
    }
    Ok(parts.into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(super) const VANES: Phenomenon = Phenomenon {
    id: "vorticity_vanes",
    label: "渦に浮かべた羽根",
    group: Group::Water,
    terms: &["PH-05-006"],
    about: "渦の水に、十字の羽根をつけたコルクを浮かべる。渦度のある中心では羽根が自転し、外側では回りながらも赤い羽根の向きがほとんど変わらない。渦の形は粘性で広がる渦の式で、羽根の回転は四枚の羽根が受ける力の釣り合いから求める。水面のくぼみ（0.1 mm 未満）、羽根が流れを乱すこと、器の壁の影響は入れない。水は底の淡い色を持つ面として描き、深さは見せない。水に浮く胡椒の位置は乱数",
    inputs: &[
        input("circulation", "循環", "cm²/s", 60.0, 0.0, 400.0),
        input("core", "渦の芯の半径", "cm", 3.0, 0.5, 10.0),
        SEED,
    ],
    duration: Some(12.0),
    view: View::new([0.0, 0.36, 0.24], [0.0, 0.035, 0.012], 38.0, Light::Studio),
    build: vanes,
};

pub(super) const PLATE: Phenomenon = Phenomenon {
    id: "bubble_timelines",
    label: "板の上の境界層を見せる水素の泡",
    group: Group::Water,
    terms: &["PH-05-008", "PH-05-013"],
    about: "水の流れの中に立てた細い針金に電流を断続して流し、水素の泡の帯を作る。帯は流れに乗り、板の近くで遅れて曲がる。速さは平板の境界層の式（ブラジウス）で、帯の面積は流されても変わらない。針金の後ろの乱れと泡が浮く速さは入れない。泡の濃さは見やすい代表値、泡のむらは乱数",
    inputs: &[
        input("speed", "水の速さ", "cm/s", 5.0, 1.0, 20.0),
        input("period", "泡の帯の間隔", "s", 0.36, 0.05, 2.0),
        input("wire", "板の前の端から針金まで", "cm", 25.0, 2.0, 100.0),
        input("bubbles", "泡の濃さ", "1/m", 900.0, 10.0, 5000.0),
        SEED,
    ],
    duration: Some(3.0),
    view: View::new(
        [0.012, 0.083, 0.30],
        [0.012, 0.064, 0.0],
        16.5,
        Light::Studio,
    ),
    build: plate,
};

pub(super) const PIPE_FLOW: Phenomenon = Phenomenon {
    id: "pipe_front",
    label: "管を流れる色水と圧力の柱",
    group: Group::Water,
    terms: &["PH-05-028"],
    about: "ポンプが押すグリセリンの管。立てた細い管の液面は下流ほど低く、圧力がまっすぐ下がることを示す。青い色の先は放物面になり、中央は平均の二倍の速さで進む。流量はポアズイユの式。染料の広がりと入口の助走は入れない",
    inputs: &[
        input("gradient", "圧力の勾配", "Pa/m", 2800.0, 0.0, 4500.0),
        input("viscosity", "粘度", "Pa·s", 0.9, 0.2, 5.0),
    ],
    duration: Some(10.0),
    view: View::new([0.03, 0.15, 0.56], [0.0, 0.10, 0.0], 27.0, Light::Studio),
    build: pipe,
};

pub(super) const UNMIXING: Phenomenon = Phenomenon {
    id: "unmixing_dye",
    label: "逆に回すと戻る染料",
    group: Group::Water,
    terms: &["PH-05-049"],
    about: "二重の円筒の間のグリセリンに染料を三滴入れ、内側を回すと薄い帯に引き伸ばされ、同じだけ逆に回すと元の滴に戻る。とてもゆっくりな粘る流れの式で、時刻の前半は順に、後半は逆に回す。染料の広がりと、上下の端の影響は入れない",
    inputs: &[
        input("turns", "回す数", "回", 4.0, 0.0, 10.0),
        input("drop", "滴の直径", "mm", 9.0, 3.0, 12.0),
    ],
    duration: Some(24.0),
    view: View::new([0.06, 0.15, 0.36], [0.0, 0.082, 0.0], 24.0, Light::Studio),
    build: unmixing,
};

pub(super) const FAN: Phenomenon = Phenomenon {
    id: "fan_ribbons",
    label: "扇風機になびくリボン",
    group: Group::Air,
    terms: &["PH-05-031"],
    about: "扇風機が作る流れの中のリボン。風は羽根から離れるほど周りの空気を引き込んで広がり遅くなる（噴流の式）。リボンの傾きは重さと風の力の釣り合いから求める。リボンの波の大きさと長さは代表値、ねじれは乱数。羽根は速いシャッターで止まって見える",
    inputs: &[
        input("speed", "風の速さ", "m/s", 4.0, 0.0, 8.0),
        input("paper", "リボンの重さ", "g/m²", 40.0, 10.0, 200.0),
        SEED,
    ],
    duration: Some(1.0),
    view: View::new([0.50, 0.27, 0.62], [0.10, 0.135, 0.0], 32.0, Light::Studio),
    build: fan,
};

#[cfg(test)]
mod tests {
    use super::*;
    use echo_fluid::wake::vorticity::lamb_oseen_vorticity;

    /// A small float turns at half the vorticity, which is nothing far from the core.
    #[test]
    fn vanes_turn_at_half_the_vorticity() {
        let w = Whirl {
            gamma: 6e-3,
            core: 0.03,
        };
        for r in [0.0, 0.01, 0.03, 0.12] {
            let want = 0.5
                * lamb_oseen_vorticity(Length::new(r), Quantity::new(w.gamma), Length::new(w.core))
                    .value();
            let got = w.spin([r, 0.0], 0.3, 1e-4);
            assert!((got - want).abs() < 1e-3 * 1.1, "{r}: {got} {want}");
        }
        // One turn around the axis at 12 cm leaves the heading; a stiff disk would have turned with it.
        let (p, turn) = drifted(
            w,
            0.0,
            0.12,
            1e-3,
            2.0 * PI * 0.12 / (6e-3 / (2.0 * PI * 0.12)),
        );
        assert!((p[0] - 0.12).hypot(p[1]) < 2e-3, "{p:?}");
        assert!(turn.abs() < 1e-3, "{turn}");
    }

    /// Blasius: the stream is moved outwards by 1.7208 √(νx/U) (Schlichting).
    #[test]
    fn the_layer_pushes_the_stream_out() {
        let p = solve(10.0, 2000);
        let (u, x) = (0.05, 0.25);
        let unit = (WATER_NU * x / u).sqrt();
        let n = 4000;
        let dy = 10.0 * unit / f64::from(n);
        let lost: f64 = (0..n)
            .map(|i| (1.0 - layer(&p, u, WATER_NU, x, (f64::from(i) + 0.5) * dy).0 / u) * dy)
            .sum();
        assert!((lost / unit - 1.7208).abs() < 2e-3, "{}", lost / unit);
        // Water keeps its volume: ∂u/∂x + ∂w/∂y = 0.
        let e = 1e-6;
        for y in [0.5 * unit, 2.0 * unit, 4.0 * unit] {
            let dudx = (layer(&p, u, WATER_NU, x + 1e3 * e, y).0
                - layer(&p, u, WATER_NU, x - 1e3 * e, y).0)
                / (2e3 * e);
            let dwdy = (layer(&p, u, WATER_NU, x, y + 10.0 * e).1
                - layer(&p, u, WATER_NU, x, y - 10.0 * e).1)
                / (20.0 * e);
            assert!((dudx + dwdy).abs() < 0.02 * dudx.abs(), "{dudx} {dwdy}");
        }
    }

    /// Hagen and Poiseuille: `G a² / 8 μ`.
    #[test]
    fn the_pipe_follows_poiseuille() {
        let u = pumped(0.9, 2000.0).unwrap();
        assert!((u / (2000.0 * 64e-6 / (8.0 * 0.9)) - 1.0).abs() < 1e-9);
        // Creeping: no turbulence.
        assert!(GLYCEROL_DENSITY * u * 2.0 * PIPE / 0.9 < 1.0);
    }

    /// The moment on every cylinder of liquid is the same, and going back undoes going forth.
    #[test]
    fn creeping_flow_runs_backwards() {
        let e = 1e-6;
        let moment = |r: f64| r.powi(3) * (share(r + e) - share(r - e)) / (2.0 * e);
        for r in [0.026, 0.031, 0.036] {
            assert!((moment(r) / moment(0.03) - 1.0).abs() < 1e-6);
        }
        assert!((share(GAP.0) - 1.0).abs() < 1e-12 && share(GAP.1).abs() < 1e-12);
        assert!((crank(6.0, 4.0, 12.0) - crank(18.0, 4.0, 12.0)).abs() < 1e-12);
        assert_eq!(crank(24.0, 4.0, 12.0), 0.0);
    }

    /// The momentum of the wind stays: its speed falls as its width grows.
    #[test]
    fn the_wind_of_a_fan_keeps_its_momentum() {
        let jet = integrate_jet(1.0, 1.2, 0.083, 0.0, 0.1, 1.0, 200).unwrap();
        let m = |p: &JetPoint| p.half_width * p.center_speed;
        assert!((m(&jet[0]) / m(&jet[200]) - 1.0).abs() < 1e-3);
        // Hanging without wind, level in a gale.
        assert!(droop(0.0, 0.4, 1.2) > 1.5 && droop(40.0, 0.4, 1.2) < 0.05);
    }
}
