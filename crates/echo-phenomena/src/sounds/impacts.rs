//! Things that hit, break and rub.
//!
//! Terms: PH-17-043, PH-17-023, PH-17-042, PH-04-057

use std::f64::consts::PI;

use echo_acoustics::structure_sound::shedding_frequency;
use echo_continuum::granular::hertz_contact_time;
use echo_core::rng::Rng;
use echo_core::units::{
    Acceleration, Dimensionless, Length, Mass, Pressure, Quantity, Time, Velocity,
};
use echo_mech::contact_motion::whip::{WhipConfig, WhipResult, simulate_whip};
use echo_mech::rigid::{
    body::{Material as Contact, RigidBody, Shape as Solid},
    quat::Quat,
    world::{Plane, World},
};
use rayon::prelude::*;

use super::kit::{Body, Track, chances, hump, jolt, loudness, mean_square, radiated, text};
use super::{AIR, RATE, Voice};
use crate::Cx;
use crate::shapes::{V, v};

fn m(x: f64) -> Length {
    Length::new(x)
}

/// How long two bodies touch (Hertz): masses, radius of the contact, moduli over (1 − ν²).
pub(super) fn touch(ma: f64, mb: f64, r: f64, ea: f64, eb: f64, u: f64) -> Result<f64, String> {
    hertz_contact_time(
        Mass::new(ma * mb / (ma + mb)),
        m(r),
        Pressure::new(ea * eb / (ea + eb)),
        Velocity::new(u.max(1e-3)),
    )
    .map(|t| t.value())
    .map_err(text)
}

const BOUNCY: Contact = Contact {
    restitution: 0.2,
    mu_static: 0.5,
    mu_kinetic: 0.4,
};

/// Body of the yard: shape, density, place, turn, speed, spin.
type Thing = (Solid, f64, V, Quat, V, [f64; 3]);

/// Blow on a body: which one, when, change of speed (m/s), where.
#[derive(Debug, Clone, Copy)]
pub(super) struct Blow {
    body: usize,
    at: f64,
    change: f64,
    place: V,
}

/// Blows that the bodies of the picture take until the time `until`: the same world, watched for jumps of
/// their speeds.
fn blows(g: f64, things: Vec<Thing>, dt: f64, until: f64) -> Vec<Blow> {
    let a = Acceleration::new;
    let mut world = World::new([a(0.0), a(-g), a(0.0)]);
    world.add_plane(Plane::new([m(0.0); 3], [0.0, 1.0, 0.0], BOUNCY));
    world.iterations = 30;
    let count = things.len();
    for (solid, density, at, turn, speed, spin) in things {
        let volume = match solid {
            Solid::Sphere { radius } => 4.0 / 3.0 * PI * radius.value().powi(3),
            Solid::Box { half_extents } => {
                8.0 * half_extents.iter().map(|h| h.value()).product::<f64>()
            }
            Solid::Cylinder {
                radius,
                half_height,
            } => 2.0 * PI * radius.value().powi(2) * half_height.value(),
        };
        let i = world.add_body(RigidBody::new(solid, Mass::new(density * volume), BOUNCY));
        world.body_mut(i).set_state(
            [m(at.x), m(at.y), m(at.z)],
            [speed.x, speed.y, speed.z].map(Velocity::new),
            turn,
            spin.map(Quantity::new),
        );
    }
    let state = |w: &World, i: usize| {
        let b = w.body(i);
        let (c, u) = (
            b.center().map(|x| x.value()),
            b.velocity().map(|x| x.value()),
        );
        (v(c[0], c[1], c[2]), v(u[0], u[1], u[2]))
    };
    let mut speeds: Vec<V> = (0..count).map(|i| state(&world, i).1).collect();
    let mut last = vec![f64::NEG_INFINITY; count];
    let mut out: Vec<Blow> = Vec::new();
    let mut calm = 0.0;
    let mut t = 0.0;
    // Nothing has struck for longer than a fall of 0.6 m takes: all lies still.
    while t < until && calm < 0.35 {
        world.step(Time::new(dt));
        t += dt;
        for i in 0..count {
            let (place, u) = state(&world, i);
            let change = (u - speeds[i] + v(0.0, g * dt, 0.0)).norm();
            speeds[i] = u;
            // Bodies that lean or slide are pushed all the time; a blow is a jump.
            if change < 0.05 {
                continue;
            }
            if t - last[i] < 0.006 {
                // The same blow, spread over some steps.
                if let Some(b) = out.iter_mut().rev().find(|b| b.body == i) {
                    b.change = b.change.max(change);
                }
                continue;
            }
            last[i] = t;
            calm = 0.0;
            out.push(Blow {
                body: i,
                at: t,
                change,
                place,
            });
        }
        calm += dt;
    }
    out
}

/// One voice for each group of bodies near each other, which sounds from the middle of its blows.
fn clatter(
    cx: &Cx,
    seconds: f64,
    blows: &[Blow],
    groups: usize,
    each: usize,
    dt: f64,
    sound: impl Fn(&mut Track, &Blow, f64) -> Result<(), String> + Sync,
) -> Result<Vec<Voice>, String> {
    let rng = Rng::new(1, 0xC1A7);
    (0..groups)
        .into_par_iter()
        .filter_map(|k| {
            let mine: Vec<&Blow> = blows.iter().filter(|b| b.body / each == k).collect();
            if mine.is_empty() {
                return None;
            }
            let place = mine.iter().fold(v(0.0, 0.0, 0.0), |a, b| {
                a + b.place * (1.0 / mine.len() as f64)
            });
            let mut track = Track::new(cx, seconds);
            for b in mine {
                // The steps of the calculation must not be heard as a tone.
                let key = (b.at / dt).round() as u32;
                let at = b.at - dt * rng.uniform_f64(b.body as u32, key, 0);
                if let Err(e) = sound(&mut track, b, at) {
                    return Some(Err(e));
                }
            }
            Some(Ok(track.voice(place)))
        })
        .collect()
}

/// Dominoes of the picture: size (m), density.
const TILE: ([f64; 3], f64) = ([0.048, 0.024, 0.0075], 1100.0);

/// Tile of hard plastic or dense wood: 3 GPa, 1.1 GPa across, 3 % of the energy lost per radian
/// (representative values, unverified).
fn tile() -> Body {
    Body::bar(TILE.0, TILE.1, (3.0e9, 1.1e9), 0.03)
}

fn domino_blows(cx: &Cx, until: f64) -> Result<Vec<Blow>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let ([h, w, d], rho) = TILE;
    let n = cx.count("count");
    let gap = cx.get("gap") * 1e-3;
    let radius = 0.5 * n as f64 * gap / 2.6;
    let things = (0..n)
        .map(|i| {
            let s = (i as f64 - 0.5 * (n as f64 - 1.0)) * gap;
            let a = s.abs() / radius;
            let sign = s.signum();
            let at = v(
                sign * radius * a.sin(),
                0.5 * h,
                sign * radius * (1.0 - a.cos()),
            );
            let turn = Quat::from_axis_angle([0.0, 1.0, 0.0], -a);
            let (speed, spin) = if i == 0 {
                (
                    v(a.cos(), 0.0, a.sin()) * (0.5 * h * 6.0),
                    [a.sin() * 6.0, 0.0, -a.cos() * 6.0],
                )
            } else {
                (v(0.0, 0.0, 0.0), [0.0; 3])
            };
            let solid = Solid::Box {
                half_extents: [m(0.5 * d), m(0.5 * h), m(0.5 * w)],
            };
            (solid, rho, at, turn, speed, spin)
        })
        .collect();
    Ok(blows(g, things, 1.0 / 800.0, until))
}

/// Each tile rings as a small free bar when the one behind it strikes.
pub(super) fn dominoes(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let list = domino_blows(cx, cx.time + seconds)?;
    let body = tile();
    clatter(
        cx,
        seconds,
        &list,
        cx.count("count").div_ceil(4),
        4,
        1.0 / 800.0,
        |track, b, at| {
            // Edges are rounded to about 1 mm.
            let last = touch(body.mass, body.mass, 1e-3, 3.3e9, 3.3e9, b.change)?;
            body.struck(track, at, body.mass * b.change, last);
            Ok(())
        },
    )
}

/// Blocks of pine knocked over by a ball of iron.
pub(super) fn wall_hit(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (w, h, d) = (0.1, 0.05, 0.05);
    let (rows, cols) = (cx.count("rows"), 8usize);
    let mut things: Vec<Thing> = Vec::new();
    for j in 0..rows {
        for i in 0..cols {
            let z =
                (i as f64 - 0.5 * cols as f64 + if j % 2 == 0 { 0.25 } else { 0.75 }) * (w + 1e-4);
            things.push((
                Solid::Box {
                    half_extents: [m(0.5 * d), m(0.5 * h), m(0.5 * w)],
                },
                700.0,
                v(0.0, (j as f64 + 0.5) * h, z),
                Quat::IDENTITY,
                v(0.0, 0.0, 0.0),
                [0.0; 3],
            ));
        }
    }
    let r = 0.5 * cx.get("ball");
    let density = cx.get("density");
    let blocks = things.len();
    things.push((
        Solid::Sphere { radius: m(r) },
        density,
        v(-0.45, 0.45 * rows as f64 * h, 0.03),
        Quat::IDENTITY,
        v(cx.get("speed"), 1.0, 0.0),
        [0.0; 3],
    ));
    let list = blows(g, things, 1.0 / 600.0, cx.time + seconds);
    // Pine along the grain 10 GPa, slip 0.7 GPa, 2.5 % lost per radian; across the grain, where the blocks
    // meet, 0.6 GPa (representative values, unverified).
    let block = Body::bar([w, h, d], 700.0, (10e9, 0.7e9), 0.025);
    let ball = density * 4.0 / 3.0 * PI * r.powi(3);
    clatter(
        cx,
        seconds,
        &list,
        blocks / 4 + 1,
        4,
        1.0 / 600.0,
        |track, b, at| {
            if b.body == blocks {
                let last = touch(ball, 4.0 * block.mass, r, 200e9, 0.6e9, b.change)?;
                jolt(track, at, r, b.change, last);
            } else {
                let last = touch(block.mass, block.mass, 3e-3, 0.6e9, 0.6e9, b.change)?;
                block.struck(track, at, block.mass * b.change, last);
            }
            Ok(())
        },
    )
}

/// The ball strikes the pane, which bangs and cracks; the pieces fall and ring on the ground.
pub(super) fn broken_window(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let speed = cx.get("speed");
    let mass = 1e-3 * cx.get("mass");
    let h = 1e-3 * cx.get("thickness");
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xB4EB);
    // Soda-lime glass, and the same test for breaking as in the picture.
    let (e, nu, rho): (f64, f64, f64) = (70e9, 0.23, 2500.0);
    let stiff = e * h.powi(3) / (12.0 * (1.0 - nu * nu));
    let drag = 8.0 * (stiff * rho * h).sqrt();
    let spring = (1.0e6 * mass).sqrt();
    let force = speed / (1.0 / drag + 1.0 / spring);
    let far = 2.0 * (stiff / (rho * h)).powf(0.25) * 1.0e-3f64.sqrt();
    let stress = 3.0 * force / (2.0 * PI * h * h) * ((1.0 + nu) * (far / 0.015).ln() + 1.0);
    let limit = 0.75e6 / (PI * 1e-6 * cx.get("flaw")).sqrt()
        * cx.si("continuum.fracture.toughness.scale")?;
    let broken = stress > limit;
    let (wide, high) = (0.52, 0.86);
    let hit = v(0.26, 1.45, 0.0);
    let mut bang = Track::new(cx, seconds);
    // While the ball pushes, the pane gives way at its centre and drives the air before it: as much volume a
    // second as the patch that the bending wave has reached moves. Force over drag is the speed there.
    let last = PI * (mass / 1.0e6).sqrt();
    let patch = PI * (0.5 * far).powi(2);
    let dent = force / drag * last * 0.5 * patch * 0.5;
    bang.puff(0.0, 2.0 * dent, last);
    if !broken {
        // Pane held at its rim: ω = 36 √(D/ρh)/a² for a square of the same width (Leissa), rounded for this shape
        // by its two sides.
        let f = 0.5
            * PI
            * (stiff / (rho * h)).sqrt()
            * (1.0 / (wide * wide) + 1.0 / (high * high))
            * 1.8;
        let pane = Body {
            mass: rho * h * wide * high,
            area: 2.0 * wide * high,
            modes: [1.0, 1.8, 2.9, 3.4, 4.6, 6.1, 7.7, 9.0]
                .iter()
                .map(|k| (k * f, PI * k * f * 0.02))
                .collect(),
            fast: super::kit::coincidence(h, rho, e),
        };
        pane.struck(&mut bang, 0.0, force * last * 2.0 / PI, last);
        return Ok(vec![bang.voice(hit)]);
    }
    // Pieces that come loose: about one and a half for each crack.
    let cracks = (3.3 * speed.sqrt()).round();
    let pieces = (1.6 * cracks) as u32;
    let mut voices = Vec::new();
    // Glass loses little when it hangs free: 0.4 % of the energy per radian (representative, unverified).
    let body = |i: u32| {
        let u = |k| rng.uniform_f64(i, 0, k);
        let side = 0.018 * (0.13f64 / 0.018).powf(u(0) * u(0).sqrt());
        let off = std::array::from_fn(|k| u(10 + k as u32));
        (side, Body::shard(side, h, rho, e, 0.004, off))
    };
    // The pane lets go of the energy of its bending as it cracks: 0.3 % of it rings in the pieces, the rest
    // throws them (order of magnitude, unverified).
    let bent = force * force / (2.0 * drag) * last / 2.0;
    for i in 0..pieces {
        let (_, piece) = body(i);
        let u = |k| rng.uniform_f64(i, 1, k);
        // Cracks run at about 1500 m/s; the next ones wait for the wave to come back.
        let at = 0.3e-3 + 1.5e-3 * u(0) * u(0);
        let push = (0.003 * bent / f64::from(pieces) * piece.mass).sqrt();
        piece.struck(&mut bang, at, push, 2e-5);
    }
    voices.push(bang.voice(hit));
    let groups = 6u32;
    for k in 0..groups {
        let mut track = Track::new(cx, seconds);
        let x = hit.x + 0.5 * (f64::from(k) / f64::from(groups - 1) - 0.5);
        for i in (0..pieces).filter(|i| i % groups == k) {
            let (side, _) = body(i);
            let u = |j| rng.uniform_f64(i, 2, j);
            // Down to the ground, tumbling; then small hops and slides of the pieces that broke again.
            let drop = hit.y + high * (u(0) - 0.6);
            let mut at = (2.0 * drop / g).sqrt() + 0.02 * u(1);
            let mut fast = (2.0 * g * drop).sqrt();
            let mut size = side;
            for hop in 0..7u32 {
                let w = |j| rng.uniform_f64(i, 3 + hop, j);
                let part = Body::shard(
                    size,
                    h,
                    rho,
                    e,
                    0.015,
                    std::array::from_fn(|q| w(10 + q as u32)),
                );
                let last = touch(part.mass, 1.0, 0.5 * h, 73e9, 30e9, fast)?;
                // A piece lands on a corner, and most of the push goes along the pane: about a tenth bends it.
                // On the ground it is damped (orders of magnitude, unverified).
                part.struck(&mut track, at, 0.1 * part.mass * fast, last);
                // It breaks again where it lands hard.
                if fast > 2.0 && size > 0.03 {
                    size *= 0.45 + 0.3 * w(1);
                    for chip in 0..3u32 {
                        let q = |j| rng.uniform_f64(i, 20 + 10 * hop + chip, j);
                        let small = Body::shard(
                            size * (0.3 + 0.5 * q(0)),
                            h,
                            rho,
                            e,
                            0.012,
                            std::array::from_fn(|r| q(10 + r as u32)),
                        );
                        let later = at + 0.004 + 0.16 * q(1) * q(1);
                        small.struck(&mut track, later, 0.08 * small.mass * fast, last);
                    }
                }
                fast *= 0.18 + 0.25 * w(2);
                at += 2.0 * fast / g;
                if fast < 0.05 {
                    break;
                }
            }
        }
        voices.push(track.voice(v(x, 0.0, 0.15 + 0.1 * f64::from(k % 3))));
    }
    Ok(voices)
}

fn whip_run(cx: &Cx) -> Result<WhipResult, String> {
    let drive = 0.25;
    simulate_whip(
        &WhipConfig {
            length: m(cx.get("length")),
            root_radius: m(0.012),
            taper_fraction: Dimensionless::new(cx.get("taper")),
            density: Quantity::new(1200.0),
            youngs_modulus: Pressure::new(1.0e7),
            beads: 28,
            drive_amplitude: Dimensionless::new(1.6),
            drive_frequency: Quantity::new(2.0 * PI / drive),
            drive_time: Time::new(drive),
            free_time: Time::new(0.25),
        },
        1,
    )
    .map_err(text)
}

/// Air hums behind the fast end: whirls leave a rod of the width `d` with 0.2 u/d (Strouhal), and push it to
/// the sides, `p = ρ u³ St C √(l·5d) / 4cr` with the lift `C` of 0.4 (Phillips 1956; Curle). Where the tip outruns sound it
/// makes a wave of shock.
pub(super) fn whip(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let run = whip_run(cx)?;
    let long = cx.get("length");
    let tip = 2.0 * 0.012 * (1.0 - cx.get("taper"));
    let times: Vec<f64> = run.samples.iter().map(|s| s.time.value()).collect();
    let speed = |t: f64| {
        let i = times.partition_point(|x| *x <= t).clamp(1, times.len() - 1);
        let (a, b) = (&run.samples[i - 1], &run.samples[i]);
        let q = ((t - times[i - 1]) / (times[i] - times[i - 1])).clamp(0.0, 1.0);
        a.tip_speed.value() * (1.0 - q) + b.tip_speed.value() * q
    };
    let end = times.last().copied().unwrap_or(0.0);
    let rng = Rng::new(1, 0x3417);
    let mut track = Track::new(cx, seconds);
    // Four pieces of the last third, each slower and thicker than the one beyond it.
    for k in 0..4u32 {
        let out = 1.0 - 0.09 * f64::from(k);
        let d = tip + 2.0 * 0.012 * cx.get("taper") * (1.0 - out);
        let piece = 0.09 * long;
        let share = out * out;
        let (mut phase, mut soft) = (2.0 * PI * rng.uniform_f64(k, 0, 0), 0.0);
        let skip = (cx.time * RATE).round() as usize;
        let total = ((cx.time + seconds).min(end) * RATE) as usize;
        for i in 0..total {
            let t = i as f64 / RATE;
            let u = share * speed(t);
            let f = shedding_frequency(u, d, 1.5e-5);
            // Whirls keep time for some five of them.
            let w = (0.2 * f / RATE).min(0.5);
            let kick = rng.uniform_f64(k, 1, i as u32) - 0.5;
            soft += w * (-soft) + (24.0 * w).sqrt() * kick;
            phase += 2.0 * PI * f / RATE * (1.0 + 0.15 * soft);
            if i >= skip {
                let p = AIR.0 * u.powi(3) * 0.2 * 0.4 * (piece * 5.0 * d).sqrt() / (4.0 * AIR.1);
                // Going out at the end of the calculation.
                let fade = ((end - t) / 0.03).min(1.0);
                track.p[i - skip] += 2f64.sqrt() * p * fade * phase.sin();
            }
        }
    }
    if run.max_tip_speed.value() > AIR.1 {
        let top = run
            .samples
            .iter()
            .max_by(|a, b| a.tip_speed.value().total_cmp(&b.tip_speed.value()))
            .map_or(0.0, |s| s.time.value());
        let mach = run.max_tip_speed.value() / AIR.1;
        let (peak, last) = super::air::supersonic(mach, tip, 0.05, 1.0);
        track.n_wave(top, peak, last);
    }
    let path = run
        .snapshots
        .iter()
        .filter_map(|s| {
            let (x, z) = s.nodes.last()?;
            Some((
                s.time.value(),
                v(x.value() - 0.3 * long, z.value() + 1.1 * long, 0.0),
            ))
        })
        .collect();
    Ok(vec![track.along(path)])
}

/// Grains that fall on the plate and on each other. They are too small to ring where we can hear it; what is left
/// is the jolt of the air at every hop.
pub(super) fn grain_pile(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let r = 0.5e-3 * cx.get("grain");
    let mass = 2500.0 * 4.0 / 3.0 * PI * r.powi(3);
    let every = 2.3 * r / 0.5;
    let rng = Rng::new(cx.count("seed") as u64, 0x5A4E);
    let mut track = Track::new(cx, seconds);
    for i in 0..cx.count("count") as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        // The pile grows under the spout: later grains fall less far.
        let grown = r * f64::from(i).cbrt();
        let drop = (1e-3 * cx.get("fall") - r - grown * u(0)).max(1e-3);
        let mut fast = (0.25 + 2.0 * g * drop).sqrt();
        let mut at = f64::from(i / 7) * every + (fast - 0.5) / g + 0.004 * u(1);
        for hop in 0..5u32 {
            let last = touch(mass, mass, 0.5 * r, 73e9, 73e9, fast)?;
            let back = 0.35 + 0.3 * rng.uniform_f64(i, 1 + hop, 0);
            jolt(&mut track, at, r, fast * (1.0 + back), last);
            fast *= back;
            at += 2.0 * fast / g;
            if fast < 0.03 {
                break;
            }
        }
    }
    Ok(vec![track.voice(v(0.0, r, 0.0))])
}

/// Tones of a ring of cast iron (110 GPa, 7200 kg/m³; 28 mm thick, mean radius 0.14 m; representative,
/// unverified) that bends out of its plane with `n` nodal lines: `ω² = E h² n² (n²−1)² / (12 ρ R⁴ (n² + 1.26))`.
fn disc_tone(n: f64) -> f64 {
    let (e, rho, h, r): (f64, f64, f64, f64) = (110e9, 7200.0, 0.028, 0.14);
    (e / (12.0 * rho)).sqrt() * h * n * (n * n - 1.0) / (r * r * (n * n + 1.26).sqrt()) / (2.0 * PI)
}

/// Rubbing shakes the disc in its own tones; slow rubbing sticks and slips and makes one of them squeal.
pub(super) fn brake_disc(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (v0, a) = (cx.get("from") / 3.6, cx.get("decel") * g);
    // As in the picture the brake is let go at 80 km/h.
    let v1 = 80.0 / 3.6;
    let stop = (v0 - v1) / a;
    // The pads rub at 0.147 m where the wheel of 0.32 m rolls.
    let slide = move |t: f64| {
        if (0.0..stop).contains(&t) {
            (v0 - a * t) * 0.147 / 0.32
        } else {
            0.0
        }
    };
    let area = 2.0 * PI * 0.18 * 0.18;
    let mut track = Track::new(cx, seconds);
    let rng = Rng::new(1, 0xB4A);
    // Of the power of the friction one part in 10⁸ is heard (order of magnitude, unverified).
    let press = 1400.0 * 0.35 * a;
    let watts = move |t: f64| 1e-8 * press * slide(t) * 0.32 / 0.147;
    let body = hump(1.0, 1200.0, 1.0, 1.6);
    let tones: Vec<f64> = (2..=6).map(|n| disc_tone(f64::from(n))).collect();
    let peaks = tones.clone();
    track.rush(&rng, move |t, f| {
        let ring: f64 = peaks
            .iter()
            .map(|p| {
                let wide = 0.006 * p;
                0.16 * wide / PI / ((f - p).powi(2) + wide * wide)
            })
            .sum();
        mean_square(watts(t)) * (0.3 * body(f) + 0.7 * ring)
    });
    // Squeal: the third tone grows until the disc swings a hundredth as fast as the pads slide; the pads
    // hold it only while they slide slowly, below some 12 m/s (orders of magnitude, unverified).
    let f = tones[1];
    let shape = |t: f64| {
        let u = slide(t);
        let grip = ((14.0 - u) / 3.0).clamp(0.0, 1.0);
        if u > 0.0 { 0.01 * u * grip } else { 0.0 }
    };
    let power = AIR.0 * AIR.1 * area * radiated(area, f) * 0.25;
    let from = track.from;
    for (i, p) in track.p.iter_mut().enumerate() {
        let t = from + i as f64 / RATE;
        let s = shape(t);
        if s > 0.0 {
            let turn = 2.0 * PI * f * t + 1.5 * (2.0 * PI * 5.3 * t).sin();
            *p += loudness(power * s * s) * (turn.sin() + 0.12 * (2.0 * turn).sin());
        }
    }
    Ok(vec![track.voice(v(0.0, 0.2, 0.0))])
}

/// Small pops that come by chance, for the bark of fires.
pub(super) fn pops(
    track: &mut Track,
    rng: &Rng,
    rate: f64,
    (small, large, power): (f64, f64, f64),
) {
    let range = (track.from - 0.1, track.until());
    let mut list = Vec::new();
    chances(
        rng,
        rate,
        range,
        |_| 1.0,
        |t, u| {
            // Few large ones: the number above V goes with V^−power.
            let q = 1.0 - u(0) * (1.0 - (large / small).powf(-power));
            let volume = small * q.powf(-1.0 / power);
            let last = 6e-5 * (1.0 + 6.0 * u(1) * u(1));
            list.push((t, volume, last));
            // A crack runs on: some more follow at once.
            if u(2) < 0.35 {
                for k in 0..(1.0 + 5.0 * u(3)) as u32 {
                    let w = u(4 + 2 * k);
                    list.push((t + 0.03 * w, volume * 0.5 * u(5 + 2 * k), last));
                }
            }
        },
    );
    for (t, volume, last) in list {
        track.puff(t, volume, last);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sounds::check::*;

    fn cx_of(id: &str) -> Cx<'static> {
        let e = crate::find(id).unwrap();
        Cx::new(crate::library::params(), e.inputs, &[], 0.0).unwrap()
    }

    /// The row falls tile by tile at about 1 m/s: Stronge & Shu (1988) and others measured 1.5 to
    /// 2 √(g h) for common tiles.
    #[test]
    fn dominoes_click_one_after_the_other() {
        let list = domino_blows(&cx_of("dominoes"), 3.0).unwrap();
        let first = |i: usize| list.iter().find(|b| b.body == i).unwrap().at;
        let speed = 20.0 * 0.024 / (first(35) - first(15));
        let scale = (9.81f64 * 0.048).sqrt();
        assert!((0.9..2.6).contains(&(speed / scale)), "{speed}");
        // The tile rings like a bar of 48 mm: 5 kHz without the slip of its layers.
        let f = tile().modes[0].0;
        let thin = 1.028 * 0.0075 / 0.048f64.powi(2) * (3.0e9f64 / 1100.0).sqrt();
        assert!(f < thin && f > 0.8 * thin, "{f} {thin}");
    }

    /// The pieces land after the time of a free fall.
    #[test]
    fn glass_rings_when_it_lands() {
        let p = heard_from("broken_window", &[], 0.0, 2.0);
        let at = |t: f64| (t * RATE) as usize;
        let (quiet, loud) = (level(&p[at(0.25)..at(0.42)]), level(&p[at(0.45)..at(0.75)]));
        assert!(loud > quiet + 15.0, "{quiet} {loud}");
        // Glass rings high: most of the power of the landing lies above 1.5 kHz.
        let part = &p[at(0.45)..at(0.75)];
        assert!(band(part, 1500.0, 20_000.0) > 0.6 * band(part, 20.0, 20_000.0));
        // A slow ball only thumps.
        let whole = heard_from("broken_window", &[("speed", 0.5)], 0.0, 2.0);
        assert!(level(&whole[at(0.45)..at(0.75)]) < loud - 30.0);
    }

    /// Quarter-inch dish: the first tones of a free disc brake lie between 0.5 and 10 kHz; squeal is known
    /// from 1 to 16 kHz.
    #[test]
    fn a_brake_squeals_at_a_tone_of_its_disc() {
        let f = disc_tone(3.0);
        assert!((1000.0..5000.0).contains(&f), "{f}");
        let n: f64 = 3.0;
        // The same from the ring as a beam: k = n/R, bending wave.
        let beam = (n / 0.14f64).powi(2) * 0.028 * (110e9f64 / (12.0 * 7200.0)).sqrt() / (2.0 * PI);
        assert!(f < beam && f > 0.7 * beam);
    }

    #[test]
    fn grains_rustle_until_the_last_has_fallen() {
        let p = heard_from("grain_pile", &[], 0.0, 2.0);
        // 72 layers, one every 11.5 ms.
        let at = |t: f64| (t * RATE) as usize;
        assert!(level(&p[at(0.2)..at(0.7)]) > level(&p[at(1.3)..]) + 30.0);
    }
}
