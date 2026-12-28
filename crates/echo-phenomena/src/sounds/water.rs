//! Water that sounds: nearly all of it is bubbles.
//!
//! Terms: PH-17-022, PH-05-038, PH-05-053, PH-06-020

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Length, Quantity};
use echo_fluid::capillary::Liquid;
use echo_fluid::dispersed::instability::{most_unstable_mode, plateau_rayleigh_growth_rate};
use echo_fluid::dispersed::terminal_velocity::{BubbleInterface, bubble_terminal_velocity};

use super::kit::{Swarm, Track, bubble, chances, hump, text};
use super::{AIR, RATE, Voice};
use crate::Cx;
use crate::shapes::v;

/// Sound from below does not get far through water full of bubbles, which is soft and swallows it: heard are
/// those within about 1 cm of the surface of a cloud `deep` metres deep (order of magnitude, unverified).
pub(super) fn heard(deep: f64) -> f64 {
    (0.01 / deep).min(1.0)
}

fn seed(cx: &Cx, stream: u32) -> Rng {
    Rng::new(cx.count("seed") as u64, stream)
}

fn gravity(cx: &Cx) -> Result<f64, String> {
    cx.si("env.planet.surface_gravity")
}

/// Water in air.
fn water(cx: &Cx) -> Result<Liquid, String> {
    Ok(Liquid::new(
        Quantity::new(cx.si("fluid.existing_s05_b.surface_tension")?),
        Density::new(cx.si("fluid.existing_s05_b.water_density")?),
        Acceleration::new(gravity(cx)?),
    ))
}

/// Times at which the drops of the tap arrive: the first one, and the time between two. `None` when the
/// thread reaches the bottom in one piece. The same thread as in the picture.
pub(super) fn tap_drops(cx: &Cx) -> Result<Option<(f64, f64)>, String> {
    let l = water(cx)?;
    let g = l.gravity.value();
    let (r0, flow) = (0.5e-3 * cx.get("nozzle"), cx.get("flow") * 1e-6);
    let u0 = flow / (PI * r0 * r0);
    let high = cx.get("height");
    let speed = |s: f64| (u0 * u0 + 2.0 * g * s).sqrt();
    let mode = most_unstable_mode(Length::new(r0), l.density, l.surface_tension).map_err(text)?;
    let beat = u0 * mode.wavenumber.value();
    let ds = high / 3000.0;
    let (mut s, mut grown) = (0.0, (cx.get("shake") * 1e-3).ln());
    while s < high && grown < -0.03 {
        let a = r0 * (u0 / speed(s)).sqrt();
        let rate = plateau_rayleigh_growth_rate(
            Quantity::new(beat / speed(s)),
            Length::new(a),
            l.density,
            l.surface_tension,
        )
        .map_or(0.0, |r| r.value());
        grown += rate * ds / speed(s);
        s += ds;
    }
    Ok((s < high).then_some(((speed(high) - u0) / g, 2.0 * PI / beat)))
}

/// Every drop shuts in a bubble when its crater closes, some 25 ms after it has landed.
pub(super) fn tap_stream(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let mut track = Track::new(cx, seconds);
    let flow = cx.get("flow") * 1e-6;
    // The entry has no seed: the scatter is always the same.
    let rng = Rng::new(1, 0x7A9);
    if let Some((first, every)) = tap_drops(cx)? {
        let drop = (3.0 * flow * every / (4.0 * PI)).cbrt();
        let from = ((track.from - 0.2 - first) / every).floor() as i64;
        let until = ((track.until() - first) / every).ceil() as i64;
        for n in from..until {
            let u = |k| rng.uniform_f64((n + (1 << 20)) as u32, 0, k);
            // Not each crater closes over air; those that do keep a bubble of a tenth to a third of the
            // drop (range chosen after measurements at 0.24 mm under a drop of 1.8 mm, unverified).
            if u(0) > 0.7 {
                continue;
            }
            let (f, loss, amp) = bubble(drop * (0.08 + 0.25 * u(1) * u(1)))?;
            let at = first + n as f64 * every + 0.020 + 0.010 * u(2);
            track.chirp(at, f, 0.05 * loss, loss, amp * (0.5 + u(3)), 0.0);
        }
    } else {
        // A whole thread draws in a thin skin of air: 2 % of its flow (order of magnitude, unverified).
        Swarm::new((2e-4, 2e-3), 0.02 * flow, 1.0).add(&mut track, &rng, |_| 1.0)?;
    }
    Ok(vec![track.voice(v(0.0, 0.0, 0.0))])
}

/// Two taps on dishes. The smooth stream glides out without a bubble; the rough one beats air into the
/// step where the thin water turns deep.
pub(super) fn jet_transition(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let mouth = 0.5e-3 * cx.get("mouth");
    [(-0.049, "slow"), (0.049, "fast")]
        .into_iter()
        .enumerate()
        .map(|(i, (x, key))| {
            let flow = 1e-6 * cx.get(key);
            let mut track = Track::new(cx, seconds);
            let re = 2.0 * flow / (PI * mouth * 1.004e-6);
            let rough = ((re - 2300.0) / 1700.0).clamp(0.0, 1.0);
            // Two per cent of the flow in air (order of magnitude, unverified).
            if rough > 0.0 {
                Swarm::new((2e-4, 1.5e-3), 0.02 * rough * flow, 1.0).add(
                    &mut track,
                    &seed(cx, 0x3E70 + i as u32),
                    |_| 1.0,
                )?;
            }
            Ok(track.voice(v(x, 0.01, 0.0)))
        })
        .collect()
}

/// Drops that fall on the pond at the times of the picture, each with its bubble.
pub(super) fn pond_ripples(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let half = 0.5 * cx.get("size");
    let deep = cx.get("drop") * 1e-3;
    // The numbers of the picture.
    let rng = seed(cx, 0x90_4D);
    (0..cx.count("count").max(1) as u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k) - 0.5;
            let (x, z, at) = if i == 0 {
                (0.0, 0.0, 0.0)
            } else {
                (1.8 * half * u(0), 1.8 * half * u(1), -0.6 * u(2))
            };
            let w = |k| rng.uniform_f64(i, 1, k);
            let mut track = Track::new(cx, seconds);
            // A crater of 7 mm kept a bubble of 0.24 mm in the measurement; larger ones are rarer.
            let a = deep * (0.035 + 0.12 * w(0) * w(0));
            let (f, loss, amp) = bubble(a)?;
            track.chirp(at + 0.025, f, 0.05 * loss, loss, amp, 0.0);
            Ok(track.voice(v(x, deep, z)))
        })
        .collect()
}

/// Whitecaps on patches of the sea: each breaks at times of its own.
pub(super) fn sea(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let wind = cx.of_air("wind", |a| a.wind[0].hypot(a.wind[1]))?.max(0.5);
    let size = cx.get("size");
    // Share of the sea that is white: Monahan & O'Muircheartaigh (1980), as the picture has it.
    let white = 3.84e-6 * wind.powf(3.41);
    let n = 6u32;
    let patch = (size / f64::from(n)).powi(2);
    // A breaker beats about 2 cm of air into the water below it, and is white for some 4 s; its cloud is
    // about 10 cm deep (orders of magnitude, unverified).
    let air = white.min(1.0) * 0.02 / 3.85 * heard(0.1);
    // Each breaker roars for a second or so; there are more of them on a larger patch.
    let life = 1.2;
    let rate = (white * patch / 1.5).clamp(0.15, 40.0) / life;
    let height = 0.21 * wind * wind / gravity(cx)?;
    (0..n * n)
        .map(|k| {
            let rng = seed(cx, 0x5EA0 + k);
            let mut track = Track::new(cx, seconds);
            let mut breakers = Vec::new();
            chances(
                &rng,
                rate,
                (track.from - 8.0, track.until() + 1.0),
                |_| 1.0,
                |t, u| breakers.push((t, 0.3 + 1.4 * u(0))),
            );
            // Mean 1: a quick rise and a slow fall, `x e^(1−x)`.
            let share = |t: f64| {
                breakers
                    .iter()
                    .filter(|b| t > b.0 && t < b.0 + 8.0)
                    .map(|b| {
                        let x = (t - b.0) / (0.4 * life);
                        b.1 * x * (-x).exp()
                    })
                    .sum::<f64>()
                    / (rate * 0.4 * life)
            };
            // Shares above 1 need more bubbles than the mean.
            let most = 6.0;
            let loud = Swarm::new((1e-4, 1.5e-2), air * patch * most, 1.0);
            loud.add(&mut track, &rng.with_stream(0x5EB0 + k), |t| {
                (share(t) / most).min(1.0)
            })?;
            let at = |i: u32| ((f64::from(i) + 0.5) / f64::from(n) - 0.5) * size;
            Ok(track.voice(v(at(k % n), 0.25 * height, at(k / n))))
        })
        .collect()
}

/// The crest falls in section after section.
pub(super) fn breaking_wave(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = gravity(cx)?;
    let tall = cx.get("height");
    let peel = cx.get("peel");
    let clock = (tall / g).sqrt();
    // The jet lands two steps of 0.05 √(height/g) of the calculation after the first section shows.
    let late = 0.1 * clock / 1.05;
    // The jet shuts in a tube of air of about a tenth of the square of the height, and beats it into a cloud
    // a quarter of the height deep (orders of magnitude, unverified).
    let n = 20u32;
    let (z0, z1) = (-15.0 * tall, 9.0 * tall);
    let long = (z1 - z0) / f64::from(n);
    let life = 2.5 * clock;
    let air = 0.1 * tall * tall * long / life * heard(0.25 * tall);
    let mut voices = (0..n)
        .map(|k| {
            let rng = seed(cx, 0xB4E0 + k);
            let z = z0 + (f64::from(k) + 0.5) * long;
            let mut track = Track::new(cx, seconds);
            let start = z / peel + late;
            let share = move |t: f64| {
                // The section fills up while the break runs along it.
                let s = t - start + 0.5 * long / peel;
                if s <= 0.0 {
                    0.0
                } else {
                    let rise = (s * peel / long).min(1.0);
                    let lump = 0.75
                        + 0.25 * (2.0 * PI * (t * 1.7 / clock + rng.uniform_f64(k, 0, 9))).sin();
                    rise * lump * (-(s - long / peel).max(0.0) / life).exp()
                }
            };
            // The largest bags of air are some centimetres wide and growl.
            Swarm::new((1e-4, (0.02 * tall).min(0.06)), air, 1.0).add(
                &mut track,
                &seed(cx, 0xB500 + k),
                share,
            )?;
            Ok(track.voice(v(0.4 * tall, 0.3 * tall, z)))
        })
        .collect::<Result<Vec<_>, String>>()?;
    // The tube shuts along the crest and blows its air out at the open end. It rings as a pipe with one end
    // shut, as long as the wave is high and a quarter of that in radius (Dallas & Tollefsen 2015, *Canadian
    // Acoustics* 43). That the stream wavers by 4 % is set so that the level below 200 Hz is that of their
    // figure 3; it is no result.
    let tone = AIR.1 / (4.0 * (tall + 0.6 * 0.25 * tall));
    let waver = hump((0.04 * 0.1 * tall * tall * peel).powi(2), tone, 1.0, 5.0);
    let (begin, end) = (z0 / peel + late, z1 / peel + late);
    let mut track = Track::new(cx, seconds);
    track.rush(&seed(cx, 0xB5FF), |t, f| {
        let on = ((t - begin) / 0.2).clamp(0.0, 1.0) * ((end - t) / 0.2).clamp(0.0, 1.0);
        on * waver(f) * (AIR.0 * f / 2.0).powi(2)
    });
    let place = |t: f64| v(0.4 * tall, 0.3 * tall, (peel * (t - late)).clamp(z0, z1));
    let mut path: Vec<_> = [begin, end].map(|t| (t, place(t))).into();
    if path[0].0 > cx.time {
        path.insert(0, (cx.time, place(cx.time)));
    }
    voices.push(track.along(path));
    Ok(voices)
}

/// Rain on leaves and soil. A drop of 0.6 mm shuts in no bubble (only those of 0.8 to 1.1 mm and large ones do,
/// Pumphrey et al. 1989), and a push on a hard floor makes no sound; soft and small things such as leaves
/// give way, and the push of the drop sounds: `p = Ḟ / 4πcr`.
pub(super) fn rain_shower(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let d = 1e-3 * cx.get("drop");
    let (wide, depth) = (cx.get("width"), cx.get("depth"));
    // Drops per cubic metre from the optical depth, each with twice its cross-section.
    let number = cx.get("optical_depth") / depth / (0.5 * PI * d * d);
    // Atlas et al. (1973): 9.65 − 10.3 e^(−0.6 D) m/s with D in mm (unverified).
    let fall = (9.65 - 10.3 * (-0.6 * d * 1e3).exp()).max(0.3);
    let flux = number * fall;
    let (push, last) = tap(d, fall);
    let rng = Rng::new(1, 0x4A1);
    // Strips that grow with the distance from the near edge.
    let rows = 6u32;
    let mut voices = Vec::new();
    let edge = |i: u32| depth * ((1u32 << i) - 1) as f64 / ((1u32 << rows) - 1) as f64;
    for i in 0..rows {
        let (near, far) = (edge(i), edge(i + 1));
        let side = (far - near).max(1.0);
        let columns = ((wide / side).ceil() as u32).clamp(1, 9);
        // Far to the sides of a near strip there is nothing: it is lost in the rest.
        let step = if i + 1 == rows {
            wide / f64::from(columns)
        } else {
            (wide / f64::from(columns)).min(2.0 * side)
        };
        for j in 0..columns {
            let area = step * (far - near);
            let rate = flux * area;
            let key = rng.with_stream(0x4A00 + 16 * i + j);
            let mut track = Track::new(cx, seconds);
            let one = rate.min(400.0);
            let k = push / (4.0 * PI * AIR.1);
            let h = 0.5 / RATE;
            let force = |t: f64, last: f64| {
                if (0.0..last).contains(&t) {
                    (PI * t / last).sin()
                } else {
                    0.0
                }
            };
            let range = (track.from - 0.01, track.until());
            chances(
                &key,
                one,
                range,
                |_| 1.0,
                |t, u| {
                    // Some leaves take the push better than others, and bend for a longer time.
                    let a = k * RATE * (0.5 + u(0));
                    let last = last * (0.6 + 1.2 * u(1));
                    track.add(t - h, t + last + h, |s| {
                        a * (force(s, last) - force(s - 2.0 * h, last))
                    });
                },
            );
            // Spectrum of one drop: `|p| = k ω |F(ω)|` of the half sine.
            track.rush(&key.with_stream(0x4B00 + 16 * i + j), |_, f| {
                let mean = (0..8)
                    .map(|i| {
                        let last = last * (0.6 + 0.15 * (f64::from(i) + 0.5));
                        let x = 2.0 * f * last;
                        let held = if (x - 1.0).abs() < 1e-3 {
                            0.25 * PI
                        } else {
                            (0.5 * PI * x).cos() / (1.0 - x * x)
                        };
                        (k * 2.0 * PI * f * (2.0 * last / PI) * held).powi(2) / 8.0
                    })
                    .sum::<f64>();
                (rate - one) * 2.0 * mean * 13.0 / 12.0
            });
            let x = (f64::from(j) + 0.5 - 0.5 * f64::from(columns)) * step;
            voices.push(track.voice(v(x, 0.05, -0.5 * (near + far))));
        }
    }
    Ok(voices)
}

/// Largest force (N) of a drop of the width `d` that lands with `u`, and how long it pushes (s): `0.85 ρ u² d²`
/// (Soto et al. 2014, *Soft Matter* 10, 4929; cited from memory, unverified) and `d/u`.
pub(super) fn tap(d: f64, u: f64) -> (f64, f64) {
    (0.85 * 998.0 * u * u * d * d, d / u)
}

/// Radius (m) at which the bubbles of the soda reach the top, and the time between two, for each train; and
/// the time at which the first comes up.
fn soda_trains(cx: &Cx) -> Result<Vec<(f64, f64, f64)>, String> {
    let l = water(cx)?;
    let rise = |a: f64| -> Result<f64, String> {
        Ok(bubble_terminal_velocity(
            Length::new(a),
            l.density,
            Density::new(1.8),
            l.gravity,
            Quantity::new(1.0e-3),
            Quantity::new(1.8e-5),
            BubbleInterface::Contaminated,
        )
        .map_err(text)?
        .value())
    };
    let growth = cx.get("fizz") * 1e-3;
    let rng = seed(cx, 0x50DA);
    (0..cx.count("trains") as u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let start = if u(1) < 0.4 {
                0.01 + 0.06 * u(3)
            } else {
                0.0066
            };
            let every = 0.03 + 0.12 * u(4);
            let (mut t, mut y, mut a) = (0.0, start, 1.0e-4);
            while y + a < 0.1 - 2e-4 {
                y += rise(a)? * 2e-3;
                a += growth * 2e-3;
                t += 2e-3;
            }
            Ok((a, every, t - u(5) * every))
        })
        .collect()
}

/// Every bubble that comes up in the glass bursts. The gas in it is pressed by the skin of the water, `2σ/a`; the
/// hole lets that go, and the bit of volume that comes out is all that sounds.
pub(super) fn soda(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let tension = cx.si("fluid.existing_s05_b.surface_tension")?;
    let mut track = Track::new(cx, seconds);
    for (a, every, first) in soda_trains(cx)? {
        // Pressed gas that is let go: V Δp / γp₀ (γ of carbon dioxide 1.3).
        let out = 4.0 / 3.0 * PI * a.powi(3) * (2.0 * tension / a) / (1.3 * 101_325.0);
        // The skin tears open with √(2σ/ρh), about 12 m/s for a micrometre (Taylor, Culick).
        let last = (2.0 * a / 12.0).max(1e-5);
        let from = ((track.from - first) / every).floor() as i64 - 1;
        let until = ((track.until() - first) / every).ceil() as i64;
        for n in from..until {
            // Above water all of it goes to one side: twice the pressure of a free source.
            track.puff(first + n as f64 * every, 2.0 * out, last);
        }
    }
    Ok(vec![track.voice(v(0.0, 0.1, 0.0))])
}

/// Drops of the jets fall back into the basin and beat bubbles into it.
pub(super) fn fountain(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = gravity(cx)?;
    let tall = cx.get("height");
    let level = 0.42;
    let ring = cx.count("arcs") as u32;
    let jet = |mouth: f64, speed: f64| PI * mouth * mouth * speed;
    // The tall jet falls all around its foot; the arcs come down towards the middle.
    let mut list: Vec<(f64, f64, f64, f64)> = (0..6)
        .map(|k| {
            let a = PI / 3.0 * f64::from(k);
            let q = 0.12 * tall;
            (
                q * a.cos(),
                q * a.sin(),
                jet(0.012, (2.0 * g * tall * 1.12).sqrt()) / 6.0,
                tall,
            )
        })
        .collect();
    let speed = (2.0 * g * 0.42 * tall).sqrt();
    let lean = 17f64.to_radians();
    let reach = 2.0 * speed * speed * lean.sin() * lean.cos() / g;
    for i in 0..ring {
        let a = 2.0 * PI * f64::from(i) / f64::from(ring);
        let q = 1.75 - reach;
        list.push((
            q * a.cos(),
            q * a.sin(),
            jet(0.005, speed),
            0.42 * tall * lean.cos().powi(2),
        ));
    }
    list.into_iter()
        .enumerate()
        .map(|(k, (x, z, flow, fall))| {
            let mut track = Track::new(cx, seconds);
            // Drops that fall from higher take along more air. The part 0.1 of the flow at 1 m and the depth of
            // the cloud of 5 cm are orders of magnitude (unverified).
            let air = 0.1 * fall.sqrt() * flow * heard(0.05);
            let rng = seed(cx, 0xF100 + k as u32);
            Swarm::new((1.5e-4, 5e-3), air, 1.0).add(&mut track, &rng, |t| {
                0.8 + 0.2 * (2.0 * PI * (t * 1.3 + 0.37 * k as f64)).sin()
            })?;
            Ok(track.voice(v(x, level, z)))
        })
        .collect()
}

/// Steam that comes up through a liquid and bursts; `gas` m³/s, sizes `range`.
fn simmer(
    cx: &Cx,
    seconds: f64,
    stream: u32,
    gas: f64,
    range: (f64, f64),
    swing: f64,
) -> Result<Track, String> {
    let mut track = Track::new(cx, seconds);
    Swarm::new(range, gas, swing).add(&mut track, &seed(cx, stream), |_| 1.0)?;
    Ok(track)
}

/// Bubbles of steam leave the bottom, run together and come up. They let go of the wall gently: their swing is
/// a tenth of that of bubbles beaten in by drops (order of magnitude, unverified).
pub(super) fn boiling_pot(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    // Steam at 100 °C: density and heat (IAPWS, rounded).
    let supply = cx.get("power") / (2.257e6 * 0.598);
    let g = gravity(cx)?;
    let small = 0.5 * 0.0208 * 40.0 * (0.0589 / (g * 957.4)).sqrt();
    let track = simmer(cx, seconds, 0xB012, supply, (0.8 * small, 4.6 * small), 0.1)?;
    Ok(vec![track.voice(v(0.0, 0.078, 0.0))])
}

/// Water flashes to steam at the crust. As the crust grows the heat finds its way more slowly, with the root of
/// the time, and the hiss dies down.
pub(super) fn deep_fry(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let chips = cx.get("chips");
    let oil = cx.get("oil");
    // Crust: `x²/2 = k ΔT t / (ρ_w L)` with k 0.14 W/(m K) and 700 kg of water in a cubic metre
    // (representative values, unverified); one chip has about 12 cm² of skin.
    let push = 0.14 * (oil - 100.0).max(0.0) / (700.0 * 2.26e6);
    let flux = |t: f64| 700.0 * (push / (2.0 * (t + 2.0))).sqrt();
    let gas = |t: f64| chips * 12e-4 * flux(t) / 0.598;
    let most = gas(0.0);
    if most <= 0.0 {
        return Ok(vec![Track::new(cx, seconds).voice(v(0.0, 0.046, 0.0))]);
    }
    let mut track = Track::new(cx, seconds);
    Swarm::new((1.5e-4, 2.5e-3), most, 0.1)
        .add(&mut track, &seed(cx, 0xF220), |t| gas(t.max(0.0)) / most)?;
    Ok(vec![track.voice(v(0.0, 0.046, 0.0))])
}

/// Where the hollow of the vortex reaches the drain it swallows air, which gurgles in the pipe.
pub(super) fn sink_vortex(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = gravity(cx)?;
    let circulation = 1e-4 * cx.get("circulation");
    let level = 0.01 * cx.get("depth");
    let hole = 0.017;
    // Radius of the hollow at the drain, 3 cm below the bottom, from `h = Γ² / (8π² g r²)`.
    let open = circulation / (2.0 * PI * (2.0 * g * (level + 0.03)).sqrt());
    let mut track = Track::new(cx, seconds);
    let rng = seed(cx, 0x51AF);
    // Water that runs out under its own head; it draws along a tenth of itself in air while the hollow is
    // open (order of magnitude, unverified).
    let free = (1.0 - (open / hole).powi(2)).max(0.1);
    let flow = 0.6 * PI * hole * hole * free * (2.0 * g * level).sqrt();
    if open > 0.0015 {
        let share = (open / hole).min(1.0);
        // Slugs of air: gurgling comes in gulps.
        let mut gulps = Vec::new();
        let range = (track.from - 1.0, track.until());
        chances(
            &rng,
            7.0,
            range,
            |_| 1.0,
            |t, u| {
                gulps.push((t, 0.4 + 0.8 * u(0), 0.05 + 0.10 * u(1)));
            },
        );
        let strength = |t: f64| {
            let s: f64 = gulps
                .iter()
                .filter(|b| t > b.0 && t < b.0 + b.2)
                .map(|b| b.1 * (PI * (t - b.0) / b.2).sin())
                .sum();
            (0.1 + 0.9 * s).min(1.0)
        };
        Swarm::new((1.0e-3, 7e-3), 0.3 * share * flow, 0.5).add(&mut track, &rng, strength)?;
    }
    // Rush of the water at the edge of the drain, half a per mille of bubbles.
    Swarm::new((2e-4, 1e-3), 5e-4 * flow, 1.0)
        .add(&mut track, &rng.with_stream(0x51B0), |_| 1.0)?;
    Ok(vec![track.voice(v(0.0, 0.02, 0.0))])
}

/// The dish on the loudspeaker: its cone moves the air as a piston in a closed box, `p = ρ ω² ξ S / 4πr`.
/// Overtones of a few per cent, as loudspeakers have when they are driven far.
pub(super) fn cornstarch(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let f = cx.get("frequency");
    let w = 2.0 * PI * f;
    let area = PI * 0.075f64.powi(2);
    let p = AIR.0 * w * w * 1e-3 * cx.get("swing") * area / (4.0 * PI);
    let mut track = Track::new(cx, seconds);
    for (n, share) in [(1.0, 1.0), (2.0, 0.02), (3.0, 0.03)] {
        track.ring(0.0, n * f, 0.0, -p * share * n * n, 0.0);
    }
    Ok(vec![track.voice(v(0.0, 0.02, 0.0))])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sounds::check::*;

    /// The tone of the drop on the pond is that of a bubble of some tenths of a millimetre, and it is over
    /// after some hundredths of a second.
    /// Waves of about 1 m that plunged below a cliff of 6 m (Dallas & Tollefsen 2015, figure 3, read off by eye):
    /// 30 dB/Hz near 1 kHz, so some 63 dB from 0.5 to 2.5 kHz; 55 dB/Hz from 30 to 170 Hz, so some 76 dB.
    /// The distance is not given: 15 m is taken, and 8 dB either way.
    #[test]
    fn a_breaker_is_as_loud_as_measured() {
        let e = crate::find("breaking_wave").unwrap();
        let given = [("height".to_string(), 1.0)];
        let list = e
            .listen(crate::library::params(), &given, 0.0, 1.5)
            .unwrap();
        let all = carried(&list, v(15.0, 6.0, 0.0), 0.8);
        let p = &all[(0.3 * RATE) as usize..];
        let whole = band(p, 0.0, 24_000.0);
        let part = |lo, hi| level(p) + 10.0 * (band(p, lo, hi) / whole).log10();
        let (low, high) = (part(30.0, 200.0), part(500.0, 2500.0));
        assert!((low - 76.0).abs() < 8.0, "{low}");
        assert!((high - 63.0).abs() < 8.0, "{high}");
    }

    #[test]
    fn a_drop_plinks() {
        let p = heard_from("pond_ripples", &[], 0.0, 1.0);
        let start = p.iter().position(|x| x.abs() > 1e-5).unwrap() as f64 / RATE;
        assert!((start - 0.025).abs() < 1e-3, "{start}");
        let f = peak_tone(&p, 1000.0, 20_000.0);
        // f a = 3.26 m/s with a between 0.2 and 1 mm.
        assert!((3260.0..16_300.0).contains(&f), "{f}");
        assert!(level(&p[(0.08 * RATE) as usize..]) < 10.0);
    }

    /// As many plinks as drops: the wave that grows fastest on a jet has a length of 9.02 radii (Rayleigh 1879).
    #[test]
    fn the_tap_drips_as_rayleigh_says() {
        let e = crate::find("tap_stream").unwrap();
        let cx = Cx::new(
            crate::library::params(),
            e.inputs,
            &[("height".into(), 0.8)],
            0.0,
        )
        .unwrap();
        let (_, every) = tap_drops(&cx).unwrap().unwrap();
        let u = 6e-6 / (PI * 4e-6);
        assert!((every / (9.02 * 2e-3 / u) - 1.0).abs() < 0.02, "{every}");
    }

    /// Faster water makes more noise, and a smooth stream none.
    #[test]
    fn only_the_rough_tap_sounds() {
        let e = crate::find("jet_transition").unwrap();
        let w = e.listen(crate::library::params(), &[], 0.0, 1.0).unwrap();
        assert!(w[0].pressure.iter().all(|p| *p == 0.0));
        let right: Vec<f64> = w[1].pressure.iter().map(|p| f64::from(*p)).collect();
        assert!(level(&right) > 20.0);
    }

    /// Fresh wind makes more whitecaps: with `U^3.41` 8 to 16 m/s is 10.3 dB.
    #[test]
    fn the_sea_grows_louder_with_the_wind() {
        let l = |wind: f64| level(&heard_from("sea", &[("wind", wind)], 0.0, 3.0));
        let more = l(16.0) - l(8.0);
        assert!((more - 10.3).abs() < 2.5, "{more}");
    }

    /// Bubbles of the soda come up with less than a millimetre, as Liger-Belair (2002) saw them.
    #[test]
    fn soda_bubbles_have_their_size() {
        let e = crate::find("soda").unwrap();
        let cx = Cx::new(crate::library::params(), e.inputs, &[], 0.0).unwrap();
        for (a, every, _) in soda_trains(&cx).unwrap() {
            assert!((1.5e-4..8e-4).contains(&a) && every >= 0.03, "{a}");
        }
    }
}
