//! Water: bubbles that ring under drops and in breaking waves, and bubbles that burst.
//!
//! A bubble close to the surface swells and shrinks; the water does not give way, so the surface above
//! moves the same volume of air, `p = ρ_air V̈ / (4π r)` as from a small source in open air (the ears add
//! the mirror image in the water).
//!
//! Terms: PH-17-022, PH-05-044

use std::f64::consts::PI;

use echo_acoustics::nonlinear_sound::minnaert_frequency;
use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Length, Pressure, Quantity, Time};
use echo_fluid::dispersed::instability::{most_unstable_mode, plateau_rayleigh_growth_rate};
use echo_fluid::dispersed::terminal_velocity::{BubbleInterface, bubble_terminal_velocity};
use echo_hydro::shallow_water::{
    BoundaryCondition, Grid, ManningRoughness, ShallowWaterConfig, solver::ShallowWater2D,
};
use rayon::prelude::*;

use super::noise::{Ring, noise, poisson, samples, single, swarm};
use super::{AIR, RATE, Voice};
use crate::Cx;
use crate::shapes::{V, v};

/// Pressure of the air, Pa.
const ATMOSPHERE: f64 = 101_325.0;
/// First swing of the radius of a new bubble, as a share of it (order of magnitude, unverified).
const SWING: f64 = 0.01;
/// Share of the power of breaking water that leaves as sound into the air. From levels at a shore of 60
/// and 78 dB for waves of 0.4 and 2 m (Bolin & Åbom 2010, as remembered) at an assumed distance of 10 m.
const SURF: f64 = 1.2e-7;

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

struct Water {
    density: f64,
    tension: f64,
    gravity: f64,
}

impl Water {
    fn new(cx: &Cx) -> Result<Self, String> {
        Ok(Self {
            density: cx.si("fluid.existing_s05_b.water_density")?,
            tension: cx.si("fluid.existing_s05_b.surface_tension")?,
            gravity: cx.si("env.planet.surface_gravity")?,
        })
    }

    /// Bubble of the radius `a` (m): tone of Minnaert (1933) and the decay of van den Doel (2005),
    /// `0.13/a + 0.0072 a^(−3/2)`, by heat, viscosity and sound.
    fn bubble(&self, a: f64, rate: f64) -> Result<Ring, String> {
        let hz = minnaert_frequency(
            Length::new(a),
            Pressure::new(ATMOSPHERE),
            Density::new(self.density),
            1.4,
        )
        .map_err(text)?
        .value();
        Ok(Ring {
            hz,
            damping: 0.13 / a + 0.0072 * a.powf(-1.5),
            // V̈ = 4π a³ SWING ω².
            peak: AIR.0 * a.powi(3) * SWING * (2.0 * PI * hz).powi(2),
            rate,
        })
    }

    /// What a drop of the diameter `d` (m) does that hits water at the speed `u`.
    fn splash(&self, d: f64, u: f64) -> Splash {
        let weber = self.density * u * u * d / self.tension;
        let froude = u * u / (self.gravity * d);
        // The cavity pinches off a bubble every time between these curves (Pumphrey & Elmore 1990).
        if (41.3 * froude.powf(0.179)..48.3 * froude.powf(0.247)).contains(&weber) {
            // 15 kHz for drops of 1 mm (Medwin et al. 1992).
            Splash::Always(0.22 * d)
        } else if d > 2.2e-3 && weber > 41.3 * froude.powf(0.179) {
            Splash::Sometimes
        } else {
            Splash::Silent
        }
    }
}

/// Bubbles under a drop.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Splash {
    /// No bubble: the impact alone is hardly heard.
    Silent,
    /// One of this radius, m.
    Always(f64),
    /// Big drops: about every second one (assumed) leaves a bubble of 2 to 10 kHz (Medwin et al. 1992).
    Sometimes,
}

/// Radii of the bubbles of big drops, m.
const BIG: (f64, f64) = (3.3e-4, 1.6e-3);

/// Centres of `n` even steps of the logarithm between `lo` and `hi`.
fn sizes(lo: f64, hi: f64, n: u32) -> impl Iterator<Item = f64> {
    (0..n).map(move |k| lo * (hi / lo).powf((f64::from(k) + 0.5) / f64::from(n)))
}

/// Middles of about `count` equal fields of a rectangle, moved at random inside of their field, and the
/// area of a field.
fn fields(rng: &Rng, lo: (f64, f64), size: (f64, f64), count: f64) -> (Vec<V>, f64) {
    let nx = (count * size.0 / size.1).sqrt().round().clamp(1.0, count);
    let nz = (count / nx).round().max(1.0);
    let places = (0..(nx * nz) as u32)
        .map(|k| {
            let u = |j| 0.5 + 0.6 * (rng.uniform_f64(k, 0, j) - 0.5);
            let (i, j) = (f64::from(k % nx as u32), f64::from(k / nx as u32));
            v(
                lo.0 + (i + u(0)) * size.0 / nx,
                0.0,
                lo.1 + (j + u(1)) * size.1 / nz,
            )
        })
        .collect();
    (places, size.0 * size.1 / (nx * nz))
}

/// Falling speed of rain, m/s (Atlas, Srivastava & Sekhon 1973), for a diameter in m.
fn fall(d: f64) -> f64 {
    (9.65 - 10.3 * (-600.0 * d).exp()).max(0.0)
}

/// Bubbles that rain leaves in a square metre of water per second. The drops are spread like
/// `N₀ exp(−Λd)`; the mean weighted by their shadow, `3/Λ`, is the diameter of the entry, and their
/// shadows add up to its optical depth.
fn rain_bubbles(w: &Water, drop: f64, extinction: f64) -> Result<Vec<Ring>, String> {
    let slope = 3.0 / drop;
    let n0 = extinction * slope.powi(3) / PI;
    let (mut kinds, mut big) = (Vec::new(), 0.0);
    let step = 2e-5;
    for k in 30..300 {
        let d = f64::from(k) * step;
        let hits = n0 * (-slope * d).exp() * step * fall(d);
        match w.splash(d, fall(d)) {
            Splash::Silent => {}
            Splash::Always(a) => kinds.push(w.bubble(a, hits)?),
            Splash::Sometimes => big += 0.5 * hits,
        }
    }
    for a in sizes(BIG.0, BIG.1, 24) {
        kinds.push(w.bubble(a, big / 24.0)?);
    }
    Ok(kinds)
}

fn scaled(kinds: &[Ring], area: f64) -> Vec<Ring> {
    kinds
        .iter()
        .map(|r| Ring {
            rate: r.rate * area,
            ..*r
        })
        .collect()
}

pub(super) fn rain_shower(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let w = Water::new(cx)?;
    let (wide, deep) = (cx.get("width"), cx.get("depth"));
    let kinds = rain_bubbles(&w, 1e-3 * cx.get("drop"), cx.get("optical_depth") / deep)?;
    let rng = Rng::new(1, 0xEA1);
    let (places, area) = fields(&rng, (-0.5 * wide, -deep), (wide, deep), 48.0);
    let kinds = scaled(&kinds, area);
    Ok(places
        .into_par_iter()
        .enumerate()
        .map(|(k, p)| {
            Voice::at(
                p,
                0.0,
                single(swarm(&rng, 1 + k as u32, &kinds, cx.time, seconds)),
            )
        })
        .collect())
}

/// Water of the tap: when and how it meets the water below.
enum Tap {
    /// Drops: seconds between them, time that each needs from the mouth, diameter (m).
    Drops(f64, f64, f64),
    /// Whole stream: its diameter at the end, m.
    Stream(f64),
}

/// The stream of the picture (`tap_stream`): the wave that grows fastest, carried by the fall, cuts it.
fn tap(cx: &Cx, w: &Water) -> Result<(Tap, f64), String> {
    let g = w.gravity;
    let (r0, flow) = (0.5e-3 * cx.get("nozzle"), cx.get("flow") * 1e-6);
    let u0 = flow / (PI * r0 * r0);
    let high = cx.get("height");
    let speed = |s: f64| (u0 * u0 + 2.0 * g * s).sqrt();
    let radius = |s: f64| r0 * (u0 / speed(s)).sqrt();
    let (rho, sigma) = (Density::new(w.density), Quantity::new(w.tension));
    let mode = most_unstable_mode(Length::new(r0), rho, sigma).map_err(text)?;
    let beat = u0 * mode.wavenumber.value();
    let ds = high / 3000.0;
    let (mut s, mut grown) = (0.0, (cx.get("shake") * 1e-3).ln());
    while s < high && grown < -0.03 {
        let k = Quantity::new(beat / speed(s));
        let rate = plateau_rayleigh_growth_rate(k, Length::new(radius(s)), rho, sigma);
        grown += rate.map_or(0.0, |r| r.value()) * ds / speed(s);
        s += ds;
    }
    let every = 2.0 * PI / beat;
    let how = if s < high {
        Tap::Drops(
            every,
            (speed(high) - u0) / g,
            (6.0 * flow * every / PI).cbrt(),
        )
    } else {
        Tap::Stream(2.0 * radius(high))
    };
    Ok((how, speed(high)))
}

/// Water falls into water at the foot of the picture.
pub(super) fn tap_stream(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let w = Water::new(cx)?;
    let rng = Rng::new(1, 0x7A9);
    let (first, count) = samples(cx.time, seconds);
    let out = match tap(cx, &w)? {
        (Tap::Drops(every, falls, d), speed) => {
            let mut out = vec![0.0; count];
            let splash = w.splash(d, speed);
            // The cavity closes after about √(d/g) (order of magnitude).
            let late = falls + (d / w.gravity).sqrt();
            let from = ((cx.time - late - 0.2) / every).floor() as i64;
            let to = ((cx.time + seconds - late) / every).ceil() as i64;
            for n in from..=to {
                let u = |k| rng.uniform_f64(n as u32, 0, k);
                let a = match splash {
                    Splash::Always(a) => a,
                    Splash::Sometimes if u(0) < 0.5 => BIG.0 * (BIG.1 / BIG.0).powf(u(1)),
                    _ => continue,
                };
                let start = (n as f64 * every + late) * RATE - first as f64;
                w.bubble(a, 0.0)?.add(&mut out, start);
            }
            out
        }
        (Tap::Stream(d), speed) => {
            let flow = cx.get("flow") * 1e-6;
            let froude = speed * speed / (w.gravity * d);
            // Air that a plunging stream takes along: Bin (1993). Below about 1 m/s it takes none.
            let share = 0.04 * froude.powf(0.28) * (cx.get("height") / d).powf(0.4);
            let air = if speed > 1.0 { share * flow } else { 0.0 };
            let radii: Vec<f64> = sizes(3e-4, 2.5e-3, 24).collect();
            let volume = |a: f64| 4.0 / 3.0 * PI * a.powi(3);
            let mean = radii.iter().map(|a| volume(*a)).sum::<f64>();
            let kinds = radii
                .iter()
                .map(|a| w.bubble(*a, air / mean))
                .collect::<Result<Vec<_>, _>>()?;
            swarm(&rng, 1, &kinds, cx.time, seconds)
        }
    };
    Ok(vec![Voice::at(v(0.0, 0.0, 0.0), 0.0, single(out))])
}

/// Fine steps in a sample for the bursts.
const FINE: usize = 16;

/// Burst of a bubble of the radius `a` at the surface: the film opens from the middle, and the gas of the
/// bubble swings in the hole as in a bottle (Spiel 1992). Pressure at 1 m, in fine steps, without the
/// part above 20 kHz.
fn burst(w: &Water, a: f64) -> Vec<f64> {
    let volume = 4.0 / 3.0 * PI * a.powi(3);
    // Small bubbles lie nearly under water; only a cap of this radius shows.
    let cap = 2.0 / 3f64.sqrt() * a * a / (w.tension / (w.density * w.gravity)).sqrt();
    let cap = cap.min(a);
    // Film a²/(20 m) thick (Lhuissier & Villermaux 2012), but not below 0.1 µm (assumed); its edge runs
    // with √(2σ/(ρh)) (Taylor, Culick).
    let film = (a * a / 20.0).max(1e-7);
    let edge = (2.0 * w.tension / (w.density * film)).sqrt();
    let dt = 1.0 / (RATE * FINE as f64);
    let (rho, c) = AIR;
    let stiff = 1.4 * ATMOSPHERE / volume;
    let w2 = stiff * 2.0 * cap / rho;
    let drag = rho * w2 / (2.0 * PI * c);
    // Overpressure and flow through the hole of the conductance 2r. Substeps for the quick swing.
    let (mut p, mut q) = (2.0 * w.tension / a, 0.0);
    let sub = 8;
    let raw: Vec<f64> = (0..60 * FINE)
        .map(|i| {
            let mut mean = 0.0;
            for j in 0..sub {
                let t = (i as f64 + (f64::from(j) + 0.5) / f64::from(sub)) * dt;
                let slope = 2.0 * (edge * t).min(cap) / rho * (p - drag * q);
                q += slope * dt / f64::from(sub);
                p -= stiff * q * dt / f64::from(sub);
                mean += slope / f64::from(sub);
            }
            rho / (4.0 * PI) * mean
        })
        .collect();
    // Windowed sinc with its edge at 20 kHz.
    let half = 12 * FINE as i64;
    let edge = 2.0 * 20_000.0 * dt;
    let kernel: Vec<f64> = (-half..=half)
        .map(|k| {
            let x = PI * edge * k as f64;
            let sinc = if k == 0 { 1.0 } else { x.sin() / x };
            edge * sinc * (0.5 * PI * k as f64 / (half + 1) as f64).cos().powi(2)
        })
        .collect();
    (0..raw.len() + 2 * half as usize)
        .map(|i| {
            (0..kernel.len().min(i + 1))
                .filter_map(|k| raw.get(i - k).map(|r| r * kernel[k]))
                .sum()
        })
        .collect()
}

/// Train of bubbles of the soda: seconds between them, time at which one reaches the surface, and its
/// radius then.
struct Train {
    every: f64,
    arrives: f64,
    radius: f64,
}

/// The trains of the picture (`soda`), with the same random numbers.
fn trains(cx: &Cx, w: &Water) -> Result<Vec<Train>, String> {
    let growth = cx.get("fizz") * 1e-3;
    let rng = Rng::new(cx.count("seed") as u64, 0x50DA);
    (0..cx.count("trains") as u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let start = if u(1) < 0.4 {
                0.01 + 0.06 * u(3)
            } else {
                0.0066
            };
            let every = 0.03 + 0.12 * u(4);
            let (mut t, mut y, mut a) = (0.0, start, 1e-4);
            while y + a < 0.1 - 2e-4 {
                let dt = 2e-3;
                let rise = bubble_terminal_velocity(
                    Length::new(a),
                    Density::new(w.density),
                    Density::new(1.8),
                    Acceleration::new(w.gravity),
                    Quantity::new(1.0e-3),
                    Quantity::new(1.8e-5),
                    BubbleInterface::Contaminated,
                );
                y += rise.map_err(text)?.value() * dt;
                a += growth * dt;
                t += dt;
            }
            Ok(Train {
                every,
                arrives: t - every * u(5),
                radius: a,
            })
        })
        .collect()
}

pub(super) fn soda(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let w = Water::new(cx)?;
    let (first, count) = samples(cx.time, seconds);
    let mut out = vec![0.0; count];
    for train in trains(cx, &w)? {
        let wave = burst(&w, train.radius);
        let from = ((cx.time - 0.01 - train.arrives) / train.every).ceil() as i64;
        let to = ((cx.time + seconds - train.arrives) / train.every).floor() as i64;
        for n in from..=to {
            let t = train.arrives + n as f64 * train.every;
            let at = ((t * RATE - first as f64) * FINE as f64).round() as i64;
            let begin = at.div_euclid(FINE as i64) + 1;
            for (i, o) in out.iter_mut().enumerate().skip(begin.max(0) as usize) {
                let Some(p) = wave.get((i as i64 * FINE as i64 - at) as usize) else {
                    break;
                };
                *o += p;
            }
        }
    }
    Ok(vec![Voice::at(v(0.0, 0.1, 0.0), 0.0, single(out))])
}

/// Spectral density of breaking water with a mean square of 1. Bubbles as Deane & Stokes (2002) counted
/// them, `a^(−3/2)` below 1 mm and `a^(−10/3)` above; and clouds of them that swing as one, a tenth of
/// air, up to the radius `cloud` (m), with a third of the power (assumed).
fn surf(w: &Water, cloud: f64) -> Result<impl Fn(f64) -> f64 + Sync + use<>, String> {
    let mut kinds = Vec::new();
    let mut total = 0.0;
    for a in sizes(1e-4, 1e-2, 80) {
        let x = a / 1e-3;
        // Even steps of the logarithm: number × a.
        let n = x * x.powf(if x < 1.0 { -1.5 } else { -10.0 / 3.0 });
        let r = w.bubble(a, n)?;
        total += r.power();
        kinds.push(r);
    }
    for r in sizes(0.1 * cloud, cloud, 12) {
        // A cloud of the radius R with the share β of air swings like a bubble of R √β.
        let mut k = w.bubble(r * 0.1f64.sqrt(), 1.0)?;
        k.damping = 0.1 * 2.0 * PI * k.hz;
        k.rate = 0.5 * total / 12.0 / k.power();
        kinds.push(k);
    }
    let table: Vec<f64> = (0..=4800)
        .map(|k| {
            let f = 5.0 * f64::from(k);
            kinds.iter().map(|r| r.density(f)).sum::<f64>() / (1.5 * total)
        })
        .collect();
    Ok(move |f: f64| table[((f / 5.0).round() as usize).min(4800)])
}

/// Mean square of the pressure at 1 m in open air of water that breaks with `watt`. Half of the space is
/// water, whose mirror image the ears add: `W ρc/(2π)` is four times this.
fn surf_square(watt: f64) -> f64 {
    SURF * watt * AIR.0 * AIR.1 / (8.0 * PI)
}

/// Power that waves lose in a square metre of open sea, W: `100 ρ u*³` (Craig & Banner 1994) with the
/// drag of Wu (1982). Whitecaps begin at 3 to 5 m/s.
fn whitecap_power(wind: f64) -> f64 {
    let drag = (0.8 + 0.065 * wind) * 1e-3;
    let friction = wind * (drag * AIR.0 / 1025.0).sqrt();
    100.0 * 1025.0 * friction.powi(3) * ((wind - 3.0) / 2.0).clamp(0.0, 1.0)
}

pub(super) fn sea(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let mut w = Water::new(cx)?;
    w.density = 1025.0;
    let g = w.gravity;
    let wind = cx.of_air("wind", |a| a.wind[0].hypot(a.wind[1]))?.max(0.5);
    let size = cx.get("size");
    let watt = whitecap_power(wind) * size * size;
    // Period of the highest waves, as in the picture, and their length.
    let fetch = cx.get("fetch") * 1e3;
    let peak = (22.0 * (g * g / (wind * fetch)).cbrt()).max(0.855 * g / wind);
    let period = 2.0 * PI / peak;
    let long = g * period * period / (2.0 * PI);
    // A crest breaks over about a tenth of a wave length each way (assumed), and roars for a fifth of the
    // period. New foam per second: Monahan & O'Muircheartaigh (1980) over its life of 3.85 s.
    let foam = (3.84e-6 * wind.powf(3.41)).min(0.5) / 3.85 * size * size;
    let rate = (foam / (0.1 * long).powi(2)).max(1e-3);
    let last = 0.2 * period;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x5EA);
    let (places, _) = fields(&rng, (-0.5 * size, -0.5 * size), (size, size), 49.0);
    // Breakers: place, start, energy.
    let mut breakers: Vec<Vec<(f64, f64)>> = vec![Vec::new(); places.len()];
    let from = (cx.time - 8.0 * last).floor() as i64;
    for k in from..(cx.time + seconds).ceil() as i64 {
        let u = |n: u32| rng.uniform_f64(k as u32, 1, n);
        let gauss = (-2.0 * (1.0 - u(1)).ln()).sqrt() * (2.0 * PI * u(2)).cos();
        for n in 0..poisson(rate, u(0), gauss) as u32 {
            let at = (u(10 + 3 * n) * places.len() as f64) as usize;
            let energy = -watt / rate * (1.0 - u(11 + 3 * n)).ln();
            breakers[at].push((k as f64 + u(12 + 3 * n), energy));
        }
    }
    let density = surf(&w, (0.02 * long).clamp(0.05, 0.6))?;
    Ok(places
        .into_par_iter()
        .zip(breakers)
        .enumerate()
        .filter(|(_, (_, list))| watt > 0.0 && !list.is_empty())
        .map(|(k, (p, list))| {
            let power = |t: f64| -> f64 {
                list.iter()
                    .map(|(start, energy)| {
                        let x = ((t - start) / last).max(0.0);
                        energy / last * x * (-x).exp()
                    })
                    .sum()
            };
            let out = shaped(&rng, 1 + k as u32, &density, cx.time, seconds, power);
            Voice::at(p, 0.0, out)
        })
        .collect())
}

/// Noise of water that breaks with the power `watt(t)`.
fn shaped(
    rng: &Rng,
    key: u32,
    density: impl Fn(f64) -> f64,
    time: f64,
    seconds: f64,
    watt: impl Fn(f64) -> f64,
) -> Vec<f32> {
    let mut out = noise(rng, key, 8192, density, time, seconds);
    // The strength changes slowly: every 2 ms is enough.
    let step = 96;
    let level = |i: usize| surf_square(watt(time + (i * step) as f64 / RATE)).sqrt();
    let mut next = level(0);
    for (i, part) in out.chunks_mut(step).enumerate() {
        let now = next;
        next = level(i + 1);
        for (k, p) in part.iter_mut().enumerate() {
            *p *= now + (next - now) * k as f64 / step as f64;
        }
    }
    single(out)
}

/// Pillars of the picture (`dam_break`), m.
const PILLARS: [(f64, f64); 3] = [(0.1, 0.0), (0.45, 0.24), (0.45, -0.24)];

/// Cells of 2 cm along the channel of the picture.
const PICTURE: usize = 100;

/// What the water of the broken dam loses, W, every [`DamPower::STEP`] seconds.
struct DamPower {
    /// At each pillar.
    pillars: [Vec<f64>; 3],
    /// Front of the flood: place along the channel (m) and power, while it is in the channel.
    front: Vec<(f64, f64)>,
}

impl DamPower {
    const STEP: f64 = 0.02;

    /// The flow of the picture on a grid of 2 cm, for `seconds` from the opening of the gate on. The
    /// channel goes on for 2 m behind the picture, which keeps the open end of the grid away.
    fn new(cx: &Cx, w: &Water, seconds: f64) -> Result<Self, String> {
        let (nx, nz, h) = (200usize, 50usize, 0.02);
        let grid = Grid::new(nx, nz, Length::new(h), Length::new(h)).map_err(text)?;
        let r = 0.5 * cx.get("pillar");
        let place = |q: usize| {
            (
                ((q % nx) as f64 + 0.5) * h - 1.0,
                0.5 - ((q / nx) as f64 + 0.5) * h,
            )
        };
        let stone = |q: usize| {
            let (x, z) = place(q);
            PILLARS.iter().any(|p| (x - p.0).hypot(z - p.1) < r)
        };
        let cells = |f: &dyn Fn(usize) -> f64| -> Vec<Length> {
            (0..nx * nz).map(|q| Length::new(f(q))).collect()
        };
        let bed = cells(&|q| if stone(q) { 1.0 } else { 0.0 });
        let mut config = ShallowWaterConfig::new(Acceleration::new(w.gravity));
        config.manning = Some(ManningRoughness::new(0.010));
        config.boundaries.east = BoundaryCondition::Transmissive;
        config.dry_threshold = Length::new(1e-5);
        let mut flow = ShallowWater2D::new(grid, &bed, config).map_err(text)?;
        let (full, film) = (cx.get("depth"), 1e-3 * cx.get("film"));
        flow.set_depth(&cells(&|q| match (place(q).0 < -0.5, stone(q)) {
            (true, _) => full,
            (_, true) => 0.0,
            _ => film,
        }))
        .map_err(text)?;
        let mut out = Self {
            pillars: Default::default(),
            front: Vec::new(),
        };
        let mut fronts: Vec<(f64, f64)> = Vec::new();
        // Steps before the front shows.
        let mut late = 0;
        for _ in 0..(seconds / Self::STEP).ceil() as usize + 1 {
            for (p, list) in PILLARS.iter().zip(&mut out.pillars) {
                // Flow that comes to the pillar a hand's breadth before it: ½ρu³ through its shadow.
                let (mut sum, mut n) = (0.0, 0.0);
                for q in 0..nx * nz {
                    let (x, z) = place(q);
                    if (p.0 - r - 0.09..p.0 - r - 0.04).contains(&x) && (z - p.1).abs() < r {
                        let (i, j) = (q % nx, q / nx);
                        let u = flow.velocity_at(i, j).0.value().max(0.0);
                        sum += 0.5 * w.density * u.powi(3) * flow.depth_at(i, j).value();
                        n += 1.0;
                    }
                }
                list.push(2.0 * r * sum / f64::max(n, 1.0));
            }
            let depth = |i: usize| {
                (0..nz)
                    .filter(|j| !stone(j * nx + i))
                    .map(|j| flow.depth_at(i, j).value())
                    .sum::<f64>()
                    / nz as f64
            };
            let edge = (25..PICTURE).rev().find(|&i| depth(i) > film + 0.03 * full);
            if let Some(i) = edge
                && i < PICTURE - 1
                && fronts.len() == out.pillars[0].len() - 1 - late
            {
                // Mean depth over 5 to 15 cm behind it.
                let behind = (3..8).map(|k| depth(i.saturating_sub(k))).sum::<f64>() / 5.0;
                fronts.push((place(i).0, behind));
            } else if fronts.is_empty() {
                late += 1;
            }
            // Water slower than about 1 m/s takes along no air. The open end of the grid can swing up when
            // slow water reaches it; what follows is not used.
            let left = flow.total_mass().value();
            let failed = flow.advance(Time::new(Self::STEP)).is_err();
            let slow = out.pillars[0].len() > 50 && flow.max_speed().value() < 1.0;
            if failed || slow || flow.total_mass().value() > 1.01 * left {
                break;
            }
        }
        out.front = vec![(-0.5, 0.0); late];
        out.front.extend((0..fronts.len()).map(|k| {
            let (a, b) = (k.saturating_sub(3), (k + 3).min(fronts.len() - 1));
            let run = (fronts[b].0 - fronts[a].0) / ((b - a).max(1) as f64 * Self::STEP);
            (fronts[k].0, bore(w, fronts[k].1, film, run.max(0.0)))
        }));
        Ok(out)
    }

    fn at(list: &[f64], t: f64) -> f64 {
        let x = (t / Self::STEP).max(0.0);
        let i = x as usize;
        let get = |i: usize| list.get(i).copied().unwrap_or(0.0);
        get(i) + (get(i + 1) - get(i)) * x.fract()
    }
}

/// Power that a bore of the depth `high` loses that runs with `speed` over water of the depth `low`, per
/// metre: head `(h₂ − h₁)³/(4 h₁ h₂)` of the hydraulic jump on the flow `h₁ speed`.
fn bore(w: &Water, high: f64, low: f64, speed: f64) -> f64 {
    let step = (high - low).max(0.0);
    w.density * w.gravity * step.powi(3) / (4.0 * high.max(1e-9)) * speed
}

pub(super) fn dam_break(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let w = Water::new(cx)?;
    // After ten seconds the half metre of water behind the gate has long run off.
    let end = (cx.time + seconds).min(10.0);
    let flow = DamPower::new(cx, &w, end)?;
    let rng = Rng::new(1, 0xDA3);
    let density = surf(&w, 0.3 * cx.get("depth"))?;
    let mut voices = Vec::new();
    for ((p, list), k) in PILLARS.iter().zip(&flow.pillars).zip(1..) {
        let watt = |t: f64| DamPower::at(list, t);
        let out = shaped(&rng, k, &density, cx.time, seconds, watt);
        voices.push(Voice::at(
            v(p.0 - 0.5 * cx.get("pillar"), 0.05, p.1),
            0.0,
            out,
        ));
    }
    let list: Vec<f64> = flow.front.iter().map(|f| f.1).collect();
    let mut front = Voice::at(
        v(0.0, 0.03, 0.0),
        0.0,
        shaped(&rng, 9, &density, cx.time, seconds, |t| {
            DamPower::at(&list, t)
        }),
    );
    // The front runs down the channel.
    let path: Vec<(f64, V)> = flow
        .front
        .iter()
        .enumerate()
        .map(|(k, f)| (k as f64 * DamPower::STEP - cx.time, v(f.0, 0.03, 0.0)))
        .collect();
    if !path.is_empty() {
        front.path = path;
    }
    voices.push(front);
    Ok(voices)
}

#[cfg(test)]
mod tests {
    use super::super::noise::measure::*;
    use super::*;
    use crate::library;
    use echo_light::integrator::PrimitiveShape;

    fn voices(id: &str, given: &[(&str, f64)], time: f64, seconds: f64) -> Vec<Voice> {
        let given: Vec<_> = given.iter().map(|(k, x)| (k.to_string(), *x)).collect();
        let e = crate::find(id).unwrap();
        e.listen(library::params(), &given, time, seconds).unwrap()
    }

    fn context(id: &str, time: f64) -> Cx<'static> {
        let e = crate::find(id).unwrap();
        Cx::new(library::params(), e.inputs, &[], time).unwrap()
    }

    /// Mean square at a place in open air over reflecting water, without losses.
    fn over_water(voices: &[Voice], ear: V) -> f64 {
        voices
            .iter()
            .map(|w| 4.0 * square(&w.pressure) / (w.path[0].1 - ear).norm().powi(2))
            .sum()
    }

    /// Minnaert (1933): a bubble with a radius of 1 mm rings at 3.26 kHz. Its quality at 3 kHz is about 25
    /// to 30 (Devin 1959; unverified).
    #[test]
    fn a_bubble_rings_at_the_tone_of_minnaert() {
        let w = Water::new(&context("soda", 0.0)).unwrap();
        let r = w.bubble(1e-3, 0.0).unwrap();
        assert!((r.hz / 3260.0 - 1.0).abs() < 0.01, "{}", r.hz);
        let quality = PI * r.hz / r.damping;
        assert!((20.0..35.0).contains(&quality), "{quality}");
    }

    /// Medwin et al. (1992): of the drops of rain at their full speed, those of 0.8 to 1.1 mm leave a
    /// bubble every time, bigger ones do not up to 2.2 mm. Light rain is loudest near 15 kHz. The curves
    /// of Pumphrey & Elmore must give the same drops.
    #[test]
    fn rain_rings_at_fifteen_kilohertz() {
        let w = Water::new(&context("rain_shower", 0.0)).unwrap();
        let ring: Vec<f64> = (60..220)
            .map(|k| 1e-5 * f64::from(k))
            .filter(|d| matches!(w.splash(*d, fall(*d)), Splash::Always(_)))
            .collect();
        let (lo, hi) = (ring[0], ring[ring.len() - 1]);
        assert!((lo - 0.8e-3).abs() < 0.1e-3, "{lo}");
        assert!((hi - 1.1e-3).abs() < 0.1e-3, "{hi}");
        assert_eq!(w.splash(1.8e-3, fall(1.8e-3)), Splash::Silent);
        let v0 = voices("rain_shower", &[], 0.0, 2.0);
        let hz = loudest_third(&v0[0].pressure, 200.0);
        assert!((12_000.0..19_000.0).contains(&hz), "{hz}");
        // A shower on a lake: 40 to 60 dB for a listener in it (unverified).
        let level = decibel(over_water(&v0, v(0.0, 8.0, -50.0)));
        assert!((35.0..60.0).contains(&level), "{level}");
    }

    /// The drops land when the picture shows them landing: just before, the lowest drop is as far above the
    /// water as it falls in that time.
    #[test]
    fn drops_of_the_tap_land_with_the_picture() {
        let from_higher = |time: f64| {
            let e = crate::find("tap_stream").unwrap();
            let given = [("height".to_string(), 0.5)];
            Cx::new(library::params(), e.inputs, &given, time).unwrap()
        };
        let cx = from_higher(0.0);
        let w = Water::new(&cx).unwrap();
        let (Tap::Drops(every, falls, d), speed) = tap(&cx, &w).unwrap() else {
            panic!("the stream should break")
        };
        // The flow of 6 mL/s leaves in these drops.
        assert!((PI / 6.0 * d.powi(3) / every / 6e-6 - 1.0).abs() < 1e-9);
        let before = 0.01;
        let time = (falls / every).ceil() * every + falls - before;
        let cx = from_higher(time);
        let parts = (crate::find("tap_stream").unwrap().build)(&cx).unwrap();
        let PrimitiveShape::Mesh(m) = &parts.primitives[0].shape else {
            panic!()
        };
        // Lowest drop: its middle is a little less than half of its height above its lowest point.
        let low = m.mesh().vertices.iter().map(|p| p.y).fold(9.0, f64::min);
        assert!((low + 0.5 * d - speed * before).abs() < 0.3 * d, "{low}");
    }

    /// Bubbles under a dripping tap ring at some kHz (Phillips et al. 2018), as loud as 30 to 60 dB at
    /// 1 m (unverified). A whole stream takes along air too, but not when it is slow.
    #[test]
    fn a_tap_plinks() {
        for given in [&[("height", 0.5)][..], &[]] {
            let p = &voices("tap_stream", given, 0.0, 10.0)[0].pressure;
            let hz = loudest_third(p, 100.0);
            assert!((1000.0..11_000.0).contains(&hz), "{hz}");
            let level = decibel(4.0 * square(p));
            assert!((30.0..60.0).contains(&level), "{level}");
        }
        let slow = voices(
            "tap_stream",
            &[("height", 0.05), ("nozzle", 12.0)],
            0.0,
            1.0,
        );
        assert!(square(&slow[0].pressure) == 0.0);
    }

    /// As many bubbles as the picture shows at a moment are those that have left the wall and not yet
    /// arrived; and the fizz is hardly heard at 1 m.
    #[test]
    fn the_fizz_comes_from_the_trains_of_the_picture() {
        let time = 1.234;
        let cx = context("soda", time);
        let w = Water::new(&cx).unwrap();
        let trains = trains(&cx, &w).unwrap();
        let parts = (crate::find("soda").unwrap().build)(&cx).unwrap();
        // The first two parts are the glass and the water. The highest bubble arrives next.
        let shown = parts.primitives[2..].iter().map(|p| match &p.shape {
            PrimitiveShape::Analytic(echo_light::geometry::Shape::Sphere(s)) => s.center.y,
            _ => panic!(),
        });
        let near = shown.filter(|y| *y > 0.09).count() as i64;
        // Bubbles of 0.3 to 0.6 mm rise with 6 to 13 cm/s: the last centimetre takes about 0.1 s.
        let soon: i64 = trains
            .iter()
            .map(|t| {
                let n = |x: f64| ((x - t.arrives) / t.every).floor() as i64;
                n(time + 0.1) - n(time)
            })
            .sum();
        assert!((soon - near).abs() < 12 && near > 10, "{soon} {near}");
        let p = &voices("soda", &[], 0.0, 3.0)[0].pressure;
        let level = decibel(4.0 * square(p));
        assert!((-10.0..25.0).contains(&level), "{level}");
    }

    /// The hole of a bubble is the neck of a bottle: `ω² = c² 2r/V` once the film has gone.
    #[test]
    fn a_burst_swings_like_a_bottle() {
        let w = Water::new(&context("soda", 0.0)).unwrap();
        let a: f64 = 3e-3;
        let p = burst(&w, a);
        let late = &p[20 * FINE..60 * FINE];
        let turns: Vec<usize> = (1..late.len())
            .filter(|&i| late[i - 1] <= 0.0 && late[i] > 0.0)
            .collect();
        let hz = (turns.len() - 1) as f64 * RATE * FINE as f64
            / (turns[turns.len() - 1] - turns[0]) as f64;
        // The hole can not be wider than the bubble.
        let volume = 4.0 / 3.0 * PI * a.powi(3);
        let exact = AIR.1 / (2.0 * PI) * (2.0 * a / volume).sqrt();
        assert!((hz / exact - 1.0).abs() < 0.03, "{hz} {exact}");
    }

    /// Bolin & Åbom (2010) measured 60 dB at a shore with waves of 0.4 m and 78 dB with 2 m (as
    /// remembered, unverified). One share of the power of the waves, `ρg²H²T/(64π)` per metre of
    /// shore, must give both; the distance of 10 m is assumed.
    #[test]
    fn one_share_of_the_power_fits_small_and_high_surf() {
        for (height, period, level) in [(0.4f64, 2.5, 60.0), (2.0, 5.0, 78.0)] {
            let watt = 1025.0 * 9.81 * 9.81 * height.powi(2) * period / (64.0 * PI);
            // Sources along a line: ∫ dx/(r² + x²) = π/r.
            let square = 4.0 * surf_square(watt) * PI / 10.0;
            assert!((decibel(square) - level).abs() < 2.0, "{}", decibel(square));
        }
    }

    /// The sea roars low, and louder with the wind.
    #[test]
    fn the_sea_roars() {
        let ear = v(0.0, 9.0, 0.0);
        let level = |wind: f64| {
            let w = voices("sea", &[("wind", wind)], 0.0, 12.0);
            (decibel(over_water(&w, ear)), w)
        };
        let (fresh, w) = level(8.0);
        assert!((35.0..65.0).contains(&fresh), "{fresh}");
        let (storm, _) = level(20.0);
        // Third power of the friction velocity: about 14 dB, and more from the greater drag.
        assert!((10.0..20.0).contains(&(storm - fresh)), "{fresh} {storm}");
        let loud = w.iter().max_by(|a, b| {
            let s = |w: &Voice| square(&w.pressure);
            s(a).total_cmp(&s(b))
        });
        let hz = loudest_third(&loud.unwrap().pressure, 50.0);
        assert!((60.0..1000.0).contains(&hz), "{hz}");
    }

    /// The flood reaches the first pillar at the time of the exact solution of Stoker, is loudest within
    /// the first second and has run off after some seconds.
    #[test]
    fn the_flood_is_heard_when_it_strikes_the_pillars() {
        let cx = context("dam_break", 0.0);
        let w = Water::new(&cx).unwrap();
        let flow = DamPower::new(&cx, &w, 3.0).unwrap();
        let hit = flow.pillars[0].iter().position(|p| *p > 1.0).unwrap();
        // Depth behind the bore, 0.2 m running over 5 mm: u + 2√(gh) stays the same along the wave.
        let (g, h0, h1) = (9.81f64, 0.2f64, 0.005);
        let run = |h: f64| (g * h * (h + h1) / (2.0 * h1)).sqrt();
        let (mut a, mut b) = (h1, h0);
        for _ in 0..60 {
            let h = 0.5 * (a + b);
            if run(h) * (1.0 - h1 / h) + 2.0 * (g * h).sqrt() < 2.0 * (g * h0).sqrt() {
                a = h;
            } else {
                b = h;
            }
        }
        // From the gate at −0.5 m to 6.5 cm before the pillar at 0.1 m with its radius of 6 cm.
        let t = (0.5 + 0.1 - 0.06 - 0.065) / run(a);
        assert!((hit as f64 * DamPower::STEP - t).abs() < 0.04, "{hit} {t}");
        // No more power than the energy of the water, ½ρg h² · 0.5 m · 1 m = 98 J.
        let all: f64 = flow.pillars.iter().flatten().sum::<f64>() * DamPower::STEP;
        let front: f64 = flow.front.iter().map(|f| f.1).sum::<f64>() * DamPower::STEP;
        assert!(
            all > 1.0 && front > 1.0 && all + front < 98.0,
            "{all} {front}"
        );
        let v0 = voices("dam_break", &[], 0.0, 11.0);
        let part = |a: f64, b: f64| {
            v0.iter()
                .map(|w| square(&w.pressure[(a * RATE) as usize..(b * RATE) as usize]))
                .sum::<f64>()
        };
        assert!(part(0.2, 1.0) > 10.0 * part(3.0, 4.0));
        // Inputs at the ends of their ranges can be heard for as long as one likes.
        for given in [
            [("depth", 0.5), ("film", 50.0)],
            [("depth", 0.05), ("film", 50.0)],
        ] {
            let w = voices("dam_break", &given, 0.0, 12.0);
            assert!(w.iter().all(|w| w.pressure.iter().all(|p| p.abs() < 5.0)));
        }
        let level = decibel(4.0 * part(0.2, 1.0));
        assert!((45.0..75.0).contains(&level), "{level}");
    }
}
