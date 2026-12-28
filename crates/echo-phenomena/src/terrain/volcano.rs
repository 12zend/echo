//! Eruption column, pyroclastic flow and geyser.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_light::integrator::extended::Volume;

use super::common::*;
use crate::fields::stretched;
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, Parts, flat, phases, stuff};

/// Eye and target of the sample pictures.
pub(super) const ERUPTION: ([f64; 3], [f64; 3]) = ([0.0, 90.0, 16_500.0], [1100.0, 4700.0, 0.0]);
pub(super) const FLOW: ([f64; 3], [f64; 3]) = ([3900.0, 520.0, 4700.0], [1500.0, 1000.0, 1000.0]);
pub(super) const GEYSER: ([f64; 3], [f64; 3]) = ([6.0, 1.7, 62.0], [2.0, 13.0, 0.0]);

/// Air between the eye and far things: molecules (Rayleigh, 1.2 × 10⁻⁵ 1/m at 550 nm) and fine particles that
/// thin out over 1.5 km. `clear` is the extinction of the particles at the ground, 1/m.
pub(super) fn haze(middle: V, wide: f64, clear: f64) -> Result<Volume, String> {
    let top = 6000.0;
    let sigma = crate::rgb::sampled(|l| {
        let q = 0.55e-6 / l.value();
        1.2e-5 * q.powi(4) + clear * q.powf(1.3)
    });
    let lo = v(middle.x - wide, middle.y - 200.0, middle.z - wide);
    stretched(
        (lo, v(middle.x + wide, middle.y + top, middle.z + wide)),
        [2, 30, 2],
        move |p| (-(p.y - middle.y).max(0.0) / 1500.0).exp(),
        flat(0.0),
        sigma,
        phases::hg(0.5)?,
    )
}

/// Rise of a hot column in still air with the stability `n2` (1/s²), averaged over its width: volume, momentum
/// and buoyancy after Morton, Taylor & Turner (1956), air drawn in at 0.13 of the mean
/// speed (their 0.093 for a bell-shaped profile, times √2). `f` is the flux of
/// buoyancy over π (m⁴/s³), `r0` and `w0` the radius and the speed at the vent. `(height, radius, speed)`
/// until it stops.
pub(super) fn column(f: f64, n2: f64, r0: f64, w0: f64) -> Vec<(f64, f64, f64)> {
    let draw = 0.13;
    let slope = |y: [f64; 3]| {
        let m = y[1].max(0.0).sqrt();
        [2.0 * draw * m.sqrt(), 2.0 * y[2] * y[0], -n2 * y[0]]
    };
    let h = 5.0 * (f / n2.powf(1.5)).powf(0.25) / 4000.0;
    let mut y = [r0 * r0 * w0, (r0 * w0).powi(4), f];
    let mut out = Vec::new();
    let mut z = 0.0;
    while y[1] > 0.0 && out.len() < 40_000 {
        let m = y[1].sqrt();
        out.push((z, y[0] / m.sqrt(), m / y[0]));
        let add = |a: [f64; 3], b: [f64; 3], k: f64| [0, 1, 2].map(|i| a[i] + k * b[i]);
        let k1 = slope(y);
        let k2 = slope(add(y, k1, 0.5 * h));
        let k3 = slope(add(y, k2, 0.5 * h));
        let k4 = slope(add(y, k3, h));
        y = [0, 1, 2].map(|i| y[i] + h / 6.0 * (k1[i] + 2.0 * (k2[i] + k3[i]) + k4[i]));
        z += h;
    }
    out
}

/// Speed (m/s) of ash and steam at the vent and pressure (Pa) at which the magma breaks up, for the share
/// `water` of water at 1100 K: it dissolves as the root of the pressure, bursts when three quarters of the
/// foam are gas, and the steam that is free then expands to the pressure of the air.
pub(crate) fn blast(water: f64) -> Option<(f64, f64)> {
    let free = |p: f64| (water - 4.11e-6 * p.sqrt()).max(0.0);
    let share = |p: f64| {
        let steam = free(p) * 461.5 * 1100.0 / p;
        steam / (steam + (1.0 - free(p)) / 2400.0)
    };
    let (mut lo, mut hi) = (1.0e5, 3.0e8);
    if share(lo) < 0.75 {
        return None;
    }
    for _ in 0..80 {
        let m = 0.5 * (lo + hi);
        if share(m) > 0.75 {
            lo = m;
        } else {
            hi = m;
        }
    }
    let speed = (2.0 * free(lo) * 461.5 * 1100.0 * (lo / 1.0e5).ln()).sqrt();
    Some((speed, lo))
}

const HIGH: f64 = 2300.0;
const CRATER: f64 = 260.0;

/// Stratovolcano: steep above, flat below, cut by gullies, with a crater.
fn cone(x: f64, z: f64) -> f64 {
    let r = x.hypot(z);
    let (s, c) = z.atan2(x).sin_cos();
    let shape = HIGH * (-r / 3300.0).exp();
    let k = (r / 900.0).ln();
    // Gullies run down the slope and join: finer near the top.
    let gully = |n: f64, seed: u64| noise(seed, v(n * c, 0.7 * k, n * s), 1).abs();
    let cut = 0.55 * gully(7.0, 41) + 0.3 * gully(17.0, 42) + 0.15 * gully(38.0, 43);
    let deep = 0.21 * shape * step(CRATER, 1500.0, r) * step(9000.0, 3500.0, r);
    let rim = shape
        .min(HIGH * (-CRATER / 3300.0f64).exp() + 60.0 * noise(44, v(3.0 * c, 0.0, 3.0 * s), 2));
    let bowl = if r < CRATER {
        rim - 0.9 * (CRATER - r)
    } else {
        rim
    };
    let hills =
        70.0 * (1.0 + noise(45, v(x, 0.0, z) * (1.0 / 1700.0), 5)) * step(2500.0, 9000.0, r);
    bowl + deep * (cut - 0.5) + hills + 9.0 * noise(46, v(x, 0.0, z) * (1.0 / 130.0), 4)
}

/// Slopes of the volcano: woods below, loose ash and old lava above.
fn slopes(s: &Surf) -> Result<Vec<echo_light::integrator::Primitive>, String> {
    painted(
        s,
        |m, n| {
            let edge = 1050.0 + 260.0 * noise(51, m * (1.0 / 500.0), 5);
            if m.y < edge - 900.0 * (0.80 - n.y).max(0.0) {
                0
            } else if n.y < 0.80 + 0.06 * noise(52, m * (1.0 / 90.0), 3) {
                2
            } else {
                1
            }
        },
        vec![
            stuff::hillside(1301)?,
            earth(
                &[
                    [0.05, 0.043, 0.038],
                    [0.10, 0.088, 0.078],
                    [0.17, 0.145, 0.125],
                ],
                420.0,
                4.0,
                0.8,
                1302,
            )?,
            stuff::cliff("rock_basalt_fresh", 1303)?,
        ],
    )
}

/// Radius (m) of a jet that carries `rate` kg/s with the density `density` at `speed`.
pub(crate) fn vent(rate: f64, density: f64, speed: f64) -> f64 {
    (rate / (PI * density * speed)).sqrt()
}

pub(super) fn eruption(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let seed = cx.count("seed") as u64;
    let rate = 1e6 * cx.get("rate");
    let wind = cx.get("wind");
    let Some((speed, _)) = blast(0.01 * cx.get("water")) else {
        return Err("水の少ないマグマは泡で砕けず、噴煙にならない".into());
    };
    // Heat of the ash above that of the air (700 K, 1100 J/(kg K)) warms the air that it draws in.
    let (air, warm, n2) = (1.0, 270.0, 1.1e-4);
    let lift = g * rate * 1100.0 * 700.0 / (air * 1005.0 * warm) / PI;
    // The jet keeps its momentum until it has drawn in enough air: the start has the density of air.
    let r0 = vent(rate, air, speed);
    let rise = column(lift, n2, r0, speed);
    let top = rise[rise.len() - 1].0;
    // Time of the way up. The front of a new plume climbs at 0.6 of the speed behind it (Turner 1962).
    let mut clock = Vec::with_capacity(rise.len());
    let (mut age, mut long) = (0.0, 0.0);
    for w in rise.windows(2) {
        clock.push((age, long));
        age += (w[1].0 - w[0].0) / w[0].2.max(1.0);
        long += (w[1].0 - w[0].0) / w[0].1;
    }
    clock.push((age, long));
    let at = |z: f64| {
        let i = rise.partition_point(|s| s.0 < z).min(rise.len() - 1);
        (rise[i].1, clock[i])
    };
    let run = 0.6 * cx.time;
    let front = clock
        .iter()
        .position(|c| c.0 > run)
        .map_or(top, |i| rise[i].0);
    let vent = cone(CRATER, 0.0) - 60.0;
    // Neutral level, and the cloud that spreads there: R = (3 λ N V t² / 2π)^(1/3) (Woods & Kienle 1994).
    let level = 0.76 * top;
    let i = rise.partition_point(|s| s.0 < level).min(rise.len() - 1);
    let volume = PI * rise[i].1.powi(2) * rise[i].2;
    let since = (cx.time - clock[i].0 / 0.6).max(0.0);
    let wide = (3.0 * 0.2 * n2.sqrt() * volume * since * since / (2.0 * PI)).cbrt();
    let thick = 0.13 * top * step(0.0, 0.3 * top, wide);
    let bend = |z: f64| wind * at(z.min(0.93 * top)).1.0 * (z / top).powf(0.5);
    let half = 1.25 * wide.max(1.3 * rise[i].1) + 800.0;
    let mid = 0.5 * bend(level);
    let high = 1.06 * top + 500.0;
    let n = [190usize, 210, 190];
    let cell = 2.0 * half / n[0] as f64;
    let field = |p: V| {
        let y = p.y - vent;
        if y < -120.0 {
            return 0.0;
        }
        let (r, (_, along)) = at(y.max(0.0));
        let r = r.min(0.21 * y.max(0.0) + r0 + 60.0);
        let x = p.x - bend(y.max(0.0));
        let d = x.hypot(p.z) / r;
        // The lumps are as large as the column is wide and turn over as they climb.
        let mut inside: f64 = -1.0;
        if y < front && d < 2.0 {
            let q = v(x / r, along - 0.035 * cx.time, p.z / r) * 1.45;
            let lump = 0.62 + 0.75 * billow(seed, q, 5);
            // The young front is a round head.
            let head = ((front - y) / (1.1 * r)).clamp(0.0, 1.0);
            inside = lump * (1.0 - (1.0 - head).powi(2)).sqrt() - d;
        }
        if wide > 0.0 {
            let x = p.x - bend(level) - 0.35 * wind * since;
            let rho = x.hypot(p.z) / wide;
            if rho < 1.5 {
                let q = v(x, 1.7 * (y - level), p.z) * (1.0 / (0.12 * top));
                let lump = 0.75 + 0.55 * billow(seed + 5, q, 5);
                let sheet = 1.0 - (rho / lump).powi(4) - ((y - level) / (thick * lump)).powi(2);
                inside = inside.max(sheet);
            }
        }
        step(-0.03, 0.12, inside)
    };
    // A cubic metre of the column stops light within metres. The table cannot show less than a cell, so the
    // cloud is made just thick enough to be opaque in one.
    let load = rate / (PI * rise[i].1.powi(2) * rise[i].2);
    let sigma = (load * 3.0 / (2.0 * 2500.0 * 3.0e-5)).min(5.0 / cell);
    let kept = |nm: f64| 0.70 + 0.09 * ((nm - 400.0) / 300.0).clamp(0.0, 1.0);
    let cloud = stretched(
        (
            v(mid - half, vent - 120.0, -half),
            v(mid + half, vent + high, half),
        ),
        n,
        field,
        crate::rgb::sampled(|l| sigma * (1.0 - kept(l.value() * 1e9))),
        crate::rgb::sampled(|l| sigma * kept(l.value() * 1e9)),
        phases::hg(0.4)?,
    )?;
    let land = vista(ERUPTION, (120.0, 70_000.0), (900, 620), cone);
    Ok(Parts {
        primitives: slopes(&land)?,
        volumes: vec![cloud, haze(v(0.0, 0.0, 0.0), 60_000.0, 1.2e-5)?],
        ..Parts::default()
    })
}

/// Front of a flow of gas and ash on level ground, `volume` m² across a metre of its width: box model of Dade &
/// Huppert (1995) with 0.5 % of ash that settles at 0.3 m/s. `(time, distance, share of ash)`.
pub(super) fn run_out(volume: f64, g: f64) -> Vec<(f64, f64, f64)> {
    let (dt, settle) = (0.25, 0.3);
    let reduced = 2400.0 / 0.6 * g;
    let slope = |y: [f64; 2]| {
        let h = volume / y[0];
        [
            1.19 * (reduced * y[1].max(0.0) * h).sqrt(),
            -settle * y[1].max(0.0) / h,
        ]
    };
    let mut y = [100.0, 0.005];
    (0..2400)
        .map(|i| {
            let out = (f64::from(i) * dt, y[0], y[1]);
            let k = slope(y);
            let k = slope([y[0] + 0.5 * dt * k[0], y[1] + 0.5 * dt * k[1]]);
            y = [y[0] + dt * k[0], y[1] + dt * k[1]];
            out
        })
        .collect()
}

pub(super) fn pyroclastic_flow(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let seed = cx.count("seed") as u64;
    let volume = 1e5 * cx.get("volume");
    let path = run_out(volume, g);
    let arrival = |s: f64| {
        let i = path.partition_point(|p| p.1 < s).min(path.len() - 1);
        path[i].0
    };
    let i = path.partition_point(|p| p.0 < cx.time).min(path.len() - 1);
    let front = path[i].1;
    let dense = volume / front;
    // It follows a valley down the flank, towards +x and +z.
    let heading: f64 = 0.62;
    let line = |s: f64| heading + 0.16 * (s / 1100.0).sin();
    let place = |x: f64, z: f64| {
        let s = x.hypot(z) - CRATER;
        let off = (z.atan2(x) - line(s)) * x.hypot(z);
        (s, off)
    };
    let ground = |x: f64, z: f64| {
        let (s, off) = place(x, z);
        let valley = 90.0 * (-(off / 230.0).powi(2)).exp() * step(0.0, 900.0, s);
        cone(x, z) - if off.abs() < 1200.0 { valley } else { 0.0 }
    };
    let half_width = |s: f64| 130.0 + 0.10 * s.max(0.0);
    // The hot cloud above the dense foot draws in air and rises.
    let climb = cx.get("climb");
    let (c, sn) = (heading.cos(), heading.sin());
    let reach = front + CRATER + 500.0;
    let lo = v(-300.0, 100.0, -300.0);
    let hi = v(
        (reach * c + 900.0).max(1500.0),
        3300.0,
        (reach * sn + 900.0).max(1500.0),
    );
    let n = [230usize, 150, 230];
    let cell = (hi.x - lo.x) / n[0] as f64;
    let field = |p: V| {
        let (s, off) = place(p.x, p.z);
        if s > front + 250.0 || p.x.hypot(p.z) < 0.4 * CRATER {
            return 0.0;
        }
        let y = p.y - ground(p.x, p.z);
        if y < -60.0 {
            return 0.0;
        }
        let age = (cx.time - arrival(s.max(0.0))).max(0.0);
        let tall = 2.2 * dense + climb * age.powf(0.9) + 40.0;
        let wide = half_width(s) + 0.45 * climb * age;
        if y > 1.7 * tall || off.abs() > 1.8 * wide {
            return 0.0;
        }
        // Lumps grow with the age of the cloud and are carried along with it.
        let size = 70.0 + 0.32 * tall;
        let drift = 0.45 * age;
        let q = v(p.x - drift * c, p.y - 0.5 * climb * age, p.z - drift * sn) * (1.0 / size);
        let lump = 0.55 + 0.9 * billow(seed, q, 5);
        let nose = ((front - s) / (0.8 * tall + 60.0)).clamp(-1.0, 1.0);
        let round = if nose < 0.0 {
            nose
        } else {
            (1.0 - (1.0 - nose).powi(2)).sqrt()
        };
        let inside = lump * (0.35 + 0.65 * round)
            - ((y.max(0.0) / tall).powi(2) + (off / wide).powi(2)).sqrt();
        step(-0.03, 0.12, inside) * f64::from(u8::from(round > -0.4))
    };
    let sigma = 5.0 / cell;
    let kept = |nm: f64| 0.50 + 0.08 * ((nm - 400.0) / 300.0).clamp(0.0, 1.0);
    let cloud = stretched(
        (lo, hi),
        n,
        field,
        crate::rgb::sampled(|l| sigma * (1.0 - kept(l.value() * 1e9))),
        crate::rgb::sampled(|l| sigma * kept(l.value() * 1e9)),
        phases::hg(0.4)?,
    )?;
    let land = vista(FLOW, (60.0, 40_000.0), (1000, 640), ground);
    let mut primitives = slopes(&land)?;
    // Trees near the eye, thinner towards the upper edge of the woods.
    let rng = Rng::new(seed, 0xF10);
    let eye = FLOW.0;
    let ahead = (FLOW.1[2] - eye[2]).atan2(FLOW.1[0] - eye[0]);
    let places: Vec<(V, f64)> = (0..26_000u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 2, k);
            let r = 40.0 + 2900.0 * u(0).powf(0.62);
            let a = ahead + 1.3 * (u(1) - 0.5);
            let (x, z) = (eye[0] + r * a.cos(), eye[2] + r * a.sin());
            let y = ground(x, z);
            let p = v(x, y - 0.5, z);
            let (s, off) = place(x, z);
            let burnt = s < front + 150.0 && off.abs() < 1.3 * half_width(s);
            let open = noise(53, p * (1.0 / 170.0), 4) + (y - 300.0) / 1100.0 > 0.45;
            (!burnt && !open)
                .then(|| (p, (9.0 + 13.0 * u(2)) * (1.0 - 0.4 * step(300.0, 900.0, y))))
        })
        .collect();
    primitives.extend(conifers(&rng, 310, &places, |_| v(0.0, 0.0, 0.0))?);
    Ok(Parts {
        primitives,
        volumes: vec![cloud, haze(v(0.0, 0.0, 0.0), 40_000.0, 1.5e-5)?],
        ..Parts::default()
    })
}

/// Boiling point (K) of water at the pressure `p` (Pa): Clausius and Clapeyron with a latent heat that falls
/// with the temperature and the density of real steam (steam tables, rounded).
pub(super) fn boil(p: f64) -> f64 {
    let n = 400;
    let h = (p / 101_325.0).ln() / f64::from(n);
    let slope = |u: f64, t: f64| {
        let l = 40_660.0 - 52.0 * (t - 373.15);
        (1.0 - 0.015 * (0.62 * u).exp()) * 8.314 * t * t / l
    };
    let mut t = 373.15;
    for i in 0..n {
        let u = f64::from(i) * h;
        let k = slope(u, t);
        t += h * slope(u + 0.5 * h, t + 0.5 * h * k);
    }
    t
}

/// Speed at the mouth (m/s), density of the mixture (kg/m³) and height (m) of a geyser whose tube holds hot
/// water to the depth `deep`. The water boils under the load above it; let go, a part turns to steam and the
/// heat that this frees drives the rest. The jet is heavier than air and draws it in: height of a turbulent
/// fountain, `2.46 r Fr` (Turner 1966).
pub(super) fn spout(deep: f64, mouth: f64, g: f64) -> (f64, f64, f64) {
    let (c, latent, free) = (4200.0, 2.257e6, 373.15);
    let hot = boil(101_325.0 + 960.0 * g * deep);
    let steam = c * (hot - free) / latent;
    let speed = (2.0 * c * (hot - free - free * (hot / free).ln()))
        .max(0.0)
        .sqrt();
    let density = 1.0 / (steam * 1.673 + (1.0 - steam) / 958.0);
    let heavy = g * (density / 1.1 - 1.0).max(0.05);
    let high = 2.46 * mouth * speed / (heavy * mouth).sqrt();
    (speed, density, high)
}

/// Geyser at a time: speed (m/s) and density (kg/m³) at the mouth when it starts, speed now, height now (m).
pub(crate) struct Play {
    pub(crate) speed: f64,
    pub(crate) density: f64,
    pub(crate) now: f64,
    pub(crate) high: f64,
}

pub(crate) fn play(cx: &Cx, time: f64) -> Result<Play, String> {
    let g = gravity(cx)?;
    let seed = cx.count("seed") as u64;
    let mouth = 0.5 * cx.get("mouth");
    let (speed, density, _) = spout(cx.get("depth"), mouth, g);
    // The hot water that feeds it runs out, and the jet sinks.
    let flow = PI * mouth * mouth * speed * density;
    let last = 1e3 * cx.get("store") / flow;
    let left = (1.0 - time / last).clamp(0.0, 1.0);
    let beat = 1.0 + 0.10 * noise(seed + 3, v(1.1 * time, 0.0, 0.0), 2);
    let (now, _, high) = spout(cx.get("depth") * left.powf(0.6), mouth, g);
    let high = high * beat * step(0.0, 2.5, time);
    Ok(Play {
        speed,
        density,
        now,
        high,
    })
}

pub(super) fn geyser(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x6E15);
    let mouth = 0.5 * cx.get("mouth");
    let Play {
        speed,
        density,
        high,
        ..
    } = play(cx, cx.time)?;
    let wind = cx.get("wind");
    // A mound of sinter that every eruption has added to, with steps where the water stood.
    let ground = |x: f64, z: f64| {
        let r = x.hypot(z);
        let p = v(x, 0.0, z);
        let mound = 1.5 * (-(r / 7.0).powi(2)).exp() + 0.75 * (-(r / 1.7).powi(2)).exp();
        let shelf = mound + 0.10 * noise(61, p * 0.35, 4);
        let level = 0.11;
        let q = shelf / level;
        let terrace = level * (q.floor() + step(0.55, 1.0, q - q.floor()));
        let near = step(16.0, 7.0, r);
        let flat = 0.12 * noise(62, p * 0.12, 5) * step(5.0, 30.0, r);
        let hole = 1.2 * step(1.3 * mouth, 0.7 * mouth, r);
        let hills = 85.0 * step(110.0, 900.0, r) * (0.75 + 0.5 * noise(63, p * (1.0 / 260.0), 4));
        shelf * (1.0 - near) + terrace * near + flat - hole + hills
    };
    let land = vista(GEYSER, (0.4, 6000.0), (900, 620), ground);
    // Hot water runs off in films; where it has cooled below about 70 °C mats of microbes grow, orange and
    // brown (Brock 1978).
    let film = |m: V| {
        let r = m.x.hypot(m.z);
        let (s, c) = m.z.atan2(m.x).sin_cos();
        let lane = noise(64, v(2.6 * c, 0.05 * r, 2.6 * s) + m * 0.03, 4);
        (1.0 - lane.abs() * 7.0) * step(75.0, 20.0, r) + 0.9 * step(6.0, 2.0, r)
    };
    let mut primitives = painted(
        &land,
        |m, _| {
            let r = m.x.hypot(m.z);
            if r > 105.0 + 25.0 * noise(66, m * 0.03, 4) {
                3
            } else if film(m) > 0.25 {
                if r < 13.0 + 6.0 * noise(65, m * 0.2, 3) {
                    1
                } else {
                    2
                }
            } else {
                0
            }
        },
        vec![
            earth(
                &[[0.27, 0.25, 0.21], [0.42, 0.40, 0.35], [0.56, 0.54, 0.49]],
                6.0,
                0.03,
                0.004,
                1311,
            )?,
            stuff::glaze([0.40, 0.36, 0.28], 0.07, 1312)?,
            stuff::glaze([0.27, 0.115, 0.03], 0.09, 1313)?,
            stuff::turf(1314)?,
        ],
    )?;
    let places: Vec<(V, f64)> = (0..5200u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let r = 118.0 + 620.0 * u(0).powf(1.4);
            let a = 2.0 * PI * u(1);
            let (x, z) = (r * a.cos(), r * a.sin());
            let open = noise(67, v(x, 0.0, z) * 0.012, 3) < -0.28;
            (!open && (z < 30.0 || r > 260.0))
                .then(|| (v(x, ground(x, z) - 0.2, z), 9.0 + 11.0 * u(2)))
        })
        .collect();
    primitives.extend(conifers(&rng, 300, &places, |_| v(0.0, 0.0, 0.0))?);
    let mut volumes = Vec::new();
    if high > 0.3 {
        let foot = 1.6;
        // Water: a slim jet that widens as it draws in air; it falls back around itself in ragged sheets.
        let half = 0.30 * high + 3.0;
        let up = 1.25 * high + foot;
        let n = [120usize, 230, 120];
        let cell = 2.0 * half / n[0] as f64;
        let jet = move |p: V| {
            let y = p.y - 0.8;
            if y < -0.4 {
                return 0.0;
            }
            let q = (y / high).max(0.0);
            let lean = 0.012 * wind * y * (0.4 + q);
            let x = p.x - lean;
            let r = x.hypot(p.z);
            // Pulses leave the mouth and slow down on the way.
            let way = high * (1.0 - (1.0 - q.min(1.0)).sqrt());
            let s = v(
                x * 1.1,
                0.33 * way - 0.16 * speed * cx.time * 0.25,
                p.z * 1.1,
            );
            let torn = noise(seed + 11, s * (7.0 / (2.0 + 0.10 * high)), 5);
            let core = mouth + 0.085 * y;
            let tip = 1.0
                + 0.30
                    * noise(
                        seed + 12,
                        v(x, 0.0, p.z) * (6.0 / high) + v(0.0, 0.8 * cx.time, 0.0),
                        3,
                    );
            let up = step(0.0, 0.35, 1.0 + 0.9 * torn - r / core) * step(tip, 0.72 * tip, q);
            // Falling water: thin threads, dense near the jet.
            let ring = mouth + 0.17 * high * (1.0 - q.min(1.0)).powf(0.3);
            let thread = noise(
                seed + 13,
                v(4.0 * x, 0.35 * y + 1.6 * cx.time, 4.0 * p.z),
                3,
            );
            let fall =
                step(1.15, 0.35, r / ring) * step(0.9, 0.55, q) * (0.12 + 0.55 * thread).max(0.0);
            up * (1.0 + 2.0 * (1.0 - q)).max(0.4) + 0.35 * fall
        };
        // Water of the density at the mouth, drops of about a millimetre; opaque within a cell.
        let sigma = (density * 3.0 / (2.0 * 1000.0 * 5e-4)).min(3.0 / cell);
        volumes.push(stretched(
            (v(-half, 0.4, -half), v(half, up, half)),
            n,
            jet,
            flat(0.0),
            flat(sigma * 0.5),
            phases::hg(0.45)?,
        )?);
        // Steam turns to cloud as it cools and drifts off with the wind, lifted by its heat.
        let far = 1.6 * high + 5.0 * wind;
        let steam = move |p: V| {
            let y = p.y - 1.0;
            let x = p.x;
            if y < 0.0 {
                return 0.0;
            }
            // Way of a puff that left the jet at some height: down the wind and up at a few m/s.
            let back = (x / (wind + 0.8)).max(0.0);
            let mid = 0.62 * high + 1.7 * back;
            let wide = 0.17 * high + 0.42 * (back * (wind + 1.2)).powf(0.85);
            let tall = 0.50 * high + 0.30 * wide;
            let size = 0.12 * high + 0.3 * wide;
            let q = v(x - 0.8 * wind * cx.time, y - 1.7 * cx.time, p.z) * (1.0 / size);
            let lump = 0.42 + 1.0 * billow(seed + 14, q, 5);
            let start = if x < 0.0 {
                (x / (0.13 * high)).powi(2)
            } else {
                0.0
            };
            let d = (((y - mid) / tall).powi(2) + (p.z / wide).powi(2) + start).sqrt();
            let thin = 1.0 / (1.0 + back * 0.16);
            step(0.0, 0.5, lump - d) * thin * step(far, 0.55 * far, x)
        };
        let wide = 0.75 * high + 6.0;
        volumes.push(stretched(
            (v(-0.35 * high, 1.0, -wide), v(far, 2.6 * high, wide)),
            [190, 170, 120],
            steam,
            flat(0.0),
            flat(6.0 / high),
            phases::hg(0.6)?,
        )?);
    }
    volumes.push(haze(v(0.0, 0.0, 0.0), 5000.0, 3e-5)?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}
