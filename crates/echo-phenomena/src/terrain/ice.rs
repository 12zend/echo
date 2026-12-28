//! Glacier, iceberg that breaks off and rolls over, sea ice and frozen ground.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{
    Acceleration, Density, Frequency, Length, Pressure, Quantity, Temperature, Time, Velocity,
};
use echo_hydro::coastal::drift::steady_drift;
use echo_hydro::cryosphere::frost::{SegregationPotential, ice_lens_thickness};
use echo_hydro::cryosphere::permafrost::{stefan_thaw_depth, volumetric_latent_heat};
use echo_hydro::cryosphere::sea_ice::{Salinity, SnowCoveredIce, freezing_point};
use echo_hydro::glacier::calving::{crevasse_depth, hydrostatic_freeboard};
use echo_hydro::glacier::flow::{GlenLaw, IceFlowParams, Sia1d};
use echo_light::geometry::HerdCopy;

use super::common::*;
use super::rocks::rock_wall;
use super::volcano::haze;
use crate::fields::stretched;
use crate::places::{herd, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, Parts, flat, phases, stuff};

pub(super) const GLACIER: ([f64; 3], [f64; 3]) = ([250.0, 420.0, 1050.0], [-20.0, 130.0, -900.0]);
pub(super) const CALVING: ([f64; 3], [f64; 3]) = ([420.0, 85.0, 1500.0], [30.0, 40.0, 0.0]);
pub(super) const PACK: ([f64; 3], [f64; 3]) = ([20.0, 34.0, 120.0], [0.0, 0.0, 0.0]);
pub(super) const TUNDRA: ([f64; 3], [f64; 3]) = ([0.0, 75.0, 175.0], [0.0, 0.0, 0.0]);

pub(super) const ICE: f64 = 917.0;
pub(super) const SEA: f64 = 1025.0;

/// Glacier in a valley at rest: thickness and speed along its middle line, every `dx` metres from the head.
pub(super) struct Stream {
    pub(super) dx: f64,
    pub(super) bed: Vec<f64>,
    pub(super) thick: Vec<f64>,
    /// Speed at the surface, m/year.
    pub(super) speed: Vec<f64>,
    /// Snow that stays or ice that melts, m/year.
    pub(super) gain: Vec<f64>,
}

/// Lets ice gather above the height `line` and melt below it (by `melt` m/year for each metre) until it no longer
/// changes. Ice flows by Glen's law with the exponent 3 and 2.4 × 10⁻²⁴ Pa⁻³ s⁻¹ (0 °C, Cuffey & Paterson
/// 2010).
pub(super) fn stream(line: f64, melt: f64, g: f64) -> Result<Stream, String> {
    let (n, dx) = (90usize, 80.0);
    let bed: Vec<f64> = (0..n)
        .map(|i| {
            let x = i as f64 / n as f64;
            // Steep head, a step, and a gentle floor.
            1000.0 * (1.0 - x).powf(1.5) + 45.0 * (1.0 - step(0.50, 0.60, x)) + 25.0 * (1.0 - x)
        })
        .collect();
    let params = IceFlowParams {
        law: GlenLaw::new(2.4e-24, 3.0).map_err(text)?,
        density: Density::new(ICE),
        gravity: Acceleration::new(g),
    };
    let lengths: Vec<Length> = bed.iter().map(|&b| Length::new(b)).collect();
    let flow = Sia1d::new(params, Length::new(dx), &lengths).map_err(text)?;
    let mut h = vec![Length::new(0.0); n];
    let balance = |h: &[Length]| -> Vec<f64> {
        bed.iter()
            .zip(h)
            .map(|(b, h)| (melt * (b + h.value() - line)).min(1.6))
            .collect()
    };
    // Ice cannot melt where there is none.
    let years = 0.5;
    for _ in 0..2400 {
        let gain: Vec<Velocity> = balance(&h)
            .iter()
            .zip(&h)
            .map(|(b, h)| Velocity::new(b.max(-h.value() / years) / YEAR))
            .collect();
        flow.step(&mut h, Time::new(years * YEAR), &gain)
            .map_err(text)?;
        h.iter_mut()
            .for_each(|h| *h = Length::new(h.value().max(0.0)));
    }
    let gain = balance(&h);
    let flux = flow.face_fluxes(&h).map_err(text)?;
    let thick: Vec<f64> = h.iter().map(|h| h.value()).collect();
    // The surface moves 5/4 as fast as the mean over the depth.
    let speed = (0..n)
        .map(|i| {
            let q = 0.5 * (flux[i].value() + flux[i + 1].value());
            if thick[i] > 1.0 {
                1.25 * q / thick[i] * YEAR
            } else {
                0.0
            }
        })
        .collect();
    Ok(Stream {
        dx,
        bed,
        thick,
        speed,
        gain,
    })
}

impl Stream {
    fn at(&self, f: &[f64], s: f64) -> f64 {
        let q = (s / self.dx - 0.5).clamp(0.0, f.len() as f64 - 1.001);
        let i = q as usize;
        f[i] + (f[i + 1] - f[i]) * (q - i as f64)
    }

    /// Way (m) from the head to the end of the ice.
    pub(super) fn end(&self) -> f64 {
        let last = self.thick.iter().rposition(|&h| h > 5.0).unwrap_or(0);
        (last as f64 + 1.0) * self.dx
    }
}

pub(super) fn glacier(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x61AC);
    let ice = stream(cx.get("line"), 1e-3 * cx.get("melt"), g)?;
    let end = ice.end();
    let low = ice.at(&ice.bed, end);
    // The end of the ice lies at the origin, the head up the valley towards −z.
    let way = |z: f64| end + z;
    let middle = |z: f64| 130.0 * (z / 900.0).sin() - 30.0;
    let half = |z: f64| 300.0 + 90.0 * step(-900.0, -3500.0, z);
    let rock = |x: f64, z: f64| {
        let s = way(z);
        let p = v(x, 0.0, z);
        let d = x - middle(z);
        let floor = ice.at(&ice.bed, s.clamp(0.0, 7100.0)) - low - 0.03 * z.clamp(0.0, 600.0);
        let q = d.abs() / half(z);
        // Trough of a glacier: flat floor and steep sides, then ridges.
        let side = 95.0 * q.powi(2).min(4.0) + 185.0 * (q - 1.6).clamp(0.0, 4.5);
        let ridge = 1.0
            - 1.2 * noise(seed + 1, p * (1.0 / 640.0), 1).abs()
            - 0.6 * noise(seed + 2, p * (1.0 / 260.0), 1).abs()
            - 0.3 * noise(seed + 3, p * (1.0 / 95.0), 2).abs();
        let up = step(1.2, 4.0, q);
        let back = 700.0 * step(-6200.0, -8200.0, z);
        floor
            + side * (0.72 + 0.62 * ridge * up)
            + back * (0.5 + 0.6 * ridge)
            + 6.0 * noise(seed + 4, p * (1.0 / 40.0), 5) * (0.12 + 0.88 * step(0.8, 1.5, q))
    };
    // Pull along the flow opens cracks: stress from the stretching by Glen's law, depth after Nye.
    let pull = |s: f64| -> f64 {
        let e = 1.5 * ice.dx;
        let rate = (ice.at(&ice.speed, s + e) - ice.at(&ice.speed, s - e)) / (2.0 * e) / YEAR;
        let stress = rate.signum() * (rate.abs() / 2.4e-24).cbrt();
        crevasse_depth(
            Pressure::new(stress.max(0.0)),
            Density::new(ICE),
            Acceleration::new(g),
        )
        .map_or(0.0, |d| d.value())
    };
    let opened: Vec<f64> = (0..ice.bed.len())
        .map(|i| pull((i as f64 + 0.5) * ice.dx))
        .collect();
    let top = |x: f64, z: f64| -> Option<(f64, f64)> {
        let s = way(z);
        if s < 60.0 || s > end + 60.0 {
            return None;
        }
        let q = (x - middle(z)) / half(z);
        let p = v(x, 0.0, z);
        // The front is a rounded tongue.
        let nose = end - s - 120.0 * q * q + 26.0 * noise(seed + 5, v(x / 60.0, 0.0, 0.0), 3);
        if nose < 0.0 {
            return None;
        }
        let deep = ice.at(&ice.thick, s.min(end - 0.5 * ice.dx)).max(20.0)
            * (nose / 130.0).min(1.0).powf(0.42);
        let floor = ice.at(&ice.bed, s) - low;
        // Higher in the middle, where the ice is cleanest and flows best.
        let y = floor + deep * (1.0 - 0.34 * q * q);
        // Cracks across the flow, bent by the faster middle; near the sides the drag turns them up the valley.
        let depth = ice.at(&opened, s) * step(1.05, 0.7, q.abs()) + 9.0 * step(0.45, 0.85, q.abs());
        let gap = 24.0;
        let along = s - 130.0 * (1.0 - q * q)
            + 34.0 * q.abs().powi(3)
            + 17.0 * noise(seed + 6, p * (1.0 / 55.0), 3);
        let k = along / gap;
        let line = (k - k.round()).abs() * gap;
        let number = k.round();
        let lives = noise(seed + 7, v(x / 85.0, 0.37 * number, 0.0), 2) + 0.12;
        let wide = 4.8 * (depth / 25.0).min(1.3) * step(0.0, 0.3, lives);
        let cut = if wide > 0.2 {
            depth.min(26.0) * step(wide, 0.35 * wide, line)
        } else {
            0.0
        };
        let hump = 2.2 * noise(seed + 8, p * (1.0 / 21.0), 5) + 0.9 * (step(0.0, 9.0, line) - 1.0);
        Some((y + hump - cut, cut))
    };
    // Stones that fell on the ice where two arms meet travel down in bands.
    let band = |x: f64, z: f64| {
        let q = (x - middle(z)) / half(z);
        let p = v(x, 0.0, z);
        let wob = 0.035 * noise(seed + 9, p * (1.0 / 130.0), 4);
        let one = |c: f64, w: f64| (-((q + wob - c) / w).powi(2)).exp();
        let low = step(-3600.0, -200.0, z);
        one(0.12, 0.045 + 0.05 * low)
            + 0.8 * one(-0.42, 0.03 + 0.04 * low)
            + 1.2 * step(0.82, 1.0, q.abs())
            + 0.75 * step(-160.0, -10.0, z)
    };
    let land = vista(GLACIER, (60.0, 16_000.0), (1150, 760), |x, z| {
        let r = rock(x, z);
        top(x, z).map_or(r, |t| t.0.max(r))
    });
    let snow_line = cx.get("line") - low;
    let mut primitives = painted(
        &land,
        |m, n| {
            let ragged = noise(seed + 10, m * (1.0 / 45.0), 5);
            let on = top(m.x, m.z).filter(|t| t.0 > rock(m.x, m.z) - 0.4);
            if let Some((_, cut)) = on {
                if ice.at(&ice.gain, way(m.z)) + 0.32 * ragged > 0.0 && n.y > 0.55 {
                    3
                } else if band(m.x, m.z) + 0.6 * ragged > 0.62 && cut < 2.0 {
                    2
                } else if cut > 2.5 || n.y < 0.66 {
                    1
                } else {
                    0
                }
            } else if m.y > snow_line * 0.55 + 90.0 * ragged && n.y > 0.80 {
                3
            } else if n.y < 0.84 {
                4
            } else {
                5
            }
        },
        vec![
            glacier_ice(0.42, 16.0, 1701)?,
            glacier_ice(0.0, 9.0, 1702)?,
            earth(
                &[
                    [0.07, 0.066, 0.062],
                    [0.13, 0.125, 0.117],
                    [0.22, 0.21, 0.195],
                ],
                18.0,
                1.0,
                0.35,
                1703,
            )?,
            snowfield(60.0, 1704)?,
            rock_wall(60.0, 1705)?,
            earth(
                &[
                    [0.095, 0.09, 0.08],
                    [0.165, 0.155, 0.138],
                    [0.25, 0.24, 0.215],
                ],
                26.0,
                1.2,
                0.3,
                1706,
            )?,
        ],
    )?;
    // Melt water leaves through a stream, milky with ground rock.
    let river = |z: f64| middle(z) + 55.0 * (z / 170.0).sin() - 20.0;
    let bend = Surf::grid(500, 14, false, |a, b| {
        let z = -20.0 + 1500.0 * a;
        let x = river(z)
            + (4.0 + 9.0 * a)
                * (2.0 * b - 1.0)
                * (1.0 + 0.5 * noise(seed + 11, v(z / 30.0, b, 0.0), 3));
        let level = (-3..=3)
            .map(|k| rock(river(z) + 3.0 * f64::from(k), z))
            .fold(f64::INFINITY, f64::min);
        v(x, level + 1.3, z)
    });
    let mut bend = bend;
    if bend.t.first().is_some_and(|t| {
        let [a, b, c] = t.map(|i| bend.v[i as usize]);
        (b - a).cross(c - a).y < 0.0
    }) {
        bend.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    primitives.push(bend.round(water(
        crate::rgb::reflectance([0.17, 0.205, 0.20]),
        2.0,
        0.05,
        0.12,
        1707,
    )?)?);
    let stones: Vec<HerdCopy> = (0..30_000u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let z = -350.0 + 1100.0 * u(0);
            let x = middle(z) + 2.6 * 300.0 * (u(1) - 0.5);
            let y = top(x, z).map_or(rock(x, z), |t| t.0.max(rock(x, z)));
            tumbled(&rng, i, 2, 8, 0.3 + 3.2 * u(2).powi(10), v(x, y, z))
        })
        .collect();
    primitives.push(herd(
        rocks(&rng, 120, 8, 0.06, 2)?,
        stones,
        earth(
            &[
                [0.09, 0.085, 0.078],
                [0.16, 0.15, 0.138],
                [0.25, 0.24, 0.22],
            ],
            5.0,
            0.3,
            0.05,
            1708,
        )?,
    ));
    Ok(Parts {
        primitives,
        volumes: vec![haze(v(0.0, 0.0, 0.0), 15_000.0, 1.5e-5)?],
        ..Parts::default()
    })
}

/// Rectangle `wide × tall` that floats: height of its middle over the water, tilt (from standing upright), and
/// their speeds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Roll {
    pub(crate) y: f64,
    pub(crate) tilt: f64,
    pub(crate) rise: f64,
    pub(crate) spin: f64,
}

/// Area under water and its middle, for the block at the height `y` with the tilt `tilt`; `x` from its middle.
pub(super) fn sunk(wide: f64, tall: f64, y: f64, tilt: f64) -> (f64, [f64; 2]) {
    let (s, c) = tilt.sin_cos();
    let corner = |a: f64, b: f64| [a * c - b * s, y + a * s + b * c];
    let (a, b) = (0.5 * wide, 0.5 * tall);
    let ring = [corner(-a, -b), corner(a, -b), corner(a, b), corner(-a, b)];
    let mut cut: Vec<[f64; 2]> = Vec::with_capacity(6);
    for k in 0..4 {
        let (p, q) = (ring[k], ring[(k + 1) % 4]);
        if p[1] <= 0.0 {
            cut.push(p);
        }
        if (p[1] < 0.0) != (q[1] < 0.0) {
            let t = p[1] / (p[1] - q[1]);
            cut.push([p[0] + t * (q[0] - p[0]), 0.0]);
        }
    }
    let (mut area, mut m) = (0.0, [0.0; 2]);
    for k in 0..cut.len() {
        let (p, q) = (cut[k], cut[(k + 1) % cut.len()]);
        let w = p[0] * q[1] - q[0] * p[1];
        area += 0.5 * w;
        m[0] += (p[0] + q[0]) * w / 6.0;
        m[1] += (p[1] + q[1]) * w / 6.0;
    }
    if area > 0.0 {
        (area, [m[0] / area, m[1] / area])
    } else {
        (0.0, [0.0, 0.0])
    }
}

/// Block at `time` after it has come free, leaning by `lean` at the start. Water around it moves with it: half of
/// its mass and of its moment of inertia more; and it holds it back as the square of the speed (drag coefficient
/// 1; both representative).
pub(crate) fn roll(wide: f64, tall: f64, lean: f64, time: f64, g: f64) -> Roll {
    let ratio = ICE / SEA;
    let mut r = Roll {
        y: tall * (0.5 - ratio),
        tilt: lean,
        rise: 0.0,
        spin: 0.0,
    };
    let mass = ICE * wide * tall;
    let inertia = mass * (wide * wide + tall * tall) / 12.0;
    let dt = 0.02;
    for _ in 0..(time / dt) as usize {
        let (area, m) = sunk(wide, tall, r.y, r.tilt);
        let push = SEA * g * area;
        let up = push - mass * g - 0.5 * SEA * wide.max(tall) * r.rise * r.rise.abs();
        let turn = push * m[0] - 0.5 * SEA * (0.5 * tall).powi(4) * 0.5 * r.spin * r.spin.abs();
        r.rise += dt * up / (1.5 * mass);
        r.spin += dt * turn / (1.5 * inertia);
        r.y += dt * r.rise;
        r.tilt += dt * r.spin;
    }
    r
}

/// Speed (m/s) with which the turning block drives the water at its sides.
pub(crate) fn heaving(now: &Roll, tall: f64) -> f64 {
    (now.spin.abs() * 0.5 * tall + now.rise.abs()).min(20.0)
}

pub(super) fn ice_calving(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xCA1F);
    let tall = cx.get("thick");
    let wide = cx.get("ratio") * tall;
    let long = 1.15 * tall;
    let free = hydrostatic_freeboard(Length::new(tall), Density::new(ICE), Density::new(SEA))
        .map_err(text)?
        .value();
    let now = roll(wide, tall, 0.07, cx.time, g);
    let soon = roll(wide, tall, 0.07, cx.time + 0.1, g);
    // The front stands along x at z = 0; the block leaves towards +z and leans on the front until it is free.
    let reach = |r: &Roll| {
        let (s, c) = r.tilt.sin_cos();
        0.5 * (wide * c.abs() + tall * s.abs())
    };
    let away = 3.0 + reach(&now) + 0.012 * tall * (cx.time / 10.0).powi(2).min(9.0);
    let block_x = -0.05 * tall;
    // Towers and clefts of the front.
    let cliff = |x: f64, y: f64| {
        let q = v(x, y, 0.0);
        let tower = 11.0 * noise(seed + 1, v(x / 34.0, 0.25 * y / 34.0, 0.0), 1).abs()
            + 6.0 * noise(seed + 2, v(x / 13.0, 0.3 * y / 13.0, 0.0), 1).abs();
        let bay = 60.0 * noise(seed + 3, v(x / 420.0, 0.0, 0.0), 3);
        let scar = -wide
            * 0.9
            * step(
                0.62 * long,
                0.5 * long,
                (x - block_x).abs() + 8.0 * noise(seed + 4, q * 0.05, 2),
            );
        let undercut = -3.5 * (-(y / 3.0).powi(2)).exp();
        -tower
            + bay * step(0.4 * long, 1.4 * long, (x - block_x).abs())
            + scar
            + undercut
            + 1.6 * noise(seed + 5, q * 0.25, 5)
    };
    let edge = |x: f64| {
        free * (1.0
            + 0.28 * noise(seed + 6, v(x / 90.0, 0.0, 0.0), 3)
            + 0.14 * noise(seed + 7, v(x / 15.0, 0.0, 0.0), 3))
    };
    let half = 1500.0;
    let mut face = Surf::grid(1100, 110, false, |a, b| {
        let t = 2.0 * a - 1.0;
        let x = half * (0.35 * t + 0.65 * t.powi(3));
        let y = -3.0 + (edge(x) + 3.0) * b;
        v(x, y, cliff(x, y))
    });
    let to_eye = |s: &mut Surf, dir: V| {
        let t = s.t[s.t.len() / 2];
        let [a, b, c] = t.map(|i| s.v[i as usize]);
        if (b - a).cross(c - a).dot(dir) < 0.0 {
            s.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
    };
    to_eye(&mut face, v(0.0, 0.0, 1.0));
    // Top of the glacier, cut by crevasses along the front.
    let mut deck = Surf::grid(760, 260, false, |a, b| {
        let t = 2.0 * a - 1.0;
        let x = half * (0.35 * t + 0.65 * t.powi(3));
        let back = 7000.0 * b.powi(4) + 260.0 * b;
        let z0 = cliff(x, edge(x));
        let q = v(x, 0.0, back);
        let line = (back / 26.0 + 1.6 * noise(seed + 8, q * (1.0 / 70.0), 3)).fract();
        let cut = 24.0
            * step(0.22, 0.05, (line - 0.5).abs())
            * step(900.0, 100.0, back)
            * (0.4 + 0.9 * noise(seed + 9, q * (1.0 / 50.0), 2)).clamp(0.0, 1.0);
        let y = edge(x) * (1.0 - step(0.0, 120.0, back))
            + free * 1.08 * step(0.0, 120.0, back)
            + 0.045 * back
            + 3.5 * noise(seed + 10, q * (1.0 / 22.0), 4) * step(0.0, 25.0, back)
            - cut * step(2.0, 14.0, back);
        v(x, y, z0 - back)
    });
    to_eye(&mut deck, v(0.0, 1.0, 0.0));
    let mut primitives = vec![face.round(glacier_ice(0.0, 26.0, 1711)?)?];
    primitives.extend(painted(
        &deck,
        |_, n| usize::from(n.y < 0.62),
        vec![snowfield(30.0, 1712)?, glacier_ice(0.0, 18.0, 1713)?],
    )?);
    // The block: rough where it broke and above the water, smooth and blue where the sea has washed it.
    let (nl, nr) = (300usize, 380usize);
    let mut block = Surf::grid(nr, nl, true, |a, b| {
        // Around the cross-section (z, y) and along x, rounded corners.
        let t = 2.0 * PI * a;
        let (s, c) = t.sin_cos();
        let k = (c.abs().powf(9.0) + s.abs().powf(9.0)).powf(-1.0 / 9.0);
        let taper = 1.0 - (2.0 * b - 1.0).abs().powi(14);
        v(
            long * (b - 0.5),
            0.5 * tall * k * s * (0.3 + 0.7 * taper),
            0.5 * wide * k * c * (0.3 + 0.7 * taper),
        )
    });
    let caps = [0usize, nl];
    for c in caps {
        let k = block.v.len() as u32;
        let first = (c * nr) as u32;
        let m = v(block.v[first as usize].x, 0.0, 0.0);
        block.v.push(m);
        for i in 0..nr as u32 {
            let (a, b) = (first + i, first + (i + 1) % nr as u32);
            block.t.push(if c == 0 { [k, a, b] } else { [k, b, a] });
        }
    }
    block.map(|p| {
        let dry = step(
            -0.5 * tall + tall * ICE / SEA - 4.0,
            -0.5 * tall + tall * ICE / SEA + 4.0,
            p.y,
        );
        let out = v(
            0.12 * p.x.signum() * f64::from(u8::from(p.x.abs() > 0.49 * long)),
            2.0 * p.y / tall,
            2.0 * p.z / wide,
        );
        let q = p * (1.0 / 30.0);
        let rough = 9.0 * noise(seed + 11, v(q.x, 0.3 * q.y, q.z), 5) * (0.35 + 0.65 * dry)
            + 10.0 * noise(seed + 12, p * (1.0 / 110.0), 3)
            // Hollows that the melting has left under water.
            - 2.5 * noise(seed + 13, p * (1.0 / 16.0), 2).abs() * (1.0 - dry);
        p + out * rough
    });
    let (s, c) = now.tilt.sin_cos();
    let turned = |p: V| {
        // The top leans towards the front, the foot swings out to sea.
        v(
            p.x + block_x,
            now.y + p.y * c + p.z * s,
            away + p.z * c - p.y * s,
        )
    };
    let wash = 0.5 * tall - free;
    let side = |s: &Surf, below: bool| Surf {
        v: s.v.iter().map(|p| turned(*p)).collect(),
        t: s.t
            .iter()
            .copied()
            .filter(|t| {
                let y = t.iter().map(|&i| s.v[i as usize].y).sum::<f64>() / 3.0;
                (y < wash + 3.0 * noise(seed + 14, s.v[t[0] as usize] * 0.05, 2)) == below
            })
            .collect(),
    };
    let mut volume = 0.0;
    for t in &block.t {
        let [a, b, c] = t.map(|i| block.v[i as usize]);
        volume += a.dot(b.cross(c));
    }
    if volume < 0.0 {
        block.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    primitives.push(side(&block, false).round(glacier_ice(0.0, 26.0, 1711)?)?);
    primitives.push(side(&block, true).round(blue_ice(1714)?)?);
    // Waves that the moving block sends out, and the swell of the fjord.
    let heave = heaving(&now, tall);
    let ring = 0.10 * heave * heave / g + 0.4;
    let c0 = (g * 90.0 / (2.0 * PI)).sqrt();
    let hull = |x: f64, z: f64| {
        let a = ((x - block_x).abs() - 0.5 * long).max(0.0);
        let b = ((z - away).abs() - reach(&now)).max(0.0);
        a.hypot(b)
    };
    let surface = |x: f64, z: f64| {
        let d = hull(x, z);
        let front = step(1.2 * c0 * cx.time + 5.0, 0.7 * c0 * cx.time, d);
        ring * (2.0 * PI * (d - c0 * cx.time) / 90.0).cos() * (1.0 + d / 45.0).powf(-0.6) * front
            + 0.28 * noise(seed + 15, v(x, 0.0, z) * (1.0 / 14.0), 4)
    };
    let sea = vista(CALVING, (30.0, 25_000.0), (800, 460), surface);
    let mix = |m: V| {
        let d = hull(m.x, m.z);
        let p = v(m.x, 0.0, m.z);
        let near = (-d / (12.0 + 5.0 * heave)).exp() * (heave / 6.0).min(1.4);
        let shore = 0.7 * (-((m.z - cliff(m.x, 0.0)).abs() / 14.0)).exp();
        near + shore + 0.75 * noise(seed + 16, p * (1.0 / 24.0), 6)
    };
    primitives.extend(painted(
        &sea,
        |m, _| {
            let q = mix(m);
            usize::from(q > 0.62) + usize::from(q > 0.95)
        },
        vec![
            water(water_colour(0.6, 0.003), 5.0, 0.09, 0.09, 1715)?,
            water(water_colour(0.4, 0.05), 3.0, 0.12, 0.25, 1716)?,
            foam([0.80, 0.84, 0.86], 5.0, 1717)?,
        ],
    )?);
    // Broken ice on the water, thickest near the front.
    let bits: Vec<HerdCopy> = (0..26_000u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let x = 1700.0 * (u(0) - 0.5);
            let z = 12.0 + 860.0 * u(1).powf(1.6);
            let p = v(x, 0.0, z);
            let field = noise(seed + 17, p * (1.0 / 130.0), 4) + 0.9 * (-z / 260.0).exp();
            let size = 0.5 + 9.0 * u(2).powi(9) + 1.6 * u(2) * u(3);
            let clear = (x - CALVING.0[0]).hypot(z - CALVING.0[2]) > 70.0;
            (field > 0.05 + 0.5 * u(4) && hull(x, z) > size && clear)
                .then(|| tumbled(&rng, i, 2, 9, size, v(x, surface(x, z) - 0.35 * size, z)))
        })
        .collect();
    primitives.push(herd(
        rocks(&rng, 130, 9, 0.16, 2)?,
        bits,
        glacier_ice(0.0, 5.0, 1718)?,
    ));
    // Mountains of the shore, far back.
    let hills = vista(CALVING, (2500.0, 40_000.0), (700, 170), |x, z| {
        let p = v(x, 0.0, z);
        let q = x.abs() - 1900.0 - 500.0 * noise(seed + 18, v(z / 1500.0, 0.0, 0.0), 3);
        let r = 1.0
            - 1.1 * noise(seed + 19, p * (1.0 / 1500.0), 1).abs()
            - 0.6 * noise(seed + 20, p * (1.0 / 560.0), 1).abs()
            - 0.25 * noise(seed + 21, p * (1.0 / 190.0), 2).abs();
        if q < 0.0 {
            -40.0
        } else {
            1100.0 * (1.0 - (-q / 1300.0).exp()) * (0.35 + 0.75 * r) - 10.0
        }
    });
    primitives.extend(painted(
        &hills,
        |m, n| {
            usize::from(m.y + 160.0 * noise(seed + 22, m * (1.0 / 300.0), 4) > 420.0 && n.y > 0.72)
        },
        vec![rock_wall(180.0, 1719)?, snowfield(200.0, 1720)?],
    )?);
    let mut volumes = vec![haze(v(0.0, 0.0, 0.0), 20_000.0, 2.0e-5)?];
    // Spray where the ice leaves and strikes the water: drops thrown up at the speed of its side.
    let toss = (0.5 * tall * soon.spin.abs() + soon.rise.abs()).min(28.0);
    if toss > 3.0 {
        let high = toss * toss / (2.0 * g) + 5.0;
        let e = 30.0 + 0.5 * high;
        let (lx, lz) = (0.5 * long + e, reach(&now) + e);
        let shade = |p: V| {
            let d = hull(p.x, p.z);
            let y = p.y - surface(p.x, p.z);
            if y < -2.0 {
                return 0.0;
            }
            let lump = (0.45
                + 1.7
                    * noise(
                        seed + 23,
                        v(p.x, 0.6 * p.y - 0.5 * toss * cx.time, p.z) * (1.0 / 13.0),
                        5,
                    ))
            .max(0.0);
            (-(d / (0.35 * high + 4.0)).powi(2) - (y.max(0.0) / (0.55 * high)).powi(2)).exp() * lump
        };
        volumes.push(stretched(
            (
                v(block_x - lx, -4.0, away - lz),
                v(block_x + lx, 1.7 * high, away + lz),
            ),
            [170, 60, 130],
            shade,
            flat(0.0),
            flat(0.10),
            phases::hg(0.5)?,
        )?);
    }
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

/// Clear dense ice from under water: light goes far through it and comes back blue.
fn blue_ice(seed: u32) -> Result<echo_light::integrator::Material, String> {
    let c = |c: [f64; 3]| crate::rgb::reflectance(c);
    stuff::Kit {
        tones: vec![
            c([0.035, 0.17, 0.27]),
            c([0.10, 0.33, 0.45]),
            c([0.33, 0.57, 0.66]),
        ],
        tone: stuff::grain(
            0.4,
            (0.0, 1.0),
            vec![stuff::fractal([60.0, 25.0, 60.0], 7, 0.5, seed)],
        ),
        index: 1.31,
        alpha: stuff::grain(
            0.2,
            (0.06, 0.6),
            vec![stuff::fractal([20.0; 3], 5, 0.12, seed + 1)],
        ),
        relief: Some(stuff::grain(
            0.0,
            (-10.0, 10.0),
            vec![stuff::fractal([7.0; 3], 6, 0.3, seed + 2)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Thickness (m) of sea ice after `days` at `air` °C under `snow` metres of snow.
pub(super) fn frozen(days: f64, air: f64, snow: f64) -> Result<f64, String> {
    let melt = freezing_point(Salinity::new(34.0)).map_err(text)?.value() - 273.15;
    SnowCoveredIce {
        ice_conductivity: Quantity::new(2.1),
        snow_conductivity: Quantity::new(0.31),
        ice_density: Density::new(ICE),
        latent_heat: Quantity::new(3.34e5),
        snow_thickness: Length::new(snow),
    }
    .ice_thickness(Temperature::new(melt - air), Time::new(86_400.0 * days))
    .map(|h| h.value())
    .map_err(text)
}

pub(super) fn sea_ice(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x5EA1);
    let snow = 0.01 * cx.get("snow");
    let thick = frozen(cx.get("days"), cx.get("air"), snow)?;
    // It floats: ice and snow weigh as much as the water that they displace.
    let above = |h: f64| h * (1.0 - ICE / SEA) + snow * (1.0 - 330.0 / SEA);
    // Wind of the speed W drags it along: air on ice 1.3 kg/m³ × 1.3 × 10⁻³ W², water under it holds it back
    // (4 × 10⁻⁴ 1/s, representative), and the turning of the Earth pushes it to the right.
    let wind = cx.get("wind");
    let push = 1.3 * 1.3e-3 * wind * wind / (ICE * thick.max(0.05));
    let (du, dv) = steady_drift(
        Acceleration::new(push),
        Acceleration::new(0.0),
        Frequency::new(4.0e-4),
        Frequency::new(1.4e-4),
    );
    let size = cx.get("floe");
    let open = cx.get("open") * 0.01;
    // Floes move alike and a little on their own; where two of them close up the ice piles up.
    let own = |id: [i64; 2]| {
        let u = |k: u32| rng.uniform_f64(id[0] as u32, id[1] as u32, 10 + k) - 0.5;
        let t = cx.time;
        let slip = 0.10;
        (
            [
                slip * t * du.value() * u(0) * 2.0 / size + 0.03 * u(3),
                slip * t * dv.value() * u(1) * 2.0 / size + 0.03 * u(4),
            ],
            0.05 * u(2) + 1.0e-5 * t * u(2),
        )
    };
    let gap = 0.5 * (1.0 - (1.0 - open).sqrt());
    // Place on its floe: distance to the edge (m, negative in the water), number, and the frame of the floe.
    let floe = |x: f64, z: f64| -> (f64, [i64; 2]) {
        let p = v(x, 0.0, z);
        let warp = 0.09;
        let (a, b) = (
            x / size + warp * noise(seed + 1, p * (3.0 / size), 4),
            z / size + warp * noise(seed + 2, p * (3.0 / size), 4),
        );
        let (i, j) = (a.floor() as i64, b.floor() as i64);
        let mut best = (f64::NEG_INFINITY, [0, 0]);
        for (di, dj) in (0..9).map(|k| (k % 3 - 1, k / 3 - 1)) {
            let id = [i + di, j + dj];
            let s = site(&rng, id, 0.8);
            let (shift, turn) = own(id);
            let (sn, cs) = turn.sin_cos();
            let (x, z) = (a - s[0] - shift[0], b - s[1] - shift[1]);
            let (x, z) = (cs * x + sn * z + s[0], cs * z - sn * x + s[1]);
            let q = plate(&rng, x, z, 0.8);
            if q.id == id {
                let e =
                    q.edge - gap * (0.4 + 1.2 * rng.uniform_f64(id[0] as u32, id[1] as u32, 20));
                if e > best.0 {
                    best = (e, id);
                }
            }
        }
        (best.0.max(-0.2) * size, best.1)
    };
    // Ridges lie along old closed cracks through the floes: rubble as high as the root of the thickness (height
    // of the sail 3.7 √h: Tucker & Govoni 1981, unverified).
    let sail = 3.7 * thick.sqrt() * cx.get("press");
    let ridge = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let w = 0.12;
        let q = plate(
            &rng,
            0.62 * x / size + 57.3 + w * noise(seed + 3, p * (4.0 / size), 4),
            0.62 * z / size + 91.7 + w * noise(seed + 4, p * (4.0 / size), 4),
            0.9,
        );
        // Not all of them were pushed hard.
        let lives = step(-0.30, -0.08, noise(seed + 5, p * (1.1 / size), 2));
        (q.edge * size / 0.62, lives)
    };
    let heap = |x: f64, z: f64| {
        let (d, lives) = ridge(x, z);
        lives
            * sail
            * (-(d / (1.1 * sail).max(0.1)).powi(2)).exp()
            * (0.55 + 0.75 * noise(seed + 6, v(x, 0.0, z) * 0.22, 3)).max(0.1)
    };
    let height = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let (e, id) = floe(x, z);
        if e <= 0.0 {
            return -0.25;
        }
        let h = above(thick * (0.6 + 0.6 * rng.uniform_f64(id[0] as u32, id[1] as u32, 30)));
        // Snow lies in drifts along the wind.
        let drift = 0.5 * snow * noise(seed + 7, v(0.12 * x, 0.0, 0.4 * z), 5)
            + 0.25 * snow * noise(seed + 8, p * 1.1, 3);
        // Rims where floes have rubbed each other.
        let rim = 0.22 * (-(e / 0.8).powi(2)).exp() * (0.5 + noise(seed + 9, p * 0.8, 3)).max(0.0);
        (h + drift) * step(0.0, 0.35, e) + rim + 0.75 * heap(x, z) * step(0.0, 3.0, e)
    };
    let land = vista(PACK, (14.0, 12_000.0), (1000, 660), height);
    let mut primitives = painted(
        &land,
        |m, n| usize::from(n.y < 0.72 || m.y < 0.5 * above(thick)),
        vec![snowfield(7.0, 1731)?, glacier_ice(0.0, 1.6, 1732)?],
    )?;
    // Leads: dark water, and thin new ice on the older ones.
    let sea = vista(PACK, (14.0, 14_000.0), (420, 360), |_, _| 0.0);
    let new_ice = |c: f64, seed: u32| -> Result<echo_light::integrator::Material, String> {
        earth(
            &[
                [0.045 * c, 0.065 * c, 0.078 * c],
                [0.09 * c, 0.118 * c, 0.135 * c],
                [0.19 * c, 0.225 * c, 0.245 * c],
            ],
            3.0,
            0.4,
            0.003,
            seed,
        )
    };
    primitives.extend(painted(
        &sea,
        |m, _| usize::from(noise(seed + 10, m * (0.8 / size), 3) > 0.12),
        vec![
            water(water_colour(0.4, 0.0), 1.2, 0.006, 0.03, 1733)?,
            new_ice(1.0, 1734)?,
        ],
    )?);
    let mut bits = Vec::new();
    for i in 0..240_000u32 {
        let u = |k| rng.uniform_f64(i, 40, k);
        let r = 18.0 + 520.0 * u(0).powf(1.7);
        let a = 2.0 * PI * u(1);
        let (x, z) = (PACK.0[0] + r * a.cos(), PACK.0[2] + r * a.sin());
        let (e, _) = floe(x, z);
        if i % 6 == 0 && (-0.12 * size..0.0).contains(&e) && u(4) < 0.35 {
            let s = 0.10 + 0.8 * u(2).powi(5);
            bits.push(tumbled(&rng, i, 41, 8, s, v(x, -0.1 * s, z)));
            continue;
        }
        let (d, lives) = ridge(x, z);
        if lives < 0.05 || d > 2.0 * sail || e < 0.5 {
            continue;
        }
        if u(3) < lives * (-(d / (1.0 * sail)).powi(2)).exp() {
            // Slabs broken from the floe: as thick as young ice, up to a few times as wide.
            let s = (0.25 + 0.75 * u(2)) * (0.45 * thick).clamp(0.15, 1.2);
            bits.push(HerdCopy {
                mesh: (8.0 * u(5)) as u32,
                rotation: upright(
                    v(1.6 * (u(6) - 0.5), 0.4 + u(7), 1.6 * (u(8) - 0.5)),
                    2.0 * PI * u(9),
                ),
                scale: s,
                position: v(x, height(x, z) + 0.3 * s, z),
            });
        }
    }
    let slabs = (0..8u32)
        .map(|k| {
            let u = |j| rng.uniform_f64(k, 50, j);
            let mut s = Surf::block(
                v(-1.1 - 0.5 * u(0), -0.24, -0.8),
                v(1.1, 0.24, 0.6 + 0.5 * u(1)),
                0.07,
            );
            s.map(|p| v(p.x + 0.35 * u(2) * p.z, p.y, p.z + 0.3 * u(3) * p.x));
            crate::places::shared(s, false)
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !bits.is_empty() {
        primitives.push(herd(slabs, bits, glacier_ice(0.0, 1.1, 1735)?));
    }
    Ok(Parts {
        primitives,
        volumes: vec![haze(v(0.0, 0.0, 0.0), 11_000.0, 3e-5)?],
        ..Parts::default()
    })
}

/// Depth (m) to which the ground thaws in a summer of `days` at `warm` °C on average. 45 % of the volume is ice.
pub(super) fn thawed(days: f64, warm: f64) -> Result<f64, String> {
    let heat =
        volumetric_latent_heat(Density::new(1000.0), Quantity::new(3.34e5), 0.45).map_err(text)?;
    stefan_thaw_depth(
        Quantity::new(1.1),
        heat,
        Temperature::new(warm),
        Time::new(86_400.0 * days),
    )
    .map(|d| d.value())
    .map_err(text)
}

/// Growth (m) of the rims in `years`: water drawn to the cold side freezes in lenses for 60 days a year in a
/// gradient of 5 K/m, 10⁻⁹ m²/(s K) (Konrad & Morgenstern; unverified), and 3 % stay after the
/// summer.
pub(super) fn heaved(years: f64) -> Result<f64, String> {
    ice_lens_thickness(
        SegregationPotential::new(1.0e-9),
        Quantity::new(5.0),
        Time::new(86_400.0 * 60.0),
    )
    .map(|h| 0.03 * h.value() * years)
    .map_err(text)
}

pub(super) fn permafrost_polygons(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x7E4A);
    let size = cx.get("size");
    let normal = thawed(90.0, 5.0)?;
    let deep = thawed(90.0, 5.0 + cx.get("warmer"))?;
    // Ice wedges under the troughs melt from above when the thaw reaches deeper than before: the ground sinks
    // by the ice that is lost.
    let sunk = 0.35 + 0.9 * (deep - normal).max(0.0) * (1.0 + cx.get("warmer"));
    let rim = heaved(cx.get("years"))?.min(0.9);
    let plan = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let w = 0.10;
        plate(
            &rng,
            x / size + w * noise(seed + 1, p * (1.4 / size), 3),
            z / size + w * noise(seed + 2, p * (1.4 / size), 3),
            0.62,
        )
    };
    let lie = |x: f64, z: f64| 0.8 * noise(seed + 3, v(x, 0.0, z) * (1.0 / 85.0), 3);
    let height = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let q = plan(x, z);
        let e = q.edge * size;
        let trough =
            sunk * (-(e / 1.05).powi(2)).exp() * (0.75 + 0.5 * noise(seed + 4, p * 0.10, 2));
        let bank = rim * (-((e - 2.5) / 1.2).powi(2)).exp();
        let bowl = 0.32
            * step(3.0, 0.32 * size, e)
            * (0.4 + 1.2 * rng.uniform_f64(q.id[0] as u32, q.id[1] as u32, 5));
        // Tussocks.
        let turf = 0.13 * noise(seed + 5, p * 1.1, 4).max(-0.3);
        lie(x, z) + bank - trough - bowl
            + turf
            + 90.0
                * step(1500.0, 7000.0, x.hypot(z))
                * (0.6 + noise(seed + 6, p * (1.0 / 1500.0), 3))
    };
    let land = vista(TUNDRA, (35.0, 20_000.0), (860, 620), height);
    let wet = |m: V| m.y - lie(m.x, m.z);
    let mut primitives = painted(
        &land,
        |m, _| {
            let q = plan(m.x, m.z);
            let e = q.edge * size;
            let own = rng.uniform_f64(q.id[0] as u32, q.id[1] as u32, 6);
            let y = wet(m) + 0.12 * noise(seed + 7, m * 0.35, 4);
            if y < -0.10 {
                0
            } else if (1.4..4.3).contains(&e) {
                1
            } else if own + 0.35 * noise(seed + 8, m * 0.12, 3) > 0.5 {
                2
            } else {
                3
            }
        },
        vec![
            // Sedge in the wet, heath on the rims, red dwarf birch, pale lichen.
            earth(
                &[
                    [0.045, 0.062, 0.016],
                    [0.085, 0.105, 0.028],
                    [0.14, 0.145, 0.045],
                ],
                5.0,
                0.12,
                0.05,
                1741,
            )?,
            earth(
                &[
                    [0.045, 0.033, 0.019],
                    [0.085, 0.062, 0.032],
                    [0.15, 0.115, 0.06],
                ],
                4.0,
                0.25,
                0.09,
                1742,
            )?,
            earth(
                &[
                    [0.085, 0.036, 0.016],
                    [0.155, 0.075, 0.026],
                    [0.21, 0.135, 0.045],
                ],
                6.0,
                0.22,
                0.09,
                1743,
            )?,
            earth(
                &[
                    [0.085, 0.085, 0.030],
                    [0.15, 0.135, 0.048],
                    [0.23, 0.20, 0.095],
                ],
                6.0,
                0.22,
                0.08,
                1744,
            )?,
        ],
    )?;
    // Frozen ground lets no water through: it stands in the troughs and the low middles.
    let mut pools = vista(TUNDRA, (35.0, 9000.0), (640, 460), |x, z| {
        lie(x, z) - 0.36 + 0.10 * noise(seed + 9, v(x, 0.0, z) * (1.0 / 40.0), 2)
    });
    pools.t.retain(|t| {
        t.iter().any(|&i| {
            let p = pools.v[i as usize];
            height(p.x, p.z) < p.y + 0.02
        })
    });
    if !pools.t.is_empty() {
        primitives.push(pools.round(water(water_colour(0.8, 0.004), 1.5, 0.004, 0.02, 1745)?)?);
    }
    Ok(Parts {
        primitives,
        volumes: vec![haze(v(0.0, 0.0, 0.0), 18_000.0, 2.5e-5)?],
        ..Parts::default()
    })
}
