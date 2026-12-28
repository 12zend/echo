//! Tsunami, whirlpool, freak wave, rip current and tidal flat.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{
    Acceleration, Density, Dimensionless, Frequency, Length, Quantity, Time, Velocity,
};
use echo_hydro::circulation::bay::progressive_wave_current_amplitude;
use echo_hydro::coastal::currents::{longshore_profile, rip_current_grid};
use echo_hydro::coastal::eddy::lamb_oseen_velocity;
use echo_hydro::shallow_water::tsunami::green_law_amplitude;
use echo_hydro::shallow_water::{
    BoundaryCondition, Grid, ManningRoughness, ShallowWaterConfig, solver::ShallowWater2D,
};
use echo_hydro::waves::dispersion::{FluidProperties, WaterDepth};
use echo_hydro::waves::field::SeaState;
use echo_hydro::waves::spectrum::{CosPowerSpread, JonswapSpectrum};
use echo_light::geometry::HerdCopy;

use super::common::*;
use super::volcano::haze;
use crate::places::herd;
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, Parts, rgb, stuff};

pub(super) const WAVE: ([f64; 3], [f64; 3]) = ([-150.0, 62.0, 330.0], [20.0, 0.0, 60.0]);
pub(super) const WHIRL: ([f64; 3], [f64; 3]) = ([4.0, 13.0, 32.0], [0.0, -0.8, 0.0]);
pub(super) const FREAK: ([f64; 3], [f64; 3]) = ([62.0, 8.0, 205.0], [-8.0, 5.0, 0.0]);
pub(super) const RIP: ([f64; 3], [f64; 3]) = ([-25.0, 95.0, 95.0], [8.0, 0.0, -75.0]);
pub(super) const FLAT: ([f64; 3], [f64; 3]) = ([0.0, 1.6, 6.0], [3.0, 0.2, -9.0]);

/// Paints of a sea over sand: what comes back from the bottom gets weaker on the way down and up. One paint for
/// each depth of `depths` (m).
fn over_sand(
    depths: &[f64],
    (chlorophyll, silt): (f64, f64),
    (size, high, alpha): (f64, f64, f64),
    seed: u32,
) -> Result<Vec<echo_light::integrator::Material>, String> {
    let sand = crate::library::surface("sand_del2_dry")?;
    let deep = water_colour(chlorophyll, silt);
    depths
        .iter()
        .map(|&d| {
            let body = rgb::sampled(|l| {
                let nm = l.value() * 1e9;
                // Weakening on the way: clear coastal water, least in the green (Jerlov, type about 1;
                // rounded).
                let k = 0.09
                    + 0.55 * ((nm - 520.0).max(0.0) / 180.0).powf(1.6)
                    + 0.10 * ((520.0 - nm).max(0.0) / 120.0)
                    + 30.0 * silt;
                let r = deep.eval(l);
                r + (0.75 * sand.eval(l) - r) * (-2.0 * k * d).exp()
            });
            water(body, size, high, alpha, seed)
        })
        .collect()
}

/// House, beach and harbour of the tsunami: height of the ground (m), the sea towards −z.
fn shore(seed: u64) -> impl Fn(f64, f64) -> f64 + Sync + Clone {
    move |x, z| {
        let p = v(x, 0.0, z);
        // A bay: the shore line bends inland in the middle.
        let line = 26.0 * (-(x / 210.0).powi(2)).exp() - 26.0 * step(190.0, 330.0, x.abs())
            + 7.0 * noise(seed, v(x / 70.0, 0.0, 0.0), 3);
        let s = z - line;
        let sea = (0.045 * s).max(-0.02 * (-s) - 1.2).max(-14.0);
        let land = 0.040 * s.min(150.0) + 0.55 * step(4.0, 12.0, s);
        let base = if s < 0.0 { sea } else { land };
        // Hills around the bay.
        let away = (x.abs() - 175.0).max(0.0).max(s - 210.0);
        let hill = 0.42
            * away.clamp(0.0, 260.0)
            * (0.75 + 0.6 * noise(seed + 1, p * (1.0 / 110.0), 4))
            * step(-75.0, 25.0, s);
        base + hill + 0.18 * noise(seed + 2, p * 0.09, 4) * step(0.0, 20.0, s)
    }
}

/// Water of the bay: the flow, the size of its cells and the place of its first corner (m), and where the front
/// stands at the start.
pub(crate) struct Bay {
    pub(crate) flow: ShallowWater2D,
    pub(crate) h: f64,
    pub(crate) x0: f64,
    pub(crate) z0: f64,
    /// Height of the wave at the edge of the picture, m.
    pub(crate) high: f64,
    start: f64,
}

/// The bay when the wave comes in.
pub(crate) fn bay(cx: &Cx) -> Result<Bay, String> {
    let g = gravity(cx)?;
    let seed = cx.count("seed") as u64;
    let ground = shore(seed);
    // The wave grows as it comes from the deep sea to the edge of the picture (Green's law).
    let edge = 14.0;
    let high = green_law_amplitude(
        Length::new(cx.get("height")),
        Length::new(1e3 * cx.get("deep")),
        Length::new(edge),
    )
    .map_err(text)?
    .value();
    let (nx, nz) = (170usize, 210usize);
    let h = 4.0;
    let (x0, z0) = (-0.5 * nx as f64 * h, -520.0);
    let place = |i: usize, j: usize| (x0 + (i as f64 + 0.5) * h, z0 + (j as f64 + 0.5) * h);
    let grid = Grid::new(nx, nz, Length::new(h), Length::new(h)).map_err(text)?;
    let bed: Vec<Length> = (0..nx * nz)
        .map(|k| {
            let (x, z) = place(k % nx, k / nx);
            Length::new(ground(x, z))
        })
        .collect();
    let mut config = ShallowWaterConfig::new(Acceleration::new(g));
    config.manning = Some(ManningRoughness::new(0.028));
    // Off shore the long swell goes on; what runs back from the coast passes out into it.
    config.boundaries.south = BoundaryCondition::Sea {
        surface: Length::new(high),
        inflow: Velocity::new(high * (g / (edge + high)).sqrt()),
    };
    config.dry_threshold = Length::new(0.02);
    let mut flow = ShallowWater2D::new(grid, &bed, config).map_err(text)?;
    // At the start the front stands 330 m off shore, a long swell behind it.
    let start = -330.0;
    let lift = |x: f64, z: f64| {
        let q = z - start - 12.0 * noise(seed + 3, v(x / 120.0, 0.0, 0.0), 2);
        high * step(10.0, -45.0, q)
    };
    let mut depth = Vec::with_capacity(nx * nz);
    let mut push = Vec::with_capacity(nx * nz);
    for (k, bed) in bed.iter().enumerate() {
        let (x, z) = place(k % nx, k / nx);
        let still = (-bed.value()).max(0.0);
        let up = if still > 1.0 { lift(x, z) } else { 0.0 };
        depth.push(Length::new(still + up));
        // The water in a long wave moves with η √(g/h).
        push.push(Velocity::new(if still > 1.0 {
            up * (g / (still + up)).sqrt()
        } else {
            0.0
        }));
    }
    let rest = vec![Velocity::new(0.0); nx * nz];
    flow.set_depth(&depth).map_err(text)?;
    flow.set_velocity(&rest, &push).map_err(text)?;
    Ok(Bay {
        flow,
        h,
        x0,
        z0,
        high,
        start,
    })
}

pub(super) fn tsunami(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x7540);
    let ground = shore(seed);
    let Bay {
        mut flow,
        h,
        x0,
        z0,
        start,
        ..
    } = bay(cx)?;
    let (nx, nz) = (flow.grid().nx(), flow.grid().ny());
    flow.advance(Time::new(cx.time)).map_err(text)?;
    let cell = |i: i64, j: i64| {
        let (i, j) = (
            i.clamp(0, nx as i64 - 1) as usize,
            j.clamp(0, nz as i64 - 1) as usize,
        );
        let (d, y) = (flow.depth_at(i, j).value(), flow.surface_at(i, j).value());
        let (a, b) = flow.velocity_at(i, j);
        (d, y, a.value().hypot(b.value()))
    };
    // Surface, depth and speed between the cells: dry ones do not count.
    let state = |x: f64, z: f64| {
        let (a, b) = ((x - x0) / h - 0.5, (z - z0) / h - 0.5);
        let (i, j) = (a.floor(), b.floor());
        let (s, t) = (a - i, b - j);
        let mut sum = [0.0; 4];
        for (di, dj, w) in [
            (0, 0, (1.0 - s) * (1.0 - t)),
            (1, 0, s * (1.0 - t)),
            (0, 1, (1.0 - s) * t),
            (1, 1, s * t),
        ] {
            let (d, y, u) = cell(i as i64 + di, j as i64 + dj);
            if d > 0.05 {
                sum[0] += w;
                sum[1] += w * y;
                sum[2] += w * d;
                sum[3] += w * u;
            }
        }
        (sum[0] > 0.02).then(|| (sum[1] / sum[0], sum[2] / sum[0], sum[3] / sum[0], sum[0]))
    };
    let rough = |x: f64, z: f64, u: f64| {
        let p = v(x, 0.35 * cx.time, z - 0.5 * u * cx.time);
        (0.05 + 0.085 * u.min(9.0)) * noise(seed + 4, p * 0.16, 5)
    };
    let surface = |x: f64, z: f64| -> f64 {
        if z < z0 + h || x.abs() > -x0 - h {
            // Beyond the grid the swell goes on; nothing changes there within the picture.
            let y = if z < start - 60.0 {
                state(x.clamp(x0 + h, -x0 - h), z0 + 2.0 * h).map_or(0.0, |s| s.0)
            } else {
                state(x.clamp(x0 + h, -x0 - h), z).map_or(-30.0, |s| s.0)
            };
            return y + rough(x, z, 0.5);
        }
        match state(x, z) {
            Some((y, _, u, share)) => y + rough(x, z, u) - 1.2 * step(0.75, 0.05, share),
            None => -30.0,
        }
    };
    let mut sea = vista(WAVE, (60.0, 9000.0), (950, 560), surface);
    sea.t.retain(|t| {
        t.iter().any(|&i| {
            let p = sea.v[i as usize];
            p.y > -25.0 && p.y > ground(p.x, p.z) - 0.05
        }) && t.iter().all(|&i| sea.v[i as usize].y > -25.0)
    });
    // White where the water falls over itself or runs fast and thin; brown where it has stirred up the bottom.
    let look = |m: V| {
        let inside = m.z > z0 + h && m.x.abs() < -x0 - h;
        let Some((_, d, u, _)) = state(m.x, m.z).filter(|_| inside) else {
            return (0.0, 0.0);
        };
        let e = 5.0;
        let y = |x: f64, z: f64| state(x, z).map_or(m.y, |s| s.0);
        let steep = ((y(m.x + e, m.z) - y(m.x - e, m.z)).hypot(y(m.x, m.z + e) - y(m.x, m.z - e)))
            / (2.0 * e);
        let froude = u / (g * d.max(0.1)).sqrt();
        let white = 5.5 * (steep - 0.045).max(0.0) + 0.42 * step(0.75, 1.8, froude) + 0.035 * u;
        (white, (0.13 * u * (6.0 / d.max(1.0)).min(3.0)).min(1.0))
    };
    let mut primitives = painted(
        &sea,
        |m, _| {
            let (white, brown) = look(m);
            let p = v(m.x, 0.0, m.z);
            let torn = noise(seed + 5, p * 0.11, 6);
            if white + 1.1 * torn > 0.80 {
                4
            } else {
                ((3.99 * (brown + 0.12 * torn)).max(0.0) as usize).min(3)
            }
        },
        vec![
            water(water_colour(1.0, 0.004), 7.0, 0.10, 0.10, 1801)?,
            water(water_colour(1.0, 0.03), 6.0, 0.14, 0.12, 1802)?,
            water(water_colour(1.0, 0.12), 5.0, 0.18, 0.15, 1803)?,
            water(water_colour(1.0, 0.6), 4.0, 0.18, 0.17, 1804)?,
            foam([0.66, 0.63, 0.57], 4.0, 1805)?,
        ],
    )?;
    let land = vista(WAVE, (40.0, 9000.0), (800, 520), |x, z| {
        if z < -650.0 { -20.0 } else { ground(x, z) }
    });
    let road = |z: f64, x: f64| {
        let line = 26.0 * (-(x / 210.0f64).powi(2)).exp() + 17.0;
        (z - line).abs() < 3.0 && x.abs() < 180.0
    };
    primitives.extend(painted(
        &land,
        |m, _| {
            if road(m.z, m.x) {
                3
            } else if m.y < 0.9 + 0.2 * noise(seed + 6, m * 0.2, 3) {
                0
            } else if m.y > 9.5 + 3.0 * noise(seed + 7, m * 0.05, 3) {
                2
            } else {
                1
            }
        },
        vec![
            stuff::sand("sand_del2_dry", 1806)?,
            earth(
                &[
                    [0.045, 0.058, 0.022],
                    [0.085, 0.095, 0.038],
                    [0.16, 0.145, 0.085],
                ],
                16.0,
                0.3,
                0.05,
                1807,
            )?,
            stuff::hillside(1808)?,
            stuff::asphalt(1809)?,
        ],
    )?);
    // Wall of the harbour.
    let mut quay = Surf::default();
    for i in 0..32 {
        let x = -118.0 + 3.6 * f64::from(i);
        quay.add(Surf::block(
            v(x, -8.0, -81.5),
            v(x + 3.55, 2.6, -74.5),
            0.12,
        ));
    }
    primitives.push(quay.with(stuff::concrete(1810)?)?);
    // Village behind the road.
    let mut homes: Vec<(f64, f64)> = Vec::new();
    for i in 0..400u32 {
        let u = |k| rng.uniform_f64(i, 1, k);
        let (x, z) = (330.0 * (u(0) - 0.5), 52.0 + 125.0 * u(1));
        if homes.iter().all(|q| (q.0 - x).hypot(q.1 - z) > 17.5) && ground(x, z) < 11.0 {
            homes.push((x, z));
        }
        if homes.len() >= 42 {
            break;
        }
    }
    let tiles = [
        [0.10, 0.11, 0.125],
        [0.17, 0.075, 0.05],
        [0.075, 0.085, 0.075],
        [0.13, 0.12, 0.11],
    ];
    let plaster = [
        [0.60, 0.57, 0.50],
        [0.50, 0.47, 0.41],
        [0.63, 0.62, 0.59],
        [0.42, 0.40, 0.37],
    ];
    let mut kinds: Vec<Vec<House>> = (0..4).map(|_| Vec::new()).collect();
    for (i, &(x, z)) in homes.iter().enumerate() {
        let u = |k| rng.uniform_f64(i as u32, 2, k);
        let mut house = House::new(
            (8.0 + 4.0 * u(0), 6.5 + 2.0 * u(1)),
            1 + u32::from(u(2) < 0.7),
            0.42 + 0.15 * u(3),
        );
        let (s, c) = (0.35 * (u(4) - 0.5) + if u(5) < 0.3 { 0.5 * PI } else { 0.0 }).sin_cos();
        let y = ground(x, z);
        house.map(|p| v(c * p.x + s * p.z + x, p.y + y, c * p.z - s * p.x + z));
        kinds[(4.0 * u(6)) as usize].push(house);
    }
    for (k, list) in kinds.into_iter().enumerate() {
        let mut all: Option<House> = None;
        for h in list {
            match &mut all {
                None => all = Some(h),
                Some(a) => {
                    a.walls.add(h.walls);
                    a.roof.add(h.roof);
                    a.frames.add(h.frames);
                    a.panes.add(h.panes);
                }
            }
        }
        if let Some(a) = all {
            primitives.extend(a.built(plaster[k], tiles[k], 1820 + 20 * k as u32)?);
        }
    }
    let trees: Vec<(V, f64)> = (0..9000u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 3, k);
            let (x, z) = (900.0 * (u(0) - 0.5), -60.0 + 560.0 * u(1));
            let y = ground(x, z);
            let eye = (x - WAVE.0[0]).hypot(z - WAVE.0[2]) < 45.0;
            let belt = (1.6..2.6).contains(&y)
                && x.abs() < 170.0
                && z < 60.0
                && !road(z, x)
                && u(2) < 0.35;
            let view = y > 28.0 && x < 60.0 && z > 120.0;
            ((belt || y > 12.0)
                && !eye
                && !view
                && homes.iter().all(|q| (q.0 - x).hypot(q.1 - z) > 9.0))
            .then(|| (v(x, y - 0.2, z), 6.0 + 7.0 * u(3)))
        })
        .collect();
    primitives.extend(conifers(&rng, 370, &trees, |_| v(0.0, 0.0, 0.0))?);
    Ok(Parts {
        primitives,
        volumes: vec![haze(v(0.0, 0.0, 0.0), 8000.0, 4e-5)?],
        ..Parts::default()
    })
}

/// Depth (m) of the hollow of a vortex of the circulation `gamma` whose core has spread for `age` seconds with the
/// viscosity `nu` of the turbulence, at the radius `r`: the slope holds the water on its way round, `v²/(g r)`.
pub(super) fn hollow(gamma: f64, nu: f64, age: f64, r: f64, g: f64) -> f64 {
    let n = 400;
    let far = 200.0 * (4.0 * nu * age).sqrt();
    let from = r.max(1e-3 * (4.0 * nu * age).sqrt());
    // Steps that grow with the radius.
    let l = (far / from).ln().max(0.0) / f64::from(n);
    (0..n)
        .map(|i| {
            let q = from * ((f64::from(i) + 0.5) * l).exp();
            let u = lamb_oseen_velocity(gamma, nu, q, age);
            u * u / g * l
        })
        .sum()
}

pub(super) fn whirlpool(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x3141);
    // Tide on one side of the strait against the other: the stream runs as a long wave of the half height.
    let stream = progressive_wave_current_amplitude(
        Length::new(cx.get("tide")),
        Length::new(cx.get("depth")),
        Acceleration::new(g),
    )
    .map_err(text)?
    .value()
        * cx.get("narrow");
    // The edge of the stream rolls up: a piece as long as the vortex is wide holds the circulation U L.
    let gamma = stream * PI * cx.get("wide");
    let nu = 0.075;
    // Whirls: place, sense, size and age (s).
    let whirls: Vec<(f64, f64, f64, f64)> = vec![
        (0.0, 0.0, 1.0, 22.0),
        (-27.0, -30.0, 0.42, 14.0),
        (33.0, -47.0, 0.55, 20.0),
        (-62.0, -92.0, 0.6, 24.0),
    ];
    let tables: Vec<Vec<f64>> = whirls
        .iter()
        .map(|w| {
            (0..600)
                .map(|k| hollow(w.2 * gamma, nu, w.3, 0.05 * f64::from(k), g))
                .collect()
        })
        .collect();
    let dip = |x: f64, z: f64| -> f64 {
        whirls
            .iter()
            .zip(&tables)
            .map(|(w, t)| {
                let r = (x - w.0).hypot(z - w.1);
                let q = r / 0.05;
                let k = q as usize;
                if k + 1 < t.len() {
                    t[k] + (t[k + 1] - t[k]) * (q - k as f64)
                } else {
                    t[t.len() - 1] * (30.0 / r).powi(2)
                }
            })
            .sum()
    };
    // Coordinates that turn with the water: arms wind in as a logarithmic spiral.
    let wound = |x: f64, z: f64| -> (V, f64, f64) {
        let (k, w) = whirls
            .iter()
            .enumerate()
            .min_by(|a, b| {
                let d = |w: &(f64, f64, f64, f64)| (x - w.0).hypot(z - w.1) / w.2;
                d(a.1).total_cmp(&d(b.1))
            })
            .unwrap_or((0, &whirls[0]));
        let core = (4.0 * nu * w.3).sqrt();
        let (dx, dz) = (x - w.0, z - w.1);
        let r = dx.hypot(dz).max(1e-3);
        let spin = lamb_oseen_velocity(w.2 * gamma, nu, 1.6 * core, w.3) / (1.6 * core);
        let turn = dz.atan2(dx) + 2.9 * (r / core).ln() - spin * cx.time;
        let (s, c) = turn.sin_cos();
        (
            v(c, 0.55 * (r / core).ln() + 7.0 * k as f64, s),
            r / core,
            w.2,
        )
    };
    let surface = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let (q, r, _) = wound(x, z);
        let near = step(9.0, 2.0, r);
        let boil = 0.10 * noise(seed, p * 0.16 + v(0.0, 0.2 * cx.time, 0.0), 5);
        let ridge = 0.075 * near * noise(seed + 1, q * 2.4, 4);
        -dip(x, z)
            + boil
            + ridge
            + 0.06
                * noise(
                    seed + 2,
                    v(0.5 * x - 0.3 * stream * cx.time, 0.0, 1.6 * z),
                    4,
                )
    };
    let sea = vista(WHIRL, (6.0, 6000.0), (1000, 680), surface);
    let mut primitives = painted(
        &sea,
        |m, _| {
            let (q, r, size) = wound(m.x, m.z);
            let near = step(8.5, 2.2, r) * (0.6 + 0.4 * size);
            // Foam gathers in the arms and at the rim of the hollow; far away it lies in streaks along the stream.
            let arms = noise(seed + 3, q * 1.15, 2) + 0.55 * noise(seed + 4, q * 4.5, 4);
            let rim = 0.5 * (-((r - 1.25) / 0.6).powi(2)).exp();
            let lines = noise(seed + 5, v(0.045 * m.x, 0.0, 0.26 * m.z), 5)
                + 0.35 * noise(seed + 6, m * 0.7, 4);
            let torn = noise(seed + 11, m * 1.3 + q * 2.0, 5);
            let white =
                near * (1.05 * arms + rim + 0.20 + 0.55 * torn) + (1.0 - near) * (lines - 0.10);
            if white > 0.52 {
                2
            } else {
                usize::from(white > 0.30)
            }
        },
        vec![
            water(water_colour(1.6, 0.002), 1.6, 0.030, 0.06, 1851)?,
            water(
                rgb::reflectance([0.13, 0.26, 0.245]),
                0.9,
                0.035,
                0.18,
                1852,
            )?,
            foam([0.83, 0.87, 0.88], 0.9, 1853)?,
        ],
    )?;
    // Rocky shore of the strait with pines.
    let coast = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let back = -z - 330.0 - 90.0 * noise(seed + 7, v(x / 260.0, 0.0, 0.0), 4);
        if back < 0.0 {
            return -6.0;
        }
        (19.0 * (1.0 - (-back / 9.0).exp()) + 95.0 * step(0.0, 420.0, back))
            * (0.8 + 0.6 * noise(seed + 8, p * (1.0 / 130.0), 5))
            + 3.0 * noise(seed + 9, p * 0.12, 4)
            - 0.5
    };
    let land = vista(WHIRL, (200.0, 6000.0), (640, 260), coast);
    primitives.extend(painted(
        &land,
        |m, n| usize::from(m.y > 17.0 + 7.0 * noise(seed + 10, m * 0.05, 3) && n.y > 0.55),
        vec![super::slopes::rock_face(1855)?, stuff::hillside(1856)?],
    )?);
    let trees: Vec<(V, f64)> = (0..7000u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let (x, z) = (1100.0 * (u(0) - 0.5), -340.0 - 420.0 * u(1));
            let y = coast(x, z);
            (y > 15.0).then(|| (v(x, y - 0.3, z), 6.0 + 6.0 * u(2)))
        })
        .collect();
    primitives.extend(conifers(&rng, 380, &trees, |_| v(0.0, 0.0, 0.0))?);
    Ok(Parts {
        primitives,
        volumes: vec![haze(v(0.0, 0.0, 0.0), 5500.0, 5e-5)?],
        ..Parts::default()
    })
}

/// Waves of a wind (m/s) that has blown over `fetch` km (JONSWAP, Hasselmann et al. 1973), none shorter than
/// `finest` metres: `[kx, kz, phase, amplitude, k]` at `time`.
fn wind_sea(
    g: f64,
    (wind, fetch): (f64, f64),
    (finest, towards): (f64, f64),
    seed: u64,
    time: f64,
) -> Result<Vec<[f64; 5]>, String> {
    let far = fetch * 1e3;
    let peak = (22.0 * (g * g / (wind * far)).cbrt()).max(0.855 * g / wind);
    let alpha = 0.076 * (wind * wind / (far * g)).powf(0.22);
    let one = Dimensionless::new;
    let spectrum = JonswapSpectrum::new(
        Frequency::new(peak),
        Acceleration::new(g),
        one(alpha),
        one(3.3),
        one(0.07),
        one(0.09),
    )
    .map_err(text)?;
    let spread = CosPowerSpread::new(6.0, towards).map_err(text)?;
    let highest = (2.0 * PI * g / finest).sqrt().clamp(1.5 * peak, 8.0 * peak);
    let state = SeaState::from_spectrum(
        &spectrum,
        &spread,
        &FluidProperties {
            gravity: Acceleration::new(g),
            density: Density::new(1025.0),
            surface_tension: Quantity::new(0.074),
        },
        WaterDepth::Infinite,
        (Frequency::new(0.6 * peak), Frequency::new(highest)),
        (22, 9),
        seed,
    )
    .map_err(text)?;
    Ok(state
        .components()
        .iter()
        .map(|c| {
            let (s, cs) = c.direction.sin_cos();
            let k = c.wavenumber.value();
            [
                k * cs,
                k * s,
                c.phase - c.frequency.value() * time,
                c.amplitude.value(),
                k,
            ]
        })
        .collect())
}

/// Breather of Peregrine (1983), a solution of the nonlinear Schrödinger equation for deep water: envelope (real
/// and imaginary part, over the amplitude `a` far away) at the way `x` and the time `t` from the focus, for the
/// wave number `k`. At the focus it is three times as high.
pub(crate) fn breather(x: f64, t: f64, a: f64, k: f64, omega: f64) -> (f64, f64) {
    // i A_t − (ω/8k²) A_xx − (ωk²/2)|A|²A = 0 in units of a, with X = √2 k² a x and T = ωk²a²t/2.
    let far = 2f64.sqrt() * k * k * a * x;
    let late = 0.5 * omega * k * k * a * a * t;
    let d = 1.0 + 4.0 * far * far + 4.0 * late * late;
    let (re, im) = (4.0 / d - 1.0, -8.0 * late / d);
    let (s, c) = late.sin_cos();
    // The phase turns with the strength of the wave.
    (re * c + im * s, im * c - re * s)
}

/// Swell with the one high group at `(x, z)`: height, shift along x, and height of its envelope (m). `t` is 0 when the
/// highest crest passes the origin; amplitude, wave number and angular speed of the swell around it.
pub(crate) fn swell(
    seed: u64,
    (a, k, omega): (f64, f64, f64),
    t: f64,
    x: f64,
    z: f64,
) -> (f64, f64, f64) {
    let group = 0.5 * omega / k;
    let q = x + bend(seed, z);
    let (re, im) = breather(q - group * t, t, a, k, omega);
    let wide = 1.0 / (z / 330.0).cosh();
    // Away from the middle only the swell is left.
    let (re, im) = (-1.0 + (re + 1.0) * wide, im * wide);
    let phase = k * q - omega * t;
    let (s, c) = phase.sin_cos();
    // −1 far away: the sign belongs to the phase of the swell.
    let size = a * re.hypot(im);
    let up = a * (re * c - im * s);
    let side = a * (re * s + im * c);
    (up, side, size)
}

/// How far the crests of the swell are bent forward at `z`, m.
pub(crate) fn bend(seed: u64, z: f64) -> f64 {
    9.0 * noise(seed + 1, v(0.0, 0.0, z / 190.0), 2) + 0.0007 * z * z
}

/// How far a crest of the height `up` in waves of the amplitude `size` and the wave number `k` spills, 0 to 1.
pub(crate) fn spilling(k: f64, up: f64, size: f64) -> f64 {
    step(0.20, 0.33, k * up.max(0.0)) * step(-0.2, 0.7, up / size.max(1e-9))
}

pub(super) fn rogue_wave(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let seed = cx.count("seed") as u64;
    let omega = 2.0 * PI / cx.get("period");
    let k = omega * omega / g;
    let a = 0.5 * cx.get("swell");
    // The highest crest passes the origin in the middle of the course.
    let t = cx.time - 12.0;
    let wind = cx.get("wind");
    let sea = wind_sea(g, (wind, 60.0), (3.2, 0.35), seed, cx.time)?;
    let resolved: f64 = sea.iter().map(|w| 0.5 * (w[3] * w[4]).powi(2)).sum();
    // The swell runs towards +x; crests are long but not endless.
    let carrier = |x: f64, z: f64| swell(seed, (a, k, omega), t, x, z);
    let point = |x: f64, z: f64| -> (V, f64) {
        let (up, side, size) = carrier(x, z);
        // Stokes: crests are sharper and higher than troughs are deep.
        let second = if size > 1e-9 {
            0.5 * k * (up * up - side * side)
        } else {
            0.0
        };
        let mut p = v(x - 1.15 * side, up + second, z);
        let mut press = 1.0 - k * up;
        for [kx, kz, phase, a, kk] in &sea {
            let (s, c) = (kx * x + kz * z + phase).sin_cos();
            p.y += a * c;
            p.x -= 0.9 * a * s * kx / kk;
            p.z -= 0.9 * a * s * kz / kk;
            press -= a * kk * c;
        }
        // Front of the highest crest: it leans over and starts to spill.
        let spill = spilling(k, up, size);
        (p, spill.max(step(0.52, 0.30, press) * 0.7))
    };
    let mut mesh = vista(FREAK, (9.0, 9000.0), (1050, 820), |_, _| 0.0);
    let mut white = vec![0.0f64; mesh.v.len()];
    {
        use rayon::prelude::*;
        mesh.v.par_iter_mut().zip(&mut white).for_each(|(p, w)| {
            let far = p.x.hypot(p.z);
            let (q, s) = point(p.x, p.z);
            // Far away the cells are longer than the short waves.
            let keep = step(7000.0, 2500.0, far);
            *p = *p + (q - *p) * keep;
            *w = s * keep;
        });
    }
    let kinds: Vec<usize> = mesh
        .t
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| mesh.v[i as usize]);
            let m = (a + b + c) * (1.0 / 3.0);
            // Old foam is drawn out in streaks along the wind.
            let streak = noise(seed + 3, v(0.035 * m.x, 0.0, 0.42 * m.z), 5)
                + 0.4 * noise(seed + 4, m * 0.55, 5);
            let own = t.iter().map(|&i| white[i as usize]).sum::<f64>() / 3.0;
            let q = 1.15 * own + 0.62 * streak;
            usize::from(q > 0.36) + usize::from(q > 0.56)
        })
        .collect();
    let paints = [
        water(
            water_colour(0.5, 0.0),
            1.7,
            0.045,
            (0.003 + 0.005_12 * wind - resolved)
                .max(0.002)
                .sqrt()
                .min(0.2),
            1861,
        )?,
        water(
            rgb::reflectance([0.10, 0.235, 0.245]),
            0.9,
            0.04,
            0.22,
            1862,
        )?,
        foam([0.80, 0.83, 0.85], 1.3, 1863)?,
    ];
    let primitives = parted(&mesh, &kinds, paints.to_vec())?;
    Ok(Parts {
        primitives,
        volumes: vec![haze(v(0.0, 0.0, 0.0), 8500.0, 6e-5)?],
        ..Parts::default()
    })
}

/// Number of the wave at a place, for differences between one crest and the next.
fn p_index(x: f64, s: f64, turn: impl Fn(f64, f64) -> f64) -> f64 {
    turn(x, s.max(0.0)) / (2.0 * PI)
}

/// Depth where waves of the height `high` break, over the height: McCowan (1894), 0.78.
const BREAK: f64 = 0.78;

pub(super) fn rip_current(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x21B);
    let (high, period) = (cx.get("height"), cx.get("period"));
    let slope = 0.022;
    let gap_every = 150.0;
    let line = |x: f64| {
        5.0 * noise(seed, v(x / 60.0, 0.0, 0.0), 3) + 3.0 * (2.0 * PI * x / gap_every).cos()
    };
    // Bed: a beach, a trough, and a bar with gaps that the rip has cut.
    let bed = |x: f64, z: f64| {
        let s = line(x) - z;
        let p = v(x, 0.0, z);
        if s < 0.0 {
            return (-0.055 * s).min(1.7)
                + 0.35 * step(30.0, 70.0, -s) * (1.0 + noise(seed + 1, p * 0.09, 4))
                + 0.02 * noise(seed + 2, p * 0.4, 4);
        }
        let gap = (PI * (x - 0.10 * s + 6.0 * noise(seed + 3, v(0.0, 0.0, s / 40.0), 2))
            / gap_every)
            .sin()
            .abs();
        let open = step(0.36, 0.14, gap);
        let bar = 1.15 * (-((s - 62.0) / 17.0).powi(2)).exp() * (1.0 - 1.05 * open);
        let trough = -0.45 * (-((s - 28.0) / 13.0).powi(2)).exp();
        -slope * s - 0.012 * s.min(14.0) + bar + trough
            - 0.55 * open * step(8.0, 35.0, s) * step(110.0, 70.0, s)
            + 0.10 * noise(seed + 4, p * 0.05, 4)
    };
    let depth = |x: f64, z: f64| (-bed(x, z)).max(0.0);
    // Phase of the waves: they slow down over the shallows and turn towards the beach.
    let omega = 2.0 * PI / period;
    let c0 = g * period / (2.0 * PI);
    let tilt = cx.get("angle").to_radians();
    let ky = omega / c0 * tilt.sin();
    let plain = |s: f64| slope * s + 0.012 * s.min(14.0) + 0.25;
    let n = 2400;
    let ds = 0.25;
    let mut phase = vec![0.0f64; n];
    for i in 1..n {
        let c = (g * plain(ds * i as f64)).sqrt().min(c0);
        let k = omega / c;
        phase[i] = phase[i - 1] + ds * (k * k - ky * ky).max(0.0).sqrt();
    }
    let turn = |x: f64, s: f64| {
        let q = (s / ds).clamp(0.0, (n - 2) as f64);
        let i = q as usize;
        let along = phase[i] + (phase[i + 1] - phase[i]) * (q - i as f64);
        // The crest lags where the water is shallower than elsewhere.
        along + ky * x + omega * cx.time + 0.9 * noise(seed + 5, v(x / 75.0, 0.0, s / 75.0), 2)
    };
    // Stream along the shore and the rip (cards PH-10-020 and 021 of `echo-hydro`).
    let drag = 0.012;
    let set_up = 0.02 * high;
    let (gu, gv) = (80usize, 90usize);
    let long = 140.0;
    let (out, _) = rip_current_grid(
        gu,
        gv,
        Length::new(long),
        Length::new(gap_every),
        Length::new(set_up),
        Acceleration::new(g),
        drag,
    );
    let swift = out
        .iter()
        .map(|u| u.value().abs())
        .fold(0.0, f64::max)
        .max(1e-9);
    let along: Vec<(f64, f64)> = longshore_profile(
        60,
        Length::new(high / BREAK),
        slope,
        period,
        tilt.max(1e-4),
        BREAK,
        Density::new(1025.0),
        Acceleration::new(g),
        0.01,
    );
    let drift = along.iter().map(|a| a.1).sum::<f64>() / along.len() as f64;
    // Foam and sand that the rip carries out: a neck and a head, bent by the stream along the shore.
    let age = cx.get("minutes") * 60.0;
    let speed = (0.35 + swift.min(1.6)).min(1.2) * cx.get("pull");
    let plume = |x: f64, s: f64| {
        let reach = (speed * age).min(210.0);
        let mut sum: f64 = 0.0;
        for m in -4..=4 {
            let own = 0.75 + 0.5 * rng.uniform_f64((m + 10) as u32, 3, 0);
            let end = reach * own;
            let mid = gap_every * f64::from(m)
                + 0.10 * s
                + drift.clamp(-1.0, 1.0) * 0.20 * (s - 70.0).max(0.0)
                + 5.0 * noise(seed + 6, v(s / 26.0, f64::from(m), 0.0), 3);
            let p = v(x, 0.0, s) * (1.0 / 34.0);
            let (dx, ds) = (15.0 * noise(seed + 14, p, 5), 22.0 * noise(seed + 15, p, 5));
            let wide = 6.0 + 0.04 * s + 24.0 * (-((s + ds - end) / 26.0).powi(2)).exp();
            let q = (x + dx - mid) / wide;
            let body = (-q * q).exp()
                * step(end + 40.0, end - 30.0, s + ds)
                * step(6.0, 34.0, s)
                * (0.55 + 0.45 * step(20.0, 90.0, s));
            sum = sum.max(body);
        }
        sum
    };
    let state = |x: f64, z: f64| {
        let s = line(x) - z;
        let d = depth(x, z).max(0.02);
        // Height of a wave there: Green's law until it breaks, then as high as the depth allows.
        let grown = high * (6.0 / d.max(0.4)).powf(0.25).min(1.5);
        let ratio = grown / (BREAK * d);
        let h = grown.min(BREAK * d);
        let p = turn(x, s.max(0.0));
        let q = (p / (2.0 * PI)).rem_euclid(1.0);
        (s, d, h, ratio, q)
    };
    let surface = |x: f64, z: f64| {
        let (s, _, h, ratio, q) = state(x, z);
        if s < -14.0 {
            return -30.0;
        }
        // Peaked crests, steeper in front as the water gets shallower. q runs up from the front to the back.
        let lean = 0.12 + 0.10 * step(0.6, 1.2, ratio);
        let w = if q < lean {
            q / lean
        } else {
            (1.0 - q) / (1.0 - lean)
        };
        let shape = w.powf(2.4) - 0.29;
        let calm = 1.0 - 0.55 * plume(x, s) * step(20.0, 40.0, s);
        let p = v(x, 0.0, z);
        let swash = 0.30
            * step(6.0, -12.0, s)
            * (0.4
                + 0.6 * (omega * cx.time + 1.2 * noise(seed + 7, v(x / 30.0, 0.0, 0.0), 2)).sin());
        h * shape * calm * step(-2.0, 6.0, s) + 0.05 * noise(seed + 8, p * 0.5, 4) + swash
    };
    let mut sea = vista(RIP, (30.0, 9000.0), (900, 600), surface);
    sea.t.retain(|t| {
        t.iter().any(|&i| {
            let p = sea.v[i as usize];
            p.y > bed(p.x, p.z)
        })
    });
    let depths = [0.12, 0.35, 0.7, 1.1, 1.6, 2.3, 3.3, 5.0, 8.0];
    let clear = depths.len();
    let mut paints = over_sand(&depths, (0.6, 0.0008), (1.6, 0.035, 0.07), 1871)?;
    // Four strengths of the stirred up sand, each over four depths.
    let sandy_from = paints.len();
    for silt in [0.003, 0.007, 0.014, 0.025] {
        paints.extend(over_sand(
            &[0.4, 1.2, 2.2, 3.6],
            (0.8, silt),
            (1.3, 0.03, 0.10),
            1872,
        )?);
    }
    let white = paints.len();
    paints.push(foam([0.84, 0.87, 0.88], 1.3, 1873)?);
    let mut primitives = painted(
        &sea,
        |m, _| {
            let (s, d, _, ratio, q) = state(m.x, m.z);
            let p = v(m.x, 0.0, m.z);
            let torn = noise(seed + 9, p * 0.35, 6);
            let cloud = plume(m.x, s);
            // White front of a breaking wave and the lace that it leaves behind.
            let surf = step(0.80, 1.25, ratio) * step(-9.0, 3.0, s);
            let trail = if q < 0.16 {
                1.25
            } else {
                0.95 * (-(q - 0.16) * 3.2).exp()
            };
            let lace = 0.42 * (1.0 - 6.0 * noise(seed + 10, p * 0.30, 2).abs()).max(0.0);
            let foam = surf
                * (trail + lace * (1.0 - q))
                * (1.0 - 0.6 * cloud * step(18.0, 40.0, s))
                * (1.0
                    + 0.7
                        * noise(
                            seed + 16,
                            v(0.05 * m.x, 0.0, (p_index(m.x, s, turn)).floor()),
                            2,
                        ))
                + 0.30 * cloud * step(60.0, 100.0, s)
                + 0.9 * (-((d - 0.05) / 0.07).powi(2)).exp() * step(6.0, 0.0, s);
            if foam + 0.55 * torn > 0.70 {
                white
            } else if cloud + 0.25 * torn > 0.16 && s > 10.0 {
                let k = ((cloud + 0.25 * torn - 0.16) * 5.0) as usize;
                sandy_from + 4 * k.min(3) + [0.8, 1.7, 2.8].iter().filter(|&&x| d > x).count()
            } else {
                let d = d * (1.0 + 0.15 * torn);
                (1..clear)
                    .filter(|&k| d > (depths[k - 1] * depths[k]).sqrt())
                    .count()
            }
        },
        paints,
    )?;
    let land = vista(RIP, (20.0, 3000.0), (640, 400), |x, z| {
        bed(x, z) + 14.0 * step(140.0, 500.0, z)
    });
    primitives.extend(painted(
        &land,
        |m, _| {
            let s = line(m.x) - m.z;
            if s > -(9.0 + 5.0 * noise(seed + 11, v(m.x / 14.0, 0.0, 0.0), 3)) {
                0
            } else if s < -46.0 - 9.0 * noise(seed + 12, m * 0.07, 4) {
                2
            } else {
                1
            }
        },
        vec![
            stuff::sand("sand_del2_wet", 1874)?,
            stuff::sand("sand_del2_dry", 1875)?,
            earth(
                &[
                    [0.05, 0.062, 0.026],
                    [0.10, 0.11, 0.05],
                    [0.24, 0.215, 0.145],
                ],
                3.0,
                0.25,
                0.08,
                1876,
            )?,
        ],
    )?);
    // Weed and driftwood along the line of the last high water.
    let bits: Vec<HerdCopy> = (0..5000u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let x = 420.0 * (u(0) - 0.5);
            let z = line(x)
                + 17.0
                + 2.0 * noise(seed + 13, v(x / 17.0, 0.0, 0.0), 3)
                + 1.2 * (u(1) - 0.5)
                + 9.0 * u(2).powi(6);
            tumbled(
                &rng,
                i,
                2,
                6,
                0.03 + 0.30 * u(3).powi(5),
                v(x, bed(x, z) + 0.02, z),
            )
        })
        .collect();
    primitives.push(herd(
        rocks(&rng, 140, 6, 0.4, 2)?,
        bits,
        earth(
            &[
                [0.03, 0.024, 0.014],
                [0.065, 0.05, 0.027],
                [0.11, 0.085, 0.05],
            ],
            1.0,
            0.03,
            0.01,
            1877,
        )?,
    ));
    Ok(Parts {
        primitives,
        volumes: vec![haze(v(0.0, 0.0, 0.0), 8000.0, 4e-5)?],
        ..Parts::default()
    })
}

/// Height (m) of the water over its mean at `time` for a tide of the half range `half` that the Moon raises twice in
/// 24 h 50 min (M2: 12.42 h). It starts at high water.
pub(super) fn tide(half: f64, time: f64) -> f64 {
    half * (2.0 * PI * time / (12.420_6 * 3600.0)).cos()
}

pub(super) fn tide_flat(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x71DE);
    let level = tide(0.5 * cx.get("range"), cx.time);
    let slope = 1e-3 * cx.get("slope");
    // The flat falls towards −z; the eye stands a third of the range below the middle.
    let here = -0.30 * cx.get("range");
    let creek = |z: f64| {
        5.5 + 4.5 * (z / 13.0).sin()
            + 2.2 * (z / 5.3 + 1.0).sin()
            + 5.0 * noise(seed, v(z / 40.0, 0.0, 0.0), 2)
    };
    let smooth = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let d = (x - creek(z)).abs();
        // Water that drains off with every tide has cut a creek.
        let cut = 0.42 * (-(d / 1.5).powi(2)).exp() + 0.16 * (-(d / 5.0).powi(2)).exp();
        here + slope * z + 0.075 * noise(seed + 1, p * 0.13, 3) - cut
    };
    // Ripples left by the ebb: 8 cm apart, sharp crests that fork, higher where the sand is not washed flat.
    let bed = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let far = p.x.hypot(p.z - 6.0);
        let bend = 1.9 * noise(seed + 2, p * 0.42, 3)
            + 0.55 * noise(seed + 3, v(2.2 * x, 0.0, 1.1 * z), 2);
        let q = (z + 0.22 * x) / 0.085 + bend * 1.25;
        let w = (q - q.floor() - 0.62) / if q - q.floor() < 0.62 { -0.62 } else { 0.38 };
        let crest = (1.0 - w.abs()).powf(1.25);
        let high = 0.0125 * step(-0.42, 0.10, noise(seed + 4, p * 0.24, 3)) * step(45.0, 14.0, far);
        smooth(x, z) + high * (crest - 0.4) + 0.0022 * noise(seed + 5, p * 11.0, 3)
    };
    let hills = |x: f64, z: f64| {
        let d = (-z - 1900.0).max(0.0);
        let q = noise(seed + 6, v(x / 900.0, 0.0, 0.0), 4);
        if d > 0.0 {
            (150.0 * step(0.0, 700.0, d) * (0.55 + 0.9 * q)).max(-3.0)
                + 6.0 * noise(seed + 7, v(x, 0.0, z) * 0.02, 3)
        } else {
            -3.0
        }
    };
    let ground = |x: f64, z: f64| {
        if z < -1900.0 {
            hills(x, z) + here - 2.0
        } else {
            bed(x, z).max(-4.0)
        }
    };
    let land = vista(FLAT, (0.9, 7000.0), (900, 760), ground);
    let wet = |m: V| m.y - level;
    let mut primitives = painted(
        &land,
        |m, _| {
            if m.z < -1880.0 {
                return 2;
            }
            // Sand stays dark and shiny while the water in it stands near the surface.
            usize::from(wet(m) - 0.55 * noise(seed + 8, m * 0.2, 3) > 1.4)
        },
        vec![
            wet_sand(1881)?,
            stuff::sand("sand_del2_wet", 1882)?,
            stuff::hillside(1883)?,
        ],
    )?;
    // Sea at its level, and what is left in the hollows and in the creek when it has gone.
    let stand = |x: f64, z: f64| {
        let left = smooth(x, z) - 0.0035 + 0.0045 * noise(seed + 9, v(x, 0.0, z) * 0.33, 3);
        let d = (x - creek(z)).abs();
        let run = here + slope * z - 0.245 + 0.004 * noise(seed + 10, v(x, 0.0, z) * 2.0, 2);
        level.max(if d < 3.4 { left.max(run) } else { left })
    };
    let mut pools = vista(FLAT, (0.9, 7000.0), (700, 560), stand);
    pools.t.retain(|t| {
        t.iter().any(|&i| {
            let p = pools.v[i as usize];
            p.z > -1950.0 && bed(p.x, p.z) < p.y
        })
    });
    if !pools.t.is_empty() {
        let paints = over_sand(
            &[0.012, 0.15, 0.5, 1.5],
            (1.5, 0.002),
            (0.35, 0.0011, 0.012),
            1884,
        )?;
        let open = over_sand(&[1.0], (1.5, 0.003), (1.2, 0.02, 0.06), 1885)?;
        let mut paints = paints;
        paints.extend(open);
        primitives.extend(painted(
            &pools,
            |m, _| {
                let d = m.y - bed(m.x, m.z);
                if m.y <= level + 1e-6 && d > 0.25 {
                    4
                } else {
                    [0.05, 0.27, 0.9].iter().filter(|&&x| d > x).count()
                }
            },
            paints,
        )?);
    }
    // Casts of lugworms, shells and pebbles.
    let mut coils = Surf::default();
    for k in 0..7 {
        let t0 = 0.9 * f64::from(k);
        let path: Vec<V> = (0..=40)
            .map(|i| {
                let t = f64::from(i) / 40.0 * 2.6 * PI + t0;
                let r = 0.55 * (1.0 - 0.11 * f64::from(k)) * (0.75 + 0.25 * (2.3 * t).sin());
                v(
                    r * t.cos(),
                    0.10 + 0.16 * f64::from(k) + 0.05 * (3.1 * t).cos(),
                    r * t.sin(),
                )
            })
            .collect();
        coils.add(Surf::tube(&path, 8, |_| 0.12));
    }
    let casts: Vec<HerdCopy> = (0..2600u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let r = 1.2 + 26.0 * u(0).powf(0.8);
            let a = 2.0 * PI * u(1);
            let (x, z) = (r * a.cos(), 6.0 + r * a.sin());
            let y = bed(x, z);
            let many = noise(seed + 11, v(x, 0.0, z) * 0.2, 2) > -0.05;
            (many && y > stand(x, z) - 0.004).then(|| {
                let mut c = tumbled(&rng, i, 2, 1, 0.011 + 0.011 * u(2), v(x, y - 0.001, z));
                c.rotation = crate::places::upright(v(0.0, 1.0, 0.0), 2.0 * PI * u(3));
                c
            })
        })
        .collect();
    if !casts.is_empty() {
        primitives.push(herd(
            vec![crate::places::shared(coils, true)?],
            casts,
            stuff::sand("sand_del2_wet", 1886)?,
        ));
    }
    let shells: Vec<HerdCopy> = (0..900u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 4, k);
            let r = 0.8 + 20.0 * u(0);
            let a = 2.0 * PI * u(1);
            let (x, z) = (r * a.cos(), 6.0 + r * a.sin());
            tumbled(
                &rng,
                i,
                5,
                6,
                0.004 + 0.02 * u(2).powi(4),
                v(x, bed(x, z) + 0.002, z),
            )
        })
        .collect();
    primitives.push(herd(
        rocks(&rng, 150, 6, 0.08, 3)?,
        shells,
        stuff::stone("rock_limestone", 1887)?,
    ));
    Ok(Parts {
        primitives,
        volumes: vec![haze(v(0.0, 0.0, 0.0), 6500.0, 7e-5)?],
        ..Parts::default()
    })
}

/// Sand with water up to its surface: dark, with a film that mirrors the sky at a slant.
fn wet_sand(seed: u32) -> Result<echo_light::integrator::Material, String> {
    let c = crate::library::surface("sand_del2_wet")?;
    let times = |k: f64| rgb::sampled(|l| (c.eval(l) * k).min(1.0));
    stuff::Kit {
        tones: vec![times(0.8), times(1.15), times(1.5)],
        tone: stuff::grain(
            0.5,
            (0.0, 1.0),
            vec![
                stuff::fractal([0.5; 3], 7, 0.3, seed),
                stuff::term(
                    echo_light::integrator::extended::grain::Pattern::GrainTone,
                    0.0006,
                    0.2,
                    seed + 1,
                ),
            ],
        ),
        index: 1.33,
        alpha: stuff::grain(
            0.22,
            (0.05, 0.6),
            vec![stuff::fractal([0.8; 3], 5, 0.16, seed + 2)],
        ),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![stuff::fractal([0.05; 3], 6, 4.0e-4, seed + 3)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}
