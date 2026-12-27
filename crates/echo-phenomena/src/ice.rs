//! Snow on things, glaze and icicles, needle ice, and dew on a web.

use std::f64::consts::PI;

use echo_atmos::ice::icing;
use echo_atmos::local_winds::dew::{DewSettings, simulate_dew};
use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::{
    Acceleration, Density, Dimensionless, Length, Quantity, Temperature, Time, Velocity,
};
use echo_fluid::dispersed::instability::most_unstable_mode;
use echo_hydro::cryosphere::frost::{capillary_supply_velocity, frost_needle_height};
use echo_hydro::cryosphere::snow::SnowCompaction;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Material;

use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, perpendicular, v};
use crate::surfaces::{clear, matte};
use crate::{Cx, Group, Parts, Phenomenon, input, stuff};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

const ICE: f64 = 917.0;

/// Depth of snow (m) that weighs `load` kg/m² and has settled under its own weight.
fn settled(cx: &Cx, load: f64) -> Result<f64, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let fresh = cx.get("density");
    let days = 1.0;
    let snow = SnowCompaction {
        accumulation_flux: Quantity::new(load / (days * 86_400.0)),
        // Fresh snow near −3 °C (order of magnitude, unverified).
        viscosity: Quantity::new(2.0e6),
        surface_density: Density::new(fresh),
        ice_density: Density::new(ICE),
        gravity: Acceleration::new(g),
    };
    // The snow ends where it bears the whole load.
    let (mut lo, mut hi) = (fresh * (1.0 + 1e-9), ICE);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let p = snow.pressure_at_density(Density::new(mid)).map_err(text)?;
        if p.value() < g * load {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(snow
        .depth_for_density(Density::new(lo))
        .map_err(text)?
        .value())
}

/// Level ground at the height `y` around a square of the half side `half`, out to `far`.
pub(crate) fn around(half: f64, y: f64, far: f64) -> Surf {
    let mut plain = Surf::default();
    for (a, b, c, d) in [
        (-far, far, half, far),
        (-far, far, -far, -half),
        (-far, -half, -half, half),
        (half, far, -half, half),
    ] {
        let s = plain.v.len() as u32;
        plain
            .v
            .extend([v(a, y, c), v(a, y, d), v(b, y, d), v(b, y, c)]);
        plain.t.extend([[s, s + 1, s + 2], [s, s + 2, s + 3]]);
    }
    plain
}

fn snowfall(cx: &Cx) -> Result<Parts, String> {
    let depth = settled(cx, cx.get("water"))?;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x5E0);
    // Posts, rails and stones as solids, and the height of their tops over a grid.
    let half = 3.2;
    let n = 640usize;
    let cell = 2.0 * half / n as f64;
    let mut boxes: Vec<(V, V)> = Vec::new();
    for i in -3..=3 {
        let x = f64::from(i) * 1.0 + 0.05;
        boxes.push((v(x - 0.05, 0.0, -0.95), v(x + 0.05, 1.15, -0.85)));
    }
    for y in [0.45, 0.88] {
        boxes.push((v(-half, y, -0.85), v(half, y + 0.10, -0.81)));
    }
    // Table and bench.
    let table = [
        (v(-0.9, 0.70, 0.35), v(0.9, 0.74, 1.05)),
        (v(-0.9, 0.42, 1.30), v(0.9, 0.46, 1.58)),
    ];
    boxes.extend(table);
    for x in [-0.7, 0.62] {
        boxes.push((v(x, 0.0, 0.42), v(x + 0.08, 0.70, 0.50)));
        boxes.push((v(x, 0.0, 0.90), v(x + 0.08, 0.70, 0.98)));
        boxes.push((v(x, 0.0, 1.40), v(x + 0.08, 0.42, 1.48)));
    }
    let stones: Vec<(V, f64)> = (0..9u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            (
                v(side * (1.4 + 1.5 * u(0)), 0.0, 2.6 * u(1) - 0.6),
                0.09 + 0.22 * u(2) * u(2),
            )
        })
        .collect();
    let top = |x: f64, z: f64| {
        let mut h: f64 = 0.0;
        for (lo, hi) in &boxes {
            if x >= lo.x && x <= hi.x && z >= lo.z && z <= hi.z {
                h = h.max(hi.y);
            }
        }
        for (c, r) in &stones {
            let q = (x - c.x).hypot(z - c.z) / r;
            if q < 1.0 {
                h = h.max(0.75 * r * (1.0 - q * q).sqrt());
            }
        }
        h
    };
    let m = n + 1;
    let at = |i: usize| -half + i as f64 * cell;
    let base: Vec<f64> = (0..m * m).map(|k| top(at(k % m), at(k / m))).collect();
    let mut snow: Vec<f64> = (0..m * m)
        .map(|k| {
            let p = v(at(k % m), 0.0, at(k / m));
            depth * (1.0 + 0.10 * noise(seed, p * 0.9, 3))
        })
        .collect();
    // Fresh snow holds together up to a steep slope; what lies steeper slides down to its neighbours.
    let steep = cx.get("repose").to_radians().tan() * cell;
    for _ in 0..260 {
        let mut flow = vec![0.0f64; m * m];
        for j in 0..m {
            for i in 0..m {
                let k = i + m * j;
                for other in [(i + 1 < m).then_some(k + 1), (j + 1 < m).then_some(k + m)]
                    .into_iter()
                    .flatten()
                {
                    let d = base[k] + snow[k] - base[other] - snow[other];
                    let extra = d.abs() - steep;
                    if extra > 0.0 {
                        let (from, to) = if d > 0.0 { (k, other) } else { (other, k) };
                        let q = (0.22 * extra).min(0.24 * snow[from]);
                        flow[from] -= q;
                        flow[to] += q;
                    }
                }
            }
        }
        snow.iter_mut()
            .zip(&flow)
            .for_each(|(s, f)| *s = (*s + f).max(0.0));
    }
    // One sheet over everything that has snow on it; it hangs down a little at an edge.
    let mut sheet = Surf::default();
    for k in 0..m * m {
        sheet.v.push(v(at(k % m), base[k] + snow[k], at(k / m)));
    }
    let thin = 0.004;
    for j in 0..n {
        for i in 0..n {
            let q = [
                i + m * j,
                i + m * (j + 1),
                i + 1 + m * (j + 1),
                i + 1 + m * j,
            ];
            let (lo, hi) = q
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &k| {
                    (a.min(base[k]), b.max(base[k]))
                });
            if q.iter().any(|&k| snow[k] < thin) || hi - lo > 0.12 {
                continue;
            }
            let [a, b, c, d] = q.map(|k| k as u32);
            sheet.push(a, b, c);
            sheet.push(a, c, d);
        }
    }
    // Rims of the caps: a wall from the snow down to what it lies on.
    let mut rims: std::collections::BTreeMap<(u32, u32), i32> = std::collections::BTreeMap::new();
    for t in &sheet.t {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *rims.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
        }
    }
    for ((a, b), way) in rims {
        if way == 0 {
            continue;
        }
        let (a, b) = if way > 0 { (a, b) } else { (b, a) };
        let foot = |k: u32| {
            let p = sheet.v[k as usize];
            v(p.x, base[k as usize] - 0.002, p.z)
        };
        let (p, q) = (foot(a), foot(b));
        let s = sheet.v.len() as u32;
        sheet.v.extend([p, q]);
        sheet.push(b, a, s);
        sheet.push(b, s, s + 1);
    }
    // Snow outside of the grid, to the horizon.
    let plain = around(half, depth, 4000.0);
    let (mut wood, mut rock) = (Surf::default(), Surf::default());
    for (lo, hi) in boxes {
        wood.add(Surf::block(lo, hi, 0.004));
    }
    for (i, (c, r)) in stones.iter().enumerate() {
        let mut s = Surf::lathe(
            &(0..=20)
                .map(|i| {
                    let (s, c) = (PI * (f64::from(i) / 20.0 - 0.5)).sin_cos();
                    (if i % 20 == 0 { 0.0 } else { r * c }, 0.75 * r * s)
                })
                .collect::<Vec<_>>(),
            40,
        );
        s.map(|p| p * (1.0 + 0.08 * noise(60 + i as u64, p * (2.5 / r), 3)) + *c);
        rock.add(s);
    }
    Ok(vec![
        sheet.round(stuff::snow(91)?)?,
        plain.with(stuff::snow(91)?)?,
        wood.with(stuff::pine(0.0, 92)?)?,
        rock.round(stuff::stone("rock_limestone", 93)?)?,
    ]
    .into())
}

/// Bare shoot that forks: paths of `(point, radius)`.
fn shoots(
    rng: &Rng,
    root: V,
    along: V,
    long: f64,
    thick: f64,
    depth: u32,
    out: &mut Vec<Vec<(V, f64)>>,
) {
    let key = out.len() as u32;
    let u = |k| rng.uniform_f64(key, depth, k);
    let steps = 14;
    let (mut p, mut d) = (root, along.normalized());
    let mut path = vec![(p, thick)];
    let me = out.len();
    out.push(Vec::new());
    for i in 1..=steps {
        let t = f64::from(i) / f64::from(steps);
        let w = |k: u32| 2.0 * rng.uniform_f64(key, 50 + i as u32, k) - 1.0;
        d = (d + v(w(0), w(1) + 0.15, w(2)) * 0.13).normalized();
        p = p + d * (long / f64::from(steps));
        path.push((p, thick * (1.0 - 0.6 * t)));
        if depth > 0 && i >= 3 && i < steps && i % 3 == (key % 3) as i32 {
            let side = perpendicular(d);
            let a = 2.0 * PI * u(10 + i as u32);
            let away = side * a.cos() + d.cross(side) * a.sin();
            let next = (d + away * 0.9 + v(0.0, 0.1, 0.0)).normalized();
            shoots(
                rng,
                p,
                next,
                long * (0.35 + 0.3 * u(30 + i as u32)),
                thick * (1.0 - 0.6 * t) * 0.6,
                depth - 1,
                out,
            );
        }
    }
    out[me] = path;
}

fn ice_storm(cx: &Cx) -> Result<Parts, String> {
    let rain = cx.get("rain") * 1e-3 / 3600.0;
    let hours = cx.get("hours");
    let cold = cx.get("temperature");
    let (c_w, melt) = (4186.0, 3.34e5);
    // Drops of a millimetre fall at about 4 m/s: the water in the air follows from the rain.
    let (fall, r0) = (4.0, 2.5e-3);
    let wind = cx.get("wind");
    let speed = f64::hypot(fall, wind);
    let one = Dimensionless::new;
    let ice = icing::cylinder_icing(
        Length::new(r0),
        Density::new(rain * 1000.0 / fall),
        Velocity::new(speed),
        one(1.0),
        // Convection and evaporation from a thin twig in light wind (unverified).
        Quantity::new(12.0 + 14.0 * wind.sqrt()),
        Temperature::new(273.15 + cold),
        Temperature::new(273.15),
        Quantity::new(c_w),
        Quantity::new(melt),
    )
    .map_err(text)?;
    let rate = icing::freezing_rain_ice_thickness_rate(
        Velocity::new(rain * speed / fall),
        ice.freezing_fraction,
        Density::new(1000.0),
        Density::new(ICE),
    )
    .map_err(text)?;
    // A twig catches rain over its width and wears it all around.
    let thick = icing::ice_thickness_after(rate, Time::new(hours * 3600.0))
        .map_err(text)?
        .value()
        / PI;
    let lost = 1.0 - ice.freezing_fraction.value();
    let rng = Rng::new(cx.count("seed") as u64, 0x61A2E);
    let mut twigs = Vec::new();
    for (i, (y, z, up)) in [(0.10, 0.0, 0.16), (0.23, -0.06, 0.02), (0.02, 0.05, 0.05)]
        .into_iter()
        .enumerate()
    {
        let lean = 0.1 * rng.uniform_f64(i as u32, 9, 0);
        shoots(
            &rng,
            v(-0.26, y, z),
            v(1.0, up + lean, 0.1),
            0.50,
            4.0e-3,
            2,
            &mut twigs,
        );
    }
    let (mut wood, mut coat) = (Surf::default(), Surf::default());
    // Water that runs off before it freezes hangs in drops, and those grow to icicles. They stand as far
    // apart as the drops under a wet thread, 2π√2 times the capillary length.
    let apart = 2.0 * PI * 2f64.sqrt() * 2.7e-3;
    let mut count = 0u32;
    for path in &twigs {
        let points: Vec<V> = path.iter().map(|p| p.0).collect();
        wood.add(Surf::tube(&points, 12, |i| path[i].1));
        if thick <= 1e-5 {
            continue;
        }
        let last = points.len() - 1;
        let mut long = points.clone();
        let tip = (points[last] - points[last - 1]).normalized();
        long.push(points[last] + tip * (0.7 * thick));
        long.push(points[last] + tip * thick);
        coat.add(Surf::tube(&long, 20, |i| {
            let r = path[i.min(last)].1 + thick * (1.0 + 0.12 * noise(5, long[i] * 90.0, 2));
            match i as i64 - last as i64 {
                1 => 0.75 * r,
                2 => 0.25 * r,
                _ => r,
            }
        }));
        let mut walked = 0.4 * apart;
        for w in points.windows(2).zip(path.windows(2)) {
            let (ends, sizes) = w;
            let step = ends[1] - ends[0];
            walked += step.norm();
            if walked < apart {
                continue;
            }
            walked = 0.0;
            count += 1;
            let u = |k| rng.uniform_f64(count, 77, k);
            let level = (1.0 - (step.y / step.norm()).powi(2)).max(0.0).sqrt();
            let radius = sizes[0].1 + thick;
            // Half of the run-off freezes on the way down the icicle (unverified).
            let volume = 0.5 * lost * ice.captured_mass_rate_per_length.value() / r0
                * radius
                * hours
                * 3600.0
                / ICE
                * apart
                * level
                * (0.3 + 1.4 * u(0));
            let wide = (0.95 * radius).min(3.4e-3);
            let tall = (3.0 * volume / (PI * wide * wide)).min(0.075);
            if tall < 2.0 * wide {
                continue;
            }
            let top = ends[0] - v(0.0, radius * 0.3, 0.0);
            let spike: Vec<V> = (0..=16)
                .map(|i| {
                    let q = f64::from(i) / 16.0;
                    top - v(
                        1.2e-3 * noise(7, v(f64::from(count), 3.0 * q, 0.0), 2),
                        tall * q,
                        1.2e-3 * noise(8, v(f64::from(count), 3.0 * q, 0.0), 2),
                    )
                })
                .collect();
            coat.add(Surf::tube(&spike, 14, |i| {
                let q = i as f64 / 16.0;
                // Ribs of about a centimetre are common to all icicles (Ogawa & Furukawa 2002).
                let rib = 1.0 + 0.06 * (2.0 * PI * tall * q / 0.009).sin();
                wide * (1.0 - 0.8 * q.powf(0.8)) * rib
            }));
        }
    }
    let mut parts = vec![wood.round(stuff::bark(94)?)?];
    if !coat.t.is_empty() {
        parts.push(coat.round(clear("ice")?)?);
    }
    for p in &mut parts {
        lift(p, 0.12)?;
    }
    Ok(parts.into())
}

/// Moves a mesh up.
fn lift(p: &mut echo_light::integrator::Primitive, by: f64) -> Result<(), String> {
    let at = crate::Placement {
        position: v(0.0, by, 0.0),
        ..crate::Placement::default()
    };
    let moved = Parts::from(vec![p.clone()]).placed(&at)?;
    if let Some(q) = moved.primitives.into_iter().next() {
        *p = q;
    }
    Ok(())
}

fn needle_ice(cx: &Cx) -> Result<Parts, String> {
    // Water climbs through the soil to the cold surface and freezes at the foot of the needles.
    let supply = capillary_supply_velocity(
        Velocity::new(cx.get("soak") * 1e-7),
        Length::new(0.5),
        Length::new(cx.get("water_depth") * 1e-2),
    )
    .map_err(text)?;
    let high = frost_needle_height(
        supply,
        Time::new(cx.get("hours") * 3600.0),
        Density::new(1000.0),
        Density::new(ICE),
    )
    .map_err(text)?
    .value()
    .min(0.15);
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x4EED);
    let half = 0.13;
    // Needles stand in bundles with a common height; each bundle lifts a crust of soil.
    let bundles: Vec<(V, f64, V)> = (0..420u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let p = v(half * (2.0 * u(0) - 1.0), 0.0, half * (2.0 * u(1) - 1.0));
            let gap = noise(seed, p * 14.0, 3);
            (gap > -0.25).then(|| {
                let tall = high * (0.65 + 0.35 * u(2) + 0.25 * gap);
                let lean = v(u(3) - 0.5, 2.6, u(4) - 0.5).normalized();
                (p, tall.max(0.1 * high), lean)
            })
        })
        .collect();
    let kinds = 12u32;
    let thin = 0.45e-3;
    let meshes = (0..kinds)
        .map(|k| {
            let long = 0.35 + 0.65 * f64::from(k) / f64::from(kinds - 1);
            let bend = 0.08 * (f64::from(k * 7 % 5) - 2.0) / 2.0;
            let path: Vec<V> = (0..=6)
                .map(|i| {
                    let q = f64::from(i) / 6.0;
                    v(bend * high * q * q, long * 1.3 * high * q, 0.0)
                })
                .collect();
            shared(Surf::tube(&path, 6, |_| thin), false)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (mut needles, mut crumbs) = (Vec::new(), Vec::new());
    for (b, (p, tall, lean)) in bundles.iter().enumerate() {
        for i in 0..46u32 {
            let u = |k| rng.uniform_f64(b as u32, 100 + i, k);
            let (r, a) = (6.5e-3 * u(0).sqrt(), 2.0 * PI * u(1));
            let foot = *p + v(r * a.cos(), -1e-3, r * a.sin());
            let share = tall / (1.3 * high) * (0.92 + 0.12 * u(2));
            let mesh = ((share - 0.35) / 0.65 * f64::from(kinds - 1))
                .round()
                .clamp(0.0, f64::from(kinds - 1)) as u32;
            let wild = *lean + v(u(3) - 0.5, 0.0, u(4) - 0.5) * 0.10;
            needles.push(HerdCopy {
                mesh,
                rotation: upright(wild, 2.0 * PI * u(5)),
                scale: 1.0,
                position: foot,
            });
            if i < 34 {
                let up = *lean * (tall * (0.93 + 0.12 * u(6)));
                crumbs.push(HerdCopy {
                    mesh: i % 4,
                    rotation: upright(v(u(7) - 0.5, 1.0, u(8) - 0.5), 2.0 * PI * u(9)),
                    scale: (0.35 + 2.2 * u(10).powi(4)) * 1e-3,
                    position: foot + up,
                });
            }
        }
    }
    let grains = (0..4u64)
        .map(|k| {
            let mut s = Surf::lathe(
                &(0..=8)
                    .map(|i| {
                        let (s, c) = (PI * (f64::from(i) / 8.0 - 0.5)).sin_cos();
                        (if i % 8 == 0 { 0.0 } else { c }, 0.7 * s)
                    })
                    .collect::<Vec<_>>(),
                12,
            );
            s.map(|p| p * (1.0 + 0.9 * noise(300 + k, p * 1.7, 2)));
            shared(s, true)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(vec![
        // Bubbles and faces between the needles scatter the light: white, and half of it goes through.
        herd(
            meshes,
            needles,
            stuff::leaf(&[[0.70, 0.76, 0.80], [0.84, 0.87, 0.89]], 97)?,
        ),
        herd(grains, crumbs, stuff::soil(0.5, 95)?),
    ]
    .into())
}

fn dewy_web(cx: &Cx) -> Result<Parts, String> {
    let k = |id: &str| cx.si(&format!("atmos.local_winds.{id}"));
    let air = Temperature::new(273.15 + cx.get("evening"));
    let night = simulate_dew(&DewSettings {
        surface_heat_capacity: Quantity::new(k("dew_heat_capacity")?),
        emissivity: Dimensionless::new(k("dew_emissivity")?),
        heat_transfer: Quantity::new(k("dew_heat_transfer")?),
        air_temperature: air,
        sky_temperature: Temperature::new(
            273.15 + cx.get("evening") - (293.15 - k("dew_sky_temperature")?),
        ),
        relative_humidity: Dimensionless::new(cx.get("humidity") * 1e-2),
        initial_surface_temperature: air,
        duration: Time::new(cx.get("hours") * 3600.0),
        time_step: Time::new(60.0),
    })
    .map_err(text)?;
    let dew = night.last().map_or(0.0, |s| s.dew_mass.value());
    // A thread gathers the vapour of a strip of about this width (unverified).
    let strip = 0.6e-3;
    let sigma = cx.si("fluid.existing_s05_b.surface_tension")?;
    let density = Density::new(1000.0);
    let sleeve = (dew * strip / (1000.0 * PI)).sqrt();
    let rng = Rng::new(cx.count("seed") as u64, 0x3EB);
    // Web of an orb weaver: spokes, and one long thread wound over them.
    let (radius, spokes, turns) = (0.105, 27usize, cx.count("turns").max(3));
    let c = v(0.0, 0.34, 0.0);
    let angle: Vec<f64> = (0..spokes)
        .map(|i| {
            2.0 * PI * (i as f64 + 0.35 * (rng.uniform_f64(i as u32, 0, 0) - 0.5)) / spokes as f64
        })
        .collect();
    let reach: Vec<f64> = angle
        .iter()
        .map(|a| {
            radius * (1.12 + 0.22 * noise(4, v(a.cos(), a.sin(), 0.0) * 1.3, 2) - 0.10 * a.sin())
        })
        .collect();
    // The web hangs a little to one side, moved by the air.
    let place = |s: usize, r: f64| {
        let a = angle[s % spokes];
        let bow = 0.010 * (1.0 - (r / radius).powi(2));
        c + v(r * a.cos(), r * a.sin(), bow)
    };
    let mut threads: Vec<Vec<V>> = Vec::new();
    for (s, &r) in reach.iter().enumerate() {
        threads.push(vec![place(s, 0.004), place(s, 0.5 * r), place(s, r)]);
    }
    let mut spiral = Vec::new();
    for k in 0..turns * spokes {
        let q = k as f64 / (turns * spokes) as f64;
        let s = k % spokes;
        let r = (0.018 + (0.93 * reach[s] - 0.018) * q)
            * (1.0 + 0.012 * (rng.uniform_f64(k as u32, 1, 0) - 0.5));
        spiral.push(place(s, r));
    }
    let spoke_count = threads.len();
    for w in spiral.windows(2) {
        // Sticky threads sag between the spokes under the weight of the water.
        let mid = (w[0] + w[1]) * 0.5 - v(0.0, 0.035 * (w[1] - w[0]).norm(), 0.0);
        threads.push(vec![w[0], mid, w[1]]);
    }
    // Frame threads from the ends of the spokes to twigs.
    let posts = [
        vec![
            v(-0.17, 0.0, 0.0),
            v(-0.165, 0.25, 0.005),
            v(-0.15, 0.53, 0.0),
        ],
        vec![
            v(0.16, 0.0, 0.0),
            v(0.17, 0.28, -0.005),
            v(0.155, 0.55, 0.0),
        ],
    ];
    for s in 0..spokes {
        let p = place(s, reach[s]);
        threads.push(vec![p, place(s + 1, reach[(s + 1) % spokes])]);
        if s % 3 == 0 {
            let post = &posts[usize::from(p.x > 0.0)];
            let q = ((p.y - post[0].y) / (post[2].y - post[0].y)).clamp(0.05, 0.97);
            let at = if q < 0.5 {
                post[0] + (post[1] - post[0]) * (2.0 * q)
            } else {
                post[1] + (post[2] - post[1]) * (2.0 * q - 1.0)
            };
            threads.push(vec![p, at]);
        }
    }
    let mut silk = Surf::default();
    let mut beads = Vec::new();
    // The sleeve of water breaks up at the wave that grows fastest; each wave becomes one bead.
    let wave = if sleeve > 1e-6 {
        2.0 * PI
            / most_unstable_mode(Length::new(sleeve), density, Quantity::new(sigma))
                .map_err(text)?
                .wavenumber
                .value()
    } else {
        f64::INFINITY
    };
    let bead = (0.75 * sleeve * sleeve * wave).cbrt();
    for (t, path) in threads.iter().enumerate() {
        silk.add(Surf::tube(path, 4, |_| 6e-6));
        if !wave.is_finite() {
            continue;
        }
        // Dry silk of the spokes holds less water than the sticky spiral.
        let share: f64 = if t < spoke_count { 0.35 } else { 1.0 };
        for w in path.windows(2) {
            let l = (w[1] - w[0]).norm();
            let n = (l / wave).round().max(1.0) as usize;
            for i in 0..n {
                let u = |k| rng.uniform_f64(t as u32, 10 + i as u32, k);
                let q = (i as f64 + 0.5 + 0.35 * (u(0) - 0.5)) / n as f64;
                let size = bead * (share * (0.45 + 1.1 * u(1))).cbrt();
                beads.push(HerdCopy {
                    mesh: 0,
                    rotation: Mat3::identity(),
                    scale: size,
                    position: w[0] + (w[1] - w[0]) * q,
                });
            }
        }
    }
    let ball = shared(
        Surf::lathe(
            &(0..=20)
                .map(|i| {
                    let (s, c) = (PI * (f64::from(i) / 20.0 - 0.5)).sin_cos();
                    (if i % 20 == 0 { 0.0 } else { c }, s)
                })
                .collect::<Vec<_>>(),
            28,
        ),
        true,
    )?;
    let mut twigs = Surf::default();
    for p in &posts {
        let fine: Vec<V> = (0..=16)
            .map(|i| {
                let q = f64::from(i) / 8.0;
                let base = if q < 1.0 {
                    p[0] + (p[1] - p[0]) * q
                } else {
                    p[1] + (p[2] - p[1]) * (q - 1.0)
                };
                base + v(noise(21, base * 12.0, 2), 0.0, noise(22, base * 12.0, 2)) * 0.004
            })
            .collect();
        twigs.add(Surf::tube(&fine, 14, |i| 0.0042 - 0.0001 * i as f64));
    }
    let silk_paint: Material = matte([0.75; 3]);
    let mut parts = vec![silk.with(silk_paint)?, twigs.round(stuff::bark(96)?)?];
    if !beads.is_empty() {
        parts.push(herd(vec![ball], beads, clear("water")?));
    }
    Ok(parts.into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "snowfall",
        label: "庭に積もった雪",
        group: Group::Water,
        terms: &["PH-10-034", "PH-04-023"],
        about: "降った雪は自分の重さで縮み、急な所から滑り落ちて、柵や机の上に丸い山を作る。風による吹きだまりは扱わない",
        inputs: &[
            input("water", "降った量（水にして）", "mm", 25.0, 1.0, 120.0),
            input("density", "新雪の密度", "kg/m³", 100.0, 30.0, 300.0),
            input("repose", "崩れる傾き", "°", 62.0, 20.0, 80.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [1.3, 1.55, 3.9],
            [-0.1, 0.55, 0.0],
            38.0,
            Light::Bare(18.0, 150.0),
        ),
        build: snowfall,
    },
    Phenomenon {
        id: "ice_storm",
        label: "雨氷とつらら",
        group: Group::Water,
        terms: &["PH-09-048", "PH-09-021"],
        about: "氷点下の枝に落ちた雨がその場で凍る。凍りきらない水は垂れてつららになる。気温と風で凍る割合が決まる",
        inputs: &[
            input("rain", "雨の強さ", "mm/h", 2.5, 0.1, 20.0),
            input("hours", "降った時間", "時間", 8.0, 0.0, 48.0),
            input("temperature", "気温", "°C", -1.5, -10.0, -0.1),
            input("wind", "風", "m/s", 1.0, 0.0, 15.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.02, 0.28, 0.62],
            [0.0, 0.26, 0.0],
            34.0,
            Light::Day(25.0, -60.0),
        ),
        build: ice_storm,
    },
    Phenomenon {
        id: "needle_ice",
        label: "霜柱",
        group: Group::Water,
        terms: &["PH-10-035"],
        about: "土の中の水が吸い上げられて根元で凍り、氷の針が土の粒を持ち上げる。高さは水の上がる速さと時間で決まる",
        inputs: &[
            input("soak", "土の水の通しやすさ", "10⁻⁷ m/s", 2.0, 0.1, 20.0),
            input("water_depth", "地下の水までの深さ", "cm", 10.0, 2.0, 100.0),
            input("hours", "冷えた時間", "時間", 10.0, 0.0, 72.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.0, 0.060, 0.22],
            [0.0, 0.018, 0.02],
            30.0,
            Light::Day(22.0, 20.0),
        ),
        build: needle_ice,
    },
    Phenomenon {
        id: "dewy_web",
        label: "露の付いたクモの巣",
        group: Group::Water,
        terms: &["PH-09-056", "PH-05-060", "PH-08-086"],
        about: "晴れた夜に冷えた糸へ水蒸気が付く。水の鞘は表面張力で等しい間隔の玉に分かれる。糸が集める幅は代表値",
        inputs: &[
            input("evening", "夕方の気温", "°C", 15.0, 2.0, 30.0),
            input("humidity", "夕方の湿度", "%", 85.0, 20.0, 99.0),
            input("hours", "夜の長さ", "時間", 10.0, 0.0, 16.0),
            input("turns", "横糸の数", "1", 24.0, 3.0, 40.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.05, 0.33, 0.36],
            [0.0, 0.345, 0.0],
            38.0,
            Light::Day(18.0, -110.0),
        ),
        build: dewy_web,
    },
];
