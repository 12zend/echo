//! Whirlwinds, clouds of mountain waves and of aircraft, and the stars.

use std::f64::consts::PI;

use echo_atmos::local_winds::dust_devil::{self, dust_concentration};
use echo_atmos::local_winds::mountain_wave::{
    MountainWaveSettings, lcl_height, lenticular_cloud, mountain_wave,
};
use echo_atmos::storms;
use echo_atmos::upper_and_chemistry as upper;
use echo_core::math::Mat3;
use echo_core::units::{
    Acceleration, Density, Dimensionless, Length, Pressure, Quantity, Temperature, Velocity,
};
use echo_cosmos::stars::{GalaxyModel, SkyGrid, galactic_to_icrs};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Material;
use echo_light::integrator::extended::Volume;
use echo_optmat::emission::planck::spectral_radiance;

use crate::fields::{cloud, stretched, tabulate};
use crate::gallery::{Light, View};
use crate::ground::sorted;
use crate::places::{herd, shared};
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Extinction (1/m) of drops or grains with the radius `r` (m) and the density `rho`, for 1 kg of them
/// in a cubic metre: twice their cross-section.
fn veil(r: f64, rho: f64) -> f64 {
    3.0 / (2.0 * rho * r)
}

/// Deep cloud of the extinction `sigma` (1/m) at the density 1. Drops send most light on almost straight;
/// three quarters of it are counted as not scattered, which leaves the light deep inside the same
/// (δ scaling: Joseph, Wiscombe & Weinman 1976) and needs a quarter of the steps.
fn deep(
    sigma: f64,
) -> Result<
    (
        echo_core::spectral::Spectrum,
        echo_light::integrator::extended::Phase,
    ),
    String,
> {
    const FORWARD: f64 = 0.75;
    let g = (0.86 - FORWARD) / (1.0 - FORWARD);
    Ok((flat(sigma * (1.0 - FORWARD)), phases::hg(g)?))
}

/// Dust in the air: `extinction` (1/m) at the density 1. Grains of soil swallow blue light (single
/// scattering albedo of mineral dust about 0.8 at 400 nm to 0.98 at 700 nm; unverified).
fn dust(
    density: echo_light::volume::heterogeneous::Lattice,
    extinction: f64,
) -> Result<Volume, String> {
    let kept = |nm: f64| 0.80 + 0.18 * ((nm - 400.0) / 300.0).clamp(0.0, 1.0).powf(0.7);
    cloud(
        density,
        rgb::sampled(|l| extinction * (1.0 - kept(l.value() * 1e9))),
        rgb::sampled(|l| extinction * kept(l.value() * 1e9)),
        phases::hg(0.7)?,
    )
}

fn tornado(cx: &Cx) -> Result<Parts, String> {
    let (speed, core, base) = (cx.get("speed"), cx.get("core"), cx.get("base"));
    let air: f64 = cx.si("atmos.storms.tornado_air_density")?;
    let g = cx.si("env.planet.surface_gravity")?;
    let seed = cx.count("seed") as u64;
    let vortex =
        storms::RankineVortex::new(Velocity::new(speed), Length::new(core), Density::new(air))
            .map_err(text)?;
    // The funnel hangs from the cloud and trails behind at the ground.
    let axis = |y: f64| {
        let q = (1.0 - y / base).clamp(0.0, 1.0);
        let sway = |k: f64| noise(seed, v(1.3 * q, k, 0.02 * cx.time), 2);
        v(
            0.35 * q * q + 0.30 * q * sway(3.0),
            0.0,
            0.30 * q * sway(9.0),
        ) * base
    };
    // Streaks wind up around the axis: the inner air goes round more often.
    let streak = |p: V, y: f64, rise: f64| {
        let r = p.x.hypot(p.z);
        let turn = p.z.atan2(p.x) - rise * y / (r + 0.5 * core) + speed / core * cx.time;
        let (s, c) = turn.sin_cos();
        noise(seed + 1, v(2.0 * c, y / (0.9 * core), 2.0 * s), 4)
    };
    // Air that swirls in loses pressure. It turns to cloud where it has lost as much as on the way up to
    // the base of the cloud; every metre beyond that makes 2 mg of water in a kilogram.
    let drops = 10e-6;
    let water = 2.0e-6 * air * veil(drops, 1000.0);
    let half = (6.0 * core).min(1.2 * base).max(0.45 * base);
    let fall = |r: f64| {
        vortex
            .pressure_drop(Length::new(r))
            .map_or(0.0, |d| d.value())
            / (air * g)
    };
    let funnel = tabulate(v(-half, 0.0, -half), v(half, base, half), 190, |p| {
        let q = p - axis(p.y);
        let r = q.x.hypot(q.z) * (1.0 + 0.13 * streak(q, p.y, 1.5));
        let excess = fall(r) - (base - p.y) * (1.0 + 0.06 * streak(q, p.y, 0.6));
        // The box ends in the cloud, not in a wall.
        let edge = ((half - p.x.abs().max(p.z.abs())) / (0.15 * half)).clamp(0.0, 1.0);
        excess.clamp(0.0, 250.0) * edge
    })?;
    let (sigma, phase) = deep(water)?;
    let mut volumes = vec![cloud(funnel, flat(0.0), sigma.clone(), phase.clone())?];
    // The cloud above, lower where the air turns.
    let (wide, thick) = (9.0 * base, 0.45 * base);
    let low = |x: f64, z: f64| {
        let r = x.hypot(z);
        let wall = 0.10 * base * (-(r / (0.9 * base)).powi(2)).exp();
        let p = v(x, 0.0, z) * (1.0 / base);
        base - wall
            + 0.05 * base * noise(seed + 2, p * 2.2, 4)
            + 0.08 * base * (1.0 + noise(seed + 3, p * 0.5, 2))
    };
    volumes.push(stretched(
        (v(-wide, 0.85 * base, -wide), v(wide, base + thick, wide)),
        [260, 34, 260],
        |p| (p.y - low(p.x, p.z)).clamp(0.0, 250.0),
        flat(0.0),
        sigma,
        phase,
    )?);
    // Soil that the wind at the ground tears off, spread over the height that it is carried to.
    let ground = cx.si("atmos.storms.dust_roughness")?;
    let one = Dimensionless::new;
    let u = storms::friction_velocity(
        Velocity::new(speed),
        Length::new(10.0),
        Length::new(ground),
        one(0.4),
    )
    .map_err(text)?;
    let grain = cx.si("atmos.storms.dust_grain_diameter")?;
    let least = storms::threshold_friction_velocity(
        one(cx.si("atmos.storms.dust_threshold_coefficient")?),
        Density::new(2650.0),
        Acceleration::new(g),
        Length::new(grain),
        Density::new(air),
    )
    .map_err(text)?;
    let flux = storms::dust_flux(
        u,
        least,
        Density::new(air),
        Acceleration::new(g),
        one(cx.si("atmos.storms.dust_emission_coefficient")?),
    )
    .map_err(text)?;
    let high = 1.2 * core;
    let load = cx.get("dust") * flux / (speed * high);
    if load > 0.0 {
        let half = 5.0 * core;
        let field = tabulate(v(-half, 0.0, -half), v(half, 5.0 * high, half), 170, |p| {
            let q = p - axis(p.y);
            let r = q.x.hypot(q.z);
            // Most where the wind is strongest; thrown outwards with the height.
            let ring = (r - 1.1 * core - 0.35 * p.y) / (0.75 * core + 0.3 * p.y);
            let lumps = (0.75 + 1.5 * streak(q, p.y, 0.8)).max(0.0);
            (-ring * ring - p.y / high).exp() * lumps
        })?;
        volumes.push(dust(field, load * veil(0.5 * grain, 2650.0))?);
    }
    Ok(Parts {
        volumes,
        ..Parts::default()
    })
}

fn dust_devil(cx: &Cx) -> Result<Parts, String> {
    let (speed, core, high) = (cx.get("speed"), cx.get("core"), cx.get("height"));
    let seed = cx.count("seed") as u64;
    let vortex = dust_devil::RankineVortex {
        circulation: Quantity::new(2.0 * PI * core * speed),
        core_radius: Length::new(core),
        density: Density::new(cx.si("atmos.local_winds.vortex_air_density")?),
    };
    let axis = |y: f64| {
        let q = y / high;
        let sway = |k: f64| noise(seed, v(1.5 * q, k, 0.05 * cx.time), 2);
        v(
            0.10 * high * q * q + core * sway(2.0) * 2.5 * q,
            0.0,
            core * sway(5.0) * 2.5 * q,
        )
    };
    let half = (7.0 * core).max(0.22 * high);
    let load = cx.get("dust") * 1e-3;
    let field = tabulate(v(-half, 0.0, -half), v(half, 1.4 * high, half), 240, |p| {
        let q = p - axis(p.y);
        let r = q.x.hypot(q.z);
        // The column widens as air is drawn in along its sides.
        let grown = 1.0 + 1.1 * p.y / high;
        let at = |x: f64| Length::new(x);
        let c = dust_concentration(&vortex, at(r / grown), at(p.y), load, at(high)).unwrap_or(0.0);
        let wind = vortex
            .tangential_velocity(at(r.max(0.05 * core)))
            .map_or(0.0, |w| w.value());
        // Dust stands in sheets that the wind has wound up on the way.
        let age = 0.35 + p.y / (0.5 * speed);
        let (s, co) =
            (q.z.atan2(q.x) - wind / r.max(0.05 * core) * (cx.time - age).max(-2.5)).sin_cos();
        let sheets = noise(seed + 1, v(1.8 * co, 0.5 * p.y / core, 1.8 * s), 4);
        // The middle is clearer: the air sinks there and the grains are flung out.
        let hollow = 1.0 - 0.65 * (-(r / (0.7 * core * grown)).powi(2)).exp();
        let foot = 1.0 + 4.0 * (-p.y / (0.8 * core)).exp();
        c * hollow * foot * (0.25 + 2.8 * sheets).max(0.0) / load.max(1e-12)
    })?;
    // Fine sand and silt: grains of 20 µm.
    Ok(Parts {
        volumes: vec![dust(field, load * veil(10e-6, 2650.0))?],
        ..Parts::default()
    })
}

fn lenticular(cx: &Cx) -> Result<Parts, String> {
    let (wind, height, width) = (cx.get("wind"), cx.get("ridge"), cx.get("width"));
    let seed = cx.count("seed") as u64;
    let long = 20.0 * width;
    let steady = cx.si("atmos.local_winds.brunt_vaisala")?;
    let settings = MountainWaveSettings {
        wind: Velocity::new(wind),
        brunt_vaisala: Quantity::new(steady),
        height: Length::new(height),
        half_width: Length::new(width),
        domain_length: Length::new(long),
        nx: 256,
    };
    // Lift that turns the air to cloud.
    let g = cx.si("env.planet.surface_gravity")?;
    let lift = lcl_height(
        Temperature::new(280.0),
        Temperature::new(280.0 - cx.get("dry")),
        Quantity::new(g / 1005.0),
        Quantity::new(1.8e-3),
    )
    .map_err(text)?;
    let top = 1.45 * 2.0 * PI * wind / steady;
    let nz = 150;
    let wave = mountain_wave(&settings, Length::new(top), nz).map_err(text)?;
    let wet = lenticular_cloud(&wave, lift).map_err(text)?;
    let across = 2.2 * width;
    let layer = 2.0 * PI * wind / steady;
    let at = |values: &[f64], x: f64, y: f64| {
        let (a, b) = (
            ((x / long + 0.5) * wave.nx as f64).clamp(0.0, (wave.nx - 2) as f64),
            (y / top * (nz - 1) as f64).clamp(0.0, (nz - 2) as f64),
        );
        let (i, j) = (a as usize, b as usize);
        let (s, t) = (a - i as f64, b - j as f64);
        let q = |i, j| values[wave.index(i, j)];
        (q(i, j) * (1.0 - s) + q(i + 1, j) * s) * (1.0 - t)
            + (q(i, j + 1) * (1.0 - s) + q(i + 1, j + 1) * s) * t
    };
    let most = wet.cloud.iter().copied().fold(0.0, f64::max);
    if most <= 0.0 {
        return Err("空気が乾いていて、この山と風では雲ができない".into());
    }
    let half = 3.2 * width;
    let field = |p: V| {
        // The wave over a ridge of limited length dies out to its sides; the moist air lies in layers,
        // which gives a stack of plates.
        let side = (-(p.z / across).powi(2)).exp();
        let damp = 90.0 * ((p.y - layer) / 380.0).powi(2);
        let sheets = 60.0 * noise(seed, v(0.0, p.y / 130.0, 0.0), 2);
        let torn = 5.0 * noise(seed + 1, v(p.x / 900.0, p.y / 200.0, p.z / 900.0), 4);
        let excess = at(&wave.eta, p.x, p.y) * side - lift.value();
        (excess - damp + sheets + torn).clamp(0.0, 400.0)
    };
    // About 1.2 mg of water per kilogram and metre of lift in the cold air up there.
    let drops = 8e-6;
    let water = 1.2e-6 * 0.6 * veil(drops, 1000.0);
    let (sigma, phase) = deep(water)?;
    let tall = 1500.0f64.min(0.45 * layer);
    let volume = stretched(
        (v(-half, layer - tall, -half), v(half, layer + tall, half)),
        [200, 130, 200],
        field,
        flat(0.0),
        sigma,
        phase,
    )?;
    // The ridge that lifts the air.
    let wide = 4.0 * width;
    let shape = Surf::heights((wide, wide), (420, 420), |x, z| {
        let bell = (-(x / width).powi(2) - (z / (1.3 * across)).powi(2)).exp();
        let rough = noise(seed + 5, v(x, 0.0, z) * (2.2 / width), 6);
        let edge = ((wide - x.abs().max(z.abs())) / (0.3 * wide)).clamp(0.0, 1.0);
        height * (bell * (1.0 + 0.55 * rough) + 0.10 * (0.4 + rough).max(0.0) * edge)
            - 0.02 * height * (1.0 - edge)
    });
    let line = 0.62 * height;
    let parts = sorted(&shape, 2, |[a, b, c]| {
        let m = (a + b + c) * (1.0 / 3.0);
        usize::from(m.y + 0.14 * height * noise(seed + 6, m * (6.0 / width), 3) > line)
    });
    let mut primitives = Vec::new();
    for (s, m) in parts
        .into_iter()
        .zip([stuff::hillside(81)?, stuff::snow(82)?])
    {
        if !s.t.is_empty() {
            primitives.push(s.round(m)?);
        }
    }
    Ok(Parts {
        primitives,
        volumes: vec![volume],
        ..Parts::default()
    })
}

/// Airliner about 60 m long with its nose towards `+x`, middle at the origin.
fn airliner() -> Surf {
    let mut s = Surf::default();
    let body: Vec<V> = (0..=30)
        .map(|i| v(32.0 - 2.1 * f64::from(i), 0.0, 0.0))
        .collect();
    s.add(Surf::tube(&body, 20, |i| {
        let q = i as f64 / 30.0;
        3.0 * (q / 0.08)
            .min(1.0)
            .sqrt()
            .min(((1.0 - q) / 0.3).min(1.0).powf(0.7))
            .max(0.05)
    }));
    let mut wing = |root: V, tip: V, chords: (f64, f64)| {
        let w = Surf::grid(24, 8, true, |a, b| {
            let (sin, cos) = (2.0 * PI * a).sin_cos();
            let c = chords.0 + (chords.1 - chords.0) * b;
            let p = root + (tip - root) * b;
            let span = (tip - root).normalized();
            let thick = v(1.0, 0.0, 0.0).cross(span).normalized();
            p + v(0.5 * c * cos, 0.0, 0.0) + thick * (0.055 * c * sin)
        });
        s.add(w);
    };
    for z in [-1.0, 1.0] {
        wing(v(3.0, -1.2, z * 2.0), v(-13.0, 1.0, z * 30.0), (12.0, 2.5));
        wing(v(-25.0, 1.0, z * 1.0), v(-31.0, 1.6, z * 10.0), (6.0, 2.0));
    }
    wing(v(-24.0, 2.0, 0.0), v(-31.0, 11.0, 0.0), (8.0, 3.0));
    for z in [-10.0, 10.0] {
        let pod: Vec<V> = (0..=6).map(|i| v(4.5 - f64::from(i), -2.6, z)).collect();
        s.add(Surf::tube(&pod, 16, |i| 1.5 - 0.06 * i as f64));
    }
    s
}

fn contrail(cx: &Cx) -> Result<Parts, String> {
    let kelvin = 273.15 + cx.get("temperature");
    let cold = Temperature::new(kelvin);
    let ice = upper::ice_saturation_pressure(cold).map_err(text)?.value();
    let wet = cx.get("humidity") * 1e-2;
    let vapour = Pressure::new(wet * ice);
    let pressure = cx.si("atmos.upper_and_chemistry.contrail_pressure")?;
    // Kerosene: 1.25 kg of water and 43.2 MJ per kilogram.
    let (emitted, burn) = (1.25, cx.get("fuel") * 1e-3);
    let slope =
        upper::contrail_mixing_slope(emitted, 1004.0, Pressure::new(pressure), 0.622, 43.2e6, 0.3)
            .map_err(text)?;
    let warmest = upper::contrail_threshold_temperature(vapour, slope).map_err(text)?;
    let (speed, high) = (cx.get("speed"), 1e3 * cx.get("altitude"));
    let far = 1e3 * cx.get("distance");
    let place = v(0.0, high, -far);
    let mut plane = airliner();
    let nose = speed * cx.time + 1e3 * cx.get("ahead");
    plane.map(|p| p + place + v(nose, 0.0, 0.0));
    let mut parts = Parts::from(vec![plane.round(stuff::glaze(
        [0.82, 0.84, 0.86],
        0.15,
        7,
    )?)?]);
    if !upper::contrail_forms(cold, warmest) {
        return Ok(parts);
    }
    // Number of crystals and their first mass, per metre of flight.
    let number = 5e14 * burn;
    let density = 917.0;
    let per = |r: f64| 4.0 / 3.0 * PI * r.powi(3) * density;
    let first = (emitted * burn / number / per(1.0)).cbrt();
    let steam = ice / (461.5 * kelvin);
    // In dry air crystals shrink by diffusion, dr²/dt = 2 D ρ_ice (S − 1)/ρ.
    let spread = 2.0e-5 * (kelvin / 273.15).powf(1.8) * 101_325.0 / pressure;
    let fade = if upper::contrail_persists(cold, vapour).map_err(text)? {
        0.0
    } else {
        2.0 * spread * steam * (1.0 - wet) / density
    };
    let life = if fade > 0.0 {
        first * first / fade
    } else {
        f64::INFINITY
    };
    let span = 1e3 * cx.get("length");
    let last = (life * speed).min(span);
    let seed = cx.count("seed") as u64;
    // Cross-section per metre of flight, at the time `t` after the aircraft.
    let area = |t: f64, wide: f64| {
        let gain = steam * (wet - 1.0).max(0.0) * PI * wide * wide / number;
        let r2 = ((first.powi(3) + gain / per(1.0)).powf(2.0 / 3.0) - fade * t).max(0.0);
        2.0 * PI * r2 * number
    };
    let field = |p: V| {
        let back = nose - 10.0 - p.x;
        if back < 0.0 {
            return 0.0;
        }
        let t = back / speed;
        // The two jets are caught by the vortices of the wing tips, sink with them and break up into puffs;
        // after that the air spreads them (15 m²/s; unverified).
        let wide = (1.0 + 9.0 * (t / 12.0).min(1.0)).hypot((2.0 * 15.0 * t).sqrt() * 0.7);
        let sink = 1.8 * t.min(90.0);
        let s = v(back / 160.0, 0.0, 0.05 * t);
        let sway = noise(seed, s, 3) * (0.55 * wide).min(60.0);
        let puff = 1.0 + 0.8 * noise(seed + 1, v(back / 70.0, 0.0, 0.0), 3) * (t / 25.0).min(1.0);
        let gap = 11.0 + 0.4 * wide;
        let y = p.y - high + 2.0 + sink - 0.5 * sway;
        let z = p.z + far - sway;
        let lump = 1.0 + 0.5 * noise(seed + 2, p * (1.0 / (1.2 * wide)), 3);
        let one = |c: f64| (-0.5 * (y * y + (z - c).powi(2)) / (wide * wide)).exp();
        let end = ((last - back) / (0.15 * last)).clamp(0.0, 1.0);
        area(t, wide) / (4.0 * PI * wide * wide)
            * (one(-gap) + one(gap))
            * puff.max(0.0)
            * lump
            * end
    };
    // Fine cells behind the aircraft, coarse ones far back.
    let mut start = 0.0;
    for (end, half, n) in [
        (0.03, 30.0, [260, 34, 60]),
        (0.2, 90.0, [420, 40, 70]),
        (1.0, 260.0, [700, 60, 70]),
    ] {
        let end = (end * span).min(last);
        if end <= start {
            break;
        }
        let sink = 1.8 * (end / speed).min(90.0);
        let lo = v(nose - 10.0 - end, high - sink - half, -far - half);
        let hi = v(nose - 10.0 - start, high + 0.6 * half, -far + half);
        parts.volumes.push(stretched(
            (lo, hi),
            n,
            field,
            flat(0.0),
            flat(1.0),
            phases::ice()?,
        )?);
        start = end;
    }
    Ok(parts)
}

/// Rough colour temperature of a star of the main sequence with the absolute magnitude `m` (K): from 20 000
/// at −3 to 3000 at 12 (Allen, *Astrophysical Quantities*; read off, unverified).
fn star_kelvin(m: f64) -> f64 {
    let table: [(f64, f64); 8] = [
        (-4.0, 25_000.0),
        (-1.0, 15_000.0),
        (1.0, 9_500.0),
        (3.0, 7_000.0),
        (5.0, 5_800.0),
        (7.0, 4_600.0),
        (10.0, 3_600.0),
        (15.0, 2_800.0),
    ];
    let k = table
        .windows(2)
        .position(|w| m < w[1].0)
        .unwrap_or(table.len() - 2);
    let (a, b) = (table[k], table[k + 1]);
    let f = ((m - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
    a.1 * (b.1 / a.1).powf(f)
}

fn starry_sky(cx: &Cx) -> Result<Parts, String> {
    let model = GalaxyModel::from_params(cx.params).map_err(text)?;
    let faint = cx.get("faintest");
    let stars = SkyGrid::new(36)
        .map_err(text)?
        .sample(&model, cx.count("seed") as u64, faint);
    let (lat, turn) = (
        cx.get("latitude").to_radians(),
        (15.0 * cx.get("sidereal")).to_radians() + 7.292_115e-5 * cx.time,
    );
    // From the axis of the Earth to up `y`, east `x`, south `z`.
    let sky = |d: [f64; 3]| {
        let (s, c) = turn.sin_cos();
        let (south, east, pole) = (d[0] * c + d[1] * s, d[1] * c - d[0] * s, d[2]);
        let (sl, cl) = lat.sin_cos();
        v(east, south * cl + pole * sl, south * sl - pole * cl)
    };
    // A star is a point. Eye and lens spread it to about a minute of arc; the disk drawn here has that size
    // and gives the light of the star.
    let far = 1.0e5;
    let blur = (cx.get("blur") / 60.0).to_radians();
    let planck = cx.planck()?;
    let ball = shared(
        Surf::lathe(
            &(0..=6)
                .map(|i| {
                    let (s, c) = (PI * (f64::from(i) / 6.0 - 0.5)).sin_cos();
                    (if i % 6 == 0 { 0.0 } else { c }, s)
                })
                .collect::<Vec<_>>(),
            10,
        ),
        false,
    )?;
    let mut bins: std::collections::BTreeMap<(i32, i32), Vec<HerdCopy>> =
        std::collections::BTreeMap::new();
    for s in &stars {
        let d = sky(galactic_to_icrs(s.l, s.b));
        if d.y < -0.02 {
            continue;
        }
        let kind = (
            (s.v_mag * 3.0).round() as i32,
            (star_kelvin(s.m_abs).ln() * 6.0).round() as i32,
        );
        bins.entry(kind).or_default().push(HerdCopy {
            mesh: 0,
            rotation: Mat3::identity(),
            scale: far * blur,
            position: d * far,
        });
    }
    let primitives = bins
        .into_iter()
        .map(|((m, k), copies)| {
            // V = 0 is 3.63e-2 W m⁻² m⁻¹ at 550 nm (Bessell 1979).
            let flux = 3.63e-2 * 10f64.powf(-0.4 * f64::from(m) / 3.0);
            let kelvin = Temperature::new((f64::from(k) / 6.0).exp());
            let shape = |l: Length| spectral_radiance(&planck, l, kelvin).value();
            let top = shape(Length::new(550e-9));
            let light = flux / (PI * blur * blur);
            let glow = rgb::sampled(|l| light * shape(l) / top);
            herd(
                vec![ball.clone()],
                copies,
                Material::lambertian(flat(0.0)).with_emission_spectrum(glow),
            )
        })
        .collect::<Vec<_>>();
    if primitives.is_empty() {
        return Err("見える星がない".into());
    }
    Ok(primitives.into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "tornado",
        label: "竜巻",
        group: Group::Air,
        terms: &["PH-09-028", "PH-09-013"],
        about: "渦の中は気圧が下がり、雲の底まで昇ったのと同じだけ冷えた所が漏斗の雲になる。地面の土は風の強さに応じて巻き上がる。渦の形は決まった式で、空気の流れは解かない",
        inputs: &[
            input("speed", "一番強い風", "m/s", 85.0, 20.0, 140.0),
            input("core", "一番強い風までの半径", "m", 60.0, 10.0, 300.0),
            input("base", "雲の底の高さ", "m", 700.0, 200.0, 2000.0),
            input("dust", "土の巻き上がりやすさ", "倍", 1.0, 0.0, 10.0),
            SEED,
        ],
        duration: Some(20.0),
        view: View::new(
            [0.0, 3.0, 2300.0],
            [60.0, 420.0, 0.0],
            34.0,
            Light::Day(24.0, 30.0),
        ),
        build: tornado,
    },
    Phenomenon {
        id: "dust_devil",
        label: "塵旋風（つむじ風）",
        group: Group::Air,
        terms: &["PH-09-052"],
        about: "日なたの地面で生まれた渦が砂を巻き上げる。砂の濃さは渦の半径と高さで決まり、縞は風に巻かれてできる。空気の流れは解かない",
        inputs: &[
            input("speed", "一番強い風", "m/s", 14.0, 3.0, 40.0),
            input("core", "一番強い風までの半径", "m", 2.0, 0.3, 15.0),
            input("height", "高さ", "m", 40.0, 5.0, 300.0),
            input("dust", "地面近くの砂の濃さ", "g/m³", 8.0, 0.0, 20.0),
            SEED,
        ],
        duration: Some(20.0),
        view: View::new(
            [0.0, 1.7, 60.0],
            [1.5, 15.0, 0.0],
            36.0,
            Light::Day(50.0, 30.0),
        ),
        build: dust_devil,
    },
    Phenomenon {
        id: "lenticular",
        label: "レンズ雲",
        group: Group::Air,
        terms: &["PH-09-054"],
        about: "山を越える風が上空に波を作り、波の頂で冷えた空気が動かない雲になる。高さは風の強さと空気の安定さで決まる。湿った層の重なりは乱数",
        inputs: &[
            input("wind", "風", "m/s", 10.0, 4.0, 25.0),
            input("ridge", "山の高さ", "m", 900.0, 200.0, 3000.0),
            input("width", "山の幅の半分", "m", 2000.0, 500.0, 6000.0),
            input("dry", "気温と露点の差", "K", 2.0, 0.2, 20.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [2500.0, 250.0, 15_000.0],
            [0.0, 3900.0, 0.0],
            40.0,
            Light::Day(22.0, 20.0),
        ),
        build: lenticular,
    },
    Phenomenon {
        id: "contrail",
        label: "飛行機雲",
        group: Group::Air,
        terms: &["PH-09-055"],
        about: "排気の水蒸気が冷たい空気と混ざって凍る。気温が高いとできず、空気が乾いているとすぐ消え、湿っていると長く残って広がる",
        inputs: &[
            input("temperature", "上空の気温", "°C", -56.0, -80.0, -20.0),
            input("humidity", "氷に対する湿度", "%", 108.0, 5.0, 150.0),
            input("altitude", "高さ", "km", 10.5, 6.0, 14.0),
            input("distance", "横の距離", "km", 9.0, 0.0, 60.0),
            input("ahead", "飛行機の位置", "km", 5.0, -40.0, 40.0),
            input("length", "描く長さ", "km", 40.0, 1.0, 120.0),
            input("speed", "速さ", "m/s", 240.0, 100.0, 300.0),
            input("fuel", "燃料の消費", "g/m", 7.0, 1.0, 20.0),
            SEED,
        ],
        duration: Some(60.0),
        view: View::new(
            [0.0, 1.7, 0.0],
            [-0.25, 1.95, -0.3],
            50.0,
            Light::Day(35.0, 120.0),
        ),
        build: contrail,
    },
    Phenomenon {
        id: "starry_sky",
        label: "星空",
        group: Group::Space,
        terms: &["PH-18-049", "PH-08-058"],
        about: "銀河の星の数の分布から引いた星。明るさの分布は本物と同じだが、一つ一つの位置は乱数で、実際の星座ではない。星は目で見たときのぼけの大きさの円盤で描く",
        inputs: &[
            input("faintest", "一番暗い星の等級", "等", 7.5, 2.0, 9.0),
            input("latitude", "緯度", "°", 35.0, -90.0, 90.0),
            input("sidereal", "恒星時", "時", 18.0, 0.0, 24.0),
            input("blur", "星のぼけの半径", "分", 2.5, 0.5, 6.0),
            SEED,
        ],
        duration: Some(3600.0),
        view: View::new([0.0, 1.7, 0.0], [0.0, 2.35, 1.0], 65.0, Light::Dark),
        build: starry_sky,
    },
];
