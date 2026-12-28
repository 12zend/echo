//! The sea in a street, an egg between fresh and salt water, a finger of ice under the sea ice, a jammed river,
//! the last snow of a slope, and sea water that turns sour.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Length, Pressure, Temperature};
use echo_hydro::coastal::acidification::carbonate_equilibrium;
use echo_hydro::coastal::ice_jam::depth_for_discharge;
use echo_hydro::coastal::surge::{inverse_barometer, wind_setup};
use echo_hydro::cryosphere::sea_ice::{Salinity, freezing_point};
use echo_hydro::cryosphere::snow::{DegreeDayFactor, degree_day_melt};
use echo_light::geometry::HerdCopy;

use super::common::{House, conifers, earth, foam, painted, step, vista, water, water_colour};
use super::kit::{Jar, WATER, facing, side_light, slab};
use super::tools::{light_pad, text, tint};
use crate::fields::stretched;
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::metal;
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

const STREET: ([f64; 3], [f64; 3]) = ([0.6, 3.4, 17.0], [-0.4, 1.7, -12.0]);
const RIVER: ([f64; 3], [f64; 3]) = ([13.0, 7.2, 30.0], [-2.0, 0.6, -12.0]);
const SLOPE: ([f64; 3], [f64; 3]) = ([0.0, 3.4, 16.0], [1.0, 2.6, -10.0]);

/// Height of the sea over the calm tide: the low pressure lifts it, the wind piles it up.
///
/// Terms: PH-10-010
fn surge(cx: &Cx) -> Result<f64, String> {
    let g = Acceleration::new(cx.si("env.planet.surface_gravity")?);
    let rho = Density::new(1025.0);
    let lifted = inverse_barometer(
        Pressure::new(100.0 * cx.get("pressure")),
        Pressure::new(101_325.0),
        rho,
        g,
    );
    // Drag of the wind: ρ C U² with C = (0.8 + 0.065 U)/1000 (Wu 1982).
    let u = cx.get("wind");
    let stress = 1.2 * 1e-3 * (0.8 + 0.065 * u) * u * u;
    let piled = wind_setup(
        Pressure::new(stress),
        Length::new(cx.si("hydro.coastal.surge_fetch")?),
        rho,
        g,
        Length::new(cx.si("hydro.coastal.surge_depth")?),
    );
    Ok(lifted.value() + piled.value())
}

fn flooded(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x50_26E);
    // The street lies this much over the tide; `y = 0` is the street.
    let level = surge(cx)? - cx.get("quay");
    let mut parts = Vec::new();
    let walls = [
        [0.62, 0.55, 0.42],
        [0.68, 0.66, 0.61],
        [0.55, 0.36, 0.27],
        [0.46, 0.53, 0.55],
        [0.66, 0.58, 0.35],
    ];
    let mut z = 13.0;
    for row in 0..6u32 {
        let mut next: f64 = 0.0;
        for (k, side) in [-1.0, 1.0].into_iter().enumerate() {
            let u = |n| rng.uniform_f64(row, k as u32, n);
            let (a, b) = (8.2 + 1.8 * u(0), 7.5);
            let mut h = House::new((a, b), 2 + u32::from(u(1) > 0.72), 0.75 + 0.2 * u(2));
            let at = v(side * (3.9 + 0.5 * b + 0.3 * u(3)), 0.0, z - 0.5 * a);
            // The ridge runs along the street.
            h.map(move |p| v(p.z * side, p.y, p.x) + at);
            // A mirror turns the faces inside out.
            if side < 0.0 {
                for s in [&mut h.walls, &mut h.roof, &mut h.frames, &mut h.panes] {
                    s.t.iter_mut().for_each(|t| t.swap(1, 2));
                }
            }
            parts.extend(h.built(
                walls[(u(4) * 5.0) as usize % 5],
                [0.30 + 0.12 * u(5), 0.13, 0.08],
                5600 + 40 * row + 20 * k as u32,
            )?);
            next = next.max(a);
        }
        z -= next + 0.9 + 1.2 * rng.uniform_f64(row, 9, 0);
    }
    let quay = z + 1.0;
    let ground = slab([-60.0, -4.0, quay], [60.0, 0.0, 60.0], 0.02);
    parts.push(ground.with(stuff::asphalt(5661)?)?);
    // Lamps and bollards; the row shows how deep the water is.
    let mut posts = Surf::default();
    let mut lamps = Surf::default();
    for k in 0..6 {
        let at = v(
            if k % 2 == 0 { -3.0 } else { 3.0 },
            0.0,
            9.0 - 8.0 * f64::from(k),
        );
        posts.add(Surf::tube(&[at, at + v(0.0, 0.7, 0.0)], 20, |_| 0.075));
        posts.add(Surf::tube(&[at, at + v(0.0, 3.7, 0.0)], 20, |_| 0.045));
        let mut cap = Surf::lathe(&[(0.0, 4.22), (0.21, 4.08), (0.19, 4.06), (0.0, 4.06)], 24);
        cap.map(|p| p + at);
        posts.add(cap);
        let mut l = Surf::lathe(&[(0.0, 3.68), (0.10, 3.70), (0.165, 4.06), (0.0, 4.06)], 6);
        l.map(|p| p + at);
        lamps.add(l);
    }
    parts.push(posts.with(stuff::glaze([0.03, 0.045, 0.04], 0.3, 5662)?)?);
    parts.push(lamps.with(stuff::glaze([0.55, 0.55, 0.50], 0.1, 5663)?)?);
    // Wind waves: higher on the open sea than between the houses.
    let t = cx.time;
    let wave = |x: f64, z: f64| {
        let open = step(quay + 6.0, quay - 14.0, z);
        let mut h = 0.0;
        for i in 0..26u32 {
            let u = |n| rng.uniform_f64(i, 77, n);
            let long = 0.55 * 24f64.powf(u(0));
            let k = 2.0 * PI / long;
            let a = 0.9 * (u(1) - 0.5) + 0.5 * PI;
            let w = (9.81 * k * (k * 2.0).tanh()).sqrt();
            // Steepness of a breaking sea spread over the waves (representative).
            let high = 0.011 * long * if long > 3.0 { open } else { 0.30 + 0.70 * open };
            h += high * (k * (x * a.cos() + z * a.sin()) - w * t + 2.0 * PI * u(2)).sin();
        }
        h
    };
    let sea = vista(STREET, (0.12, 4000.0), (900, 640), |x, z| {
        level + wave(x, z)
    });
    let body = water_colour(2.0, 0.09);
    let steep = move |p: V| {
        let open = step(quay + 4.0, quay - 10.0, p.z);
        let crest = (p.y - level) / 0.30;
        let streak = noise(seed + 5, v(p.x * 0.9, 0.0, p.z * 0.28), 5);
        open * crest + 0.9 * streak > 0.78
    };
    parts.extend(painted(
        &sea,
        |p, _| usize::from(steep(p)),
        vec![
            water(body, 0.30, 0.010, 0.05, 5664)?,
            foam([0.62, 0.63, 0.62], 0.25, 5665)?,
        ],
    )?);
    Ok(parts.into())
}

/// Density (kg/m³) at the height `y` over the border between salt water below and fresh water above that have
/// mixed by the diffusion of salt over `spread` (m).
///
/// Terms: PH-10-011
fn layered(fresh: f64, salt: f64, spread: f64, y: f64) -> f64 {
    // Error function, Abramowitz & Stegun 7.1.26.
    let x = y / spread;
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let e = 1.0
        - t * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))))
            * (-x * x).exp();
    0.5 * (fresh + salt) - 0.5 * (salt - fresh) * x.signum() * e
}

fn egg(cx: &Cx) -> Result<Parts, String> {
    // Salt adds 7.6 kg/m³ for each per cent (sea water, rounded, unverified).
    let salt = 998.2 + 7.6 * cx.get("salt");
    let spread = 2.0 * (1.5e-9 * 3600.0 * cx.get("hours")).sqrt();
    let own = cx.get("egg");
    let (inner, level, border) = (0.046, 0.185, 0.088);
    // The egg rests where the water it displaces weighs as much: the mean over its height.
    let half = 0.0215;
    let held = |y: f64| {
        let n = 60;
        let (mut sum, mut all) = (0.0, 0.0);
        for i in 0..n {
            let q = -1.0 + 2.0 * (f64::from(i) + 0.5) / f64::from(n);
            let w = 1.0 - q * q;
            sum += w * layered(998.2, salt, spread, y + q * half - border);
            all += w;
        }
        sum / all
    };
    let (mut lo, mut hi) = (0.005 + half, level - half);
    for _ in 0..60 {
        let m = 0.5 * (lo + hi);
        if held(m) > own { lo = m } else { hi = m }
    }
    let y = 0.5 * (lo + hi);
    let jar = Jar {
        inner,
        wall: 0.0026,
        base: 0.005,
        tall: 0.215,
        level,
        n: WATER,
    };
    let mut parts = jar.build(|_| 0.0)?;
    // Lying egg: one end blunter.
    let mut shell = Surf::lathe(
        &(0..=64)
            .map(|i| {
                let a = PI * f64::from(i) / 64.0;
                let x = -a.cos();
                (half * a.sin().max(0.0) * (1.0 + 0.13 * x), 0.0285 * x)
            })
            .collect::<Vec<_>>(),
        96,
    );
    shell.map(|p| {
        let (s, c) = (0.09f64).sin_cos();
        let q = v(p.y, p.z, -p.x);
        v(q.x * c - q.y * s, q.x * s + q.y * c, q.z) + v(0.002, y, 0.0)
    });
    parts.push(side_light()?);
    parts.push(shell.round(stuff::plaster([0.72, 0.50, 0.36], 5611)?)?);
    // The salt water was dyed: the dye spreads like the salt (a little slower in truth).
    let dye = stretched(
        (v(-inner, 0.0052, -inner), v(inner, level - 0.002, inner)),
        [40, 260, 40],
        |p| {
            if p.x.hypot(p.z) > inner - 1e-3 {
                return 0.0;
            }
            (layered(998.2, salt, spread, p.y - border) - 998.2) / (salt - 998.2).max(1e-9)
        },
        rgb::sampled(tint([0.10, 0.42, 0.72], 0.09)),
        flat(0.0),
        phases::hg(0.0)?,
    )?;
    parts.push(light_pad(v(-0.16, 0.0, -0.20), v(0.16, 0.27, -0.193))?);
    Ok(Parts {
        primitives: parts,
        volumes: vec![dye],
        ..Parts::default()
    })
}

/// Ice (m³) that brine of the temperature `cold` (K below the freezing point of the sea around it) makes when
/// `flow` kg/s of it runs for `time` seconds and gives all of its cold away.
///
/// Terms: PH-10-027
fn frozen(flow: f64, cold: f64, time: f64) -> f64 {
    // Heat of sea water and latent heat of ice, rounded.
    flow * 3990.0 * cold * time / (917.0 * 3.34e5)
}

fn brinicle(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xB21C);
    let around = freezing_point(Salinity::new(cx.si("hydro.s10b.brine_initial_salinity")?))
        .map_err(text)?
        .value();
    // Brine colder than its own salt lets it stay liquid would freeze.
    if around - cx.get("cold") < 252.0 {
        return Err("塩水がすべて凍る温度より冷たい".into());
    }
    let hours = cx.get("hours") + cx.time / 3600.0;
    let ceiling = 2.6;
    let mut ice = Surf::default();
    for (k, (x, z, flow, late)) in [
        (0.15, 0.0, 1.0, 0.0),
        (-0.95, -0.9, 0.55, 0.35),
        (1.25, -1.3, 0.7, 0.2),
    ]
    .into_iter()
    .enumerate()
    {
        let on = hours * (1.0 - late);
        let volume = frozen(1e-3 * cx.get("flow") * flow, cx.get("cold"), 3600.0 * on);
        let long = (0.01 * cx.get("speed") * 60.0 * on * (0.8 + 0.2 * flow)).min(ceiling - 0.05);
        // A cone: V = π R² L / 3.
        let root = (3.0 * volume / (PI * long)).sqrt();
        let n = 260;
        let m = 72;
        let mut s = Surf::grid(m, n, true, |a, b| {
            let (sin, cos) = (2.0 * PI * a).sin_cos();
            let d = long * b;
            let y = ceiling + 0.02 - d;
            // It wanders with the slow current and is covered with plates of ice.
            let bend = v(
                0.05 * noise(seed + k as u64, v(d * 1.6, 0.0, 0.0), 3) * d,
                0.0,
                0.05 * noise(seed + 9 + k as u64, v(d * 1.6, 5.0, 0.0), 3) * d,
            );
            let r = root * (1.0 - b).max(0.0) + 0.011 * (1.0 - b.powi(12));
            let flare = 0.10 * (-d / 0.06).exp();
            let q = v(cos * 2.2, d * 9.0, sin * 2.2);
            let rough = 1.0
                + 0.55 * noise(seed + 20 + k as u64, q, 3)
                + 0.45 * noise(seed + 30 + k as u64, v(q.x * 3.0, q.y * 3.5, q.z * 3.0), 3).abs();
            let e = (r + flare) * rough.max(0.3);
            v(x + e * cos, y, z - e * sin) + bend
        });
        // Front outwards.
        let [i, j, l] = s.t[m * n / 2].map(|i| s.v[i as usize]);
        let out = (i + j + l) * (1.0 / 3.0);
        if (j - i).cross(l - i).dot(v(out.x - x, 0.0, out.z - z)) < 0.0 {
            s.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
        ice.add(s);
    }
    // Underside of the sea ice: broad waves with plates of new ice.
    let under = |x: f64, z: f64| {
        ceiling
            + 0.10 * noise(seed + 40, v(x * 0.7, 0.0, z * 0.7), 3)
            + 0.035 * noise(seed + 41, v(x * 5.0, 0.0, z * 5.0), 4).abs()
    };
    let roof = facing(
        Surf::grid(500, 500, false, |a, b| {
            let (x, z) = (24.0 * (a - 0.5), 7.0 - 24.0 * b);
            v(x, under(x, z), z)
        }),
        v(0.0, -1.0, 0.0),
    );
    let floor = |x: f64, z: f64| {
        // The shore rises behind and meets the ice.
        0.10 * noise(seed + 50, v(x, 0.0, z) * 0.9, 4) - 0.02 + 2.9 * step(-3.5, -15.0, z)
    };
    let bed = facing(
        Surf::grid(420, 420, false, |a, b| {
            let (x, z) = (24.0 * (a - 0.5), 7.0 - 24.0 * b);
            v(x, floor(x, z), z)
        }),
        v(0.0, 1.0, 0.0),
    );
    // Starfish and stones on the sea floor.
    let arms = Surf::grid(200, 24, true, |a, b| {
        let t = 2.0 * PI * a;
        let (s, c) = t.sin_cos();
        let arm = (2.5 * t).cos().abs().powf(1.6);
        let r = (0.22 + 0.78 * arm) * (1.0 - b);
        let thick = 0.16 * (1.0 - (1.0 - b).powi(3)).max(0.0).sqrt() * (0.55 + 0.45 * (1.0 - r));
        v(r * c, thick, -r * s)
    });
    let star = shared(facing(arms, v(0.0, 1.0, 0.0)), true)?;
    let stars: Vec<HerdCopy> = (0..46u32)
        .map(|i| {
            let u = |n| rng.uniform_f64(i, 4, n);
            let (x, z) = (5.5 * (u(0) - 0.5), 1.4 - 5.5 * u(1));
            HerdCopy {
                mesh: 0,
                rotation: upright(v(0.1 * (u(2) - 0.5), 1.0, 0.1 * (u(3) - 0.5)), 6.0 * u(4)),
                scale: 0.035 + 0.05 * u(5),
                position: v(x, floor(x, z) + 0.002, z),
            }
        })
        .collect();
    let stone = |set: u32| super::common::rock(&rng, set, 0.05, 4).and_then(|s| shared(s, true));
    let stones: Vec<HerdCopy> = (0..320u32)
        .map(|i| {
            let u = |n| rng.uniform_f64(i, 5, n);
            let (x, z) = (9.0 * (u(0) - 0.5), 2.0 - 9.0 * u(1));
            let r = 0.012 + 0.11 * u(2).powi(5);
            super::common::tumbled(&rng, i, 6, 3, r, v(x, floor(x, z) + 0.2 * r, z))
        })
        .collect();
    // Clear polar water; the light comes down through the ice and from the lamp of the diver.
    let sea = stretched(
        (v(-12.0, -0.5, -17.0), v(12.0, 2.75, 6.9)),
        [2, 2, 2],
        |_| 1.0,
        rgb::sampled(|l| {
            // Pure water (Pope & Fry 1997, rounded) and a little plankton.
            let nm = l.value() * 1e9;
            0.008
                + 0.30 * ((nm - 560.0).max(0.0) / 60.0).min(1.0)
                + 0.25 * ((nm - 660.0).max(0.0) / 60.0)
                + 0.02 * ((480.0 - nm).max(0.0) / 80.0)
        }),
        flat(0.035),
        phases::hg(0.9)?,
    )?;
    // Lamp of the diver, beside and behind the eye.
    let lamp = Surf::block(v(-1.75, 1.35, 4.2), v(-1.35, 1.75, 4.25), 0.001).with(
        echo_light::integrator::Material::lambertian(flat(0.8))
            .with_emission_spectrum(rgb::sampled(|l| 1.6e9 * rgb::d65(l) / 100.0)),
    )?;
    Ok(Parts {
        primitives: vec![
            ice.round(under_ice(0.12, 0.55, 5621)?)?,
            lamp,
            roof.round(under_ice(0.9, 0.10, 5624)?)?,
            bed.round(earth(
                &[[0.10, 0.085, 0.065], [0.22, 0.19, 0.15]],
                0.8,
                0.012,
                0.006,
                5627,
            )?)?,
            herd(vec![star], stars, stuff::plaster([0.55, 0.17, 0.08], 5628)?),
            herd(
                vec![stone(10)?, stone(11)?, stone(12)?],
                stones,
                stuff::stone("rock_basalt_fresh", 5629)?,
            ),
        ],
        volumes: vec![sea],
        ..Parts::default()
    })
}

/// Ice that has just grown in water: pale, and light passes through it.
fn under_ice(
    size: f64,
    through: f64,
    seed: u32,
) -> Result<echo_light::integrator::Material, String> {
    use echo_light::integrator::extended::grain::{Grain, Pattern};
    stuff::Kit {
        tones: vec![
            rgb::reflectance([0.42, 0.60, 0.68]),
            rgb::reflectance([0.72, 0.82, 0.86]),
        ],
        tone: stuff::grain(
            0.6,
            (0.0, 1.0),
            vec![stuff::fractal([size; 3], 6, 0.4, seed)],
        ),
        index: 1.05,
        alpha: Grain::even(0.4),
        relief: Some(stuff::grain(
            0.0,
            (-10.0, 10.0),
            vec![
                stuff::fractal([0.25 * size; 3], 5, 0.02 * size, seed + 1),
                stuff::term(Pattern::Grains, 0.06, 0.006, seed + 2),
            ],
        )),
        through,
        lying: false,
    }
    .made()
}

/// Depth of the river (m) where it is open and where ice covers it.
///
/// Terms: PH-10-032
fn stages(cx: &Cx) -> Result<(f64, f64, f64), String> {
    let si = |k: &str| cx.si(&format!("hydro.coastal.jam_{k}"));
    let (width, thick) = (si("width")?, cx.get("ice"));
    let rough = si("roughness")?;
    let slope = si("slope")?;
    let at = |ice: f64, rough: f64| {
        depth_for_discharge(
            cx.get("discharge"),
            Length::new(width),
            Length::new(ice),
            slope,
            rough,
        )
        .map(|d| d.value())
        .ok_or_else(|| "川の深さが求まらない".to_string())
    };
    // The model of the crate lets the water slip along the ice. Ice as rough as the bed adds its width to the
    // wet border, which is the same as a rougher bed.
    let mut held = at(thick, rough)?;
    for _ in 0..60 {
        let wet = width + 2.0 * held;
        held = at(thick, rough * ((wet + width) / wet).powf(2.0 / 3.0))?;
    }
    Ok((at(0.0, rough)?, held, width))
}

fn jam(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x1CE);
    let (open, held, width) = stages(cx)?;
    let thick = cx.get("ice");
    // `y = 0` is the bed of the river. It flows towards the eye; the jam begins at z = 4.
    let toe = 4.0;
    let half = 0.5 * width;
    let level = |z: f64| open + (held - open) * step(toe + 3.0, toe - 9.0, z);
    let bank = |x: f64, z: f64| {
        let bend = 6.0 * step(-40.0, -150.0, z) * ((z + 40.0) / 60.0).sin();
        let off =
            (x - bend).abs() - half + 1.3 * noise(seed, v(0.0, 0.0, z / 9.0 + x.signum() * 7.0), 3);
        let top = held + 1.1;
        let rise = if off < 0.0 {
            (0.55 * off).max(-1.0) * open
        } else {
            0.0
        };
        rise + top * step(-1.5, 5.0, off)
            + 9.0 * step(10.0, 90.0, off) * (0.7 + noise(seed + 1, v(x, 0.0, z) * (1.0 / 45.0), 4))
            + 0.25 * noise(seed + 2, v(x, 0.0, z) * 0.35, 4)
    };
    let ground = vista(RIVER, (0.25, 1800.0), (820, 560), bank);
    let mut parts = painted(
        &ground,
        |p, n| {
            usize::from(p.y < level(p.z) + 0.35 + 0.3 * noise(seed + 3, p * 0.7, 3) || n.y < 0.62)
        },
        vec![
            super::common::snowfield(6.0, 5631)?,
            earth(
                &[[0.05, 0.042, 0.034], [0.12, 0.10, 0.08]],
                1.5,
                0.06,
                0.03,
                5632,
            )?,
        ],
    )?;
    let trees: Vec<(V, f64)> = (0..900u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let z = 12.0 - 260.0 * u(0);
            let x = (if u(1) < 0.5 { -1.0 } else { 1.0 }) * (half + 7.0 + 90.0 * u(2));
            // Not in front of the eye.
            (z < -10.0 || x < 0.0).then(|| (v(x, bank(x, z) - 0.1, z), 6.0 + 11.0 * u(3)))
        })
        .collect();
    parts.extend(conifers(&rng, 60, &trees, |_| v(0.0, 0.0, 0.0))?);
    let t = cx.time;
    let river = vista(RIVER, (0.12, 1500.0), (620, 460), |x, z| {
        level(z)
            + 0.035
                * step(toe - 1.0, toe + 4.0, z)
                * noise(seed + 4, v(x * 0.9, 0.0, (z - 1.6 * t) * 0.9), 4)
    });
    parts.push(river.round(water(water_colour(1.0, 0.05), 0.5, 0.02, 0.05, 5633)?)?);
    // Plates of ice, broken along straight lines, edges worn.
    let kinds = (0..9u32)
        .map(|k| {
            let u = |n| rng.uniform_f64(k, 30, n);
            let sides = 4 + (u(0) * 4.0) as u32;
            let corner: Vec<(f64, f64)> = (0..sides)
                .map(|i| {
                    let a = 2.0 * PI * (f64::from(i) + 0.55 * (u(1 + i) - 0.5)) / f64::from(sides);
                    let r = 0.78 + 0.34 * u(20 + i);
                    (r * a.cos(), r * a.sin())
                })
                .collect();
            let at = |a: f64| {
                let q = a * f64::from(sides);
                let (i, f) = (q.floor() as usize % corner.len(), q.fract());
                let (p, n) = (corner[i], corner[(i + 1) % corner.len()]);
                (p.0 + (n.0 - p.0) * f, p.1 + (n.1 - p.1) * f)
            };
            let h = 0.5 * thick / 1.5;
            let rows = [
                (0.0, h),
                (0.5, h),
                (0.93, h),
                (0.985, 0.86 * h),
                (1.0, 0.5 * h),
                (1.0, -0.5 * h),
                (0.98, -0.9 * h),
                (0.9, -h),
                (0.0, -h),
            ];
            let mut s = Surf::grid(96, rows.len() - 1, true, |a, b| {
                let (r, y) = rows[(b * (rows.len() - 1) as f64).round() as usize];
                let (x, z) = at(a % 1.0);
                let n =
                    1.0 + 0.03 * noise(seed + 60 + u64::from(k), v(x * 5.0, y * 9.0, z * 5.0), 3);
                v(
                    r * x * n,
                    y + 0.02 * noise(seed + 80, v(x * r * 3.0, 0.0, z * r * 3.0), 3),
                    -r * z * n,
                )
            });
            // Its first ring lies on the top.
            let [a, b, c] = s.t[96 * 2 + 1].map(|i| s.v[i as usize]);
            if (b - a).cross(c - a).y < 0.0 {
                s.t.iter_mut().for_each(|t| t.swap(1, 2));
            }
            shared(s, false)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut floes = Vec::new();
    for i in 0..5200u32 {
        let u = |n| rng.uniform_f64(i, 1, n);
        // Thick at the toe, a cover of plates farther up, some that drift away below.
        let part = u(0);
        let (z, pile) = if part < 0.50 {
            (toe - 15.0 * u(1).powf(1.3), 1.0)
        } else if part < 0.985 {
            (toe - 15.0 - 170.0 * u(1).powf(1.4), 0.35)
        } else {
            (toe + 2.0 + 24.0 * u(1), 0.0)
        };
        let x = (half + 0.6 * pile) * (2.0 * u(2) - 1.0)
            + 6.0 * step(-40.0, -150.0, z) * ((z + 40.0) / 60.0).sin();
        let shape = (1.0 - ((x / half).abs()).powi(3) * 0.4).max(0.0);
        let crest = pile * step(toe, toe - 2.5, z) * step(toe - 22.0, toe - 7.0, z) * shape;
        let y = level(z) + 0.05 * thick + 1.5 * crest * u(3) - 0.15 * thick * u(4);
        let tilt = 0.10 + 1.0 * crest * u(5) + 0.15 * pile * u(6);
        let turn = 2.0 * PI * u(7);
        let up = v(tilt * turn.cos(), 1.0, tilt * turn.sin());
        floes.push(HerdCopy {
            mesh: (u(8) * 9.0) as u32 % 9,
            rotation: upright(up, 2.0 * PI * u(9)),
            scale: 1.5 * (0.35 + 0.85 * u(10).powf(1.6)),
            position: v(x, y, z + if pile == 0.0 { 1.6 * t } else { 0.0 }),
        });
    }
    parts.push(herd(
        kinds,
        floes,
        super::common::glacier_ice(0.22, 1.1, 5636)?,
    ));
    Ok(parts.into())
}

/// Snow left (m of water) of `first` after `days` with the mean temperature `warm` (°C).
///
/// Terms: PH-10-033
fn left(first: f64, warm: f64, factor: f64, days: f64) -> Result<f64, String> {
    let melt = degree_day_melt(
        Temperature::new(273.15 + warm),
        Temperature::new(273.15),
        DegreeDayFactor::new(factor),
    )
    .map_err(text)?
    .value();
    Ok((first - melt * days).max(0.0))
}

fn thaw(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x54A);
    let days = cx.get("days") + cx.time / 86_400.0;
    let gone = 1.0 - left(1.0, cx.get("warm"), cx.si("hydro.s10b.snow_ddf")?, days)?;
    let hill = |x: f64, z: f64| {
        1.4 * noise(seed, v(x, 0.0, z) * (1.0 / 14.0), 4)
            + 0.10 * noise(seed + 1, v(x, 0.0, z) * 0.9, 3)
            + 0.075 * (10.0 - z).clamp(0.0, 60.0)
            + 26.0
                * step(-30.0, -260.0, z)
                * (0.6 + 0.5 * noise(seed + 2, v(x, 0.0, z) * (1.0 / 90.0), 3))
            - 0.55 * (-((x + 2.2 - 0.9 * (z / 4.0).sin() - 0.05 * z) / 0.55).powi(2)).exp()
    };
    let trees: Vec<(V, f64)> = (0..360u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let z = -3.0 - 130.0 * u(0).powf(1.4);
            let x = (10.0 - 0.9 * z) * (2.0 * u(1) - 1.0);
            let near = noise(seed + 5, v(x, 0.0, z) * (1.0 / 22.0), 2) > -0.10 || z < -45.0;
            (near && (x + 2.2).abs() > 2.4).then(|| (v(x, hill(x, z) - 0.05, z), 5.0 + 9.0 * u(2)))
        })
        .collect();
    let stock = 1e-3 * cx.get("snow");
    // Snow as the winter laid it: drifts in hollows, little under trees and on knolls.
    let swe = |x: f64, z: f64| {
        let e = 1.8;
        let bowl =
            (hill(x + e, z) + hill(x - e, z) + hill(x, z + e) + hill(x, z - e)) / 4.0 - hill(x, z);
        let mut k = 1.0 + 1.9 * bowl + 0.55 * noise(seed + 7, v(x / 4.2, 0.0, z / 2.6), 4);
        for (p, h) in &trees {
            let d2 = ((p.x - x).powi(2) + (p.z - z).powi(2)) / (0.16 * h).powi(2);
            if d2 < 9.0 {
                k -= 0.75 * (-d2).exp();
            }
        }
        // The brook melts what lies over it.
        let brook = (x + 2.2 - 0.9 * (z / 4.0).sin() - 0.05 * z) / 0.62;
        stock * k.max(0.05) * (1.0 - (-brook.powi(4)).exp())
    };
    let depth = |x: f64, z: f64| {
        // Old wet snow holds 40 % water; its edges melt round.
        let d = (swe(x, z) - gone) / 0.40;
        if d > 0.0 {
            d.min(d.sqrt() * 0.22)
        } else {
            (0.5 * d).max(-0.05)
        }
    };
    let ground = vista(SLOPE, (0.05, 1500.0), (820, 560), hill);
    let snow = vista(SLOPE, (0.05, 1500.0), (820, 560), |x, z| {
        hill(x, z) + depth(x, z) + 0.006 * noise(seed + 8, v(x, 0.0, z) * 9.0, 3)
    });
    let mut parts = painted(
        &ground,
        |p, _| {
            let d = depth(p.x, p.z);
            usize::from(d > -0.03) + usize::from(p.z < -120.0) * 2
        },
        vec![
            earth(
                &[
                    [0.10, 0.078, 0.036],
                    [0.20, 0.165, 0.085],
                    [0.27, 0.23, 0.125],
                ],
                0.7,
                0.02,
                0.012,
                5641,
            )?,
            earth(
                &[[0.050, 0.038, 0.020], [0.10, 0.080, 0.042]],
                0.7,
                0.02,
                0.012,
                5642,
            )?,
            stuff::hillside(5643)?,
            stuff::hillside(5643)?,
        ],
    )?;
    parts.push(snow.round(stuff::snow(5644)?)?);
    parts.extend(conifers(&rng, 60, &trees, |_| v(0.0, 0.0, 0.0))?);
    // Flattened straw of last year.
    let straw = {
        let mut s = Surf::default();
        for i in 0..22u32 {
            let u = |k| rng.uniform_f64(i, 70, k);
            let (sin, cos) = (2.0 * PI * u(0)).sin_cos();
            let long = 0.10 + 0.16 * u(1);
            let foot = v(0.05 * (u(2) - 0.5), 0.0, 0.05 * (u(3) - 0.5));
            let low = 0.10 + 0.5 * u(4);
            let path: Vec<V> = (0..=5)
                .map(|j| {
                    let t = f64::from(j) / 5.0;
                    foot + v(
                        cos * long * t,
                        long * low * (t - 0.75 * t * t),
                        sin * long * t,
                    )
                })
                .collect();
            s.add(Surf::grid(1, 5, false, |a, b| {
                path[(b * 5.0).round() as usize] + v(-sin, 0.0, cos) * (0.0017 * (2.0 * a - 1.0))
            }));
        }
        shared(s, false)?
    };
    let tufts: Vec<HerdCopy> = (0..42_000u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 71, k);
            let z = 14.5 - 34.0 * u(0).powf(1.7);
            let x = (1.6 + 0.72 * (16.0 - z)) * (2.0 * u(1) - 1.0);
            (depth(x, z) < 0.012).then(|| HerdCopy {
                mesh: 0,
                rotation: upright(
                    v(0.2 * (u(2) - 0.5), 1.0, 0.2 * (u(3) - 0.5)),
                    2.0 * PI * u(4),
                ),
                scale: 0.8 + 0.7 * u(5),
                position: v(x, hill(x, z), z),
            })
        })
        .collect();
    if !tufts.is_empty() {
        parts.push(herd(
            vec![straw],
            tufts,
            stuff::leaf(
                &[[0.17, 0.12, 0.05], [0.34, 0.27, 0.13], [0.42, 0.36, 0.20]],
                5645,
            )?,
        ));
    }
    // The melt gathers in the little channel.
    if gone > 0.0 {
        let brook = Surf::grid(24, 500, false, |a, b| {
            let z = 15.5 - 45.0 * b;
            let x = -2.2 + 0.9 * (z / 4.0).sin() + 0.05 * z;
            let e = 0.62 * (2.0 * a - 1.0);
            v(
                x + e,
                hill(x, z)
                    + 0.07
                    + 0.006 * noise(seed + 9, v((x + e) * 9.0, 0.0, (z - cx.time) * 6.0), 3),
                z,
            )
        });
        parts.push(facing(brook, v(0.0, 1.0, 0.0)).round(water(
            rgb::reflectance([0.035, 0.030, 0.020]),
            0.07,
            0.004,
            0.03,
            5646,
        )?)?);
    }
    Ok(parts.into())
}

/// Absorption (1/m) of sea water with bromothymol blue at the acidity `ph`: yellow below 7.1, blue above. Two
/// bands, at 433 and 616 nm, with the strengths of a drop of the dye (shapes rounded, unverified).
///
/// Terms: PH-10-026
fn indicator(ph: f64, nm: f64) -> f64 {
    let base = 1.0 / (1.0 + 10f64.powf(7.1 - ph));
    let band = |at: f64, w: f64| (-((nm - at) / w).powi(2)).exp();
    let strong = 38.0;
    strong
        * ((1.0 - base) * 0.52 * band(433.0, 48.0)
            + base * (band(616.0, 52.0) + 0.25 * band(400.0, 38.0)))
}

/// pH of sea water after `added` mol/m³ of carbon dioxide has dissolved in it.
fn soured(cx: &Cx, added: f64) -> Result<f64, String> {
    let dic = cx.si("hydro.coastal.ocean_dic")?;
    let ta = cx.si("hydro.coastal.ocean_ta")?;
    // Constants of the laboratory of `echo-hydro`.
    carbonate_equilibrium(dic + added, ta, 1.0e-3, 8.0e-7, 6.0e-8)
        .map(|s| s.ph)
        .ok_or_else(|| "平衡が求まらない".to_string())
}

fn sour(cx: &Cx) -> Result<Parts, String> {
    let mut parts = Vec::new();
    let full = cx.get("breath");
    let (inner, level) = (0.030, 0.075);
    let mut bubbles = Vec::new();
    let rng = Rng::new(5, 0xB7B);
    for k in 0..4 {
        let x = 0.082 * (f64::from(k) - 1.5);
        let ph = soured(cx, full * [0.0, 0.25, 0.5, 1.0][k as usize])?;
        let jar = Jar {
            inner,
            wall: 0.0018,
            base: 0.0035,
            tall: 0.098,
            level,
            n: 1.34,
        };
        parts.extend(jar.standing(v(x, 0.0, 0.0), move |l| indicator(ph, l.value() * 1e9))?);
        if k == 3 {
            // A straw, and the breath that rises from its end.
            let (a, b) = (v(x - 0.012, 0.010, 0.004), v(x + 0.043, 0.185, -0.012));
            parts.push(Surf::tube(&[a, b], 40, |_| 0.0030).round(stuff::glaze(
                [0.72, 0.10, 0.08],
                0.15,
                5651,
            )?)?);
            for i in 0..90u32 {
                let u = |n| rng.uniform_f64(i, 0, n);
                let up = (u(0) + 0.9 * cx.time / 0.3).fract();
                let y = 0.012 + (level - 0.016) * up;
                let w = 0.003 + 0.012 * up;
                let r = 0.0008 + 0.0016 * u(3);
                bubbles.push(HerdCopy {
                    mesh: 0,
                    rotation: upright(v(0.0, 1.0, 0.0), 0.0),
                    scale: r,
                    position: v(
                        x - 0.012 + w * (2.0 * u(1) - 1.0) + 0.006 * up,
                        y,
                        0.0085 + w * (2.0 * u(2) - 1.0),
                    ),
                });
            }
        }
    }
    parts.push(herd(
        vec![shared(super::kit::ball(v(0.0, 0.0, 0.0), 1.0, 12), true)?],
        bubbles,
        super::kit::face(1.000_27, Some(1.34), |_| 0.0)?,
    ));
    // Rack.
    parts.push(slab([-0.19, -0.0, -0.05], [0.19, 0.0001, 0.05], 0.000_02).with(metal("Al", 0.3)?)?);
    parts.push(light_pad(v(-0.22, 0.0, -0.13), v(0.22, 0.17, -0.123))?);
    Ok(parts.into())
}

const SEED: crate::Input = input("seed", "配置の種", "1", 1.0, 0.0, 999.0);

pub(super) const SURGE: Phenomenon = Phenomenon {
    id: "storm_surge_street",
    label: "高潮で水につかった通り",
    group: Group::Water,
    terms: &["PH-10-010"],
    about: "台風の低い気圧が海面を吸い上げ、岸へ吹く風が水を吹き寄せて、海が岸壁を越えて通りに入る。高さは気圧の差と、風が押す力と海の深さの釣り合いから求める。街は作ったもので、実在の場所ではない。波の高さと泡は代表値、向きと配置は乱数。流れは解かない",
    inputs: &[
        input("pressure", "気圧", "hPa", 945.0, 880.0, 1013.0),
        input("wind", "風", "m/s", 32.0, 0.0, 70.0),
        input("quay", "通りの高さ（潮の高さから）", "m", 1.2, 0.0, 6.0),
        SEED,
    ],
    duration: Some(6.0),
    view: View::new(STREET.0, STREET.1, 50.0, Light::Overcast),
    build: flooded,
};

pub(super) const EGG: Phenomenon = Phenomenon {
    id: "egg_between_waters",
    label: "塩水と真水の境目に浮く卵",
    group: Group::Water,
    terms: &["PH-10-011"],
    about: "青く染めた濃い塩水の上に、真水を静かに注いだ。重い塩水は下にとどまり、卵は真水には沈み塩水には浮くので、境目で止まる。境目の厚さは塩がしみて広がる式、卵の高さは押しのけた水の重さとの釣り合いから求める。塩水で光が少し曲がることは入れない",
    inputs: &[
        input("salt", "塩水の濃さ", "%", 15.0, 1.0, 25.0),
        input("egg", "卵の密度", "kg/m³", 1075.0, 1000.0, 1100.0),
        input("hours", "注いでからの時間", "時間", 2.0, 0.01, 200.0),
    ],
    duration: None,
    view: View::new([0.03, 0.15, 0.46], [0.0, 0.105, 0.0], 29.0, Light::Studio),
    build: egg,
};

pub(super) const BRINICLE: Phenomenon = Phenomenon {
    id: "brinicle",
    label: "海氷の下に伸びる氷の管",
    group: Group::Water,
    terms: &["PH-10-027"],
    about: "海が凍ると塩の濃い、とても冷たい水が氷から追い出されて沈む。まわりの海水がふれて凍り、氷の管（ブライニクル）が下へ伸びる。氷の量は冷たい塩水が持つ冷たさ、海の凍る温度は塩分から求める。明かりは厚い氷ごしの空と、潜る人のランプ。伸びる速さ、流れる量、塩水の温度は代表値、管の曲がりと凸凹、海底の生き物の配置は乱数",
    inputs: &[
        input("flow", "塩水の流れ", "g/s", 0.7, 0.05, 5.0),
        input("cold", "塩水がまわりより冷たい分", "K", 9.0, 1.0, 20.0),
        input("speed", "伸びる速さ", "cm/分", 0.7, 0.1, 5.0),
        input("hours", "時間", "時間", 5.0, 0.2, 12.0),
        SEED,
    ],
    duration: Some(3600.0),
    view: View::new([0.0, 1.15, 3.5], [0.05, 1.45, 0.0], 46.0, Light::Overcast),
    build: brinicle,
};

pub(super) const JAM: Phenomenon = Phenomenon {
    id: "ice_jam",
    label: "氷の詰まった川",
    group: Group::Water,
    terms: &["PH-10-032"],
    about: "春に割れた川の氷が流れて詰まり、折り重なって川をせき止める。氷の下では水が底と氷の両方にこすれるので、同じ量の水を流すのに深さが要り、上流の水かさが増す。深さは流れの式（マニングの式）で、開いた所と氷のある所のそれぞれを求める。氷の板の形と積もり方、山の高さは代表値と乱数で、氷の動きは解かない",
    inputs: &[
        input("discharge", "川の流量", "m³/s", 90.0, 5.0, 300.0),
        input("ice", "氷の厚さ", "m", 0.5, 0.1, 1.2),
        SEED,
    ],
    duration: Some(8.0),
    view: View::new(RIVER.0, RIVER.1, 48.0, Light::Sky(26.0, 50.0)),
    build: jam,
};

pub(super) const THAW: Phenomenon = Phenomenon {
    id: "last_snow",
    label: "まだらに残る春の雪",
    group: Group::Earth,
    terms: &["PH-10-033"],
    about: "林の斜面で雪が解けていく。暖かい日が続いた分だけ同じ厚さの雪が消えるので、冬に吹きだまった所だけがまだらに残り、解けた水がくぼみを流れる。解ける量は気温と日数の式（1 度・1 日あたりの代表値）。冬の雪の積もり方は、地面のくぼみと木の下で違うとした代表値で、小川の上の雪は流れる水で消えたとし、地形と木の配置は乱数",
    inputs: &[
        input("days", "暖かい日の数", "日", 9.0, 0.0, 60.0),
        input("warm", "日の平均気温", "℃", 4.5, 0.0, 15.0),
        input("snow", "冬の雪（水にして）", "mm", 165.0, 10.0, 600.0),
        SEED,
    ],
    duration: Some(259_200.0),
    view: View::new(SLOPE.0, SLOPE.1, 48.0, Light::Sky(33.0, 140.0)),
    build: thaw,
};

pub(super) const SOUR: Phenomenon = Phenomenon {
    id: "sour_sea_water",
    label: "息で酸っぱくなる海水",
    group: Group::Water,
    terms: &["PH-10-026"],
    about: "海水に、酸性で黄色、アルカリ性で青くなる薬（BTB）を入れ、ストローで息を吹き込む。左から右へ、溶けた二酸化炭素が増えるほど海水のアルカリ性が弱まり、青から緑、黄色へ変わる。大気の二酸化炭素が増えたとき海で起こることと同じ。酸性の度合いは海水の炭酸の釣り合いから求める。薬の色の形と濃さは代表値、泡の位置は乱数",
    inputs: &[input(
        "breath",
        "右端に溶けた二酸化炭素",
        "mol/m³",
        1.6,
        0.0,
        10.0,
    )],
    duration: Some(0.3),
    view: View::new([0.02, 0.13, 0.50], [0.0, 0.063, 0.0], 32.0, Light::Studio),
    build: sour,
};

#[cfg(test)]
mod tests {
    use echo_core::units::Quantity;
    use echo_hydro::circulation::stratification::buoyancy_frequency_squared;

    use super::*;

    fn cx(e: &'static Phenomenon, given: &[(&str, f64)]) -> Cx<'static> {
        let given: Vec<(String, f64)> = given.iter().map(|g| (g.0.to_string(), g.1)).collect();
        Cx::new(crate::library::params(), e.inputs, &given, 0.0).unwrap()
    }

    /// One centimetre for each hectopascal, and nothing without a storm.
    #[test]
    fn the_sea_rises_with_the_storm() {
        assert!(
            surge(&cx(&SURGE, &[("pressure", 1013.0), ("wind", 0.0)]))
                .unwrap()
                .abs()
                < 0.01
        );
        let h = surge(&cx(&SURGE, &[("pressure", 963.0), ("wind", 0.0)])).unwrap();
        assert!((h / 0.50 - 1.0).abs() < 0.02, "{h}");
        let h = surge(&cx(&SURGE, &[])).unwrap();
        assert!((1.4..4.0).contains(&h), "{h}");
    }

    /// The densities far from the border, the middle on it, and a stable layer: N² > 0.
    #[test]
    fn fresh_water_floats_on_salt() {
        let f = |y| layered(998.0, 1100.0, 0.01, y);
        assert!((f(0.1) - 998.0).abs() < 1e-6 && (f(-0.1) - 1100.0).abs() < 1e-6);
        assert!((f(0.0) - 1049.0).abs() < 1e-3);
        // erf(1) = 0.842701.
        assert!((f(0.01) - (1049.0 - 51.0 * 0.842_701)).abs() < 1e-3);
        let slope = (f(1e-4) - f(-1e-4)) / 2e-4;
        let n2 = buoyancy_frequency_squared(
            Acceleration::new(9.80665),
            Density::new(1049.0),
            Quantity::new(slope),
        )
        .value();
        assert!(
            (n2 / (9.80665 / 1049.0 * 102.0 / (0.01 * PI.sqrt())) - 1.0).abs() < 1e-2,
            "{n2}"
        );
    }

    /// The heat the brine takes up is the heat the ice gives off.
    #[test]
    fn brine_freezes_the_sea() {
        // 1 kg colder by 83.7 K would freeze 1 kg.
        let m = 917.0 * frozen(1.0, 3.34e5 / 3990.0, 1.0);
        assert!((m - 1.0).abs() < 1e-12);
        let t = freezing_point(Salinity::new(35.0)).unwrap().value();
        assert!((t - 271.23).abs() < 0.03, "{t}");
    }

    /// A cover of ice adds its own rough border to that of the bed, and the ice itself lies in the water.
    #[test]
    fn ice_raises_the_river() {
        let (open, held, width) = stages(&cx(&JAM, &[("ice", 0.1)])).unwrap();
        // Manning with the borders of the bed alone and of the bed and the ice, solved here.
        let depth = |sides: f64| {
            let (mut lo, mut hi) = (0.01, 50.0);
            for _ in 0..100 {
                let d: f64 = 0.5 * (lo + hi);
                let a = width * d;
                let q =
                    a * (a / (sides * width + 2.0 * d)).powf(2.0 / 3.0) * 0.001f64.sqrt() / 0.035;
                if q < 90.0 { lo = d } else { hi = d }
            }
            lo
        };
        assert!(
            (open / depth(1.0) - 1.0).abs() < 0.02,
            "{open} {}",
            depth(1.0)
        );
        let want = depth(2.0);
        assert!((held - 0.1 - want).abs() < 0.12, "{held} {want}");
    }

    /// 4 mm for each degree and day.
    #[test]
    fn warm_days_take_the_snow() {
        assert!((left(0.2, 5.0, 4.0, 5.0).unwrap() - 0.1).abs() < 1e-9);
        assert_eq!(left(0.05, 5.0, 4.0, 5.0).unwrap(), 0.0);
        assert_eq!(left(0.05, 0.0, 4.0, 5.0).unwrap(), 0.05);
    }

    /// Sea water has the pH 8.1; as much carbon as alkali gives a neutral one, and the dye turns.
    #[test]
    fn breath_turns_the_sea_sour() {
        let c = cx(&SOUR, &[]);
        // Surface water of the oceans: 7.9 to 8.3; and the alkali adds up.
        let ph = soured(&c, 0.0).unwrap();
        assert!((7.9..8.3).contains(&ph), "{ph}");
        let h = 1e3 * 10f64.powf(-ph);
        let (a, b) = (1.0e-3 * h, 1.0e-3 * 8.0e-7);
        let ta = 2.10 * (a + 2.0 * b) / (h * h + a + b) + 6.0e-8 / h - h;
        assert!((ta / 2.35 - 1.0).abs() < 1e-6, "{ta}");
        // CO₂ = HCO₃⁻ at pK₁ = 6: carbon twice the alkali.
        assert!((soured(&c, 2.35 * 2.0 - 2.10).unwrap() - 6.0).abs() < 0.02);
        assert!(indicator(8.1, 616.0) > 5.0 * indicator(6.2, 616.0));
        assert!(indicator(6.2, 433.0) > 1.5 * indicator(8.1, 433.0));
    }
}
