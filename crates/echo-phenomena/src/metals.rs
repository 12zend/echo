//! Metals under heat and load, powders, and surfaces in contact.

#[cfg(test)]
mod checks;
mod contact;
mod cracks;
mod heat;
mod kit;
mod micro;
mod powder;

use std::f64::consts::PI;

use echo_atmos::air::{Obstacle, Place, Source};
use echo_continuum::metallurgy::quench;
use echo_core::rng::Rng;
use echo_core::units::{Length, Temperature};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::extended::grain::{Grain, Pattern};
use echo_light::integrator::{Material, Primitive};

use crate::air::Setup;
use crate::gallery::{Light, Setting, View};
use crate::places::herd;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{Kit, fractal, grain, term};
use crate::surfaces::{glow, matte, with_medium};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb, stuff};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Gives the heat and vapour of an entry to the air of the scene, or runs a box of its own.
fn blow(
    cx: &Cx,
    setup: &Setup,
    sources: &[Source],
    obstacles: &[Obstacle],
    mut parts: Parts,
) -> Result<Parts, String> {
    if cx.air.is_some() {
        parts.sources.extend(sources);
        parts.obstacles.extend(obstacles);
        return Ok(parts);
    }
    let mut air = setup.start(cx.params, sources, obstacles)?;
    air.run(setup.time, 20_000).map_err(|e| e.to_string())?;
    let seen = setup.show(&air)?;
    parts.volumes.extend(seen.volumes);
    parts.benders.extend(seen.benders);
    Ok(parts)
}

// ---------------------------------------------------------------------------------------------
// Quenching
// ---------------------------------------------------------------------------------------------

/// Steel: ρ c_p, J m⁻³ K⁻¹, and conductivity, W m⁻¹ K⁻¹ (Incropera & DeWitt, 6th ed., plain carbon
/// steel near 800 K; unverified).
const STEEL_RHO_C: f64 = 7850.0 * 600.0;
const STEEL_K: f64 = 35.0;
/// Surface temperature above which water does not touch the steel but floats on its own steam, K
/// (about 600 °C for cold water on oxidised steel; unverified).
const LEIDENFROST: f64 = 873.15;
/// Latent heat of water at 100 °C, J/kg.
const LATENT: f64 = 2.257e6;

/// Temperatures (K) along a round bar of the radius `r` and length `long`, dipped from its foot to the
/// depth `dip` at the time zero, after `seconds`. `start` is its temperature at the height above the
/// foot. Below the water it cools with the coefficient `h_water`, or with `h_film` while it is hot
/// enough to keep a skin of steam; above the water by radiation and free convection. Heat runs along
/// the bar.
pub(crate) fn dipped_bar(
    cx: &Cx,
    (r, long, dip): (f64, f64, f64),
    start: impl Fn(f64) -> f64,
    (bath, air): (f64, f64),
    (h_water, h_film): (f64, f64),
    seconds: f64,
) -> Result<Vec<f64>, String> {
    let sigma = cx.si("const.sigma_SB")?;
    // Oxidised steel radiates with ε ≈ 0.8 (unverified).
    let emissivity = 0.8;
    let n = 120usize;
    let dx = long / n as f64;
    let mut t: Vec<f64> = (0..=n).map(|i| start(i as f64 * dx)).collect();
    // A long cylinder loses heat through its side: V/A = r/2.
    let tau =
        |h: f64| quench::thermal_time_constant(STEEL_RHO_C, h, Length::new(0.5 * r)).map_err(text);
    let (wet, film) = (tau(h_water)?, tau(h_film)?);
    let dt = 0.02_f64.min(0.4 * dx * dx * STEEL_RHO_C / STEEL_K);
    let steps = (seconds / dt).ceil() as usize;
    let dt = if steps > 0 {
        seconds / steps as f64
    } else {
        0.0
    };
    for _ in 0..steps {
        let old = t.clone();
        for i in 0..=n {
            let y = i as f64 * dx;
            let (a, b) = (old[i.saturating_sub(1)], old[(i + 1).min(n)]);
            let along = STEEL_K * (a + b - 2.0 * old[i]) / (dx * dx) / STEEL_RHO_C;
            let lost = if y <= dip {
                let tau = if old[i] > LEIDENFROST { film } else { wet };
                quench::lumped_cooling_rate(Temperature::new(old[i]), Temperature::new(bath), tau)
                    .map_err(text)?
            } else {
                // Free convection of a hot vertical cylinder, h ≈ 1.3 ΔT^(1/3) (unverified).
                let q = emissivity * sigma * (old[i].powi(4) - air.powi(4))
                    + 1.3 * (old[i] - air).abs().cbrt() * (old[i] - air);
                -q * 2.0 / (r * STEEL_RHO_C)
            };
            t[i] = old[i] + dt * (along + lost);
        }
    }
    Ok(t)
}

/// Radius of the pail at its rim and its height, m.
const PAIL: f64 = 0.15;
const DEEP: f64 = 0.30;

/// Radius of the inside of the undented pail at the height `y`.
fn inner(y: f64) -> f64 {
    PAIL * (0.72 + 0.28 * y / DEEP)
}

/// Inward shift of the wall of a pail that has been knocked about, at the angle `a` and the height `y`.
fn dent(seed: u64, a: f64, y: f64) -> f64 {
    let (s, c) = a.sin_cos();
    let rng = Rng::new(seed, 0x0436);
    // The rolled rim and the foot are stiff.
    let soft = (PI * (y / DEEP).clamp(0.0, 1.0)).sin().powf(0.6);
    let mut d = 3.0e-3 * noise(seed, v(1.6 * c, 9.0 * y, 1.6 * s), 3) * (0.35 + soft);
    for k in 0..9u32 {
        let u = |i| rng.uniform_f64(k, 0, i);
        let (a0, y0) = (2.0 * PI * u(0), DEEP * (0.15 + 0.7 * u(1)));
        let da = (a - a0 + PI).rem_euclid(2.0 * PI) - PI;
        let r2 = (da * PAIL).powi(2) + (1.0 + u(3)) * (y - y0).powi(2);
        let wide = 0.014 + 0.022 * u(2);
        d += soft * (0.003 + 0.006 * u(4)) * (-r2 / (2.0 * wide * wide)).exp();
    }
    d
}

/// Moves the points of something round the axis of a pail with its dented wall.
fn dented(seed: u64, s: &mut Surf) {
    s.map(|p| {
        let r = p.x.hypot(p.z);
        let share = (r / inner(p.y)).min(1.0);
        let k = 1.0 - share * dent(seed, p.z.atan2(p.x), p.y) / r.max(1e-6);
        v(p.x * k, p.y, p.z * k)
    });
}

/// Dented pail with a rolled rim, a foot ring and a bail that hangs down towards `turn` (rad).
fn pail(seed: u64, turn: f64) -> Surf {
    let w = 0.0009;
    let mut profile = vec![(0.0, 0.018), (inner(0.018), 0.018)];
    let steps = 60;
    for k in 1..=steps {
        let y = 0.018 + (DEEP - 0.018) * f64::from(k) / f64::from(steps);
        profile.push((inner(y), y));
    }
    // Rolled rim: a wire of 7 mm in the turned edge.
    let (ry, rr) = (DEEP - 0.001, 0.0038);
    for k in 0..=14 {
        let a = PI - 1.45 * PI * f64::from(k) / 14.0;
        profile.push((inner(DEEP) + 0.6 * rr + rr * a.cos(), ry + rr * a.sin()));
    }
    for k in (0..=steps).rev() {
        let y = 0.045 + (DEEP - 0.012 - 0.045) * f64::from(k) / f64::from(steps);
        profile.push((inner(y) + w, y));
    }
    // Foot ring over the lower edge.
    for (d, y) in [
        (0.0022, 0.045),
        (0.0026, 0.043),
        (0.0026, 0.004),
        (0.0040, 0.001),
        (0.0026, 0.0),
        (0.0014, 0.002),
    ] {
        profile.push((inner(y) + w + d, y));
    }
    profile.reverse();
    let mut s = Surf::lathe(&profile, 240);
    dented(seed, &mut s);
    // Ears with the bail in them.
    let (st, ct) = turn.sin_cos();
    let place = |p: V| v(ct * p.x + st * p.z, p.y, -st * p.x + ct * p.z);
    let far = PAIL + 0.013;
    for side in [-1.0, 1.0] {
        let ring: Vec<V> = (0..=20)
            .map(|k| {
                let a = 2.0 * PI * f64::from(k) / 20.0;
                place(v(
                    side * (PAIL + 0.004 + 0.007),
                    DEEP - 0.004 + 0.011 * a.sin(),
                    0.011 * a.cos(),
                ))
            })
            .collect();
        s.add(Surf::tube(&ring, 10, |_| 0.0026));
    }
    let drop = 0.17_f64;
    let bail: Vec<V> = (0..=80)
        .map(|k| {
            let a = PI * f64::from(k) / 80.0;
            // The wire has been bent by many loads.
            let out = far + 0.004 * (3.0 * a).sin() + 0.002 * (7.0 * a).cos();
            place(v(
                out * a.cos(),
                DEEP - 0.004 - out * a.sin() * drop.sin(),
                out * a.sin() * drop.cos(),
            ))
        })
        .collect();
    s.add(Surf::tube(&bail, 12, |_| 0.0028));
    s
}

/// Galvanised steel after years in a smithy: the zinc has turned to a dull grey carbonate, with soot,
/// water marks and rust where it is worn off (colours unverified).
fn old_zinc(seed: u32) -> Result<Material, String> {
    Kit {
        tones: [
            [0.05, 0.03, 0.019],
            [0.075, 0.068, 0.062],
            [0.15, 0.148, 0.144],
            [0.26, 0.262, 0.26],
        ]
        .iter()
        .map(|&c| rgb::reflectance(c))
        .collect(),
        tone: grain(
            0.55,
            (0.0, 1.0),
            vec![
                fractal([0.06, 0.16, 0.06], 6, 0.42, seed),
                fractal([0.006, 0.09, 0.006], 3, 0.16, seed + 1),
                term(Pattern::GrainTone, 0.009, 0.10, seed + 2),
                term(Pattern::GrainTone, 0.0012, 0.08, seed + 3),
            ],
        ),
        index: 1.6,
        alpha: grain(
            0.36,
            (0.2, 0.7),
            vec![fractal([0.05; 3], 5, 0.16, seed + 4)],
        ),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![
                fractal([0.02; 3], 4, 2.0e-4, seed + 5),
                fractal([0.0012; 3], 2, 1.5e-5, seed + 6),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Something dark and used: iron with old scale, a sooty floor. `tones` from the darkest.
pub(crate) fn grimy(
    tones: &[[f64; 3]],
    size: f64,
    alpha: f64,
    relief: f64,
    seed: u32,
) -> Result<Material, String> {
    Kit {
        tones: tones.iter().map(|&c| rgb::reflectance(c)).collect(),
        tone: grain(
            0.42,
            (0.0, 1.0),
            vec![
                fractal([size; 3], 7, 0.5, seed),
                term(Pattern::GrainTone, 0.02 * size, 0.16, seed + 1),
            ],
        ),
        index: 1.5,
        alpha: grain(
            alpha,
            (0.6 * alpha, 0.85),
            vec![fractal([0.5 * size; 3], 5, 0.4 * alpha, seed + 2)],
        ),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.2 * size; 3], 6, relief, seed + 3)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Old bricks behind a forge, black with soot in broad clouds, the mortar washed out.
pub(crate) fn sooty_bricks(seed: u32) -> Result<Material, String> {
    let joints = Pattern::Joints {
        ratio: 0.31,
        joint: 0.045,
    };
    Kit {
        tones: [
            [0.022, 0.019, 0.018],
            [0.07, 0.045, 0.036],
            [0.15, 0.08, 0.058],
            [0.21, 0.15, 0.115],
        ]
        .iter()
        .map(|&c| rgb::reflectance(c))
        .collect(),
        tone: grain(
            0.36,
            (0.0, 1.0),
            vec![
                fractal([0.7; 3], 7, 0.5, seed),
                term(Pattern::BlockTone { ratio: 0.31 }, 0.22, 0.3, seed + 1),
                term(joints, 0.22, 0.16, seed + 1),
                term(Pattern::GrainTone, 0.004, 0.12, seed + 2),
            ],
        ),
        index: 1.5,
        alpha: Grain::even(0.75),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![
                term(joints, 0.22, -5.0e-3, seed + 1),
                fractal([0.03; 3], 5, 1.5e-3, seed + 3),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Points of a smooth curve through `path` (Catmull-Rom).
fn smooth(path: &[V], per: usize) -> Vec<V> {
    let at = |i: isize| path[i.clamp(0, path.len() as isize - 1) as usize];
    let mut out = Vec::new();
    for i in 0..path.len() as isize - 1 {
        let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
        for k in 0..per {
            let t = k as f64 / per as f64;
            out.push(
                (b * 2.0
                    + (c - a) * t
                    + (a * 2.0 - b * 5.0 + c * 4.0 - d) * (t * t)
                    + (b * 3.0 - a - c * 3.0 + d) * (t * t * t))
                    * 0.5,
            );
        }
    }
    out.push(at(path.len() as isize - 1));
    out
}

/// Turn by `angle` about `y`, then a shift.
fn put(mut s: Surf, angle: f64, to: V) -> Surf {
    let (sin, cos) = angle.sin_cos();
    s.map(|p| v(cos * p.x + sin * p.z, p.y, -sin * p.x + cos * p.z) + to);
    s
}

/// What stands around a quenching pail: floor, walls, a pail of blanks, bars, a stump with an anvil and
/// the light of the door. Shapes and places are made up.
fn smithy(rng: &Rng) -> Result<Vec<Primitive>, String> {
    let floor = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let near = (-(x * x + z * z) / 0.08).exp();
        (0.008 * noise(81, p * 2.2, 3) + 0.0022 * noise(82, p * 21.0, 3)) * (1.0 - near) - 0.003
    };
    let whole = Surf::heights((2.6, 2.6), (420, 420), floor);
    // Water that was spilt round the pail.
    let is_wet = |p: V| {
        let r = (p.x * p.x + p.z * p.z).sqrt();
        0.55 * noise(83, p * 5.0, 4) + 0.5 - 1.5 * (r - 0.12) > 0.0 && r < 0.6
    };
    let mut dry = Surf {
        v: whole.v.clone(),
        t: Vec::new(),
    };
    let mut wet = dry.clone();
    for t in whole.t {
        let to = if is_wet(whole.v[t[0] as usize]) {
            &mut wet
        } else {
            &mut dry
        };
        to.t.push(t);
    }
    let earth = [
        [0.012, 0.011, 0.010],
        [0.034, 0.030, 0.026],
        [0.085, 0.076, 0.065],
    ];
    let mut out = vec![
        dry.round(grimy(&earth, 0.35, 0.7, 5e-3, 811)?)?,
        wet.round(grimy(
            &earth.map(|c| c.map(|x| 0.45 * x)),
            0.5,
            0.16,
            5e-4,
            812,
        )?)?,
    ];
    let mut wall = Surf::cuboid(v(-2.6, -0.1, -1.6), v(2.6, 2.4, -1.45));
    wall.add(Surf::cuboid(v(1.7, -0.1, -1.6), v(1.85, 2.4, 2.6)));
    out.push(wall.with(sooty_bricks(813)?)?);
    let roof = Surf::cuboid(v(-2.6, 2.4, -1.6), v(2.6, 2.5, 2.6));
    out.push(roof.with(matte([0.05, 0.045, 0.04]))?);
    // Iron of all kinds.
    let mut iron = Surf::default();
    let away = v(-0.36, 0.0, -0.34);
    for k in 0..19u32 {
        let u = |i| rng.uniform_f64(k, 1, i);
        let (a, r) = (2.0 * PI * u(0), 0.10 * u(1).sqrt());
        let foot = v(r * a.cos(), 0.02, r * a.sin()) * 0.7;
        let lean = v(1.4 * r * a.cos(), 0.34 + 0.12 * u(2), 1.4 * r * a.sin());
        let head = foot + lean.normalized() * (0.33 + 0.13 * u(3));
        let mut bar = Surf::block(
            v(-0.004 - 0.008 * u(4), -0.5, -0.0025),
            v(0.004 + 0.008 * u(4), 0.5, 0.0025),
            0.001,
        );
        let (y, long) = ((head - foot).normalized(), (head - foot).norm());
        let m = crate::places::upright(y, 6.0 * u(5));
        bar.map(|p| m.mul_vec(v(p.x, p.y * long, p.z)) + (head + foot) * 0.5 + away);
        iron.add(bar);
    }
    for k in 0..34u32 {
        let u = |i| rng.uniform_f64(k, 2, i);
        let half = v(
            0.12 + 0.2 * u(0),
            0.003 + 0.004 * u(1),
            0.008 + 0.012 * u(2),
        );
        let bar = Surf::block(half * -1.0, half, 0.0015);
        let at = v(
            0.30 + 0.25 * (u(3) - 0.5),
            0.004 + 0.075 * u(5) * (1.0 - (2.0 * u(4) - 1.0).abs()) + 0.005,
            -0.42 + 0.30 * (u(4) - 0.5),
        );
        iron.add(put(bar, 0.25 + 0.5 * (u(6) - 0.5), at));
    }
    // Anvil: foot, waist, face and horn.
    let mut anvil = Surf::block(v(-0.13, 0.0, -0.10), v(0.13, 0.05, 0.10), 0.012);
    anvil.add(Surf::block(
        v(-0.08, 0.04, -0.045),
        v(0.08, 0.15, 0.045),
        0.01,
    ));
    anvil.add(Surf::block(
        v(-0.19, 0.14, -0.055),
        v(0.14, 0.225, 0.055),
        0.005,
    ));
    anvil.add(Surf::tube(
        &smooth(
            &[v(0.13, 0.185, 0.0), v(0.21, 0.188, 0.0), v(0.33, 0.21, 0.0)],
            8,
        ),
        24,
        |i| 0.042 * (1.0 - i as f64 / 16.5).max(0.04).powf(0.6),
    ));
    let stump_at = v(0.62, 0.0, -0.92);
    iron.add(put(anvil, 0.5, stump_at + v(0.0, 0.46, 0.0)));
    // Hammer on the floor.
    let head = Surf::block(v(-0.018, 0.0, -0.05), v(0.018, 0.036, 0.05), 0.006);
    let hammer = (0.9, v(-0.33, 0.0, 0.17));
    iron.add(put(head, hammer.0, hammer.1));
    out.push(iron.with(grimy(
        &[
            [0.025, 0.02, 0.018],
            [0.07, 0.055, 0.046],
            [0.14, 0.12, 0.105],
        ],
        0.06,
        0.4,
        2e-4,
        814,
    )?)?);
    let handle = Surf::tube(
        &smooth(
            &[
                v(-0.02, 0.018, 0.0),
                v(0.12, 0.016, 0.002),
                v(0.30, 0.013, 0.0),
            ],
            8,
        ),
        14,
        |i| 0.010 + 0.004 * (i as f64 / 16.0),
    );
    let mut wood = put(handle, hammer.0, hammer.1);
    for (x, turn, h) in [
        (-0.95, 0.05, 1.7),
        (-0.78, -0.04, 1.35),
        (-0.55, 0.09, 1.55),
        (1.1, -0.06, 1.8),
    ] {
        let mut plank = Surf::block(v(-0.07, 0.0, -0.012), v(0.07, h, 0.012), 0.003);
        plank.map(|p| v(x + p.x + turn * p.y, p.y, -1.12 - 0.17 * p.y + p.z));
        wood.add(plank);
    }
    // The grain of `wood` runs along `x`; on upright boards it shows as weathered stripes.
    out.push(wood.with(stuff::wood(
        [0.2, 0.14, 0.09],
        [0.08, 0.055, 0.035],
        0.0,
        815,
    )?)?);
    let mut stump = Surf::lathe(
        &[
            (0.23, -0.02),
            (0.215, 0.05),
            (0.205, 0.25),
            (0.205, 0.45),
            (0.19, 0.46),
            (0.0, 0.46),
        ],
        90,
    );
    stump.map(|p| {
        let k = 1.0 + 0.05 * noise(84, v(p.x * 14.0, 0.0, p.z * 14.0), 3);
        v(p.x * k, p.y, p.z * k) + stump_at
    });
    out.push(stump.round(grimy(
        &[
            [0.03, 0.024, 0.02],
            [0.075, 0.058, 0.044],
            [0.14, 0.11, 0.083],
        ],
        0.05,
        0.6,
        2.5e-3,
        816,
    )?)?);
    out.push(put(pail(431, 2.6), 0.0, away).round(old_zinc(817)?)?);
    // Scale that fell off the work, cinders.
    let chip = Surf::block(v(-1.0, -0.12, -0.7), v(1.0, 0.12, 0.7), 0.05);
    let bit = Surf::block(v(-1.0, -0.8, -0.9), v(1.0, 0.8, 0.9), 0.35);
    let copies = (0..5200u32)
        .map(|k| {
            let u = |i| rng.uniform_f64(k, 3, i);
            let (r, a) = (0.17 + 1.5 * u(0).powf(0.8), 2.0 * PI * u(1));
            let (x, z) = (r * a.cos(), r * a.sin());
            let cinder = u(2) > 0.8;
            HerdCopy {
                mesh: u32::from(cinder),
                rotation: crate::places::upright(
                    v(0.5 * (u(3) - 0.5), 1.0, 0.5 * (u(4) - 0.5)),
                    6.3 * u(5),
                ),
                scale: 0.0008 + if cinder { 0.010 } else { 0.005 } * u(6).powi(3),
                position: v(x, floor(x, z) + 6e-4, z),
            }
        })
        .collect();
    out.push(herd(
        vec![
            crate::places::shared(chip, false)?,
            crate::places::shared(bit, false)?,
        ],
        copies,
        grimy(
            &[
                [0.012, 0.012, 0.012],
                [0.03, 0.028, 0.027],
                [0.08, 0.072, 0.066],
            ],
            0.01,
            0.35,
            1e-4,
            818,
        )?,
    ));
    // Dull daylight of about 230 cd/m² through the door and 70 through the roof (unverified), so
    // that the glow stands out as it does in a dim workshop.
    let dull = |k: f64| rgb::sampled(move |l| k * rgb::d65(l) * 1.62e7 / 100.0);
    let door = Surf::grid(1, 1, false, |a, b| v(-2.1, 0.1 + 2.0 * b, 0.1 + 1.4 * a));
    out.push(door.with(matte([0.0; 3]).with_emission_spectrum(dull(0.20)))?);
    let gap = Surf::grid(1, 1, false, |a, b| v(-0.6 + 1.6 * a, 2.39, -0.9 + 0.35 * b));
    out.push(gap.with(matte([0.0; 3]).with_emission_spectrum(dull(0.06)))?);
    Ok(out)
}

/// Height of the water (m) over its level at the distance `r` from the bar that has just gone in.
///
/// Rings run out from the bar with the phase speed of short waves on deep water,
/// `c² = g/k + γk/ρ`; their heights are made up (1 mm near the bar, as `1/√r`).
fn rings(r: f64, seconds: f64) -> f64 {
    [(0.017, 0.35, 0.0), (0.026, 0.65, 1.1), (0.045, 0.6, 2.9)]
        .iter()
        .map(|&(wave, a, phase)| {
            let k = 2.0 * PI / wave;
            let c = (9.81 / k + 0.072 * k / 998.0_f64).sqrt();
            1.0e-3 * a * (0.02 / r.max(0.012)).sqrt() * (k * (r - c * seconds) + phase).cos()
        })
        .sum()
}

fn quench_bucket(cx: &Cx) -> Result<Parts, String> {
    let hot = cx.get("hot") + 273.15;
    let bath = cx
        .param::<Temperature>("continuum.metallurgy.quench_bath_temperature")?
        .value();
    let scale = cx.si("continuum.metallurgy.quench_heat_transfer_scale")?;
    let (h, film) = (cx.get("h_water") * scale, cx.get("h_film") * scale);
    let room = cx.of_air("room", |a| a.celsius)?;
    let (r, long, dip) = (0.0150, 0.38, cx.get("dip") * 1e-2);
    let seconds = cx.get("seconds") + cx.time;
    // Pail of water on the floor; the bar hangs in it from the tongs.
    let level = 0.25;
    let up = v(-0.05, 1.0, 0.02).normalized();
    let foot = v(0.0, level, 0.0) - up * dip;
    // The end by the tongs was outside the fire and is duller (shape of the fall unverified).
    let start = |y: f64| {
        let x = ((y / long - 0.62) / 0.38).clamp(0.0, 1.0);
        hot - 420.0 * x * x * (3.0 - 2.0 * x)
    };
    let t = dipped_bar(
        cx,
        (r, long, dip),
        start,
        (bath, room + 273.15),
        (h, film),
        seconds,
    )?;
    let dx = long / (t.len() - 1) as f64;
    // Steam leaves where the water meets the hot steel near its surface: the heat of the top two
    // centimetres boils water, the rest warms the pail (share unverified).
    let near = 0.02;
    let boil: f64 = t
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            let y = *i as f64 * dx;
            y <= dip && y >= dip - near
        })
        .map(|(_, &k)| {
            let h = if k > LEIDENFROST { film } else { h };
            h * 2.0 * PI * r * dx * (k - 373.15).max(0.0)
        })
        .sum();
    let dry: f64 = t
        .iter()
        .enumerate()
        .filter(|(i, _)| *i as f64 * dx > dip)
        .map(|(_, &k)| {
            crate::air::exchange(k - 273.15, room, 2.0 * r)
                * 2.0
                * PI
                * r
                * dx
                * (k - 273.15 - room)
        })
        .sum();
    let humidity = cx.of_air("humidity", |a| 100.0 * a.humidity)? / 100.0;
    let sources = [
        Source {
            place: Place::Column {
                foot: [0.0, level, 0.0],
                radius: 2.5 * r,
                height: 0.01,
            },
            // Steam at 100 °C brings its own heat (1.9 kJ kg⁻¹ K⁻¹) and nothing else of the steel's.
            heat: boil / LATENT * 1.9e3 * (100.0 - room),
            vapour: boil / LATENT,
            smoke: [0.0; 2],
        },
        Source {
            place: Place::Around(Obstacle::Can([0.0, level, 0.0], [0.0, long - dip, 0.0], r)),
            heat: dry,
            vapour: 0.0,
            smoke: [0.0; 2],
        },
    ];
    let setup = Setup {
        lo: [-0.3, level, -0.3],
        hi: [0.3, level + 0.6, 0.3],
        cells: 40,
        celsius: room,
        humidity,
        nuclei: 5e10,
        time: 1.5,
        start: (cx.count("seed") as u64, 0.05),
        ..Setup::default()
    };
    let rng = Rng::new(cx.count("seed") as u64, 0x0437);
    // Loose scale has parted from the steel and is cooler, by some 140 K (unverified).
    let shown = |less: f64| ScalarField::Axial {
        origin: foot,
        axis: up,
        step: dx,
        values: t.iter().map(|&k| (k - less).max(300.0)).collect(),
    };
    let side = crate::shapes::perpendicular(up);
    let front = up.cross(side);
    let skin = |a: f64, y: f64, d: f64| {
        let rough = 2.5e-4 * noise(44, v(60.0 * y, 3.0 * a.cos(), 3.0 * a.sin()), 3);
        foot + up * y + (side * a.cos() + front * a.sin()) * (r + rough + d)
    };
    let mut bar = Surf::grid(72, 300, true, |a, b| skin(2.0 * PI * a, long * b, 0.0));
    for (y, order) in [(0.0, 1.0), (long, -1.0)] {
        bar.add(Surf::grid(72, 2, true, |a, b| {
            let p = skin(order * -2.0 * PI * a, y, 0.0);
            let c = foot + up * y;
            c + (p - c) * (1.0 - b)
        }));
    }
    let mut flakes = Surf::default();
    for k in 0..110u32 {
        let u = |i| rng.uniform_f64(k, 5, i);
        let (a0, y0) = (2.0 * PI * u(0), long * u(1));
        let size = 0.0014 + 0.0050 * u(2).powi(2);
        let n = 9;
        let mut f = Surf::grid(n, n, false, |a, b| {
            let (p, q) = (2.0 * a - 1.0, 2.0 * b - 1.0);
            let y = (y0 + 1.7 * size * q).clamp(1e-4, long - 1e-4);
            // The edges curl away from the bar.
            skin(
                a0 - size * p / r,
                y,
                1.5e-4 + 2.5e-4 * u(3) * (p * p + q * q),
            )
        });
        let mut i = 0;
        f.t.retain(|_| {
            let c = i / 2;
            i += 1;
            let p = v((c % n) as f64 / 4.0 - 1.0, (c / n) as f64 / 4.0 - 1.0, 0.0);
            p.norm() + 0.8 * noise(700 + u64::from(k), p * 2.0, 2) < 0.8
        });
        flakes.add(f);
    }
    let black = |less: f64| {
        Ok::<_, String>(matte([0.035, 0.033, 0.031]).with_thermal(glow(cx, shown(less))?))
    };
    // Water of a quenching pail: rust, scale and clay in it (coefficients unverified).
    let murky = with_medium(
        "water",
        |l| 12.0 + 14.0 * ((0.62e-6 - l.value()) / 0.2e-6).clamp(0.0, 1.0),
        |_| 0.7,
        0.9,
    )?;
    const WEAR: u64 = 430;
    let edge = inner(level) - 4e-4;
    let mut top = Surf::grid(360, 150, true, |a, b| {
        let (sin, cos) = (2.0 * PI * a).sin_cos();
        let (x, z) = (edge * b * cos, -edge * b * sin);
        let d = x.hypot(z);
        let still = 1.0 - (d / edge).powi(8);
        // It simmers where it meets the skin of steam round the steel.
        let boiling = 1.1e-3 * (-(d - r).max(0.0) / 0.012).exp();
        let p = v(x, 0.0, z);
        let y = rings(d, seconds) * (1.0 + 0.5 * noise(46, p * 18.0, 2))
            + boiling * noise(47, p * 120.0 + v(0.0, 9.0 * seconds, 0.0), 1)
            + 2.5e-4 * noise(48, p * 45.0, 2);
        v(x, level + still * y, z)
    });
    // The points move in the plane only, by the dent at the level.
    top.map(|p| {
        let d = p.x.hypot(p.z);
        let k = 1.0 - (d / edge) * dent(WEAR, p.z.atan2(p.x), level) / d.max(1e-6);
        v(p.x * k, p.y, p.z * k)
    });
    top.t.iter_mut().for_each(|t| t.swap(1, 2));
    let n = 50;
    let mut below = vec![(0.0, 0.0185)];
    below.extend((0..=n).map(|k| {
        let y = 0.0185 + (level - 0.0185) * f64::from(k) / f64::from(n);
        (inner(y) - 4e-4, y)
    }));
    let mut below = Surf::lathe(&below, 360);
    dented(WEAR, &mut below);
    // Tongs: jaws round the bar, a rivet, and the long reins that the smith holds.
    let grip = foot + up * (long - 0.022);
    let along = v(0.86, 0.36, 0.30).normalized();
    let wide = up.cross(along).normalized();
    let mut tongs = Surf::default();
    for s in [-1.0, 1.0] {
        let at = |d: f64, w: f64| grip + along * d + wide * (s * w);
        let path = smooth(
            &[
                at(-0.016, r + 0.0055),
                at(0.012, r + 0.0062),
                at(0.034, r + 0.004),
                at(0.066, 0.0045),
                at(0.10, -0.012),
                at(0.24, -0.021),
                at(0.80, -0.034),
            ],
            10,
        );
        tongs.add(Surf::tube(&path, 16, |i| match i {
            0..20 => 0.0055,
            20..30 => 0.0055 + 0.004 * (i - 20) as f64 / 10.0,
            30..40 => 0.0095 - 0.0029 * (i - 30) as f64 / 10.0,
            _ => 0.0066,
        }));
    }
    let pin = grip + along * 0.066;
    tongs.add(Surf::tube(
        &[pin - wide * 0.016, pin + wide * 0.016],
        20,
        |_| 0.006,
    ));
    let worn = grimy(
        &[
            [0.03, 0.026, 0.024],
            [0.085, 0.075, 0.068],
            [0.2, 0.185, 0.17],
        ],
        0.05,
        0.33,
        1.5e-4,
        819,
    )?;
    let mut parts = vec![
        bar.round(black(0.0)?)?,
        flakes.round(black(140.0)?)?,
        pail(WEAR, 0.35).round(old_zinc(820)?)?,
        top.round(murky.clone())?,
        below.round(murky)?,
        tongs.round(worn)?,
    ];
    parts.extend(smithy(&rng)?);
    let obstacles = [Obstacle::Can([0.0, 0.0, 0.0], [0.0, level, 0.0], PAIL)];
    blow(cx, &setup, &sources, &obstacles, parts.into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "quench_bucket",
        label: "焼入れ（水に入れた赤い鋼）",
        group: Group::Fire,
        terms: &["PH-04-036"],
        about: "赤熱した鋼の棒をバケツの水に入れる。約 600 °C より熱い間は水が蒸気の膜でへだてられてゆっくり、それより下では水が直接触れて速く冷える（どちらも熱伝達係数、膜の値と境の温度は unverified）。外では放射と対流で冷え、棒に沿って熱が流れる。水面近くの熱が水を沸かして湯気になる（湯気になる割合は代表値）。棒の熱で空気も温まるので、白く見えるのは寒く湿った朝だけで、乾いた暖かい部屋ではすぐ消える。蒸気膜そのものの形は入れない。はがれかけた酸化皮膜は 140 K 低いとした（unverified）。波は短い水面波の速さで広がるが、高さは決めた値。水の濁り、バケツのへこみ、鍛冶場の床・壁・道具・光は決まった形と乱数",
        inputs: &[
            input("hot", "焼入れ温度", "°C", 900.0, 600.0, 1100.0),
            input(
                "h_water",
                "水の熱伝達係数",
                "W/(m² K)",
                3500.0,
                300.0,
                20000.0,
            ),
            input(
                "h_film",
                "蒸気膜ごしの熱伝達係数",
                "W/(m² K)",
                350.0,
                50.0,
                2000.0,
            ),
            input("dip", "水に入れた深さ", "cm", 13.0, 1.0, 22.0),
            input("seconds", "水に入れてからの時間", "s", 0.0, 0.0, 120.0),
            input("room", "気温", "°C", 4.0, -10.0, 35.0),
            input("humidity", "湿度", "%", 80.0, 5.0, 100.0),
            SEED,
        ],
        duration: Some(6.0),
        view: View::new([0.26, 0.84, 0.68], [0.01, 0.30, 0.0], 29.0, Light::Void),
        build: quench_bucket,
    },
    micro::MARTENSITE,
    micro::AGED_MARKS,
    micro::SHEAR_BAND,
    micro::ETCH_PITS,
    heat::COPPER_COILS,
    heat::GLASSY_RIBBON,
    cracks::RUPERT_DROP,
    cracks::HYDROGEN_BOLT,
    cracks::DYE_CRACKS,
    cracks::HEAT_CHECKS,
    powder::SINTERED,
    powder::CRUSHED_ROCK,
    powder::RISEN_WELL,
    powder::CAKED_SALT,
    powder::HARDENING,
    contact::OIL_RINGS,
    contact::OIL_TUBES,
    contact::FINGER_GLASS,
    contact::WEAR_TRACK,
    contact::FRETTING,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("crushed_rock", Setting::Ground("concrete")),
    ("hardening_concrete", Setting::Ground("concrete")),
    ("finger_glass", Setting::Place("room")),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library;

    fn cx(entry: &str, given: &[(&str, f64)]) -> Cx<'static> {
        let e = crate::find(entry).unwrap();
        let given: Vec<(String, f64)> = given.iter().map(|(k, x)| ((*k).into(), *x)).collect();
        Cx::new(library::params(), e.inputs, &given, 0.0).unwrap()
    }

    /// Deep in the water, far from the dry part, the bar cools like a lumped body:
    /// T = T∞ + (T₀ − T∞) exp(−2 h t / (ρ c r)).
    #[test]
    fn dipped_steel_cools_with_the_lumped_time() {
        let c = cx("quench_bucket", &[]);
        let (r, h, t) = (0.011, 3500.0, 4.0);
        let bar = dipped_bar(
            &c,
            (r, 0.42, 0.20),
            |_| 1123.15,
            (293.15, 288.15),
            (h, h),
            t,
        )
        .unwrap();
        let tau = STEEL_RHO_C * r / (2.0 * h);
        let expect = 293.15 + 830.0 * (-t / tau).exp();
        // Half way down the dipped part, far from the dry part and from the foot.
        let at = bar[(0.10 / 0.42 * 120.0) as usize];
        assert!((at - expect).abs() < 5.0, "{at} {expect}");
        // The dry top stays red hot: radiation alone takes minutes.
        assert!(bar[120] > 1050.0, "{}", bar[120]);
    }
}
