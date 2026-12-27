//! Things pushed by what they throw out: a water rocket.

use std::f64::consts::PI;

use echo_core::units::{Acceleration, Force, Mass, Velocity};
use echo_mech::flight::variable_mass::{MassFlowRate, meshchersky_acceleration};
use echo_mech::flight::vector::Vector3;

use super::flight::AIR;
use super::{gravity, text};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{clear, coat, matte};
use crate::{Cx, Parts, rgb, stuff};

/// Sea-level air pressure, Pa (ISO 2533).
const ATMOSPHERE: f64 = 101_325.0;
/// Water, kg/m³ (20 °C).
const WATER: f64 = 998.0;
/// Air: specific gas constant J/(kg K) and ratio of the heat capacities.
const GAS: (f64, f64) = (287.05, 1.4);

/// Bottle of 2 L: inner radius of the body, volume (m, m³), radius of the bore of the neck (PCO-1881
/// neck, 21.7 mm; unverified) and mass with fins and nose (kg, unverified).
pub(super) const BOTTLE: (f64, f64, f64, f64) = (0.0525, 2.0e-3, 0.01085, 0.12);

/// One step of a water rocket that flies straight up.
#[derive(Debug, Clone, Copy)]
pub(super) struct Rocket {
    pub(super) time: f64,
    /// Height of the nozzle over the start, m; speed up, m/s.
    pub(super) height: f64,
    pub(super) speed: f64,
    /// Water left, m³, and the speed with which it leaves the nozzle, m/s.
    pub(super) water: f64,
    pub(super) out: f64,
    /// Mass of the rocket with its water and air, kg.
    #[cfg(test)]
    pub(super) mass: f64,
}

/// Flight of a water rocket filled with `water` m³ and pumped to the gauge pressure `gauge` Pa,
/// every `dt` s until `end`. While water is left it leaves the nozzle with the speed from Bernoulli
/// across the bottle, `u² (1 − (A_n/A_b)²) = 2 (p − p₀ + ρ (g + a) h)/ρ`, and the air behind it
/// expands without exchanging heat. After the water the air leaves isentropically through the
/// nozzle, choked while the pressure is high. Drag `½ ρ C_D A v²` with `C_D` 0.4 for the bottle
/// (order of magnitude, unverified); `drag` false leaves it out.
pub(super) fn water_rocket_flight(
    g: f64,
    water: f64,
    gauge: f64,
    drag: bool,
    dt: f64,
    end: f64,
) -> Result<Vec<Rocket>, String> {
    let (big, volume, bore, dry) = BOTTLE;
    let (gas, gamma) = GAS;
    let (body, nozzle) = (PI * big * big, PI * bore * bore);
    let air0 = volume - water;
    let p0 = ATMOSPHERE + gauge;
    // Air at 293 K.
    let mut air_mass = p0 * air0 / (gas * 293.15);
    let rho0 = air_mass / air0;
    let (mut y, mut u, mut w, mut t) = (0.0, 0.0, water, 0.0);
    let mut accel = 0.0;
    let mut out = Vec::new();
    while t <= end + 1e-12 {
        let m = dry + WATER * w + air_mass;
        // Pressure of the air: adiabatic from the start (also in the air phase, `p ∝ ρ^γ`).
        let inside = volume - w;
        let p = p0 * (air_mass / inside / rho0).powf(gamma);
        let (flow, jet, push) = if w > 0.0 {
            let head = WATER * (g + accel).max(0.0) * w / body;
            let dp = (p - ATMOSPHERE + head).max(0.0);
            let speed = (2.0 * dp / WATER / (1.0 - (nozzle / body).powi(2))).sqrt();
            (WATER * nozzle * speed, speed, 0.0)
        } else if p > ATMOSPHERE * 1.0001 {
            let temp = p / (air_mass / inside) / gas;
            let critical = (2.0 / (gamma + 1.0)).powf(gamma / (gamma - 1.0));
            let (pe, te) = if ATMOSPHERE / p < critical {
                (p * critical, temp * 2.0 / (gamma + 1.0))
            } else {
                (
                    ATMOSPHERE,
                    temp * (ATMOSPHERE / p).powf((gamma - 1.0) / gamma),
                )
            };
            let ve = (2.0 * gamma / (gamma - 1.0) * gas * (temp - te)).sqrt();
            let rho_e = pe / (gas * te);
            (rho_e * nozzle * ve, ve, (pe - ATMOSPHERE) * nozzle)
        } else {
            (0.0, 0.0, 0.0)
        };
        out.push(Rocket {
            time: t,
            height: y,
            speed: u,
            water: w,
            out: if w > 0.0 { jet } else { 0.0 },
            #[cfg(test)]
            mass: m,
        });
        let resist = if drag {
            0.5 * AIR * 0.4 * body * u * u.abs()
        } else {
            0.0
        };
        // Meshchersky: the thrown-out mass leaves at `−jet` relative to the bottle.
        let a = meshchersky_acceleration(
            Vector3::new(
                Force::new(0.0),
                Force::new(push - resist - m * g),
                Force::new(0.0),
            ),
            Vector3::new(Velocity::new(0.0), Velocity::new(-jet), Velocity::new(0.0)),
            MassFlowRate::new(-flow),
            Mass::new(m),
        )
        .map_err(text)?;
        let a: Acceleration = a.y;
        accel = a.value();
        // Standing on the launcher until the thrust lifts it.
        if y <= 0.0 && accel < 0.0 {
            accel = 0.0;
        }
        u += accel * dt;
        y = (y + u * dt).max(0.0);
        if w > 0.0 {
            w = (w - flow / WATER * dt).max(0.0);
        } else {
            air_mass = (air_mass - flow * dt).max(1e-9);
        }
        t += dt;
    }
    Ok(out)
}

/// Outline `(r, y)` of the inside of the bottle from the nozzle up, and its length.
fn bottle_outline() -> (Vec<(f64, f64)>, f64) {
    let (big, _, bore, _) = BOTTLE;
    let mut o = vec![(bore, 0.0), (bore, 0.022)];
    // Shoulder: a quarter of an ellipse up to the body.
    for i in 1..=12 {
        let a = 0.5 * PI * f64::from(i) / 12.0;
        o.push((
            bore + (big - bore) * a.sin(),
            0.022 + 0.07 * (1.0 - a.cos()),
        ));
    }
    let long = 0.33;
    o.push((big, long - 0.02));
    // Petaloid base, drawn round.
    for i in 1..=8 {
        let a = 0.5 * PI * f64::from(i) / 8.0;
        o.push((big * a.cos(), long - 0.02 + 0.03 * a.sin()));
    }
    (o, long + 0.01)
}

pub(super) fn water_rocket(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let water = cx.get("water") * 1e-3;
    let gauge = cx.get("pressure") * 1e5;
    let dt = 2e-5;
    let path = water_rocket_flight(g, water, gauge, true, dt, cx.time)?;
    let now = path.last().copied().ok_or("no flight")?;
    let (big, _, bore, _) = BOTTLE;
    // The nozzle starts on the launch tube 0.32 m above the grass.
    let base = 0.32;
    let at = v(0.0, base + now.height, 0.0);
    let (inside, long) = bottle_outline();
    // PET wall of 0.35 mm (index taken as that of glass, n 1.52 instead of 1.57).
    let wall = 3.5e-4;
    let mut skin: Vec<(f64, f64)> = inside.iter().map(|&(r, y)| (r + wall, y)).collect();
    skin.insert(0, (bore, 0.0));
    skin.extend(inside.iter().rev().map(|&(r, y)| (r, y)));
    let mut bottle = Surf::lathe(&skin, 96);
    bottle.map(|p| p + at);
    let mut parts = vec![bottle.with(clear("N-BK7")?)?];
    // Water: pressed against the nozzle while the bottle speeds up.
    if now.water > 0.0 {
        let mut fill = Vec::new();
        let mut left = now.water;
        fill.push((0.0, 1e-4));
        for w in inside.windows(2) {
            let (r, y0, y1) = (0.5 * (w[0].0 + w[1].0) - 2e-5, w[0].1, w[1].1);
            let slice = PI * r * r * (y1 - y0);
            fill.push((r, y0.max(1e-4)));
            if slice >= left {
                fill.push((r, y0 + (y1 - y0) * left / slice));
                fill.push((0.0, y0 + (y1 - y0) * left / slice));
                break;
            }
            left -= slice;
        }
        let mut s = Surf::lathe(&fill, 96);
        s.map(|p| p + at);
        parts.push(s.with(clear("water")?)?);
    }
    // Nose cone and three fins of corrugated plastic.
    let mut nose = Surf::lathe(
        &(0..=12)
            .map(|i| {
                let a = 0.5 * PI * f64::from(i) / 12.0;
                (big * 0.98 * a.cos(), long - 0.005 + 0.09 * a.sin())
            })
            .collect::<Vec<_>>(),
        64,
    );
    nose.map(|p| p + at);
    let mut fins = Surf::default();
    for k in 0..3 {
        let (s, c) = (2.0 * PI * f64::from(k) / 3.0 + 0.4).sin_cos();
        let mut f = Surf::block(
            v(big - 0.002, 0.02, -0.0015),
            v(big + 0.07, 0.15, 0.0015),
            0.0005,
        );
        f.map(|p| {
            // Swept back edge: the outer part is shorter at the top.
            let out = (p.x - big).max(0.0);
            let y = if p.y > 0.1 { p.y - 0.6 * out } else { p.y };
            at + v(p.x * c - p.z * s, y, p.x * s + p.z * c)
        });
        fins.add(f);
    }
    let red = coat(
        rgb::reflectance([0.5, 0.04, 0.03]),
        "N-BK7",
        Vec::new(),
        0.2,
    )?;
    parts.push(nose.round(red.clone())?);
    parts.push(fins.with(red)?);
    // Water thrown out earlier: each parcel left the nozzle with the speed of the bottle minus the
    // jet and has fallen freely since (no air drag on the jet, no break-up into drops).
    let mut jet: Vec<(V, f64)> = Vec::new();
    let every = ((2e-4 / dt).round() as usize).max(1);
    for s in path.iter().step_by(every).rev() {
        if s.out <= 0.0 {
            continue;
        }
        let age = now.time - s.time;
        let y = base + s.height + (s.speed - s.out) * age - 0.5 * g * age * age;
        if y < 0.0 {
            break;
        }
        // Volume thrown out per length of the jet.
        let volume = PI * bore * bore * s.out * dt * every as f64;
        jet.push((v(0.0, y, 0.0), volume));
    }
    if jet.len() > 2 {
        let points: Vec<V> = jet.iter().map(|j| j.0).collect();
        let radii: Vec<f64> = (0..jet.len())
            .map(|i| {
                let j = (i + 1).min(jet.len() - 1);
                let k = i.saturating_sub(1);
                let ds = (points[k] - points[j]).norm().max(1e-6) / (j - k) as f64;
                (jet[i].1 / (PI * ds)).sqrt().clamp(2e-4, bore)
            })
            .collect();
        parts.push(Surf::tube(&points, 24, |i| radii[i]).round(clear("water")?)?);
    }
    // Launcher: a grey pipe on a board, with three legs.
    let tube = Surf::lathe(
        &[
            (0.0, 0.03),
            (0.0085, 0.03),
            (0.0085, base + 0.04),
            (0.0, base + 0.04),
        ],
        32,
    );
    parts.push(tube.round(matte([0.42, 0.43, 0.44]))?);
    let mut board = Surf::block(v(-0.2, 0.0, -0.2), v(0.2, 0.03, 0.2), 0.003);
    for k in 0..3 {
        let (s, c) = (2.0 * PI * f64::from(k) / 3.0).sin_cos();
        board.add(Surf::tube(
            &[v(0.17 * c, 0.03, 0.17 * s), v(0.015 * c, 0.2, 0.015 * s)],
            8,
            |_| 0.006,
        ));
    }
    parts.push(board.with(stuff::pine(0.2, 51)?)?);
    Ok(parts.into())
}
