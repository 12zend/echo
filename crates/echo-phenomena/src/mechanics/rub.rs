//! Friction that heats: a brake disc after a hard stop.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::units::Quantity;
use echo_light::integrator::extended::ScalarField;
use echo_mech::tribology::heating::{Solid, partition_into_first};

use super::gravity;
use crate::shapes::{Surf, v};
use crate::surfaces::{coat, glow, matte, metal};
use crate::{Cx, Parts, rgb};

/// Grey cast iron: `k` 50 W/(m K), `ρ c` 7200 × 500 J/(m³ K) (typical values for brake discs,
/// unverified).
pub(super) const IRON: (f64, f64) = (50.0, 3.6e6);
/// Sintered brake pad: `k` 1.5 W/(m K), `ρ c` 2.0e6 J/(m³ K) (order of magnitude, unverified).
pub(super) const PAD: (f64, f64) = (1.5, 2.0e6);

fn solid((k, rc): (f64, f64)) -> Solid {
    Solid {
        conductivity: Quantity::new(k),
        volumetric_heat_capacity: Quantity::new(rc),
    }
}

/// Temperature (K) through one cheek of the disc, `thick` m, after `time`: the rubbed face takes the
/// heat flux `flux(t)` (W/m²) and, like the face in the vents, loses heat by radiation (emissivity
/// `0.9`) and by air (`h` W/(m² K)) to air at `air` K. Explicit differences on `n` nodes.
pub(super) fn cheek(
    flux: impl Fn(f64) -> f64,
    thick: f64,
    start: f64,
    air: f64,
    h: f64,
    time: f64,
) -> Vec<f64> {
    let (k, rc) = IRON;
    let n = 24;
    let dx = thick / (n - 1) as f64;
    let alpha = k / rc;
    let dt = 0.4 * dx * dx / alpha;
    let sigma = 5.670_374e-8;
    let lose = |t: f64| h * (t - air) + 0.9 * sigma * (t.powi(4) - air.powi(4));
    let mut t = vec![start; n];
    let steps = (time / dt).ceil() as usize;
    let dt = time / steps.max(1) as f64;
    for s in 0..steps {
        let now = s as f64 * dt;
        let old = t.clone();
        for i in 0..n {
            let left = if i == 0 { old[1] } else { old[i - 1] };
            let right = if i == n - 1 { old[n - 2] } else { old[i + 1] };
            let mut d = alpha * (left - 2.0 * old[i] + right) / (dx * dx);
            // Half cells at the faces take the flux through their face.
            if i == 0 {
                d += 2.0 * (flux(now) - lose(old[0])) / (rc * dx);
            }
            if i == n - 1 {
                d -= 2.0 * lose(old[n - 1]) / (rc * dx);
            }
            t[i] = old[i] + dt * d;
        }
    }
    t
}

pub(super) fn brake_disc(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    // A car of 1400 kg brakes from `from` to 80 km/h at `decel` g; the front axle takes 70 % and
    // each front disc half of it (typical for a road car, unverified).
    let (mass, share) = (1400.0, 0.35);
    let (v0, v1) = (cx.get("from") / 3.6, 80.0 / 3.6);
    let a = cx.get("decel") * g;
    let stop = (v0 - v1) / a;
    let (outer, inner, hub) = (0.18, 0.115, 0.075);
    let ring = PI * (outer * outer - inner * inner);
    // Of the heat at the rubbing faces the disc takes `e₁/(e₁ + e₂)`.
    let into = partition_into_first(solid(IRON), solid(PAD)).value();
    let power = |t: f64| {
        if t < stop {
            share * mass * a * (v0 - a * t)
        } else {
            0.0
        }
    };
    let air = 273.15 + 25.0;
    let start = 273.15 + cx.get("before");
    // Each of the two faces takes half; the rubbing speed and so the flux grow with the radius.
    let mean = (2.0 / 3.0) * (outer.powi(3) - inner.powi(3)) / (outer * outer - inner * inner);
    let nodes = 40;
    let step = outer / (nodes - 1) as f64;
    let values: Vec<f64> = (0..nodes)
        .map(|i| {
            let r = i as f64 * step;
            let weight = if r >= inner && r <= outer {
                r / mean
            } else {
                0.0
            };
            let face = cheek(
                |t| into * power(t) * 0.5 / ring * weight,
                0.011,
                start,
                air,
                60.0,
                cx.time,
            );
            // Hub and hat are cooler: heat reaches them only through the cheek.
            let edge = ((r - hub) / (inner - hub)).clamp(0.0, 1.0);
            start + (face[0] - start) * if weight > 0.0 { 1.0 } else { edge * edge }
        })
        .collect();
    // Disc stands upright facing +z, centre at the height of a wheel axle.
    let c = v(0.0, 0.33, 0.0);
    let field = ScalarField::Radial {
        center: c,
        axis: v(0.0, 0.0, 1.0),
        step,
        values: Arc::from(values),
    };
    let upright = |mut s: Surf| {
        s.map(|p| c + v(p.x, -p.z, p.y));
        s
    };
    // Two cheeks of 11 mm with 10 mm vents between, joined by 36 vanes.
    let mut disc = Surf::default();
    for (y0, y1) in [(-0.016, -0.005), (0.005, 0.016)] {
        disc.add(Surf::lathe(
            &[
                (inner - 0.01, y0),
                (outer, y0),
                (outer, y1),
                (inner - 0.01, y1),
                (inner - 0.01, y0),
            ],
            180,
        ));
    }
    for k in 0..36 {
        let (s, co) = (2.0 * PI * f64::from(k) / 36.0).sin_cos();
        let mut vane = Surf::block(
            v(inner, -0.005, -0.003),
            v(outer - 0.002, 0.005, 0.003),
            0.0005,
        );
        vane.map(|p| v(p.x * co - p.z * s, p.y, p.x * s + p.z * co));
        disc.add(vane);
    }
    // Hat that bolts to the hub.
    let hat = Surf::lathe(
        &[
            (0.0, 0.05),
            (hub, 0.05),
            (hub, 0.012),
            (inner - 0.008, 0.012),
            (inner - 0.008, 0.004),
            (hub - 0.006, 0.004),
            (hub - 0.006, 0.044),
            (0.0, 0.044),
        ],
        120,
    );
    // Caliper over the top of the disc, painted red; the pads sit inside it.
    let mut caliper = Surf::default();
    for k in 0..12 {
        // The top of the upright disc is at negative angles of the turned outline.
        let a1 = -PI * (0.32 + 0.03 * f64::from(k));
        let a0 = a1 - 0.03 * PI;
        let corner = |a: f64, r: f64, y: f64| v(r * a.cos(), y, r * a.sin());
        let mut s = Surf {
            v: vec![
                corner(a0, inner - 0.004, -0.04),
                corner(a1, inner - 0.004, -0.04),
                corner(a1, outer + 0.018, -0.04),
                corner(a0, outer + 0.018, -0.04),
                corner(a0, inner - 0.004, 0.04),
                corner(a1, inner - 0.004, 0.04),
                corner(a1, outer + 0.018, 0.04),
                corner(a0, outer + 0.018, 0.04),
            ],
            t: Vec::new(),
        };
        // Only the outer face, the rim and the two sides: the disc runs through the middle.
        for [a, b, c2, d] in [[4, 5, 6, 7], [3, 2, 1, 0], [3, 7, 6, 2], [0, 1, 5, 4]] {
            s.push(a, b, c2);
            s.push(a, c2, d);
        }
        caliper.add(s);
    }
    let paint = coat(
        rgb::reflectance([0.45, 0.02, 0.015]),
        "N-BK7",
        Vec::new(),
        0.1,
    )?;
    let ground = Surf::block(v(-0.6, 0.0, -0.5), v(0.6, 0.002, 0.5), 0.001);
    // Stub axle and the upright of the suspension behind the disc.
    let mut upright_arm = Surf::tube(&[c - v(0.0, 0.0, 0.0), c - v(0.0, 0.0, 0.14)], 24, |_| 0.03);
    upright_arm.add(Surf::block(
        v(-0.05, 0.12, -0.17),
        v(0.05, 0.5, -0.12),
        0.006,
    ));
    Ok(vec![
        upright(disc).with(matte([0.16, 0.155, 0.15]).with_thermal(glow(cx, field)?))?,
        upright(hat).round(metal("Fe", 0.3)?)?,
        upright(caliper).with(paint)?,
        ground.with(crate::stuff::concrete(48)?)?,
        upright_arm.round(metal("Al", 0.4)?)?,
    ]
    .into())
}
