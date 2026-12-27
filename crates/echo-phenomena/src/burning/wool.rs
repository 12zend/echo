//! Tuft of steel wool that burns through.
//!
//! Terms: PH-11-012, PH-11-023

use std::f64::consts::PI;

use echo_atmos::air::{Obstacle, Place, Source};
use echo_core::rng::Rng;

use crate::shapes::{Surf, V, noise, v};
use crate::stuff::glaze;
use crate::surfaces::{matte, metal};
use crate::{Cx, Parts, rgb};
use echo_core::units::Quantity;

/// Iron: density (kg/m³), heat capacity when hot (J/(kg K)); oxygen that a kilogram takes to become Fe₃O₄
/// and the heat per kilogram of that oxygen (from −1118 kJ/mol, NIST-JANAF, unverified).
const IRON: f64 = 7870.0;
const CAPACITY: f64 = 700.0;
const OXYGEN: f64 = 64.0 / 167.5;
const HEAT: f64 = 1.118e6 / 0.064;
/// Volume of Fe₃O₄ against that of its iron (Pilling and Bedworth).
const SWELL: f64 = 2.1;

/// Temperature of the air inside the burning part of the tuft, K (unverified).
const AIR: f64 = 1000.0;

/// One moment in the life of a fibre.
#[derive(Clone, Copy)]
struct Moment {
    kelvin: f64,
    /// Share of the iron that has burnt.
    burnt: f64,
}

/// Fibre of the radius `r` from the moment it is lit at 1350 K by its neighbours, every `dt` seconds.
///
/// The oxygen comes through the still air around the thin fibre and then through the oxide on it, which
/// grows as `dx/dt = k/(2x)`; the slower way counts. The heat leaves by radiation and into the air.
fn life(r: f64, sigma: f64, dt: f64, n: usize) -> Vec<Moment> {
    // Air at 1000 K: conductivity 0.07 W/(m K), ρD = 6e-5 kg/(m s); Nu = Sh = 0.5 for a thin fibre in a
    // slow draught (unverified).
    let film = 0.5 * 0.07 / (2.0 * r);
    let supply = 0.5 * 6e-5 / (2.0 * r) * 1.232f64.ln();
    // Parabolic constant of iron: 3e-11 m²/s at 1000 °C, 170 kJ/mol (order of magnitude, unverified).
    let growth = |t: f64| 3e-11 * (170e3 / 8.314 * (1.0 / 1273.0 - 1.0 / t)).exp();
    let (mut t, mut burnt) = (1350.0f64, 5e-4f64);
    let sub = 40;
    let h = dt / f64::from(sub);
    // Oxygen per area that burns the fibre through.
    let all = 0.5 * r * IRON * OXYGEN;
    (0..n)
        .map(|_| {
            let now = Moment { kelvin: t, burnt };
            for _ in 0..sub {
                let left = 1.0 - burnt;
                // Thickness of the oxide around the core that is left.
                let x = (r * (1.0 - left.sqrt()) * SWELL).max(1e-8);
                let through = growth(t) / (2.0 * x) / SWELL * IRON * OXYGEN;
                let rate = if left < 1e-3 {
                    0.0
                } else {
                    left.sqrt() / (1.0 / supply + 1.0 / through)
                };
                let lost = 0.8 * sigma * (t.powi(4) - 300f64.powi(4)) + film * (t - AIR);
                t += h * (HEAT * rate - lost) / (0.5 * r * IRON * CAPACITY);
                t = t.max(300.0);
                burnt = (burnt + h * rate / all).min(1.0);
            }
            now
        })
        .collect()
}

pub(super) fn build(cx: &Cx) -> Result<Parts, String> {
    let r = 0.5e-6 * cx.get("fibre");
    let speed = cx.get("speed") * 1e-3;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 4_911);
    let sigma = cx.si("const.sigma_SB")?;
    let dt = 0.01;
    let course = life(r, sigma, dt, 1500);
    let (a, b, c) = (0.052, 0.022, 0.036);
    let floor = 0.012;
    let centre = v(0.0, floor + 0.9 * b, 0.0);
    // Lit at the lower right edge.
    let lit = centre + v(0.95 * a, -0.3 * b, 0.3 * c);
    let time = cx.time;
    let (bins, low, wide) = (14usize, 850.0, 75.0);
    let mut fresh = Surf::default();
    let mut dead = Surf::default();
    let mut hot: Vec<Surf> = vec![Surf::default(); bins];
    let fibres = cx.count("fibres") as u32;
    let step = 0.0018;
    let mut power = 0.0;
    for i in 0..fibres {
        let u = |k: u32| rng.uniform_f64(i, 1, k) * 2.0 - 1.0;
        // Start anywhere in the tuft and wander: drawn wool has long fibres that run mostly one way.
        let mut p = loop_point(&rng, i);
        p = v(p.x * a, p.y * b, p.z * c);
        let mut d = v(1.0 * u(0), 0.5 * u(1), 0.7 * u(2)).normalized();
        let n = 24 + (18.0 * (u(3) + 1.0)) as u32;
        let mut path = vec![centre + p];
        for k in 0..n {
            let w = |q: u32| rng.uniform_f64(i, 2 + k, q) * 2.0 - 1.0;
            let bend = v(w(0), w(1), w(2)) * 0.32;
            // Fibres that leave the tuft are bent back into it; a few stray ends stay out.
            let out = v(p.x / a, p.y / b, p.z / c);
            let back = (out.norm() - 1.0).max(0.0) * 0.9;
            d = (d + bend - v(out.x, 1.6 * out.y, out.z) * back).normalized();
            p = p + d * step;
            p.y = p.y.max(-0.86 * b);
            path.push(centre + p);
        }
        // Stretches of the fibre in the same state make one tube.
        let state = |q: V| -> usize {
            let way = (q - lit).norm();
            let uneven = 1.0 + 0.45 * noise(seed + 3, q * 130.0, 3);
            let since = time - way / speed * uneven;
            if since < 0.0 {
                return 0;
            }
            let m = course[((since / dt) as usize).min(course.len() - 1)];
            if m.kelvin < low {
                1
            } else {
                2 + (((m.kelvin - low) / wide) as usize).min(bins - 1)
            }
        };
        let mut from = 0;
        let kinds: Vec<usize> = path
            .windows(2)
            .map(|w| state((w[0] + w[1]) * 0.5))
            .collect();
        for k in 1..=kinds.len() {
            if k < kinds.len() && kinds[k] == kinds[from] {
                continue;
            }
            let piece = &path[from..=k];
            let kind = kinds[from];
            // Oxide makes the fibre thicker.
            let wide_by = if kind == 1 { SWELL.sqrt() } else { 1.0 };
            let tube = Surf::tube(piece, 3, |_| r * wide_by);
            match kind {
                0 => fresh.add(tube),
                1 => dead.add(tube),
                _ => {
                    let t = low + wide * (kind as f64 - 1.5);
                    let long = step * (k - from) as f64;
                    power += 2.0 * PI * r * long * 0.5 * 0.07 / (2.0 * r) * (t - 300.0);
                    hot[kind - 2].add(tube);
                }
            }
            from = k;
        }
    }
    let mut primitives = Vec::new();
    if !fresh.t.is_empty() {
        primitives.push(fresh.with(metal("Fe", 0.25)?)?);
    }
    if !dead.t.is_empty() {
        primitives.push(dead.with(glaze([0.035, 0.038, 0.05], 0.4, 91)?)?);
    }
    let planck = cx.planck()?;
    for (k, s) in hot.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        let t = low + wide * (k as f64 + 0.5);
        let light = rgb::sampled(|l| {
            0.8 * echo_optmat::emission::planck::spectral_radiance(&planck, l, Quantity::new(t))
                .value()
        });
        primitives.push(s.with(matte([0.08; 3]).with_emission_spectrum(light))?);
    }
    // White glazed dish with a low rim.
    let dish = [
        (0.0, 0.0),
        (0.055, 0.0),
        (0.080, 0.010),
        (0.0845, 0.0165),
        (0.0835, 0.0175),
        (0.079, 0.0135),
        (0.058, 0.0062),
        (0.0, 0.0055),
    ];
    primitives.push(Surf::lathe(&dish, 128).round(glaze([0.72, 0.70, 0.66], 0.12, 92)?)?);
    let body = Obstacle::Can([0.0; 3], [0.0, 0.012, 0.0], 0.08);
    Ok(Parts {
        primitives,
        sources: vec![Source {
            place: Place::Column {
                foot: [0.0, floor, 0.0],
                radius: 0.03,
                height: 0.03,
            },
            heat: power,
            vapour: 0.0,
            smoke: [0.0; 2],
        }],
        obstacles: vec![body],
        ..Parts::default()
    })
}

/// Point in the unit ball.
fn loop_point(rng: &Rng, i: u32) -> V {
    let u = |k| rng.uniform_f64(i, 0, k);
    let (z, a, r) = (2.0 * u(0) - 1.0, 2.0 * PI * u(1), u(2).cbrt());
    let s = (1.0 - z * z).sqrt();
    v(s * a.cos(), z, s * a.sin()) * r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Burning iron in air is yellow hot but does not reach the adiabatic 2300 K; a thin fibre is through
    /// within a second or two, a thick wire goes out.
    #[test]
    fn thin_fibres_burn_and_thick_ones_go_out() {
        let peak = |c: &[Moment]| c.iter().map(|m| m.kelvin).fold(0.0, f64::max);
        let thin = life(20e-6, 5.67e-8, 0.01, 400);
        assert!((1300.0..2300.0).contains(&peak(&thin)), "{}", peak(&thin));
        assert!(thin[300].burnt > 0.1, "{}", thin[300].burnt);
        assert!(thin[399].kelvin < AIR + 1.0);
        let thick = life(500e-6, 5.67e-8, 0.01, 1500);
        assert!(thick[1499].burnt < 0.2, "{}", thick[1499].burnt);
    }

    /// Heat of burning a gram of iron to magnetite: 1118 kJ for 3 mol, 6.7 kJ/g.
    #[test]
    fn heat_of_iron() {
        assert!((HEAT * OXYGEN / 6.67e6 - 1.0).abs() < 0.01);
    }
}
