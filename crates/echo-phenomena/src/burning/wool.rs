//! Tuft of steel wool that burns through.
//!
//! Terms: PH-11-012, PH-11-023

use std::f64::consts::PI;

use echo_atmos::air::{Obstacle, Place, Source};
use echo_core::rng::Rng;

use super::flame::{black, evening};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::glaze;
use crate::surfaces::{matte, metal};
use crate::{Cx, Parts, rgb};
use echo_light::integrator::Primitive;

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
    #[cfg_attr(not(test), expect(dead_code))]
    burnt: f64,
}

/// Fibre of the radius `r` from the moment it is lit at 1350 K by its neighbours, every `dt` seconds.
///
/// The oxygen comes through the still air around the thin fibre and then through the oxide on it, which
/// grows as `dx/dt = k/(2x)`; the slower way counts. The heat leaves by radiation and into the air.
fn life(r: f64, oxygen: f64, sigma: f64, dt: f64, n: usize) -> Vec<Moment> {
    // Air at 1000 K: conductivity 0.07 W/(m K), ρD = 6e-5 kg/(m s); Nu = Sh = 0.5 for a thin fibre in a
    // slow draught (unverified).
    let film = 0.5 * 0.07 / (2.0 * r);
    let supply = 0.5 * 6e-5 / (2.0 * r) * oxygen.ln_1p();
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

/// Sparks: drops of melted oxide on their way, seen as short streaks for a shutter of 1/125 s.
fn sparks(cx: &Cx, rng: &Rng, front: &[V]) -> Result<Vec<Primitive>, String> {
    let (count, shutter) = (2u32, 0.008);
    let mut bright = Surf::default();
    let mut dim = Surf::default();
    for i in 0..count.min(front.len() as u32) {
        let u = |k: u32| rng.uniform_f64(i, 2_000 + (cx.time / 0.1) as u32, k);
        let from = front[(u(0) * front.len() as f64) as usize % front.len()];
        let a = 2.0 * PI * u(1);
        // Thrown up at up to a metre per second some hundredths of a second ago.
        let speed = v(0.45 * a.cos(), 0.35 + 0.6 * u(2), 0.45 * a.sin()) * (0.4 + 0.6 * u(3));
        let age = 0.06 * u(4);
        let at = |t: f64| from + speed * t - v(0.0, 0.5 * 9.81 * t * t, 0.0);
        let path: Vec<V> = (0..=4)
            .map(|k| at(age + shutter * f64::from(k) / 4.0))
            .collect();
        let r = 1.5e-5 + 2.0e-5 * u(5);
        let s = Surf::tube(&path, 5, |_| r);
        if u(6) > 0.5 {
            bright.add(s)
        } else {
            dim.add(s)
        }
    }
    let mut out = Vec::new();
    for (s, kelvin) in [(bright, 1750.0), (dim, 1400.0)] {
        if s.t.is_empty() {
            continue;
        }
        let light = black(cx, kelvin)?;
        let light = rgb::sampled(|l| 0.8 * light.eval(l));
        out.push(s.with(matte([0.0; 3]).with_emission_spectrum(light))?);
    }
    Ok(out)
}

/// Half axes of the tuft, m, and the height of the floor of the dish.
const TUFT: V = V {
    x: 0.054,
    y: 0.020,
    z: 0.038,
};
const FLOOR: f64 = 0.0065;

/// Locks of the wool: each is a bundle of fibres that run side by side, as they come off the cutter, and
/// winds through the tuft. The way is random but smooth.
fn lock(rng: &Rng, i: u32, points: usize, step: f64) -> Vec<V> {
    let u = |k: u32| rng.uniform_f64(i, 0, k) * 2.0 - 1.0;
    let a = PI * u(0);
    let r = (0.5 * (u(1) + 1.0)).sqrt();
    let mut p = v(
        TUFT.x * r * a.cos(),
        TUFT.y * 0.85 * u(2),
        TUFT.z * r * a.sin(),
    );
    // Most of the wool is wound around the pad.
    let mut d = v(
        -p.z / TUFT.z + 0.7 * u(3),
        0.25 * u(4),
        p.x / TUFT.x + 0.7 * u(5),
    )
    .normalized();
    let mut turn = V::zero();
    (0..points)
        .map(|k| {
            let at = p;
            let w = |q: u32| rng.uniform_f64(i, 1 + k as u32, q) * 2.0 - 1.0;
            turn = turn * 0.9 + v(w(0), 0.6 * w(1), w(2)) * 0.05;
            let out = v(p.x / TUFT.x, p.y / TUFT.y, p.z / TUFT.z);
            let back = (out.norm() - 0.88).max(0.0) * 0.65;
            d = (d + turn - v(out.x, 1.2 * out.y, out.z) * back).normalized();
            p = p + d * step;
            at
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
    // The fibres take the oxygen from each other: a little less than fresh air (mass share 0.232) outside and a
    // quarter of it inside, in patches by chance (assumed).
    let courses = [0.06, 0.08, 0.09, 0.10, 0.12, 0.16].map(|o| life(r, o, sigma, dt, 1500));
    let peak = courses[4].iter().map(|m| m.kelvin).fold(0.0, f64::max);
    let centre = v(0.0, FLOOR + 0.92 * TUFT.y, 0.0);
    // Lit at the right edge in front.
    let lit = centre + v(0.85 * TUFT.x, 0.0, 0.5 * TUFT.z);
    let time = cx.time;
    let (bins, low, wide) = (14usize, 850.0, 75.0);
    let mut fresh = Surf::default();
    let mut dead = Surf::default();
    let mut hot: Vec<Surf> = vec![Surf::default(); bins];
    let mut front = Vec::new();
    let fibres = cx.count("fibres") as u32;
    let (step, points, each) = (0.0012, 60usize, 40u32);
    let mut power = 0.0;
    let state = |q: V| -> usize {
        let way = (q - lit).norm();
        let uneven = 1.0 + 0.8 * noise(seed + 3, q * 70.0, 2);
        let since = time - way / speed * uneven;
        if since < 0.0 {
            return 0;
        }
        let p = q - centre;
        let deep = 1.0 - v(p.x / TUFT.x, p.y / TUFT.y, p.z / TUFT.z).norm().min(1.0);
        let draught = 3.4 - 3.0 * deep + 4.0 * noise(seed + 9, q * 60.0, 2);
        let course = &courses[draught.clamp(0.0, 5.0) as usize];
        let m = course[((since / dt) as usize).min(course.len() - 1)];
        if m.kelvin < low {
            1
        } else {
            2 + (((m.kelvin - low) / wide) as usize).min(bins - 1)
        }
    };
    let mut guide = Vec::new();
    for i in 0..fibres {
        if i % each == 0 {
            guide = lock(&rng, i / each, points, step);
        }
        let u = |k: u32| rng.uniform_f64(i, 900, k) * 2.0 - 1.0;
        // Place in the lock; some fibres stray from it.
        let stray = 1.0 + 2.5 * u(3).abs().powi(6);
        let off = v(u(0), 0.7 * u(1), u(2)) * (0.0042 * stray);
        let path: Vec<V> = guide
            .iter()
            .enumerate()
            .map(|(k, g)| {
                // The fibres of a lock cross and wave.
                let q = v(k as f64 * 0.08, f64::from(i) * 7.3, 0.0);
                let w = v(
                    noise(seed + 5, q, 2),
                    noise(seed + 6, q, 2),
                    noise(seed + 7, q, 2),
                );
                let mut p = *g + off + w * (0.0036 * stray);
                p.y = p.y.max(-0.86 * TUFT.y + 0.0006 * u(4).abs());
                centre + p
            })
            .collect();
        // Stretches of the fibre in the same state make one tube.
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
            let mut tube = Surf::tube(piece, 3, |_| r * wide_by);
            // The oxide melts at 1650 K, below the peak, and here and there pulls a stretch of the fibre
            // into a bead: `4/3 R³ = r² L` of iron, swollen by the oxygen. How often is by chance.
            if kind > 0 && peak > 1650.0 {
                for q in &piece[1..] {
                    let at = (q.x * 1e6) as i32 as u32;
                    if rng.uniform_f64(i, 901, at) < 0.006 {
                        let long = 0.0012 * (0.3 + 0.9 * rng.uniform_f64(i, 902, at));
                        let bead = (0.75 * r * r * long * SWELL).cbrt();
                        let arc: Vec<(f64, f64)> = (0..=6)
                            .map(|j| {
                                let (s, c) = (PI * f64::from(j) / 6.0).sin_cos();
                                (bead * s, -bead * c)
                            })
                            .collect();
                        let mut ball = Surf::lathe(&arc, 9);
                        ball.map(|p| p + *q);
                        tube.add(ball);
                    }
                }
            }
            match kind {
                0 => fresh.add(tube),
                1 => dead.add(tube),
                _ => {
                    let t = low + wide * (kind as f64 - 1.5);
                    let long = step * (k - from) as f64;
                    power += 2.0 * PI * r * long * 0.5 * 0.07 / (2.0 * r) * (t - 300.0);
                    hot[kind - 2].add(tube);
                    if kind > 5 {
                        front.push(path[from]);
                    }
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
    for (k, s) in hot.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        let t = low + wide * (k as f64 + 0.5);
        let light = black(cx, t)?;
        let light = rgb::sampled(|l| 0.8 * light.eval(l));
        primitives.push(s.with(matte([0.08; 3]).with_emission_spectrum(light))?);
    }
    // Drops of glowing oxide that jump off the front (their number, way and size by chance).
    primitives.extend(sparks(cx, &rng, &front)?);
    primitives.push(evening(cx, 2500.0)?);
    // Dish of spun aluminium with a low rim.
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
    primitives.push(Surf::lathe(&dish, 128).round(metal("Al", 0.28)?)?);
    let body = Obstacle::Can([0.0; 3], [0.0, 0.012, 0.0], 0.08);
    Ok(Parts {
        primitives,
        sources: vec![Source {
            place: Place::Column {
                foot: [0.0, FLOOR, 0.0],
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Burning iron in air is yellow hot but does not reach the adiabatic 2300 K; a thin fibre is through
    /// within a second or two, a thick wire goes out.
    #[test]
    fn thin_fibres_burn_and_thick_ones_go_out() {
        let peak = |c: &[Moment]| c.iter().map(|m| m.kelvin).fold(0.0, f64::max);
        let thin = life(20e-6, 0.232, 5.67e-8, 0.01, 400);
        assert!((1300.0..2300.0).contains(&peak(&thin)), "{}", peak(&thin));
        assert!(thin[300].burnt > 0.1, "{}", thin[300].burnt);
        assert!(thin[399].kelvin < AIR + 1.0);
        let thick = life(500e-6, 0.232, 5.67e-8, 0.01, 1500);
        assert!(thick[1499].burnt < 0.2, "{}", thick[1499].burnt);
    }

    /// Heat of burning a gram of iron to magnetite: 1118 kJ for 3 mol, 6.7 kJ/g.
    #[test]
    fn heat_of_iron() {
        assert!((HEAT * OXYGEN / 6.67e6 - 1.0).abs() < 0.01);
    }
}
