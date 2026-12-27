//! Fire whirl over a burning field.
//!
//! Terms: PH-12-020

use std::f64::consts::PI;

use echo_chem::flame_phenomena::free_vortex_speed;
use echo_core::rng::Rng;
use echo_core::units::Length;

use super::churn::Churn;
use super::field::{burning, dry, embers, lie, sown, straw, wood};
use super::flame::{NOTHING, black, show};
use crate::fields::stretched;
use crate::places::herd;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::leaf;
use crate::surfaces::matte;
use crate::{Cx, Parts, flat, phases, rgb};

/// Length of a flame over a round fire without a whirl, m: `0.235 Q^(2/5) − 1.02 D` with the power in kW
/// (Heskestad 1983).
fn still(kilowatts: f64, d: f64) -> f64 {
    0.235 * kilowatts.powf(0.4) - 1.02 * d
}

/// The whirl: a core that turns like a solid body in a free vortex (Burgers 1948).
#[derive(Clone, Copy)]
struct Whirl {
    /// Circulation, m²/s, radius of the core, m, and speed upwards, m/s.
    around: f64,
    core: f64,
    up: f64,
}

impl Whirl {
    /// Turns per time at the distance `r` from the axis, rad/s.
    fn spin(&self, r: f64) -> f64 {
        let r = r.max(0.02 * self.core);
        let free = free_vortex_speed(self.around, Length::new(r)).map_or(0.0, |u| u.value());
        free / r * (1.0 - (-(r / self.core).powi(2)).exp())
    }

    /// Where the gas now at `(x, z)` and the height `y` was when it left the ground, as an offset from the
    /// axis. Between two heights it has turned by `Ω y/w`: threads of fuel become helices, and since the
    /// inside turns faster they are wound up into sheets.
    fn origin(&self, x: f64, z: f64, y: f64) -> (f64, f64) {
        let (s, c) = (self.spin(x.hypot(z)) * y / self.up).sin_cos();
        (c * x + s * z, c * z - s * x)
    }
}

pub(super) fn build(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x91_31);
    let churn = Churn::new(seed + 17);
    let (power, wide) = (cx.get("power"), 1.3);
    let peak = cx.get("temperature");
    let soot = cx.get("soot") * 1e-6;
    let t = cx.time;
    // A whirl draws in less air than a plume, so the flame is longer: about 2.2 times (experiments give
    // 1.5 to 4 times; unverified).
    let long = 2.2 * still(power, wide);
    let whirl = Whirl {
        around: cx.get("circulation"),
        core: 0.38,
        // Speed on the axis of the flames at the height of a still flame (McCaffrey), held by the core.
        up: super::field::updraught(0.5 * still(power, wide)),
    };
    // The axis leans and winds slowly.
    let axis = |y: f64| {
        let q = |k: f64| 0.11 * y.powf(0.8) * churn.at(v(0.28 * y - 0.5 * t, k, 0.3), 2);
        (q(1.5) + 0.05 * y, q(8.5))
    };
    let radius = |y: f64| {
        let foot = 0.75 * (-(y / 0.35)).exp();
        (0.33 + 0.045 * y) * (1.0 + 0.35 * churn.at(v(0.9 * y - 2.5 * t, 5.5, 2.5), 2)) + foot
    };
    let column = |p: V| {
        let y = p.y - lie(0.0, 0.0);
        if y < 0.0 {
            return NOTHING;
        }
        let (ax, az) = axis(y);
        let (x, z) = (p.x - ax, p.z - az);
        let (a, b) = whirl.origin(x, z, y);
        let rise = (y - whirl.up * t) / 1.5;
        let q = v(a * 4.2, rise, b * 4.2);
        let sway = churn.push(v(q.x * 0.5, rise * 1.3, q.z * 0.5), 2) * (0.05 + 0.02 * y);
        let r = (x + sway.x).hypot(z + sway.z) / radius(y);
        let eddy = churn.at(q, 5);
        let fall = y / long;
        let rich = 1.35 * (1.0 - fall) - 1.15 * r * r + (1.25 + 0.5 * fall) * eddy;
        burning(1.9 * rich, soot, peak - 150.0 * fall)
    };
    let mut volumes = show(
        cx,
        (v(-1.3, 0.0, -1.3), v(1.5, 1.35 * long, 1.3)),
        ((1.35 * long / 0.030) as usize).clamp(60, 360),
        (0.0, 0.0),
        column,
    )?;
    // Low flames on the ground around it lean inwards and along the wind that spirals in.
    let ground = |p: V| {
        let y = p.y - lie(p.x, p.z);
        let r = p.x.hypot(p.z);
        if y < 0.0 || r < 0.6 {
            return NOTHING;
        }
        let (s, c) = (1.1 * y / r.max(0.8)).sin_cos();
        let out = 1.0 + 0.7 * y / r;
        let (x, z) = ((c * p.x + s * p.z) * out, (c * p.z - s * p.x) * out);
        let bed = churn.at(v(x * 0.55, 0.3 * t, z * 0.55), 3);
        let edge = ((r - 3.1) / 0.8).powi(2);
        let tall = 0.95 * (bed + 0.35 - 0.5 * edge.min(4.0)).max(0.0);
        if tall < 0.05 {
            return NOTHING;
        }
        let q = v(x, 0.55 * y - 2.0 * t, z) * 3.6;
        let rich = 1.2 * (1.0 - y / tall) + 1.0 * churn.at(q, 4) - 0.35;
        burning(2.0 * rich, 0.8 * soot, peak - 100.0)
    };
    volumes.extend(show(
        cx,
        (v(-4.4, -0.3, -4.4), v(4.4, 1.5, 4.4)),
        230,
        (0.0, 0.0),
        ground,
    )?);
    // Smoke with fine ash: 1.5 % of the burnt straw (18 MJ/kg; unverified), carried up around the flame.
    let made = power / 18e3 * 0.015 * 1e3 * crate::air::PALE.0;
    let smoke = |p: V| {
        let y = p.y;
        let (ax, az) = axis(y);
        let (x, z) = (p.x - ax, p.z - az);
        let r = x.hypot(z);
        let across = 0.55 + 0.17 * y;
        let (a, b) = whirl.origin(x, z, 0.6 * y);
        let q = v(a, 0.5 * (y - whirl.up * t), b) * (1.6 / (1.0 + 0.10 * y));
        let lump = (0.45 + 1.5 * churn.at(q, 5)).max(0.0);
        made / (whirl.up * PI * across * across)
            * (-(r / across).powi(2)).exp()
            * lump
            * (y / 1.5).min(1.0)
    };
    volumes.push(stretched(
        (v(-5.0, 0.1, -5.0), v(5.5, 15.0, 5.0)),
        [110, 130, 100],
        smoke,
        flat(1.0 - crate::air::PALE.1),
        flat(crate::air::PALE.1),
        phases::hg(0.5)?,
    )?);
    let mut primitives = wood(cx, 30.0, 4.0)?;
    let burnt = |x: f64, z: f64| {
        x.hypot(z) < 4.4 + 1.6 * noise(seed + 5, v(x * 0.35, z * 0.35, 0.0), 3)
            || (z < 0.0 && z > -9.0 && x > 0.0)
    };
    // Field of straw, cut to 30 cm in rows, with loose stalks; black where the fire has been.
    let rows = |u: [f64; 4]| {
        let (r, a) = (26.0 * u[0].sqrt(), 2.0 * PI * u[1]);
        let (x, z) = (r * a.cos(), r * a.sin());
        (((x + 0.3 * z) / 0.24).round() * 0.24 - 0.3 * z, z)
    };
    let standing = sown(&rng, 1, (52_000, 8), |u| {
        let (x, z) = rows(u);
        (!burnt(x, z)).then_some((x, z, 0.8 + 0.4 * u[2]))
    });
    let gone = sown(&rng, 2, (60_000, 8), |u| {
        let (x, z) = rows(u);
        burnt(x, z).then_some((x, z, 0.25 + 0.3 * u[2]))
    });
    let tufts = straw(&rng, 0.33, 1)?;
    primitives.push(herd(tufts.clone(), standing, dry(161)?));
    primitives.push(herd(
        tufts,
        gone,
        leaf(
            &[
                [0.012, 0.011, 0.010],
                [0.03, 0.028, 0.026],
                [0.14, 0.135, 0.13],
            ],
            162,
        )?,
    ));
    let coals: Vec<(V, f64)> = (0..5000u32)
        .filter_map(|i| {
            let u = |k: u32| rng.uniform_f64(i, 5, k);
            let (r, a) = (5.5 * u(0).sqrt(), 2.0 * PI * u(1));
            let (x, z) = (r * a.cos(), r * a.sin());
            let place = noise(seed + 33, v(x * 0.9, z * 0.9, 0.0), 3);
            (burnt(x, z) && u(2) < 0.4 + place).then(|| {
                (
                    v(x, lie(x, z) + 0.012, z),
                    960.0 + 380.0 * u(3) * u(4).sqrt(),
                )
            })
        })
        .collect();
    primitives.extend(embers(cx, &rng, &coals)?);
    // Glowing bits of straw that the whirl throws around, as streaks of 1/250 s.
    let mut bits = Surf::default();
    for i in 0..150u32 {
        let u = |k: u32| rng.uniform_f64(i, 6, k);
        let y = 0.3 + 1.25 * long * u(0);
        let r = radius(y) * (0.9 + 2.6 * u(1) * u(1));
        let fast = whirl.spin(r);
        let (ax, az) = axis(y);
        let path: Vec<V> = (0..=4)
            .map(|k| {
                let s = 0.004 * f64::from(k) / 4.0 + t;
                let a = 2.0 * PI * u(2) + fast * s;
                v(
                    ax + r * a.cos(),
                    y + 0.4 * whirl.up * (s - t),
                    az + r * a.sin(),
                )
            })
            .collect();
        let thick = 0.0012 + 0.0025 * u(3) * u(3);
        bits.add(Surf::tube(&path, 4, |_| thick));
    }
    let light = black(cx, 1250.0)?;
    let light = rgb::sampled(|l| 0.8 * light.eval(l));
    primitives.push(bits.with(matte([0.03; 3]).with_emission_spectrum(light))?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: Whirl = Whirl {
        around: 14.0,
        core: 0.4,
        up: 7.0,
    };

    /// Far away the whirl is a free vortex: the circulation `2π r² Ω` is the same on every circle; inside
    /// it turns like a solid body with `Γ/(2π r_c²)`. The fastest wind stands at 1.1209 core radii.
    #[test]
    fn whirl_is_a_burgers_vortex() {
        for r in [1.5, 4.0] {
            assert!((2.0 * PI * r * r * W.spin(r) / W.around - 1.0).abs() < 1e-5);
        }
        let solid = W.around / (2.0 * PI * W.core * W.core);
        assert!((W.spin(0.01) / solid - 1.0).abs() < 1e-3);
        let wind = |x: f64| W.spin(x * W.core) * x;
        let best = (500..2000)
            .map(|i| f64::from(i) * 1e-3)
            .max_by(|a, b| wind(*a).total_cmp(&wind(*b)))
            .expect("some");
        assert!((best - 1.1209).abs() < 2e-3, "{best}");
    }

    /// Traced back in small steps along the wind, the gas comes from the same place.
    #[test]
    fn gas_comes_along_a_helix() {
        let (mut x, mut z, high) = (0.3, 0.2, 2.0);
        let start = W.origin(x, z, high);
        let n = 200_000;
        let dt = high / W.up / f64::from(n);
        for _ in 0..n {
            let s = W.spin(x.hypot(z));
            (x, z) = (x + s * z * dt, z - s * x * dt);
        }
        assert!((x - start.0).hypot(z - start.1) < 1e-3, "{x} {z} {start:?}");
    }

    /// A pool fire of 1 MW and 1 m has flames of 2.7 m (worked example of the fire handbooks).
    #[test]
    fn still_flame_has_the_known_height() {
        assert!((still(1000.0, 1.0) - 2.7).abs() < 0.05);
    }
}
