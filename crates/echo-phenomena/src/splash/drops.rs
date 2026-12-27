//! Single drops: the crown of an impact, two drops that merge, drops on their own vapour, and a rope of
//! honey.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Quantity};
use echo_fluid::capillary::{Liquid, sessile::sessile_drop};
use echo_fluid::drops_and_spray::{coalesced_radius, impact_weber, inertial_neck_radius};
use echo_light::integrator::Primitive;
use rayon::prelude::*;

use super::tools::{blend, iso, light_pad, liquid, plain_water, rod, text, tint};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{coat, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb, stuff};

/// Whole milk at 20 °C: density, surface tension (values from handbooks, unverified).
const MILK: (f64, f64) = (1030.0, 0.047);

/// Crown on a thin layer after the impact of a drop: kinematic jump of Yarin & Weiss (1995, *J. Fluid
/// Mech.* 283, 141) with a thin sheet that flies freely and a rim that surface tension pulls back.
struct Crown {
    /// Drop: diameter, speed.
    drop: f64,
    speed: f64,
    /// Layer.
    film: f64,
    density: f64,
    tension: f64,
    gravity: f64,
}

/// Rim of the crown at one time.
struct Rim {
    r: f64,
    y: f64,
    /// Thickness of the rim, m.
    radius: f64,
}

impl Crown {
    /// Time after which the jump has left the drop, s.
    fn start(&self) -> f64 {
        0.25 * self.drop / self.speed
    }

    /// Foot of the crown: `(2/3)^(1/4) √V D^(3/4) h^(-1/4) √t`.
    fn foot(&self, t: f64) -> f64 {
        (2.0f64 / 3.0).powf(0.25) * self.speed.sqrt() * self.drop.powf(0.75) / self.film.powf(0.25)
            * t.max(0.0).sqrt()
    }

    /// Speeds outwards and upwards of the liquid that leaves the foot at `s`, and its volume per second
    /// and metre of the foot. Inside of the jump the liquid of the drop runs with `r/t`, twice as fast as
    /// the jump; mass, momentum and energy of the two layers that meet go into the sheet.
    fn sheet(&self, s: f64) -> (f64, f64, f64) {
        let r = self.foot(s);
        let jump = 0.5 * r / s;
        let inner = self.drop.powi(3) / (6.0 * r * r);
        let share = inner / (inner + self.film);
        let out = 2.0 * jump * share;
        let up = 2.0 * jump * (share * (1.0 - share)).sqrt();
        (out, up, (inner + self.film) * jump)
    }

    /// Where the liquid that left at `s` is at `t`.
    fn place(&self, s: f64, t: f64) -> (f64, f64) {
        let (out, up, _) = self.sheet(s);
        let a = t - s;
        (self.foot(s) + out * a, up * a - 0.5 * self.gravity * a * a)
    }

    /// Sheet from the rim to the foot as points `(r, y, half thickness)`, and the rim.
    fn at(&self, t: f64) -> (Vec<[f64; 3]>, Rim) {
        let s0 = self.start();
        let thick = |s: f64| {
            let e = 1e-3 * (t - s0).max(1e-6);
            let (a, b) = (self.place(s, t), self.place((s - e).max(0.5 * s0), t));
            let long = (a.0 - b.0).hypot(a.1 - b.1) / (s - (s - e).max(0.5 * s0)).max(1e-12);
            // Volume between two times is spread over a longer and wider belt.
            let (_, _, q) = self.sheet(s);
            (
                q * self.foot(s) / (a.0.max(1e-6) * long.max(1e-6)),
                long.max(1e-6),
            )
        };
        // The edge runs back into the sheet with the speed of Taylor and Culick.
        let (mut s, mut volume) = (s0, 0.0);
        let steps = 400;
        let dt = (t - s0).max(0.0) / f64::from(steps);
        for i in 0..steps {
            let now = s0 + (f64::from(i) + 0.5) * dt;
            if now <= s + 1e-9 {
                continue;
            }
            let e = 1e-3 * (now - s0).max(1e-6);
            let (a, b) = (self.place(s, now), self.place(s + e, now));
            let long = ((a.0 - b.0).hypot(a.1 - b.1) / e).max(1e-6);
            let (_, _, q) = self.sheet(s);
            let d = q * self.foot(s) / (a.0 * long);
            let back = (2.0 * self.tension / (self.density * d)).sqrt() / long * dt;
            let back = back.min(0.5 * (now - s));
            volume += q * 2.0 * PI * self.foot(s) * back;
            s += back;
        }
        let (r, y) = self.place(s, t);
        let radius = (volume / (2.0 * PI * PI * r.max(1e-6))).sqrt();
        let n = 40;
        let points = (0..=n)
            .map(|i| {
                let q = s + (t - s) * f64::from(i) / f64::from(n);
                let (r, y) = self.place(q, t);
                [r, y, 0.5 * thick(q).0]
            })
            .collect();
        (points, Rim { r, y, radius })
    }
}

fn crown(cx: &Cx) -> Result<Parts, String> {
    let (density, tension) = MILK;
    let c = Crown {
        drop: 1e-3 * cx.get("drop"),
        speed: (2.0 * cx.si("env.planet.surface_gravity")? * cx.get("fall")).sqrt(),
        film: 1e-3 * cx.get("film"),
        density,
        tension,
        gravity: cx.si("env.planet.surface_gravity")?,
    };
    let we = impact_weber(density, c.speed, c.drop, tension).map_err(text)?;
    // Whether a crown throws off drops: Cossali et al. (1997), We Oh^(-0.4) > 2100 + 5880 δ^1.44.
    let oh = 2.0e-3 / (density * tension * c.drop).sqrt();
    let splashes = we * oh.powf(-0.4) > 2100.0 + 5880.0 * (c.film / c.drop).powf(1.44);
    let touch = 0.003;
    let t = cx.time - touch;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xC209);
    let floor = 0.004;
    let level = floor + c.film;
    let (points, rim) = c.at(t.max(1.05 * c.start()));
    let flying = t > 1.5 * c.start();
    // Beads of the rim: the wave that grows fastest on a round thread, 9.01 radii (Rayleigh), when the rim
    // has just formed.
    let formed = 0.18 * c.film.max(1e-3) / 1e-3 * 1e-2;
    let (_, young) = c.at(formed);
    let count = (2.0 * PI * young.r / (9.01 * young.radius))
        .round()
        .clamp(8.0, 60.0);
    // Each finger keeps the speed that the rim had then, while tension holds the rim back.
    let speed = {
        let e = 2e-4;
        let (_, a) = c.at(formed - e);
        let (_, b) = c.at(formed + e);
        ((b.r - a.r) / (2.0 * e), (b.y - a.y) / (2.0 * e))
    };
    struct Finger {
        angle: f64,
        tip: V,
        root: V,
        thick: f64,
    }
    let round = |a: f64, r: f64, y: f64| v(r * a.cos(), y, r * a.sin());
    // The rim is not level: it dips between the fingers and wavers with the drop's own unevenness.
    let waver = |a: f64| 1.0 + 0.07 * noise(seed, v(1.4 * a.cos(), 1.4 * a.sin(), 0.0), 3);
    let mut fingers = Vec::new();
    let mut beads: Vec<(V, f64)> = Vec::new();
    if flying {
        for i in 0..count as u32 {
            let u = |k| rng.uniform_f64(i, 0, k);
            let angle = 2.0 * PI * (f64::from(i) + 0.5 * (u(0) - 0.5)) / count;
            let vary = 0.75 + 0.5 * u(1);
            let age = (t - formed).max(0.0);
            let far = (
                young.r + speed.0 * age,
                young.y + speed.1 * age - 0.5 * c.gravity * age * age,
            );
            let long = ((far.0 - rim.r).hypot(far.1 - rim.y) * vary).max(0.0);
            let out = {
                let d = (far.0 - rim.r, far.1 - rim.y);
                let n = d.0.hypot(d.1).max(1e-9);
                (d.0 / n, d.1 / n)
            };
            let thick = rim.radius * (0.75 + 0.35 * u(2));
            // A finger longer than about ten radii sheds its end as drops.
            let most = (7.0 + 5.0 * u(3)) * thick;
            let kept = long.min(most);
            let w = waver(angle);
            let root = round(angle, rim.r * w, level + rim.y * w);
            let to = |s: f64| {
                round(
                    angle + 0.02 * (u(4) - 0.5),
                    rim.r * w + s * out.0,
                    level + rim.y * w + s * out.1,
                )
            };
            fingers.push(Finger {
                angle,
                tip: to(kept),
                root,
                thick,
            });
            if splashes {
                let mut s = most + 3.5 * thick;
                let mut k = 5;
                while s < long + 2.0 * thick && k < 9 {
                    let a = thick * (1.2 + 0.7 * u(k));
                    beads.push((to(s + 2.0 * thick * u(k + 4)), a));
                    s += (6.5 + 4.0 * u(k + 8)) * thick;
                    k += 1;
                }
            }
        }
    }
    let wide = 1.25 * rim.r.max(c.drop) + 0.004;
    let high = level + rim.y.max(0.0) * 1.2 + 14.0 * rim.radius + 0.003;
    // Sheet: distance to its outline, looked up by height and radius.
    let sheet = |r: f64, y: f64| {
        let mut best = -1.0f64;
        for w in points.windows(2) {
            let (a, b) = (w[0], w[1]);
            let d = [b[0] - a[0], b[1] - a[1]];
            let l = (d[0] * d[0] + d[1] * d[1]).max(1e-18);
            let s = (((r - a[0]) * d[0] + (y - a[1]) * d[1]) / l).clamp(0.0, 1.0);
            let far = (r - a[0] - d[0] * s).hypot(y - a[1] - d[1] * s);
            best = best.max((a[2] + (b[2] - a[2]) * s).max(1.1e-4) - far);
        }
        best
    };
    let foot = c.foot(t.max(0.0));
    let body = |p: V| {
        let r = p.x.hypot(p.z);
        // The layer: thin where the drop has swept it away.
        let swept = if t > 0.0 {
            let inner = (c.drop.powi(3) / (6.0 * foot.max(c.drop) * foot.max(c.drop))).min(c.film);
            let x = ((foot - r) / (0.25 * foot + 1e-4)).clamp(0.0, 1.0);
            (c.film - inner.max(0.25 * c.film)) * x * x * (3.0 - 2.0 * x)
        } else {
            0.0
        };
        let mut d = level - swept - p.y;
        if t < c.drop / c.speed {
            let at = level + 0.5 * c.drop - c.speed * t;
            d = blend(d, 0.5 * c.drop - (p - v(0.0, at, 0.0)).norm(), 3e-4);
        }
        if flying && p.y > level - 0.002 && r > 0.5 * foot {
            let a = p.z.atan2(p.x);
            let w = waver(a);
            d = blend(d, sheet(r / w, (p.y - level) / w), 1.2e-3);
            if (p.y - level) > 0.4 * rim.y {
                let near = rim.radius - (r - rim.r * w).hypot(p.y - level - rim.y * w);
                d = blend(d, near, 0.8 * rim.radius);
                for f in &fingers {
                    let mut turn = (a - f.angle).abs() % (2.0 * PI);
                    turn = turn.min(2.0 * PI - turn);
                    if turn * r < 9.0 * f.thick {
                        d = blend(
                            d,
                            rod(p, f.root, f.tip, 1.25 * f.thick, 0.7 * f.thick),
                            1.6 * f.thick,
                        );
                        d = blend(d, 1.15 * f.thick - (p - f.tip).norm(), 0.5 * f.thick);
                    }
                }
            }
        }
        d.min(p.y - (floor - 0.0015))
    };
    let lo = v(-wide, floor - 0.0022, -wide);
    let hi = v(
        wide,
        high.max(level + 1.2 * c.drop - c.speed * t.min(0.0)),
        wide,
    );
    let mut milk = iso(lo, hi, cx.get("grain") * 1e-3, |p| {
        // Ends inside of the box; the rest of the layer goes on from there.
        body(p).min(wide - 3e-4 - p.x.hypot(p.z))
    });
    let dish = 0.062;
    milk.add(Surf::grid(160, 40, true, |a, b| {
        let r = (wide - 4e-4) + (dish - wide + 4e-4) * (1.0 - b);
        // Ring waves around the foot are left out; the layer creeps up at the wall of the dish.
        let creep = 1.2e-3 * (-(dish - r) / 1.5e-3).exp();
        round(-2.0 * PI * a, r, level + creep)
    }));
    let white = rgb::sampled(|l| {
        // Thick milk: white, a little less in the blue where fat and riboflavin absorb.
        0.9 - 0.10 * (-(l.value() * 1e9 - 430.0).max(0.0) / 45.0).exp()
    });
    let m = coat(white, "water", Vec::new(), 0.0)?;
    let mut drops = Surf::default();
    for (at, a) in &beads {
        if at.y > level + a {
            let mut b = Surf::lathe(
                &(0..=16)
                    .map(|i| {
                        let (s, c) = (PI * (f64::from(i) / 16.0 - 0.5)).sin_cos();
                        (if i % 16 == 0 { 0.0 } else { a * c }, a * s)
                    })
                    .collect::<Vec<_>>(),
                24,
            );
            b.map(|p| p + *at);
            drops.add(b);
        }
    }
    let plate = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.045, 0.0),
            (0.052, 0.0015),
            (dish + 0.004, 0.0105),
            (dish + 0.0045, 0.012),
            (dish + 0.003, 0.0125),
            (dish, 0.0105),
            (dish - 0.002, floor),
            (0.0, floor),
        ],
        160,
    );
    let mut parts = vec![
        milk.round(m.clone())?,
        plate.round(stuff::glaze([0.42, 0.03, 0.02], 0.06, 811)?)?,
    ];
    if !drops.t.is_empty() {
        parts.push(drops.round(m)?);
    }
    Ok(parts.into())
}

/// Two equal drops that run together, seen along their axis: half length and waist of the body.
///
/// The outline is the inverse of an ellipse, `ρ² = L² cos²φ + w² sin²φ`: two balls that touch for `w = 0`
/// and one ball for `w = L`. Hopper (1984) found it for a viscous thread; here it only interpolates, while
/// the waist follows the law of the inertial neck and then the slowest swing of a drop.
struct Merging {
    radius: f64,
    density: f64,
    tension: f64,
    viscosity: f64,
}

impl Merging {
    /// Length that gives the volume of both drops for the ratio `q = w / L`.
    fn length(&self, q: f64) -> f64 {
        // Volume of the turned outline over L³.
        let n = 400;
        let v: f64 = (0..n)
            .map(|i| {
                let a = PI * (f64::from(i) + 0.5) / f64::from(n);
                let rho = (a.cos().powi(2) + (q * a.sin()).powi(2)).sqrt();
                2.0 * PI / 3.0 * rho.powi(3) * a.sin() * PI / f64::from(n)
            })
            .sum();
        (8.0 / 3.0 * PI * self.radius.powi(3) / v).cbrt()
    }

    /// Ratio of the waist to the half length at `t`.
    fn ratio(&self, t: f64) -> Result<f64, String> {
        if t <= 0.0 {
            return Ok(0.0);
        }
        let neck = |t: f64| {
            // Coefficient 1.1 for low viscosity (Aarts et al. 2005, unverified).
            inertial_neck_radius(self.tension, self.density, self.radius, t, 1.1).map_err(text)
        };
        let one = coalesced_radius(self.radius, self.radius).map_err(text)?;
        let q = |t: f64| {
            Ok::<f64, String>(
                neck(t)?
                    / (2.0 * self.radius + (one - 2.0 * self.radius) * (neck(t)? / one).min(1.0)),
            )
        };
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if q(mid)? < 1.0 { lo = mid } else { hi = mid }
        }
        if t < lo {
            return q(t);
        }
        // Rayleigh's swing ω² = 8σ/(ρR³), damped by 5ν/R².
        let omega = (8.0 * self.tension / (self.density * one.powi(3))).sqrt();
        let slow = 5.0 * self.viscosity / (self.density * one * one);
        let slope = (q(lo)? - q(0.98 * lo)?) / (0.02 * lo);
        let a = t - lo;
        // A strong swing is not linear: held to a flat drop of half the height.
        let swing = (slope / omega).min(0.55);
        Ok(1.0 + swing * (-slow * a).exp() * (omega * a).sin())
    }
}

fn merge(cx: &Cx) -> Result<Parts, String> {
    let m = Merging {
        radius: 0.5e-3 * cx.get("drop"),
        density: cx.si("fluid.existing_s05_b.water_density")?,
        tension: cx.si("fluid.existing_s05_b.surface_tension")?,
        viscosity: 1.0e-3,
    };
    let touch = 0.002;
    let t = cx.time - touch;
    let q = m.ratio(t)?;
    let long = m.length(q);
    let leaf = 2.5e-4;
    let flat = 0.012;
    let one = coalesced_radius(m.radius, m.radius).map_err(text)?;
    // The balls lie on the hairs of the leaf, slightly pressed flat by their weight: the foot of a ball of
    // radius a that bends by its weight is about a²/(√3 l) wide, l the capillary length (Mahadevan &
    // Pomeau 1999).
    let l2 = m.tension / (m.density * cx.si("env.planet.surface_gravity")?);
    let ball = |rho: &dyn Fn(f64) -> f64, half: f64, at: V| {
        let press = half * half * half / (6.0 * l2);
        let mut s = Surf::grid(96, 110, true, |a, b| {
            let phi = PI * (1.0 - b);
            let r = if b == 0.0 || b == 1.0 {
                0.0
            } else {
                rho(phi) * phi.sin()
            };
            let (s, c) = (2.0 * PI * a).sin_cos();
            v(rho(phi) * phi.cos(), r * c, -r * s)
        });
        s.map(|p| at + v(p.x, (p.y + half - press).max(0.0), p.z));
        s
    };
    let rho = |phi: f64| long * (phi.cos().powi(2) + (q * phi.sin()).powi(2)).sqrt();
    // Highest point of the body above its axis.
    let top = (0..=200)
        .map(|i| {
            let phi = PI * f64::from(i) / 200.0;
            rho(phi) * phi.sin()
        })
        .fold(0.0, f64::max);
    let base = flat + leaf;
    let mut water = if t > 0.0 {
        ball(&rho, top, v(0.0, base, 0.0))
    } else {
        let apart = m.radius * (1.0 - 25.0 * t);
        let r = m.radius;
        let mut s = ball(&|_| r, r, v(-apart, base, 0.0));
        s.add(ball(&|_| r, r, v(apart, base, 0.0)));
        s
    };
    // Other drops that lie still.
    let rng = Rng::new(cx.count("seed") as u64, 0x3E6E);
    let mut placed: Vec<(f64, f64, f64)> = vec![(0.0, 0.0, 2.6 * one)];
    for i in 0..600u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let r = m.radius * 0.95 * (0.12f64).powf(u(0));
        let (x, z) = (0.034 * (u(1) - 0.5), 0.034 * (u(2) - 0.5));
        if placed.len() > 34
            || placed
                .iter()
                .any(|p| (p.0 - x).hypot(p.1 - z) < p.2 + 1.3 * r)
        {
            continue;
        }
        placed.push((x, z, r));
        water.add(ball(&|_| r, r, v(x, base, z)));
    }
    let seed = 0x1EAF;
    let shape = |x: f64, z: f64| {
        // Lotus leaf: level in the middle, veins that run out from it, a wavy rim.
        let r = x.hypot(z);
        let a = z.atan2(x + 0.05);
        let vein = (a * 11.0).sin().abs();
        let far = ((r - 0.02) / 0.06).max(0.0);
        flat - 2.6e-4 * (1.0 - vein).powi(6) * (r / 0.02).min(1.0)
            + 0.012 * far * far * (1.0 + noise(seed, v(3.0 * a.cos(), 3.0 * a.sin(), 0.0), 2))
    };
    let sheet = Surf::grid(480, 110, true, |a, b| {
        let r = 0.085
            * (1.0 - b)
            * (1.0
                + 0.05
                    * noise(
                        seed + 1,
                        v(2.0 * (2.0 * PI * a).cos(), 2.0 * (2.0 * PI * a).sin(), 0.0),
                        3,
                    ));
        let (s, c) = (2.0 * PI * a).sin_cos();
        let (x, z) = (r * c, -r * s);
        v(x, shape(x, z), z)
    });
    let mut stalk = Surf::tube(
        &[
            v(0.0, -0.05, 0.0),
            v(0.002, 0.004, 0.0),
            v(0.0, flat - 6e-4, 0.0),
        ],
        16,
        |_| 0.0022,
    );
    stalk.map(|p| p);
    Ok(vec![
        water.round(plain_water()?)?,
        sheet.round(stuff::leaf(
            &[
                [0.03, 0.085, 0.022],
                [0.05, 0.13, 0.03],
                [0.085, 0.19, 0.045],
            ],
            812,
        )?)?,
        stalk.round(stuff::foliage(813)?)?,
    ]
    .into())
}

/// Vapour under a drop on a hot plate: thickness (m) for a drop of the radius `r`, from the balance of the
/// vapour made under it and pushed out by its weight (Biance, Clanet & Quéré 2003, *Phys. Fluids* 15,
/// 1632): `e⁴ = 3 λ ΔT η r² / (L ρ_v ρ_l g l)`.
struct Vapour {
    /// Conductivity, viscosity, density of steam near 160 °C and the heat of vaporisation (steam
    /// tables, rounded, unverified).
    hot: f64,
    density: f64,
    gravity: f64,
    length: f64,
}

const STEAM: (f64, f64, f64, f64) = (0.031, 1.45e-5, 0.52, 2.257e6);

impl Vapour {
    /// Radius of the flat foot of a drop of the radius `r`. A puddle stands on all of itself; a small ball on
    /// so much that the pressure `2σ/r` in it carries its weight: `√(2/3) r²/l`.
    fn foot(&self, r: f64) -> f64 {
        (r * r / self.length * (2f64 / 3.0).sqrt()).min(r)
    }

    /// Thickness of the film under a drop of the radius `r`: steam given off at the rate `k ΔT / (L ρᵥ e)`
    /// flows out below the foot `f` and holds the mean pressure `3 η v f² / 2 e³`, which is that in the drop,
    /// `2 ρ g l` in a puddle and `2 ρ g l² / r` in a ball (Biance et al. 2003).
    fn film(&self, r: f64) -> f64 {
        let (k, eta, rho, latent) = STEAM;
        let pressure = 2.0 * self.density * self.gravity * self.length * (self.length / r).max(1.0);
        (1.5 * k * self.hot * eta * self.foot(r).powi(2) / (latent * rho * pressure)).powf(0.25)
    }

    /// Radius after `t` seconds of a puddle that starts with `r`.
    fn radius(&self, mut r: f64, t: f64) -> f64 {
        let (k, _, _, latent) = STEAM;
        let steps = 400;
        let dt = t / f64::from(steps);
        for _ in 0..steps {
            // Puddles are two capillary lengths thick; small drops are balls.
            let puddle = r > 1.5 * self.length;
            let high = if puddle {
                2.0 * self.length
            } else {
                4.0 / 3.0 * r
            };
            let foot = self.foot(r);
            let lost = k * self.hot * PI * foot * foot / (self.film(r) * latent);
            let grow = if puddle { 2.0 } else { 3.0 } * PI * r * high * self.density;
            r = (r - lost / grow * dt).max(2e-4);
        }
        r
    }
}

fn leidenfrost(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    // Water at 100 °C: density 958 kg/m³, surface tension 0.0589 N/m (IAPWS).
    let (density, tension) = (958.0, 0.0589);
    let plate = cx.get("plate");
    // The film holds above about 190 °C on smooth steel (150 to 220 °C are found; unverified).
    let holds = plate >= 100.0 + 90.0 * cx.si("fluid.phase_change.leidenfrost_superheat_scale")?;
    let l = (tension / (density * g)).sqrt();
    let vapour = Vapour {
        hot: plate - 100.0,
        density,
        gravity: g,
        length: l,
    };
    let water = Liquid::new(
        Quantity::new(tension),
        Density::new(density),
        Acceleration::new(g),
    );
    let floor = 0.006;
    // The pan is hollow by a few millimetres; drops glide in it without friction like a pendulum.
    let (bottom, hollow) = (0.115, 0.0025);
    let curve = 0.5 * bottom * bottom / hollow;
    let bowl = |r: f64| floor + 0.5 * r * r / curve;
    let omega = (g / curve).sqrt();
    let rng = Rng::new(cx.count("seed") as u64, 0x1E1D);
    let mut drops = Surf::default();
    // Contact angle 180° on vapour. Below the Leidenfrost point water wets the steel and boils.
    let angle: f64 = if holds { 178.0 } else { 40.0 };
    // Widest radius of drops of some volumes.
    let sizes = (0..14)
        .into_par_iter()
        .map(|i| {
            let volume = 1e-11 * (1.2e6f64).powf(f64::from(i) / 13.0);
            sessile_drop(
                &water,
                Quantity::new(angle.to_radians()),
                Quantity::new(volume),
            )
            .map(|d| {
                (
                    d.profile.iter().map(|p| p.0.value()).fold(0.0, f64::max),
                    volume,
                )
            })
            .map_err(text)
        })
        .collect::<Result<Vec<(f64, f64)>, String>>()?;
    let mut placed: Vec<(f64, f64, f64)> = Vec::new();
    let biggest = 1e-3 * cx.get("drop");
    for i in 0..400u32 {
        if placed.len() >= cx.count("count") {
            break;
        }
        let u = |k| rng.uniform_f64(i, 0, k);
        let first = if i == 0 {
            biggest
        } else {
            biggest * (0.09f64).powf(u(0))
        };
        // All swing with the same period about the middle, so their distances from each other turn rigidly.
        let (a, q) = if i == 0 {
            (0.022, 0.6)
        } else {
            (0.095 * u(1).sqrt(), 2.0 * PI * u(2))
        };
        let (x0, z0) = (a * q.cos(), a * q.sin());
        if placed
            .iter()
            .any(|p| (p.0 - x0).hypot(p.1 - z0) < 1.25 * (p.2 + first))
        {
            continue;
        }
        placed.push((x0, z0, first));
        let r = if holds {
            vapour.radius(first, cx.time)
        } else {
            first
        };
        let (s, c) = if holds {
            (omega * cx.time).sin_cos()
        } else {
            (0.0, 1.0)
        };
        let (x, z) = (x0 * c - z0 * s, x0 * s + z0 * c);
        let k = sizes.partition_point(|s| s.0 < r).clamp(1, sizes.len() - 1);
        let (p, q) = (sizes[k - 1], sizes[k]);
        let volume = (p.1.ln() + (q.1 / p.1).ln() * (r / p.0).ln() / (q.0 / p.0).ln()).exp();
        let shape = sessile_drop(
            &water,
            Quantity::new(angle.to_radians()),
            Quantity::new(volume),
        )
        .map_err(text)?;
        let high = shape.height.value();
        let every = (shape.profile.len() / 60).max(1);
        let mut p: Vec<(f64, f64)> = shape
            .profile
            .iter()
            .step_by(every)
            .map(|(r, z)| (r.value(), z.value() + high))
            .collect();
        let foot = shape.contact_radius.value();
        p.push((foot, 0.0));
        p.reverse();
        let mut outline = vec![(0.0, 0.0)];
        outline.extend(p);
        if let Some(tip) = outline.last_mut() {
            tip.0 = 0.0;
        }
        let mut drop = Surf::lathe(&outline, 144);
        // Large puddles pulse as stars: ω² = n (n² − 1) σ / (ρ r³), Rayleigh for a flat drop.
        let n = if r > 2.4 * l {
            5.0
        } else if r > 1.4 * l {
            3.0
        } else {
            0.0
        };
        let sway = if n > 0.0 && holds {
            let w = (n * (n * n - 1.0) * tension / (density * r.powi(3))).sqrt();
            0.07 * (w * cx.time + 2.0 * PI * u(3)).cos()
        } else {
            0.0
        };
        let up = bowl(x.hypot(z)) + if holds { vapour.film(r) } else { 2e-5 };
        drop.map(|p| {
            let a = p.z.atan2(p.x);
            let k = 1.0 + sway * (n * a).cos() * (p.x.hypot(p.z) / r).min(1.0);
            v(p.x * k + x, p.y + up, p.z * k + z)
        });
        drops.add(drop);
    }
    // Pan of steel with a rolled rim and a handle.
    let wall = 0.0022;
    let mut inside: Vec<(f64, f64)> = (0..=24)
        .map(|i| {
            let r = bottom * f64::from(i) / 24.0;
            (r, bowl(r))
        })
        .collect();
    for i in 1..=10 {
        let q = f64::from(i) / 10.0;
        inside.push((
            bottom + 0.030 * q.powf(0.75),
            bowl(bottom) + 0.042 * q.powf(1.6),
        ));
    }
    let (er, ey) = inside[inside.len() - 1];
    let mut outline = vec![(0.0, 0.0), (bottom + 0.002, 0.0), (bottom + 0.008, 0.003)];
    for &(r, y) in inside.iter().skip(27) {
        outline.push((r + wall, y - 0.3 * wall));
    }
    outline.push((er + 1.8 * wall, ey + 0.2 * wall));
    outline.push((er + 1.2 * wall, ey + 0.9 * wall));
    outline.extend(inside.into_iter().rev());
    let mut pan = Surf::lathe(&outline, 200);
    let path: Vec<V> = (0..=20)
        .map(|i| {
            let q = f64::from(i) / 20.0;
            let d = er - 0.001 + 0.17 * q;
            v(-0.35 * d, ey - 0.012 + 0.03 * q - 0.012 * q * q, -0.937 * d)
        })
        .collect();
    let mut handle = Surf::tube(&path, 24, |i| 0.0095 + 0.004 * (i as f64 / 20.0));
    handle.map(|p| v(p.x, p.y, p.z));
    pan.add(handle);
    Ok(vec![
        // Brushed stainless steel: its skin is chromium.
        pan.round(metal("Cr", 0.24)?)?,
        // Lamp of the hood.
        light_pad(v(-0.26, 0.42, -0.26), v(0.26, 0.428, 0.16))?,
        drops.round(plain_water()?)?,
    ]
    .into())
}

/// Thread of a viscous liquid that falls and coils: `(height below the mouth, radius)` and the speed at the
/// foot. Steady stretching `3ν (U'/U)' = U' − g/U` from the mouth down, with no pull at the foot.
fn thread(nu: f64, g: f64, flow: f64, mouth: f64, fall: f64) -> Vec<(f64, f64)> {
    let first = flow / (PI * mouth * mouth);
    let n = 1500;
    let ds = fall / f64::from(n);
    // `w = U'/U`; the end pull is `3 ν U w = 0`.
    let run = |w0: f64| {
        let (mut u, mut w) = (first, w0);
        let mut path = vec![(0.0, u)];
        for i in 0..n {
            let rate = |u: f64, w: f64| (u * w, (u * w - g / u) / (3.0 * nu));
            let a = rate(u, w);
            let b = rate(u + 0.5 * ds * a.0, w + 0.5 * ds * a.1);
            u = (u + ds * b.0).max(0.2 * first);
            w += ds * b.1;
            if !(w.is_finite() && u < 1e3) {
                return (path, 1.0);
            }
            path.push((ds * f64::from(i + 1), u));
        }
        (path, w)
    };
    let (mut lo, mut hi) = (0.0, 1e4);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if run(mid).1 > 0.0 { hi = mid } else { lo = mid }
    }
    run(lo)
        .0
        .into_iter()
        .map(|(s, u)| (s, (flow / (PI * u)).sqrt()))
        .collect()
}

/// Radius of the coils: the force that bends the thread, `ν a² U / R⁴`, balances its weight and the force
/// that turns it, `g + U² / R` (regimes of Ribe 2004, *Proc. R. Soc. A* 460, 3223, without their factors
/// of order one).
fn coil_radius(nu: f64, g: f64, a: f64, u: f64) -> f64 {
    let (mut lo, mut hi) = (1e-6, 1.0);
    for _ in 0..80 {
        let r: f64 = 0.5 * (lo + hi);
        if nu * a * a * u / r.powi(4) > g + u * u / r {
            lo = r
        } else {
            hi = r
        }
    }
    // The thread cannot pass through itself.
    lo.max(1.05 * a)
}

fn honey(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    // Honey at 20 °C: 1420 kg/m³ and 10 to 50 Pa s, less when warm (unverified).
    let density = 1420.0;
    let nu = cx.get("viscosity") / density;
    let flow = 1e-6 * cx.get("flow");
    let fall = 1e-2 * cx.get("fall");
    let mouth = 3.2e-3;
    let path = thread(nu, g, flow, mouth, fall);
    let a = path.last().map_or(1e-3, |p| p.1);
    let u = flow / (PI * a * a);
    let radius = coil_radius(nu, g, a, u);
    let turn = u / radius;
    let clock = cx.time + cx.get("poured");
    // Pool: a heap that spreads under its weight, Huppert (1982) for an even supply.
    let spread = 0.715 * (g * flow.powi(3) / (3.0 * nu)).powf(0.125) * clock.sqrt();
    let deep = flow * clock / (PI * spread * spread) * 4.0 / 3.0;
    let floor = 0.0065;
    let heap = |r: f64| {
        let q = (r / spread).min(1.0);
        deep * (1.0 - q * q).cbrt()
    };
    let period = 2.0 * PI / turn;
    let steps = 26;
    // Coils stand on each other. The column yields under its own weight with the rate `g d / 3ν` at the depth
    // `d`, so that a layer sinks as `d = H tanh(w t / H)`, `H = √(6 ν w / g)`, and grows wider as it thins.
    let w = 2.0 * a / period;
    let whole = (6.0 * nu * w / g).sqrt().min(0.4 * fall);
    let turns = (1.8 * whole / w).min(clock) / period;
    let top = floor + heap(0.0) + whole;
    let mut coil: Vec<(V, f64)> = Vec::new();
    for i in 0..=(turns * f64::from(steps)) as usize {
        let age = i as f64 * period / f64::from(steps);
        let q = turn * (clock - age);
        let deep = (w * age / whole).tanh();
        let wider = (1.0 - deep * deep).max(0.2).sqrt().recip();
        let wide = radius * wider;
        coil.push((
            v(wide * q.cos(), top - a - whole * deep, wide * q.sin()),
            a * wider.sqrt(),
        ));
    }
    // The thread bends over into the newest turn.
    let start = coil[0].0;
    let hang: Vec<(V, f64)> = path
        .iter()
        .rev()
        .step_by(12)
        .map(|&(s, r)| {
            let up = fall - s;
            let bend = (-(up / (3.5 * radius)).powi(2)).exp();
            (v(start.x * bend, top - a + up, start.z * bend), r)
        })
        .collect();
    let near = radius * 2.3 + 4.0 * a;
    let body = |p: V| {
        let r = p.x.hypot(p.z);
        let mut d = floor + heap(r) - p.y;
        // Rounded edge of the pool.
        d = d.min((spread - r) * 0.8);
        if r < near && p.y > floor {
            for w in coil.windows(2) {
                if (p.y - w[0].0.y).abs() < 3.0 * a {
                    d = blend(d, rod(p, w[0].0, w[1].0, w[0].1, w[1].1), 0.35 * a);
                }
            }
            for w in hang.windows(2) {
                if p.y > w[0].0.y - 3.0 * mouth && p.y < w[1].0.y + 3.0 * mouth {
                    d = blend(d, rod(p, w[0].0, w[1].0, w[0].1, w[1].1), 0.2 * a);
                }
            }
        }
        d.min(p.y - (floor + 3e-5))
    };
    let cell = (0.22 * a).max(1.6e-4);
    let wide = spread + 0.002;
    // Fine cells for the coils and the thread, coarse ones for the pool around them, in one body: the thread
    // is swept as a tube above the reach of the coils.
    let cut = top + 0.012;
    let small = iso(
        v(-wide, floor - 2.0 * cell, -wide),
        v(wide, cut, wide),
        cell.max(wide / 210.0),
        |p| body(p).min(cut - 1.5 * cell - p.y),
    );
    // The rest of the thread, up to a wooden dipper.
    let mut above = Surf::tube(
        &hang
            .iter()
            .map(|p| p.0)
            .filter(|p| p.y > cut - 1.4 * cell)
            .collect::<Vec<_>>(),
        36,
        {
            let first = hang
                .iter()
                .position(|p| p.0.y > cut - 1.4 * cell)
                .unwrap_or(0);
            let r: Vec<f64> = hang.iter().map(|p| p.1).collect();
            move |i| r[(first + i).min(r.len() - 1)]
        },
    );
    let end = hang.last().map_or(v(0.0, 0.1, 0.0), |p| p.0);
    let coated = iso(
        end + v(-0.017, -0.004, -0.017),
        end + v(0.017, 0.034, 0.017),
        3.5e-4,
        |p| {
            let q = p - end;
            let r = q.x.hypot(q.z);
            let mantle = 0.0142 * (1.0 - ((q.y - 0.016) / 0.0175).powi(2)).max(0.0).sqrt() - r;
            let drip = rod(
                q,
                v(0.0, 0.0002, 0.0),
                v(0.0, 0.006, 0.0),
                mouth,
                2.0 * mouth,
            );
            blend(mantle, drip, 0.004).min(q.y - 1e-4)
        },
    );
    above.add(coated);
    let mut wood_ = vec![(0.0, 0.0025)];
    for i in 0..=48 {
        let y = 0.003 + 0.026 * f64::from(i) / 48.0;
        let hull = 0.0128 * (1.0 - ((y - 0.016) / 0.0165).powi(2)).max(0.0).sqrt();
        let groove = if (i / 4) % 2 == 0 { 1.0 } else { 0.66 };
        wood_.push(((hull * groove).max(0.0035), y));
    }
    wood_.extend([
        (0.0035, 0.034),
        (0.0040, 0.10),
        (0.0048, 0.15),
        (0.0, 0.151),
    ]);
    let mut stick = Surf::lathe(&wood_, 48);
    stick.map(|p| p + end);
    let plate = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.045, 0.0),
            (0.05, 0.003),
            (0.082, 0.0125),
            (0.083, 0.0135),
            (0.081, 0.0145),
            (0.052, 0.0070),
            (0.046, floor),
            (0.0, floor),
        ],
        200,
    );
    // Clear blossom honey: white light keeps this colour after 1 cm (by eye, unverified).
    let m = liquid(1.49, tint([0.95, 0.66, 0.14], 0.012))?;
    let parts: Vec<Primitive> = vec![
        small.round(m.clone())?,
        above.round(m)?,
        stick.with(stuff::oak(0.5, 825)?)?,
        plate.round(stuff::glaze([0.80, 0.79, 0.75], 0.05, 826)?)?,
    ];
    Ok(parts.into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(super) const CROWN: Phenomenon = Phenomenon {
    id: "crown_splash",
    label: "牛乳の王冠",
    group: Group::Water,
    terms: &["PH-05-065", "PH-05-060"],
    about: "薄い牛乳の層に滴が落ちる。根元の広がりは Yarin・Weiss の式、膜は投げ出されて飛び、縁は表面張力で太って等しい間隔の指と滴になる。指の長さのばらつきと縁の波は乱数。王冠が沈んだあとの柱は扱わない",
    inputs: &[
        input("drop", "滴の直径", "mm", 4.8, 2.0, 7.0),
        input("fall", "落ちる高さ", "m", 0.40, 0.10, 2.0),
        input("film", "層の深さ", "mm", 1.6, 0.4, 4.0),
        input("grain", "計算の細かさ", "mm", 0.2, 0.12, 0.6),
        SEED,
    ],
    duration: Some(0.026),
    view: View::new([0.0, 0.052, 0.125], [0.0, 0.0135, 0.0], 26.0, Light::Studio),
    build: crown,
};

pub(super) const MERGE: Phenomenon = Phenomenon {
    id: "drop_merge",
    label: "葉の上で一つになる水滴",
    group: Group::Water,
    terms: &["PH-05-042", "PH-04-022"],
    about: "触れた二滴のくびれが表面張力と慣性の法則で太り、一つになって震える。途中の外形は体積を保つ決まった形（だ円の反転）で補う。まわりの滴の位置は乱数",
    inputs: &[input("drop", "滴の直径", "mm", 3.4, 0.5, 5.0), SEED],
    duration: Some(0.05),
    view: View::new(
        [0.004, 0.036, 0.031],
        [0.0, 0.0135, 0.0],
        24.0,
        Light::Day(48.0, 215.0),
    ),
    build: merge,
};

pub(super) const LEIDENFROST: Phenomenon = Phenomenon {
    id: "leidenfrost",
    label: "熱い鉄板で浮く水滴",
    group: Group::Water,
    terms: &["PH-05-064", "PH-05-018", "PH-04-022"],
    about: "滴が自分の蒸気の膜に浮いて滑り、ゆっくり縮む。膜の厚さは Biance らの釣り合い、形は重さと表面張力、星形の震えはレイリーの振動数（振れ幅は決めた値）。膜ができない温度では鍋をぬらす",
    inputs: &[
        input("plate", "鉄板の温度", "°C", 280.0, 110.0, 500.0),
        input("drop", "一番大きい滴の半径", "mm", 11.0, 1.0, 16.0),
        input("count", "滴の数", "1", 15.0, 1.0, 40.0),
        SEED,
    ],
    duration: Some(30.0),
    view: View::new(
        [0.0, 0.11, 0.19],
        [-0.022, 0.006, 0.016],
        21.0,
        Light::Overcast,
    ),
    build: leidenfrost,
};

pub(super) const HONEY: Phenomenon = Phenomenon {
    id: "honey_coil",
    label: "蜂蜜のとぐろ",
    group: Group::Water,
    terms: &["PH-05-027", "PH-05-040"],
    about: "糸は落ちながら伸びて細くなり、着くところで輪を描く。糸の太さは粘りと重さの釣り合い、輪の速さは 曲げの力と重さ・回る力の釣り合い（Ribe）、皿の広がりは Huppert の式。係数は 1 とした",
    inputs: &[
        input("viscosity", "粘り", "Pa s", 30.0, 1.0, 200.0),
        input("flow", "流量", "mL/s", 1.0, 0.05, 3.0),
        input("fall", "落ちる高さ", "cm", 6.0, 3.0, 20.0),
        input("poured", "注ぎはじめてから", "s", 12.0, 5.0, 120.0),
    ],
    duration: Some(1.0),
    view: View::new([0.02, 0.062, 0.115], [0.0, 0.026, 0.0], 28.0, Light::Studio),
    build: honey,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn milk() -> Crown {
        Crown {
            drop: 4.8e-3,
            speed: 2.8,
            film: 1.6e-3,
            density: MILK.0,
            tension: MILK.1,
            gravity: 9.8,
        }
    }

    /// The crown keeps rising for some ten milliseconds and stands a few drops high (photographs of Cossali et
    /// al. 2004 and Rioboo et al. 2003 show one to four).
    #[test]
    fn the_crown_is_some_drops_high_and_wide() {
        let c = milk();
        let (_, rim) = c.at(0.010);
        assert!(rim.y > c.drop && rim.y < 5.0 * c.drop, "{}", rim.y);
        assert!(rim.r > 1.5 * c.drop && rim.r < 5.0 * c.drop, "{}", rim.r);
        // The rim is thicker than the sheet and far thinner than the drop.
        assert!(
            rim.radius > 1e-4 && rim.radius < 0.25 * c.drop,
            "{}",
            rim.radius
        );
        // Four times the time: twice the radius of the foot.
        assert!((c.foot(8e-3) / c.foot(2e-3) - 2.0).abs() < 1e-9);
    }

    /// Liquid thrown up is conserved: what has left the foot is no more than the drop and the layer swept.
    #[test]
    fn the_sheet_carries_the_drop_and_the_swept_layer() {
        let c = milk();
        let (t, n) = (0.008, 4000);
        let s0 = c.start();
        let ds = (t - s0) / f64::from(n);
        let out: f64 = (0..n)
            .map(|i| {
                let s = s0 + (f64::from(i) + 0.5) * ds;
                2.0 * PI * c.foot(s) * c.sheet(s).2 * ds
            })
            .sum();
        let r = c.foot(t);
        let there =
            PI * r * r * c.film + PI / 6.0 * c.drop.powi(3) * (1.0 + 2.0 * (r / c.foot(s0)).ln());
        assert!(
            out > 0.5 * PI * r * r * c.film && out < 1.05 * there,
            "{out} {there}"
        );
    }

    #[test]
    fn merged_drops_keep_their_volume_and_end_as_one_ball() {
        let m = Merging {
            radius: 1.7e-3,
            density: 998.0,
            tension: 0.0728,
            viscosity: 1e-3,
        };
        // Two balls that touch: half length is one diameter.
        assert!((m.length(0.0) / (2.0 * m.radius) - 1.0).abs() < 1e-3);
        // One ball of twice the volume.
        assert!((m.length(1.0) / (2f64.cbrt() * m.radius) - 1.0).abs() < 1e-3);
        assert!((m.ratio(3.0).unwrap() - 1.0).abs() < 0.02);
        // No jump where the two laws meet.
        let mut last = 0.0;
        for i in 1..400 {
            let q = m.ratio(f64::from(i) * 2e-5).unwrap();
            assert!((q - last).abs() < 0.2 || i == 1, "{i} {last} {q}");
            last = q;
        }
    }

    /// Biance et al. (2003): vapour films of 10 to 100 µm, and drops of a millimetre live for tens of seconds.
    #[test]
    fn a_drop_floats_on_a_tenth_of_a_millimetre_and_lives_long() {
        let v = Vapour {
            hot: 200.0,
            density: 958.0,
            gravity: 9.8,
            length: 2.5e-3,
        };
        let e = v.film(5e-3);
        assert!(e > 3e-5 && e < 3e-4, "{e}");
        // A drop of 2 mm radius on a plate of 300 °C lasts one to a few minutes.
        let (early, late) = (v.radius(2e-3, 20.0), v.radius(2e-3, 300.0));
        assert!(early > 1.2e-3 && late < 6e-4, "{early} {late}");
    }

    /// Mass is kept along the thread, and a thread that falls freely (no viscosity) follows Torricelli.
    #[test]
    fn the_thread_gets_thinner_as_it_falls() {
        let (q, a, h) = (1e-6, 3.2e-3, 0.06);
        let honey = thread(30.0 / 1420.0, 9.8, q, a, h);
        assert!(honey.windows(2).all(|w| w[1].1 <= w[0].1 + 1e-9));
        let end = honey[honey.len() - 1].1;
        let u0 = q / (PI * a * a);
        let free = (q / (PI * (u0 * u0 + 2.0 * 9.8 * h).sqrt())).sqrt();
        // Viscosity holds it back: thicker than in free fall.
        assert!(end > free && end < 0.7 * a, "{end} {free}");
        // Coils a few radii wide, some turns a second to some tens (Ribe et al. 2012).
        let u = q / (PI * end * end);
        let r = coil_radius(30.0 / 1420.0, 9.8, end, u);
        let turns = u / r / (2.0 * PI);
        assert!(
            r >= end && r < 6.0 * end && turns > 2.0 && turns < 60.0,
            "{r} {turns}"
        );
    }
}
