//! Candle just after it was blown out.
//!
//! Terms: PH-12-015, PH-12-033

use std::f64::consts::PI;

use echo_core::units::Length;
use echo_light::integrator::Material;
use echo_light::integrator::extended::ScalarField;
use echo_light::volume::heterogeneous::Lattice;
use rayon::prelude::*;

use super::churn::Churn;
use super::flame::text;
use crate::fields::cloud;
use crate::home::{Hanging, curtain};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{fleece, glaze, oak};
use crate::surfaces::{glow, matte};
use crate::{Cx, Parts, flat, phases, rgb};

/// Height of the edge of the candle above the table and its radius, m.
const TALL: f64 = 0.150;
const WIDE: f64 = 0.0112;
/// Tip of the wick.
const TIP: V = V {
    x: 0.0040,
    y: TALL + 0.0125,
    z: 0.0010,
};

/// Heat that a wick of the area `area` (m²) gives off at `kelvin`, W: radiation and free convection from a
/// thin upright thread (Nu about 1; unverified).
fn heat_of(kelvin: f64, sigma: f64) -> f64 {
    let (d, long) = (0.0014, 0.003);
    let area = PI * d * long;
    area * (0.9 * sigma * (kelvin.powi(4) - 293f64.powi(4)) + 0.05 / d * (kelvin - 293.0))
}

/// Air at about 60 °C: density, heat capacity, temperature and viscosity.
const GAS: (f64, f64, f64, f64) = (1.06, 1007.0, 333.0, 1.9e-5);

/// Laminar plume above a small source of heat, exact for Pr = 1 (air: 0.72; Yih 1952, derived anew): the
/// speed is `W/(1 + r²/R²)²` with `W = √(gQ/(2π ρ cp T ν))` at every height and `R² = 12 ν y/W`.
fn plume(watts: f64, y: f64) -> (f64, f64) {
    let (rho, cp, t, nu) = GAS;
    let speed = (9.81 * watts / (rho * cp * t) / (2.0 * PI * nu)).sqrt();
    (speed, (12.0 * nu * (y + 0.004) / speed).sqrt())
}

/// Mass extinction of droplets of paraffin with the diameter `d`, m²/g: twice their shadow, `3/(ρ d)`.
fn extinction(d: f64) -> f64 {
    3.0 / (0.85e6 * d)
}

/// Wax vapour that still leaves the wick `t` seconds after the flame went out, kg/s: the 1.7 mg/s of the
/// burning candle falls as the wick cools (time of some seconds, unverified).
fn vapour(t: f64) -> f64 {
    1.7e-6 * 0.045 * (-t / 9.0).exp()
}

/// Smoke in the air. Grains leave the wick all the time and are carried by the plume and by the slow eddies
/// of the room, which wind the thin sheet of smoke up.
fn ribbon(watts: f64, stir: f64, seed: u64, time: f64) -> Result<Lattice, String> {
    let (lo, hi) = (
        v(-0.075, TIP.y - 0.002, -0.05),
        v(0.085, TIP.y + 0.205, 0.05),
    );
    let h = 0.00068;
    let dims = [hi.x - lo.x, hi.y - lo.y, hi.z - lo.z].map(|s| (s / h).ceil() as usize + 1);
    let churn = Churn::new(seed);
    // Flow of the room: the curl of a random potential of eddies of 5 cm that drift past.
    let room = |p: V, t: f64| {
        let q = |p: V| churn.push(p * (1.0 / 0.050) + v(0.35 * t, -0.9 * t, 0.2 * t), 2) * 0.050;
        let e = 0.002;
        let (dx, dy, dz) = (v(e, 0.0, 0.0), v(0.0, e, 0.0), v(0.0, 0.0, e));
        let k = 0.5 / e;
        let (x, y, z) = (
            (q(p + dx) - q(p - dx)) * k,
            (q(p + dy) - q(p - dy)) * k,
            (q(p + dz) - q(p - dz)) * k,
        );
        // What is left of the breath that put the flame out drifts to the left (assumed).
        v(y.z - z.y, z.x - x.z, x.y - y.x) * stir + v(-0.9 * stir, 0.0, 0.0)
    };
    let calm = |y: f64| 0.2 + 0.8 * ((y - TIP.y) / 0.03).clamp(0.0, 1.0);
    let dt = 0.004;
    let steps = (1.1 / dt) as usize;
    let since = time + 6.0;
    // Smoke that left the wick `k` steps ago, on two sleeves around it. The middle of the plume is pushed about
    // by the same eddies.
    let (outer, inner) = (112usize, 40usize);
    let rings: Vec<Vec<V>> = (0..steps)
        .into_par_iter()
        .map(|k| {
            let mut ring: Vec<V> = (0..outer + inner)
                .map(|j| {
                    let (r, n, j) = if j < outer {
                        (0.0010, outer, j)
                    } else {
                        (0.0005, inner, j - outer)
                    };
                    let (s, c) = (2.0 * PI * j as f64 / n as f64).sin_cos();
                    TIP + v(r * c, 0.0, r * s)
                })
                .collect();
            let mut lead = TIP;
            for j in 0..k {
                let t = since - dt * (k - j) as f64;
                let (speed, wide) = plume(watts, (lead.y - TIP.y).max(0.0));
                for p in &mut ring {
                    if p.y > hi.y + 0.03 {
                        continue;
                    }
                    let r2 = ((p.x - lead.x).powi(2) + (p.z - lead.z).powi(2)) / (wide * wide);
                    let up = speed / (1.0 + r2).powi(2);
                    *p = *p + (room(*p, t) * calm(p.y) + v(0.0, up, 0.0)) * dt;
                }
                lead = lead + (room(lead, t) * calm(lead.y) + v(0.0, speed, 0.0)) * dt;
                if lead.y > hi.y + 0.06 {
                    break;
                }
            }
            ring
        })
        .collect();
    let all = extinction(0.8e-6) * 1e3 * vapour(time) * dt / h.powi(3);
    let mut values = vec![0.0; dims[0] * dims[1] * dims[2]];
    let mut put = |p: V, w: f64| {
        let q = (p - lo) * (1.0 / h);
        let b = [q.x.floor(), q.y.floor(), q.z.floor()];
        if (0..3).any(|a| b[a] < 0.0 || b[a] as usize + 1 >= dims[a]) {
            return;
        }
        let f = [q.x - b[0], q.y - b[1], q.z - b[2]];
        let b = b.map(|x| x as usize);
        for c in 0..8usize {
            let o = [c & 1, c >> 1 & 1, c >> 2 & 1];
            let share: f64 = (0..3)
                .map(|a| if o[a] == 1 { f[a] } else { 1.0 - f[a] })
                .product();
            values[((b[2] + o[2]) * dims[1] + b[1] + o[1]) * dims[0] + b[0] + o[0]] += w * share;
        }
    };
    // The patch of the sheet between two grains and the two that left a step later is filled evenly.
    for k in 1..steps {
        let (a, b) = (&rings[k - 1], &rings[k]);
        for j in 0..outer + inner {
            let (next, share) = if j < outer {
                ((j + 1) % outer, 0.8 / outer as f64)
            } else {
                (outer + (j - outer + 1) % inner, 0.2 / inner as f64)
            };
            let q = [a[j], a[next], b[j], b[next]];
            if q.iter().any(|p| p.y > hi.y + 0.01) {
                continue;
            }
            let turn = 2.0 * PI * j as f64 / outer as f64;
            let ragged = 1.0 + 0.7 * noise(seed + 9, v(2.0 * turn.cos(), 2.0 * turn.sin(), 0.0), 2);
            let pieces = |d: V| ((d.norm() / (0.7 * h)).ceil() as usize).clamp(1, 24);
            let (n, m) = (
                pieces(q[2] - q[0]).max(pieces(q[3] - q[1])),
                pieces(q[1] - q[0]).max(pieces(q[3] - q[2])),
            );
            let w = all * share * ragged.max(0.1) / (n * m) as f64;
            for x in 0..n {
                for y in 0..m {
                    let (s, t) = ((x as f64 + 0.5) / n as f64, (y as f64 + 0.5) / m as f64);
                    let p = (q[0] * (1.0 - t) + q[1] * t) * (1.0 - s)
                        + (q[2] * (1.0 - t) + q[3] * t) * s;
                    put(p, w);
                }
            }
        }
    }
    Lattice::new(lo, Length::new(h), dims, values).map_err(text)
}

/// Turned candle of beeswax: straight sides that ran a little, a rim that melted unevenly and the pool.
fn wax(seed: u64) -> Surf {
    let around = 160;
    let rim = |a: f64| {
        let q = v(1.3 * a.cos(), 1.3 * a.sin(), 0.0);
        0.0014 * noise(seed + 1, q, 3) + 0.0012 * (0.5 - 0.5 * (a - 0.7).cos())
    };
    // Runs of wax down the side: angle, length, width.
    let runs = [
        (0.25, 0.030, 0.0030),
        (1.05, 0.062, 0.0026),
        (2.3, 0.018, 0.0034),
        (3.6, 0.045, 0.0028),
        (5.2, 0.026, 0.0030),
    ];
    let mut s = Surf::grid(around, 220, true, |u, w| {
        let a = 2.0 * PI * u;
        let (sin, cos) = a.sin_cos();
        let top = TALL + rim(a);
        // Up the side, over the rim, down to the pool and in to the wick.
        let (r, y) = if w < 0.80 {
            let y = top * (w / 0.80);
            let mut r = WIDE + 0.00022 * noise(seed + 2, v(cos * 1.5, y * 45.0, sin * 1.5), 3);
            for (at, long, wide) in runs {
                let off = (a - at + PI).rem_euclid(2.0 * PI) - PI;
                let off = off * WIDE + 0.0006 * (y * 160.0 + at * 7.0).sin();
                let down = top - y;
                // A run ends in a drop.
                let t = down / long;
                let body = if t < 1.0 {
                    0.55 + 0.45 * t.powi(3)
                } else {
                    (1.0 - (t - 1.0) * long / 0.0025).max(0.0).sqrt()
                };
                r += 0.0012 * body * (-(off / (0.5 * wide)).powi(2)).exp();
            }
            (r, y)
        } else if w < 0.90 {
            let b = (w - 0.80) / 0.10 * PI;
            let half = 0.0011;
            (WIDE - half * (1.0 - b.cos()), top + 0.6 * half * b.sin())
        } else {
            let b = (w - 0.90) / 0.10;
            let edge = WIDE - 0.0022;
            let level = TALL - 0.0028;
            let y = level
                + (top - level) * (1.0 - b * 5.0).max(0.0).powi(2)
                + 0.0016 * (-(edge * (1.0 - b) / 0.0014).powi(2)).exp();
            (edge * (1.0 - b), y)
        };
        v(r * cos, y, r * sin)
    });
    s.t.iter_mut().for_each(|t| t.swap(1, 2));
    s
}

/// Plaited cotton wick: three strands twisted around each other, burnt black.
fn wick() -> Surf {
    let middle = |t: f64| {
        let y = TALL - 0.004 + (TIP.y - TALL + 0.004) * t;
        v(TIP.x * t.powi(3), y, TIP.z * t.powi(2))
    };
    let mut s = Surf::default();
    for k in 0..3 {
        let path: Vec<V> = (0..=70)
            .map(|i| {
                let t = f64::from(i) / 70.0;
                let a = 2.0 * PI * (f64::from(k) / 3.0 + 3.6 * t);
                middle(t) + v(a.cos(), 0.0, a.sin()) * (0.00055 * (1.0 - 0.15 * t))
            })
            .collect();
        s.add(Surf::tube(&path, 10, |i| {
            0.00062 * (1.0 - 0.15 * i as f64 / 70.0) * (1.0 + 0.18 * (i as f64 * 1.9).sin())
        }));
    }
    s
}

pub(super) fn build(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let sigma = cx.si("const.sigma_SB")?;
    // The ember cools as its char burns away (the time is an assumption).
    let ember = 293.0 + (cx.get("ember") + 273.15 - 293.0) * (-cx.time / 14.0).exp();
    let watts = heat_of(ember, sigma);
    let smoke = ribbon(watts, cx.get("stir") * 1e-2, seed, cx.time)?;
    let hot = |y: f64| {
        let d = (TIP.y - y) / 0.0040;
        420.0 + (ember - 420.0) * (-(d.max(0.0)).powi(2)).exp()
    };
    let steps = 64;
    let step = 0.020 / f64::from(steps);
    let along = ScalarField::Axial {
        origin: v(0.0, TIP.y - 0.019, 0.0),
        axis: v(0.0, 1.0, 0.0),
        step,
        values: (0..=steps)
            .map(|i| hot(TIP.y - 0.019 + step * f64::from(i)))
            .collect::<Vec<_>>()
            .into(),
    };
    // Table, a dark curtain behind it and daylight from a window at the left, half behind the candle.
    let table = Surf::block(v(-0.55, -0.03, -0.42), v(0.55, 0.0, 0.40), 0.003);
    let cloth = curtain(
        &Hanging {
            top: (-1.7, 1.5),
            hem: (-1.75, 1.55),
            y: (1.5, -0.6),
            fullness: 1.9,
            pleat: 0.24,
            z: -1.7,
        },
        seed + 5,
    );
    let day = rgb::sampled(|l| 5.0e6 * rgb::d65(l) / 100.0);
    let window = Surf::grid(1, 1, false, |a, b| {
        let along = 0.22 * (2.0 * a - 1.0);
        v(
            -0.50 + 0.55 * along,
            0.32 + 0.24 * (2.0 * b - 1.0),
            -0.30 - 0.83 * along,
        )
    });
    Ok(Parts {
        primitives: vec![
            wax(seed).round(glaze([0.80, 0.60, 0.30], 0.22, 141)?)?,
            wick().round(matte([0.022, 0.020, 0.018]).with_thermal(glow(cx, along)?))?,
            table.with(oak(0.25, 142)?)?,
            cloth.round(fleece([0.008, 0.009, 0.013], 143)?)?,
            window.with(Material::lambertian(flat(0.6)).with_emission_spectrum(day))?,
        ],
        volumes: vec![cloud(smoke, flat(0.02), flat(0.98), phases::hg(0.6)?)?],
        ..Parts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plume carries the heat of the wick at every height: with the balance on the axis
    /// `g ΔT/T = 8 ν W/R²` and `ΔT ∝ (1 + r²/R²)^(−3)`, the heat through a level is `Q`.
    #[test]
    fn plume_carries_the_heat() {
        let (rho, cp, t, nu) = GAS;
        let watts = 0.8;
        for y in [0.02, 0.1, 0.3] {
            let (w, r) = plume(watts, y);
            let warm = 8.0 * nu * w / (r * r) * t / 9.81;
            let dr = r / 200.0;
            let q: f64 = (0..8000)
                .map(|i| {
                    let x = (f64::from(i) + 0.5) * dr;
                    let s = 1.0 + (x / r).powi(2);
                    rho * cp * warm * s.powi(-3) * w * s.powi(-2) * 2.0 * PI * x * dr
                })
                .sum();
            assert!((q / watts - 1.0).abs() < 0.01, "{q}");
        }
    }

    /// Droplets of 0.8 µm take out about 4 m²/g, as measured for the pale smoke of smouldering matter
    /// (4.4 m²/g, the value of `air.rs`).
    #[test]
    fn smoke_is_as_dense_as_measured() {
        assert!((extinction(0.8e-6) / crate::air::PALE.0 - 1.0).abs() < 0.2);
    }

    /// All smoke that is in the box is in the lattice: extinction times volume over the mass.
    #[test]
    fn smoke_is_kept() {
        let l = ribbon(0.8, 0.0, 1, 0.0).expect("smoke");
        let h = l.spacing();
        let all: f64 = l.nodes().map(|(_, s)| s).sum::<f64>() * h.powi(3);
        let (w, _) = plume(0.8, 0.0);
        // Grains near the axis need 0.205 m/W; those outside a little longer.
        let still = 0.205 / w * vapour(0.0) * 1e3 * extinction(0.8e-6);
        assert!((0.9..1.6).contains(&(all / still)), "{}", all / still);
    }
}
