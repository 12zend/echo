//! Sheet of paper that smoulders from one edge.
//!
//! Terms: PH-12-012, PH-12-024, PH-12-025

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

use echo_atmos::air::{Place, Source};
use echo_chem::fire_dynamics::{arrhenius_rate, ash_mass};
use echo_core::units::{Length, Quantity};
use echo_light::integrator::extended::ScalarField;
use echo_light::volume::heterogeneous::Lattice;
use rayon::prelude::*;

use super::flame::{blow, text};
use crate::air::{PALE, Setup, smoke};
use crate::shapes::{Surf, noise, v};
use crate::stuff::leaf_of_paper;
use crate::surfaces::{glow, matte};
use crate::{Cx, Parts};

/// Weight of the paper, kg/m².
const PAPER: f64 = 0.08;
/// How well heat runs ahead in the sheet and in the air on its two faces, m²/s: `(k h + 2 k_a δ)/(ρ c h)`
/// with 1 mm of air that takes part (estimate, unverified).
const AHEAD: f64 = 1.0e-6;
/// Time in which the glowing char burns away, s (unverified).
const AFTER: f64 = 4.0;

/// Temperature `s` seconds after the front has passed (negative: before) for a front of the speed `speed`.
fn warmth(s: f64, speed: f64, peak: f64) -> f64 {
    if s < 0.0 {
        293.0 + (peak - 293.0) * (speed * speed / AHEAD * s).exp()
    } else {
        // The heat of the char keeps it hot until it is used up.
        293.0 + (peak - 293.0) * (-(s / AFTER).powf(1.5)).exp()
    }
}

/// Share of the cellulose that has turned to char and gas, `s` seconds after the front has passed: a table
/// from `-first` on with the step `ds`.
fn pyrolysis(speed: f64, peak: f64, first: f64, ds: f64, n: usize) -> Result<Vec<f64>, String> {
    let mut left = 1.0f64;
    (0..n)
        .map(|i| {
            let t = warmth(-first + ds * i as f64, speed, peak);
            // Cellulose: 7e13 1/s and 198 kJ/mol (Antal & Várhegyi 1995; unverified).
            let k = arrhenius_rate(7e13, Quantity::new(198e3), Quantity::new(t)).map_err(text)?;
            left *= (-k.value() * ds).exp();
            Ok(1.0 - left)
        })
        .collect()
}

/// Times at which a front that starts on the left edge reaches the nodes of a grid: the shortest way with
/// the local speed (Dijkstra with the 16 nearest directions).
fn arrivals(
    (nx, nz): (usize, usize),
    h: f64,
    start: impl Fn(usize) -> f64,
    speed: impl Fn(usize, usize) -> f64 + Sync,
) -> Vec<f64> {
    let slow: Vec<f64> = (0..nx * nz)
        .into_par_iter()
        .map(|i| 1.0 / speed(i % nx, i / nx))
        .collect();
    let mut t = vec![f64::INFINITY; nx * nz];
    let mut queue = BinaryHeap::new();
    let key = |t: f64| (t * 1e6) as u64;
    for j in 0..nz {
        t[j * nx] = start(j);
        queue.push(Reverse((key(t[j * nx]), j * nx)));
    }
    let mut near = Vec::new();
    for (a, b) in [(1i64, 0i64), (1, 1), (2, 1), (1, 2)] {
        for (a, b) in [(a, b), (-b, a), (-a, -b), (b, -a)] {
            near.push((a, b, h * ((a * a + b * b) as f64).sqrt()));
        }
    }
    while let Some(Reverse((k, i))) = queue.pop() {
        if k > key(t[i]) {
            continue;
        }
        let (x, z) = ((i % nx) as i64, (i / nx) as i64);
        for &(a, b, d) in &near {
            let (p, q) = (x + a, z + b);
            if p < 0 || q < 0 || p >= nx as i64 || q >= nz as i64 {
                continue;
            }
            let j = q as usize * nx + p as usize;
            let new = t[i] + 0.5 * (slow[i] + slow[j]) * d;
            if new < t[j] {
                t[j] = new;
                queue.push(Reverse((key(new), j)));
            }
        }
    }
    t
}

pub(super) fn build(cx: &Cx) -> Result<Parts, String> {
    let speed = cx.get("speed") * 1e-3;
    let peak = cx.get("temperature") + 273.15;
    let ash = cx.get("ash") / 100.0;
    let seed = cx.count("seed") as u64;
    let (a, b, h) = (0.075, 0.05, 3.0e-4);
    let (nx, nz) = ((2.0 * a / h) as usize + 1, (2.0 * b / h) as usize + 1);
    let time = cx.time + 45.0;
    let arrive = arrivals(
        (nx, nz),
        h,
        |j| 18.0 * (1.0 + noise(seed, v(j as f64 * h * 60.0, 0.0, 0.0), 2)),
        |i, j| {
            let p = v(i as f64 * h, 0.0, j as f64 * h);
            speed * (1.0 + 0.55 * noise(seed + 1, p * 160.0, 4)).max(0.3)
        },
    );
    let since = |i: usize, j: usize| time - arrive[j.min(nz - 1) * nx + i.min(nx - 1)];
    let (first, ds) = (30.0 * AHEAD / (speed * speed) / 3.0, 0.02);
    let changed = pyrolysis(speed, peak, first, ds, ((first + 20.0) / ds) as usize)?;
    let gone = |s: f64| {
        let k = (s + first) / ds;
        if k < 0.0 {
            0.0
        } else {
            changed[(k as usize).min(changed.len() - 1)]
        }
    };
    // Share of the char that has burnt.
    let burnt = |s: f64| 1.0 - (-(s.max(0.0) / AFTER).powf(1.5)).exp();
    // The sheet lies a little wavy; behind the front it shrinks and curls up (shape by noise).
    let place = |i: usize, j: usize| {
        let (x, z) = (i as f64 * h - a, j as f64 * h - b);
        let s = since(i, j);
        let n = |f: f64, k: u64| noise(seed + k, v(x * f, 0.0, z * f), 3);
        let char = gone(s);
        let curl = (s / 25.0).clamp(0.0, 1.0);
        let lift = 0.0016 * (1.0 + n(25.0, 5))
            + char * 0.0010 * (1.0 + n(180.0, 6))
            + curl * 0.0032 * (1.0 + n(90.0, 7));
        // Free corners of a sheet that was rolled up.
        let bow = 0.010 * ((x.max(0.0) / a).powi(2) * (z / b).powi(2));
        v(x, 0.0004 + lift + bow, z)
    };
    // White, tan, brown, black; then from black to the grey of the mineral that is left.
    let paper = [0.80, 0.78, 0.72];
    let steps = 9usize;
    let grey = 7usize;
    let mut sheets: Vec<Surf> = vec![Surf::default(); steps + grey];
    let points: Vec<_> = (0..nx * nz)
        .into_par_iter()
        .map(|k| place(k % nx, k / nx))
        .collect();
    sheets.iter_mut().for_each(|s| s.v = points.clone());
    let rng = echo_core::rng::Rng::new(seed, 4_912);
    let mut front = Vec::new();
    for j in 0..nz - 1 {
        for i in 0..nx - 1 {
            let s = since(i, j);
            let u = rng.uniform_f64(i as u32, j as u32, 0);
            let (g, f) = (gone(s), burnt(s));
            let p = v(i as f64 * h, 0.0, j as f64 * h);
            if s > 6.0 {
                // The ash that is left is thin and falls apart into flakes.
                let hold = noise(seed + 9, p * 330.0, 3) + 0.35;
                if hold < 0.55 * ((s - 6.0) / 60.0).min(1.0) {
                    continue;
                }
            }
            let class = if f < 0.05 {
                ((g * steps as f64 + u - 0.5).max(0.0) as usize).min(steps - 1)
            } else {
                // Char that lies cool under other flakes stays black in places.
                let dark = 0.45 * noise(seed + 8, p * 240.0, 4).max(0.0);
                let f = (f - dark).max(0.0);
                steps + ((f * grey as f64 + u - 0.5).max(0.0) as usize).min(grey - 1)
            };
            if s.abs() < 0.5 * h / speed && (i + j) % 40 == 0 {
                front.push(points[j * nx + i]);
            }
            let at = |i: usize, j: usize| (j * nx + i) as u32;
            let (q, r, t, w) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
            sheets[class].push(q, w, t);
            sheets[class].push(q, t, r);
        }
    }
    // Air reaches the char unevenly: brighter and darker spots along the front.
    let warm: Vec<f64> = (0..nx * nz)
        .into_par_iter()
        .map(|k| {
            let p = v((k % nx) as f64 * h, 0.0, (k / nx) as f64 * h);
            let q = noise(seed + 4, p * 700.0 + v(0.0, 0.7 * cx.time, 0.0), 2);
            293.0 + (warmth(time - arrive[k], speed, peak) - 293.0) * (1.0 + 0.16 * q)
        })
        .collect();
    let layers = 60;
    let values: Vec<f64> = (0..nz * layers)
        .flat_map(|k| warm[k / layers * nx..][..nx].iter().copied())
        .collect();
    let kelvin =
        Lattice::new(v(-a, -0.001, -b), Length::new(h), [nx, layers, nz], values).map_err(text)?;
    let kelvin = ScalarField::Grid(Arc::new(kelvin));
    let mut primitives = Vec::new();
    // Colour of the ash by the mineral filler, white chalk or clay.
    let left = ash_mass(Quantity::new(PAPER), ash).map_err(text)?.value() / PAPER;
    for (k, mut s) in sheets.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        compact(&mut s);
        let material = if k == 0 {
            leaf_of_paper(paper, 81)?
        } else if k < steps {
            // Light goes through ever more char in the fibres: the reflectance falls as a power.
            let f = k as f64 / (steps - 1) as f64;
            matte([1.6, 2.6, 4.0].map(|e: f64| 0.78 * (-e * 1.9 * f).exp() + 0.012 * f))
        } else {
            let f = (k - steps) as f64 / (grey - 1) as f64;
            let white = 0.62 * left / (left + 0.06);
            matte([1.0, 0.98, 0.94].map(|c: f64| c * (0.016 + white * f * f)))
        };
        primitives.push(s.round(material.with_thermal(glow(cx, kelvin.clone())?))?);
    }
    // Dark slate below.
    primitives.push(
        Surf::block(v(-0.11, -0.012, -0.08), v(0.11, 0.0, 0.08), 0.0015)
            .with(crate::stuff::glaze([0.045, 0.047, 0.05], 0.5, 84)?)?,
    );
    // The paper turns to gas and smoke at the front: about a sixth of its mass becomes pale smoke, and most
    // of the heat stays in the char (order of magnitude, unverified).
    let rate = PAPER * speed * 2.0 * b;
    let n = front.len().clamp(1, 5);
    let sources = (0..n)
        .filter_map(|k| front.get(k * front.len() / n))
        .map(|p| Source {
            place: Place::Column {
                foot: [p.x, 0.006, p.z],
                radius: 0.005,
                height: 0.008,
            },
            heat: 0.35 * rate * 15e6 / n as f64,
            vapour: 0.4 * rate / n as f64,
            smoke: smoke(0.17 * rate, PALE).map(|s| s / n as f64),
        })
        .collect();
    let setup = Setup {
        lo: [-0.11, 0.0, -0.09],
        hi: [0.11, 0.26, 0.09],
        cells: 44,
        time: 1.2,
        start: (seed, 0.05),
        haze: false,
        ..Setup::default()
    };
    blow(cx, &setup, sources, Vec::new(), primitives.into())
}

/// Drops the points that no triangle uses.
fn compact(s: &mut Surf) {
    let mut new = vec![u32::MAX; s.v.len()];
    let mut points = Vec::new();
    for t in &mut s.t {
        for i in t.iter_mut() {
            let k = *i as usize;
            if new[k] == u32::MAX {
                new[k] = points.len() as u32;
                points.push(s.v[k]);
            }
            *i = new[k];
        }
    }
    s.v = points;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With an even speed the front is a straight line that moves at that speed.
    #[test]
    fn front_keeps_its_speed() {
        let t = arrivals((101, 41), 1e-3, |_| 0.0, |_, _| 3e-4);
        assert!((t[20 * 101 + 90] / (0.09 / 3e-4) - 1.0).abs() < 1e-9);
        // From one lit corner it is round to 3 %.
        let t = arrivals(
            (101, 101),
            1e-3,
            |j| if j == 0 { 0.0 } else { 1e9 },
            |_, _| 1.0,
        );
        for a in [0.2f64, 0.6, 1.0, 1.4] {
            let (x, z) = ((90.0 * a.cos()) as usize, (90.0 * a.sin()) as usize);
            let d = ((x * x + z * z) as f64).sqrt() * 1e-3;
            assert!((t[z * 101 + x] / d - 1.0).abs() < 0.03, "{a}");
        }
    }

    /// Ahead of the front the heat of a moving source falls as `exp(−v x/α)`: at 0.3 mm/s to 1/e in
    /// 3.3 mm. Cellulose chars near 300 to 400 °C, so the brown rim is a few millimetres wide.
    #[test]
    fn paper_browns_ahead_of_the_glow() {
        let (speed, peak) = (3e-4, 950.0);
        let x = AHEAD / speed;
        let fall = (warmth(-x / speed, speed, peak) - 293.0) / (peak - 293.0);
        assert!((fall - (-1.0f64).exp()).abs() < 1e-9 && (x - 3.33e-3).abs() < 1e-5);
        let g = pyrolysis(speed, peak, 60.0, 0.02, 4000).unwrap();
        let half = g.iter().position(|&x| x > 0.6).unwrap() as f64 * 0.02 - 60.0;
        let t = warmth(half, speed, peak);
        // Kissinger: E β/(R T²) = A exp(−E/(R T)) where the change is fastest, near 60 %.
        let (e, a) = (198e3 / 8.314, 7e13);
        let steep = speed * speed / AHEAD * (t - 293.0);
        let k = (450..1100)
            .map(f64::from)
            .find(|t| a * (-e / t).exp() > e * steep / (t * t))
            .unwrap();
        assert!((t / k - 1.0).abs() < 0.03, "{t} {k}");
        assert!((0.5e-3..5e-3).contains(&(-half * speed)), "{half}");
    }
}
