//! Dust and soot that the cold parts of a ceiling gather.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Length, Quantity, Temperature};
use echo_thermo::equilibrium::transport::Thermophoresis;

use rayon::prelude::*;

use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::matte;
use crate::{Cx, Parts, rgb, stuff};

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Spacing of the joists, their width and depth, m.
const SPACING: f64 = 0.455;
const JOIST: f64 = 0.045;
const DEPTH: f64 = 0.105;

/// Thermal resistances, m² K/W: inside surface with heat flowing up (ISO 6946: 0.10), 9.5 mm of
/// gypsum board (k = 0.22), glass wool (k = 0.040) or softwood (k = 0.13) as deep as the joists,
/// the attic side (0.10). Conductivities are representative values (unverified).
fn resistance(over_joist: bool, insulation: f64) -> f64 {
    let middle = if over_joist {
        DEPTH / 0.13
    } else {
        insulation.max(DEPTH) / 0.040
    };
    0.10 + 0.0095 / 0.22 + middle + 0.10
}

/// Temperature (°C) of the ceiling at `x` across the joists. The heat that goes through a joist
/// spreads in the board over a few centimetres; a Gaussian of 2 cm stands for it.
pub(super) fn ceiling_temperature(x: f64, room: f64, attic: f64, insulation: f64) -> f64 {
    let sigma = 0.02;
    let u = |joist: bool| 1.0 / resistance(joist, insulation);
    // Share of the joist under a Gaussian centred at `x`.
    let mut share = 0.0;
    let n = 81;
    let mut sum = 0.0;
    for i in 0..n {
        let d = 4.0 * sigma * (2.0 * f64::from(i) / f64::from(n - 1) - 1.0);
        let w = (-0.5 * (d / sigma).powi(2)).exp();
        let p = (x + d).rem_euclid(SPACING);
        let on = (p - 0.5 * SPACING).abs() < 0.5 * JOIST;
        share += if on { w } else { 0.0 };
        sum += w;
    }
    let share = share / sum;
    let conductance = share * u(true) + (1.0 - share) * u(false);
    room - 0.10 * conductance * (room - attic)
}

/// Thermophoretic drift (m/s) of soot towards the ceiling at `celsius`, across an air layer of 5
/// mm next to it (thickness unverified). `K_T` = 0.5 for small soot aggregates (Talbot et al.,
/// J. Fluid Mech. 101, 1980, continuum limit; value unverified).
pub(super) fn drift(room: f64, celsius: f64) -> Result<f64, String> {
    if room - celsius <= 1e-6 {
        return Ok(0.0);
    }
    let t = Thermophoresis::new(
        0.5,
        Quantity::new(1.5e-5),
        Quantity::new(1e-9),
        Length::new(0.005),
        Temperature::new(room + 273.15),
        Temperature::new(celsius + 273.15),
    )
    .map_err(text)?;
    t.drift_velocity(0.005).map_err(text)
}

/// Temperature (°C) of the ceiling at `(x, z)`: the joists run along `z`, and a wooden plate as wide as
/// a joist lies on the wall at `z0`.
fn at_wall(x: f64, z: f64, z0: f64, (room, attic, insulation): (f64, f64, f64)) -> f64 {
    let along = ceiling_temperature(x, room, attic, insulation);
    let plate = ceiling_temperature(
        0.5 * SPACING + (z - z0).min(0.5 * SPACING),
        room,
        attic,
        insulation,
    );
    along.min(plate)
}

/// Moulding between wall and ceiling along the line from `a` to `b` (both under the ceiling), with
/// the room on the side `out`.
fn cornice(a: V, b: V, out: V) -> Surf {
    let profile = [
        (0.0, -0.062),
        (0.006, -0.062),
        (0.008, -0.054),
        (0.013, -0.050),
        (0.016, -0.040),
        (0.024, -0.028),
        (0.036, -0.019),
        (0.046, -0.015),
        (0.050, -0.009),
        (0.057, -0.007),
        (0.057, 0.0),
    ];
    let n = profile.len() - 1;
    let mut s = Surf::grid(1, n, false, |u, w| {
        let (d, y) = profile[(w * n as f64).round() as usize];
        a + (b - a) * u + out * d + v(0.0, y, 0.0)
    });
    // The front looks into the room.
    let [p, q, r] = s.t[2].map(|i| s.v[i as usize]);
    if (q - p).cross(r - p).dot(out + v(0.0, -0.3, 0.0)) < 0.0 {
        s.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    s
}

pub(super) fn ghost_lines(cx: &Cx) -> Result<Parts, String> {
    let house = (cx.get("room"), cx.get("attic"), cx.get("insulation") * 1e-3);
    let years = cx.get("years");
    // Optical depth of the soot that a drift of 1 m/s would bring in a year (unverified: chosen so
    // that ten years of candles and heating give grey lines, as in photographs of such ceilings).
    let per = 4.0e3;
    let (x0, x1, z0, z1) = (-2.3_f64, 2.1_f64, -1.5_f64, 2.9_f64);
    let top = 1.81;
    let y = top - 0.001;
    let step = 0.006_f64;
    let (nx, nz) = (
        ((x1 - x0) / step).round() as usize,
        ((z1 - z0) / step).round() as usize,
    );
    // Temperatures change along one of the two directions at a time.
    let depth_at = |t: f64| Ok::<_, String>(per * years * drift(house.0, t)?);
    let middle = 0.5 * (z0 + z1);
    let across: Vec<f64> = (0..nx)
        .map(|i| depth_at(at_wall((i as f64 + 0.5) * step + x0, middle, z0, house)))
        .collect::<Result<_, _>>()?;
    let along: Vec<f64> = (0..nz)
        .map(|j| depth_at(at_wall(0.0, (j as f64 + 0.5) * step + z0, z0, house)))
        .collect::<Result<_, _>>()?;
    let rng = Rng::new(57, 0x0657);
    let cell = |i: usize, j: usize| {
        let (x, z) = ((i as f64 + 0.5) * step + x0, (j as f64 + 0.5) * step + z0);
        let mut d = across[i].max(along[j]);
        // Steel screws hold the board to the joists, one in about 23 cm; each is a small bridge of
        // its own (strength unverified).
        let joist = (x / SPACING).floor();
        let dx = x - (joist + 0.5) * SPACING;
        if dx.abs() < 0.03 {
            let k = (z / 0.23).round();
            let u = |s| rng.uniform_f64((joist + 50.0) as u32, (k + 50.0) as u32, s) - 0.5;
            let r2 = (dx - 0.012 * u(0)).powi(2) + (z - k * 0.23 - 0.03 * u(1)).powi(2);
            d *= 1.0 + 0.45 * (1.0 + u(2)) * (-r2 / (2.0 * 0.008_f64.powi(2))).exp();
        }
        // The air does not carry its soot evenly over the room.
        let p = v(x, 0.0, z);
        d * (1.0 + 0.22 * noise(571, p * 1.4, 3) + 0.12 * noise(572, p * 14.0, 3))
    };
    let depths: Vec<f64> = (0..nx * nz)
        .into_par_iter()
        .map(|k| cell(k % nx, k / nx))
        .collect();
    let darkest = depths.iter().copied().fold(1e-6, f64::max);
    let levels = 32usize;
    let mut bands: Vec<Surf> = vec![Surf::default(); levels];
    for (k, d) in depths.iter().enumerate() {
        let (i, j) = (k % nx, k / nx);
        // Neighbouring tones mix cell by cell, so that no step shows.
        let mix = rng.uniform_f64(k as u32, 7, 0);
        let b = ((d / darkest * (levels - 1) as f64 + mix) as usize).min(levels - 1);
        let (x, z) = (x0 + i as f64 * step, z0 + j as f64 * step);
        let s = &mut bands[b];
        let n = s.v.len() as u32;
        s.v.extend([
            v(x, y, z),
            v(x + step, y, z),
            v(x + step, y, z + step),
            v(x, y, z + step),
        ]);
        s.t.extend([[n, n + 1, n + 2], [n, n + 2, n + 3]]);
    }
    let paint = [0.78, 0.77, 0.74];
    // The room itself, without curtains, under the even sky of a winter day in both of its windows.
    let room = crate::find("room").ok_or("no room")?;
    let mut parts = room
        .build(cx.params, &[("curtain".into(), 0.0)], 0.0)?
        .primitives;
    let mut sky = Surf::grid(1, 1, false, |a, b| v(-3.1, -0.6 + 3.2 * a, -2.2 + 4.2 * b));
    sky.add(Surf::grid(1, 1, false, |a, b| {
        v(-2.6 + 4.2 * b, -0.6 + 3.2 * a, 3.7)
    }));
    let cloudy = rgb::sampled(|l| 6.0e7 * rgb::d65(l) / 100.0);
    parts.push(sky.with(matte([0.0; 3]).with_emission_spectrum(cloudy))?);
    for (k, s) in bands.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        let depth = darkest * k as f64 / (levels - 1) as f64;
        // Grey soot takes light evenly at all colours, a little more in the blue.
        let c = [
            paint[0] * (-depth).exp(),
            paint[1] * (-1.04 * depth).exp(),
            paint[2] * (-1.1 * depth).exp(),
        ];
        parts.push(s.with(stuff::plaster(c, 71)?)?);
    }
    // What an old ceiling has besides: a moulding round it and a lamp.
    let mut edge = cornice(v(x0, y, z0), v(x1, y, z0), v(0.0, 0.0, 1.0));
    edge.add(cornice(v(x1, y, z0), v(x1, y, z1), v(-1.0, 0.0, 0.0)));
    edge.add(cornice(v(x0, y, z0), v(x0, y, z1), v(1.0, 0.0, 0.0)));
    parts.push(edge.with(stuff::glaze([0.7, 0.68, 0.62], 0.3, 58)?)?);
    let lamp = v(0.55, y, 0.1);
    let mut foot = Surf::lathe(
        &[
            (0.0, -0.030),
            (0.150, -0.030),
            (0.156, -0.027),
            (0.158, -0.020),
            (0.158, 0.0),
        ],
        96,
    );
    foot.map(|p| p + lamp);
    parts.push(foot.round(stuff::glaze([0.62, 0.6, 0.55], 0.2, 59)?)?);
    // Opal glass bowl, dusty.
    let bowl: Vec<(f64, f64)> = (0..=24)
        .map(|k| {
            let (s, c) = (f64::from(k) / 24.0 * 0.5 * PI).sin_cos();
            (0.147 * s, -0.028 - 0.075 * c)
        })
        .collect();
    let mut bowl = Surf::lathe(&bowl, 96);
    bowl.map(|p| p + lamp);
    parts.push(bowl.round(stuff::glaze([0.76, 0.74, 0.68], 0.09, 60)?)?);
    Ok(parts.into())
}
