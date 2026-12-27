//! Dust and soot that the cold parts of a ceiling gather.

use echo_core::units::{Length, Quantity, Temperature};
use echo_thermo::equilibrium::transport::Thermophoresis;

use crate::shapes::{Surf, v};
use crate::{Cx, Parts, stuff};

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

pub(super) fn ghost_lines(cx: &Cx) -> Result<Parts, String> {
    let (room, attic) = (cx.get("room"), cx.get("attic"));
    let insulation = cx.get("insulation") * 1e-3;
    let years = cx.get("years");
    // Optical depth of the soot that a drift of 1 m/s would bring in a year (unverified: chosen so
    // that ten years of candles and heating give grey lines, as in photographs of such ceilings).
    let per = 4.0e3;
    let (x0, x1, z0, z1) = (-2.3, 2.1, -1.5, 2.9);
    let y = 1.81 - 0.0005;
    let step = 0.004;
    let levels = 24usize;
    let mut bands: Vec<Surf> = vec![Surf::default(); levels];
    let mut darkest: f64 = 0.0;
    let columns: Vec<(f64, f64)> = {
        let mut out = Vec::new();
        let mut x = x0;
        while x < x1 {
            let t = ceiling_temperature(x + 0.5 * step, room, attic, insulation);
            let depth = per * years * drift(room, t)?;
            darkest = darkest.max(depth);
            out.push((x, depth));
            x += step;
        }
        out
    };
    let top = darkest.max(1e-6);
    for (x, depth) in &columns {
        let k = ((depth / top) * (levels - 1) as f64).round() as usize;
        bands[k].add(Surf::cuboid(v(*x, y - 0.001, z0), v(x + step, y, z1)));
    }
    let paint = [0.78, 0.77, 0.74];
    let mut parts = Vec::new();
    for (k, s) in bands.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        let depth = top * k as f64 / (levels - 1) as f64;
        // Grey soot takes light evenly at all colours, a little more in the blue.
        let c = [
            paint[0] * (-depth).exp(),
            paint[1] * (-1.04 * depth).exp(),
            paint[2] * (-1.1 * depth).exp(),
        ];
        parts.push(s.with(stuff::plaster(c, 71)?)?);
    }
    Ok(parts.into())
}
