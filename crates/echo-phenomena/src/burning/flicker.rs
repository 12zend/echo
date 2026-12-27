//! Flame over a small dish of fuel that flickers by itself.
//!
//! Terms: PH-12-004, PH-12-008, PH-12-010

use std::f64::consts::PI;

use echo_atmos::air::{Obstacle, Place, Source};

use super::flame::{GLIMMER, evening, show};
use super::round::{Fuel, Region, Round};
use crate::shapes::{Surf, noise, v};
use crate::stuff::glaze;
use crate::surfaces::metal;
use crate::{Cx, Parts};

/// n-Heptane: heat of burning, J/kg, mixture of the sheet, and temperatures of the vapour and of the sheet,
/// K. The sheet is cooler than the adiabatic 2270 K because the soot radiates (unverified).
const HEAT: f64 = 44.6e6;
const SHEET: f64 = 0.062;
const KELVIN: (f64, f64) = (450.0, 1850.0);
/// Height of the rim of the dish, m.
const RIM: f64 = 0.024;
/// Time for the flame to find its rhythm, in periods.
const SETTLE: f64 = 4.0;

/// Rhythm of flames over pools of the diameter `d`: `f = 1.5/√d` (Cetegen & Ahmed 1993; unverified).
fn rhythm(d: f64) -> f64 {
    1.5 / d.sqrt()
}

fn box_of(d: f64, flux: f64) -> Region {
    Region {
        size: (2.8 * d, 6.6 * d),
        cells: 48,
        pool: (0.5 * d, flux),
    }
}

pub(super) fn build(cx: &Cx) -> Result<Parts, String> {
    let d = cx.get("diameter") * 1e-3;
    let flux = cx.get("rate") * 1e-3;
    let seed = cx.count("seed") as u64;
    let fuel = Fuel {
        sheet: SHEET,
        kelvin: KELVIN,
        soot: cx.get("soot") * 1e-6,
    };
    let region = box_of(d, flux);
    let mut gas = Round::new(&region, fuel);
    gas.run(SETTLE / rhythm(d) + cx.time);
    let area = 0.25 * PI * d * d;
    let watts = flux * area * HEAT;
    // All the heat leaves a sheet about as wide as the pool and four times as high, 0.6 mm thick.
    let sheet = 0.6e-3;
    let light = watts / (4.0 * PI * d * d) * GLIMMER / (4.0 * PI) / (sheet * (2.0 * PI).sqrt());
    let (wide, tall) = (1.15 * d, region.size.1);
    // The air of the room is never quite still: the flame leans a little, the more the higher.
    let lean = |y: f64, k: f64| {
        0.05 * d
            * (y / (3.0 * d)).powf(1.5)
            * noise(seed, v(y / (2.5 * d) - 6.0 * cx.time, k, 0.5), 2)
    };
    let volumes = show(
        cx,
        (v(-wide, RIM - 0.001, -wide), v(wide, RIM + tall, wide)),
        230,
        (light, 0.6),
        |p| {
            let y = p.y - RIM;
            let up = y.max(0.0);
            let r = (p.x - lean(up, 0.0)).hypot(p.z - lean(up, 7.0));
            gas.at(r, y, 1e-3)
        },
    )?;
    let r = 0.5 * d;
    // Spun steel dish with a rolled rim on a glazed tile.
    let base = 0.008;
    let dish = [
        (0.0, base),
        (0.80 * r, base),
        (0.90 * r, base + 0.0012),
        (r + 0.0006, RIM - 0.002),
        (r + 0.0018, RIM - 0.0012),
        (r + 0.0020, RIM - 0.0004),
        (r + 0.0012, RIM),
        (r + 0.0003, RIM - 0.0005),
        (r, RIM - 0.002),
        (0.97 * r, RIM - 0.006),
        (0.88 * r, base + 0.002),
        (0.0, base + 0.002),
    ];
    let fill = [
        (0.985 * r, RIM - 0.0024),
        (0.93 * r, RIM - 0.0030),
        (0.0, RIM - 0.0031),
    ];
    let tile = Surf::block(v(-0.052, 0.0, -0.052), v(0.052, base, 0.052), 0.0012);
    Ok(Parts {
        primitives: vec![
            Surf::lathe(&dish, 128).round(metal("Fe", 0.16)?)?,
            Surf::lathe(&fill, 96).round(glaze([0.16, 0.13, 0.08], 0.03, 95)?)?,
            tile.with(glaze([0.42, 0.44, 0.43], 0.10, 96)?)?,
            evening(cx, 150.0)?,
        ],
        volumes,
        sources: vec![Source {
            place: Place::Column {
                foot: [0.0, RIM + d, 0.0],
                radius: 0.5 * d,
                height: 2.0 * d,
            },
            // About a third leaves as radiation; a kilogram gives 1.44 kg of water.
            heat: 0.67 * watts,
            vapour: 1.44 * flux * area,
            smoke: [0.0; 2],
        }],
        obstacles: vec![Obstacle::Can([0.0; 3], [0.0, RIM, 0.0], r)],
        ..Parts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The flame finds the rhythm that is measured over pools: `f = 1.5/√d` Hz within a third (the scatter
    /// of the measurements is about a fifth), and its height goes up and down by more than half. This is the
    /// flame of the entry on its own grid, 12.6 Hz against 9.5; a finer grid comes nearer (10.8 against 8.7
    /// for 30 mm and 64 cells).
    #[test]
    fn flickers_as_pools_do() {
        let d = 0.025;
        let fuel = Fuel {
            sheet: SHEET,
            kelvin: KELVIN,
            soot: 1e-6,
        };
        let mut gas = Round::new(&box_of(d, 0.014), fuel);
        gas.run(SETTLE / rhythm(d));
        let dt = 0.004;
        let tall: Vec<f64> = (0..130)
            .map(|_| {
                gas.run(dt);
                gas.tall()
            })
            .collect();
        let (low, high) = tall
            .iter()
            .fold((1.0f64, 0.0f64), |a, &t| (a.0.min(t), a.1.max(t)));
        assert!(high > 1.5 * low, "{low} {high}");
        // Moments at which the neck closes: the height falls by a third at once.
        let shut: Vec<usize> = (1..tall.len())
            .filter(|&k| tall[k] < 0.67 * tall[k - 1])
            .collect();
        assert!(shut.len() >= 3, "{shut:?}");
        let f = (shut.len() - 1) as f64 / ((shut[shut.len() - 1] - shut[0]) as f64 * dt);
        assert!((f / rhythm(d) - 1.0).abs() < 0.33, "{f} {}", rhythm(d));
    }
}
