//! Gas ring that gets too little air: yellow tips over the blue feet.
//!
//! Terms: PH-12-028, PH-12-004

use std::f64::consts::PI;

use echo_atmos::air::{Obstacle, Place, Source};
use echo_chem::flame_phenomena::co_equilibrium_mole_fraction;

use super::flame::{Flame, GAS_HEAT, GLIMMER, Jet, NOTHING, both, show, text};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::glaze;
use crate::surfaces::metal;
use crate::{Cx, Parts};

/// Number of ports, their radius, and the radius and height of the ring they lie on.
const PORTS: usize = 28;
const PORT: f64 = 0.0018;
const RING: f64 = 0.038;
const HIGH: f64 = 0.034;
/// Parts of air for one part of methane, by volume and by mass.
const AIR: f64 = 9.52;
const AIR_MASS: f64 = 17.2;

/// Jet of one port when the gas of the power `watts` has drawn in the share `air` of the air it needs.
///
/// The air in the gas moves the sheet to the mixture `(1 + a A)/(1 + A)`. Soot needs more carbon than
/// 0.45 per oxygen atom (order of the measured limits, unverified), so it ends at `air ≈ 0.55`.
fn port(watts: f64, air: f64, soot: f64) -> Jet {
    let flow = watts / GAS_HEAT * (1.0 + air * AIR);
    Jet {
        radius: PORT,
        speed: flow / (PI * PORT * PORT),
        sheet: (1.0 + air * AIR_MASS) / (1.0 + AIR_MASS),
        kelvin: (500.0, 1950.0),
        soot: soot * (1.0 - 4.0 * 0.45 * air).max(0.0),
    }
}

/// Way of the hot gas from a port, that leaves it outwards and is bent up by its lift: `(outwards, up)` at
/// even steps of `ds`.
fn path(speed: f64, ds: f64, n: usize) -> Vec<(f64, f64)> {
    let (s, c) = 35f64.to_radians().sin_cos();
    // Hot gas of 1700 K, as in the buoyant jet; the push outwards wears off within some port widths.
    let lift = 9.81 * (1700.0 / 300.0 - 1.0);
    let (mut p, mut u) = ((0.0, 0.0), (speed * c, speed * s));
    (0..n)
        .map(|_| {
            let at = p;
            let w = u.0.hypot(u.1).max(0.05);
            let dt = ds / w;
            p = (p.0 + u.0 * dt, p.1 + u.1 * dt);
            u.1 += lift * dt;
            u.0 *= (-ds / (8.0 * PORT)).exp();
            at
        })
        .collect()
}

pub(super) fn build(cx: &Cx) -> Result<Parts, String> {
    let (watts, air) = (cx.get("power") * 1e3, cx.get("air") / 100.0);
    let seed = cx.count("seed") as u64;
    let each = watts / PORTS as f64;
    let co = co_equilibrium_mole_fraction(1.0 / air.max(1e-3)).map_err(text)?;
    // Three sizes of flames: no two ports are quite alike.
    let flames = [0.88, 1.0, 1.12].map(|k| Flame::new(&port(k * each, air, cx.get("soot") * 1e-6)));
    let flames = flames.into_iter().collect::<Result<Vec<_>, _>>()?;
    let ds = 5e-4;
    let tall = flames[2].tall;
    let way = path(port(each, air, 0.0).speed, ds, (1.35 * tall / ds) as usize);
    // Uneven draught of the room: push along x and z at 64 heights for every port.
    let rows = 1.5 * tall / 63.0;
    let push: Vec<[f64; 2]> = (0..PORTS * 64)
        .map(|i| {
            let (k, y) = ((i / 64) as f64, rows * (i % 64) as f64);
            let n = |q: f64| noise(seed, v(1.7 * k, y * 40.0 - 9.0 * cx.time, q), 2);
            // It moves the tips more than the feet.
            [n(0.0), n(5.0)].map(|n| n * 0.004 * y / 0.03)
        })
        .collect();
    let sizes: Vec<usize> = (0..PORTS)
        .map(|k| {
            let s = noise(seed + 1, v(3.1 * k as f64, 0.5, 0.5), 1);
            if s < -0.25 {
                0
            } else {
                usize::from(s > 0.25) + 1
            }
        })
        .collect();
    let near = |k: usize, p: V| -> [f64; 3] {
        let a = 2.0 * PI * k as f64 / PORTS as f64;
        let (s, c) = a.sin_cos();
        if (p.x * c + p.z * s - RING).abs() > 0.03 || (p.z * c - p.x * s).abs() > 0.02 {
            return NOTHING;
        }
        let h = ((p.y - HIGH) / rows).clamp(0.0, 62.99);
        let (i, w) = (k * 64 + h as usize, h.fract());
        let q = |c: usize| (1.0 - w) * push[i][c] + w * push[i + 1][c];
        let p = p - v(q(0), 0.0, q(1));
        let (out, side, y) = (p.x * c + p.z * s - RING, p.z * c - p.x * s, p.y - HIGH);
        // Nearest point of the way.
        let (mut best, mut at) = (f64::INFINITY, 0);
        let from = way.partition_point(|q| q.1 < y - 0.006);
        for (i, q) in way.iter().enumerate().skip(from) {
            if q.1 > y + 0.006 {
                break;
            }
            let d = (out - q.0).powi(2) + (y - q.1).powi(2);
            if d < best {
                (best, at) = (d, i);
            }
        }
        if best > 1e-4 || at == 0 && (out < 0.0 || y < 0.0) {
            return NOTHING;
        }
        flames[sizes[k]].at((best + side * side).sqrt(), at as f64 * ds)
    };
    let field = |p: V| {
        let turn = p.z.atan2(p.x) / (2.0 * PI) * PORTS as f64;
        let k = turn.round();
        let wrap = |k: f64| k.rem_euclid(PORTS as f64) as usize;
        if p.x.hypot(p.z) < 0.6 * RING {
            return NOTHING;
        }
        let other = if turn > k { k + 1.0 } else { k - 1.0 };
        both(near(wrap(k), p), near(wrap(other), p))
    };
    // Light of the feet: heat of one port over the lower part of its sheet, 0.6 mm thick.
    let sheet = 0.6e-3;
    let area = 2.0 * PI * PORT * 1.5 * flames[1].tall;
    let light = each / area * GLIMMER / (4.0 * PI) / (sheet * (2.0 * PI).sqrt());
    let w = RING + 0.028;
    let volumes = show(
        cx,
        (v(-w, HIGH - 0.004, -w), v(w, HIGH + 1.5 * tall, w)),
        161,
        (light, 0.6),
        field,
    )?;
    // Cap with the ports, the head below it, the bowl, the grate and the top of the stove.
    let cap = [
        (0.0, 0.020),
        (RING - 0.004, 0.020),
        (RING - 0.002, HIGH - 0.006),
        (RING + 0.0005, HIGH - 0.004),
        (RING + 0.0005, HIGH + 0.003),
        (RING - 0.002, HIGH + 0.006),
        (0.6 * RING, HIGH + 0.0085),
        (0.0, HIGH + 0.009),
    ];
    let head = [
        (0.0, 0.0),
        (RING + 0.012, 0.0),
        (RING + 0.012, 0.004),
        (RING + 0.004, 0.008),
        (RING + 0.004, 0.018),
        (RING - 0.006, 0.0215),
        (0.0, 0.0215),
    ];
    let mut holes = Surf::default();
    for k in 0..PORTS {
        let (s, c) = (2.0 * PI * k as f64 / PORTS as f64).sin_cos();
        let q = |r: f64| v(r * c, HIGH, r * s);
        holes.add(Surf::tube(&[q(RING - 0.002), q(RING + 0.0008)], 14, |_| {
            PORT
        }));
    }
    let mut grate = Surf::default();
    for k in 0..4 {
        let (s, c) = (0.5 * PI * f64::from(k) + 0.25 * PI).sin_cos();
        let q = |r: f64, y: f64| v(r * c, y, r * s);
        grate.add(Surf::tube(
            &[
                q(0.125, 0.004),
                q(0.123, 0.045),
                q(0.118, 0.058),
                q(0.108, 0.064),
                q(0.030, 0.066),
            ],
            12,
            |i| if i == 4 { 0.003 } else { 0.0042 },
        ));
    }
    let hoop: Vec<V> = (0..=96)
        .map(|i| {
            let (s, c) = (2.0 * PI * f64::from(i) / 96.0).sin_cos();
            v(0.125 * c, 0.006, 0.125 * s)
        })
        .collect();
    grate.add(Surf::tube(&hoop, 12, |_| 0.0045));
    let top = Surf::block(v(-0.21, -0.03, -0.18), v(0.21, 0.0, 0.18), 0.004);
    let gas = watts / GAS_HEAT;
    Ok(Parts {
        primitives: vec![
            Surf::lathe(&cap, 128).with(glaze([0.035, 0.035, 0.04], 0.28, 71)?)?,
            Surf::lathe(&head, 128).with(metal("Al", 0.32)?)?,
            holes.with(crate::surfaces::matte([0.01; 3]))?,
            grate.with(glaze([0.03, 0.03, 0.032], 0.4, 73)?)?,
            top.with(metal("Cr", 0.22)?)?,
        ],
        volumes,
        sources: vec![Source {
            place: Place::Column {
                foot: [0.0, HIGH + 0.02, 0.0],
                radius: RING + 0.01,
                height: 0.04,
            },
            // What stays as CO has not given its last 283 of 802 kJ/mol; nitrogen carries the rest.
            heat: 0.85 * watts * (1.0 - 283.0 / 802.0 * co),
            vapour: 2.0 * 0.748 * gas,
            smoke: [0.0; 2],
        }],
        obstacles: vec![Obstacle::Can([0.0; 3], [0.0, HIGH, 0.0], RING)],
        ..Parts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glow(air: f64) -> (f64, f64) {
        let f = Flame::new(&port(125.0, air, 1e-6)).unwrap();
        let soot = (0..200)
            .map(|i| f.at(0.0, f.tall * f64::from(i) / 200.0)[0])
            .sum();
        (soot, f.tall)
    }

    /// More air in the gas makes the flame short and takes its yellow; a well set burner draws in 50 to
    /// 60 % of the air and has no yellow at all.
    #[test]
    fn air_in_the_gas_takes_the_yellow() {
        let (poor, good) = (glow(0.12), glow(0.6));
        assert!(poor.0 > 0.0 && good.0 == 0.0);
        assert!(poor.1 > 1.5 * good.1, "{} {}", poor.1, good.1);
    }

    /// The sheet burns all the gas with all the air: a kilogram of fuel with 17.2 of air.
    #[test]
    fn sheet_holds_the_right_mixture() {
        for air in [0.0, 0.3, 0.7] {
            let z = port(100.0, air, 0.0).sheet;
            // One part of the stream holds 1/(1 + aA) fuel.
            let fuel = z / (1.0 + air * AIR_MASS);
            assert!((fuel / (1.0 - fuel) * AIR_MASS - 1.0).abs() < 1e-12);
        }
    }
}
