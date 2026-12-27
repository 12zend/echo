//! Gas ring that gets too little air: yellow tips over the blue feet.
//!
//! Terms: PH-12-028, PH-12-004

use std::f64::consts::PI;

use echo_atmos::air::{Obstacle, Place, Source};
use echo_chem::flame_phenomena::co_equilibrium_mole_fraction;
use echo_core::rng::Rng;

use super::flame::{Flame, GAS_HEAT, GLIMMER, Jet, NOTHING, both, evening, show, text};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::glaze;
use crate::surfaces::{matte, metal};
use crate::{Cx, Parts};

/// Number of ports, their radius, and the radius and height of the ring they lie on.
const PORTS: usize = 30;
const PORT: f64 = 0.0023;
const RING: f64 = 0.038;
const HIGH: f64 = 0.040;
/// Height of the steel top above the worktop.
const TOP: f64 = 0.007;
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
        // The soot radiates: such flames stay well below the 2230 K of the adiabatic sheet (unverified).
        kelvin: (500.0, 1780.0),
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

/// Places of the burners on the hob and their size against the lit one.
const BURNERS: [([f64; 2], f64); 3] = [
    ([0.0, 0.0], 1.0),
    ([0.255, -0.02], 0.8),
    ([0.06, -0.255], 0.8),
];

/// Head of a burner with its cap: aluminium, black parts and the holes.
fn burner(alloy: &mut Surf, black: &mut Surf, dark: &mut Surf, at: [f64; 2], k: f64) {
    let to = v(at[0], 0.0, at[1]);
    let r = RING * k;
    let head = [
        (0.0, 0.0),
        (r + 0.014, 0.0),
        (r + 0.014, TOP - 0.001),
        (r + 0.012, TOP + 0.001),
        (r + 0.005, TOP + 0.003),
        (r + 0.003, TOP + 0.005),
        (r + 0.003, HIGH - 0.013),
        (r + 0.002, HIGH - 0.012),
        (r - 0.004, HIGH - 0.011),
        (r - 0.004, HIGH - 0.007),
        (r + 0.0003, HIGH - 0.005),
        (r + 0.0005, HIGH + 0.0035),
        (0.0, HIGH + 0.0035),
    ];
    let cap = [
        (0.0, HIGH + 0.0030),
        (r + 0.0005, HIGH + 0.0036),
        (r + 0.0015, HIGH + 0.0045),
        (r + 0.0015, HIGH + 0.0062),
        (r + 0.0002, HIGH + 0.0076),
        (r - 0.004, HIGH + 0.0082),
        (0.55 * r, HIGH + 0.0078),
        (0.0, HIGH + 0.0076),
    ];
    let put = |list: &mut Surf, mut s: Surf| {
        s.map(|p| p + to);
        list.add(s);
    };
    put(alloy, Surf::lathe(&head, 128));
    put(black, Surf::lathe(&cap, 128));
    let ports = (PORTS as f64 * k) as usize;
    for i in 0..ports {
        let (s, c) = (2.0 * PI * i as f64 / ports as f64).sin_cos();
        let q = |r: f64| v(r * c, HIGH, r * s);
        put(
            dark,
            Surf::tube(&[q(r - 0.002), q(r + 0.0008)], 14, |_| PORT * k),
        );
    }
}

/// Built-in hob: the pressed steel top, the aluminium of the burners, the black iron and the holes.
fn hob() -> (Surf, Surf, Surf, Surf) {
    let smooth = |x: f64| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    // Steel top with a shallow well around every burner and a rounded edge.
    let (lo, hi) = ([-0.165, -0.385], [0.385, 0.150]);
    let (mid, half) = (
        [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])],
        [0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1])],
    );
    let mut steel = Surf::heights((half[0], half[1]), (275, 268), |x, z| {
        let p = [x + mid[0], z + mid[1]];
        let edge = (half[0] - x.abs()).min(half[1] - z.abs());
        let mut y = TOP * (1.0 - (1.0 - edge / 0.008).max(0.0).powi(2)).sqrt();
        for (at, k) in BURNERS {
            let r = (p[0] - at[0]).hypot(p[1] - at[1]);
            y -= 0.0042 * (1.0 - smooth((r - 0.086 * k) / 0.012)) * smooth(edge / 0.01);
        }
        y
    });
    steel.map(|p| p + v(mid[0], 0.0, mid[1]));
    let (mut alloy, mut iron, mut dark) = Default::default();
    for (at, k) in BURNERS {
        burner(&mut alloy, &mut iron, &mut dark, at, k);
    }
    // Pan supports of cast iron: a frame on feet, and fingers that reach over the burner.
    let mut bar = |a: [f64; 3], b: [f64; 3]| {
        iron.add(Surf::block(
            v(a[0], a[1], a[2]),
            v(b[0], b[1], b[2]),
            0.0014,
        ));
    };
    for (at, k) in BURNERS {
        let (w, d, f) = (0.118 * k + 0.004, 0.0045, 0.032 * k);
        let (x, z) = (at[0], at[1]);
        for s in [-1.0, 1.0] {
            let c = s * w;
            bar([x - w - d, 0.034, z + c - d], [x + w + d, 0.046, z + c + d]);
            bar([x + c - d, 0.034, z - w - d], [x + c + d, 0.046, z + w + d]);
            for q in [-1.0, 1.0] {
                bar(
                    [x + c - d, 0.004, z + q * w - d],
                    [x + c + d, 0.036, z + q * w + d],
                );
            }
            let (a, b) = if s < 0.0 { (-w - d, -f) } else { (f, w + d) };
            bar([x + a, 0.045, z - 0.0032], [x + b, 0.060, z + 0.0032]);
            bar([x - 0.0032, 0.045, z + a], [x + 0.0032, 0.060, z + b]);
        }
    }
    (steel, alloy, iron, dark)
}

/// What boiled over and dried: flat spots on the steel, by chance.
fn crumbs(seed: u64) -> Surf {
    let rng = Rng::new(seed, 4_913);
    let mut all = Surf::default();
    for i in 0..46 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let (a, r) = (2.0 * PI * u(0), 0.055 + 0.11 * u(1).sqrt());
        let size = 0.0004 + 0.0028 * u(2).powi(4);
        // On the level steel or in the well around the burner.
        let t = ((r - 0.086) / 0.012).clamp(0.0, 1.0);
        let y = TOP - 0.0042 * (1.0 - t * t * (3.0 - 2.0 * t));
        all.add(Surf::grid(20, 3, true, |q, w| {
            let b = 2.0 * PI * q;
            let round = 1.0 + 0.35 * noise(seed + 5, v(b.cos(), b.sin(), f64::from(i)) * 1.3, 2);
            let s = size * round * (1.0 - w);
            let high = 0.0003 * (1.0 - (1.0 - w).powi(3)) * (size / 0.001).min(1.0);
            v(
                r * a.cos() + s * b.cos(),
                y + high,
                r * a.sin() - s * b.sin(),
            )
        }));
    }
    all
}

/// Steel pot on the burner at the back.
fn pot() -> Surf {
    let ([x, z], _) = BURNERS[2];
    let foot = 0.0602;
    let side = [
        (0.0, foot),
        (0.080, foot),
        (0.087, foot + 0.003),
        (0.090, foot + 0.010),
        (0.090, foot + 0.118),
        (0.093, foot + 0.120),
        (0.093, foot + 0.1215),
        (0.0885, foot + 0.1215),
        (0.0885, foot + 0.010),
        (0.0, foot + 0.004),
    ];
    let mut s = Surf::lathe(&side, 160);
    s.map(|p| p + v(x, 0.0, z));
    s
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
        190,
        (light, 0.6),
        field,
    )?;
    let (steel, alloy, iron, dark) = hob();
    let primitives = vec![
        steel.round(metal("Fe", 0.13)?)?,
        alloy.with(metal("Al", 0.24)?)?,
        iron.with(glaze([0.022, 0.022, 0.024], 0.34, 73)?)?,
        dark.with(matte([0.012; 3]))?,
        crumbs(cx.count("seed") as u64).with(glaze([0.10, 0.05, 0.02], 0.25, 74)?)?,
        pot().with(metal("Cr", 0.07)?)?,
        evening(cx, 900.0)?,
    ];
    let gas = watts / GAS_HEAT;
    Ok(Parts {
        primitives,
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
