//! Charred end of a log: blocks between shrinkage cracks, with embers deep inside.
//!
//! Terms: PH-12-024

use std::f64::consts::PI;

use echo_atmos::air::{Obstacle, Place, Source};
use echo_chem::fire_dynamics::char_depth;
use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::{Quantity, Time, Velocity};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::grain::Grain;
use echo_light::integrator::{Material, Primitive};
use rayon::prelude::*;

use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, Kit, fractal, grain, oak};
use crate::surfaces::matte;
use crate::{Cx, Parts, rgb};

/// Radius and length of the log, m.
const RADIUS: f64 = 0.055;
const LONG: f64 = 0.36;

/// Temperature (K) of glowing char that gets `flux` (W/m²) from its own burning and sees the cold room with
/// the share `open` of what a flat face sees: `q = open (ε σ (T⁴ − T₀⁴) + h (T − T₀))`.
fn ember(flux: f64, open: f64, sigma: f64) -> f64 {
    let (mut lo, mut hi) = (293.0, 2500.0);
    for _ in 0..40 {
        let t = 0.5 * (lo + hi);
        let lost = open * (0.9 * sigma * (f64::powi(t, 4) - 293f64.powi(4)) + 10.0 * (t - 293.0));
        if lost < flux { lo = t } else { hi = t }
    }
    lo
}

/// Share of the room that the ground of a crack sees, as deep as `depth` and as wide as `width`: Hottel's
/// crossed strings for a long slot.
fn opening(depth: f64, width: f64) -> f64 {
    let s = depth / width.max(1e-9);
    (1.0 + s * s).sqrt() - s
}

/// Blocks of the char: distance from the nearest crack in shares of a block, and a number of the block.
/// They are the cells around points that lie in rows shifted like bricks, each moved a little.
fn blocks(rng: &Rng, x: f64, a: f64, turns: usize) -> (f64, u32) {
    let (i, j) = (x.floor() as i64, a.floor() as i64);
    let mut best = (f64::INFINITY, 0u32);
    let mut points = [(0.0, 0.0, 0u32); 25];
    for (n, p) in points.iter_mut().enumerate() {
        let (p0, q0) = (i + n as i64 % 5 - 2, j + n as i64 / 5 - 2);
        let q = q0.rem_euclid(turns as i64) as u32;
        let u = |k| rng.uniform_f64((p0 + 1000) as u32, q, k);
        *p = (
            p0 as f64 + 0.5 * f64::from(q % 2) + 0.25 + 0.5 * u(0),
            q0 as f64 + 0.2 + 0.6 * u(1),
            ((p0 + 1000) as u32) << 10 | q,
        );
        let d = (p.0 - x).powi(2) + (p.1 - a).powi(2);
        if d < best.0 {
            best = (d, p.2);
        }
    }
    let own = points
        .iter()
        .find(|p| p.2 == best.1)
        .copied()
        .unwrap_or(points[12]);
    // Distance from the line half way to each neighbour.
    let edge = points
        .iter()
        .filter(|p| p.2 != best.1)
        .map(|p| {
            let (dx, da) = (p.0 - own.0, p.1 - own.1);
            let long = (dx * dx + da * da).sqrt();
            ((0.5 * (p.0 + own.0) - x) * dx + (0.5 * (p.1 + own.1) - a) * da) / long
        })
        .fold(f64::INFINITY, f64::min);
    (edge.max(0.0), best.1)
}

/// A point of the round face: place, temperature (K), whiteness by ash, depth of the char (m).
type Node = (V, f64, f64, f64);

fn quad(s: &mut Surf, q: [V; 4]) {
    let n = s.v.len() as u32;
    s.v.extend(q);
    s.push(n, n + 1, n + 2);
    s.push(n, n + 2, n + 3);
}

/// Depth (m) of the furrows between the plates of the bark at a place on the round face: long cracks that
/// wander and part, and shorter ones across. A few millimetres on a stem of this size (unverified).
fn furrow(seed: u64, p: V) -> f64 {
    let gap = |n: f64, w: f64| (-(n / w).powi(2)).exp();
    let bend = v(0.0, 1.0, 1.0) * (0.3 * noise(seed, p * 30.0, 2));
    let long = noise(seed + 1, v(p.x * 7.0, p.y * 95.0, p.z * 95.0) + bend, 3);
    let cross = noise(seed + 2, v(p.x * 42.0, p.y * 60.0, p.z * 60.0), 3);
    let scales = noise(seed + 3, v(p.x * 160.0, p.y * 330.0, p.z * 330.0), 3);
    4.4e-3 * gap(long, 0.13) + 0.8e-3 * gap(cross, 0.06) + 0.9e-3 * scales
}

/// Dry bark, grey outside and brown in the furrows, on the round face of a log along `x`.
fn bark(seed: u32) -> Result<Material, String> {
    Kit {
        tones: [
            [0.035, 0.024, 0.016],
            [0.1, 0.073, 0.052],
            [0.19, 0.155, 0.12],
        ]
        .map(rgb::reflectance)
        .to_vec(),
        tone: grain(
            0.5,
            (0.0, 1.0),
            vec![
                fractal([0.05, 0.012, 0.012], 5, 0.7, seed),
                fractal([0.09; 3], 3, 0.25, seed + 1),
            ],
        ),
        index: 1.4,
        alpha: Grain::even(0.8),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.006, 0.002, 0.002], 3, 5.0e-4, seed + 2)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Matter with the mean colour `c`, blotched in the size `size`.
fn blotched(
    c: [f64; 3],
    spread: f64,
    size: f64,
    relief: f64,
    seed: u32,
) -> Result<Material, String> {
    Kit {
        tones: [1.0 - spread, 1.0, 1.0 + spread]
            .map(|k| rgb::reflectance(c.map(|x| k * x)))
            .to_vec(),
        tone: grain(
            0.5,
            (0.0, 1.0),
            vec![
                fractal([size; 3], 6, 0.5, seed),
                fractal([0.12 * size; 3], 3, 0.2, seed + 1),
            ],
        ),
        index: 1.35,
        alpha: Grain::even(0.8),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.1 * size; 3], 4, relief, seed + 2)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Height of the fireplace: a bed of ash with lumps that ends in the soil.
fn bed(seed: u64, x: f64, z: f64) -> f64 {
    let p = v(x, 0.0, z);
    let r = (x * 0.85).hypot(z + 0.1) + 0.05 * noise(seed, p * 9.0, 3);
    let t = ((0.42 - r) / 0.16).clamp(0.0, 1.0);
    let ash = t * t * (3.0 - 2.0 * t);
    ash * (0.018 + 0.016 * noise(seed + 1, p * 17.0, 4) + 0.006 * noise(seed + 2, p * 90.0, 4))
        + (1.0 - ash) * 0.02 * noise(seed + 3, p * 3.0, 5)
}

/// Fireplace around the log: ash, crumbs of charcoal, a ring of sooty stones and the soil.
fn fireplace(rng: &Rng, seed: u64) -> Result<Vec<Primitive>, String> {
    let ground = |x: f64, z: f64| bed(seed + 20, x, z);
    let mut whole = Surf::heights((3.0, 3.0), (900, 900), |_, _| 0.0);
    // Fine near the middle, coarse outside.
    whole.map(|p| {
        let q = |a: f64| 0.55 * a / 3.0 + 2.45 * (a / 3.0).powi(3);
        let (x, z) = (q(p.x), q(p.z));
        v(x, ground(x, z), z)
    });
    let is_ash = |p: V| {
        let r = (p.x * 0.85).hypot(p.z + 0.1) + 0.05 * noise(seed + 20, v(p.x, 0.0, p.z) * 9.0, 3);
        r + 0.05 * noise(seed + 30, v(p.x, 0.0, p.z) * 45.0, 4) < 0.36
    };
    let (ash, soil): (Vec<_>, Vec<_>) =
        whole.t.iter().partition(|t| is_ash(whole.v[t[0] as usize]));
    let of = |t: Vec<[u32; 3]>| Surf {
        v: whole.v.clone(),
        t,
    };
    let mut out = vec![
        // Wood ash: pale grey with bits of char (representative, unverified).
        of(ash).round(blotched([0.27, 0.25, 0.225], 0.8, 0.07, 2.0e-3, 640)?)?,
        of(soil).round(stuff::soil(0.35, 641)?)?,
    ];
    // Angular crumbs of char and rounded stones.
    let lump = |k: u32, rough: f64, square: f64| -> Result<_, String> {
        let u = |j| rng.uniform_f64(k, 300, j);
        let ball = echo_light::geometry::icosphere(1.0, 4).map_err(|e| format!("{e:?}"))?;
        let shape = v(1.0, 0.55 + 0.3 * u(0), 0.6 + 0.35 * u(1));
        let mut s = Surf {
            v: ball.vertices,
            t: ball.triangles,
        };
        s.map(|p| {
            let cube = p.x.abs().max(p.y.abs()).max(p.z.abs());
            let round = 1.0 - square + square / cube.max(0.6);
            let q = p
                * (round
                    + rough * noise(400 + u64::from(k), p * 1.3, 2)
                    + 0.3 * rough * noise(500 + u64::from(k), p * 5.0, 3));
            v(q.x * shape.x, q.y * shape.y, q.z * shape.z)
        });
        shared(s, true)
    };
    let crumbs = (0..8)
        .map(|k| lump(k, 0.75, 0.75))
        .collect::<Result<Vec<_>, _>>()?;
    let stones = (20..26)
        .map(|k| lump(k, 0.24, 0.35))
        .collect::<Result<Vec<_>, _>>()?;
    let mut bits: [Vec<HerdCopy>; 2] = Default::default();
    for i in 0..9000u32 {
        let u = |j| rng.uniform_f64(i, 301, j);
        let a = 2.0 * PI * u(0);
        let (x, z) = (
            0.62 * u(1).powf(0.6) * a.cos(),
            0.56 * u(1).powf(0.6) * a.sin() - 0.1,
        );
        // Many small ones, few large ones.
        let size = 0.0007 / (1.0 - 0.965 * u(2)).powf(0.85);
        bits[usize::from(u(6) < 0.35)].push(HerdCopy {
            mesh: (8.0 * u(3)) as u32,
            rotation: upright(v(u(4) - 0.5, 0.6, u(5) - 0.5), 2.0 * PI * u(7)),
            scale: size,
            position: v(x, ground(x, z) + 0.25 * size, z),
        });
    }
    let [black, grey] = bits;
    out.push(herd(
        crumbs.clone(),
        black,
        blotched([0.03, 0.028, 0.027], 0.5, 0.8, 0.02, 650)?,
    ));
    out.push(herd(
        crumbs,
        grey,
        blotched([0.25, 0.24, 0.23], 0.7, 0.8, 0.02, 655)?,
    ));
    let ring = (0..13u32)
        .map(|i| {
            let u = |j| rng.uniform_f64(i, 302, j);
            let a = 2.0 * PI * (f64::from(i) + 0.4 * u(0)) / 13.0;
            let size = 0.062 + 0.04 * u(1);
            let (x, z) = (0.62 * a.cos(), 0.58 * a.sin() - 0.1);
            HerdCopy {
                mesh: (6.0 * u(3)) as u32,
                rotation: upright(
                    v(0.4 * (u(4) - 0.5), 1.0, 0.4 * (u(5) - 0.5)),
                    2.0 * PI * u(6),
                ),
                scale: size,
                position: v(x, ground(x, z) + 0.35 * size, z),
            }
        })
        // None between the camera and the log.
        .filter(|c| c.position.z < 0.12)
        .collect();
    out.push(herd(
        stones,
        ring,
        blotched([0.1, 0.092, 0.082], 0.9, 0.9, 0.04, 660)?,
    ));
    Ok(out)
}

pub(super) fn build(cx: &Cx) -> Result<Parts, String> {
    let minutes = cx.get("minutes");
    let rate = cx.get("rate") * 1e-3 / 60.0;
    let flux = cx.get("burning") * 1e3;
    let seed = cx.count("seed") as u64;
    let sigma = cx.si("const.sigma_SB")?;
    let depth = |s: f64| char_depth(Velocity::new(rate), Time::new(s)).value();
    // The blocks keep the size that the cracks had when they opened: about the depth of the char.
    let size = 1.15 * depth(60.0 * minutes).max(2e-3);
    let turns = 2 * (PI * RADIUS / size).round().max(2.0) as usize;
    let long = 1.25 * size;
    let rng = Rng::new(seed, 4_913);
    let (nu, nw) = (900usize, 760usize);
    // The fire was at the right end (positive x) and has eaten its way to the left.
    let exposed = |x: f64, a: f64| {
        let edge = 0.03 + 0.035 * noise(seed + 1, v(x * 12.0, a.cos() * 1.3, a.sin() * 1.3), 3);
        let s = ((x + LONG / 2.0 - 0.30 * LONG - edge) / 0.10).clamp(0.0, 1.0);
        (60.0 * minutes + cx.time) * s * s * (3.0 - 2.0 * s)
    };
    let face = |x: f64, a: f64| -> Node {
        let char = depth(exposed(x, a));
        let (cos, sin) = (a.cos(), a.sin());
        let at = |r: f64| v(x, r * cos, r * sin);
        let around = at(RADIUS);
        let rough = noise(seed + 2, around * 60.0, 4);
        let wood = RADIUS * (1.0 + 0.035 * noise(seed + 3, around * 14.0, 3)) + 0.0012 * rough;
        // Furrows of the bark run along the log and are lost where it burns away.
        let wood = wood - furrow(seed + 9, around) * (1.0 - char / 5e-3).clamp(0.0, 1.0);
        if char < 2e-4 {
            return (at(wood), 293.0, 0.0, char);
        }
        // Cracks wander a little.
        let bend = |k: u64| 0.22 * noise(seed + k, around * (1.4 / size), 3);
        let (edge, id) = blocks(
            &rng,
            (x + LONG) / long + bend(4),
            a / (2.0 * PI) * turns as f64 + bend(5),
            turns,
        );
        let own = |k| rng.uniform_f64(id, 7, k);
        let grown = (char / size).min(1.0);
        // Half width of a crack against the block: char has lost about a fifth of its width.
        let half = 0.10 * grown * (0.6 + 0.8 * own(0));
        let down = char * 0.75;
        let into = (1.0 - (edge - half) / 0.05).clamp(0.0, 1.0);
        let dome = 0.10 * size * grown * (1.0 - (edge / 0.5).min(1.0)).powi(2);
        let fine = 0.0005
            * noise(
                seed + 6,
                v(x * 260.0, around.y * 900.0, around.z * 900.0),
                3,
            );
        // Char is burnt away from outside: the log grows thin.
        let lost = 0.45 * char + 0.12 * size * grown * (own(1) - 0.5);
        let r = wood - lost - dome + fine - into * into * (3.0 - 2.0 * into) * down;
        // What a place at this depth sees of the room.
        let open = opening(into * down, (2.0 * half * size).max(1e-4)).max(0.12);
        // Air comes to some parts of the log more than to others, and the draught changes.
        let draught = v(0.0, 0.02 * cx.time, 0.0);
        let air =
            (0.62 + 0.75 * noise(seed + 7, around * 22.0 + draught, 3) + 0.25 * (own(2) - 0.5))
                .clamp(0.05, 1.2);
        let t = ember(flux * air * grown, open, sigma);
        // Ash stays where the char is hottest and nothing brushes it off.
        let ash = ((air - 0.55) * 1.6 + 0.5 * noise(seed + 8, around * 210.0, 3)).clamp(0.0, 1.0)
            * (1.0 - into)
            * grown;
        (at(r), t, ash, char)
    };
    let nodes: Vec<Node> = (0..(nu + 1) * (nw + 1))
        .into_par_iter()
        .map(|k| {
            let (i, j) = (k % (nu + 1), k / (nu + 1));
            face(
                LONG * (i as f64 / nu as f64 - 0.5),
                2.0 * PI * (j % nw) as f64 / nw as f64,
            )
        })
        .collect();
    let (low, wide, bins, ashes) = (760.0, 30.0, 18usize, 5usize);
    let (mut skin, mut brown) = (Surf::default(), Surf::default());
    // By temperature and by ash.
    let mut coal: Vec<Surf> = vec![Surf::default(); (bins + 1) * ashes];
    let mut heat = 0.0;
    for j in 0..nw {
        for i in 0..nu {
            let at = |i: usize, j: usize| &nodes[j * (nu + 1) + i];
            let q = [at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)];
            let p = q.map(|n| n.0);
            let mean = |f: fn(&Node) -> f64| 0.25 * q.iter().map(|n| f(n)).sum::<f64>();
            let char = mean(|n| n.3);
            let u = rng.uniform_f64(i as u32, j as u32, 9) - 0.5;
            // Bark turns brown and then black within the first half millimetre.
            if char + 1.5e-4 * u < 1e-4 {
                quad(&mut skin, p);
            } else if char + 3e-4 * u < 4.5e-4 {
                quad(&mut brown, p);
            } else {
                let t = mean(|n| n.1);
                let hot = (((t - low) / wide + u).max(-1.0) + 1.0) as usize;
                let grey = (mean(|n| n.2) * (ashes - 1) as f64 + 0.5 + 0.8 * u).max(0.0) as usize;
                quad(&mut coal[hot.min(bins) * ashes + grey.min(ashes - 1)], p);
                heat += (p[1] - p[0]).cross(p[3] - p[0]).norm() * 10.0 * (t - 293.0);
            }
        }
    }
    // It has sunk a little into the ash.
    let y = RADIUS + 0.006;
    let raise = |s: &mut Surf| s.map(|p| v(p.x, p.y + y, p.z));
    let mut primitives = Vec::new();
    for (mut s, m) in [(skin, bark(61)?), (brown, matte([0.055, 0.032, 0.02]))] {
        if !s.t.is_empty() {
            raise(&mut s);
            primitives.push(s.round(m)?);
        }
    }
    let planck = cx.planck()?;
    for (k, mut s) in coal.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        raise(&mut s);
        let (hot, grey) = (k / ashes, (k % ashes) as f64 / (ashes - 1) as f64);
        // Black char, up to pale grey ash.
        let mut m = matte([0.017, 0.016, 0.0155].map(|c: f64| c + 0.42 * grey.powf(1.6)));
        if hot > 0 {
            let t = Quantity::new(low + wide * (hot as f64 - 0.5));
            // The thin ash hides part of the glow.
            let through = 0.9 * (1.0 - 0.6 * grey);
            m = m.with_emission_spectrum(rgb::sampled(|l| {
                through * echo_optmat::emission::planck::spectral_radiance(&planck, l, t).value()
            }));
        }
        primitives.push(s.round(m)?);
    }
    // Sawn end on the left, burnt end on the right.
    for (end, m) in [(0usize, oak(0.0, 62)?), (nu, matte([0.03, 0.028, 0.026]))] {
        let x = LONG * (end as f64 / nu as f64 - 0.5);
        let mut s = Surf::default();
        s.v.push(v(x, 0.0, 0.0));
        s.v.extend((0..nw).map(|j| nodes[j * (nu + 1) + end].0));
        for j in 0..nw as u32 {
            let (a, b) = (1 + j, 1 + (j + 1) % nw as u32);
            if end == 0 {
                s.push(0, b, a);
            } else {
                s.push(0, a, b);
            }
        }
        raise(&mut s);
        primitives.push(s.with(m)?);
    }
    // Two more from the same fire lie behind.
    let others = |m: Mat3<f64>, position: V| HerdCopy {
        mesh: 0,
        rotation: m,
        scale: 1.0,
        position,
    };
    let more: Vec<HerdCopy> = [
        (v(-0.16, 1.0, 0.03), 2.75, v(-0.1, 0.0, -0.21)),
        (v(0.05, 1.0, 0.33), 0.75, v(0.17, 0.028, -0.2)),
    ]
    .map(|(up, spin, at)| others(upright(up, spin), at))
    .to_vec();
    let mut copies = Vec::new();
    for p in &primitives {
        if let echo_light::integrator::PrimitiveShape::Mesh(m) = &p.shape {
            copies.push(herd(vec![m.clone()], more.clone(), p.material.clone()));
        }
    }
    primitives.extend(copies);
    primitives.extend(fireplace(&rng, seed)?);
    let body = Obstacle::Box(
        [-0.5 * LONG, 0.0, -RADIUS],
        [0.5 * LONG, y + RADIUS, RADIUS],
    );
    Ok(Parts {
        primitives,
        sources: vec![Source {
            place: Place::Around(body),
            heat,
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

    const SIGMA: f64 = 5.670_374e-8;

    /// A flat face that gives off 25 kW/m² is dull red (some 780 K); at the ground of a crack three times as
    /// deep as wide the same burning makes it glow orange. The slot sees 16.2 % of the room.
    #[test]
    fn cracks_glow_brighter_than_the_face() {
        let flat = ember(25e3, 1.0, SIGMA);
        let lost = 0.9 * SIGMA * (flat.powi(4) - 293f64.powi(4)) + 10.0 * (flat - 293.0);
        assert!((lost / 25e3 - 1.0).abs() < 1e-6, "{lost}");
        assert!((740.0..820.0).contains(&flat), "{flat}");
        assert!((opening(3.0, 1.0) - (10f64.sqrt() - 3.0)).abs() < 1e-12);
        let deep = ember(25e3, opening(3.0, 1.0), SIGMA);
        assert!((1150.0..1320.0).contains(&deep), "{deep}");
    }

    /// Wood chars by about 0.65 mm a minute (Eurocode 5): 2 cm in half an hour.
    #[test]
    fn depth_of_half_an_hour() {
        let d = char_depth(Velocity::new(0.65e-3 / 60.0), Time::new(1800.0));
        assert!((d.value() - 0.0195).abs() < 1e-12);
    }

    /// The blocks close around the log, and no place lies further from a crack than a block is wide.
    #[test]
    fn blocks_close_around() {
        let rng = Rng::new(1, 4_913);
        for k in 0..200 {
            let x = 0.137 * f64::from(k) + 3.0;
            let (a, b) = (blocks(&rng, x, 0.4, 12), blocks(&rng, x, 12.4, 12));
            assert!((a.0 - b.0).abs() < 1e-9 && a.1 == b.1);
            assert!(a.0 < 1.2);
        }
    }
}
