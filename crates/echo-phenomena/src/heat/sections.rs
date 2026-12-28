//! Cut and etched metals: solder that froze as two metals side by side, and an iron meteorite.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Dimensionless;
use echo_light::integrator::{Material, Primitive};
use echo_thermo::phase_field::segregation::scheil_solid;
use echo_thermo::transitions::eutectic::{
    lamellar_spacing, lever_rule_fractions, primary_eutectic_fractions,
};
use rayon::prelude::*;

use super::kit::{
    BACKDROP, Desk, SEED, dice, mix, paint, panel, pictured, smooth, solid, text, white,
};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, stuff};

// ---------------------------------------------------------------- solder

/// Tin–lead: share of tin (by weight) in the eutectic, in the solid lead and in the solid tin at 183 °C.
/// Handbook values, unverified.
const SN: (f64, f64, f64) = (0.619, 0.19, 0.975);

/// Shares of the area of a section of solder with the tin content `tin`.
pub(super) struct Mix {
    /// Lead-rich crystals that froze first.
    pub(super) first: f64,
    /// Lead-rich plates within the eutectic.
    pub(super) plates: f64,
}

/// Weights by the lever rule, turned into areas with the densities of the two solids.
///
/// Terms: PH-06-050, PH-06-049
pub(super) fn section(tin: f64) -> Result<Mix, String> {
    let (first, rest) = if tin >= SN.0 {
        (0.0, 1.0)
    } else {
        primary_eutectic_fractions(tin, SN.0, SN.1).map_err(text)?
    };
    let (lead, white) = lever_rule_fractions(SN.0, SN.1, SN.2).map_err(text)?;
    // Density of the lead-rich and the tin-rich solid, kg/m³ (mixture of 11 340 and 7 290).
    let heavy = 1.0 / (SN.1 / 7290.0 + (1.0 - SN.1) / 11_340.0);
    let light = 1.0 / (SN.2 / 7290.0 + (1.0 - SN.2) / 11_340.0);
    let within = (lead / heavy) / (lead / heavy + white / light);
    let whole = rest * (lead / heavy + white / light);
    let a = first / heavy;
    Ok(Mix {
        first: a / (a + whole),
        plates: within,
    })
}

/// Crystal in the plane of the section: where it began, the way of its trunks, a number for its chances.
struct Grain {
    at: (f64, f64),
    turn: f64,
    key: u64,
}

/// Distance from the middle line of the next trunk or side arm over the half width, for rows of trunks `4.6`
/// apart with side arms `1` apart, in units of `gap`.
fn off(g: &Grain, seed: u64, gap: f64, x: f64, y: f64) -> f64 {
    let (c, s) = (g.turn.cos(), g.turn.sin());
    let (dx, dy) = ((x - g.at.0) / gap, (y - g.at.1) / gap);
    let wob = |k: u64| 0.22 * noise(seed + k, v(dx * 0.45, dy * 0.45, g.key as f64 * 7.0), 2);
    let (p, q) = (c * dx + s * dy + wob(1), c * dy - s * dx + wob(2));
    let far = 4.6;
    let row = (q / far).round();
    let d = q - far * row;
    let trunk = d.abs() / 0.24;
    let chance = |k: i64| {
        let r = Rng::new(
            seed ^ g.key,
            (0xA12 + row as i64 * 2 + i64::from(d > 0.0)) as u32,
        );
        r.uniform_f64((k + 10_000) as u32, 1, 0)
    };
    // Side arms of unequal length; they swell away from the trunk, where they are pinched.
    let k = p.round();
    let u = chance(k as i64);
    let long = 0.5 * far * (0.45 + 0.60 * u);
    let e = (p - k - 0.22 * (u - 0.5)).abs();
    let along = d.abs();
    let w = 0.20 + 0.12 * smooth(0.2, 1.2, along);
    let over = (along - long).max(0.0);
    trunk.min(e.hypot(over) / w)
}

fn solder_section(cx: &Cx) -> Result<Parts, String> {
    const N: usize = 1300;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x501D);
    let tin = cx.get("tin") * 1e-2;
    let mix_of = section(tin)?;
    // λ² V = K for tin and lead, about 33 µm³/s (order of magnitude, unverified).
    let spacing = lamellar_spacing(cx.get("speed") * 1e-6, 3.3e-17)
        .map_err(text)?
        .value()
        * 1e6;
    let half = 0.5 * cx.get("field");
    // First crystals: each fills its own part of the field with rows of arms, that a level cut shows.
    let grains: Vec<Grain> = (0..9)
        .map(|i| {
            let u = dice(&rng, i, 1);
            Grain {
                at: (2.3 * half * (u(0) - 0.5), 2.3 * half * (u(1) - 0.5)),
                turn: PI * u(2),
                key: i as u64 + 1,
            }
        })
        .collect();
    let gap = cx.get("arms");
    // Colonies of plates: each grew from a point in its own direction.
    let seeds: Vec<(f64, f64, f64, f64)> = (0..46)
        .map(|i| {
            let u = dice(&rng, i, 2);
            (
                2.5 * half * (u(0) - 0.5),
                2.5 * half * (u(1) - 0.5),
                PI * u(2),
                0.85 + 0.3 * u(3),
            )
        })
        .collect();
    let at = |i: usize| ((i as f64 + 0.5) / N as f64 * 2.0 - 1.0) * half;
    let far: Vec<f32> = (0..N * N)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (at(i % N), at(i / N));
            if x.hypot(y) > 1.02 * half || mix_of.first <= 0.0 {
                return f32::INFINITY;
            }
            let near = |g: &&Grain| (x - g.at.0).hypot(y - g.at.1);
            let Some(g) = grains.iter().min_by(|a, b| near(a).total_cmp(&near(b))) else {
                return f32::INFINITY;
            };
            let wob = 0.22 * noise(seed + 5, v(x / gap * 1.3, y / gap * 1.3, 0.0), 2);
            (off(g, seed, gap, x, y) + wob) as f32
        })
        .collect();
    // The arms thicken until the crystals fill their share of the area.
    let mut inside: Vec<f32> = far.iter().copied().filter(|x| x.is_finite()).collect();
    inside.sort_by(f32::total_cmp);
    let edge = if inside.is_empty() {
        0.0
    } else {
        f64::from(inside[((mix_of.first * inside.len() as f64) as usize).min(inside.len() - 1)])
    };
    let plates = mix_of.plates;
    let pixel = |x: f64, y: f64, d: f64| -> [f64; 3] {
        // Etched lead is dark, tin stays bright.
        let bright = [0.80, 0.79, 0.74];
        let dark = [0.105, 0.10, 0.105];
        let grain = 0.05 * noise(seed + 6, v(x * 2.2, y * 2.2, 1.0), 2);
        if d < edge {
            // The core froze first and is the poorest in tin; the etch shows it as a shade.
            let f = (d / edge).clamp(0.0, 1.0).powi(2) * 0.95;
            let k = SN.1 / SN.0;
            let c = scheil_solid(
                Dimensionless::new(k),
                Dimensionless::new(tin),
                Dimensionless::new(f),
            )
            .map_or(SN.1, |c| c.value())
            .min(SN.1);
            let shade = (c / SN.1 - 0.5) * 0.7;
            return mix(dark, [0.26, 0.24, 0.235], shade).map(|q| q * (1.0 + grain));
        }
        let mut best = (f64::INFINITY, 0usize);
        let mut second = f64::INFINITY;
        for (k, s) in seeds.iter().enumerate() {
            let q = (x - s.0).hypot(y - s.1) * s.3;
            if q < best.0 {
                second = best.0;
                best = (q, k);
            } else if q < second {
                second = q;
            }
        }
        let s = seeds[best.1];
        // Plates fan out a little from the place where the colony began, and bend.
        let turn = s.2
            + 0.35
                * noise(
                    seed + 20 + best.1 as u64,
                    v(x / half * 3.0, y / half * 3.0, 0.0),
                    2,
                );
        let across = (x - s.0) * turn.cos() + (y - s.1) * turn.sin();
        let along = -(x - s.0) * turn.sin() + (y - s.1) * turn.cos();
        // At the edge of a colony it froze faster or slower: the plates coarsen.
        let rim = 1.0 - smooth(0.0, 0.10 * half, second - best.0);
        let lambda = spacing * (1.0 + 0.8 * rim.powi(2));
        let wave = 0.30
            * noise(
                seed + 7,
                v(across / lambda * 0.35, along / lambda * 0.12, best.1 as f64),
                2,
            );
        let phase = (across / lambda + wave).rem_euclid(1.0);
        // Plates break up here and there.
        let broken = 0.24
            * noise(
                seed + 8,
                v(across / lambda * 0.9, along / lambda * 0.35, 7.0),
                3,
            );
        let t = (phase - 0.5).abs() * 2.0 + broken;
        let soft = 0.10f64.max(0.5 * half / N as f64 * 4.0 / lambda);
        let lead = 1.0 - smooth(plates - soft, plates + soft, t);
        mix(bright, dark, lead * 0.92).map(|q| q * (1.0 + grain))
    };
    // Eyepiece: a bright round field that is dark outside; its middle is a little brighter.
    let (up, r) = (0.012, 0.010);
    let face = Surf::grid(1, 1, false, |a, b| {
        v(
            1.6 * r * (2.0 * a - 1.0),
            up + 1.6 * r * (2.0 * b - 1.0),
            0.0,
        )
    });
    let far = &far;
    let map = |a: f64, b: f64| -> [f64; 3] {
        let (x, y) = (1.6 * (2.0 * a - 1.0), 1.6 * (2.0 * b - 1.0));
        let q = x.hypot(y);
        if q > 1.004 {
            return [0.0015; 3];
        }
        let i = (((x + 1.0) * 0.5 * N as f64) as usize).min(N - 1);
        let j = (((y + 1.0) * 0.5 * N as f64) as usize).min(N - 1);
        let c = pixel(x * half, y * half, f64::from(far[j * N + i]));
        let light = (1.0 - 0.16 * q * q) * (1.0 - smooth(0.994, 1.004, q));
        [c[0] * light, c[1] * light * 0.975, c[2] * light * 0.90]
    };
    let plate = pictured(
        face,
        [2 * N, 2 * N],
        map,
        move |p| {
            [
                0.5 + 0.5 * p.x / (1.6 * r),
                0.5 + 0.5 * (p.y - up) / (1.6 * r),
            ]
        },
        Material::lambertian(flat(1.0)),
    )?;
    // Even light on the picture from the front.
    let lamp = panel(
        v(0.0, up, 0.30),
        v(-0.2, 0.0, 0.0),
        v(0.0, 0.2, 0.0),
        white(900.0),
    )?;
    Ok(vec![plate, lamp].into())
}

pub(super) const SOLDER_SECTION: Phenomenon = Phenomenon {
    id: "solder_section",
    label: "はんだの断面を顕微鏡で見る",
    group: Group::Pattern,
    terms: &["PH-06-050", "PH-06-049"],
    about: "磨いて腐食したスズと鉛のはんだを、顕微鏡の接眼部で見た姿。先に鉛の多い樹枝状の結晶が固まり、残りの液が 183 °C で二つの固体の薄い層に同時に分かれる。結晶と層の面積の割合は状態図のてこの規則、層の間隔は λ²V=一定、結晶の芯から外への濃さの変化は Scheil の式で計算する。状態図の値と定数は便覧の代表値（unverified）。枝の間隔は代表値、枝の配置、層の向きと乱れは乱数で、固まる過程そのものは解いていない。明暗は腐食の代表値",
    inputs: &[
        input("tin", "スズの割合", "重量%", 45.0, 25.0, 61.9),
        input("speed", "固まる速さ", "µm/s", 3.0, 0.2, 100.0),
        input("field", "視野の幅", "µm", 260.0, 40.0, 1000.0),
        input("arms", "枝の間隔", "µm", 17.0, 3.0, 100.0),
        SEED,
    ],
    duration: None,
    view: View::new([0.0, 0.012, 0.12], [0.0, 0.012, 0.0], 10.2, Light::Void),
    build: solder_section,
};

// ---------------------------------------------------------------- iron meteorite

/// Half the width (m) that a band of nickel-poor iron reaches while the metal cools from `from` K at `rate`
/// K/s: the way that nickel diffuses, `√∫D dt`, with `D = D₀ e^(−Q/RT)`.
///
/// D₀ = 1e-4 m²/s and Q = 290 kJ/mol stand for nickel in the denser lattice (order of magnitude, unverified).
///
/// Terms: PH-06-028
pub(super) fn band(from: f64, rate: f64, gas: f64) -> f64 {
    let (d0, q) = (1.0e-4, 2.9e5);
    let n = 2000;
    let to = 0.6 * from;
    let step = (from - to) / f64::from(n);
    (0..n)
        .map(|i| from - (f64::from(i) + 0.5) * step)
        .map(|t| d0 * (-q / (gas * t)).exp() * step / rate)
        .sum::<f64>()
        .sqrt()
}

/// Year in seconds.
const YEAR: f64 = 3.155_76e7;

/// Normals of the four planes {111} of a crystal turned at random.
fn planes(u: impl Fn(u32) -> f64) -> [V; 4] {
    // Even rotation from three numbers (Shoemake).
    let (a, b, c) = (u(0), 2.0 * PI * u(1), 2.0 * PI * u(2));
    let (p, q) = ((1.0 - a).sqrt(), a.sqrt());
    let (x, y, z, w) = (p * b.sin(), p * b.cos(), q * c.sin(), q * c.cos());
    let turn = |n: V| {
        let t = v(x, y, z);
        n + (t.cross(n) * w + t.cross(t.cross(n))) * 2.0
    };
    [
        v(1.0, 1.0, 1.0),
        v(1.0, -1.0, -1.0),
        v(-1.0, 1.0, -1.0),
        v(-1.0, -1.0, 1.0),
    ]
    .map(|n| turn(n.normalized()))
}

/// Corners, triangles and normals of the faces of one kind.
type Patch = (Vec<V>, Vec<[u32; 3]>, Vec<V>);

fn iron_meteorite(cx: &Cx) -> Result<Parts, String> {
    const W: usize = 1040;
    const H: usize = 780;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x1207);
    let gas = cx.gas_constant()?;
    let half = band(cx.get("start") + 273.15, cx.get("rate") / (1e6 * YEAR), gas);
    // Slice in the plane x, y; it is 13 cm wide.
    let (a, b) = (0.066, 0.0495);
    let cell = 2.0 * a / W as f64;
    let normals = {
        let r = Rng::new(seed, 0x0C7A);
        planes(|k| r.uniform_f64(3, 1, k))
    };
    // 0: rest, 1 to 4: bands, 5 to 8 their rims.
    let mut kind = vec![0u8; W * H];
    let index = |x: f64, y: f64| -> Option<usize> {
        let (i, j) = ((x + a) / cell, (y + b) / cell);
        (i >= 0.0 && j >= 0.0 && i < W as f64 && j < H as f64).then(|| i as usize + W * j as usize)
    };
    // Bands start at chance places and grow along their plane until they meet another one.
    let share = cx.get("share") * 1e-2;
    let mut done = 0usize;
    let mut tries = 0usize;
    while (done as f64) < share * (W * H) as f64 && tries < 6000 {
        let u = dice(&rng, tries, 2);
        tries += 1;
        let (x, y) = (2.2 * a * (u(0) - 0.5), 2.2 * b * (u(1) - 0.5));
        if index(x, y).is_some_and(|i| kind[i] != 0) {
            continue;
        }
        let k = (u(2) * 4.0) as usize % 4;
        let n = normals[k];
        let flat = n.x.hypot(n.y).max(0.05);
        // A band that is cut at a slant looks wider.
        let w = half * (0.55 + 0.9 * u(3)) / flat;
        let (cx0, cy0) = (n.x / flat, n.y / flat);
        let way = (-cy0, cx0);
        // Later ones find less room and nickel-richer surroundings.
        let mut ends = [0.0f64; 2];
        for (e, sign) in [(0usize, 1.0), (1, -1.0)] {
            let mut l = 0.0;
            while l < 0.20 {
                let (px, py) = (x + sign * l * way.0, y + sign * l * way.1);
                match index(px, py) {
                    Some(i) if kind[i] != 0 => break,
                    _ => l += 0.5 * cell,
                }
            }
            ends[e] = l + 0.4 * w;
        }
        let m = ((ends[0] + ends[1]) / (0.45 * cell)) as i32;
        let r = (w / (0.45 * cell)).ceil() as i32;
        for i in 0..=m {
            let l = -ends[1] + f64::from(i) * 0.45 * cell;
            let lumps = 1.0 + 0.16 * noise(seed + tries as u64, v(l * 260.0, 0.0, 0.0), 3);
            // Ends are blunt.
            let tip = ((ends[0] - l).min(l + ends[1]) / w).clamp(0.0, 1.0).sqrt();
            for q in -r - 3..=r + 3 {
                let d = f64::from(q) * 0.45 * cell;
                if d.abs() > w * lumps * tip {
                    continue;
                }
                if let Some(i) = index(x + l * way.0 + d * cx0, y + l * way.1 + d * cy0) {
                    if kind[i] == 0 {
                        kind[i] = 1 + k as u8;
                        done += 1;
                    }
                }
            }
        }
    }
    // Rim of nickel-rich metal around each band and between bands that touch.
    let plain = kind.clone();
    let rim: Vec<bool> = (0..W * H)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % W) as i64, (i / W) as i64);
            let me = plain[i];
            [(1, 0), (0, 1), (-1, 0), (0, -1)].iter().any(|(dx, dy)| {
                let (p, q) = (x + dx, y + dy);
                p >= 0
                    && q >= 0
                    && p < W as i64
                    && q < H as i64
                    && plain[p as usize + W * q as usize] != me
                    && me != 0
            })
        })
        .collect();
    // Outline of the slice: a lump that melted at its surface in the air.
    let edge = |g: f64| {
        let q = 0.92
            + 0.10 * noise(seed + 90, v(1.6 * g.cos(), 1.6 * g.sin(), 0.0), 3)
            + 0.045 * (3.0 * g + 1.0).sin();
        q.min(0.995)
    };
    let within = |x: f64, y: f64| {
        let (p, q) = (x / a, y / b);
        p.hypot(q) < edge(q.atan2(p))
    };
    let thick = 0.007;
    let lift = b * 0.98 + 0.006;
    let lean: f64 = -0.20;
    let (ls, lc) = lean.sin_cos();
    let place = move |p: V| v(p.x, lift + p.y * lc - p.z * ls, p.y * ls + p.z * lc);
    let turned = move |n: V| v(n.x, n.y * lc - n.z * ls, n.y * ls + n.z * lc).normalized();
    // Eight kinds of metal: four bands, rims, rest in three shades.
    let mut groups: Vec<Patch> = vec![Patch::default(); 8];
    for j in 0..H {
        for i in 0..W {
            let (x, y) = (-a + (i as f64 + 0.5) * cell, -b + (j as f64 + 0.5) * cell);
            if !within(x, y) {
                continue;
            }
            let k = kind[i + W * j];
            let g = if rim[i + W * j] {
                4
            } else if k > 0 {
                k as usize - 1
            } else {
                let q = noise(seed + 70, v(x * 700.0, y * 700.0, 0.0), 3);
                5 + ((q + 0.35) * 4.0).clamp(0.0, 2.0) as usize
            };
            // The etch leaves steps that face the way of the lattice: each family shines at its own angle.
            let tilt = match g {
                0..=3 => {
                    let n = normals[g];
                    let w = 0.03 * noise(seed + 80, v(x * 900.0, y * 900.0, 0.0), 2);
                    v(0.16 * n.x + w, 0.16 * n.y - w, 1.0)
                }
                _ => v(0.0, 0.0, 1.0),
            };
            let group = &mut groups[g];
            let s = group.0.len() as u32;
            let h = 0.5 * cell;
            for (dx, dy) in [(-h, -h), (h, -h), (h, h), (-h, h)] {
                group.0.push(place(v(x + dx, y + dy, 0.5 * thick)));
                group.2.push(turned(tilt));
            }
            group.1.push([s, s + 1, s + 2]);
            group.1.push([s, s + 2, s + 3]);
        }
    }
    let mut parts: Vec<Primitive> = Vec::new();
    for (g, (p, t, n)) in groups.into_iter().enumerate() {
        if t.is_empty() {
            continue;
        }
        let m = match g {
            0 => metal("Fe", 0.24)?,
            1 => metal("Fe", 0.30)?,
            2 => metal("Fe", 0.21)?,
            3 => metal("Fe", 0.27)?,
            4 => metal("Cr", 0.10)?,
            5 => matte([0.10, 0.098, 0.095]),
            6 => matte([0.15, 0.148, 0.142]),
            _ => matte([0.21, 0.205, 0.195]),
        };
        let mesh = echo_light::geometry::TriangleMesh::new(p, t)
            .map_err(text)?
            .with_normals(n)
            .map_err(text)?;
        parts.push(Primitive::new(echo_light::geometry::Mesh::new(mesh), m));
    }
    // Crust around the edge and the back.
    let rimmed = |z: f64, out: f64| {
        move |g: f64| {
            let q = edge(g) + out;
            place(v(a * q * g.cos(), b * q * g.sin(), z))
        }
    };
    let ring = |f: &dyn Fn(f64) -> V, h: &dyn Fn(f64) -> V| {
        Surf::grid(400, 1, true, |u, w| {
            let g = 2.0 * PI * u;
            if w < 0.5 { f(g) } else { h(g) }
        })
    };
    let (front, mid, back) = (
        rimmed(0.5 * thick, 0.002),
        rimmed(0.0, 0.016),
        rimmed(-0.5 * thick, 0.002),
    );
    let hub = |_: f64| place(v(0.0, 0.0, -0.5 * thick));
    let crust = vec![ring(&mid, &front), ring(&back, &mid), ring(&hub, &back)];
    parts.push(solid(crust, stuff::stone("rock_basalt_fresh", 601)?)?);
    // Two small easels of brass wire.
    let mut wire = Surf::default();
    for x in [-0.030, 0.030] {
        let low = place(v(x, -b * 0.90, 0.5 * thick));
        let path = [
            v(x, 0.0012, 0.045),
            v(x, 0.0050, low.z + 0.010),
            v(x, low.y - 0.0035, low.z + 0.006),
            v(x, low.y - 0.0050, low.z - 0.004),
            v(x, low.y - 0.0045, low.z - thick - 0.003),
            place(v(x, 0.0, -0.5 * thick - 0.0016)),
            place(v(x, 0.4 * b, -0.5 * thick - 0.0016)),
        ];
        wire.add(Surf::tube(&path, 14, |_| 0.0013));
        wire.add(Surf::tube(&[path[5], v(x, 0.0012, -0.060)], 14, |_| 0.0013));
    }
    parts.push(wire.round(metal("Au", 0.16)?)?);
    let mut desk = Desk::new()?;
    desk.wood = stuff::walnut(0.35, 602)?;
    desk.wall = [0.09, 0.095, 0.105];
    desk.back = 0.5;
    let _ = paint([0.0; 3], 0.1);
    desk.around(cx, parts.into())
}

pub(super) const IRON_METEORITE: Phenomenon = Phenomenon {
    id: "iron_meteorite",
    label: "鉄隕石のウィドマンシュテッテン模様",
    group: Group::Pattern,
    terms: &["PH-06-028"],
    about: "小惑星の芯で百万年に数度ずつ冷えた鉄とニッケルの合金を切り、酸で腐食した板。冷える間にニッケルが拡散し、ニッケルの少ない帯が結晶の四つの面 {111} に沿って伸びた。帯の幅は拡散の道のり √∫D dt から計算し、向きは一つの結晶の四面の本当の角度で切った線。拡散の定数、伸び始めの温度、帯の占める割合は代表値（unverified）。帯の始まる場所と縁の揺れは乱数。帯ごとの照りは面の向きで変わり、傾きの大きさは仮定。鉄の色は純鉄、縁はクロムの実測値で代える",
    inputs: &[
        input("rate", "冷える速さ", "K/百万年", 20.0, 0.5, 5000.0),
        input("start", "帯が伸び始める温度", "°C", 680.0, 500.0, 760.0),
        input("share", "帯の占める割合", "%", 78.0, 10.0, 95.0),
        SEED,
        BACKDROP,
    ],
    duration: None,
    view: View::new([0.045, 0.105, 0.27], [0.0, 0.054, 0.0], 28.0, Light::Void),
    build: iron_meteorite,
};
