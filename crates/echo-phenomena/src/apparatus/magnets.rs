//! Currents that do not die, crystals that charge themselves, and solids that change their length in fields.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Quantity;
use echo_em::electrostatics::transducer::electrostriction_strain;
use echo_em::magnetism::hysteresis::{HysteresisLoop, JilesAtherton};
use echo_em::magnetism::magnetostriction::isotropic_magnetostriction;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::ScalarField;

use super::kit::{
    Ink, SEED, brass, cable, drum, laboratory, lines, plastic, rod, sheet, text, thin_glass, turned,
};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{bare, clear, coat, layer, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, stuff};

const MU_0: f64 = 4e-7 * PI;

/// Field (T) of a current of 1 A round a ring of the radius `r` about the axis `axis` (Biot and Savart).
fn ring_field(centre: V, axis: V, r: f64, at: V) -> V {
    let a = crate::shapes::perpendicular(axis);
    let b = axis.cross(a);
    let n = 180;
    (0..n).fold(v(0.0, 0.0, 0.0), |sum, i| {
        let t = 2.0 * PI * (f64::from(i) + 0.5) / f64::from(n);
        let p = centre + (a * t.cos() + b * t.sin()) * r;
        let dl = (b * t.cos() - a * t.sin()) * (2.0 * PI * r / f64::from(n));
        let d = at - p;
        sum + dl.cross(d) * (1e-7 / d.norm().powi(3))
    })
}

/// Current (A) that a ring cooled in the field `tesla` keeps when the magnet is taken away: the flux `B π R²` stays,
/// so `I = Φ / L`, as long as the material carries it. Zero when the ring is not superconducting.
///
/// Terms: PH-07-010
fn kept(tesla: f64, (big, small): (f64, f64), kelvin: f64, critical: f64) -> f64 {
    if kelvin >= critical {
        return 0.0;
    }
    // The current runs in the skin of the ring.
    let l = MU_0 * big * ((8.0 * big / small).ln() - 2.0);
    // 10⁸ A/m² at 77 K for melt-grown material, falling as (1 − T/Tc)^1.5 (unverified).
    let limit = 1e8 * ((1.0 - kelvin / critical) / (1.0 - 77.0 / critical)).powf(1.5);
    (tesla * PI * big * big / l).min(limit * PI * small * small)
}

fn persistent_ring(cx: &Cx) -> Result<Parts, String> {
    let (big, small) = (0.030, 0.0035);
    let amps = kept(
        1e-3 * cx.get("field"),
        (big, small),
        cx.get("temperature"),
        cx.get("critical"),
    );
    let mut parts = laboratory(0.45, 90.0)?;
    let up = v(0.0, 1.0, 0.0);
    let centre = v(0.0, 0.044, 0.0);
    let axis = v(1.0, 0.0, 0.0);
    let path: Vec<V> = (0..=160)
        .map(|i| {
            let (s, c) = (2.0 * PI * f64::from(i) / 160.0).sin_cos();
            centre + v(0.0, s, c) * big
        })
        .collect();
    parts.push(Surf::tube(&path, 40, |_| small).round(stuff::glaze(
        [0.025, 0.026, 0.028],
        0.35,
        701,
    )?)?);
    // Tray of plastic foam with nitrogen in it.
    let (rx, h, wall) = (0.055, 0.048, 0.012);
    parts.push(
        turned(
            v(0.0, 0.0, 0.0),
            up,
            &[
                (0.0, 0.0),
                (rx + wall - 0.002, 0.0),
                (rx + wall, 0.002),
                (rx + wall, h - 0.003),
                (rx + wall - 0.003, h),
                (rx + 0.003, h),
                (rx, h - 0.003),
                (rx, 0.010),
                (0.0, 0.010),
            ],
            180,
        )
        .with(matte([0.86, 0.87, 0.88]))?,
    );
    let seed = cx.count("seed") as u64;
    // Surface of the boiling liquid.
    let liquid = Surf::grid(180, 60, true, |u, w| {
        let r = rx * (1.0 - w);
        let (s, c) = (2.0 * PI * u).sin_cos();
        let (x, z) = (r * c, -r * s);
        let p = v(x * 260.0, cx.time, z * 260.0);
        v(x, 0.038 + 4e-4 * noise(seed, p, 3), z)
    });
    parts.push(liquid.round(bare(vec![layer(|_| 1.2, ScalarField::Uniform(1e-3))]))?);
    // Compasses: the needle turns into the sum of the fields of the ring and the Earth.
    let north = v(0.0, 0.0, -1.0) * (1e-6 * cx.get("earth"));
    let mut cases = Surf::default();
    let mut dials = Surf::default();
    let mut marks = Surf::default();
    let mut red = Surf::default();
    let mut pale = Surf::default();
    let mut panes = Surf::default();
    for at in [
        v(0.115, 0.0, 0.0),
        v(-0.115, 0.0, 0.0),
        v(0.0, 0.0, 0.112),
        v(0.095, 0.0, 0.105),
        v(-0.095, 0.0, 0.105),
        v(0.21, 0.0, 0.02),
        v(-0.21, 0.0, 0.02),
    ] {
        let r = 0.021;
        cases.add(turned(
            at,
            up,
            &[
                (0.0, 0.0),
                (r - 0.001, 0.0),
                (r, 0.001),
                (r, 0.0095),
                (r - 0.0007, 0.0102),
                (r - 0.0018, 0.0102),
                (r - 0.0022, 0.0098),
                (r - 0.0022, 0.003),
                (0.0, 0.003),
            ],
            96,
        ));
        dials.add(turned(at, up, &[(r - 0.0023, 0.0031), (0.0, 0.0031)], 96));
        for k in 0..36 {
            let a = 2.0 * PI * f64::from(k) / 36.0;
            let long = if k % 9 == 0 { 0.0040 } else { 0.0018 };
            let wide = if k % 9 == 0 { 5e-4 } else { 2e-4 };
            let mut m = Surf::cuboid(
                v(r - 0.0032 - long, 0.0031, -wide),
                v(r - 0.0032, 0.00325, wide),
            );
            m.map(|p| {
                at + v(
                    p.x * a.cos() + p.z * a.sin(),
                    p.y,
                    p.z * a.cos() - p.x * a.sin(),
                )
            });
            marks.add(m);
        }
        let b = ring_field(centre, axis, big, at + v(0.0, 0.0065, 0.0)) * amps + north;
        let n = v(b.x, 0.0, b.z).normalized();
        let side = up.cross(n);
        for (s, half) in [(1.0, &mut red), (-1.0, &mut pale)] {
            // Slender rhomb, folded a little along the middle.
            let tip = at + n * (0.0150 * s) + up * 0.0064;
            let (a, b) = (
                at + side * 0.0024 + up * 0.0061,
                at - side * 0.0024 + up * 0.0061,
            );
            let ridge = at + up * 0.0068;
            let base = half.v.len() as u32;
            half.v.extend([tip, a, b, ridge]);
            for t in [[0, 1, 3], [0, 3, 2], [0, 2, 1]] {
                let [i, j, k] = t.map(|i| base + i);
                if s > 0.0 {
                    half.push(i, j, k);
                } else {
                    half.push(i, k, j);
                }
            }
        }
        marks.add(rod(at + up * 0.003, at + up * 0.0075, 6e-4));
        panes.add(turned(at, up, &[(r - 0.0019, 0.0099), (0.0, 0.0099)], 64));
    }
    parts.push(cases.with(brass(0.12)?)?);
    parts.push(dials.with(matte([0.82, 0.81, 0.77]))?);
    parts.push(marks.with(matte([0.03; 3]))?);
    parts.push(red.with(stuff::glaze([0.55, 0.03, 0.02], 0.2, 702)?)?);
    parts.push(pale.with(metal("Cr", 0.25)?)?);
    parts.push(panes.with(thin_glass()?)?);
    Ok(parts.into())
}

/// Mass of powder (kg/m²) that holds on where the field of the crystal, `volts` (V/m), draws it: the grains land until
/// their charge has cancelled the field, `ε₀ E = m q`.
fn dusted(volts: f64, per_mass: f64) -> f64 {
    8.854e-12 * volts.abs() / per_mass
}

/// Field (V/m) next to a long prism whose ends at `x = ±h` carry the charges `±sigma` (C/m²) on discs of the radius
/// `r`. Sum over the discs.
///
/// Terms: PH-07-044
fn end_field(sigma: f64, (h, r): (f64, f64), at: V) -> V {
    let mut e = v(0.0, 0.0, 0.0);
    let (rings, turns) = (10u32, 24u32);
    for s in [-1.0, 1.0] {
        for i in 0..rings {
            let q = r * (f64::from(i) + 0.5) / f64::from(rings);
            let area = 2.0 * PI * q * (r / f64::from(rings)) / f64::from(turns);
            for k in 0..turns {
                let (sn, cs) = (2.0 * PI * f64::from(k) / f64::from(turns)).sin_cos();
                let d = at - v(s * h, q * sn, q * cs);
                let l = (d.dot(d) + 1e-8).sqrt();
                e = e + d * (s * sigma * area * 8.988e9 / (l * l * l));
            }
        }
    }
    e
}

fn tourmaline(cx: &Cx) -> Result<Parts, String> {
    let (h, r) = (0.040, 0.011);
    // Charge of the ends that the fall of the temperature leaves: `p ΔT`. Air breaks down above 26.6 µC/m² on a large
    // plane (3 MV/m), so no more than that acts on the dust.
    let bound = 1e-6 * cx.get("coefficient") * cx.get("cooling");
    let sigma = bound.clamp(-26.6e-6, 26.6e-6);
    let rng = Rng::new(cx.count("seed") as u64, 0x70A1);
    let tall = 0.0095;
    let slant = 0.12f64;
    // Rounded triangle with fine grooves along the crystal.
    let radius = |a: f64| {
        let base = r * (1.0 - 0.13 * (3.0 * a).cos() + 0.025 * (6.0 * a).cos());
        base + 1.6e-4 * noise(31, v(24.0 * a.cos(), 24.0 * a.sin(), 0.0), 3)
    };
    let place = |p: V| {
        let (s, c) = slant.sin_cos();
        v(p.x * c + p.z * s, p.y + tall, p.z * c - p.x * s)
    };
    // Ends: three flat rhombs that meet in a low point.
    let cap = |s: f64, q: f64, a: f64| {
        let k = (0..3)
            .map(|i| (a - 2.0 * PI * f64::from(i) / 3.0 - 0.5 * (1.0 - s) * PI / 3.0).cos())
            .fold(f64::MIN, f64::max);
        s * (h + 0.0045 - 0.42 * q * k)
    };
    let mut body = Surf::grid(240, 60, true, |u, w| {
        let a = 2.0 * PI * u;
        let q = radius(a);
        let x = cap(-1.0, q, a) + (cap(1.0, q, a) - cap(-1.0, q, a)) * w;
        v(x, q * a.sin(), q * a.cos())
    });
    for s in [-1.0, 1.0] {
        let mut end = Surf::grid(240, 24, true, |u, w| {
            let a = 2.0 * PI * u;
            let q = radius(a) * (1.0 - w);
            v(cap(s, q, a), q * a.sin(), q * a.cos())
        });
        if s < 0.0 {
            end.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
        body.add(end);
    }
    let volume: f64 = body
        .t
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| body.v[i as usize]);
            a.dot(b.cross(c))
        })
        .sum();
    if volume < 0.0 {
        body.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    // Powder: clumps of grains. Red lead has 8.3 g/cm³, sulphur 2.07; half of a clump is air.
    let shape = |seed: u64| {
        let mut s = Surf::lathe(
            &(0..=6)
                .map(|i| {
                    let a = PI * (f64::from(i) / 6.0 - 0.5);
                    (a.cos().max(0.0), a.sin())
                })
                .collect::<Vec<_>>(),
            9,
        );
        s.map(|p| p * (1.0 + 0.45 * noise(seed, p * 1.7, 2)));
        shared(s, true)
    };
    let grains: Vec<_> = (0..4).map(|i| shape(40 + i)).collect::<Result<_, _>>()?;
    // Radii of the clumps: sulphur is coarser than red lead (representative).
    let clump = [2.2e-5, 4.5e-5];
    let mut piles = [Vec::new(), Vec::new()];
    // Charge of the rubbed powders, 1 mC/kg (unverified).
    let per_mass = 1e-3;
    let mut areas = Vec::with_capacity(body.t.len());
    let mut total = 0.0;
    for t in &body.t {
        let [a, b, c] = t.map(|i| body.v[i as usize]);
        total += 0.5 * (b - a).cross(c - a).norm();
        areas.push(total);
    }
    // Places are drawn evenly over the skin; each stands for `total / tries` of it.
    let tries = 900_000u32;
    for i in 0..tries {
        let u = |k| rng.uniform_f64(i, 1, k);
        let j = areas
            .partition_point(|&x| x < u(0) * total)
            .min(areas.len() - 1);
        let [a, b, c] = body.t[j].map(|i| body.v[i as usize]);
        let (mut p, mut q) = (u(1), u(2));
        if p + q > 1.0 {
            (p, q) = (1.0 - p, 1.0 - q);
        }
        let at = a + (b - a) * p + (c - a) * q;
        let normal = (b - a).cross(c - a).normalized();
        let e = end_field(sigma, (h, 0.95 * r), at + normal * 3e-4).dot(normal);
        // Where the field leaves the crystal, negative sulphur lands; where it enters, positive red lead.
        let sulphur = e > 0.0;
        let density = if sulphur { 2070.0 } else { 8300.0 };
        let size = clump[usize::from(sulphur)] * (0.6 + 0.8 * u(3));
        let one = 0.5 * density * 4.0 / 3.0 * PI * size.powi(3);
        let hold = dusted(e, per_mass) * total / f64::from(tries) / one;
        // A little dust sticks everywhere.
        if u(4) < hold.max(0.002) {
            let pick = if hold < 0.002 { u(6) < 0.5 } else { sulphur };
            piles[usize::from(pick)].push(HerdCopy {
                mesh: (u(5) * 4.0) as u32,
                rotation: upright(normal, 2.0 * PI * u(7)),
                scale: size,
                position: place(at + normal * (0.6 * size)),
            });
        }
    }
    // Dust that missed the crystal and fell on the sheet of paper.
    for i in 0..200_000u32 {
        let u = |k| rng.uniform_f64(i, 2, k);
        let (a, b) = (2.0 * u(0) - 1.0, 2.0 * u(1) - 1.0);
        let p = v(0.075 * a, 0.0, 0.05 * b);
        let near = (-(p.x / 0.045).powi(2) - (p.z / 0.022).powi(2)).exp();
        if u(2) < 0.35 * near * (1.0 + 0.9 * noise(77, p * 160.0, 3)) {
            let pick = usize::from(u(4) < 0.6);
            let size = clump[pick] * (0.6 + 0.8 * u(3));
            piles[pick].push(HerdCopy {
                mesh: (u(5) * 4.0) as u32,
                rotation: upright(v(0.0, 1.0, 0.0), 2.0 * PI * u(6)),
                scale: size,
                position: p + v(0.0, 4e-4 + 0.6 * size, 0.0),
            });
        }
    }
    let mut parts = laboratory(0.45, 120.0)?;
    let paper = Surf::heights((0.105, 0.074), (40, 30), |x, z| {
        3e-4 + 2e-4 * noise(5, v(x * 20.0, 0.0, z * 20.0), 2)
    });
    parts.push(paper.round(stuff::leaf_of_paper([0.84, 0.82, 0.77], 711)?)?);
    let mut stone = body;
    stone.map(place);
    parts.push(stone.round(coat(
        crate::rgb::reflectance([0.012, 0.030, 0.018]),
        "N-BK7",
        Vec::new(),
        0.06,
    )?)?);
    let [lead, sulphur] = piles;
    // Red lead and sulphur: sRGB of the pigments (unverified).
    if !lead.is_empty() {
        parts.push(herd(grains.clone(), lead, matte([0.72, 0.10, 0.025])));
    }
    if !sulphur.is_empty() {
        parts.push(herd(grains, sulphur, matte([0.85, 0.72, 0.12])));
    }
    Ok(parts.into())
}

/// Loop of nickel. Saturation 4.9e5 A/m; shape for annealed nickel with a coercivity of some hundred A/m (representative,
/// unverified).
fn nickel_loop(most: f64) -> Result<HysteresisLoop, String> {
    let m = |x: f64| Quantity::new(x);
    JilesAtherton::new(m(4.9e5), m(900.0), m(700.0), 0.15, 1.2e-3)
        .map_err(text)?
        .sweep(m(most), 401, 4)
        .map_err(text)
}

/// Relative length of the nickel rod against the unmagnetised one: domains turn by a right angle, so the strain goes
/// with the square of the magnetisation.
///
/// Terms: PH-07-046
fn nickel_strain(saturation: f64, m: f64) -> Result<f64, String> {
    let full = isotropic_magnetostriction(saturation, 0.0).map_err(text)?;
    Ok(full.value() * m * m)
}

/// Shifts of both mirrors (m) at the time `t`: nickel goes once round its loop in 6 s, then the voltage on the ceramic
/// swings to both signs in 4 s.
fn mirror_shifts(cx: &Cx, t: f64, lengths: (f64, f64)) -> Result<(f64, f64), String> {
    let most = cx.get("turns") * cx.get("current");
    let m = if most > 0.0 {
        let run = nickel_loop(most)?;
        // Down from +H and up again.
        let x = (t / 6.0).clamp(0.0, 1.0) * 2.0;
        let (branch, at) = if x < 1.0 {
            (&run.descending_m, x)
        } else {
            (&run.ascending_m, x - 1.0)
        };
        let q = at * (branch.len() - 1) as f64;
        let i = (q as usize).min(branch.len() - 2);
        let (a, b) = (branch[i].value(), branch[i + 1].value());
        (a + (b - a) * (q - i as f64)) / 4.9e5
    } else {
        0.0
    };
    let nickel = nickel_strain(cx.si("em.existing_s07_b.lambda_s")?, m)? * lengths.0;
    let e = cx.get("volts") * ((t - 6.0).max(0.0) * 0.5 * PI).sin() / 1e-3;
    let k = cx.param("em.electrostatics.electrostriction_coefficient")?;
    let ceramic = electrostriction_strain(k, Quantity::new(e))
        .map_err(text)?
        .value()
        * lengths.1;
    Ok((nickel, ceramic))
}

fn nickel_fringes(cx: &Cx) -> Result<Parts, String> {
    let nm = 632.8;
    let (rod_long, stack_long) = (0.10, 0.010);
    let (nickel, ceramic) = mirror_shifts(cx, cx.time, (rod_long, stack_long))?;
    // The arms differ by 0.5 mm: rings. A longer rod shortens its arm.
    let path = 5e-4 - nickel + ceramic;
    let y = 0.075;
    let mut parts = laboratory(0.45, cx.get("room"))?;
    let at = |x: f64, z: f64| v(x, y, z);
    let up = v(0.0, 1.0, 0.0);
    // Steel plate with threaded holes.
    let plate = Surf::block(v(-0.34, 0.0, -0.20), v(0.30, 0.012, 0.20), 0.001);
    let mut holes = Surf::default();
    for i in -13i32..12 {
        for k in -7i32..8 {
            holes.add(turned(
                v(0.025 * f64::from(i) - 0.0075, 0.0121, 0.025 * f64::from(k)),
                up,
                &[(0.0031, 0.0), (0.0, 0.0)],
                24,
            ));
        }
    }
    parts.push(plate.with(metal("Fe", 0.3)?)?);
    parts.push(holes.with(matte([0.01; 3]))?);
    let mut black = rod(at(-0.31, 0.0), at(-0.13, 0.0), 0.014);
    let mut steel = Surf::default();
    let mut post = |x: f64, z: f64, top: f64| {
        steel.add(rod(v(x, 0.012, z), v(x, top, z), 0.006));
        steel.add(drum(v(x, 0.012, z), up, 0.014, 0.006));
    };
    post(-0.27, 0.0, y - 0.013);
    post(-0.17, 0.0, y - 0.013);
    post(0.0, 0.0, y - 0.017);
    post(0.085, 0.0, y - 0.022);
    post(0.165, 0.0, y - 0.022);
    post(0.0, -0.094, y - 0.014);
    // Beam splitter cube on its table.
    black.add(drum(v(0.0, y - 0.018, 0.0), up, 0.022, 0.005));
    parts.push(
        Surf::block(
            at(-0.0125, -0.0125) - up * 0.0125,
            at(0.0125, 0.0125) + up * 0.0125,
            3e-4,
        )
        .with(clear("N-BK7")?)?,
    );
    // Nickel rod in a coil: the mirror sits on its free end, the far end is clamped.
    let x0 = 0.075;
    let turns = 90;
    let steps = turns * 24;
    let wire: Vec<V> = (0..=steps)
        .map(|i| {
            let t = f64::from(i) / f64::from(steps);
            let (s, c) = (2.0 * PI * f64::from(turns) * t).sin_cos();
            at(x0 + 0.008 + 0.082 * t, 0.0145 * c) + up * (0.0145 * s)
        })
        .collect();
    parts.push(Surf::tube(&wire, 8, |_| 4.4e-4).round(metal("Cu", 0.15)?)?);
    steel.add(rod(at(x0, 0.0), at(x0 + rod_long, 0.0), 0.004));
    black.add(turned(
        at(x0 + 0.006, 0.0),
        v(1.0, 0.0, 0.0),
        &[(0.0136, 0.0), (0.021, 0.0), (0.021, 0.002), (0.0136, 0.002)],
        64,
    ));
    black.add(turned(
        at(x0 + 0.090, 0.0),
        v(1.0, 0.0, 0.0),
        &[(0.0136, 0.0), (0.021, 0.0), (0.021, 0.002), (0.0136, 0.002)],
        64,
    ));
    black.add(Surf::block(
        at(x0 + 0.095, -0.016) - up * 0.063,
        at(x0 + 0.115, 0.016) + up * 0.018,
        0.001,
    ));
    let mirror = |p: V, n: V| {
        turned(
            p,
            n,
            &[(0.0, 0.0), (0.0095, 0.0), (0.0095, 0.003), (0.0, 0.003)],
            64,
        )
    };
    let mut mirrors = mirror(at(x0 - 0.003, 0.0), v(1.0, 0.0, 0.0));
    // Other arm: mirror on a stack of electrostrictive ceramic.
    mirrors.add(mirror(at(0.0, -0.0725), v(0.0, 0.0, -1.0)));
    parts.push(
        Surf::block(
            at(-0.005, -0.0755 - stack_long) - up * 0.005,
            at(0.005, -0.0756) + up * 0.005,
            2e-4,
        )
        .with(stuff::glaze([0.62, 0.52, 0.30], 0.3, 721)?)?,
    );
    black.add(Surf::block(
        at(-0.014, -0.1025) - up * 0.016,
        at(0.014, -0.0860) + up * 0.016,
        0.001,
    ));
    parts.push(mirrors.with(metal("Ag", 0.02)?)?);
    // Wires.
    let mut leads = cable(
        &[
            wire[0],
            v(x0 + 0.004, y - 0.035, 0.03),
            v(x0 + 0.02, 0.016, 0.06),
            v(0.2, 0.015, 0.12),
            v(0.45, 0.003, 0.16),
        ],
        0.0011,
    );
    leads.add(cable(
        &[
            at(-0.0052, -0.0805),
            v(-0.02, 0.05, -0.12),
            v(-0.05, 0.015, -0.15),
            v(-0.4, 0.003, -0.2),
        ],
        0.0008,
    ));
    parts.push(leads.round(plastic([0.45, 0.03, 0.02], 722)?)?);
    // Screen in front of the cube, seen from behind through its ground glass. The beam opens to 1 : 9.
    let (zs, w) = (0.155, 0.09);
    let open = cx.get("spread");
    let far = 0.35;
    let watts = 1e-3 * cx.get("power");
    let spot = far * open;
    // Half of the light comes this way on the average; ground glass sends 0.8 of it into the half space.
    let peak = 2.0 * watts * 0.5 / (PI * spot * spot) * 0.8 / PI;
    parts.push(sheet(
        at(-0.5 * w, zs + 0.0011) - up * (0.5 * w),
        (v(w, 0.0, 0.0), up * w),
        (900, 900),
        Ink::Glow(
            Box::new([lines(peak, &[(nm, 1.0)]), flat(0.0), flat(0.0)]),
            [0.55, 0.57, 0.56],
        ),
        |a, b| {
            let q = ((a - 0.5) * w).hypot((b - 0.5) * w);
            let phase = 2.0 * PI * 2.0 * path * (q / far).atan().cos() / (nm * 1e-9);
            let speckle = 1.0 + 0.5 * noise(9, v(a * 420.0, b * 420.0, 0.0), 1);
            [
                (-2.0 * (q / spot).powi(2)).exp() * (1.0 + phase.cos()) * speckle.max(0.0),
                0.0,
                0.0,
            ]
        },
    )?);
    // Frame of the screen.
    let e = 0.5 * w;
    for (x0, x1, y0, y1) in [
        (-e - 0.006, e + 0.006, -e - 0.006, -e),
        (-e - 0.006, e + 0.006, e, e + 0.006),
        (-e - 0.006, -e, -e, e),
        (e, e + 0.006, -e, e),
    ] {
        black.add(Surf::block(
            at(x0, zs - 0.003) + up * y0,
            at(x1, zs + 0.004) + up * y1,
            6e-4,
        ));
    }
    black.add(Surf::block(
        at(-e, zs - 0.0025) - up * e,
        at(e, zs - 5e-4) + up * e,
        3e-4,
    ));
    parts.push(black.with(plastic([0.025; 3], 723)?)?);
    parts.push(steel.with(metal("Fe", 0.22)?)?);
    Ok(parts.into())
}

/// Temperature (°C) of the iron core of a transformer: the area of the magnetic loop is lost at every cycle, and the skin
/// gives the heat to the air and the walls with `cool` W m⁻² K⁻¹.
///
/// Terms: PH-07-029, PH-07-022
fn core_heat(loss: f64, hertz: f64, (volume, skin): (f64, f64), cool: f64, room: f64) -> f64 {
    room + loss * hertz * volume / (cool * skin)
}

/// Loop of electrical steel with silicon (representative, unverified): about 1.5 T at 300 A/m, coercivity about 40 A/m.
fn steel_loop(most: f64, hard: f64) -> Result<HysteresisLoop, String> {
    let m = |x: f64| Quantity::new(x);
    JilesAtherton::new(m(1.6e6), m(60.0), m(hard), 0.1, 1e-4)
        .map_err(text)?
        .sweep(m(most), 401, 4)
        .map_err(text)
}

fn warm_transformer(cx: &Cx) -> Result<Parts, String> {
    let most = cx.get("drive");
    let loss = if most > 0.0 {
        steel_loop(most, cx.get("pinning"))?
            .loss_density()
            .value()
            .abs()
    } else {
        0.0
    };
    // Core of 120 × 100 × 40 mm with two windows of 20 × 60 mm.
    let (w, h, d) = (0.120, 0.100, 0.040);
    let volume = (w * h - 2.0 * 0.020 * 0.060) * d;
    let skin = 2.0 * (w * h - 2.0 * 0.020 * 0.060) + 2.0 * (w + h) * d;
    let hot = core_heat(loss, cx.get("frequency"), (volume, skin), 10.0, 22.0);
    let foot = 0.012;
    let mut parts = laboratory(0.45, 120.0)?;
    // Sheets of 0.5 mm, seen on the top and the sides: every fourth one drawn.
    let mut core = Surf::default();
    let n = 20;
    let t = d / f64::from(n);
    for i in 0..n {
        let z0 = -0.5 * d + t * f64::from(i);
        let e = 1.6e-4 * noise(13, v(f64::from(i) * 0.71, 0.3, 0.0), 1);
        for (x0, x1, y0, y1) in [
            (-0.060, 0.060, 0.0, 0.020),
            (-0.060, 0.060, 0.080, 0.100),
            (-0.060, -0.040, 0.020, 0.080),
            (0.040, 0.060, 0.020, 0.080),
            (-0.020, 0.020, 0.020, 0.080),
        ] {
            core.add(Surf::cuboid(
                v(x0 - e, foot + y0, z0 + 1e-4),
                v(x1 + e, foot + y1 + e, z0 + t - 1e-4),
            ));
        }
    }
    parts.push(core.with(stuff::glaze([0.10, 0.10, 0.11], 0.35, 731)?)?);
    // Winding round the middle limb: rounded box shape, layers of enamelled wire.
    let mut wire = Surf::default();
    let rows = 46;
    for k in 0..rows {
        let y = foot + 0.0235 + 0.053 * f64::from(k) / f64::from(rows - 1);
        let path: Vec<V> = (0..=96)
            .map(|i| {
                let (s, c) = (2.0 * PI * f64::from(i) / 96.0).sin_cos();
                let round = |q: f64| q.signum() * q.abs().powf(0.45);
                v(0.0375 * round(c), y, 0.0385 * round(s))
            })
            .collect();
        wire.add(Surf::tube(&path, 8, |_| 5.7e-4));
    }
    parts.push(wire.round(coat(
        crate::rgb::reflectance([0.50, 0.16, 0.05]),
        "N-BK7",
        Vec::new(),
        0.1,
    )?)?);
    let mut frame = Surf::default();
    for y in [foot + 0.0205, foot + 0.0775] {
        frame.add(Surf::block(
            v(-0.0390, y, -0.0400),
            v(0.0390, y + 0.002, 0.0400),
            5e-4,
        ));
    }
    parts.push(frame.with(plastic([0.05, 0.05, 0.055], 732)?)?);
    // Clamps with bolts.
    let mut clamp = Surf::default();
    for z in [-0.5 * d - 0.0032, 0.5 * d + 2e-4] {
        for y in [foot + 0.002, foot + 0.084] {
            clamp.add(Surf::block(
                v(-0.064, y, z),
                v(0.064, y + 0.014, z + 0.003),
                4e-4,
            ));
        }
    }
    for z in [-0.5 * d - 0.02, 0.5 * d + 0.002] {
        clamp.add(Surf::block(
            v(-0.064, 0.0, z),
            v(0.064, 0.003, z + 0.018),
            4e-4,
        ));
        let back = if z < 0.0 {
            -0.5 * d - 0.0032
        } else {
            0.5 * d + 2e-4
        };
        clamp.add(Surf::block(
            v(-0.064, 0.0, back),
            v(0.064, 0.020, back + 0.003),
            4e-4,
        ));
    }
    for x in [-0.052, 0.052] {
        for y in [foot + 0.009, foot + 0.091] {
            clamp.add(turned(
                v(x, y, 0.5 * d + 0.0032),
                v(0.0, 0.0, 1.0),
                &[(0.0, 0.0), (0.0045, 0.0), (0.0045, 0.0032), (0.0, 0.0032)],
                6,
            ));
        }
    }
    parts.push(clamp.with(metal("Fe", 0.3)?)?);
    // Label on the winding with eight dots that turn black at 40, 50 … 110 °C and stay so, laid on the core.
    let steps = 8;
    parts.push(sheet(
        v(-0.0545, foot + 0.1003, 0.0135),
        (v(0.109, 0.0, 0.0), v(0.0, 0.0, -0.020)),
        (1090, 200),
        Ink::Print,
        |a, b| {
            let k = (a * f64::from(steps)).floor().min(f64::from(steps - 1));
            let (x, z) = ((a * f64::from(steps) - k - 0.5) * 13.6, (b - 0.5) * 20.0);
            let q = x.hypot(z);
            let turned = 1.0 / (1.0 + (-(hot - 40.0 - 10.0 * k) / 0.4).exp());
            if q < 4.6 {
                let c = 0.74 * (1.0 - turned) + 0.03 * turned;
                [c, c, 0.96 * c]
            } else if q < 5.1 {
                [0.05; 3]
            } else {
                [0.80, 0.62, 0.10]
            }
        },
    )?);
    let mut leads = Surf::default();
    for (i, x) in [-0.030, -0.018, 0.018, 0.030].into_iter().enumerate() {
        let s = f64::from(i as u32) - 1.5;
        leads.add(cable(
            &[
                v(x, foot + 0.072, 0.0405),
                v(x, foot + 0.070, 0.055),
                v(x + 0.01 * s, 0.02, 0.075),
                v(0.10 + 0.012 * s, 0.003, 0.10 + 0.01 * s),
                v(0.30, 0.003, 0.02 + 0.008 * s),
                v(0.6, 0.003, -0.05 + 0.01 * s),
            ],
            0.0016,
        ));
    }
    parts.push(leads.round(plastic([0.03, 0.05, 0.25], 733)?)?);
    Ok(parts.into())
}

pub(crate) const PERSISTENT_RING: Phenomenon = Phenomenon {
    id: "persistent_ring",
    label: "流れ続ける超伝導の輪",
    group: Group::Electric,
    terms: &["PH-07-010"],
    about: "液体窒素に漬けた超伝導体の黒い輪。磁石の中で冷やしてから磁石をどけると、輪を貫く磁束が残り、電池がないのに百アンペアほどの電流が流れ続ける。まわりの方位磁針は、輪の電流が作る磁場と地磁気を足した向きをさす（赤い側が N）。遠い磁針ほど北に近い。温度が臨界温度を越えると電流は 0 になり、すべて北をさす。電流は磁束÷輪のインダクタンス、磁場はビオ・サバールの式。材料が流せる電流の上限は代表値（照合していない）。液体窒素は面の反射（屈折率 1.2、照合していない）だけを描き、光の折れ曲がりと霧は省く。磁針どうしの影響は省く",
    inputs: &[
        input("field", "冷やすときの磁場", "mT", 5.0, 0.0, 500.0),
        input("temperature", "輪の温度", "K", 77.0, 4.0, 300.0),
        input("critical", "臨界温度", "K", 92.0, 1.0, 200.0),
        input("earth", "地磁気の水平成分", "µT", 30.0, 1.0, 70.0),
        SEED,
    ],
    duration: None,
    view: View::new([0.03, 0.34, 0.36], [0.0, 0.012, 0.025], 42.0, Light::Void),
    build: persistent_ring,
};

pub(crate) const TOURMALINE: Phenomenon = Phenomenon {
    id: "dusted_tourmaline",
    label: "粉をまぶした電気石",
    group: Group::Electric,
    terms: &["PH-07-044"],
    about: "温めた電気石が冷えると、結晶の両端に反対の電気が現れる（焦電効果）。布でこして互いにこすれた 2 種の粉をふりかけると、負に帯電した黄色い硫黄は正の端に、正に帯電した赤い鉛丹は負の端に付き、まん中には付かない（クントの方法）。粉の量は、端の電荷（焦電係数×温度の変化、空気の絶縁が耐える 27 µC/m² まで）が作る電場を粉の電荷が打ち消すまで付くとして計算する。焦電係数 4 µC/(m² K)、粉の電荷 1 mC/kg、粉の粒の大きさ、粉と石の色は代表値（照合していない）。粉の位置と紙に落ちた粉は乱数",
    inputs: &[
        input("cooling", "下がった温度", "K", 60.0, -200.0, 200.0),
        input("coefficient", "焦電係数", "µC/(m² K)", 4.0, 0.0, 800.0),
        SEED,
    ],
    duration: None,
    view: View::new([0.015, 0.080, 0.105], [0.0, 0.007, 0.0], 40.0, Light::Void),
    build: tourmaline,
};

pub(crate) const NICKEL_FRINGES: Phenomenon = Phenomenon {
    id: "nickel_fringes",
    label: "磁石で縮む棒と光の輪",
    group: Group::Electric,
    terms: &["PH-07-046", "PH-07-022", "PH-07-045"],
    about: "レーザー光を半分に分け、二つの鏡から戻して重ねると、手前のすりガラスに明暗の輪が出る。右の鏡はコイルに入れたニッケルの棒の端にあり、磁化すると棒が 10 万分の数だけ縮んで輪が動く。初めの 6 秒で電流を正から負、また正へ変える。磁化は電流より遅れて変わる（ヒステリシス）ので、電流が 0 でも輪は元の位置に戻らない。続く 4 秒は、奥の鏡を支えるセラミックに正と負の電圧をかける。伸びは電場の 2 乗に比例し（電歪）、どちらの向きの電圧でも伸びる。光の行路の差から輪を計算する。ニッケルの磁化曲線は代表値、電歪の係数は検証用の例の値（照合していない）。光の筋は見えない明るさなので描かない。レーザーと鏡の間の広げるレンズは省く",
    inputs: &[
        input("current", "コイルの電流の最大", "A", 2.0, 0.0, 20.0),
        input("turns", "コイルの巻き数", "1/m", 3000.0, 100.0, 20_000.0),
        input("volts", "セラミックの電圧の最大", "V", 1000.0, 0.0, 3000.0),
        input("spread", "光の広がり", "rad", 0.12, 0.01, 0.3),
        input("power", "レーザーの強さ", "mW", 5.0, 0.0, 100.0),
        input("room", "部屋の明るさ", "cd/m²", 40.0, 0.0, 200.0),
    ],
    duration: Some(10.0),
    view: View::new([0.20, 0.27, 0.50], [0.0, 0.055, 0.02], 40.0, Light::Void),
    build: nickel_fringes,
};

pub(crate) const WARM_TRANSFORMER: Phenomenon = Phenomenon {
    id: "warm_transformer",
    label: "熱くなった変圧器の鉄心",
    group: Group::Electric,
    terms: &["PH-07-029", "PH-07-022"],
    about: "交流をかけ続けた変圧器。鉄の磁化は磁場に遅れてついてくるので、1 周期ごとに磁化曲線の輪の面積だけのエネルギーが熱になる。鉄心の上に貼った札の丸は、左から 40、50…110 °C に達すると黒くなり、冷めても戻らない。温度は、輪の面積×周波数×体積を、表面から逃げる熱（10 W/(m² K)）とつり合わせて求める。磁化曲線の形と放熱の係数は代表値（照合していない）で、うず電流と銅線の熱は入れていない。薄い鉄板は実物より厚く描く",
    inputs: &[
        input("frequency", "周波数", "Hz", 60.0, 0.0, 2000.0),
        input("drive", "磁場の最大", "A/m", 300.0, 0.0, 2000.0),
        input("pinning", "磁壁の動きにくさ", "A/m", 60.0, 0.0, 1000.0),
    ],
    duration: None,
    view: View::new([0.17, 0.27, 0.30], [0.0, 0.055, 0.0], 32.0, Light::Void),
    build: warm_transformer,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// On the axis the field of a ring is `µ0 I R² / 2 (R² + z²)^1.5`.
    #[test]
    fn rings_have_the_field_of_the_textbook() {
        let (r, z) = (0.03, 0.115);
        let b = ring_field(v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), r, v(z, 0.0, 0.0));
        let expected = 0.5 * MU_0 * r * r / (r * r + z * z).powf(1.5);
        assert!((b.x / expected - 1.0).abs() < 1e-6, "{b:?}");
        // In the plane of a small ring: minus half of that far away.
        let far = 3.0;
        let c = ring_field(v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), r, v(0.0, far, 0.0));
        assert!((c.x / (-1e-7 * PI * r * r / far.powi(3)) - 1.0).abs() < 1e-3);
        assert_eq!(kept(5e-3, (0.03, 0.0035), 93.0, 92.0), 0.0);
        // The energy ½ L I² equals ½ Φ I.
        let i = kept(5e-3, (0.03, 0.0035), 77.0, 92.0);
        assert!((100.0..250.0).contains(&i), "{i}");
    }

    /// Close to a wide charged disc the field is `σ/2ε₀`; the ends draw opposite powders.
    #[test]
    fn the_ends_charge() {
        let s = 1e-6;
        let e = end_field(s, (0.5, 0.2), v(0.53, 0.0, 0.0));
        // On the axis of a disc: σ/2ε₀ (1 − z/√(z² + r²)).
        let expected = s / (2.0 * 8.854e-12) * (1.0 - 0.03 / 0.03f64.hypot(0.2));
        assert!((e.x / expected - 1.0).abs() < 0.03, "{} {expected}", e.x);
        let (a, b) = (
            end_field(s, (0.04, 0.011), v(0.03, 0.012, 0.0)).y,
            end_field(s, (0.04, 0.011), v(-0.03, 0.012, 0.0)).y,
        );
        assert!(a > 0.0 && (a + b).abs() < 1e-9 * a);
    }

    /// Nickel of 10 cm that is magnetised to saturation shortens by 4 µm: 12.6 fringes of red light. The loop leaves some
    /// of it at zero current.
    #[test]
    fn nickel_shortens() {
        let shift = nickel_strain(-4e-5, 1.0).unwrap() * 0.10;
        assert!((2.0 * shift / 632.8e-9 + 12.64).abs() < 0.01, "{shift:e}");
        let run = nickel_loop(6000.0).unwrap();
        let (rest, force) = run.remanence_and_coercivity().unwrap();
        assert!(
            rest.value() > 0.1 * 4.9e5 && force.value().abs() > 100.0,
            "{rest:?} {force:?}"
        );
    }

    /// Silicon steel loses 1 to 5 W/kg at 1.5 T and 50 Hz (class of ordinary sheets; unverified). The area of the loop is
    /// at most a rectangle `4 Bmax Hc`.
    #[test]
    fn the_core_warms() {
        let run = steel_loop(300.0, 60.0).unwrap();
        let loss = run.loss_density().value().abs();
        let (_, force) = run.remanence_and_coercivity().unwrap();
        let top = MU_0 * run.ascending_m.last().unwrap().value();
        assert!(
            loss < 4.0 * top * force.value().abs() * 1.05,
            "{loss} {top} {force:?}"
        );
        let per_kg = loss * 50.0 / 7650.0;
        assert!((1.0..5.0).contains(&per_kg), "{per_kg} W/kg at {top} T");
        assert_eq!(core_heat(0.0, 60.0, (1.0, 1.0), 10.0, 22.0), 22.0);
    }
}
