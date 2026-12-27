//! Bodies that a magnetic field holds: liquid oxygen between poles and graphite above magnets.
//!
//! Terms: PH-07-020, PH-07-021

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Length, Quantity, Temperature};
use echo_em::magnetism::dipole::{Dipole, DipoleEnsemble};
use echo_em::magnetism::thermal::curie_susceptibility;
use echo_light::integrator::{Material, Scattering, SpectralSurface};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;

use super::text;
use crate::shapes::{Surf, V, v};
use crate::surfaces::{band, metal};
use crate::{Cx, Parts, flat, rgb, stuff};

const MU_0: f64 = 4e-7 * PI;

/// Field of an evenly charged rectangle in the plane `y = 0` with the half sides `a`, `b`, for
/// `μ0 M = 1 T`: the pole face of a block magnet.
fn face(a: f64, b: f64, p: V) -> V {
    let mut out = v(0.0, 0.0, 0.0);
    for (u, su) in [(p.x + a, 1.0), (p.x - a, -1.0)] {
        for (w, sw) in [(p.z + b, 1.0), (p.z - b, -1.0)] {
            let r = (u * u + w * w + p.y * p.y).sqrt();
            let s = su * sw;
            out = out
                + v(
                    -(w + r).max(1e-12).ln(),
                    (u * w).atan2(p.y * r),
                    -(u + r).max(1e-12).ln(),
                ) * s;
        }
    }
    out * (0.25 / PI)
}

/// Block magnet that stands on `y = 0`, magnetised upwards, for a remanence of 1 T.
fn block(a: f64, b: f64, high: f64, p: V) -> V {
    face(a, b, p - v(0.0, high, 0.0)) - face(a, b, p)
}

/// Four square magnets side by side, north and south poles up in turn, tops at `y = 0`.
struct Board {
    side: f64,
    high: f64,
    remanence: f64,
}

impl Board {
    fn field(&self, p: V) -> V {
        let h = 0.5 * self.side;
        let mut sum = v(0.0, 0.0, 0.0);
        for (x, z, s) in [(-h, -h, 1.0), (h, -h, -1.0), (h, h, 1.0), (-h, h, -1.0)] {
            sum = sum + block(h, h, self.high, p + v(-x, self.high, -z)) * (s * self.remanence);
        }
        sum
    }

    /// Magnetic energy of a flat plate per volume, J/m³: `−(χ⊥ B⊥² + χ∥ B∥²) / 2μ0`, averaged.
    fn energy(&self, chi: [f64; 2], half: f64, thick: f64, y: f64, turn: f64) -> f64 {
        let n = 14;
        let (s, c) = turn.sin_cos();
        let mut sum = 0.0;
        for i in 0..n {
            for j in 0..n {
                for k in 0..3 {
                    let q = |i: i32| half * (2.0 * (f64::from(i) + 0.5) / f64::from(n) - 1.0);
                    let (x, z) = (q(i), q(j));
                    let b = self.field(v(
                        x * c - z * s,
                        y + thick * (f64::from(k) + 0.5) / 3.0,
                        x * s + z * c,
                    ));
                    sum -= chi[0] * b.y * b.y + chi[1] * (b.x * b.x + b.z * b.z);
                }
            }
        }
        sum / (f64::from(3 * n * n) * 2.0 * MU_0)
    }
}

/// Gap under the plate where its weight and the push of the field agree, m, and its turn, rad.
fn hover(board: &Board, half: f64, thick: f64, weight: f64) -> (f64, f64) {
    // Pyrolytic graphite, across and along the layers (Simon, Heflinger & Geim 2001, Am. J. Phys. 69,
    // 702; unverified).
    let chi = [-450e-6, -85e-6];
    // It turns to where the energy is least.
    let turn = (0..=6)
        .map(|i| f64::from(i) * PI / 24.0)
        .min_by(|a, b| {
            let e = |t| board.energy(chi, half, thick, 1e-3, t);
            e(*a).total_cmp(&e(*b))
        })
        .unwrap_or(0.0);
    let push = |y: f64| {
        let e = |y| board.energy(chi, half, thick, y, turn);
        let d = 2e-5;
        (e(y - d) - e(y + d)) / (2.0 * d)
    };
    let (mut lo, mut hi) = (5e-5, 0.01);
    if push(lo) < weight {
        return (0.0, turn);
    }
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if push(mid) > weight {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (0.5 * (lo + hi), turn)
}

pub(super) fn floating_graphite(cx: &Cx) -> Result<Parts, String> {
    let side = 1e-3 * cx.get("magnet");
    let board = Board {
        side,
        high: side,
        remanence: cx.get("remanence"),
    };
    let (half, thick) = (0.5e-3 * cx.get("plate"), 1e-3 * cx.get("thickness"));
    let weight = 2200.0 * cx.si("env.planet.surface_gravity")?;
    let (gap, turn) = hover(&board, half, thick, weight);
    let base = 0.004;
    let top = base + side;
    let mut magnets = Surf::default();
    for (x, z) in [(-1.0, -1.0), (0.0, -1.0), (-1.0, 0.0), (0.0, 0.0)] {
        let e = 4e-5;
        magnets.add(Surf::block(
            v(x * side + e, base, z * side + e),
            v((x + 1.0) * side - e, top, (z + 1.0) * side - e),
            5e-4,
        ));
    }
    // The plate is a pile of layers whose edges do not end in one plane.
    let rng = Rng::new(7, 0x64A);
    let layers = 7;
    let mut plate = Surf::default();
    for i in 0..layers {
        let u = |k| 1e-4 * rng.uniform_f64(i, 0, k);
        let y = |i: u32| gap + thick * f64::from(i) / f64::from(layers);
        plate.add(Surf::block(
            v(-half + u(0), y(i), -half + u(1)),
            v(half - u(2), y(i + 1), half - u(3)),
            1.5e-5,
        ));
    }
    let (s, c) = turn.sin_cos();
    plate.map(|p| v(p.x * c - p.z * s, p.y + top, p.x * s + p.z * c));
    let r = 1.35 * side;
    let foot = Surf::block(v(-r, 0.0, -r), v(r, base, r), 6e-4);
    // Graphite along the layers, nearly the same over the visible range (unverified).
    let graphite = Material::surface(SpectralSurface::Conductor {
        n: flat(2.7),
        k: flat(1.4),
        alpha: 0.5,
        scattering: Scattering::Single,
    });
    Ok(vec![
        magnets.with(metal("Cr", 0.07)?)?,
        plate.with(graphite)?,
        foot.with(metal("Fe", 0.28)?)?,
    ]
    .into())
}

/// Susceptibility of liquid oxygen at the boiling point. The two spins of a molecule give the law of
/// Curie; the neighbours, which turn against each other, weaken it as a Weiss temperature of 40 K
/// (chosen so that the measured 3.5e-3 comes out; unverified).
fn oxygen(density: f64, kelvin: f64) -> Result<f64, String> {
    let number = density / 0.031_998 * 6.022_140_76e23;
    curie_susceptibility(
        Quantity::new(number),
        2.0,
        1.0,
        Temperature::new(kelvin + 40.0),
    )
    .map_err(text)
}

/// `B²` between two round poles that face each other along `x`, over `(x, r)`.
struct Gap {
    half: f64,
    step: f64,
    count: usize,
    table: Vec<f64>,
}

impl Gap {
    /// The faces are set with small magnets as deep as the poles; the field in the middle becomes
    /// `middle` (T).
    fn new(half: f64, face: f64, deep: f64, middle: f64) -> Result<Self, String> {
        let q = Length::new;
        let mut poles = DipoleEnsemble::new();
        let (rings, slices) = (10, 14);
        for i in 0..rings {
            let r = face * (f64::from(i) + 0.5) / f64::from(rings);
            let n = 6 * i + 4;
            for k in 0..n {
                let (s, c) = (2.0 * PI * f64::from(k) / f64::from(n)).sin_cos();
                for d in 0..slices {
                    // Thin slices near the face, where the liquid is.
                    let at = |d: i32| deep * (f64::from(d) / f64::from(slices)).powi(2);
                    let (a, b) = (at(d), at(d + 1));
                    let moment = r * (b - a) / f64::from(n);
                    for side in [-1.0, 1.0] {
                        poles.push(Dipole {
                            position: [q(side * (half + 0.5 * (a + b))), q(r * c), q(r * s)],
                            moment: [
                                Quantity::new(moment),
                                Quantity::new(0.0),
                                Quantity::new(0.0),
                            ],
                        });
                    }
                }
            }
        }
        let square = |x: f64, r: f64| -> Result<f64, String> {
            let b = poles.field([q(x), q(r), q(0.0)]).map_err(text)?;
            Ok(b.iter().map(|b| b.value().powi(2)).sum())
        };
        let norm = middle * middle / square(0.0, 0.0)?;
        let count = 48;
        let step = 2.0 * face / (count - 1) as f64;
        let mut table = Vec::with_capacity(count * count);
        for i in 0..count {
            // Between the small magnets of the outermost slice and the face the sum is grainy.
            let x = 0.94 * half * i as f64 / (count - 1) as f64;
            for j in 0..count {
                table.push(norm * square(x, step * j as f64)?);
            }
        }
        Ok(Self {
            half: 0.94 * half,
            step,
            count,
            table,
        })
    }

    fn square(&self, x: f64, r: f64) -> f64 {
        let n = self.count - 1;
        let u = (x.abs() / self.half).min(1.0) * n as f64;
        let w = (r / self.step).min(n as f64);
        let (i, j) = ((u as usize).min(n - 1), (w as usize).min(n - 1));
        let (a, b) = (u - i as f64, w - j as f64);
        let at = |i: usize, j: usize| self.table[i * self.count + j];
        (1.0 - a) * ((1.0 - b) * at(i, j) + b * at(i, j + 1))
            + a * ((1.0 - b) * at(i + 1, j) + b * at(i + 1, j + 1))
    }

    fn reach(&self) -> f64 {
        self.step * (self.count - 1) as f64
    }
}

/// Liquid whose surface has one pressure: `χB²/2μ0 − ρ g y = c`.
struct Held<'a> {
    gap: &'a Gap,
    half: f64,
    pull: f64,
    weight: f64,
}

impl Held<'_> {
    /// Distance of the surface from the axis in the direction `angle` from level, `None` where the
    /// liquid would run out.
    fn radius(&self, x: f64, angle: f64, c: f64) -> Option<f64> {
        let left = |r: f64| self.pull * self.gap.square(x, r) - self.weight * r * angle.sin() - c;
        let n = 60;
        let mut inside = 0.0;
        if left(0.0) <= 0.0 {
            return Some(0.0);
        }
        for i in 1..=n {
            let r = self.gap.reach() * f64::from(i) / f64::from(n);
            if left(r) <= 0.0 {
                let mut out = r;
                for _ in 0..30 {
                    let mid = 0.5 * (inside + out);
                    if left(mid) > 0.0 {
                        inside = mid;
                    } else {
                        out = mid;
                    }
                }
                return Some(inside);
            }
            inside = r;
        }
        None
    }

    fn volume(&self, c: f64) -> Option<f64> {
        let (n, m) = (24, 32);
        let mut sum = 0.0;
        for i in 0..n {
            let x = self.half * (2.0 * (f64::from(i) + 0.5) / f64::from(n) - 1.0);
            for k in 0..m {
                let r = self.radius(x, 2.0 * PI * f64::from(k) / f64::from(m), c)?;
                sum += 0.5 * r * r;
            }
        }
        Some(sum * 2.0 * self.half / f64::from(n) * 2.0 * PI / f64::from(m))
    }

    /// Pressure constant for a volume. More than the field can carry has fallen down.
    fn level(&self, volume: f64) -> f64 {
        let (mut lo, mut hi) = (
            0.0,
            self.pull * self.gap.table.iter().fold(0.0, |a, b| b.max(a)),
        );
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if self.volume(mid).is_none_or(|v| v > volume) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi
    }
}

/// Clear pale blue liquid. The bands belong to pairs of molecules, so they go with the square of the
/// density: cross-sections of the pairs from the gas (Thalman & Volkamer 2013, rounded; unverified for
/// the liquid). Index 1.22 (unverified).
fn blue(density: f64) -> Result<Material, String> {
    let n = density / 0.031_998 * 6.022_140_76e23 * 1e-6;
    // nm, width nm, 1e-46 cm⁵.
    let bands = [
        (446.5, 3.0, 0.6),
        (477.0, 3.5, 6.6),
        (532.5, 5.0, 1.0),
        (577.3, 6.0, 11.0),
        (630.0, 7.5, 7.2),
        (760.0, 9.0, 2.0),
    ];
    let lines: Vec<_> = bands
        .iter()
        .map(|&(at, wide, peak)| (band(at, wide), peak * 1e-46 * n * n * 100.0))
        .collect();
    let absorb = rgb::sampled(|l| lines.iter().map(|(b, a)| a * b.eval(l)).sum());
    let medium = MediumSpec::new(absorb, flat(0.0), 0.0).map_err(text)?;
    Ok(Material::surface(SpectralSurface::Dielectric {
        glass: Glass::from_function("liquid oxygen", [0.3, 0.9], |_| 1.22),
        alpha: 0.0,
        exterior: None,
        scattering: Scattering::Single,
    })
    .with_interior(medium))
}

pub(super) fn paramagnetic_oxygen(cx: &Cx) -> Result<Parts, String> {
    let (density, boiling) = (1141.0, 90.19);
    let half = 0.5e-3 * cx.get("gap");
    let face = 0.012;
    let gap = Gap::new(half, face, 0.05, cx.get("field"))?;
    let chi = oxygen(density, boiling)?;
    // Heat from the poles through the film of gas under the boiling liquid, 40 kW/m² (unverified), and
    // the heat of evaporation 213 kJ/kg.
    let loss = 2.0 * PI * face * face * 40e3 / 213e3 / density;
    let volume = (1e-6 * cx.get("volume") - loss * cx.time).max(2e-8);
    let held = Held {
        gap: &gap,
        half,
        pull: chi / (2.0 * MU_0),
        weight: density * cx.si("env.planet.surface_gravity")?,
    };
    let c = held.level(volume);
    let axis = 0.095;
    let n = 72;
    let mut liquid = Surf::default();
    let sides = 128;
    for i in 0..=n {
        // The ends lie just inside the metal.
        let w = f64::from(i) / f64::from(n);
        let x = (half + 5e-5) * -(PI * w).cos();
        for k in 0..sides {
            let a = 2.0 * PI * f64::from(k) / f64::from(sides);
            let r = held.radius(x, a, c).unwrap_or(0.0).max(1e-5);
            liquid.v.push(v(x, axis + r * a.sin(), r * a.cos()));
        }
    }
    let at = |i: u32, k: u32| i * sides as u32 + k % sides as u32;
    for i in 0..n as u32 {
        for k in 0..sides as u32 {
            liquid.push(at(i, k), at(i, k + 1), at(i + 1, k + 1));
            liquid.push(at(i, k), at(i + 1, k + 1), at(i + 1, k));
        }
    }
    for (i, front) in [(0, false), (n as u32, true)] {
        let middle = liquid.v.len() as u32;
        let x = liquid.v[at(i, 0) as usize].x;
        liquid.v.push(v(x, axis, 0.0));
        for k in 0..sides as u32 {
            let (a, b) = (at(i, k), at(i, k + 1));
            if front {
                liquid.push(middle, b, a);
            } else {
                liquid.push(middle, a, b);
            }
        }
    }
    // Outwards: the normal of the first ring must point away from the axis.
    let volume_sign: f64 = liquid
        .t
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| liquid.v[i as usize] - v(0.0, axis, 0.0));
            a.dot(b.cross(c))
        })
        .sum();
    if volume_sign < 0.0 {
        liquid.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    let mut poles = Surf::default();
    let mut yoke = Surf::default();
    let mut coils = Surf::default();
    for s in [-1.0, 1.0] {
        let turned = |profile: &[(f64, f64)]| {
            let mut p = Surf::lathe(profile, 128);
            // The axis of the lathe goes to ±x.
            p.map(|p| v(s * p.y, axis + p.x, s * p.z));
            // Both maps are mirror images.
            p.t.iter_mut().for_each(|t| t.swap(1, 2));
            p
        };
        let e = 6e-4;
        poles.add(turned(&[
            (0.0, half),
            (face - e, half),
            (face, half + e),
            (0.021, half + 0.013),
            (0.021, half + 0.055),
            (0.0, half + 0.055),
        ]));
        // Windings: turns of enamelled wire of 2 mm.
        let (a, b) = (half + 0.018, half + 0.050);
        let mut rope = vec![(0.022, a)];
        for i in 0..16 {
            for j in 0..6 {
                let q = PI * f64::from(j) / 5.0;
                rope.push((
                    0.036 + 0.001 * q.sin(),
                    a + 0.002 * (f64::from(i) + 0.5 - 0.499 * q.cos()),
                ));
            }
        }
        rope.push((0.022, b));
        coils.add(turned(&rope));
        yoke.add(Surf::block(
            v(
                if s > 0.0 { half + 0.053 } else { -half - 0.077 },
                0.0,
                -0.03,
            ),
            v(
                if s > 0.0 { half + 0.077 } else { -half - 0.053 },
                0.137,
                0.03,
            ),
            0.0015,
        ));
    }
    yoke.add(Surf::block(
        v(-half - 0.0531, 0.0, -0.03),
        v(half + 0.0531, 0.024, 0.03),
        0.0015,
    ));
    Ok(vec![
        liquid.round(blue(density)?)?,
        poles.with(metal("Fe", 0.22)?)?,
        coils.round(stuff::glaze([0.32, 0.075, 0.018], 0.15, 921)?)?,
        yoke.with(stuff::glaze([0.05, 0.13, 0.17], 0.3, 922)?)?,
    ]
    .into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use echo_core::units::{Acceleration, Density};
    use echo_em::magnetism::levitation::levitation_required_b_db_dz;
    use echo_em::magnetism::magnet::RectangularMagnet;

    /// The field off the axis comes from the same charges as the closed form on the axis.
    #[test]
    fn block_field_agrees_on_the_axis_and_has_no_sources() {
        let (a, b, h) = (0.006, 0.004, 0.01);
        let m = RectangularMagnet::new(
            Quantity::new(1.0 / MU_0),
            Length::new(a),
            Length::new(b),
            Length::new(h),
        )
        .unwrap();
        for y in [0.011, 0.015, 0.03] {
            let ours = block(a, b, h, v(0.0, y, 0.0)).y;
            let theirs = m.axial_field(Length::new(y - 0.5 * h)).value();
            assert!((ours / theirs - 1.0).abs() < 1e-6, "{ours} {theirs}");
        }
        let (p, d) = (v(0.004, 0.013, 0.003), 1e-6);
        let f = |q| block(a, b, h, q);
        let div = (f(p + v(d, 0.0, 0.0)) - f(p - v(d, 0.0, 0.0))).x
            + (f(p + v(0.0, d, 0.0)) - f(p - v(0.0, d, 0.0))).y
            + (f(p + v(0.0, 0.0, d)) - f(p - v(0.0, 0.0, d))).z;
        let steep = (f(p + v(0.0, d, 0.0)) - f(p - v(0.0, d, 0.0))).y.abs();
        assert!(div.abs() < 1e-5 * steep, "{div} {steep}");
    }

    /// Where the plate floats, `B dB/dy` averaged over it carries its weight.
    #[test]
    fn graphite_floats_about_a_millimetre_high() {
        let board = Board {
            side: 0.012,
            high: 0.012,
            remanence: 1.3,
        };
        let (gap, _) = hover(&board, 0.006, 5e-4, 2200.0 * 9.81);
        assert!((3e-4..3e-3).contains(&gap), "{gap}");
        // With one susceptibility for all directions the needed product is known in closed form.
        let need =
            levitation_required_b_db_dz(-450e-6, Density::new(2200.0), Acceleration::new(9.81))
                .unwrap()
                .value();
        let push = |y: f64| {
            let e = |y| board.energy([-450e-6; 2], 0.006, 5e-4, y, 0.0);
            (e(y - 1e-5) - e(y + 1e-5)) / 2e-5
        };
        let (n, y) = (40, 1.0e-3);
        let mut mean = 0.0;
        for i in 0..n * n {
            let q = |i: i32| 0.006 * (2.0 * (f64::from(i) + 0.5) / f64::from(n) - 1.0);
            let sq = |y: f64| {
                let b = board.field(v(q(i % n), y + 2.5e-4, q(i / n)));
                b.dot(b)
            };
            mean -= (sq(y + 1e-5) - sq(y - 1e-5)) / 4e-5 / f64::from(n * n);
        }
        let ratio = push(y) / (2200.0 * 9.81) / (mean / need);
        assert!((ratio - 1.0).abs() < 0.05, "{ratio}");
    }

    #[test]
    fn oxygen_is_as_magnetic_as_measured_and_stays_in_the_gap() {
        let chi = oxygen(1141.0, 90.19).unwrap();
        assert!((chi / 3.47e-3 - 1.0).abs() < 0.05, "{chi}");
        let half = 0.006;
        let gap = Gap::new(half, 0.012, 0.05, 1.0).unwrap();
        assert!((gap.square(0.0, 0.0) - 1.0).abs() < 1e-9);
        let held = Held {
            gap: &gap,
            half,
            pull: chi / (2.0 * MU_0),
            weight: 1141.0 * 9.81,
        };
        let c = held.level(3e-6);
        assert!((held.volume(c).unwrap() / 3e-6 - 1.0).abs() < 1e-3);
        // Hydrostatics: between the highest and the lowest point of the surface the field makes up for
        // the height.
        let (up, down) = (
            held.radius(0.0, 0.5 * PI, c).unwrap(),
            held.radius(0.0, -0.5 * PI, c).unwrap(),
        );
        assert!(down > up);
        let field = held.pull * (gap.square(0.0, up) - gap.square(0.0, down));
        let column = 1141.0 * 9.81 * (up + down);
        assert!((field / column - 1.0).abs() < 1e-6, "{field} {column}");
    }
}
