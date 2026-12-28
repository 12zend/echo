//! Charges set free by light, and the light and tracks of fast particles.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_core::units::{Density, Energy, Length, Mass, Time};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Material;
use echo_light::integrator::extended::{ToLocal, VolumeEmission};
use echo_micro::radiation::beta::electron_rest_energy;
use echo_micro::radiation::compton::{klein_nishina_differential, recoil_energy};
use echo_micro::radiation::decay::{decay_constant, remaining_analytic};
use echo_micro::radiation::photoelectric::photoelectron_energy_from_wavelength;
use echo_micro::radiation::stopping::{Medium, bethe_bloch};
use echo_micro::radiation::{ELECTRON_MASS, ELEMENTARY_CHARGE, MEV_IN_J};
use echo_optmat::dispersion::Glass;

use super::kit::{
    SEED, brass, cable, drum, laboratory, lines, panel, plastic, rod, scaled, thin_glass, turned,
};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::places::{herd, shared};
use crate::shapes::{Surf, V, noise, perpendicular, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases};

/// Conductor made of the stem and the leaf of an electroscope: strips cut into pieces that each carry an even
/// charge.
struct Leaf {
    long: f64,
    wide: f64,
    pieces: usize,
}

impl Leaf {
    /// Potential in the middle of a flat piece `a × b` with the charge 1 C, V.
    fn own(a: f64, b: f64, k: f64) -> f64 {
        // ∫ dA/r over a rectangle from its middle.
        2.0 * k / (a * b) * (a * (b / a).asinh() + b * (a / b).asinh())
    }

    /// Capacitance (F) of the leaf at `angle` from the stem and the stem beside it, far from other bodies.
    ///
    /// Terms: PH-07-011
    fn capacitance(&self, angle: f64, k: f64) -> f64 {
        let (n, d) = (self.pieces, self.long / self.pieces as f64);
        let (s, c) = angle.sin_cos();
        // The leaf hangs from the hinge at the origin; the stem runs down beside it and up to the plate.
        let mut at: Vec<V> = (0..n)
            .map(|i| {
                let t = (i as f64 + 0.5) * d;
                v(s * t, -c * t, 0.0)
            })
            .collect();
        at.extend((0..2 * n).map(|i| v(-5e-4, (i as f64 + 0.5) * d - self.long, 0.0)));
        let m = at.len();
        let mut a = vec![vec![0.0; m + 1]; m];
        for i in 0..m {
            for j in 0..m {
                a[i][j] = if i == j {
                    Self::own(d, self.wide, k)
                } else {
                    // Strips are wide: the mean distance over the width, by four points across.
                    let r = at[i] - at[j];
                    (0..4)
                        .map(|q| {
                            let z = self.wide * ((f64::from(q) + 0.5) / 8.0);
                            0.25 * k / (r.dot(r) + z * z).sqrt()
                        })
                        .sum()
                };
            }
            a[i][m] = 1.0;
        }
        // Gauss's elimination: charges for the potential 1 V.
        for i in 0..m {
            let p = (i..m)
                .max_by(|&x, &y| a[x][i].abs().total_cmp(&a[y][i].abs()))
                .unwrap_or(i);
            a.swap(i, p);
            let (done, rest) = a.split_at_mut(i + 1);
            let pivot = &done[i];
            for row in rest {
                let f = row[i] / pivot[i];
                for (x, p) in row[i..].iter_mut().zip(&pivot[i..]) {
                    *x -= f * p;
                }
            }
        }
        let mut x = vec![0.0; m];
        for i in (0..m).rev() {
            let rest: f64 = (i + 1..m).map(|j| a[i][j] * x[j]).sum();
            x[i] = (a[i][m] - rest) / a[i][i];
        }
        x.iter().sum()
    }

    /// Voltage that holds the leaf at each of a row of angles: the turning force of the field, `V²/2 dC/dθ`,
    /// balances that of the weight `sheet` (kg/m²).
    fn voltages(&self, sheet: f64, gravity: f64, k: f64) -> Vec<(f64, f64)> {
        let step = 0.05;
        let c: Vec<f64> = (0..=29)
            .map(|i| self.capacitance(0.04 + step * f64::from(i), k))
            .collect();
        (1..29)
            .map(|i| {
                let angle = 0.04 + step * i as f64;
                let turn = (c[i + 1] - c[i - 1]) / (2.0 * step);
                let weight =
                    sheet * self.wide * self.long * gravity * 0.5 * self.long * angle.sin();
                (angle, (2.0 * weight / turn.max(1e-18)).sqrt())
            })
            .collect()
    }
}

/// Angle at the voltage `volts`; the leaf lies on the stem when there is none.
fn angle_at(table: &[(f64, f64)], volts: f64) -> f64 {
    let mut last = (0.0, 0.0);
    for &(a, u) in table {
        if u >= volts {
            return last.0 + (a - last.0) * (volts - last.1) / (u - last.1).max(1e-9);
        }
        last = (a, u);
    }
    last.0
}

/// Electrons that leave the plate in a second: photons of `watts` at the wavelength `nm` times the share `yields`,
/// none when the photon has less energy than the work function `work`.
///
/// Terms: PH-02-048
fn set_free(nm: f64, work: f64, watts: f64, yields: f64) -> f64 {
    let l = Length::new(nm * 1e-9);
    if photoelectron_energy_from_wavelength(l, Energy::new(work)).value() > 0.0 {
        yields * watts / echo_micro::radiation::photoelectric::photon_energy(l).value()
    } else {
        0.0
    }
}

fn electroscope(cx: &Cx) -> Result<Parts, String> {
    let k = 1.0 / (4.0 * PI * cx.si("const.epsilon_0")?);
    let leaf = Leaf {
        long: 0.045,
        wide: 0.007,
        pieces: 16,
    };
    let table = leaf.voltages(
        19_300.0 * 1e-9 * cx.get("leaf"),
        cx.si("env.planet.surface_gravity")?,
        k,
    );
    // Charge on the whole: leaf and stem, and the zinc plate above (a square of the side `a` has 0.367 · 4πε₀ a).
    let side = 0.06;
    let c = leaf.capacitance(0.5, k) + 0.367 * side / k;
    let area = side * side;
    let watts = cx.get("lamp") * area;
    // Zinc: 4.3 eV (representative; between 3.6 and 4.9 in the tables; unverified).
    let work = cx.get("work") * ELEMENTARY_CHARGE;
    let rate = set_free(
        cx.get("wavelength"),
        work,
        watts,
        10f64.powf(cx.get("yield")),
    );
    let lit = (cx.time - 1.0).max(0.0);
    let volts = (cx.get("voltage") - rate * ELEMENTARY_CHARGE * lit / c).max(0.0);
    let angle = angle_at(&table, volts);

    // Metal case with glass in front and behind, on a foot; the stem goes through a plug of plastic.
    let (r, deep, y) = (0.062, 0.028, 0.105);
    let mut case = turned(
        v(0.0, y, -deep),
        v(0.0, 0.0, 1.0),
        &[
            (r, 0.0),
            (r + 0.003, 0.0),
            (r + 0.003, 2.0 * deep),
            (r, 2.0 * deep),
            (r, 0.0),
        ],
        160,
    );
    case.add(drum(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.05, 0.012));
    case.add(rod(v(0.0, 0.01, 0.0), v(0.0, y - r, 0.0), 0.007));
    let panes = |z: f64| {
        let mut s = Surf::grid(96, 1, true, |u, w| {
            let (s, c) = (2.0 * PI * u).sin_cos();
            v(r * (1.0 - w) * c, r * (1.0 - w) * s, 0.0)
        });
        s.map(|p| p + v(0.0, y, z));
        s
    };
    let mut glass = panes(deep - 0.002);
    glass.add(panes(-deep + 0.002));
    let hinge = v(0.0, y + 0.012, 0.0);
    let top = y + r + 0.045;
    let plug = drum(v(0.0, y + r - 0.012, 0.0), v(0.0, 1.0, 0.0), 0.012, 0.03);
    let mut stem = Surf::block(
        v(-0.0015, hinge.y - 0.05, -0.004),
        v(0.0, y + r - 0.012, 0.004),
        3e-4,
    );
    stem.add(rod(v(0.0, y + r + 0.015, 0.0), v(0.0, top, 0.0), 0.003));
    stem.add(drum(v(0.0, top, 0.0), v(0.0, 1.0, 0.0), 0.022, 0.003));
    // Leaf of beaten gold, creased a little: the creases are noise.
    let (s, c0) = angle.sin_cos();
    let gold = Surf::grid(24, 90, false, |a, b| {
        let t = leaf.long * b;
        let z = leaf.wide * (a - 0.5);
        let crease = 1.6e-4 * noise(3, v(z * 500.0, t * 260.0, 0.0), 3) * (b * 8.0).min(1.0);
        hinge + v(s * t + c0 * crease + 2e-4, -c0 * t + s * crease, z)
    });
    // Zinc plate, rubbed bright, leaning on the top; the lamp looks at it.
    let zinc_middle = v(0.0, top + 0.033, 0.0);
    let mut zinc = Surf::block(
        v(-0.0008, -0.5 * side, -0.5 * side),
        v(0.0008, 0.5 * side, 0.5 * side),
        2e-4,
    );
    let (lean, turn) = (0.35f64, 0.75f64);
    let face = |p: V| {
        let q = v(
            p.x * lean.cos() - p.y * lean.sin(),
            p.x * lean.sin() + p.y * lean.cos(),
            p.z,
        );
        v(
            q.x * turn.cos() - q.z * turn.sin(),
            q.y,
            q.x * turn.sin() + q.z * turn.cos(),
        )
    };
    zinc.map(|p| zinc_middle + face(p));
    let mut clip = Surf::default();
    for z in [-0.012, 0.012] {
        let foot = zinc_middle + face(v(0.002, -0.031, z));
        clip.add(rod(
            foot - v(0.0, 0.003, 0.0),
            foot + v(0.0, 0.007, 0.0),
            0.002,
        ));
    }
    // Mercury lamp of quartz in a housing with an open front, 13 cm away.
    let lamp = v(-0.135, top + 0.05, 0.115);
    let aim = (zinc_middle - lamp).normalized();
    let mut housing = turned(
        lamp - aim * 0.05,
        aim,
        &[
            (0.0, 0.0),
            (0.027, 0.0),
            (0.03, 0.003),
            (0.03, 0.075),
            (0.028, 0.075),
            (0.028, 0.005),
            (0.0, 0.005),
        ],
        96,
    );
    housing.add(rod(
        v(lamp.x - 0.02, 0.012, lamp.z),
        v(lamp.x - 0.02, top + 0.03, lamp.z),
        0.006,
    ));
    housing.add(drum(
        v(lamp.x - 0.02, 0.0, lamp.z),
        v(0.0, 1.0, 0.0),
        0.042,
        0.012,
    ));
    let on = cx.time >= 1.0;
    // Visible lines of a low-pressure mercury lamp: about 3 % of the ultraviolet power (unverified).
    let burner = rod(lamp - aim * 0.035, lamp + aim * 0.012, 0.007);
    let burner_area = 2.0 * PI * 0.007 * 0.047;
    let ultraviolet = cx.get("lamp") * 4.0 * PI * 0.17 * 0.17;
    let visible = if on {
        0.03 * ultraviolet / (PI * burner_area)
    } else {
        0.0
    };
    let hg = [(404.7, 0.35), (435.8, 0.8), (546.1, 1.0), (578.0, 0.35)];
    let mut parts = laboratory(0.6, 60.0)?;
    parts.push(panel(v(0.5, 0.75, 0.8), v(0.0, 0.12, 0.0), 0.2, 700.0)?);
    parts.extend([
        case.with(metal("Al", 0.25)?)?,
        glass.with(thin_glass()?)?,
        plug.with(plastic([0.75, 0.6, 0.3], 531)?)?,
        stem.with(brass(0.15)?)?,
        gold.round(metal("Au", 0.12)?)?,
        zinc.with(metal("Ti", 0.3)?)?,
        clip.with(plastic([0.02; 3], 532)?)?,
        housing.with(plastic([0.05, 0.055, 0.06], 533)?)?,
        burner.with(matte([0.3; 3]).with_emission_spectrum(lines(visible, &hg)))?,
        cable(
            &[
                lamp - aim * 0.05,
                lamp - aim * 0.09 + v(0.0, -0.02, 0.0),
                v(-0.30, 0.05, -0.05),
                v(-0.36, 0.004, -0.12),
                v(-0.6, 0.004, -0.2),
            ],
            0.003,
        )
        .round(matte([0.02; 3]))?,
    ]);
    Ok(parts.into())
}

/// Polyvinyltoluene, the plastic of scintillators (Particle Data Group: Z/A 0.54141, I 64.7 eV, 1.032 g/cm³).
fn vinyltoluene() -> Medium {
    Medium {
        z: 0.541_41 * 1000.0,
        a_g_per_mol: 1000.0,
        i_mean: Energy::new(64.7 * ELEMENTARY_CHARGE),
        density: Density::new(1032.0),
    }
}

/// Energy and light that a proton of `mev` leaves per metre at each depth, on steps of `ds`: J/m and the same
/// weakened by Birks's rule `1/(1 + kB dE/dx)`, 0.126 mm/MeV.
///
/// Terms: PH-02-051, PH-02-052
fn slowing(mev: f64, medium: &Medium, ds: f64) -> Vec<(f64, f64)> {
    let mass = Mass::new(1.672_621_9e-27);
    // Below 0.5 MeV, 8 µm before the end, the formula fails: the rest is left in one step.
    let (mut e, end) = (mev * MEV_IN_J, 0.5 * MEV_IN_J);
    let mut out = Vec::new();
    while e > 0.0 && out.len() < 100_000 {
        let loss = if e > end {
            // Middle of the step.
            let at = |e: f64| {
                bethe_bloch(Energy::new(e.max(end)), mass, 1.0, medium) * medium.density.value()
            };
            at(e - 0.5 * ds * at(e)).min(e / ds)
        } else {
            e / ds
        };
        let kb = 0.126e-3 / MEV_IN_J;
        out.push((loss, loss / (1.0 + kb * loss)));
        e -= loss * ds;
    }
    out
}

fn proton_beam(cx: &Cx) -> Result<Parts, String> {
    let medium = vinyltoluene();
    let ds = 1e-4;
    let one = slowing(cx.get("energy"), &medium, ds);
    let reach = one.len() as f64 * ds;
    // Ranges scatter by 1.2 % of their length (Bortfeld 1997 for water, unverified), energies of the beam by
    // `spread`; the range goes as the energy to the power 1.77.
    let blur = reach * (0.012f64.powi(2) + (1.77e-2 * cx.get("spread")).powi(2)).sqrt();
    let long = 0.16;
    let n = 500usize;
    let profile: Vec<f64> = (0..n)
        .map(|i| {
            let x = (i as f64 + 0.5) * long / n as f64;
            let (mut sum, mut norm) = (0.0, 0.0);
            for j in -20i32..=20 {
                let g = f64::from(j) * 0.15;
                let w = (-0.5 * g * g).exp();
                norm += w;
                let at = (x - g * blur) / ds;
                if at >= 0.0 {
                    sum += w * one.get(at as usize).map_or(0.0, |p| p.1);
                }
            }
            sum / norm
        })
        .collect();
    // Beam: `n` protons a second, Gaussian spot that spreads to 2.2 % of the range at its end (unverified).
    let protons = cx.get("current") * 1e-9 / ELEMENTARY_CHARGE;
    let spot = 1e-3 * cx.get("spot");
    let wide = |x: f64| spot.hypot(0.022 * reach * (x / reach).min(1.2).powf(1.5));
    // 10 000 photons per MeV around 425 nm (maker's sheet of BC-408, unverified): 2.9 % of the energy.
    let share = 10_000.0 * 2.92 * ELEMENTARY_CHARGE / MEV_IN_J;
    let hy = 0.022;
    let y = 0.115;
    let peak = profile.iter().copied().fold(0.0, f64::max) * protons * share / (4.0 * PI);
    let field = tabulate(v(0.0, 0.0, 0.0), v(1.0, 0.25, 0.25), 321, |p| {
        let x = p.x * long;
        let i = ((x / long * n as f64) as usize).min(n - 1);
        let (dy, dz) = ((p.y - 0.125) * long, (p.z - 0.125) * long);
        let s = wide(x);
        profile[i] * protons * share / (4.0 * PI) / peak
            * (-0.5 * (dy * dy + dz * dz) / (s * s)).exp()
            / (2.0 * PI * s * s)
    })?;
    let field = Arc::new(field);
    // Emission band of the dye: rises steeply at 400 nm and has a tail towards green.
    let band = |nm: f64| {
        let d = nm - 425.0;
        (-0.5 * (d / if d < 0.0 { 11.0 } else { 26.0 }).powi(2)).exp()
    };
    let map = ToLocal {
        linear: echo_core::math::Mat3::from_rows([
            [1.0 / long, 0.0, 0.0],
            [0.0, 1.0 / long, 0.0],
            [0.0, 0.0, 1.0 / long],
        ]),
        translation: v(0.0, 0.125 - y / long, 0.125),
    };
    let glow = cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
        .with_emission(VolumeEmission::Field(field, scaled(peak, band)))
        .placed(&map);
    // Block of the clear plastic, index 1.58 (maker's sheet, unverified), polished.
    let block = Surf::block(v(0.0, y - hy, -hy), v(long, y + hy, hy), 6e-4);
    let mut feet = Surf::default();
    for x in [0.02, long - 0.02] {
        feet.add(Surf::block(
            v(x - 0.008, 0.0, -0.03),
            v(x + 0.008, y - hy - 1e-4, 0.03),
            0.001,
        ));
    }
    // Beam pipe of steel with a flange and a thin window of titanium.
    let axis = v(1.0, 0.0, 0.0);
    let mut pipe = turned(
        v(-0.5, y, 0.0),
        axis,
        &[
            (0.0, 0.0),
            (0.020, 0.0),
            (0.020, 0.43),
            (0.036, 0.43),
            (0.0365, 0.4305),
            (0.0365, 0.4415),
            (0.036, 0.442),
            (0.0355, 0.442),
            (0.0355, 0.443),
            (0.036, 0.443),
            (0.0365, 0.4435),
            (0.0365, 0.4545),
            (0.036, 0.455),
            (0.016, 0.455),
        ],
        128,
    );
    for i in 0..6 {
        let (s, c) = (PI / 3.0 * f64::from(i) + 0.3).sin_cos();
        pipe.add(turned(
            v(-0.045, y + 0.029 * s, 0.029 * c),
            axis,
            &[
                (0.0045, -0.001),
                (0.0045, 0.0035),
                (0.004, 0.004),
                (0.0, 0.004),
            ],
            6,
        ));
    }
    let window = turned(
        v(-0.0455, y, 0.0),
        axis,
        &[(0.016, 0.0), (0.008, 0.0002), (0.0, 0.0003)],
        64,
    );
    let support = Surf::block(v(-0.25, 0.0, -0.03), v(-0.22, y - 0.018, 0.03), 0.002);
    let mut parts = laboratory(0.45, cx.get("room"))?;
    parts.extend([
        block.with(Material::surface(
            echo_light::integrator::SpectralSurface::Dielectric {
                glass: Glass::from_function("polyvinyltoluene", [0.3, 0.9], |_| 1.58),
                alpha: 0.0,
                exterior: None,
                scattering: echo_light::integrator::Scattering::Single,
            },
        ))?,
        feet.with(plastic([0.03; 3], 541)?)?,
        pipe.with(metal("Fe", 0.12)?)?,
        window.round(metal("Ti", 0.08)?)?,
        support.with(metal("Al", 0.2)?)?,
    ]);
    Ok(Parts {
        primitives: parts,
        volumes: vec![glow],
        ..Parts::default()
    })
}

/// Liquid propane of a bubble chamber at 58 °C: 0.44 g/cm³ (unverified), 26 electrons in 44.1 g, mean excitation
/// energy 52 eV (liquid propane, NIST; unverified).
fn propane() -> Medium {
    Medium {
        z: 26.0,
        a_g_per_mol: 44.097,
        i_mean: Energy::new(52.0 * ELEMENTARY_CHARGE),
        density: Density::new(440.0),
    }
}

/// Radius (m) of the track of an electron of the kinetic energy `mev` in the field `tesla`: `p / e B`.
///
/// Terms: PH-02-009
fn bend(mev: f64, tesla: f64) -> f64 {
    let rest = electron_rest_energy() / MEV_IN_J;
    let p = (mev * (mev + 2.0 * rest)).sqrt();
    // p c in MeV over 299.79 MeV per tesla and metre.
    p / (299.792 * tesla)
}

/// Places along the track of an electron or a positron until it stops: position and energy (MeV) every `ds`. The
/// field points along `z`; `sign` is +1 for a positron. Nuclei turn it a little again and again (Highland's
/// formula, radiation length of propane 45.4 g/cm² by the Particle Data Group, unverified).
fn track(from: V, along: V, mev: f64, sign: f64, tesla: f64, rng: &Rng, key: u32) -> Vec<(V, f64)> {
    let medium = propane();
    let ds = 2e-4;
    let rest = electron_rest_energy() / MEV_IN_J;
    let (mut p, mut d, mut e) = (from, along, mev);
    let mut out = vec![(p, e)];
    for i in 0..20_000u32 {
        let floor = e.max(0.01) * MEV_IN_J;
        let loss = bethe_bloch(Energy::new(floor), ELECTRON_MASS, 1.0, &medium)
            * medium.density.value()
            / MEV_IN_J;
        // Bremsstrahlung on the average.
        e -= (loss + e / (454.0 / medium.density.value())) * ds;
        if e <= 0.0 {
            break;
        }
        let turn = sign * ds / bend(e, tesla).max(ds);
        let (s, c) = turn.sin_cos();
        d = v(d.x * c + d.y * s, d.y * c - d.x * s, d.z);
        let pv = e * (e + 2.0 * rest) / (e + rest);
        let x = ds * medium.density.value() / 454.0;
        let theta = 13.6 / pv * x.sqrt() * (1.0 + 0.038 * x.ln()).max(0.4);
        let u = |k| rng.uniform_f64(key, i, k);
        let (r, a) = ((-2.0 * (1.0 - u(0)).ln()).sqrt(), 2.0 * PI * u(1));
        let side = perpendicular(d);
        d = (d + (side * a.cos() + d.cross(side) * a.sin()) * (theta * r)).normalized();
        p = p + d * ds;
        out.push((p, e));
    }
    out
}

/// Angle of a scattered photon of `mev`, drawn from the formula of Klein and Nishina.
fn scattered(mev: f64, u: f64) -> f64 {
    let n = 400;
    let f = |i: u32| {
        let a = PI * (f64::from(i) + 0.5) / f64::from(n);
        klein_nishina_differential(Energy::new(mev * MEV_IN_J), a) * a.sin()
    };
    let mut left = u * (0..n).map(f).sum::<f64>();
    for i in 0..n {
        left -= f(i);
        if left <= 0.0 {
            return PI * (f64::from(i) + 0.5) / f64::from(n);
        }
    }
    PI
}

fn pair_tracks(cx: &Cx) -> Result<Parts, String> {
    let tesla = cx.get("field");
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x2010);
    let (r, deep, y) = (0.095, 0.035, 0.17);
    let mut spots: Vec<(V, f64)> = Vec::new();
    let mut key = 0u32;
    // Bubbles grow where energy is left: `density` a centimetre for the least loss, more for slow particles.
    let least = 1.9;
    let bubbles = |path: &[(V, f64)], key: u32, spots: &mut Vec<(V, f64)>| {
        for (i, w) in path.windows(2).enumerate() {
            let lost = (w[0].1 - w[1].1).max(0.0);
            let step = (w[1].0 - w[0].0).norm();
            let mean = cx.get("density")
                * 100.0
                * step
                * (lost / (step * 100.0) / 0.44 / least).clamp(1.0, 6.0);
            let u = |k| rng.uniform_f64(1000 + key, i as u32, k);
            let count = mean.floor() as u32 + u32::from(u(0) < mean.fract());
            for j in 0..count {
                let t = u(1 + 3 * j);
                spots.push((w[0].0 + (w[1].0 - w[0].0) * t, 0.8 + 0.4 * u(2 + 3 * j)));
            }
        }
    };
    let mean_free: f64 = 1.0 / (0.0957 * 0.1 * 440.0);
    // A gamma ray from below makes a pair; it leaves no track itself. The share of the energy is even between the two.
    let total = cx.get("gamma") - 2.0 * electron_rest_energy() / MEV_IN_J;
    let start = v(-0.004, -0.074, 0.004);
    let share = cx.get("share");
    let up = v(0.0, 1.0, 0.0);
    let mut end = start;
    for (sign, part) in [(1.0, share), (-1.0, 1.0 - share)] {
        key += 1;
        let path = track(start, up, total * part, sign, tesla, &rng, key);
        bubbles(&path, key, &mut spots);
        if sign > 0.0 {
            end = path[path.len() - 1].0;
        }
    }
    // The positron meets an electron at rest: two photons of 511 keV fly apart, and each strikes out an electron
    // after a way that is drawn by chance (attenuation of propane at 511 keV 0.0957 cm²/g, unverified).
    let a = 2.0 * PI * rng.uniform_f64(7, 0, 0);
    let fly = v(a.cos(), a.sin(), 0.12);
    for s in [1.0, -1.0] {
        key += 1;
        let u = |k| rng.uniform_f64(8 + key, 0, k);
        // The photon must meet an electron inside the chamber to be seen: the way is drawn from the part of the
        // chances that lies within 9 cm.
        let inside = 1.0 - (-0.09 / mean_free).exp();
        let way = -mean_free * (1.0 - inside * u(0)).ln();
        let at = end + fly.normalized() * (s * way);
        let theta = scattered(0.511, u(1));
        let e = recoil_energy(Energy::new(0.511 * MEV_IN_J), theta).value() / MEV_IN_J;
        // The electron flies forward of the photon: cot φ = (1 + E/mc²) tan(θ/2).
        let phi = (1.0 / (2.0 * (0.5 * theta).tan())).atan();
        let out = fly.normalized() * (s * phi.cos()) + perpendicular(fly) * phi.sin();
        let path = track(at, out, e, -1.0, tesla, &rng, key);
        bubbles(&path, key, &mut spots);
    }
    // Fast particles of the beam cross without turning much.
    for i in 0..cx.count("beam") as u32 {
        key += 1;
        let u = |k| rng.uniform_f64(20 + i, 1, k);
        let from = v(0.16 * (u(0) - 0.5), -r, 1.4 * deep * (u(1) - 0.5));
        let lean = v(0.03 * (u(2) - 0.5), 1.0, 0.02 * (u(3) - 0.5)).normalized();
        let path: Vec<(V, f64)> = (0..1200)
            .map(|k| {
                let t = 2e-4 * f64::from(k);
                // 3 GeV: the least loss, 0.84 MeV per centimetre of propane.
                let sag = t * t / (2.0 * bend(3000.0, tesla));
                (from + lean * t + v(sag, 0.0, 0.0), 3000.0 - 84.0 * t)
            })
            .collect();
        bubbles(&path, key, &mut spots);
    }
    spots.retain(|s| s.0.x.hypot(s.0.y) < r - 0.002 && s.0.z.abs() < deep - 0.002);
    let middle = v(0.0, y, 0.0);
    // Bubble in the liquid: seen from the liquid its index is 1/1.24 (unverified). The window and the liquid in
    // front of it are left out, so the chamber looks as deep as it is.
    let bubble = Material::surface(echo_light::integrator::SpectralSurface::Dielectric {
        glass: Glass::from_function("bubble", [0.3, 0.9], |_| 1.0 / 1.24),
        alpha: 0.0,
        exterior: None,
        scattering: echo_light::integrator::Scattering::Single,
    });
    let ball = shared(
        Surf::grid(16, 10, true, |u, w| {
            let (s, c) = (2.0 * PI * u).sin_cos();
            let (a, b) = (PI * (w - 0.5)).sin_cos();
            v(b * c, a, -b * s)
        }),
        true,
    )?;
    let size = 0.5e-3 * cx.get("bubble");
    let copies = spots
        .iter()
        .map(|(p, k)| HerdCopy {
            mesh: 0,
            rotation: echo_core::math::Mat3::identity(),
            scale: size * k,
            position: *p + middle,
        })
        .collect();
    let axis = v(0.0, 0.0, 1.0);
    let back = v(0.0, y, -deep - 0.03);
    let mut body = turned(
        back,
        axis,
        &[
            // The rim of the window hides the lamp, which lies in a wider ring at the back.
            (0.126, 0.03),
            (0.126, 0.024 + 2.0 * deep),
            (r, 0.026 + 2.0 * deep),
            (r, 0.032 + 2.0 * deep),
            (r + 0.002, 0.034 + 2.0 * deep),
            (0.144, 0.034 + 2.0 * deep),
            (0.146, 0.032 + 2.0 * deep),
            (0.146, 0.0),
            (0.0, 0.0),
        ],
        200,
    );
    for i in 0..16 {
        let (s, c) = (PI / 8.0 * (f64::from(i) + 0.5)).sin_cos();
        body.add(turned(
            v(0.124 * c, y + 0.124 * s, deep + 0.004),
            axis,
            &[
                (0.0085, 0.0),
                (0.0085, 0.008),
                (0.0075, 0.009),
                (0.0, 0.009),
            ],
            6,
        ));
    }
    body.add(Surf::block(
        v(-0.10, 0.0, -deep - 0.03),
        v(0.10, y - 0.135, deep),
        0.004,
    ));
    let black = turned(back, axis, &[(0.126, 0.0302), (0.0, 0.0302)], 96);
    // Ring of the flash lamp: light from behind and aside on a black ground.
    let flash = Surf::grid(160, 1, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let q = 0.124 - 0.013 * w;
        v(q * c, y + q * s, -deep + 0.0012)
    });
    let mut parts = laboratory(0.5, 30.0)?;
    parts.extend([
        herd(vec![ball], copies, bubble),
        body.with(metal("Fe", 0.22)?)?,
        black.with(matte([0.006; 3]))?,
        flash.with(matte([0.3; 3]).with_emission_spectrum(super::kit::white(cx.get("flash"))))?,
    ]);
    Ok(parts.into())
}

/// Alpha energy (MeV) that a nucleus of thoron and the polonium that follows it at once (0.145 s) give off:
/// 6.288 and 6.778 MeV.
const THORON: f64 = 6.288 + 6.778;

/// Power (W) of the light of the screen, for the decays `rate` (1/s): half of the alpha particles hit the wall, and
/// a quarter of their energy becomes light (zinc sulphide with silver, unverified).
fn screen_power(rate: f64) -> f64 {
    0.5 * 0.25 * rate * THORON * MEV_IN_J
}

fn emanation(cx: &Cx) -> Result<Parts, String> {
    let half = cx.get("half_life");
    let lambda = decay_constant(Time::new(half));
    let r = 0.036;
    let mut parts = laboratory(0.4, cx.get("room"))?;
    let area = 4.0 * PI * r * r;
    // Two bulbs of glass with zinc sulphide inside, joined by a tube with a tap: the gas in the right one was let in
    // one half-life before the left one.
    for (x, before) in [(-0.055, 0.0), (0.055, cx.get("ahead"))] {
        let rate = remaining_analytic(
            cx.get("activity") * 1e6,
            lambda,
            Time::new(cx.time + before),
        );
        let light = screen_power(rate) / area / (2.0 * PI);
        // Silver-activated zinc sulphide: a broad band at 450 nm.
        let spectrum = scaled(light, |nm| (-0.5 * ((nm - 450.0) / 26.0).powi(2)).exp());
        let middle = v(x, 0.075, 0.0);
        let bulb = |q: f64| {
            let mut p: Vec<(f64, f64)> = (0..=60)
                .map(|i| {
                    let a = -0.5 * PI + (PI - 0.17) * f64::from(i) / 60.0;
                    ((q * a.cos()).max(0.0), q * a.sin())
                })
                .collect();
            p.extend([(0.0062, q + 0.004), (0.006, q + 0.03)]);
            p
        };
        parts.push(turned(middle, v(0.0, 1.0, 0.0), &bulb(r), 96).round(thin_glass()?)?);
        // The powder sticks in an uneven layer: noise.
        let seed = cx.count("seed") as u64;
        let powder = turned(middle, v(0.0, 1.0, 0.0), &bulb(r - 0.0012)[..52], 200);
        let basis = Box::new([spectrum, flat(0.0), flat(0.0)]);
        parts.push(super::kit::pictured(
            powder,
            |i, _| [(i % 200) as f64 / 200.0, (i / 200) as f64 / 51.0],
            (512, 256),
            super::kit::Ink::Glow(basis, [0.78, 0.79, 0.74]),
            move |u, w| {
                let (s, c) = (2.0 * PI * u).sin_cos();
                let q = v(c * (PI * w).sin(), (PI * w).cos(), s * (PI * w).sin()) * 5.0;
                [
                    1.0 + 0.35 * noise(seed + 40, q + v(x * 100.0, 0.0, 0.0), 5),
                    0.0,
                    0.0,
                ]
            },
        )?);
        // Glass tap, and the ring that carries the bulb.
        let mut tap = rod(
            middle + v(-0.014, r + 0.016, 0.0),
            middle + v(0.014, r + 0.016, 0.0),
            0.0055,
        );
        tap.add(Surf::block(
            middle + v(0.014, r + 0.006, -0.002),
            middle + v(0.018, r + 0.026, 0.002),
            5e-4,
        ));
        parts.push(tap.with(thin_glass()?)?);
        let ring: Vec<V> = (0..=64)
            .map(|i| {
                let (s, c) = (2.0 * PI * f64::from(i) / 64.0).sin_cos();
                v(x + 0.028 * c, 0.049, 0.028 * s)
            })
            .collect();
        let mut stand = Surf::tube(&ring, 16, |_| 0.002);
        for k in 0..3 {
            let (s, c) = (2.0 * PI * (f64::from(k) + 0.25) / 3.0).sin_cos();
            stand.add(rod(
                v(x + 0.028 * c, 0.049, 0.028 * s),
                v(x + 0.036 * c, 0.0, 0.036 * s),
                0.0018,
            ));
        }
        parts.push(stand.with(metal("Fe", 0.25)?)?);
    }
    let hose = cable(
        &[
            v(-0.055, 0.141, 0.0),
            v(-0.05, 0.165, 0.0),
            v(0.0, 0.178, -0.01),
            v(0.05, 0.165, 0.0),
            v(0.055, 0.141, 0.0),
        ],
        0.0045,
    );
    parts.push(hose.round(plastic([0.35, 0.10, 0.05], 551)?)?);
    Ok(parts.into())
}

pub(crate) const ELECTROSCOPE: Phenomenon = Phenomenon {
    id: "electroscope",
    label: "箔検電器と紫外線",
    group: Group::Electric,
    terms: &["PH-02-048", "PH-07-011"],
    about: "負に帯電した箔検電器の金箔は、軸と同じ電気の電場で押されて開く。1 秒で水銀灯をつけると、紫外線の光子が亜鉛板から電子をたたき出し、電気が減って箔が閉じる。開く角は、軸と箔の電気容量の変わり方と箔の重さのつり合いから計算する（まわりの箱と、箔と軸の間の幅の影響は省く）。光子のエネルギーが仕事関数に届かない波長（290 nm より長い）では、どれだけ照らしても閉じない。光子 1 個あたりに逃げる電子の割合は、空気中の磨いた亜鉛の代表的な値として決めた（照合していない）。亜鉛と真鍮の色は、表のあるチタンと金で代える。箔のしわは乱数",
    inputs: &[
        input("voltage", "初めの電圧", "V", 1500.0, 0.0, 3000.0),
        input("wavelength", "光の波長", "nm", 253.7, 150.0, 700.0),
        input("lamp", "亜鉛板に届く光", "W/m²", 10.0, 0.0, 200.0),
        input(
            "yield",
            "光子 1 個が出す電子（10 のべき）",
            "1",
            -7.0,
            -10.0,
            -2.0,
        ),
        input("work", "仕事関数", "eV", 4.3, 1.5, 7.0),
        input("leaf", "金箔の厚さ", "nm", 100.0, 50.0, 2000.0),
    ],
    duration: Some(6.0),
    view: View::new([0.17, 0.21, 0.56], [-0.03, 0.135, 0.02], 32.0, Light::Void),
    build: electroscope,
};

pub(crate) const PROTON_BEAM: Phenomenon = Phenomenon {
    id: "proton_beam",
    label: "樹脂の中で止まる陽子線",
    group: Group::Electric,
    terms: &["PH-02-051", "PH-02-052"],
    about: "加速器の窓から出た陽子線が、光る樹脂（シンチレータ）の中を進んで止まる。陽子は遅くなるほど多くのエネルギーを置いていくので、通り道は止まる直前がいちばん明るい（ブラッグピーク）。1 mm ごとのエネルギーはベーテの式、光への変わり方は強い所で頭打ちになるバークスの式から計算する。飛ぶ距離のばらつき 1.2 %、横への広がり、発光の色と効率は代表値（照合していない）。空気中の広がりと樹脂が自分の光を吸うことは入れていない",
    inputs: &[
        input("energy", "陽子のエネルギー", "MeV", 120.0, 20.0, 145.0),
        input("spread", "エネルギーの幅", "%", 0.5, 0.0, 5.0),
        input("current", "電流", "nA", 1.0, 0.001, 100.0),
        input("spot", "ビームの太さ（標準偏差）", "mm", 1.5, 0.5, 6.0),
        input("room", "部屋の明るさ", "cd/m²", 6.0, 0.0, 200.0),
    ],
    duration: None,
    view: View::new([0.09, 0.19, 0.36], [0.045, 0.108, 0.0], 34.0, Light::Void),
    build: proton_beam,
};

pub(crate) const PAIR_TRACKS: Phenomenon = Phenomenon {
    id: "pair_tracks",
    label: "泡箱に写った陽電子の対消滅",
    group: Group::Electric,
    terms: &["PH-02-009", "PH-02-010"],
    about: "磁場の中の液体プロパンの泡箱。下から来た見えないガンマ線が電子と陽電子の対になり、同じ重さで電気だけ逆の二つは、逆の向きに曲がって渦を巻く。止まった陽電子は電子と出会って消え、511 keV の光子 2 個が正反対へ飛ぶ。光子は見えないが、それぞれがはじいた電子が短い泡の跡を残す。曲がりは運動量と磁場から、縮み方はエネルギーの損失（ベーテの式）から、はじいた電子はクライン・仁科の式から計算する。光子が箱の中で当たる場合だけを描く。泡の数と大きさ、プロパンの物性は代表値（照合していない）。散らばり方と泡の並びは乱数。まっすぐな筋は加速器から来た粒子。窓ガラスと液の屈折は省く",
    inputs: &[
        input("gamma", "ガンマ線のエネルギー", "MeV", 46.0, 3.0, 200.0),
        input("share", "陽電子の取り分", "1", 0.45, 0.05, 0.95),
        input("field", "磁場", "T", 1.5, 0.2, 5.0),
        input("density", "泡の数", "1/cm", 14.0, 2.0, 40.0),
        input("bubble", "泡の直径", "mm", 0.45, 0.05, 1.0),
        input("beam", "まっすぐな粒子の数", "1", 3.0, 0.0, 20.0),
        input("flash", "照明の輝度", "cd/m²", 30000.0, 100.0, 1.0e6),
        SEED,
    ],
    duration: None,
    view: View::new([0.03, 0.19, 0.56], [0.0, 0.165, 0.0], 27.0, Light::Void),
    build: pair_tracks,
};

pub(crate) const EMANATION: Phenomenon = Phenomenon {
    id: "thoron_bulbs",
    label: "消えていくトロンの光",
    group: Group::Electric,
    terms: &["PH-02-047"],
    about: "硫化亜鉛を内側に塗ったガラス球に放射性の気体トロン（ラドン 220）を入れると、アルファ線の当たった粉が青く光る。気体は 55.6 秒ごとに半分になるので、光も 55.6 秒ごとに半分になる。右の球は左より 1 半減期だけ前に気体を入れたので、いつも半分の明るさ。光の量は壊れる数とアルファ線のエネルギーから計算する。粉が光に変える割合 25 % と発光の色は代表値（照合していない）で、気体の強さは決めた値。目では暗がりに慣れてやっと見える明るさで、写真は長い露光。粉のむらは乱数",
    inputs: &[
        input("half_life", "半減期", "s", 55.6, 1.0, 1000.0),
        input("activity", "初めの放射能", "MBq", 5.0, 0.01, 1000.0),
        input("ahead", "右の球が先に始まった時間", "s", 55.6, 0.0, 1000.0),
        input("room", "部屋の明るさ", "cd/m²", 4e-4, 0.0, 10.0),
        SEED,
    ],
    duration: Some(222.4),
    view: View::new([0.03, 0.17, 0.40], [0.0, 0.085, 0.0], 30.0, Light::Void),
    build: emanation,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// A square plate of the side `a` has the capacitance 0.3667 · 4πε₀ a (Maxwell's problem; Read 1997).
    #[test]
    fn strips_have_the_capacitance_of_a_plate() {
        let k = 8.987_55e9;
        // Folded shut, leaf and stem together are nearly one strip twice as long as the leaf.
        let leaf = Leaf {
            long: 0.045,
            wide: 0.007,
            pieces: 16,
        };
        let c = leaf.capacitance(0.0, k);
        // A thin strip `l × w` is like a spheroid with the half axes l/2 and w/4: C = 4πε₀ e/artanh(e/a).
        let (a, b) = (0.045, 0.007 / 4.0);
        let e = f64::sqrt(a * a - b * b);
        let long = e / (e / a).atanh() / k;
        assert!((c / long - 1.0).abs() < 0.12, "{c:e} {long:e}");
        // Opening always raises it: that is what drives the leaf.
        let row: Vec<f64> = (1..15)
            .map(|i| leaf.capacitance(0.1 * f64::from(i), k))
            .collect();
        assert!(row.windows(2).all(|w| w[1] > w[0]));
        // The end state has the leaf where the balance says, and the table rises.
        let t = leaf.voltages(1.93e-3, 9.81, k);
        assert!(t.windows(2).all(|w| w[1].1 > w[0].1), "{t:?}");
        assert_eq!(angle_at(&t, 0.0), 0.0);
    }

    /// Ultraviolet light of 254 nm (4.89 eV) frees electrons from zinc, that of 365 nm (3.40 eV) none.
    #[test]
    fn only_quanta_that_are_large_enough_count() {
        let work = 4.3 * ELEMENTARY_CHARGE;
        let n = set_free(253.7, work, 1.0, 1.0);
        assert!((n / (253.7e-9 / 1.986_446e-25) - 1.0).abs() < 1e-4);
        assert_eq!(set_free(365.0, work, 1e6, 1.0), 0.0);
    }

    /// Range of protons of 100 MeV in water: 7.718 g/cm² (NIST PSTAR; unverified). All energy is left in the
    /// plastic, and the end is the brightest.
    #[test]
    fn protons_stop_at_their_range() {
        let ds = 1e-4;
        let reach = slowing(100.0, &Medium::water(), ds).len() as f64 * ds * 100.0;
        assert!((reach / 7.718 - 1.0).abs() < 0.015, "{reach}");
        let p = slowing(100.0, &vinyltoluene(), ds);
        let all: f64 = p.iter().map(|x| x.0 * ds).sum::<f64>() / MEV_IN_J;
        assert!((all - 100.0).abs() < 1e-6, "{all}");
        let light = |i: usize| p[i].1;
        assert!(light(p.len() - 3) > 2.5 * light(0));
    }

    /// Anderson's positron of 1932 had 63 MeV and bent with 15 000 gauss to a radius near 14 cm; a positron and an
    /// electron of the same energy turn to opposite sides by the same amount.
    #[test]
    fn antiparticles_turn_the_other_way() {
        assert!(
            (bend(62.5, 1.5) - 0.140).abs() < 0.001,
            "{}",
            bend(62.5, 1.5)
        );
        let rng = Rng::new(1, 2);
        let run = |s: f64| track(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 10.0, s, 1.5, &rng, 1);
        let (a, b) = (run(1.0), run(-1.0));
        assert!(a[80].0.x * b[80].0.x < 0.0);
        // 10 MeV lose about 2.1 MeV cm²/g in propane by collisions: the way is 4 to 6 g/cm² with radiation.
        let way = a.len() as f64 * 2e-4 * 44.0;
        assert!((3.8..5.2).contains(&way), "{way}");
    }

    /// The annihilation photon gives an electron at most 2/3 · 511 keV = 341 keV.
    #[test]
    fn struck_electrons_stay_below_the_edge() {
        let most = recoil_energy(Energy::new(0.511 * MEV_IN_J), PI).value() / MEV_IN_J;
        assert!((most - 0.3407).abs() < 1e-3);
        let mean = (0..100)
            .map(|i| scattered(0.511, (f64::from(i) + 0.5) / 100.0).cos())
            .sum::<f64>()
            / 100.0;
        // Forward on the average.
        assert!(mean > 0.1 && mean < 0.6, "{mean}");
    }

    /// Four half-lives leave a sixteenth, and a megabecquerel of alpha light is a quarter of a microwatt at most.
    #[test]
    fn the_glow_halves() {
        let l = decay_constant(Time::new(55.6));
        let left = remaining_analytic(1.0, l, Time::new(222.4));
        assert!((left - 0.0625).abs() < 1e-9);
        assert!((screen_power(1e6) / 2.617e-7 - 1.0).abs() < 0.01);
    }
}
