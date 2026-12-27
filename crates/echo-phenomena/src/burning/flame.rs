//! Parts that the entries share: a laminar flame of a small jet of fuel, a flame of rising gas, soot and
//! radicals as light, and smoke in the air of a room.
//!
//! The optics and the burning of soot are those of the candle in `fire.rs`; what is private there is
//! repeated here.
//!
//! Terms: PH-12-004, PH-12-008, PH-12-010

use std::f64::consts::PI;
use std::sync::Arc;

use echo_atmos::air::{Obstacle, Source};
use echo_chem::combustion::diffusion::{buoyant, hankel};
use echo_core::spectral::{Spectrum, cie1931_2deg};
use echo_core::units::{Length, Quantity};
use echo_light::integrator::extended::{Volume, VolumeEmission};
use echo_light::integrator::{Material, Primitive};
use echo_light::volume::heterogeneous::Lattice;
use echo_optmat::emission::planck::spectral_radiance;
use rayon::prelude::*;

use crate::air::Setup;
use crate::fields::{cloud, tabulate};
use crate::fire::sooty;
use crate::shapes::{Surf, V, v};
use crate::{Cx, Parts, flat, phases, rgb};

pub(super) fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Heat of a cubic metre of methane at room temperature, J/m³ (lower heating value 35.8 MJ/m³).
pub(super) const GAS_HEAT: f64 = 35.8e6;
/// Mixture fraction of the sheet when methane burns in air.
#[cfg(test)]
const PURE: f64 = 0.055;

/// Light of the radicals whose integral over the wavelength is `total`, W m⁻³ sr⁻¹: CH* with
/// heads at 431 and 390 nm and `swan` parts of C2* with heads at 474, 516 and 563 nm, as in the candle, where
/// `swan` is 0.6. The lines of a sequence run some 20 to 30 nm from its head to the violet (widths unverified),
/// so the bands stand short of the heads. Under them is the broad glow of CO2*, about twice as
/// strong as the bands together (order of magnitude, unverified).
pub(super) fn blue(total: f64, swan: f64) -> Spectrum {
    let radicals = [
        (429.0, 7.0, 1.0),
        (388.5, 4.0, 0.15),
        (467.0, 9.0, 0.25 * swan),
        (510.0, 9.0, 0.8 * swan),
        (555.0, 11.0, 0.35 * swan),
        (430.0, 70.0, 2.3 + 2.8 * swan),
    ];
    let sum: f64 = radicals.iter().map(|b| b.2).sum();
    rgb::sampled(|l| {
        let nm = l.value() * 1e9;
        radicals
            .iter()
            .map(|&(c, s, w)| {
                let g = (-0.5 * ((nm - c) / s).powi(2)).exp() / (s * 1e-9 * (2.0 * PI).sqrt());
                total * w / sum * g
            })
            .sum()
    })
}

/// Region that gives off `field · light`.
pub(super) fn shining(field: Lattice, light: Spectrum) -> Result<Volume, String> {
    let field = Arc::new(field);
    Ok(
        cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
            .with_emission(VolumeEmission::Field(field, light)),
    )
}

/// Share of the chemical heat that leaves as the light of radicals (order of magnitude of
/// chemiluminescence measurements, unverified).
pub(super) const GLIMMER: f64 = 2.0e-5;

/// Temperature of the mixture `z`: the straight lines of the infinitely fast flame
/// (`combustion::diffusion::mixture::composition`) for a sheet at any `zs`.
pub(super) fn heat(z: f64, zs: f64, fuel: f64, peak: f64) -> f64 {
    if z <= zs {
        300.0 + (peak - 300.0) * z.max(0.0) / zs
    } else {
        peak + (fuel - peak) * (z.min(1.0) - zs) / (1.0 - zs)
    }
}

/// Density of soot (kg/m³) and diameter of its grains (m); typical, unverified.
pub(super) const SOOT_DENSITY: f64 = 1800.0;
pub(super) const GRAIN: f64 = 30e-9;

/// Mass (kg m⁻² s⁻¹) that oxygen burns off soot: Nagle & Strickland-Constable (1962), coefficients as
/// commonly quoted, not checked against the paper. The same as in `fire.rs`.
pub(super) fn soot_burning(kelvin: f64, oxygen: f64) -> f64 {
    if oxygen <= 0.0 {
        return 0.0;
    }
    let rate = |a: f64, e: f64| a * (-e / (1.987 * kelvin)).exp();
    let (ka, kb) = (rate(20.0, 30_000.0), rate(4.46e-3, 15_200.0));
    let (kt, kz) = (rate(1.51e5, 97_000.0), rate(21.3, -4_100.0));
    let quick = 1.0 / (1.0 + kt / (kb * oxygen));
    let moles = ka * oxygen / (1.0 + kz * oxygen) * quick + kb * oxygen * (1.0 - quick);
    120.0 * moles
}

/// Small round jet of fuel that burns in still air.
#[derive(Debug, Clone, Copy)]
pub(super) struct Jet {
    /// Radius of the port, m.
    pub(super) radius: f64,
    /// Speed of the gas there, m/s.
    pub(super) speed: f64,
    /// Mixture fraction of the sheet, 0.055 for pure methane and more when air is mixed in before.
    pub(super) sheet: f64,
    /// Temperature of the fuel and of the sheet, K.
    pub(super) kelvin: (f64, f64),
    /// Largest volume share of soot.
    pub(super) soot: f64,
}

#[cfg(test)]
impl Jet {
    /// Jet of pure fuel gas with the power `watts`. The model needs `radius · speed ≥ 10 D`, which limits
    /// the radius of weak jets; the height does not depend on the radius.
    fn of_power(watts: f64, radius: f64, soot: f64) -> Self {
        let flow = watts / GAS_HEAT;
        let radius = radius.min(0.95 * flow / (PI * 1e-3));
        Self {
            radius,
            speed: flow / (PI * radius * radius),
            sheet: PURE,
            kelvin: (800.0, 1950.0),
            soot,
        }
    }
}

/// Flame of a [`Jet`] in the coordinates distance from the axis and height.
pub(super) struct Flame {
    /// Height of the tip of the sheet, m.
    pub(super) tall: f64,
    step: (f64, f64),
    /// Volume share of soot, temperature (K), and the light of the radicals against that near the port.
    nodes: Vec<[f64; 3]>,
}

const COLUMNS: usize = 48;
const ROWS: usize = 240;

impl Flame {
    /// The buoyant jet and the growth and burning of soot along the way up, as for the candle.
    pub(super) fn new(j: &Jet) -> Result<Self, String> {
        let jet = buoyant::BuoyantJet::new(
            Quantity::new(j.radius),
            Quantity::new(j.speed),
            Quantity::new(1.0e-4),
            Quantity::new(1700.0),
            Quantity::new(300.0),
        )
        .map_err(text)?;
        let zs = j.sheet;
        let tall = jet.flame_height(Quantity::new(zs)).map_err(text)?.value();
        // Shortest similarity time in the rows below.
        let least = 0.018 / (-4.0 * (-zs).ln_1p());
        let table = hankel::SimilarityTable::new(8.0, 0.05, least, 0.1).map_err(text)?;
        let dy = 1.3 * tall / ROWS as f64;
        let row = |k: usize| -> Result<(f64, Vec<f64>), String> {
            // The similarity solution starts a little above the port.
            let y = Quantity::new((dy * (k as f64 + 0.5)).max(0.02 * tall));
            let r = jet.radius(y).map_err(text)?.value();
            Ok((r, jet.row(&table, y).map_err(text)?))
        };
        let rows = (0..ROWS)
            .into_par_iter()
            .map(row)
            .collect::<Result<Vec<_>, _>>()?;
        let mut wide = 2.0 * j.radius;
        for (r, row) in &rows {
            // Where the mixture is a tenth of that of the sheet the flame ends.
            let edge = (0..=80)
                .map(|i| 0.1 * f64::from(i))
                .find(|&x| table.interpolate(row, x) < 0.1 * zs)
                .unwrap_or(8.0);
            wide = wide.max(edge * r);
        }
        let dr = wide / (COLUMNS - 1) as f64;
        let mix = |r: f64, k: usize| {
            let (s, row) = &rows[k.min(ROWS - 1)];
            table.interpolate(row, r / s)
        };
        let mut nodes = vec![[0.0; 3]; COLUMNS * ROWS];
        for i in 0..COLUMNS {
            let r = dr * i as f64;
            let (mut most, mut left) = (0.0f64, 1.0f64);
            for k in 0..ROWS {
                let y = dy * (k as f64 + 0.5);
                let z = mix(r, k);
                let kelvin = heat(z, zs, j.kelvin.0, j.kelvin.1);
                let x = z / zs - 1.0;
                let made = if x <= 0.0 {
                    0.0
                } else {
                    j.soot * (x * (1.0 - x)).max(0.0) * 4.0 * (y / (0.6 * tall)).min(1.0)
                };
                if made >= most * left.powi(3) {
                    (most, left) = (made, 1.0);
                } else if x < 0.0 {
                    let up = jet
                        .velocity(Quantity::new(y))
                        .map_or(1.0, |u| u.value().max(0.1));
                    left -=
                        2.0 * soot_burning(kelvin, 0.2095 * -x) / (SOOT_DENSITY * GRAIN) * dy / up;
                    left = left.max(0.0);
                }
                // Scalar dissipation, the rate at which fuel and air meet (Peters 1984).
                let side = (mix(r + dr, k) - mix((r - dr).max(0.0), k)) / (2.0 * dr);
                let along = (mix(r, k + 1) - mix(r, k.saturating_sub(1))) / (2.0 * dy);
                let g = (-0.5 * (x / 0.25).powi(2)).exp() - 0.01;
                let light = g.max(0.0) * (side * side + along * along);
                nodes[k * COLUMNS + i] = [most * left.powi(3), kelvin, light];
            }
        }
        // Brightness of the sheet at a tenth of the height.
        let foot = nodes[ROWS / 13 * COLUMNS..(ROWS / 13 + 1) * COLUMNS]
            .iter()
            .map(|n| n[2])
            .fold(1e-300, f64::max);
        nodes.iter_mut().for_each(|n| n[2] = (n[2] / foot).min(1.0));
        Ok(Self {
            tall,
            step: (dr, dy),
            nodes,
        })
    }

    /// Soot, temperature and blue light at the distance `r` from the axis and the height `y`.
    pub(super) fn at(&self, r: f64, y: f64) -> [f64; 3] {
        let (a, b) = (r / self.step.0, y / self.step.1 - 0.5);
        if y < 0.0 || a >= (COLUMNS - 1) as f64 || b >= (ROWS - 1) as f64 {
            return NOTHING;
        }
        let b = b.max(0.0);
        let (i, k) = (a as usize, b as usize);
        let (a, b) = (a - i as f64, b - k as f64);
        std::array::from_fn(|q| {
            let n = |i: usize, k: usize| self.nodes[k * COLUMNS + i][q];
            (1.0 - b) * ((1.0 - a) * n(i, k) + a * n(i + 1, k))
                + b * ((1.0 - a) * n(i, k + 1) + a * n(i + 1, k + 1))
        })
    }
}

/// Air at rest: no soot, 300 K, no light.
pub(super) const NOTHING: [f64; 3] = [0.0, 300.0, 0.0];

/// Two flames in one place: the more of each.
pub(super) fn both(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k].max(b[k]))
}

/// The flame `f` (soot, temperature, blue light) in the box as things that shine, with `n` nodes along the
/// longest side. `light` is the radiance of the radicals per metre, `swan` as in [`blue`].
pub(super) fn show(
    cx: &Cx,
    (lo, hi): (V, V),
    n: usize,
    (light, swan): (f64, f64),
    f: impl Fn(V) -> [f64; 3] + Sync,
) -> Result<Vec<Volume>, String> {
    // One pass for the three fields.
    let mut all: [Vec<f64>; 3] = Default::default();
    let first = tabulate(lo, hi, n, |_| 0.0)?;
    let nodes: Vec<V> = first.nodes().map(|(p, _)| p).collect();
    let values: Vec<[f64; 3]> = nodes.par_iter().map(|&p| f(p)).collect();
    for a in values {
        (0..3).for_each(|k| all[k].push(a[k]));
    }
    let h = first.spacing();
    let s = first.bounds().max - first.bounds().min;
    let dims = [s.x, s.y, s.z].map(|a| (a / h).round() as usize + 1);
    let table = |x: Vec<f64>| Lattice::new(lo, Length::new(h), dims, x).map_err(text);
    let [share, kelvin, sheet] = all.map(table);
    let (share, kelvin, sheet) = (share?, kelvin?, sheet?);
    let any = |l: &Lattice| l.nodes().any(|(_, s)| s > 0.0);
    let mut out = Vec::new();
    if any(&share) {
        out.push(sooty(cx, share, kelvin)?);
    }
    if light > 0.0 && any(&sheet) {
        out.push(shining(sheet, blue(light, swan))?);
    }
    Ok(out)
}

/// Gives heat and smoke to the air: that of the scene, or else to the box `setup`, whose picture is added.
pub(super) fn blow(
    cx: &Cx,
    setup: &Setup,
    sources: Vec<Source>,
    obstacles: Vec<Obstacle>,
    mut parts: Parts,
) -> Result<Parts, String> {
    if cx.air.is_some() {
        parts.sources.extend(sources);
        parts.obstacles.extend(obstacles);
        return Ok(parts);
    }
    let (seen, _) = setup.share(cx.params, &sources, &obstacles)?;
    parts.volumes.extend(seen.volumes);
    parts.benders.extend(seen.benders);
    Ok(parts)
}

/// Spectral radiance of a black body, W m⁻² sr⁻¹ m⁻¹.
pub(super) fn black(cx: &Cx, kelvin: f64) -> Result<Spectrum, String> {
    let planck = cx.planck()?;
    Ok(rgb::sampled(|l| {
        spectral_radiance(&planck, l, Quantity::new(kelvin)).value()
    }))
}

/// Lamp of a room in the evening: a square panel of half a metre, 1.7 m above the table at the left in
/// front, that gives `lux` of light like that of a black body of 3000 K on the origin.
pub(super) fn evening(cx: &Cx, lux: f64) -> Result<Primitive, String> {
    let (at, half) = (v(-0.35, 1.70, 0.55), 0.25);
    let light = black(cx, 3000.0)?;
    let y: f64 = (360..=830)
        .map(|nm| {
            let l = Length::new(f64::from(nm) * 1e-9);
            683.0 * light.eval(l) * cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum();
    // E = L A cos² / d².
    let d2 = at.norm_sq();
    let nits = lux * d2 * d2 / (4.0 * half * half * at.y * at.y);
    let panel = Surf::grid(1, 1, false, |a, b| {
        at + v(half * (2.0 * b - 1.0), 0.0, half * (2.0 * a - 1.0))
    });
    panel.with(
        Material::lambertian(flat(0.8))
            .with_emission_spectrum(rgb::sampled(|l| nits / y * light.eval(l))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Height of a laminar gas flame, Roper (1977) as given by Turns: `L = 1330 Q (T∞/T_F) / ln(1 + 1/S)`
    /// in SI units with `S = 9.52` parts of air and gas at the temperature of the room (unverified).
    #[test]
    fn height_goes_with_the_gas_flow() {
        let flow = 2.0e-6;
        let f = Flame::new(&Jet::of_power(flow * GAS_HEAT, 5e-4, 0.0)).unwrap();
        let roper = 1330.0 * flow / (1.0f64 + 1.0 / 9.52).ln();
        assert!((f.tall / roper - 1.0).abs() < 0.2, "{} {roper}", f.tall);
        // Twice the gas, twice the height.
        let g = Flame::new(&Jet::of_power(2.0 * flow * GAS_HEAT, 5e-4, 0.0)).unwrap();
        assert!((g.tall / f.tall - 2.0).abs() < 1e-6);
    }

    /// The hottest place on the axis is where the sheet closes, and the air beside is cold.
    #[test]
    fn sheet_closes_at_the_tip() {
        let f = Flame::new(&Jet::of_power(60.0, 1e-3, 1e-6)).unwrap();
        let k = (0..200)
            .map(|i| f.tall * 1.29 * f64::from(i) / 200.0)
            .max_by(|a, b| f.at(0.0, *a)[1].total_cmp(&f.at(0.0, *b)[1]))
            .unwrap();
        assert!((k / f.tall - 1.0).abs() < 0.03, "{k} {}", f.tall);
        assert_eq!(f.at(1.0, 0.5 * f.tall), NOTHING);
    }
}
