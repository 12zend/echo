//! The round Earth as a stage: the sea with the roughness of its waves, the air in shells, images on the
//! ground, and clouds given by their base, top and optical depth.
//!
//! The origin is a point on the sea level with `y` up, `x` to the east and `z` to the south. Places are
//! given by the distances (m) to the east and to the south along great circles from the origin.
//!
//! Terms: PH-08-013, PH-08-024, PH-08-078

use std::sync::{Arc, OnceLock};

use echo_atmos::profile::DEFAULT_TOLERANCE;
use echo_atmos::{AtmosphereProfile, OzoneProfile, ProfileSettings, UsStandardAtmosphere};
use echo_core::math::Mat3;
use echo_core::spectral::{Spectrum, cie1931_2deg};
use echo_core::units::{Length, Pressure, Temperature, Velocity};
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::extended::grain::Grain;
use echo_light::integrator::extended::{Phase, ToLocal, Volume, VolumeEmission};
use echo_light::integrator::texture::{Image, Mask, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive};
use echo_light::volume::heterogeneous::Lattice;
use echo_observer::output::xyz_to_linear_srgb;
use echo_optmat::air::refractive_index;
use echo_optmat::molecular::depolarization::king_factor_air;
use echo_optmat::molecular::number_density;
use echo_optmat::molecular::ozone::absorption_cross_section;
use echo_optmat::molecular::rayleigh::cross_section;
use echo_optmat::ocean::CoxMunkFit;
use echo_optmat::ocean::water_body::WaterBody;
use echo_optmat::transparent::WaterOptics;
use rayon::prelude::*;

use super::text;
use crate::fields::cloud;
use crate::shapes::{Surf, V, v};
use crate::{Cx, flat, phases, rgb, stuff};

/// Asymmetry of the scattering by drops and ice crystals in the visible, about 0.85 (drops; unverified).
pub(super) const DROPS: f64 = 0.85;
/// Asymmetry that the clouds are drawn with. Light that is scattered many times spreads alike when
/// `σ (1 − g)` is the same (van de Hulst 1980, similarity).
const DRAWN: f64 = 0.35;

/// Box of the air: two corners and the number of nodes along each axis.
pub(super) type Span = (V, V, [usize; 3]);

/// Cloud over one place.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Column {
    /// Heights above the sea, m.
    pub(super) base: f64,
    pub(super) top: f64,
    /// Optical depth at 550 nm.
    pub(super) depth: f64,
}

/// The planet.
#[derive(Debug, Clone, Copy)]
pub(super) struct Globe {
    pub(super) radius: f64,
}

impl Globe {
    pub(super) fn new(cx: &Cx) -> Result<Self, String> {
        Ok(Self {
            radius: cx.si("env.planet.mean_radius")?,
        })
    }

    /// Point over the place `(east, south)` at the height `h`.
    pub(super) fn point(&self, e: f64, s: f64, h: f64) -> V {
        let q = e.hypot(s);
        let a = q / self.radius;
        let r = self.radius + h;
        let k = if q > 0.0 { r * a.sin() / q } else { 0.0 };
        // 1 − cos a without the loss of digits.
        let down = 2.0 * (0.5 * a).sin().powi(2);
        v(e * k, h - r * down, s * k)
    }

    /// Place and height of a point.
    pub(super) fn place(&self, p: V) -> (f64, f64, f64) {
        let up = p.y + self.radius;
        let q = p.x.hypot(p.z);
        let far = q.hypot(up);
        // Written so that small heights keep their digits.
        let h = (q * q + p.y * (p.y + 2.0 * self.radius)) / (far + self.radius);
        let k = if q > 0.0 {
            self.radius * q.atan2(up) / q
        } else {
            1.0
        };
        (p.x * k, p.z * k, h)
    }

    /// Sea around the whole planet under the wind `wind` (m/s), with the light `water` (linear sRGB) that
    /// comes back out of the water.
    pub(super) fn sea(&self, wind: f64, water: [f64; 3]) -> Result<Primitive, String> {
        let ball = Sphere::new(v(0.0, -self.radius, 0.0), self.radius);
        let m = wet(rgb::reflectance(water), waves(wind)?)?;
        Ok(Primitive::new(Shape::Sphere(ball), m))
    }

    /// Image on the ground from `lo` to `hi` (east, south), `texels` along the longer side, on a grid with
    /// cells of `cell` metres that lies `lift(e, s)` above the sea level. `paint(e, s)` gives the
    /// reflectance in linear sRGB and a fourth number; where that is below one half the image is left out.
    /// `wind` makes it water.
    pub(super) fn patch(
        &self,
        (lo, hi): ([f64; 2], [f64; 2]),
        (cell, texels): (f64, usize),
        lift: impl Fn(f64, f64) -> f64 + Sync,
        wind: Option<f64>,
        paint: impl Fn(f64, f64) -> [f64; 4] + Sync,
    ) -> Result<Primitive, String> {
        let size = [hi[0] - lo[0], hi[1] - lo[1]];
        let long = size[0].max(size[1]);
        let at = |u: f64, w: f64| (lo[0] + size[0] * u, lo[1] + size[1] * w);
        let n = size.map(|a| ((a / cell) as usize).max(8));
        let count = size.map(|a| ((texels as f64 * a / long) as usize).max(2));
        let picture = painted(count, |u, w| {
            let (e, s) = at(u, w);
            paint(e, s)
        });
        let m = match wind {
            Some(w) => wet(flat(1.0), waves(w)?)?,
            None => dry()?,
        };
        let place = |u: f64, w: f64| {
            let (e, s) = at(u, w);
            self.point(e, s, lift(e, s))
        };
        covered(n, place, (count, picture), [Wrap::Clamp; 2], (3, 0.5), m)
    }

    /// Air of the standard atmosphere in a box, with its ozone and with haze of the optical depth `haze`
    /// at 550 nm (scale height 2 km, Ångström exponent 0.5, asymmetry 0.7: typical of the sea; unverified).
    pub(super) fn air(&self, cx: &Cx, span: Span, haze: f64) -> Result<Vec<Volume>, String> {
        self.air_with(cx, span, haze, 1.0)
    }

    /// The same with the ozone times `share`.
    pub(super) fn air_with(
        &self,
        cx: &Cx,
        span: Span,
        haze: f64,
        share: f64,
    ) -> Result<Vec<Volume>, String> {
        let profile = profile(cx)?;
        let step = 250.0;
        let table = |f: &dyn Fn(f64) -> f64| -> Vec<f64> {
            (0..=480).map(|i| f(step * f64::from(i))).collect()
        };
        let air = table(&|h| profile.air_number_density_m3(h).unwrap_or(0.0));
        let ozone = table(&|h| profile.ozone_number_density_m3(h).unwrap_or(0.0));
        let most = |t: &[f64]| t.iter().copied().fold(0.0, f64::max);
        let (n0, o0) = (most(&air), most(&ozone));
        let fill = |t: &[f64], top: f64| {
            self.shells(&span, |h| {
                let x = (h.max(0.0) / step).min((t.len() - 1) as f64 - 1e-9);
                let i = x as usize;
                (t[i] + (t[i + 1] - t[i]) * (x - i as f64)) / top
            })
        };
        let clean = clean(cx, n0)?;
        let mut out = vec![
            placed(fill(&air, n0)?, flat(0.0), clean, Phase::Rayleigh)?,
            placed(
                fill(&ozone, o0)?,
                rgb::sampled(|l| {
                    absorption_cross_section(l, Temperature::new(228.0)).map_or(0.0, |a| a.value())
                        * o0
                        * share
                }),
                flat(0.0),
                Phase::Rayleigh,
            )?,
        ];
        if haze > 0.0 {
            let high = 2000.0;
            let grains = self.shells(&span, |h| (-h.max(0.0) / high).exp())?;
            out.push(placed(
                grains,
                flat(0.0),
                rgb::sampled(|l| haze / high * (550e-9 / l.value()).sqrt()),
                phases::hg(0.7)?,
            )?);
        }
        Ok(out)
    }

    /// Values that depend on the height only, on the nodes of a box.
    pub(super) fn shells(
        &self,
        (lo, hi, n): &Span,
        f: impl Fn(f64) -> f64 + Sync,
    ) -> Result<(Lattice, ToLocal), String> {
        nodes((*lo, *hi), *n, |p| f(self.place(p).2))
    }

    /// Clouds over the places from `lo` to `hi` (east, south) up to the height `ceiling`, on `n` nodes to
    /// the east, upwards and to the south. `sky(e, s)` gives the layers over a place.
    pub(super) fn clouds<const K: usize>(
        &self,
        (lo, hi): ([f64; 2], [f64; 2]),
        ceiling: f64,
        n: [usize; 3],
        sky: impl Fn(f64, f64) -> [Column; K] + Sync,
    ) -> Result<Volume, String> {
        self.floating((lo, hi), (0.0, ceiling), n, (flat(0.0), None), sky)
    }

    /// The same between two heights with an absorption and a scattering (1/m at the depth 1 per metre).
    /// Without a scattering these are drops.
    pub(super) fn floating<const K: usize>(
        &self,
        (lo, hi): ([f64; 2], [f64; 2]),
        (floor, ceiling): (f64, f64),
        n: [usize; 3],
        (absorb, scatter): (Spectrum, Option<(Spectrum, f64)>),
        sky: impl Fn(f64, f64) -> [Column; K] + Sync,
    ) -> Result<Volume, String> {
        let far = |k: usize| {
            if lo[k] * hi[k] < 0.0 {
                0.0
            } else {
                lo[k].abs().min(hi[k].abs())
            }
        };
        let edge = |k: usize| lo[k].abs().max(hi[k].abs());
        let low = self.point(edge(0), edge(1), floor).y;
        let high = self.point(far(0), far(1), ceiling).y;
        let (lo, hi) = (v(lo[0], low, lo[1]), v(hi[0], high, hi[1]));
        let step = v(
            (hi.x - lo.x) / (n[0] - 1) as f64,
            (hi.y - lo.y) / (n[1] - 1) as f64,
            (hi.z - lo.z) / (n[2] - 1) as f64,
        );
        let mut values = vec![0.0; n[0] * n[1] * n[2]];
        values
            .par_chunks_mut(n[0] * n[1])
            .enumerate()
            .for_each(|(k, slab)| {
                for i in 0..n[0] {
                    let at =
                        |j: usize| lo + v(i as f64 * step.x, j as f64 * step.y, k as f64 * step.z);
                    // The air leans outwards by less than a cell: one place stands for the column.
                    let foot = at(0);
                    let q = foot.x.hypot(foot.z) / self.radius;
                    let sea = self.radius * ((1.0 - q * q).max(0.0).sqrt() - 1.0);
                    let (e, s, _) = self.place(v(foot.x, sea + 0.5 * (floor + ceiling), foot.z));
                    let columns = sky(e, s);
                    for j in 0..n[1] {
                        let h = self.place(at(j)).2;
                        let (a, b) = (h - 0.5 * step.y, h + 0.5 * step.y);
                        slab[j * n[0] + i] = columns
                            .iter()
                            .filter(|c| c.depth > 0.0)
                            .map(|c| {
                                // Thin layers keep their depth when they are thinner than a cell.
                                let top = c.top.max(c.base + 1.0);
                                let share = (b.min(top) - a.max(c.base)).max(0.0) / step.y;
                                share * c.depth / (top - c.base)
                            })
                            .sum();
                    }
                }
            });
        let l = lattice((lo, step), n, values)?;
        let (light, g) = scatter.unwrap_or_else(|| (flat((1.0 - DROPS) / (1.0 - DRAWN)), DRAWN));
        placed(l, absorb, light, phases::hg(g)?)
    }
}

/// Image of `n` texels of `f(u, w)`, both from 0 to 1.
pub(super) fn painted(n: [usize; 2], f: impl Fn(f64, f64) -> [f64; 4] + Sync) -> Vec<[f32; 4]> {
    (0..n[0] * n[1])
        .into_par_iter()
        .map(|k| {
            let (i, j) = (k % n[0], k / n[0]);
            let x = (i as f64 + 0.5) / n[0] as f64;
            let y = (j as f64 + 0.5) / n[1] as f64;
            f(x, y).map(|x| x.clamp(0.0, 1.0) as f32)
        })
        .collect()
}

/// Surface `place(u, w)` of `n` cells under an image. `u` runs to the right and `w` down when it is seen
/// from the front. It is there where the component `keep.0` of the image is at least `keep.1`.
pub(super) fn covered(
    n: [usize; 2],
    place: impl Fn(f64, f64) -> V + Sync,
    (count, texels): ([usize; 2], Vec<[f32; 4]>),
    wrap: [Wrap; 2],
    keep: (usize, f64),
    m: Material,
) -> Result<Primitive, String> {
    let mut mesh = Surf::grid(n[0], n[1], false, |u, w| v(u, 0.0, 1.0 - w));
    mesh.v.par_iter_mut().for_each(|p| *p = place(p.x, p.z));
    let uv = |i: u32| {
        let (i, j) = (i as usize % (n[0] + 1), i as usize / (n[0] + 1));
        let (x, y) = (i as f64 / n[0] as f64, 1.0 - j as f64 / n[1] as f64);
        [x as f32, y as f32]
    };
    let uvs: Vec<[[f32; 2]; 3]> = mesh.t.iter().map(|t| t.map(uv)).collect();
    let whole = texels.iter().all(|t| f64::from(t[keep.0]) >= keep.1);
    let placement = Placement {
        image: Arc::new(Image::new(count[0], count[1], texels).ok_or("image")?),
        uvs: Arc::new(uvs),
        transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        wrap,
    };
    let map = SpectralMap {
        placement: placement.clone(),
        basis: basis(),
    };
    let p = mesh.round(m.with_reflectance_map(map))?;
    Ok(if whole {
        p
    } else {
        p.masked(Mask {
            placement,
            channel: keep.0,
            min: keep.1,
            max: 2.0,
        })
    })
}

/// Densities of the air and its ozone against the height.
pub(super) fn profile(cx: &Cx) -> Result<AtmosphereProfile, String> {
    let standard = 101_325.0;
    AtmosphereProfile::build(
        &UsStandardAtmosphere::us1976().map_err(text)?,
        &OzoneProfile::mid_latitude_table18().map_err(text)?,
        ProfileSettings {
            ozone_column_scale: cx.si("env.atmos.ozone.column.scale")?,
            surface_pressure_scale: cx.si("env.atmos.surface_pressure")? / standard,
            temperature_offset: Temperature::new(cx.si("env.atmos.temperature_offset")?),
        },
        DEFAULT_TOLERANCE,
    )
    .map_err(text)
}

/// Values on the nodes of a box whose cells need not be cubes.
pub(super) fn nodes(
    (lo, hi): (V, V),
    n: [usize; 3],
    f: impl Fn(V) -> f64 + Sync,
) -> Result<(Lattice, ToLocal), String> {
    let step = v(
        (hi.x - lo.x) / (n[0] - 1) as f64,
        (hi.y - lo.y) / (n[1] - 1) as f64,
        (hi.z - lo.z) / (n[2] - 1) as f64,
    );
    let values = (0..n[0] * n[1] * n[2])
        .into_par_iter()
        .map(|i| {
            let k = [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])].map(|k| k as f64);
            f(lo + v(k[0] * step.x, k[1] * step.y, k[2] * step.z))
        })
        .collect();
    lattice((lo, step), n, values)
}

fn lattice(
    (lo, step): (V, V),
    n: [usize; 3],
    values: Vec<f64>,
) -> Result<(Lattice, ToLocal), String> {
    let l = Lattice::new(v(0.0, 0.0, 0.0), Length::new(1.0), n, values).map_err(text)?;
    let map = ToLocal {
        linear: Mat3::from_rows([
            [1.0 / step.x, 0.0, 0.0],
            [0.0, 1.0 / step.y, 0.0],
            [0.0, 0.0, 1.0 / step.z],
        ]),
        translation: v(-lo.x / step.x, -lo.y / step.y, -lo.z / step.z),
    };
    Ok((l, map))
}

pub(super) fn placed(
    (l, map): (Lattice, ToLocal),
    absorb: Spectrum,
    scatter: Spectrum,
    phase: Phase,
) -> Result<Volume, String> {
    Ok(cloud(l, absorb, scatter, phase)?.placed(&map))
}

/// Values of a box that shine and take the share `absorb` of the light that passes.
pub(super) fn placed_with(
    (l, map): (Lattice, ToLocal),
    absorb: f64,
    light: VolumeEmission,
) -> Result<Volume, String> {
    Ok(cloud(l, flat(absorb), flat(0.0), phases::hg(0.0)?)?
        .with_emission(light)
        .placed(&map))
}

/// Scattering of clean air with `n` molecules per cubic metre, 1/m.
pub(super) fn clean(cx: &Cx, n: f64) -> Result<Spectrum, String> {
    let (t, p) = (Temperature::new(288.15), Pressure::new(101_325.0));
    let co2 = cx.si("env.atmos.co2_mole_fraction")?;
    let strength = cx.si("phenom.rayleigh_scattering.strength")?;
    let power = cx.si("law.rayleigh.wavelength_exponent")?;
    Ok(rgb::sampled(|l| {
        let m = refractive_index(l, t, p, 0.0, co2 * 1e6);
        let s = cross_section(l, m, number_density(p, t), king_factor_air(l, co2));
        n * s.value() * strength * (l.value() / 550e-9).powf(4.0 - power)
    }))
}

/// Spectra of the three components of an image in linear sRGB.
pub(super) fn basis() -> Arc<[Spectrum; 3]> {
    Arc::new(std::array::from_fn(|k| {
        rgb::sampled(|l| rgb::basis_at(l)[k])
    }))
}

/// Width of the slopes of the sea under the wind (m/s): their mean square after Cox and Munk is the
/// square of the width of the facets.
pub(super) fn waves(wind: f64) -> Result<f64, String> {
    let fit = CoxMunkFit::load().map_err(text)?;
    Ok(fit.total_variance(Velocity::new(wind)).sqrt())
}

/// Water whose light from below has the reflectance `tone`.
pub(super) fn wet(tone: Spectrum, alpha: f64) -> Result<Material, String> {
    stuff::Kit {
        tones: vec![tone],
        tone: Grain::even(0.0),
        index: 1.34,
        alpha: Grain::even(alpha),
        relief: None,
        through: 0.0,
        lying: false,
    }
    .made()
}

pub(super) fn dry() -> Result<Material, String> {
    stuff::Kit {
        tones: vec![flat(1.0)],
        tone: Grain::even(0.0),
        index: 1.0,
        alpha: Grain::even(1.0),
        relief: None,
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Absorption and scattering of pure water against the wavelength, 1/m: Pope and Fry (1997) and the
/// scattering by density waves at 20 °C, both from `echo-optmat`.
fn pure(nm: f64) -> [f64; 2] {
    static KNOWN: OnceLock<Vec<[f64; 2]>> = OnceLock::new();
    let t = KNOWN.get_or_init(|| {
        let at: Vec<Length> = (0..=60)
            .map(|i| Length::new((400.0 + 5.0 * f64::from(i)) * 1e-9))
            .collect();
        let taken = WaterOptics::load()
            .and_then(|w| w.absorption_spectrum(&at))
            .expect("the table of water covers the visible");
        at.iter()
            .map(|l| {
                let body = WaterBody::pure_water(*l, 20.0).expect("water at 20 °C");
                [taken.eval(*l), body.b()]
            })
            .collect()
    });
    let x = ((nm - 400.0) / 5.0).clamp(0.0, 60.0);
    let i = (x as usize).min(59);
    std::array::from_fn(|k| t[i][k] + (t[i + 1][k] - t[i][k]) * (x - i as f64))
}

/// Share of the light under the surface that the sea sends back at `nm`, with `green` mg/m³ of chlorophyll,
/// `chalk` 1/m of backscattering by white grains (plates of coccolithophores) and `silt` g/m³ of soil.
///
/// It is `0.33 b_b/a` for small ratios and saturates for large ones (`b_b/(a + b_b)`). The absorption and
/// the scattering follow the chlorophyll after Morel (1988, 1991). A gram of silt scatters back 0.01 m² and
/// takes 0.041 m² at 443 nm, less towards the red (order of Babin et al. 2003). These coefficients are
/// written down from memory (unverified).
///
/// Terms: PH-08-026
fn returned(nm: f64, green: f64, chalk: f64, silt: f64) -> f64 {
    let c = green.max(0.01);
    let bell = |l: f64, m: f64, w: f64| (-0.5 * ((l - m) / w).powi(2)).exp();
    let [taken, thrown] = pure(nm);
    // Shape of the absorption by algae, 1 at 440 nm.
    let shape = bell(nm, 435.0, 32.0)
        + 0.55 * bell(nm, 490.0, 28.0)
        + 0.38 * bell(nm, 675.0, 12.0)
        + 0.12 * bell(nm, 620.0, 40.0);
    let yellow = 0.2 * (-0.014 * (nm - 440.0)).exp();
    let a = taken
        + 0.06 * c.powf(0.65) * (shape + yellow)
        + 0.041 * silt * (-0.0123 * (nm - 443.0)).exp();
    let share = 0.002 + 0.02 * (0.5 - 0.25 * c.log10()) * (550.0 / nm);
    let b = 0.5 * thrown + share.max(0.002) * 0.30 * c.powf(0.62) + chalk + 0.01 * silt;
    // Half of it crosses the surface on the way out; the material does that part.
    0.5 * b / (a + b)
}

/// Colour (linear sRGB) of the light that comes back out of the open sea (see [`returned`]).
///
/// Terms: PH-08-026
pub(super) fn water(green: f64, chalk: f64) -> [f64; 3] {
    muddy(green, chalk, 0.0)
}

/// The same with `silt` g/m³ of soil.
///
/// Terms: PH-08-026, PH-05-084
pub(super) fn muddy(green: f64, chalk: f64, silt: f64) -> [f64; 3] {
    let (mut xyz, mut white) = ([0.0; 3], 0.0);
    for i in 0..=60 {
        let nm = 400.0 + 5.0 * f64::from(i);
        let r = returned(nm, green, chalk, silt);
        let l = Length::new(nm * 1e-9);
        let (m, w) = (cie1931_2deg().eval(l), rgb::d65(l));
        white += m[1] * w;
        (0..3).for_each(|k| xyz[k] += m[k] * w * r);
    }
    xyz_to_linear_srgb(xyz.map(|x| x / white)).map(|x| x.clamp(0.0, 1.0))
}

/// [`water`] from a table over the logarithm of the chlorophyll and the root of the chalk, for images.
pub(super) fn tint(green: f64, chalk: f64) -> [f64; 3] {
    const N: usize = 49;
    static KNOWN: OnceLock<Vec<[f64; 3]>> = OnceLock::new();
    let t = KNOWN.get_or_init(|| {
        (0..N * N)
            .map(|k| {
                let g = 10f64.powf(-2.0 + 4.0 * (k % N) as f64 / (N - 1) as f64);
                let c = 0.4 * ((k / N) as f64 / (N - 1) as f64).powi(3);
                water(g, c)
            })
            .collect()
    });
    let cell = |x: f64| {
        let x = (x * (N - 1) as f64).clamp(0.0, (N - 1) as f64);
        let i = (x as usize).min(N - 2);
        (i, x - i as f64)
    };
    let (i, f) = cell((green.max(0.01).log10() + 2.0) / 4.0);
    let (j, g) = cell((chalk.max(0.0) / 0.4).cbrt());
    std::array::from_fn(|k| {
        let at = |i: usize, j: usize| t[j * N + i][k];
        (at(i, j) * (1.0 - f) + at(i + 1, j) * f) * (1.0 - g)
            + (at(i, j + 1) * (1.0 - f) + at(i + 1, j + 1) * f) * g
    })
}

/// Colour (linear sRGB) of a measured reflectance.
pub(super) fn tone(s: &Spectrum) -> [f64; 3] {
    let (mut xyz, mut white) = ([0.0; 3], 0.0);
    for nm in (400..=700).step_by(5) {
        let l = Length::new(f64::from(nm) * 1e-9);
        let (m, w) = (cie1931_2deg().eval(l), rgb::d65(l));
        white += m[1] * w;
        (0..3).for_each(|k| xyz[k] += m[k] * w * s.eval(l));
    }
    xyz_to_linear_srgb(xyz.map(|x| x / white)).map(|x| x.clamp(0.0, 1.0))
}

/// Smooth step from 0 at `a` to 1 at `b`.
pub(super) fn ramp(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub(super) fn mix(a: [f64; 3], b: [f64; 3], f: f64) -> [f64; 3] {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * f)
}

fn hash(seed: u64, i: i64, j: i64, k: i64) -> u64 {
    let mut h = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((i as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
        .wrapping_add((j as u64).wrapping_mul(0xA076_1D64_78BD_642F))
        .wrapping_add((k as u64).wrapping_mul(0xE703_7ED1_A0B4_28DB));
    h = (h ^ (h >> 32)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h = (h ^ (h >> 32)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^ (h >> 32)
}

/// Number in [0, 1) for a cell.
pub(super) fn lot(seed: u64, i: i64, j: i64, k: i64) -> f64 {
    (hash(seed, i, j, k) >> 11) as f64 / (1u64 << 53) as f64
}

/// Smooth irregular field in about [−1, 1] with octaves that fall by `keep` each: gradients at the corners
/// of cells (Perlin 2002). Much quicker than [`crate::shapes::noise`], for images.
pub(super) fn rough(seed: u64, p: V, octaves: u32, keep: f64) -> f64 {
    let (mut sum, mut a, mut total, mut q) = (0.0, 1.0, 0.0, p);
    for o in 0..octaves {
        sum += a * perlin(seed + 977 * u64::from(o), q);
        total += a;
        a *= keep;
        // Turned a little, so that the cells of the octaves do not line up.
        q = v(
            1.6 * q.x + 1.2 * q.z + 5.3,
            2.0 * q.y,
            1.6 * q.z - 1.2 * q.x + 9.1,
        );
    }
    1.6 * sum / total
}

fn perlin(seed: u64, p: V) -> f64 {
    let b = [p.x.floor(), p.y.floor(), p.z.floor()];
    let f = [p.x - b[0], p.y - b[1], p.z - b[2]];
    let w = f.map(|t| t * t * t * (t * (6.0 * t - 15.0) + 10.0));
    let level = f[1] == 0.0;
    let mut s = 0.0;
    for c in 0..8 {
        let d = [c & 1, c >> 1 & 1, c >> 2 & 1];
        if level && d[1] == 1 {
            continue;
        }
        let h = hash(
            seed,
            b[0] as i64 + d[0],
            b[1] as i64 + d[1],
            b[2] as i64 + d[2],
        );
        let g = |s: u32| ((h >> s) & 0xFFFF) as f64 / 32_767.5 - 1.0;
        let k: f64 = (0..3)
            .map(|a| if d[a] == 1 { w[a] } else { 1.0 - w[a] })
            .product();
        let x = |a: usize| f[a] - d[a] as f64;
        s += k * (g(0) * x(0) + g(16) * x(1) + g(32) * x(2));
    }
    1.4 * s
}

/// Small clouds of a fair sky over the sea: how much of a place (km) they cover, 0 to 1. They stand in
/// groups; `more` from −1 (none) to 1 (closed).
pub(super) fn fair(seed: u64, x: f64, z: f64, more: f64) -> f64 {
    let group = rough(seed, v(x / 170.0, 0.0, z / 170.0), 4, 0.55);
    let body = rough(seed + 1, v(x / 17.0, 0.0, z / 17.0), 5, 0.78);
    let edge = 0.42 - 0.75 * group - more;
    ramp(edge, edge + 0.45, body)
}

/// Lumps of a closed deck of low clouds at a place in units of their size: 0 in the cracks between them, 1
/// in their middle. Some parts of the deck are smoother than others.
pub(super) fn lumps(seed: u64, x: f64, z: f64) -> f64 {
    let warp = |k: u64| 0.55 * rough(seed + k, v(0.8 * x, 0.0, 0.8 * z), 4, 0.6);
    let (a, b, id) = cells(seed + 3, x + warp(1), z + warp(2), 0.0);
    let clear = 0.5 + 0.9 * rough(seed + 4, v(0.13 * x, 0.0, 0.13 * z), 3, 0.5);
    let body = 0.62 * (1.0 - 1.25 * a * a).max(0.0) + 0.38 * ramp(0.0, 0.45, b - a);
    let fine = rough(seed + 5, v(2.3 * x, 0.0, 2.3 * z), 4, 0.65);
    let s = 0.62 + clear.clamp(0.15, 1.0) * (body - 0.62) + 0.16 * fine + 0.12 * (id - 0.5);
    s.clamp(0.0, 1.2)
}

/// Distances from a place to the nearest and the second nearest of points scattered one to a cell of the
/// size 1, and a number for the nearest. The points wander with the angle `turn`.
pub(super) fn cells(seed: u64, x: f64, y: f64, turn: f64) -> (f64, f64, f64) {
    let (i, j) = (x.floor() as i64, y.floor() as i64);
    let (mut a, mut b, mut id) = (f64::INFINITY, f64::INFINITY, 0.0);
    for dj in -2..=2 {
        for di in -2..=2 {
            let (p, q) = (i + di, j + dj);
            let w = turn * (0.5 + lot(seed, p, q, 4)) + 6.3 * lot(seed, p, q, 5);
            let spot = |k: i64, s: f64| 0.15 + 0.7 * lot(seed, p, q, k) + 0.15 * s;
            let d = (p as f64 + spot(1, w.cos()) - x).hypot(q as f64 + spot(2, w.sin()) - y);
            if d < a {
                (b, a, id) = (a, d, lot(seed, p, q, 3));
            } else if d < b {
                b = d;
            }
        }
    }
    (a, b, id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_and_points_are_inverse() {
        let g = Globe { radius: 6.371e6 };
        for (e, s, h) in [(0.0, 0.0, 5.0), (3e5, -8e5, 12e3), (-2.1e6, 4e5, 80e3)] {
            let (a, b, c) = g.place(g.point(e, s, h));
            assert!((a - e).abs() < 1e-3 && (b - s).abs() < 1e-3 && (c - h).abs() < 1e-3);
        }
        // A quarter of the way round the planet stands level with its centre.
        let p = g.point(0.5 * std::f64::consts::PI * 6.371e6, 0.0, 0.0);
        assert!((p.y + 6.371e6).abs() < 1e-3 && (p.x - 6.371e6).abs() < 1e-3);
    }

    /// Pure water returns the less the longer the wavelength. White grains without end make the sea white:
    /// half of the light at every wavelength, as nothing is taken.
    #[test]
    fn colours_of_the_sea() {
        let bare = |nm: f64| {
            let [a, b] = pure(nm);
            0.5 * 0.5 * b / (a + 0.5 * b)
        };
        for w in [440.0, 490.0, 550.0, 600.0, 650.0, 700.0].windows(2) {
            assert!(bare(w[0]) > bare(w[1]), "{w:?}");
        }
        assert!(water(0.5, 1e6).iter().all(|c| (c - 0.5).abs() < 2e-3));
        // Blue (443 nm) and green (555 nm) are equal somewhere between 0.3 and 6 mg/m³: satellites tell
        // clear from rich water by this ratio (O'Reilly et al. 1998; the range is from memory, unverified).
        let ratio = |c: f64| returned(443.0, c, 0.0, 0.0) / returned(555.0, c, 0.0, 0.0);
        assert!(
            ratio(0.3) > 1.0 && ratio(6.0) < 1.0,
            "{} {}",
            ratio(0.3),
            ratio(6.0)
        );
        for (a, b) in [(0.05, 0.0), (1.0, 0.01), (20.0, 0.1)] {
            let (p, q) = (water(a, b), tint(a, b));
            assert!((0..3).all(|k| (p[k] - q[k]).abs() < 0.004), "{p:?} {q:?}");
        }
    }
}
