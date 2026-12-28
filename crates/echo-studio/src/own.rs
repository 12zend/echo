//! Materials, gases and skies that a program makes from formulas, without a catalogue.
//!
//! A formula takes the place `x`, `y`, `z` in the frame of its thing (m, input 0 to 2) and the wavelength
//! (nm, input 3); the sky takes a unit direction instead of the place. Radiances are in W m⁻² sr⁻¹ nm⁻¹.
//! These things live as long as the program and are not part of a project file.
//!
//! Terms: PH-01-039, PH-08-002, PH-08-085

use std::sync::Arc;

use echo_atmos::air::Source;
use echo_core::formula::{Builder, Formula, Op, Two};
use echo_core::math::Vec3;
use echo_core::spectral::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, Spectrum};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::integrator::extended::grain::Grain;
use echo_light::integrator::extended::surface::{
    Backing, Coat, Film, FilmLayer, Fluorescent, Grating, Grooves, Real, Retro, Sheet, SheetKind,
    Weave,
};
use echo_light::integrator::extended::{
    Bender, Extended, Phase, ScalarField, Shine, Thermal, ToLocal, Volume, VolumeEmission,
};
use echo_light::integrator::{EnvironmentMap, Material as Surface, Scene, SpectralSurface};
use echo_light::volume::heterogeneous::Lattice;
use echo_light::volume::{HenyeyGreenstein, MediumSpec};
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_params::ParamSet;
use glam::DAffine3;
use rayon::prelude::*;

use crate::rgb;

/// Shared formula.
pub type Field = Arc<Formula>;

/// Ways of the grooves of a grating in the frame of the thing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Ways {
    /// Straight; the vector points across them.
    Straight([f64; 3]),
    /// Circles about this axis through the origin.
    Circles([f64; 3]),
}

/// What a surface is made of.
#[derive(Debug, Clone, PartialEq)]
pub enum Stuff {
    /// Coloured ground under a clear face.
    Matte {
        /// Reflectance of place and wavelength.
        reflectance: Field,
        /// Index of the face; 1: none.
        index: f64,
        /// Roughness `r` of the face at a place (GGX width `r²`).
        roughness: Field,
        /// Height of the surface at a place, m.
        relief: Option<Field>,
        /// Share of the light that leaves at the back.
        through: f64,
        /// Cloth.
        weave: Weave,
    },
    /// Metal with the index `n + i k` over wavelength.
    Metal {
        /// Real part.
        n: Field,
        /// Extinction coefficient.
        k: Field,
        /// Roughness.
        roughness: f64,
        /// Grooves: spacing (m), depth (m), share of the groove and their ways.
        grooves: Option<(f64, f64, f64, Ways)>,
    },
    /// Clear body.
    Clear {
        /// Index over wavelength.
        index: Field,
        /// Roughness.
        roughness: f64,
        /// Absorption over wavelength, 1/m.
        absorption: Field,
        /// Scattering over wavelength, 1/m.
        scattering: Field,
        /// Mean cosine of the scattering.
        forward: f64,
    },
    /// Dye that turns light into light of longer wavelengths; all over wavelength.
    Dye {
        /// Reflectance without the dye.
        reflectance: Field,
        /// Share of the light that the dye takes.
        absorption: Field,
        /// Shape of the light that it gives, in photons.
        emission: Field,
        /// Photons out per photon in.
        yields: f64,
    },
    /// Sheet that sends the light back to where it came from: reflectance and the width of the beam, rad.
    Back(Field, f64),
    /// Sheet that lets this share of the light through, over wavelength.
    Filter(Field),
    /// Sheet that lets one polarization through; the vector is its axis.
    Polarizer([f64; 3]),
    /// Clear foil with two indices: path difference at a place (m) and the fast axis.
    Retarder(Field, [f64; 3]),
}

/// Thin film: index, extinction coefficient (over wavelength) and thickness at a place, m.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    /// Real part of the index.
    pub n: Field,
    /// Extinction coefficient.
    pub k: Field,
    /// Thickness, m.
    pub thickness: Field,
}

/// Material made from formulas.
///
/// Terms: PH-08-085, PH-08-052, PH-08-059
#[derive(Debug, Clone, PartialEq)]
pub struct Look {
    /// Body.
    pub stuff: Stuff,
    /// Films on it, from the outside.
    pub films: Vec<Layer>,
    /// Light of its own: radiance of place and wavelength.
    pub shine: Option<Field>,
    /// Temperature at a place, K: it glows by it.
    pub heat: Option<Field>,
}

/// Whether the value depends on the place.
pub fn varies(f: &Formula) -> bool {
    (0..3).any(|i| f.uses(i))
}

/// Formula of the wavelength as a spectrum between two limits.
fn spectrum(f: &Formula, what: &str, (lo, hi): (f64, f64)) -> Result<Spectrum, String> {
    if varies(f) {
        return Err(format!(
            "{what}は場所によって変えられません(波長だけの式にしてください)"
        ));
    }
    Ok(rgb::sampled(|l| at_wavelength(f, l).clamp(lo, hi)))
}

fn at_wavelength(f: &Formula, l: Length) -> f64 {
    f.at(&[0.0, 0.0, 0.0, l.value() * 1e9])
}

fn vector(v: [f64; 3], what: &str) -> Result<Vec3<f64>, String> {
    let v = Vec3::new(v[0], v[1], v[2]);
    if v.norm() > 1e-12 {
        Ok(v.normalized())
    } else {
        Err(format!("{what}の向きが 0 です"))
    }
}

/// Largest value at the samples with some room above.
fn field(f: &Field, samples: &[Vec3<f64>]) -> ScalarField {
    match f.constant() {
        Some(x) => ScalarField::Uniform(x.max(0.0)),
        None => {
            let most = samples
                .iter()
                .map(|p| f.at(&[p.x, p.y, p.z]))
                .fold(0.0, f64::max);
            ScalarField::Formula {
                formula: f.clone(),
                max: most * 1.25,
            }
        }
    }
}

fn squared(f: &Field) -> Result<Grain, String> {
    if let Some(r) = f.constant() {
        return Ok(Grain::even(r.clamp(0.0, 1.0).powi(2)));
    }
    let mut b = Builder::new();
    b.splice(f)?;
    b.push(Op::Const(2.0));
    b.push(Op::Two(Two::Pow));
    Ok(Grain::formula(Arc::new(b.done()?), (0.0, 1.0)))
}

/// GGX width of a roughness; very smooth faces are mirrors.
fn width(roughness: f64) -> f64 {
    if roughness < 0.03 {
        0.0
    } else {
        roughness.min(1.0).powi(2)
    }
}

const ANY: (f64, f64) = (0.0, 1e12);

fn glass(f: &Field) -> Result<Glass, String> {
    let s = spectrum(f, "屈折率", (1.0, 10.0))?;
    Ok(Glass::from_function("own", [0.3, 0.9], move |l| s.eval(l)))
}

impl Look {
    /// Whether light goes through the inside, so that the shape has to be closed.
    pub fn is_solid(&self) -> bool {
        match &self.stuff {
            Stuff::Clear {
                index,
                absorption,
                scattering,
                ..
            } => {
                !(index.constant() == Some(1.0)
                    && [absorption, scattering]
                        .iter()
                        .all(|f| f.constant() == Some(0.0)))
            }
            _ => false,
        }
    }

    /// Surface in the frame of the thing. `samples` are places on it: they tell how large the fields get.
    ///
    /// # Errors
    /// Fails for formulas and combinations that have no meaning for the material.
    pub fn surface(&self, params: &ParamSet, samples: &[Vec3<f64>]) -> Result<Surface, String> {
        let special = |e| Surface::surface(SpectralSurface::Extended(Arc::new(e)));
        let to_local = ToLocal::identity();
        let films = self
            .films
            .iter()
            .map(|l| {
                Ok(FilmLayer {
                    n: spectrum(&l.n, "膜の屈折率", (0.0, 20.0))?,
                    k: spectrum(&l.k, "膜の吸収", (0.0, 20.0))?,
                    thickness: field(&l.thickness, samples),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let bare = films.is_empty();
        let no_films = |what: &str| -> Result<(), String> {
            if bare {
                Ok(())
            } else {
                Err(format!("{what}には膜を重ねられません"))
            }
        };
        let surface = match &self.stuff {
            Stuff::Matte {
                reflectance,
                index,
                roughness,
                ..
            } if !bare => {
                let Some(r) = roughness.constant() else {
                    return Err("膜の下の粗さは場所によって変えられません".into());
                };
                let base = spectrum(reflectance, "膜の下の反射率", (0.0, 0.999))?;
                let n = index.clamp(1.0, 4.0);
                let ground = Glass::from_function("own", [0.3, 0.9], move |_| n);
                special(Extended::Coat(Coat::new(base, ground, films, width(r))?))
            }
            Stuff::Matte {
                reflectance,
                index,
                roughness,
                relief,
                through,
                weave,
            } => {
                let plain = !varies(reflectance);
                let tone = if plain {
                    spectrum(reflectance, "反射率", (0.0, 1.0))?
                } else {
                    rgb::sampled(|_| 0.5)
                };
                let mut r = Real::new(vec![tone], Grain::even(0.0), index.clamp(1.0, 4.0))?;
                r.paint = (!plain).then(|| reflectance.clone());
                r.alpha = squared(roughness)?;
                r.relief = relief
                    .as_ref()
                    .filter(|f| f.constant().is_none())
                    .map(|f| Grain::formula(f.clone(), (f64::NEG_INFINITY, f64::INFINITY)));
                r.through = through.clamp(0.0, 1.0);
                r.weave = *weave;
                special(Extended::Real(r))
            }
            Stuff::Metal {
                n,
                k,
                roughness,
                grooves,
            } => {
                let n = spectrum(n, "金属の n", (0.0, 20.0))?;
                let k = spectrum(k, "金属の k", (0.0, 20.0))?;
                match grooves {
                    Some((pitch, depth, duty, ways)) => {
                        no_films("溝のある面")?;
                        if !(*pitch > 50e-9 && *pitch < 1e-3) {
                            return Err("溝の間隔は 50 nm から 1 mm までです".into());
                        }
                        let grooves = match *ways {
                            Ways::Straight(v) => Grooves::Straight(vector(v, "溝")?),
                            Ways::Circles(v) => Grooves::Circular {
                                center: Vec3::zero(),
                                axis: vector(v, "溝の軸")?,
                            },
                        };
                        special(Extended::Grating(Grating {
                            pitch: *pitch,
                            depth: depth.max(0.0),
                            duty: duty.clamp(0.0, 1.0),
                            grooves,
                            n,
                            k,
                            to_local,
                        }))
                    }
                    None if bare => {
                        Surface::surface(SpectralSurface::conductor(n, k, width(*roughness)))
                    }
                    None => special(Extended::Film(Film {
                        layers: films,
                        backing: Backing::Metal { n, k },
                        alpha: width(*roughness),
                        to_local,
                    })),
                }
            }
            Stuff::Clear {
                index,
                roughness,
                absorption,
                scattering,
                forward,
            } => {
                let s = if bare {
                    Surface::surface(
                        SpectralSurface::dielectric(glass(index)?, width(*roughness))
                            .map_err(|e| e.to_string())?,
                    )
                } else {
                    let inside = if index.constant() == Some(1.0) {
                        None
                    } else {
                        Some(glass(index)?)
                    };
                    special(Extended::Film(Film {
                        layers: films,
                        backing: Backing::Clear {
                            outside: None,
                            inside,
                        },
                        alpha: 0.0,
                        to_local,
                    }))
                };
                let zero = |f: &Field| f.constant() == Some(0.0);
                if zero(absorption) && zero(scattering) {
                    s
                } else {
                    let inside = MediumSpec::new(
                        spectrum(absorption, "中の吸収", ANY)?,
                        spectrum(scattering, "中の散乱", ANY)?,
                        forward.clamp(-0.99, 0.99),
                    );
                    s.with_interior(inside.map_err(|e| e.to_string())?)
                }
            }
            Stuff::Dye {
                reflectance,
                absorption,
                emission,
                yields,
            } => {
                no_films("蛍光の面")?;
                let base = spectrum(reflectance, "蛍光の面の反射率", (0.0, 1.0))?;
                let takes = spectrum(absorption, "色素の吸収", (0.0, 1.0))?;
                // Base and dye share the light.
                let takes = rgb::sampled(|l| takes.eval(l).min(1.0 - base.eval(l)));
                let gives = spectrum(emission, "色素の光", ANY)?;
                special(Extended::Fluorescent(
                    Fluorescent::new(base, takes, gives, yields.clamp(0.0, 1.0)).map_err(|_| {
                        "蛍光には、見える波長での吸収と光の両方が要ります".to_string()
                    })?,
                ))
            }
            Stuff::Back(reflectance, w) => {
                no_films("再帰反射の面")?;
                special(Extended::Retro(Retro {
                    albedo: spectrum(reflectance, "再帰反射の反射率", (0.0, 1.0))?,
                    width: w.clamp(1e-4, 1.0),
                }))
            }
            Stuff::Filter(_) | Stuff::Polarizer(_) | Stuff::Retarder(..) => {
                no_films("光を通すシート")?;
                let kind = match &self.stuff {
                    Stuff::Filter(f) => SheetKind::Filter(spectrum(f, "透過率", (0.0, 1.0))?),
                    Stuff::Polarizer(v) => SheetKind::Polarizer(vector(*v, "偏光板の軸")?),
                    Stuff::Retarder(f, v) => {
                        SheetKind::Retarder(field(f, samples), vector(*v, "位相差板の軸")?)
                    }
                    _ => unreachable!("only sheets get here"),
                };
                special(Extended::Sheet(Sheet { kind, to_local }))
            }
        };
        let surface = match &self.shine {
            Some(f) => {
                // Per metre of wavelength.
                let mut b = Builder::new();
                b.splice(f)?;
                b.push(Op::Const(1e9));
                b.push(Op::Two(Two::Mul));
                let radiance = b.done()?;
                let step = (samples.len() / 64).max(1);
                let (mut sum, mut count) = (0.0, 0.0);
                for p in samples.iter().step_by(step) {
                    for nm in [450.0, 500.0, 550.0, 600.0, 650.0] {
                        sum += radiance.at(&[p.x, p.y, p.z, nm]).max(0.0);
                        count += 1.0;
                    }
                }
                surface.with_shine(Shine {
                    radiance: Arc::new(radiance),
                    // Never nothing: the samples may have missed the bright place.
                    typical: (sum / f64::max(count, 1.0)).max(1.0),
                    to_local,
                })
            }
            None => surface,
        };
        Ok(match &self.heat {
            Some(t) => surface.with_thermal(Thermal {
                temperature: match field(t, samples) {
                    ScalarField::Formula { formula, max } => ScalarField::Formula {
                        formula,
                        max: max.min(20_000.0),
                    },
                    f => f,
                },
                to_local,
                constants: PlanckConstants::from_params(params).map_err(|e| e.to_string())?,
            }),
            None => surface,
        })
    }
}

/// Gas in a box around the origin of its frame.
///
/// Terms: PH-08-026, PH-08-061, PH-08-025
#[derive(Debug, Clone, PartialEq)]
pub struct Gas {
    /// Size of the box, m.
    pub size: [f64; 3],
    /// Cells along the longest side.
    pub cells: usize,
    /// Absorption of place and wavelength, 1/m.
    pub absorption: Field,
    /// Scattering of place and wavelength, 1/m.
    pub scattering: Field,
    /// Mean cosine of the scattering, or the pattern of the smallest particles.
    pub forward: Option<f64>,
    /// Temperature at a place, K: what absorbs also glows.
    pub heat: Option<Field>,
    /// Light that it gives off, of place and wavelength, W m⁻³ sr⁻¹ nm⁻¹.
    pub shine: Option<Field>,
    /// Index minus 1 at a place.
    pub bend: Option<Field>,
}

/// Formula of place and wavelength on a lattice: a sum of products of a lattice and a spectrum.
type Products = Vec<(Vec<f64>, Spectrum)>;

/// Nodes of the wavelength for formulas that do not split into place and wavelength.
const BANDS: usize = 10;

impl Gas {
    fn grid(&self) -> Result<(Vec3<f64>, f64, [usize; 3]), String> {
        let side = self.size.iter().copied().fold(0.0, f64::max);
        if self.size.iter().any(|s| !(s.is_finite() && *s > 0.0)) {
            return Err("気体の箱の大きさは 0 より大きくしてください".into());
        }
        let h = side / self.cells.clamp(2, 256) as f64;
        let dims = self.size.map(|s| (s / h).round().max(1.0) as usize + 1);
        let at = |i: usize| -0.5 * (dims[i] - 1) as f64 * h;
        Ok((Vec3::new(at(0), at(1), at(2)), h, dims))
    }

    fn sampled(&self, f: &Formula, nm: f64) -> Result<Vec<f64>, String> {
        let (o, h, [nx, ny, nz]) = self.grid()?;
        Ok((0..nx * ny * nz)
            .into_par_iter()
            .map(|n| {
                let p = [n % nx, n / nx % ny, n / (nx * ny)].map(|i| i as f64 * h);
                f.at(&[o.x + p[0], o.y + p[1], o.z + p[2], nm]).max(0.0)
            })
            .collect())
    }

    fn lattice(&self, values: Vec<f64>) -> Result<Lattice, String> {
        let (o, h, dims) = self.grid()?;
        Lattice::new(o, Length::new(h), dims, values).map_err(|e| e.to_string())
    }

    fn products(&self, f: &Formula) -> Result<Products, String> {
        let one = |values: Vec<f64>, s: Spectrum| {
            if values.iter().all(|v| *v == 0.0) {
                Vec::new()
            } else {
                vec![(values, s)]
            }
        };
        if !f.uses(3) {
            return Ok(one(self.sampled(f, 550.0)?, rgb::sampled(|_| 1.0)));
        }
        if !varies(f) {
            let (_, _, [nx, ny, nz]) = self.grid()?;
            let s = rgb::sampled(|l| at_wavelength(f, l).max(0.0));
            let lit = s.points().any(|(_, v)| v > 0.0);
            return Ok(one(vec![f64::from(u8::from(lit)); nx * ny * nz], s));
        }
        let step = (LAMBDA_MAX_NM - LAMBDA_MIN_NM) / (BANDS - 1) as f64;
        let nodes: Vec<f64> = (0..BANDS)
            .map(|i| LAMBDA_MIN_NM + step * i as f64)
            .collect();
        let bands = nodes
            .iter()
            .map(|&nm| self.sampled(f, nm))
            .collect::<Result<Vec<_>, _>>()?;
        // The strongest value; if all places have its spectrum, one product is exact.
        let mut most = (0, 0, 0.0);
        for (b, l) in bands.iter().enumerate() {
            for (i, &v) in l.iter().enumerate() {
                if v > most.2 {
                    most = (b, i, v);
                }
            }
        }
        let (b0, i0, v0) = most;
        if v0 == 0.0 {
            return Ok(Vec::new());
        }
        let splits = bands.iter().all(|l| {
            let s = l[i0] / v0;
            l.iter()
                .zip(&bands[b0])
                .all(|(v, a)| (v - a * s).abs() <= 1e-6 * v0)
        });
        if splits {
            let (o, h, [nx, ny, _]) = self.grid()?;
            let p = [i0 % nx, i0 / nx % ny, i0 / (nx * ny)].map(|i| i as f64 * h);
            let s = rgb::sampled(|l| {
                let q = [o.x + p[0], o.y + p[1], o.z + p[2], l.value() * 1e9];
                f.at(&q).max(0.0) / v0
            });
            return Ok(one(bands.into_iter().nth(b0).unwrap_or_default(), s));
        }
        Ok(bands
            .into_iter()
            .zip(nodes)
            .filter(|(l, _)| l.iter().any(|v| *v > 0.0))
            .map(|(l, nm)| {
                let hat = rgb::sampled(|l| (1.0 - (l.value() * 1e9 - nm).abs() / step).max(0.0));
                (l, hat)
            })
            .collect())
    }

    /// Volumes and the bent light of the gas, in its frame.
    ///
    /// # Errors
    /// Fails for a box without a size and an index below 1.
    pub fn build(&self, params: &ParamSet) -> Result<(Vec<Volume>, Option<Bender>), String> {
        let phase = match self.forward {
            Some(g) => Phase::HenyeyGreenstein(
                HenyeyGreenstein::new(g.clamp(-0.99, 0.99)).map_err(|e| e.to_string())?,
            ),
            None => Phase::Rayleigh,
        };
        let none = || rgb::sampled(|_| 0.0);
        let mut parts: Vec<(Vec<f64>, Spectrum, Spectrum)> = self
            .products(&self.absorption)?
            .into_iter()
            .map(|(l, s)| (l, s, none()))
            .collect();
        for (l, s) in self.products(&self.scattering)? {
            // Smoke mostly absorbs and scatters in the same places.
            let ratio = |a: &[f64]| {
                let (i, m) = l
                    .iter()
                    .enumerate()
                    .fold((0, 0.0), |m, (i, &v)| if v > m.1 { (i, v) } else { m });
                let r = m / a[i];
                let fits = |(x, y): (&f64, &f64)| (x * r - y).abs() <= 1e-6 * m;
                (r.is_finite() && a.iter().zip(&l).all(fits)).then_some(r)
            };
            let place = parts
                .iter_mut()
                .filter(|p| p.2.points().all(|(_, v)| v == 0.0))
                .find_map(|p| ratio(&p.0).map(|r| (p, r)));
            match place {
                Some((p, r)) => p.2 = rgb::sampled(|x| s.eval(x) * r),
                None => parts.push((l, none(), s)),
            }
        }
        let heat = match &self.heat {
            Some(t) => {
                let t = self.sampled(t, 550.0)?;
                let t = t.into_iter().map(|t| t.min(50_000.0)).collect();
                let constants = PlanckConstants::from_params(params).map_err(|e| e.to_string())?;
                Some((Arc::new(self.lattice(t)?), constants))
            }
            None => None,
        };
        let mut out = Vec::new();
        for (l, a, s) in parts {
            let glows = a.points().any(|(_, v)| v > 0.0);
            let mut v = Volume::lattice(self.lattice(l)?, a, s, phase.clone())
                .map_err(|e| e.to_string())?;
            if let (Some((t, c)), true) = (&heat, glows) {
                v = v.with_emission(VolumeEmission::Thermal(t.clone(), *c));
            }
            out.push(v);
        }
        if let Some(f) = &self.shine {
            let lights = self.products(f)?;
            if !lights.is_empty() {
                let (_, _, [nx, ny, nz]) = self.grid()?;
                let empty = self.lattice(vec![0.0; nx * ny * nz])?;
                let mut v =
                    Volume::lattice(empty, none(), none(), phase).map_err(|e| e.to_string())?;
                for (l, s) in lights {
                    let s = rgb::sampled(|x| s.eval(x) * 1e9);
                    v = v.with_emission(VolumeEmission::Field(Arc::new(self.lattice(l)?), s));
                }
                out.push(v);
            }
        }
        let bend = match &self.bend {
            Some(f) if f.constant().is_none() => {
                let (o, h, [nx, ny, nz]) = self.grid()?;
                let least = (0..nx * ny * nz)
                    .into_par_iter()
                    .map(|n| {
                        let p = [n % nx, n / nx % ny, n / (nx * ny)].map(|i| i as f64 * h);
                        f.at(&[o.x + p[0], o.y + p[1], o.z + p[2]])
                    })
                    .reduce(|| 0.0, f64::min);
                if least < 0.0 {
                    return Err("気体の屈折率は 1 より小さくできません".into());
                }
                Some(Bender::Index {
                    to_local: ToLocal::identity(),
                    field: Arc::new(self.lattice(self.sampled(f, 550.0)?)?),
                })
            }
            _ => None,
        };
        Ok((out, bend))
    }
}

/// Sun of a sky of one's own: height and direction in degrees, and the share of its light that arrives,
/// over wavelength.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnSun {
    /// Above the horizon.
    pub elevation: f64,
    /// From `+x` towards `+z`.
    pub azimuth: f64,
    /// Transmittance of what lies in between.
    pub through: Field,
}

impl OwnSun {
    /// Transmittance as a spectrum.
    ///
    /// # Errors
    /// Fails if it depends on the direction.
    pub fn spectrum(&self) -> Result<Spectrum, String> {
        spectrum(&self.through, "太陽の光の通りやすさ", (0.0, 1.0))
    }
}

/// Sky as a formula of the direction (`x`, `y`, `z`, a unit vector) and the wavelength.
///
/// Terms: PH-08-085
#[derive(Debug, Clone, PartialEq)]
pub struct OwnSky {
    /// Radiance from there.
    pub radiance: Field,
    /// Sun.
    pub sun: Option<OwnSun>,
}

impl OwnSky {
    /// Light of the sky without the Sun.
    pub fn scene(&self) -> Scene {
        let mut scene = Scene::new(SpectralRadiance::new(0.0));
        let f = &self.radiance;
        if !varies(f) {
            let s = rgb::sampled(|l| at_wavelength(f, l).max(0.0) * 1e9);
            if s.points().any(|(_, v)| v > 0.0) {
                scene.set_environment(s);
            }
            return scene;
        }
        const ROWS: usize = 180;
        const COLUMNS: usize = 360;
        let bands = if f.uses(3) { 24 } else { 2 };
        let nm: Vec<f64> = (0..bands)
            .map(|i| {
                LAMBDA_MIN_NM + (LAMBDA_MAX_NM - LAMBDA_MIN_NM) * i as f64 / (bands - 1) as f64
            })
            .collect();
        let elevations: Vec<f64> = (0..ROWS)
            .map(|j| ((j as f64 + 0.5) / ROWS as f64 - 0.5) * std::f64::consts::PI)
            .collect();
        let azimuths: Vec<f64> = (0..COLUMNS)
            .map(|i| (i as f64 + 0.5) / COLUMNS as f64 * std::f64::consts::TAU)
            .collect();
        let values: Vec<[SpectralRadiance; 3]> = (0..bands * ROWS * COLUMNS)
            .into_par_iter()
            .map(|n| {
                let (i, j, b) = (n % COLUMNS, n / COLUMNS % ROWS, n / (COLUMNS * ROWS));
                let ((se, ce), (sa, ca)) = (elevations[j].sin_cos(), azimuths[i].sin_cos());
                let v = f.at(&[ce * ca, se, ce * sa, nm[b]]).max(0.0) * 1e9;
                [v, 0.0, 0.0].map(SpectralRadiance::new)
            })
            .collect();
        let lambdas: Vec<Length> = nm.iter().map(|x| Length::new(x * 1e-9)).collect();
        scene.set_environment_map(EnvironmentMap::new(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            &lambdas,
            &elevations,
            &azimuths,
            &values,
        ));
        scene
    }
}

/// What a program adds to a document.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Own {
    /// Gases with their frames.
    pub gases: Vec<(DAffine3, Arc<Gas>)>,
    /// Sky in place of the one of the world.
    pub sky: Option<Arc<OwnSky>>,
    /// What gives heat, vapour and smoke to the shared air.
    pub sources: Vec<Source>,
}

/// Map from the world into the frame `at`.
pub fn into_frame(at: &DAffine3) -> ToLocal {
    let map = at.inverse();
    let t = map.translation;
    ToLocal {
        linear: echo_core::math::Mat3::from_rows(map.matrix3.transpose().to_cols_array_2d()),
        translation: Vec3::new(t.x, t.y, t.z),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn number(x: f64) -> Field {
        Arc::new(x.into())
    }

    /// `x + 2` times the wavelength in units of 500 nm, or plus it.
    fn mixed(times: bool) -> Field {
        let mut b = Builder::new();
        b.push(Op::Input(0));
        b.push(Op::Const(2.0));
        b.push(Op::Two(Two::Add));
        b.push(Op::Input(3));
        b.push(Op::Const(500.0));
        b.push(Op::Two(Two::Div));
        b.push(Op::Two(if times { Two::Mul } else { Two::Add }));
        Arc::new(b.done().unwrap())
    }

    fn gas() -> Gas {
        Gas {
            size: [2.0, 1.0, 1.0],
            cells: 8,
            absorption: number(0.0),
            scattering: number(0.0),
            forward: Some(0.0),
            heat: None,
            shine: None,
            bend: None,
        }
    }

    #[test]
    fn fields_of_place_and_wavelength_are_split_into_products() {
        let g = gas();
        for (times, count) in [(true, 1), (false, BANDS)] {
            let f = mixed(times);
            let parts = g.products(&f).unwrap();
            assert_eq!(parts.len(), count);
            let (o, h, _) = g.grid().unwrap();
            for i in [0, 5, 8] {
                for nm in [400.0, 555.0, 700.0] {
                    let l = Length::new(nm * 1e-9);
                    let got: f64 = parts.iter().map(|(v, s)| v[i] * s.eval(l)).sum();
                    let real = f.at(&[o.x + i as f64 * h, o.y, o.z, nm]);
                    assert!((got / real - 1.0).abs() < 2e-3, "{got} {real}");
                }
            }
        }
    }

    #[test]
    fn a_gas_is_one_volume_where_it_absorbs_and_scatters_alike() {
        let params = crate::library::params();
        let mut g = gas();
        assert!(g.build(params).unwrap().0.is_empty());
        g.absorption = mixed(true);
        g.scattering = mixed(true);
        assert_eq!(g.build(params).unwrap().0.len(), 1);
        g.scattering = number(1.0);
        g.shine = Some(mixed(true));
        g.heat = Some(number(1500.0));
        g.bend = Some(mixed(true));
        let (volumes, bend) = g.build(params).unwrap();
        assert_eq!(volumes.len(), 3);
        assert_eq!(volumes.iter().filter(|v| v.is_emissive()).count(), 2);
        assert!(bend.is_some());
    }

    #[test]
    fn what_has_no_meaning_is_refused() {
        let params = crate::library::params();
        let look = |stuff| Look {
            stuff,
            films: Vec::new(),
            shine: None,
            heat: None,
        };
        let metal = |n| Stuff::Metal {
            n,
            k: number(3.0),
            roughness: 0.2,
            grooves: None,
        };
        let at = [Vec3::zero()];
        assert!(look(metal(number(0.2))).surface(params, &at).is_ok());
        assert!(look(metal(mixed(true))).surface(params, &at).is_err());
        let dye = |emission| Stuff::Dye {
            reflectance: number(0.1),
            absorption: number(0.5),
            emission,
            yields: 0.9,
        };
        assert!(look(dye(number(1.0))).surface(params, &at).is_ok());
        assert!(look(dye(number(0.0))).surface(params, &at).is_err());
    }
}
