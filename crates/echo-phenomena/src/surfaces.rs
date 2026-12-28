//! Materials whose look comes from a computed phenomenon. Any body can take them.
//!
//! Terms: PH-08-052, PH-08-032, PH-31-011

use std::sync::Arc;

use echo_atmos::air::{Obstacle, Place, Source};
use echo_body::skin_optics::{bruise, optics::SkinState, sunburn};
use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{
    Area, Energy, Frequency, Length, Quantity, SpectralRadiance, Temperature, Time,
};
use echo_everyday::ageing::rust_layer;
use echo_everyday::cooking::optics::reflectance_infinite;
use echo_light::integrator::extended::surface::{
    Backing, Coat, Film, FilmLayer, Fluorescent, Grating, Grooves, Regolith, Retro, Sheet,
    SheetKind,
};
use echo_light::integrator::extended::{Extended, ScalarField, Thermal, ToLocal};
use echo_light::integrator::{Material, Scattering, SpectralSurface};
use echo_light::volume::MediumSpec;
use echo_optmat::crystals_plasmon::{birefringence, photoelastic, plasmon, rotation};
use echo_optmat::dispersion::Glass;
use echo_optmat::luminescence::photochem::{self, BrightenerOptics};
use echo_optmat::luminescence::quantum_dot::{self, BrusConstants, QuantumDotMaterial};
use echo_optmat::luminescence::{chem, incandescence};
use echo_optmat::regolith::RoloHapkeTable;
use echo_params::ParamSet;
use echo_thermo::equilibrium::oxide::ParabolicOxidation;

use crate::{Cx, Input, flat, input, library, rgb, stuff};

/// Box of the body that gets the material, in the frame of the material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Body {
    /// Lower corner, m.
    pub lo: Vec3<f64>,
    /// Upper corner, m.
    pub hi: Vec3<f64>,
}

/// Material of the list.
pub struct Finish {
    /// Name in scene files.
    pub id: &'static str,
    /// Label.
    pub label: &'static str,
    /// Terms of the glossary.
    pub terms: &'static [&'static str],
    /// What is computed, and what is left out.
    pub about: &'static str,
    /// Inputs.
    pub inputs: &'static [Input],
    /// Whether light goes through, so that the body must be closed.
    pub clear: bool,
    build: fn(&Cx, &Body) -> Result<Material, String>,
}

impl Finish {
    /// Computes the material for `body` at `time` (s).
    ///
    /// # Errors
    /// Fails for an unknown input or outside the range of a model.
    pub fn build(
        &self,
        params: &ParamSet,
        given: &[(String, f64)],
        time: f64,
        body: &Body,
    ) -> Result<Material, String> {
        (self.build)(&Cx::new(params, self.inputs, given, time)?, body)
            .map_err(|e| format!("{}: {e}", self.label))
    }
}

impl Finish {
    /// Heat that a body with this finish gives to the air at `room` °C, for the hot ones. `area` is
    /// its surface (m²) and `length` its size (m).
    ///
    /// # Errors
    /// Fails for an unknown input.
    ///
    /// Terms: PH-06-003, PH-05-029
    pub fn warms(
        &self,
        params: &ParamSet,
        given: &[(String, f64)],
        body: Obstacle,
        (area, length): (f64, f64),
        room: f64,
    ) -> Result<Option<Source>, String> {
        let cx = Cx::new(params, self.inputs, given, 0.0)?;
        Ok(match self.id {
            "hot_steel" | "hot_scale" => Some(crate::air::warm_body(
                body,
                cx.get("temperature"),
                area,
                length,
                room,
            )),
            "filament" => {
                let e = cx.si("optmat.luminescence.tungsten_emissivity")?;
                let power = e * cx.si("const.sigma_SB")? * cx.get("temperature").powi(4);
                Some(Source {
                    place: Place::Around(body),
                    heat: crate::air::LAMP_HEAT * power * cx.get("spread") * area,
                    vapour: 0.0,
                    smoke: [0.0; 2],
                })
            }
            _ => None,
        })
    }
}

/// Everyday materials with the grain, stains and roughness of real ones.
const fn natural(
    id: &'static str,
    label: &'static str,
    about: &'static str,
    inputs: &'static [Input],
    build: fn(&Cx, &Body) -> Result<Material, String>,
) -> Finish {
    Finish {
        id,
        label,
        terms: &["PH-08-007", "PH-19-017"],
        about,
        inputs,
        clear: false,
        build,
    }
}

const GRAIN: Input = input("seed", "模様の種", "1", 1.0, 0.0, 999.0);

fn paint(cx: &Cx) -> [f64; 3] {
    ["red", "green", "blue"].map(|k| cx.get(k))
}

fn seed(cx: &Cx) -> u32 {
    // Each material uses a few numbers after its own.
    16 * cx.count("seed") as u32
}

/// Material by its id.
pub fn find(id: &str) -> Option<&'static Finish> {
    FINISHES.iter().find(|f| f.id == id)
}

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn debug(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

pub(crate) fn special(e: Extended) -> Material {
    Material::surface(SpectralSurface::Extended(Arc::new(e)))
}

/// Metal of the library.
pub(crate) fn metal(id: &str, alpha: f64) -> Result<Material, String> {
    let (n, k) = library::metal(id)?;
    Ok(Material::surface(SpectralSurface::Conductor {
        n,
        k,
        alpha,
        scattering: Scattering::Single,
    }))
}

/// Matte surface with the linear sRGB reflectance.
pub(crate) fn matte(c: [f64; 3]) -> Material {
    Material::lambertian(rgb::reflectance(c))
}

/// Clear body.
pub(crate) fn clear(id: &str) -> Result<Material, String> {
    Ok(glass(library::clear(id)?))
}

fn glass(g: Glass) -> Material {
    Material::surface(SpectralSurface::Dielectric {
        glass: g,
        alpha: 0.0,
        exterior: None,
        scattering: Scattering::Single,
    })
}

/// Clear layer with `films` on a matte ground.
pub(crate) fn coat(
    base: Spectrum,
    index: &str,
    films: Vec<FilmLayer>,
    alpha: f64,
) -> Result<Material, String> {
    let c = Coat::new(base, library::clear(index)?, films, alpha)?;
    Ok(special(Extended::Coat(c)))
}

/// Layer without absorption.
pub(crate) fn layer(n: impl Fn(Length) -> f64, thickness: ScalarField) -> FilmLayer {
    FilmLayer {
        n: rgb::sampled(n),
        k: flat(0.0),
        thickness,
    }
}

/// Index of water with a little soap; the soap changes it by less than 0.001.
pub(crate) fn soapy(thickness: ScalarField) -> Result<FilmLayer, String> {
    let w = library::clear("water")?;
    Ok(layer(
        |l| w.refractive_index(l).unwrap_or(f64::NAN),
        thickness,
    ))
}

/// Bare film in air.
pub(crate) fn bare(layers: Vec<FilmLayer>) -> Material {
    special(Extended::Film(Film {
        layers,
        backing: Backing::Clear {
            outside: None,
            inside: None,
        },
        alpha: 0.0,
        to_local: ToLocal::identity(),
    }))
}

/// Film thickness that grows downwards as the liquid runs off, black at the top.
///
/// A mobile vertical film thins from the top; its lower part keeps the liquid. The profile is the
/// steady balance of weight and viscous drag between rigid faces, `h ∝ √(depth)`.
pub(crate) fn draining(top: f64, height: f64, mean: f64) -> ScalarField {
    // The mean of √x over [0, 1] is 2/3.
    let values: Vec<f64> = (0..=64)
        .map(|i| 1.5 * mean * (f64::from(i) / 64.0).sqrt())
        .collect();
    ScalarField::Axial {
        origin: Vec3::new(0.0, top, 0.0),
        axis: Vec3::new(0.0, -1.0, 0.0),
        step: height.max(1e-6) / 64.0,
        values: values.into(),
    }
}

/// Glow of a body at a uniform or varying temperature.
pub(crate) fn glow(cx: &Cx, temperature: ScalarField) -> Result<Thermal, String> {
    Ok(Thermal {
        temperature,
        to_local: ToLocal::identity(),
        constants: cx.planck()?,
    })
}

/// Peak-normalised Gaussian band as a spectrum, centre and width in nm.
pub(crate) fn band(centre: f64, sigma: f64) -> Spectrum {
    rgb::sampled(|l| (-0.5 * ((l.value() * 1e9 - centre) / sigma).powi(2)).exp())
}

/// Light of a band with the radiance `total` (photons s⁻¹ m⁻² sr⁻¹) as W m⁻² sr⁻¹ m⁻¹.
pub(crate) fn photon_band(
    cx: &Cx,
    total: f64,
    centre: f64,
    sigma: f64,
) -> Result<Spectrum, String> {
    let hc = cx.si("const.h")? * cx.si("const.c")?;
    let norm = 1.0 / (sigma * 1e-9 * (2.0 * std::f64::consts::PI).sqrt());
    let shape = band(centre, sigma);
    Ok(rgb::sampled(|l| {
        total * norm * shape.eval(l) * hc / l.value()
    }))
}

fn soap(cx: &Cx, b: &Body) -> Result<Material, String> {
    let mean = cx.get("thickness") * 1e-9;
    let t = if cx.get("drain") >= 0.5 {
        draining(b.hi.y, b.hi.y - b.lo.y, mean)
    } else {
        ScalarField::Uniform(mean)
    };
    Ok(bare(vec![soapy(t)?]))
}

/// Index of a light mineral or cooking oil, held constant over the band.
pub(crate) const OIL_INDEX: f64 = 1.47;

fn oily_road(cx: &Cx, b: &Body) -> Result<Material, String> {
    let max = cx.get("thickness") * 1e-9;
    let r = 0.5 * (b.hi.x - b.lo.x).max(b.hi.z - b.lo.z);
    // Drop that spreads on water: thick in the middle, parabolic to the edge.
    let values: Vec<f64> = (0..=64)
        .map(|i| max * (1.0 - (f64::from(i) / 64.0).powi(2)))
        .collect();
    let field = ScalarField::Radial {
        center: (b.lo + b.hi) * 0.5,
        axis: Vec3::new(0.0, 1.0, 0.0),
        step: r / 64.0,
        values: values.into(),
    };
    // Reflectance of old asphalt.
    coat(flat(0.08), "water", vec![layer(|_| OIL_INDEX, field)], 0.0)
}

fn varnish(cx: &Cx, _: &Body) -> Result<Material, String> {
    let base = rgb::reflectance([cx.get("red"), cx.get("green"), cx.get("blue")]);
    coat(base, "N-BK7", Vec::new(), cx.get("roughness").powi(2))
}

fn wet(cx: &Cx, _: &Body) -> Result<Material, String> {
    coat(
        library::surface("sand_del2_dry")?,
        "water",
        Vec::new(),
        cx.get("roughness").powi(2),
    )
}

/// Steel with an oxide film of the given thickness field.
pub(crate) fn oxidised(
    id: &str,
    oxide: &str,
    t: ScalarField,
    alpha: f64,
) -> Result<Material, String> {
    let ((n, k), (fn_, fk)) = (library::metal(id)?, library::metal(oxide)?);
    Ok(special(Extended::Film(Film {
        layers: vec![FilmLayer {
            n: fn_,
            k: fk,
            thickness: t,
        }],
        backing: Backing::Metal { n, k },
        alpha,
        to_local: ToLocal::identity(),
    })))
}

/// Oxide on steel after `seconds` at `kelvin`, m.
pub(crate) fn oxide_thickness(cx: &Cx, kelvin: f64, seconds: f64) -> Result<f64, String> {
    // Below 400 °C the oxide grows much more slowly than the parabolic law of hot scale. The two
    // constants are fitted to the usual table of temper colours after one hour: straw at 230 °C
    // and blue at 293 °C, where the film calculation for Fe2O3 on iron shows these colours at 12
    // and 28 nm (table unverified).
    let m = ParabolicOxidation::new(
        1.62e-13,
        63.6e3,
        cx.gas_constant()?,
        cx.si("thermo.equilibrium.tempering_growth_scale")?,
    )
    .map_err(debug)?;
    let k = m.rate_constant(Temperature::new(kelvin)).map_err(debug)?;
    Ok((k * seconds).sqrt())
}

fn tempered(cx: &Cx, b: &Body) -> Result<Material, String> {
    let (cold, hot) = (cx.get("cold"), cx.get("hot"));
    let seconds = 60.0 * cx.get("minutes");
    // Heated at one end: the temperature falls evenly along the body.
    let values = (0..=64)
        .map(|i| {
            let kelvin = 273.15 + cold + (hot - cold) * f64::from(i) / 64.0;
            oxide_thickness(cx, kelvin, seconds)
        })
        .collect::<Result<Vec<f64>, _>>()?;
    let field = ScalarField::Axial {
        origin: b.lo,
        axis: Vec3::new(1.0, 0.0, 0.0),
        step: (b.hi.x - b.lo.x).max(1e-6) / 64.0,
        values: values.into(),
    };
    oxidised("Fe", "Fe2O3", field, cx.get("roughness").powi(2))
}

fn anodised(cx: &Cx, _: &Body) -> Result<Material, String> {
    // The film grows by about 2 nm per volt (Diamanti et al., Corros. Sci. 50, 1866 (2008);
    // unverified).
    let t = 2.0e-9 * cx.get("voltage");
    oxidised(
        "Ti",
        "TiO2",
        ScalarField::Uniform(t),
        cx.get("roughness").powi(2),
    )
}

/// Quarter-wave stack of two indices on glass.
fn stack(cx: &Cx, n: [f64; 2], pairs: usize) -> Result<Material, String> {
    let design = cx.get("wavelength") * 1e-9;
    let mut layers = Vec::new();
    for i in 0..2 * pairs {
        let n = n[i % 2];
        layers.push(layer(move |_| n, ScalarField::Uniform(design / (4.0 * n))));
    }
    Ok(special(Extended::Film(Film {
        layers,
        backing: Backing::Clear {
            outside: None,
            inside: Some(library::clear("N-BK7")?),
        },
        alpha: 0.0,
        to_local: ToLocal::identity(),
    })))
}

fn antireflection(cx: &Cx, _: &Body) -> Result<Material, String> {
    let design = cx.get("wavelength") * 1e-9;
    // MgF2, n = 1.38 (Dodge 1984).
    Ok(special(Extended::Film(Film {
        layers: vec![layer(|_| 1.38, ScalarField::Uniform(design / (4.0 * 1.38)))],
        backing: Backing::Clear {
            outside: None,
            inside: Some(library::clear("N-BK7")?),
        },
        alpha: 0.0,
        to_local: ToLocal::identity(),
    })))
}

fn dichroic(cx: &Cx, _: &Body) -> Result<Material, String> {
    // TiO2 and SiO2 films, indices near 550 nm.
    stack(cx, [2.35, 1.46], cx.count("pairs"))
}

/// Index of chitin: `1.517 + 8800 nm²/λ²` (Leertouwer, Wilts & Stavenga 2011).
fn chitin(l: Length) -> f64 {
    1.517 + 8800.0e-18 / (l.value() * l.value())
}

fn morpho(cx: &Cx, _: &Body) -> Result<Material, String> {
    let (solid, gap) = (cx.get("lamella") * 1e-9, cx.get("gap") * 1e-9);
    let mut layers = Vec::new();
    for _ in 0..cx.count("pairs") {
        layers.push(layer(chitin, ScalarField::Uniform(solid)));
        layers.push(layer(|_| 1.0, ScalarField::Uniform(gap)));
    }
    Ok(special(Extended::Film(Film {
        layers,
        // Chitin with melanin below takes what goes through (k of about 0.06, Vukusic et al.
        // 1999).
        backing: Backing::Metal {
            n: rgb::sampled(chitin),
            k: flat(0.06),
        },
        alpha: cx.get("roughness").powi(2),
        to_local: ToLocal::identity(),
    })))
}

/// Aluminium with grooves.
pub(crate) fn grating(pitch: f64, depth: f64, grooves: Grooves) -> Result<Material, String> {
    let (n, k) = library::metal("Al")?;
    Ok(special(Extended::Grating(Grating {
        pitch,
        depth,
        duty: 0.35,
        grooves,
        n,
        k,
        to_local: ToLocal::identity(),
    })))
}

fn hologram(cx: &Cx, _: &Body) -> Result<Material, String> {
    grating(
        cx.get("pitch") * 1e-6,
        cx.get("depth") * 1e-9,
        Grooves::Straight(Vec3::new(1.0, 0.0, 0.0)),
    )
}

/// Dye on a white ground; absorption and emission are Gaussian bands (nm).
pub(crate) fn dye(
    base: f64,
    absorption: (f64, f64, f64),
    emission: (f64, f64),
    quantum_yield: f64,
) -> Result<Material, String> {
    let (peak, centre, sigma) = absorption;
    let a = band(centre, sigma);
    let taken = move |l: Length| peak * a.eval(l);
    let f = Fluorescent::new(
        rgb::sampled(|l| base * (1.0 - taken(l))),
        rgb::sampled(&taken),
        band(emission.0, emission.1),
        quantum_yield,
    )?;
    Ok(special(Extended::Fluorescent(f)))
}

fn highlighter(cx: &Cx, _: &Body) -> Result<Material, String> {
    // Fluorescein: absorption 490 nm, emission 515 nm (Lakowicz, Principles of Fluorescence
    // Spectroscopy).
    let strength = 1.0 - 10f64.powf(-cx.get("absorbance"));
    let gain = cx.si("optmat.luminescence.fluorescence_quantum_yield")?;
    dye(0.85, (strength, 485.0, 22.0), (520.0, 18.0), gain)
}

fn brightened(cx: &Cx, _: &Body) -> Result<Material, String> {
    let o = BrightenerOptics::new(
        cx.get("absorbance"),
        cx.si("optmat.luminescence.brightener_quantum_yield")?,
        cx.param("optmat.luminescence.brightener_emission_peak")?,
    )
    .map_err(debug)?;
    let base = 0.85;
    let f = Fluorescent::new(
        rgb::sampled(|l| base * (1.0 - o.absorption_fraction(l.value() * 1e9))),
        rgb::sampled(|l| o.absorption_fraction(l.value() * 1e9)),
        rgb::sampled(|l| o.emission_density_nm(l.value() * 1e9) * 1e9),
        o.quantum_yield,
    )?;
    Ok(special(Extended::Fluorescent(f)))
}

fn quantum_dots(cx: &Cx, _: &Body) -> Result<Material, String> {
    let m = QuantumDotMaterial {
        band_gap: cx.param::<Energy>("optmat.luminescence.qd_bandgap")?,
        electron_mass_ratio: 0.13,
        hole_mass_ratio: 0.45,
        dielectric: 10.2,
    };
    let c = BrusConstants::from_params(cx.params).map_err(text)?;
    let radius = Length::new(cx.get("radius") * 1e-9);
    let nm: Vec<f64> = (0..=94).map(|i| 360.0 + 5.0 * f64::from(i)).collect();
    let spread = cx.si("optmat.luminescence.qd_size_dispersion")?;
    let e = quantum_dot::emission_spectrum(radius, spread, &m, &c, &nm).map_err(debug)?;
    let peak = quantum_dot::peak_wavelength(radius, &m, &c).map_err(debug)?;
    let points: Vec<(f64, f64)> = nm.iter().copied().zip(e).collect();
    // Dots absorb everything above their gap, more towards the blue.
    let edge = peak.value() * 1e9 - 15.0;
    let taken = move |l: Length| {
        let x = l.value() * 1e9;
        0.8 / (1.0 + ((x - edge) / 10.0).exp())
    };
    let f = Fluorescent::new(
        rgb::sampled(|l| 0.7 * (1.0 - taken(l) / 0.8)),
        rgb::sampled(taken),
        crate::spectrum(&points)?,
        cx.si("optmat.luminescence.emitter_quantum_yield")?,
    )?;
    Ok(special(Extended::Fluorescent(f)))
}

fn glow_stick(cx: &Cx, b: &Body) -> Result<Material, String> {
    let hours = cx.get("hours") + cx.time / 3600.0;
    let c0 = cx.si("optmat.luminescence.chem_initial_concentration")?;
    let k = cx.si("optmat.luminescence.chem_rate_constant")? * GLOW_STICK_SLOWDOWN;
    let y = cx.si("optmat.luminescence.chem_quantum_yield")?;
    let e = chem::integrate_chemiluminescence(c0, k, y, Time::new((hours * 3600.0).max(1e-3)), 400)
        .map_err(debug)?;
    let c = e.concentration.last().map_or(c0, |c| c.1);
    let rate = chem::chemiluminescence_photon_rate(c, k, y).map_err(debug)?;
    // The liquid does not absorb its own light: photons made in the volume leave through the
    // surface, `4 V / (4 π A) · rate` for a radiance that is the same in all directions.
    let s = b.hi - b.lo;
    let volume = s.x * s.y * s.z;
    let area = 2.0 * (s.x * s.y + s.y * s.z + s.z * s.x);
    let radiance = rate * volume / (area * std::f64::consts::PI);
    let light = photon_band(cx, radiance, cx.get("wavelength"), 22.0)?;
    Ok(matte([0.6, 0.65, 0.6]).with_emission_spectrum(light))
}

/// The rate constant of `params/` describes a flash in a beaker. Buffered glow-stick liquid reacts
/// about a hundred times slower, so that it lasts for hours.
const GLOW_STICK_SLOWDOWN: f64 = 0.01;

fn retro(cx: &Cx, _: &Body) -> Result<Material, String> {
    Ok(special(Extended::Retro(Retro {
        albedo: flat(cx.get("reflectance")),
        width: cx.si("light.appearance.retro_lobe_width")?,
    })))
}

/// Photometric parameters of the Moon.
pub(crate) fn moon_table() -> Result<Arc<RoloHapkeTable>, String> {
    let t = include_str!("../../../data/optics/regolith/hapke_moon_rolo.toml");
    Ok(Arc::new(RoloHapkeTable::from_toml_str(t).map_err(text)?))
}

fn regolith(_: &Cx, _: &Body) -> Result<Material, String> {
    Ok(special(Extended::Regolith(Regolith {
        table: moon_table()?,
    })))
}

fn hot(cx: &Cx, _: &Body) -> Result<Material, String> {
    let field = ScalarField::Uniform(cx.get("temperature") + 273.15);
    Ok(metal("Fe", 0.3)?.with_thermal(glow(cx, field)?))
}

fn scale_covered(cx: &Cx, _: &Body) -> Result<Material, String> {
    // Black oxide scale: grey, so that the glow is close to that of a black body.
    let field = ScalarField::Uniform(cx.get("temperature") + 273.15);
    Ok(Material::lambertian(flat(1.0 - cx.get("emissivity"))).with_thermal(glow(cx, field)?))
}

pub(crate) fn sheet_of(kind: SheetKind) -> Material {
    special(Extended::Sheet(Sheet {
        kind,
        to_local: ToLocal::identity(),
    }))
}

fn polarizer(cx: &Cx, _: &Body) -> Result<Material, String> {
    let (s, c) = cx.get("angle").to_radians().sin_cos();
    Ok(sheet_of(SheetKind::Polarizer(Vec3::new(c, s, 0.0))))
}

fn wave_plate(cx: &Cx, _: &Body) -> Result<Material, String> {
    let (s, c) = cx.get("angle").to_radians().sin_cos();
    // Optical path difference: birefringence times thickness.
    let dn = birefringence::index_difference(1.0 + cx.get("birefringence"), 1.0).map_err(debug)?;
    let path = dn.abs() * cx.get("thickness") * 1e-6;
    Ok(sheet_of(SheetKind::Retarder(
        ScalarField::Uniform(path),
        Vec3::new(c, s, 0.0),
    )))
}

fn stressed(cx: &Cx, b: &Body) -> Result<Material, String> {
    // Bar in pure bending in its plane: the stress grows evenly from the neutral line.
    let c = cx.si("optmat.crystals.photoelastic_coefficient")?;
    let thick = cx.get("thickness") * 1e-3;
    let top = cx.get("stress") * 1e6;
    let h = b.hi.y - b.lo.y;
    let (w, half) = (Length::new(thick), 0.5 * h);
    let moment = photoelastic::moment_for_edge_stress(top, w, Length::new(h)).map_err(debug)?;
    let values = (0..=64)
        .map(|i| {
            let y = Length::new(-half + h * f64::from(i) / 64.0);
            let s = photoelastic::bending_stress(moment, w, Length::new(h), y).map_err(debug)?;
            let dn = photoelastic::stress_optic_delta_n(c, s, 0.0).map_err(debug)?;
            Ok(dn.abs() * thick)
        })
        .collect::<Result<Vec<f64>, String>>()?;
    Ok(sheet_of(SheetKind::Retarder(
        ScalarField::Axial {
            origin: b.lo,
            axis: Vec3::new(0.0, 1.0, 0.0),
            step: h / 64.0,
            values: values.into(),
        },
        Vec3::new(1.0, 0.0, 0.0),
    )))
}

fn sugar(cx: &Cx, _: &Body) -> Result<Material, String> {
    let at_d = cx.si("optmat.crystals.specific_rotation")?
        * cx.get("concentration")
        * cx.get("length")
        * 1e-2;
    Ok(sheet_of(SheetKind::Rotator(rgb::sampled(|l| {
        at_d * rotation::sucrose_rotatory_dispersion(l).unwrap_or(f64::NAN)
    }))))
}

fn photochromic(cx: &Cx, _: &Body) -> Result<Material, String> {
    let f = photochem::photochromic_forward_rate(
        cx.si("optmat.luminescence.photochromic_forward_rate")?,
        cx.get("ultraviolet"),
    )
    .map_err(debug)?;
    let back = photochem::arrhenius_rate(
        cx.param::<Frequency>("optmat.luminescence.photochromic_prefactor")?,
        cx.param::<Energy>("optmat.luminescence.photochromic_activation_energy")?,
        Temperature::new(cx.get("temperature") + 273.15),
        cx.si("const.k_B")?,
    )
    .map_err(debug)?;
    let dark = photochem::photochromic_steady_state(f, back).map_err(debug)?;
    // Fully dark lenses pass a sixth of the light, grey-brown.
    let b = band(560.0, 90.0);
    Ok(sheet_of(SheetKind::Filter(rgb::sampled(|l| {
        0.92 * 10f64.powf(-0.85 * dark * (0.35 + 0.65 * b.eval(l)))
    }))))
}

pub(crate) fn with_medium(
    id: &str,
    a: impl Fn(Length) -> f64,
    s: impl Fn(Length) -> f64,
    g: f64,
) -> Result<Material, String> {
    let m = MediumSpec::new(rgb::sampled(a), rgb::sampled(s), g).map_err(debug)?;
    Ok(clear(id)?.with_interior(m))
}

fn ruby_glass(cx: &Cx, _: &Body) -> Result<Material, String> {
    // Gold spheres much smaller than the wavelength, in glass.
    let radius = Length::new(cx.get("radius") * 1e-9);
    let number = cx.get("ppm") * 1e-6 / (4.0 / 3.0 * std::f64::consts::PI * radius.value().powi(3));
    let (n, k) = library::metal("Au")?;
    let c = |l: Length| -> [f64; 2] {
        let (n, k) = (n.eval(l), k.eval(l));
        let eps = echo_core::math::complex::Complex64::new(n * n - k * k, 2.0 * n * k);
        plasmon::quasistatic_cross_sections(radius, l, eps, 1.52 * 1.52)
            .map_or([f64::NAN; 2], |(_, s, a): (Area, Area, Area)| {
                [a.value() * number, s.value() * number]
            })
    };
    with_medium("N-BK7", |l| c(l)[0], |l| c(l)[1], 0.0)
}

fn opalescent(cx: &Cx, _: &Body) -> Result<Material, String> {
    // Droplets of milk fat or milky glass far below the wavelength: `λ⁻⁴`.
    let s = cx.get("scattering");
    with_medium("water", |_| 0.0, |l| s * (550e-9 / l.value()).powi(4), 0.0)
}

fn milk(cx: &Cx, _: &Body) -> Result<Material, String> {
    // Reduced scattering of whole milk 2.55, 3.21, 3.77 /mm in the red, green and blue, absorption
    // 0.0011, 0.0024, 0.014 /mm (Jensen et al., SIGGRAPH 2001).
    let share = cx.get("share");
    let s = |l: Length| {
        let x = l.value() * 1e9;
        1000.0 * share * (3.21 * (550.0 / x).powf(1.0))
    };
    let a = |l: Length| {
        let x = l.value() * 1e9;
        1000.0 * share * 0.0024 * ((550.0 - x) / 60.0).exp().min(8.0)
    };
    with_medium("water", a, s, 0.0)
}

fn dyed_water(cx: &Cx, _: &Body) -> Result<Material, String> {
    // Copper(II) sulphate: broad band in the near infrared, ε = 12 L/(mol cm) at 810 nm.
    let c = cx.get("concentration") * 1000.0;
    let b = band(810.0, 85.0);
    with_medium(
        "water",
        |l| std::f64::consts::LN_10 * 1.2 * c * b.eval(l),
        |_| 0.0,
        0.0,
    )
}

fn skin(cx: &Cx, _: &Body) -> Result<Material, String> {
    let mut s = SkinState::resting();
    s.melanin = cx.get("melanin");
    let blood = cx.get("blood") / 0.03 * cx.si("body.skin.perfusion.scale")?;
    s.oxy_hemoglobin *= blood;
    s.deoxy_hemoglobin *= blood;
    // Sunburn: blood in the skin rises with the dose above the threshold.
    let e = sunburn::erythemal_irradiance(cx.get("uv_index"));
    let dose = sunburn::erythema_dose(e, Time::new(3600.0 * cx.get("sun_hours")));
    let level = sunburn::erythema_level(dose, 250.0 * cx.si("body.skin.erythema.threshold.scale")?);
    s.oxy_hemoglobin += 0.03 * level.min(3.0);
    let days = cx.get("bruise_days");
    if days >= 0.0 {
        let t = Time::new(86_400.0 * days);
        // Rates of the bruise lab.
        let rate = |days: f64| 1.0 / (days * 86_400.0);
        let part =
            bruise::stage_fractions([1.0, 0.0, 0.0, 0.0], [rate(2.0), rate(3.0), rate(4.0)], t);
        let extra = 0.075 * (-rate(10.0) * t.value()).exp();
        s.oxy_hemoglobin += extra * part[0];
        s.deoxy_hemoglobin += extra * part[1];
        s.biliverdin += 3.0 * extra * part[2];
        s.bilirubin += 3.0 * extra * part[3];
    }
    let base = rgb::sampled(|l| s.reflectance(l.value() * 1e9).clamp(0.0, 1.0));
    // The outer face of the horn layer reflects like glass of a similar index, roughly.
    coat(base, "N-BK7", Vec::new(), 0.12)
}

fn toast(cx: &Cx, _: &Body) -> Result<Material, String> {
    let kelvin = 273.15 + cx.get("temperature");
    let seconds = 60.0 * cx.get("minutes");
    // Rates of the cooking lab: half-way after `minutes` at `at`, with an activation energy.
    let gas = cx.gas_constant()?;
    let scale = cx.si("everyday.food.browning_rate_scale")?;
    let done = |minutes: f64, at: f64, energy: f64| {
        let k = scale * std::f64::consts::LN_2 / (60.0 * minutes)
            * (energy / gas * (1.0 / at - 1.0 / kelvin)).exp();
        1.0 - (-k * seconds).exp()
    };
    let (m, c) = (done(12.0, 423.15, 1.2e5), done(5.0, 473.15, 1.8e5));
    Ok(Material::lambertian(rgb::sampled(|l| {
        let blue = ((560.0 - l.value() * 1e9) / 90.0).exp();
        reflectance_infinite(Quantity::new(0.02 * blue + 1.6 * m * blue + 14.0 * c))
            .map_or(f64::NAN, |r| r.value())
    })))
}

fn rusty(cx: &Cx, _: &Body) -> Result<Material, String> {
    let t = rust_layer::rust_thickness(
        Quantity::new(0.1),
        Quantity::new(6.4),
        Quantity::new(0.055_845),
        Quantity::new(7874.0),
        Quantity::new(1.0e-11),
        Quantity::new(0.25),
        2,
        Time::new(cx.get("days") * 86_400.0),
    )
    .map_err(debug)?
    .value();
    // Thin rust lets the steel show; a layer of 20 µm hides it.
    let cover = 1.0 - (-t / 20e-6).exp();
    let (n, k) = library::metal("Fe")?;
    let (rn, rk) = library::metal("Fe2O3")?;
    Ok(Material::lambertian(rgb::sampled(|l| {
        let (n, k) = (n.eval(l), k.eval(l));
        let steel = ((n - 1.0).powi(2) + k * k) / ((n + 1.0).powi(2) + k * k);
        // Kubelka-Munk powder of haematite grains of about 1 µm: the absorption over the
        // scattering is the path in a grain times 4πk/λ.
        let x = 4.0 * std::f64::consts::PI * rk.eval(l) / l.value() * 1.0e-6;
        let grain = 0.5 * x * rn.eval(l).recip();
        let powder = reflectance_infinite(Quantity::new(grain)).map_or(0.0, |r| r.value());
        steel * (1.0 - cover) + powder * cover
    })))
}

fn faded(cx: &Cx, _: &Body) -> Result<Material, String> {
    // Red dye: a first-order loss with the light dose; Kubelka-Munk layer.
    let rate = photochem::bleaching_rate(
        cx.param("optmat.luminescence.bleach_cross_section")?,
        cx.si("optmat.luminescence.bleach_fluence_rate")?,
        cx.si("optmat.luminescence.bleach_quantum_yield")?,
    )
    .map_err(debug)?;
    let left = (-rate.value() * 3600.0 * cx.get("sun_hours")).exp();
    let b = band(500.0, 45.0);
    let base = reflectance_ratio(0.88);
    Ok(Material::lambertian(rgb::sampled(|l| {
        reflectance_infinite(Quantity::new(base + 6.0 * left * b.eval(l)))
            .map_or(f64::NAN, |r| r.value())
    })))
}

/// `K/S` of a thick layer of reflectance `r`.
fn reflectance_ratio(r: f64) -> f64 {
    (1.0 - r).powi(2) / (2.0 * r)
}

fn lamp(cx: &Cx, _: &Body) -> Result<Material, String> {
    let t = Temperature::new(cx.get("temperature"));
    let c = cx.planck()?;
    let e = cx.si("optmat.luminescence.tungsten_emissivity")?;
    let dim = cx.get("spread");
    let light = rgb::sampled(|l| {
        dim * incandescence::graybody_spectral_radiance(&c, l, t, e)
            .map_or(0.0, SpectralRadiance::value)
    });
    Ok(matte([0.8, 0.8, 0.8]).with_emission_spectrum(light))
}

/// Roughness slider.
const ROUGH: Input = input("roughness", "粗さ", "1", 0.15, 0.0, 1.0);

/// The list, in display order.
pub static FINISHES: &[Finish] = &[
    Finish {
        id: "soap_film",
        label: "シャボン膜",
        terms: &["PH-08-052", "PH-08-092", "PH-05-045"],
        about: "石けん水の膜の両面で反射した光の干渉。上ほど薄く、流れ落ちた分だけ下が厚い",
        inputs: &[
            input("thickness", "平均の厚さ", "nm", 420.0, 5.0, 2000.0),
            input("drain", "重力で流れる（0 か 1）", "1", 1.0, 0.0, 1.0),
        ],
        clear: true,
        build: soap,
    },
    Finish {
        id: "oily_road",
        label: "油の浮いた濡れた路面",
        terms: &["PH-08-052"],
        about: "水の層に浮く油膜の干渉。中央が厚く、縁で 0 になる",
        inputs: &[input("thickness", "中央の厚さ", "nm", 900.0, 50.0, 3000.0)],
        clear: false,
        build: oily_road,
    },
    Finish {
        id: "varnish",
        label: "ニス・釉薬",
        terms: &["PH-08-078"],
        about: "透明な層の表と裏の反射。層の中の往復も計算する",
        inputs: &[
            input("red", "下地 赤", "1", 0.45, 0.0, 1.0),
            input("green", "下地 緑", "1", 0.2, 0.0, 1.0),
            input("blue", "下地 青", "1", 0.08, 0.0, 1.0),
            input("roughness", "粗さ", "1", 0.0, 0.0, 1.0),
        ],
        clear: false,
        build: varnish,
    },
    Finish {
        id: "wet_sand",
        label: "濡れた砂",
        terms: &["PH-08-089"],
        about: "乾いた砂の実測反射率に水の膜をかける。膜の中の全反射で暗くなる",
        inputs: &[ROUGH],
        clear: false,
        build: wet,
    },
    Finish {
        id: "tempered_steel",
        label: "焼き戻し色の鋼",
        terms: &["PH-06-062", "PH-08-052"],
        about: "加熱で伸びる酸化膜の干渉色。x 方向に温度が変わる",
        inputs: &[
            input("cold", "冷たい端", "°C", 150.0, 20.0, 450.0),
            input("hot", "熱い端", "°C", 340.0, 20.0, 450.0),
            input("minutes", "加熱時間", "分", 60.0, 0.1, 600.0),
            ROUGH,
        ],
        clear: false,
        build: tempered,
    },
    Finish {
        id: "anodised_titanium",
        label: "陽極酸化チタン",
        terms: &["PH-08-052", "PH-08-091"],
        about: "電圧に比例する厚さの酸化チタン膜の干渉色",
        inputs: &[input("voltage", "電圧", "V", 25.0, 0.0, 120.0), ROUGH],
        clear: false,
        build: anodised,
    },
    Finish {
        id: "coated_lens",
        label: "反射防止膜つきガラス",
        terms: &["PH-08-031", "PH-08-052"],
        about: "四分の一波長の MgF2 膜。残る反射は紫がかる",
        inputs: &[input("wavelength", "設計波長", "nm", 550.0, 380.0, 780.0)],
        clear: true,
        build: antireflection,
    },
    Finish {
        id: "dichroic",
        label: "ダイクロイックガラス",
        terms: &["PH-08-077", "PH-08-091"],
        about: "屈折率の違う膜の重なり。反射と透過で色が違い、見る角度で変わる",
        inputs: &[
            input("wavelength", "設計波長", "nm", 550.0, 380.0, 780.0),
            input("pairs", "層の組数", "1", 5.0, 1.0, 12.0),
        ],
        clear: true,
        build: dichroic,
    },
    Finish {
        id: "morpho",
        label: "モルフォ蝶の構造色",
        terms: &["PH-08-091", "PH-08-092"],
        about: "キチンと空気の層の干渉。鱗粉ごとの向きのばらつきは粗さで表す",
        inputs: &[
            input("lamella", "キチンの厚さ", "nm", 65.0, 20.0, 200.0),
            input("gap", "空気の厚さ", "nm", 130.0, 20.0, 300.0),
            input("pairs", "層の組数", "1", 6.0, 1.0, 10.0),
            input("roughness", "粗さ", "1", 0.5, 0.0, 1.0),
        ],
        clear: false,
        build: morpho,
    },
    Finish {
        id: "diffraction_foil",
        label: "回折シール",
        terms: &["PH-08-032"],
        about: "金属の細い溝による回折。溝は x 方向に並ぶ",
        inputs: &[
            input("pitch", "溝の間隔", "µm", 1.2, 0.5, 5.0),
            input("depth", "溝の深さ", "nm", 130.0, 10.0, 400.0),
        ],
        clear: false,
        build: hologram,
    },
    Finish {
        id: "highlighter",
        label: "蛍光色素",
        terms: &["PH-08-061"],
        about: "青い光を吸って緑の光を出す。白い紙より明るく見える波長がある",
        inputs: &[input("absorbance", "吸光度", "1", 1.0, 0.0, 3.0)],
        clear: false,
        build: highlighter,
    },
    Finish {
        id: "brightener",
        label: "蛍光増白した布",
        terms: &["PH-08-117"],
        about: "紫外線を吸って青を足す。360 nm より短い波長は描画の範囲外なので効果は小さめに出る",
        inputs: &[input("absorbance", "吸光度", "1", 0.5, 0.0, 3.0)],
        clear: false,
        build: brightened,
    },
    Finish {
        id: "quantum_dots",
        label: "量子ドット",
        terms: &["PH-08-102", "PH-22-009"],
        about: "粒の半径で発光色が決まる（ブラスの式）",
        inputs: &[input("radius", "粒の半径", "nm", 3.0, 1.8, 5.0)],
        clear: false,
        build: quantum_dots,
    },
    Finish {
        id: "glow_stick",
        label: "ケミカルライト",
        terms: &["PH-08-063"],
        about: "反応で出る光。反応が進むと暗くなる。自分の光の吸収は扱わない",
        inputs: &[
            input("hours", "折ってからの時間", "時間", 0.5, 0.0, 24.0),
            input("wavelength", "色素の波長", "nm", 515.0, 420.0, 660.0),
        ],
        clear: false,
        build: glow_stick,
    },
    Finish {
        id: "retroreflector",
        label: "再帰反射シート",
        terms: &["PH-08-082"],
        about: "光が来た向きへ返る。光源のそばから見ると明るい",
        inputs: &[input("reflectance", "反射率", "1", 0.6, 0.0, 1.0)],
        clear: false,
        build: retro,
    },
    Finish {
        id: "moon_dust",
        label: "月の砂",
        terms: &["PH-08-007", "PH-18-053"],
        about: "ハプケのモデル（ROLO の係数）。太陽を背にすると急に明るくなる",
        inputs: &[],
        clear: false,
        build: regolith,
    },
    Finish {
        id: "hot_steel",
        label: "赤熱した金属",
        terms: &["PH-08-058", "PH-06-004"],
        about: "熱放射。放射率は光学定数から決まる（キルヒホッフの法則）",
        inputs: &[input("temperature", "温度", "°C", 1000.0, 20.0, 3300.0)],
        clear: false,
        build: hot,
    },
    Finish {
        id: "hot_scale",
        label: "赤熱した黒い物体",
        terms: &["PH-08-059"],
        about: "酸化膜や炭のように黒い物の熱放射",
        inputs: &[
            input("temperature", "温度", "°C", 900.0, 20.0, 3300.0),
            input("emissivity", "放射率", "1", 0.85, 0.05, 1.0),
        ],
        clear: false,
        build: scale_covered,
    },
    Finish {
        id: "filament",
        label: "白熱する灯り",
        terms: &["PH-08-060"],
        about: "タングステンの温度の光。電球の表面全体に広がった明るさにする",
        inputs: &[
            input(
                "temperature",
                "フィラメントの温度",
                "K",
                2700.0,
                800.0,
                3600.0,
            ),
            input(
                "spread",
                "フィラメントの面積の割合",
                "1",
                0.002,
                0.000_01,
                1.0,
            ),
        ],
        clear: false,
        build: lamp,
    },
    Finish {
        id: "polarizer",
        label: "偏光板",
        terms: &["PH-08-033"],
        about: "xy 面に置く板。角度は x 軸から",
        inputs: &[input("angle", "透過軸の角度", "°", 0.0, -90.0, 90.0)],
        clear: true,
        build: polarizer,
    },
    Finish {
        id: "tape",
        label: "複屈折フィルム（セロハン）",
        terms: &["PH-08-034"],
        about: "2 枚の偏光板の間に置くと色がつく",
        inputs: &[
            input("birefringence", "複屈折", "1", 0.009, 0.0, 0.2),
            input("thickness", "厚さ", "µm", 60.0, 0.1, 500.0),
            input("angle", "軸の角度", "°", 45.0, -90.0, 90.0),
        ],
        clear: true,
        build: wave_plate,
    },
    Finish {
        id: "bent_plastic",
        label: "曲げた透明樹脂（光弾性）",
        terms: &["PH-08-099"],
        about: "曲げの応力による複屈折。y が梁の高さ。偏光板で挟んで見る",
        inputs: &[
            input("stress", "縁の応力", "MPa", 8.0, 0.0, 60.0),
            input("thickness", "厚さ", "mm", 6.0, 0.5, 30.0),
        ],
        clear: true,
        build: stressed,
    },
    Finish {
        id: "sugar_water",
        label: "砂糖水（旋光）",
        terms: &["PH-08-035"],
        about: "偏光の向きを波長ごとに違う角度だけ回す。偏光板で挟んで見る",
        inputs: &[
            input("concentration", "濃度", "kg/m³", 400.0, 0.0, 1300.0),
            input("length", "光が通る長さ", "cm", 20.0, 0.1, 100.0),
        ],
        clear: true,
        build: sugar,
    },
    Finish {
        id: "photochromic",
        label: "調光レンズ",
        terms: &["PH-08-098"],
        about: "紫外線で濃くなり、熱で戻る。温かいと薄い",
        inputs: &[
            input("ultraviolet", "紫外線", "W/m²", 30.0, 0.0, 60.0),
            input("temperature", "温度", "°C", 20.0, -20.0, 50.0),
        ],
        clear: true,
        build: photochromic,
    },
    Finish {
        id: "ruby_glass",
        label: "金コロイドのガラス",
        terms: &["PH-08-101"],
        about: "金の粒の表面プラズモン共鳴。緑を吸って赤く見える",
        inputs: &[
            input("radius", "粒の半径", "nm", 10.0, 2.0, 25.0),
            input("ppm", "金の体積の割合", "ppm", 2.0, 0.0, 50.0),
        ],
        clear: true,
        build: ruby_glass,
    },
    Finish {
        id: "opalescent",
        label: "薄く濁った水（チンダル）",
        terms: &["PH-08-013"],
        about: "波長より小さい粒の散乱。横からは青く、透かすと橙",
        inputs: &[input(
            "scattering",
            "散乱係数（550 nm）",
            "1/m",
            8.0,
            0.0,
            200.0,
        )],
        clear: true,
        build: opalescent,
    },
    Finish {
        id: "milk",
        label: "牛乳",
        terms: &["PH-08-021", "PH-08-090"],
        about: "多重散乱する液体。薄めた割合で変わる",
        inputs: &[input("share", "牛乳の割合", "1", 0.05, 0.0, 1.0)],
        clear: true,
        build: milk,
    },
    Finish {
        id: "copper_sulphate",
        label: "硫酸銅の水溶液",
        terms: &["PH-08-093"],
        about: "ランベルト・ベールの法則。厚い所ほど青が濃い",
        inputs: &[input("concentration", "濃度", "mol/L", 0.3, 0.0, 1.4)],
        clear: true,
        build: dyed_water,
    },
    Finish {
        id: "skin",
        label: "肌",
        terms: &["PH-15-017", "PH-15-034", "PH-15-038", "PH-15-039"],
        about: "メラニンと血液の吸収で決まる反射率。日焼けとあざの色の変化も計算する",
        inputs: &[
            input("melanin", "メラニン（標準 1）", "1", 1.0, 0.1, 10.0),
            input("blood", "血液の割合", "1", 0.03, 0.0, 0.15),
            input("uv_index", "UV 指数", "1", 6.0, 0.0, 14.0),
            input("sun_hours", "日に当たった時間", "時間", 0.0, 0.0, 8.0),
            input(
                "bruise_days",
                "あざの日数（-1: なし）",
                "日",
                -1.0,
                -1.0,
                21.0,
            ),
        ],
        clear: false,
        build: skin,
    },
    Finish {
        id: "toast",
        label: "焼いたパン",
        terms: &["PH-27-004", "PH-27-007"],
        about: "メイラード反応と焦げの進み方で色が決まる",
        inputs: &[
            input("temperature", "温度", "°C", 180.0, 20.0, 300.0),
            input("minutes", "時間", "分", 4.0, 0.0, 60.0),
        ],
        clear: false,
        build: toast,
    },
    Finish {
        id: "rust",
        label: "錆びた鉄",
        terms: &["PH-27-017", "PH-11-028"],
        about: "酸素の拡散で決まる錆の厚さ。赤鉄鉱の粉として色を出す",
        inputs: &[input("days", "日数", "日", 120.0, 0.0, 3650.0)],
        clear: false,
        build: rusty,
    },
    Finish {
        id: "faded_paint",
        label: "日に焼けた赤い塗料",
        terms: &["PH-27-018", "PH-08-097"],
        about: "光で色素が一次反応で減る",
        inputs: &[input(
            "sun_hours",
            "日に当たった時間",
            "時間",
            0.0,
            0.0,
            20_000.0,
        )],
        clear: false,
        build: faded,
    },
    natural(
        "oak",
        "木材（楢）",
        "年輪、繊維、導管。木目は x の向き。つやはニスの量",
        &[input("varnish", "つや", "1", 0.4, 0.0, 1.0), GRAIN],
        |cx, _| stuff::oak(cx.get("varnish"), seed(cx)),
    ),
    natural(
        "walnut",
        "木材（胡桃）",
        "暗い心材。木目は x の向き",
        &[input("varnish", "つや", "1", 0.5, 0.0, 1.0), GRAIN],
        |cx, _| stuff::walnut(cx.get("varnish"), seed(cx)),
    ),
    natural(
        "pine",
        "木材（松）",
        "明るい木。木目は x の向き",
        &[input("varnish", "つや", "1", 0.2, 0.0, 1.0), GRAIN],
        |cx, _| stuff::pine(cx.get("varnish"), seed(cx)),
    ),
    natural(
        "bark",
        "樹皮",
        "縦の割れ目と地衣のむら。割れ目は y の向き",
        &[GRAIN],
        |cx, _| stuff::bark(seed(cx)),
    ),
    natural(
        "concrete",
        "コンクリート",
        "むら、気泡、細かいひび",
        &[GRAIN],
        |cx, _| stuff::concrete(seed(cx)),
    ),
    natural(
        "plaster",
        "漆喰・塗り壁",
        "こてのうねりと砂の粒",
        &[
            input("red", "赤", "1", 0.72, 0.0, 1.0),
            input("green", "緑", "1", 0.7, 0.0, 1.0),
            input("blue", "青", "1", 0.65, 0.0, 1.0),
            GRAIN,
        ],
        |cx, _| stuff::plaster(paint(cx), seed(cx)),
    ),
    natural(
        "bricks",
        "煉瓦の壁",
        "一つずつ色の違う煉瓦と目地",
        &[GRAIN],
        |cx, _| stuff::bricks(seed(cx)),
    ),
    natural(
        "asphalt",
        "アスファルト",
        "すり減って見える石と、間の黒い結合材",
        &[GRAIN],
        |cx, _| stuff::asphalt(seed(cx)),
    ),
    natural(
        "soil",
        "土",
        "粒の大きさの違う土。湿ると暗くなり、つやが出る",
        &[input("wet", "湿り", "1", 0.2, 0.0, 1.0), GRAIN],
        |cx, _| stuff::soil(cx.get("wet"), seed(cx)),
    ),
    natural(
        "sand",
        "乾いた砂",
        "測定した砂の色と、0.5 mm の粒",
        &[GRAIN],
        |cx, _| stuff::sand("sand_del2_dry", seed(cx)),
    ),
    natural(
        "stone",
        "風化した石",
        "測定した石灰岩の色。ひび、地衣類の染み",
        &[GRAIN],
        |cx, _| stuff::stone("rock_limestone", seed(cx)),
    ),
    natural(
        "turf",
        "遠くから見た草地",
        "草の葉を一本ずつは描かない。近くで見る草地は「場所」の草地を使う",
        &[GRAIN],
        |cx, _| stuff::turf(seed(cx)),
    ),
    natural(
        "countryside",
        "遠くから見た森と草原",
        "数百 m のまだらから木 1 本までのむら。数 km 先の地面に使う",
        &[GRAIN],
        |cx, _| stuff::hillside(seed(cx)),
    ),
    natural(
        "snow",
        "積もった雪",
        "測定した融けかけの雪の色と、ゆるい起伏",
        &[GRAIN],
        |cx, _| stuff::snow(seed(cx)),
    ),
    natural(
        "cloth",
        "平織りの布",
        "縦糸と横糸の起伏。布は x と z の面にあるとする",
        &[
            input("red", "赤", "1", 0.74, 0.0, 1.0),
            input("green", "緑", "1", 0.71, 0.0, 1.0),
            input("blue", "青", "1", 0.64, 0.0, 1.0),
            input("pitch", "糸 2 本の間隔", "mm", 1.2, 0.1, 20.0),
            GRAIN,
        ],
        |cx, _| stuff::linen(paint(cx), cx.get("pitch") * 1e-3, seed(cx)),
    ),
    natural(
        "sheer",
        "レースのカーテン",
        "織り目を抜ける光と、繊維で広がる光に分ける。厚みのない面に付ける",
        &[
            input("red", "赤", "1", 0.93, 0.0, 1.0),
            input("green", "緑", "1", 0.93, 0.0, 1.0),
            input("blue", "青", "1", 0.91, 0.0, 1.0),
            input("open", "織り目のすき間", "%", 24.0, 0.0, 90.0),
            GRAIN,
        ],
        |cx, _| stuff::sheer(paint(cx), cx.get("open") * 1e-2, seed(cx)),
    ),
    natural(
        "upholstery",
        "厚手の布",
        "太い糸と短い毛羽。x と y の面に模様がある",
        &[
            input("red", "赤", "1", 0.42, 0.0, 1.0),
            input("green", "緑", "1", 0.4, 0.0, 1.0),
            input("blue", "青", "1", 0.36, 0.0, 1.0),
            GRAIN,
        ],
        |cx, _| stuff::upholstery(paint(cx), seed(cx)),
    ),
    natural(
        "fleece",
        "毛布・起毛した布",
        "毛羽が光を散らし、縁が明るく見える",
        &[
            input("red", "赤", "1", 0.62, 0.0, 1.0),
            input("green", "緑", "1", 0.6, 0.0, 1.0),
            input("blue", "青", "1", 0.54, 0.0, 1.0),
            GRAIN,
        ],
        |cx, _| stuff::fleece(paint(cx), seed(cx)),
    ),
    natural(
        "velvet",
        "ビロード",
        "立った毛の側面が、斜めから見ると光る",
        &[
            input("red", "赤", "1", 0.3, 0.0, 1.0),
            input("green", "緑", "1", 0.05, 0.0, 1.0),
            input("blue", "青", "1", 0.07, 0.0, 1.0),
            GRAIN,
        ],
        |cx, _| stuff::velvet(paint(cx), seed(cx)),
    ),
    natural(
        "glazed",
        "釉薬・塗装",
        "わずかに波打つ滑らかな面",
        &[
            input("red", "赤", "1", 0.7, 0.0, 1.0),
            input("green", "緑", "1", 0.7, 0.0, 1.0),
            input("blue", "青", "1", 0.68, 0.0, 1.0),
            input("roughness", "粗さ", "1", 0.08, 0.02, 0.7),
            GRAIN,
        ],
        |cx, _| stuff::glaze(paint(cx), cx.get("roughness"), seed(cx)),
    ),
];
