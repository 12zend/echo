//! Phenomena as objects of a 3D scene.
//!
//! The domain crates compute what happens; this crate turns the result into geometry, surfaces and
//! density fields that the path tracer of `echo-light` renders. Scene files (`echo render`) and
//! ECHO Studio use the same catalogue, so an entry works in both.
//!
//! An entry has inputs with real default values. Constants and material data come from `params/`, so
//! counterfactual values reach the picture. Entries live in a frame of their own: metres, `y` up,
//! standing on `y = 0`.
//!
//! [`surfaces`] is the companion list of materials (soap film, varnish, glowing iron, ...), which can
//! be put on any shape.
//!
//! Terms: PH-08-001, PH-31-011

mod fields;
mod gas;
mod phases;
mod shapes;

pub mod air;
pub mod gallery;
pub mod library;
pub mod rgb;
pub mod surfaces;

mod fire;
mod light;

use std::sync::Arc;

use echo_core::math::{Mat3, Vec3};
use echo_core::spectral::Spectrum;
use echo_core::units::Length;
use echo_light::geometry::{Mesh, Shape, Sphere, TriangleMesh};
use echo_light::integrator::extended::{Bender, ToLocal, Volume};
use echo_light::integrator::{Primitive, PrimitiveShape};
use echo_optmat::emission::planck::PlanckConstants;
use echo_params::{ParamQuantity, ParamSet};

/// Number that the user can set, in the unit shown.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Input {
    /// Key in scene files.
    pub key: &'static str,
    /// Label.
    pub label: &'static str,
    /// Unit of the value.
    pub unit: &'static str,
    /// Real default.
    pub default: f64,
    /// Smallest value.
    pub min: f64,
    /// Largest value.
    pub max: f64,
}

/// Shorthand for the tables.
pub(crate) const fn input(
    key: &'static str,
    label: &'static str,
    unit: &'static str,
    default: f64,
    min: f64,
    max: f64,
) -> Input {
    Input {
        key,
        label,
        unit,
        default,
        min,
        max,
    }
}

/// Section of the catalogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    /// Films, dyes, polarization, lasers.
    Light,
    /// Flames, embers, hot bodies.
    Fire,
    /// Smoke, clouds, rain, storms.
    Air,
    /// Waves, drops, ice.
    Water,
    /// Falling, swinging, breaking bodies, cloth, grains.
    Matter,
    /// Land, dunes, lava.
    Earth,
    /// Discharges, magnets.
    Electric,
    /// Patterns that grow.
    Pattern,
    /// Stars, planets, black holes.
    Space,
    /// Plants, skin.
    Life,
}

impl Group {
    /// All sections in display order.
    pub const ALL: [Self; 10] = [
        Self::Light,
        Self::Fire,
        Self::Air,
        Self::Water,
        Self::Matter,
        Self::Earth,
        Self::Electric,
        Self::Pattern,
        Self::Space,
        Self::Life,
    ];

    /// Label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Light => "光",
            Self::Fire => "火と熱",
            Self::Air => "空気と雲",
            Self::Water => "水と氷",
            Self::Matter => "物体の動きと破壊",
            Self::Earth => "大地",
            Self::Electric => "電気と磁気",
            Self::Pattern => "成長と模様",
            Self::Space => "宇宙",
            Self::Life => "生き物",
        }
    }
}

/// Entry of the catalogue.
pub struct Phenomenon {
    /// Name in scene files.
    pub id: &'static str,
    /// Label.
    pub label: &'static str,
    /// Section.
    pub group: Group,
    /// Terms of the glossary.
    pub terms: &'static [&'static str],
    /// What is computed, and what is left out.
    pub about: &'static str,
    /// Inputs.
    pub inputs: &'static [Input],
    /// Length of the course of events in seconds, for entries that change with time.
    pub duration: Option<f64>,
    /// Camera and light that show it well.
    pub view: gallery::View,
    build: fn(&Cx) -> Result<Parts, String>,
}

/// What an entry is built from.
pub struct Cx<'a> {
    /// Parameters of the world.
    pub params: &'a ParamSet,
    /// Inputs of the entry.
    inputs: &'static [Input],
    values: Vec<f64>,
    /// Time since the start, s.
    pub time: f64,
}

impl<'a> Cx<'a> {
    /// `given` replaces defaults; values are limited to the range of the input.
    pub(crate) fn new(
        params: &'a ParamSet,
        inputs: &'static [Input],
        given: &[(String, f64)],
        time: f64,
    ) -> Result<Self, String> {
        let mut values: Vec<f64> = inputs.iter().map(|i| i.default).collect();
        for (key, value) in given {
            let i = inputs.iter().position(|i| i.key == key).ok_or_else(|| {
                let known: Vec<&str> = inputs.iter().map(|i| i.key).collect();
                format!("入力 `{key}` はない（使えるもの: {}）", known.join(", "))
            })?;
            if !value.is_finite() {
                return Err(format!("入力 `{key}` が数でない"));
            }
            values[i] = value.clamp(inputs[i].min, inputs[i].max);
        }
        Ok(Self {
            params,
            inputs,
            values,
            time,
        })
    }

    /// Value of an input.
    pub(crate) fn get(&self, key: &str) -> f64 {
        let i = self
            .inputs
            .iter()
            .position(|i| i.key == key)
            .unwrap_or_else(|| panic!("the entry has no input `{key}`"));
        self.values[i]
    }

    /// Input that counts.
    pub(crate) fn count(&self, key: &str) -> usize {
        self.get(key).round().max(0.0) as usize
    }

    /// Parameter of the world.
    pub(crate) fn param<Q: ParamQuantity>(&self, id: &str) -> Result<Q, String> {
        self.params.get(id).map_err(|e| e.to_string())
    }

    /// Parameter of the world in SI units.
    pub(crate) fn si(&self, id: &str) -> Result<f64, String> {
        self.params.si_value(id).map_err(|e| e.to_string())
    }

    /// Molar gas constant, J mol⁻¹ K⁻¹.
    pub(crate) fn gas_constant(&self) -> Result<f64, String> {
        Ok(self.si("const.k_B")? * self.si("const.N_A")?)
    }

    /// Constants of Planck's law.
    pub(crate) fn planck(&self) -> Result<PlanckConstants, String> {
        PlanckConstants::from_params(self.params).map_err(|e| e.to_string())
    }
}

/// Things to add to a scene.
#[derive(Debug, Clone, Default)]
pub struct Parts {
    /// Surfaces.
    pub primitives: Vec<Primitive>,
    /// Density fields.
    pub volumes: Vec<Volume>,
    /// Regions with curved light paths.
    pub benders: Vec<Bender>,
}

impl From<Vec<Primitive>> for Parts {
    fn from(primitives: Vec<Primitive>) -> Self {
        Self {
            primitives,
            ..Self::default()
        }
    }
}

/// Position, rotation and scale of an entry in the scene.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement {
    /// Where the origin of the entry goes, m.
    pub position: Vec3<f64>,
    /// Rotation matrix.
    pub rotation: Mat3<f64>,
    /// Scale of a model. Clouds and gases keep their optical depth and flames their brightness;
    /// films, grooves and drops keep their real size.
    pub scale: f64,
}

impl Default for Placement {
    fn default() -> Self {
        Self {
            position: Vec3::zero(),
            rotation: Mat3::identity(),
            scale: 1.0,
        }
    }
}

impl Placement {
    /// World point of a point of the entry.
    pub fn point(&self, p: Vec3<f64>) -> Vec3<f64> {
        self.rotation.mul_vec(p) * self.scale + self.position
    }

    /// Map from the world into the entry.
    pub fn to_local(&self) -> ToLocal {
        let r = self.rotation.transpose();
        let linear = r * Mat3::from_rows([
            [1.0 / self.scale, 0.0, 0.0],
            [0.0, 1.0 / self.scale, 0.0],
            [0.0, 0.0, 1.0 / self.scale],
        ]);
        ToLocal {
            linear,
            translation: -linear.mul_vec(self.position),
        }
    }
}

impl Parts {
    /// Moves the parts into the scene.
    ///
    /// # Errors
    /// Fails for a scale that is not positive.
    ///
    /// Terms: PH-08-002
    pub fn placed(self, at: &Placement) -> Result<Self, String> {
        if *at == Placement::default() {
            return Ok(self);
        }
        if !(at.scale > 0.0 && at.scale.is_finite()) {
            return Err("倍率は正の数にする".into());
        }
        let map = at.to_local();
        let mut meshes: Vec<(Arc<Mesh>, Arc<Mesh>)> = Vec::new();
        let mut primitives = Vec::with_capacity(self.primitives.len());
        for mut p in self.primitives {
            p.shape = match p.shape {
                PrimitiveShape::Mesh(m) => {
                    let known = meshes.iter().find(|k| Arc::ptr_eq(&k.0, &m));
                    PrimitiveShape::Mesh(match known {
                        Some(k) => k.1.clone(),
                        None => {
                            let t = m.mesh();
                            let moved = TriangleMesh::new(
                                t.vertices.iter().map(|&x| at.point(x)).collect(),
                                t.triangles.clone(),
                            )
                            .map_err(|e| format!("{e:?}"))?;
                            let moved = Arc::new(Mesh::new(moved));
                            meshes.push((m, moved.clone()));
                            moved
                        }
                    })
                }
                PrimitiveShape::Analytic(Shape::Sphere(s)) => {
                    Shape::Sphere(Sphere::new(at.point(s.center), s.radius * at.scale)).into()
                }
                PrimitiveShape::Analytic(_) => {
                    return Err("この形は動かせない（カタログの誤り）".into());
                }
            };
            p.material = p.material.placed(&map);
            primitives.push(p);
        }
        Ok(Self {
            primitives,
            volumes: self
                .volumes
                .into_iter()
                .map(|v| v.placed(&map).thinned(1.0 / at.scale))
                .collect(),
            benders: self.benders.into_iter().map(|b| b.placed(&map)).collect(),
        })
    }

    /// Adds everything to a scene.
    pub fn add_to(self, scene: &mut echo_light::integrator::Scene) {
        self.primitives.into_iter().for_each(|p| scene.push(p));
        self.volumes.into_iter().for_each(|v| scene.add_volume(v));
        self.benders.into_iter().for_each(|b| scene.add_bender(b));
    }
}

impl Phenomenon {
    /// Computes the entry at `time` (s) with the inputs `given` (key and value in the unit of the
    /// input); the others keep their defaults.
    ///
    /// # Errors
    /// Fails for an unknown input or outside the range of a model.
    pub fn build(
        &self,
        params: &ParamSet,
        given: &[(String, f64)],
        time: f64,
    ) -> Result<Parts, String> {
        (self.build)(&Cx::new(params, self.inputs, given, time)?)
            .map_err(|e| format!("{}: {e}", self.label))
    }
}

/// The catalogue, in display order within each group.
pub fn catalogue() -> &'static [&'static [Phenomenon]] {
    static ALL: [&[Phenomenon]; 3] = [light::ENTRIES, fire::ENTRIES, air::ENTRIES];
    &ALL
}

/// All entries.
pub fn entries() -> impl Iterator<Item = &'static Phenomenon> {
    catalogue().iter().copied().flatten()
}

/// Entry by its id.
pub fn find(id: &str) -> Option<&'static Phenomenon> {
    entries().find(|p| p.id == id)
}

/// Spectrum from values at wavelengths in nm.
pub(crate) fn spectrum(points: &[(f64, f64)]) -> Result<Spectrum, String> {
    let p: Vec<(Length, f64)> = points
        .iter()
        .map(|&(nm, v)| (Length::new(nm * 1e-9), v))
        .collect();
    Spectrum::new(&p).map_err(|e| e.to_string())
}

/// The same value at every wavelength.
pub(crate) fn flat(v: f64) -> Spectrum {
    rgb::sampled(|_| v)
}
