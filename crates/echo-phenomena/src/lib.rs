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
pub mod screen;
pub mod sounds;
pub mod surfaces;

mod apparatus;
mod beakers;
mod bench;
mod bodies;
mod breakage;
mod burning;
mod cells;
mod complexity;
mod cosmos;
mod currents;
mod depths;
mod electric;
mod fire;
mod flows;
mod globe;
mod ground;
mod heat;
mod home;
mod ice;
mod illusions;
mod kitchen;
mod light;
mod living;
mod matter;
mod mechanics;
mod metals;
mod nature;
mod particles;
mod places;
mod sky;
mod space;
mod splash;
mod streams;
mod stuff;
mod terrain;
mod water;
mod waves;
mod weather;

use std::sync::Arc;

use echo_atmos::air::{Obstacle, Place, Source};
use echo_core::math::{Mat3, Vec3};
use echo_core::spectral::Spectrum;
use echo_core::units::Length;
use echo_light::geometry::{Herd, HerdCopy, Mesh, Shape, Sphere, TriangleMesh};
use echo_light::integrator::extended::{Bender, ToLocal, Volume};
use echo_light::integrator::{Portal, Primitive, PrimitiveShape};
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
    /// Rooms and landscapes to put things in.
    Place,
}

impl Group {
    /// All sections in display order.
    pub const ALL: [Self; 11] = [
        Self::Place,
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
            Self::Place => "場所",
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
    /// Which inputs the user has set.
    given: Vec<bool>,
    /// Time since the start, s.
    pub time: f64,
    /// Air that the whole scene shares, seen from the entry. Without it an entry that needs air
    /// moves its own.
    air: Option<air::Setup>,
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
        let mut set = vec![false; inputs.len()];
        for (key, value) in given {
            let i = inputs.iter().position(|i| i.key == key).ok_or_else(|| {
                let known: Vec<&str> = inputs.iter().map(|i| i.key).collect();
                format!("入力 `{key}` はない（使えるもの: {}）", known.join(", "))
            })?;
            if !value.is_finite() {
                return Err(format!("入力 `{key}` が数でない"));
            }
            values[i] = value.clamp(inputs[i].min, inputs[i].max);
            set[i] = true;
        }
        Ok(Self {
            params,
            inputs,
            values,
            given: set,
            time,
            air: None,
        })
    }

    fn position(&self, key: &str) -> usize {
        self.inputs
            .iter()
            .position(|i| i.key == key)
            .unwrap_or_else(|| panic!("the entry has no input `{key}`"))
    }

    /// Value of an input.
    pub(crate) fn get(&self, key: &str) -> f64 {
        self.values[self.position(key)]
    }

    /// Input that describes the air. The air of the scene, when there is one, replaces it.
    ///
    /// # Errors
    /// Fails when both are given.
    pub(crate) fn of_air(
        &self,
        key: &str,
        shared: impl Fn(&air::Setup) -> f64,
    ) -> Result<f64, String> {
        let i = self.position(key);
        match &self.air {
            None => Ok(self.values[i]),
            Some(_) if self.given[i] => Err(format!(
                "入力 `{key}` は場面全体の空気（[air]）が決めるので、ここでは指定できない"
            )),
            Some(a) => Ok(shared(a)),
        }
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
    /// Windows, for finding the light of the sky.
    pub portals: Vec<Portal>,
    /// Heat, vapour and smoke that the entry gives to the air of the scene.
    pub sources: Vec<Source>,
    /// Bodies that the air flows around.
    pub obstacles: Vec<Obstacle>,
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

    /// The same for a direction with a length.
    fn vector(&self, d: Vec3<f64>) -> Vec3<f64> {
        self.rotation.mul_vec(d) * self.scale
    }

    /// Body of the entry in the scene.
    fn obstacle(&self, o: &Obstacle) -> Obstacle {
        let p = |a: [f64; 3]| {
            let q = self.point(Vec3::new(a[0], a[1], a[2]));
            [q.x, q.y, q.z]
        };
        let d = |a: [f64; 3]| {
            let q = self.vector(Vec3::new(a[0], a[1], a[2]));
            [q.x, q.y, q.z]
        };
        match *o {
            Obstacle::Ball(c, r) => Obstacle::Ball(p(c), r * self.scale),
            Obstacle::Can(foot, up, r) => Obstacle::Can(p(foot), d(up), r * self.scale),
            Obstacle::Sheet(c, edges) => Obstacle::Sheet(p(c), edges.map(d)),
            Obstacle::Triangle(c, edges) => Obstacle::Triangle(p(c), edges.map(d)),
            Obstacle::Turned(c, axes) => Obstacle::Turned(p(c), axes.map(d)),
            Obstacle::Box(lo, hi) => {
                let half: [f64; 3] = std::array::from_fn(|k| 0.5 * (hi[k] - lo[k]));
                let axis = |k: usize| std::array::from_fn(|j| if j == k { half[k] } else { 0.0 });
                Obstacle::Turned(p(o.middle()), [0, 1, 2].map(|k| d(axis(k))))
            }
        }
    }

    /// Source of the entry in the scene. A model of another size gives as much as makes its plume
    /// a scaled copy (Froude): heat goes with the length to 5/2, and the smoke keeps its optical
    /// depth. A column stays upright.
    fn source(&self, s: &Source) -> Source {
        let k = self.scale;
        let place = match s.place {
            Place::Around(o) => Place::Around(self.obstacle(&o)),
            Place::Column { radius, height, .. } => {
                let m = s.place.middle();
                let m = self.point(Vec3::new(m[0], m[1], m[2]));
                Place::Column {
                    foot: [m.x, m.y - 0.5 * height * k, m.z],
                    radius: radius * k,
                    height: height * k,
                }
            }
        };
        Source {
            place,
            heat: s.heat * k.powf(2.5),
            vapour: s.vapour * k.powf(2.5),
            smoke: s.smoke.map(|x| x * k.powf(1.5)),
        }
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
                            let moved = match &t.normals {
                                Some(n) => moved
                                    .with_normals(
                                        n.iter().map(|n| at.rotation.mul_vec(*n)).collect(),
                                    )
                                    .map_err(|e| format!("{e:?}"))?,
                                None => moved,
                            };
                            let moved = Arc::new(Mesh::new(moved));
                            meshes.push((m, moved.clone()));
                            moved
                        }
                    })
                }
                PrimitiveShape::Many(h) => Herd::new(
                    h.meshes().to_vec(),
                    h.copies()
                        .iter()
                        .map(|c| HerdCopy {
                            mesh: c.mesh,
                            rotation: at.rotation * c.rotation,
                            scale: at.scale * c.scale,
                            position: at.point(c.position),
                        })
                        .collect(),
                )
                .into(),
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
            portals: self
                .portals
                .iter()
                .map(|w| Portal::new(at.point(w.origin), at.vector(w.edge_u), at.vector(w.edge_v)))
                .collect(),
            sources: self.sources.iter().map(|s| at.source(s)).collect(),
            obstacles: self.obstacles.iter().map(|o| at.obstacle(o)).collect(),
        })
    }

    /// Adds everything that can be seen to a scene. `sources` and `obstacles` are for
    /// [`air::Setup::share`].
    pub fn add_to(self, scene: &mut echo_light::integrator::Scene) {
        self.primitives.into_iter().for_each(|p| scene.push(p));
        self.volumes.into_iter().for_each(|v| scene.add_volume(v));
        self.benders.into_iter().for_each(|b| scene.add_bender(b));
        self.portals.into_iter().for_each(|w| scene.add_portal(w));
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
        self.build_in(params, given, time, None)
    }

    /// The same in the air of a scene, placed at `at`. The entry then moves no air of its own but
    /// tells what it gives to the air: [`Parts::sources`] and [`Parts::obstacles`]. Its inputs for
    /// wind, temperature and the like come from the air.
    ///
    /// # Errors
    /// Like [`Phenomenon::build`], and for inputs that the air decides.
    pub fn build_in(
        &self,
        params: &ParamSet,
        given: &[(String, f64)],
        time: f64,
        shared: Option<(&air::Setup, &Placement)>,
    ) -> Result<Parts, String> {
        let mut cx = Cx::new(params, self.inputs, given, time)?;
        cx.air = shared.map(|(a, at)| a.seen_from(at));
        (self.build)(&cx).map_err(|e| format!("{}: {e}", self.label))
    }
}

/// The catalogue, in display order within each group.
pub fn catalogue() -> &'static [&'static [Phenomenon]] {
    static ALL: [&[Phenomenon]; 38] = [
        places::ENTRIES,
        home::ENTRIES,
        light::ENTRIES,
        fire::ENTRIES,
        air::ENTRIES,
        weather::ENTRIES,
        water::ENTRIES,
        ice::ENTRIES,
        flows::ENTRIES,
        matter::ENTRIES,
        ground::ENTRIES,
        electric::ENTRIES,
        nature::ENTRIES,
        space::ENTRIES,
        splash::ENTRIES,
        breakage::ENTRIES,
        sky::ENTRIES,
        terrain::ENTRIES,
        kitchen::ENTRIES,
        mechanics::ENTRIES,
        waves::ENTRIES,
        particles::ENTRIES,
        bench::ENTRIES,
        living::ENTRIES,
        cosmos::ENTRIES,
        burning::ENTRIES,
        currents::ENTRIES,
        complexity::ENTRIES,
        globe::ENTRIES,
        heat::ENTRIES,
        metals::ENTRIES,
        beakers::ENTRIES,
        streams::ENTRIES,
        apparatus::ENTRIES,
        bodies::ENTRIES,
        cells::ENTRIES,
        illusions::ENTRIES,
        depths::ENTRIES,
    ];
    &ALL
}

/// Surroundings that the modules give for their entries.
pub(crate) fn settings() -> impl Iterator<Item = &'static (&'static str, gallery::Setting)> {
    [
        splash::SETTINGS,
        breakage::SETTINGS,
        sky::SETTINGS,
        terrain::SETTINGS,
        kitchen::SETTINGS,
        mechanics::SETTINGS,
        waves::SETTINGS,
        particles::SETTINGS,
        bench::SETTINGS,
        living::SETTINGS,
        cosmos::SETTINGS,
        burning::SETTINGS,
        currents::SETTINGS,
        complexity::SETTINGS,
        globe::SETTINGS,
        heat::SETTINGS,
        metals::SETTINGS,
        beakers::SETTINGS,
        streams::SETTINGS,
        apparatus::SETTINGS,
        bodies::SETTINGS,
        cells::SETTINGS,
        illusions::SETTINGS,
        depths::SETTINGS,
    ]
    .into_iter()
    .flatten()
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
