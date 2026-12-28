//! The scene that a program builds: things with names, their materials and bodies, the sky and the camera.
//!
//! Every frame it becomes a [`Document`] of echo-studio, which the renderer of echo draws. Shapes, materials,
//! gases and skies come from formulas of the program; there is no list to choose from.
//!
//! Terms: PH-01-039

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use echo_atmos::air::{Place, Source};
use echo_core::formula::{Builder, Formula, Op, Table, Two};
use echo_core::math::Vec3;
use echo_core::units::{Acceleration, Density};
use echo_light::integrator::extended::surface::Weave;
use echo_params::ParamSet;
use echo_phenomena::library;
use echo_studio::doc::{
    Air, BaseColor, Camera, Changes, ClearKind, Develop, Document, EmissionColor, EmissionSpec,
    Exposure, ImageData, Material, MeshData, Object, ObjectKind, Part, Scalar, Sky, Tone,
    Transform,
};
use echo_studio::own::{Gas, Layer, Look, OwnSky, OwnSun, Stuff, Ways};
use glam::{DMat3, DQuat, DVec3};

use crate::calc::Args;
use crate::data::{self, NM};
use crate::menus::GROUND;
use crate::physics::{self, Around, Body, FLOOR, Hull, Tie};
use crate::program::{AssetKind, Project};
use crate::shapes;
use crate::value::Value;

type Field = Arc<Formula>;
type Done = Result<(), String>;

/// Shape with its materials.
#[derive(Debug, Clone)]
struct Model {
    parts: Vec<(Arc<MeshData>, usize)>,
    materials: Vec<Material>,
    images: Vec<ImageData>,
    /// Corners of the box around it.
    bounds: [DVec3; 2],
    /// Material of the program, in place of those that it came with.
    look: Option<Arc<Look>>,
}

impl Model {
    fn of(mesh: Arc<MeshData>) -> Self {
        let bounds = mesh.bounds().unwrap_or_default().map(|p| p.as_dvec3());
        let look = Arc::new(plain(0.6));
        let mut m = Self {
            parts: vec![(mesh, 0)],
            materials: Vec::new(),
            images: Vec::new(),
            bounds,
            look: None,
        };
        m.wear(look);
        m
    }

    /// Some places on it, at most about `n`.
    fn samples(&self, n: usize) -> Vec<DVec3> {
        let points = || self.parts.iter().flat_map(|p| &p.0.positions);
        let step = points().count().div_ceil(n).max(1);
        points()
            .step_by(step)
            .map(|p| glam::Vec3::from(*p).as_dvec3())
            .collect()
    }

    fn wear(&mut self, look: Arc<Look>) {
        self.materials = vec![preview(&look, &self.samples(8))];
        self.images.clear();
        self.parts.iter_mut().for_each(|p| p.1 = 0);
        self.look = Some(look);
    }

    fn closed(&self) -> bool {
        self.parts.iter().all(|p| p.0.is_closed())
    }

    /// Volume (m³) and surface (m²) at a scale.
    fn measure(&self, scale: DVec3) -> (f64, f64) {
        let mut out = (0.0, 0.0);
        for (mesh, _) in &self.parts {
            for t in &mesh.triangles {
                let [a, b, c] =
                    t.map(|i| glam::Vec3::from(mesh.positions[i as usize]).as_dvec3() * scale);
                out.0 += a.dot(b.cross(c)) / 6.0;
                out.1 += 0.5 * (b - a).cross(c - a).length();
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
enum Kind {
    Model(Model),
    Gas(Arc<Gas>),
    /// Upright cylinder of air that gets heat (W), vapour (kg/s) and smoke (m²/s): radius and height first.
    Source {
        radius: f64,
        height: f64,
        heat: f64,
        vapour: f64,
        smoke: [f64; 2],
    },
}

/// What physics knows about a thing beyond its place.
#[derive(Debug, Clone)]
struct Motion {
    mass: f64,
    fixed: bool,
    velocity: DVec3,
    spin: DVec3,
    force: DVec3,
    /// Drag coefficient times area, m².
    drag: f64,
    /// Hits others as a ball, not as a box.
    ball: bool,
}

#[derive(Debug, Clone)]
struct Glide {
    from: DVec3,
    to: DVec3,
    done: f64,
    seconds: f64,
}

impl Glide {
    fn at(&self) -> DVec3 {
        self.from
            .lerp(self.to, (self.done / self.seconds).clamp(0.0, 1.0))
    }
}

#[derive(Debug, Clone)]
struct Thing {
    name: String,
    id: u64,
    visible: bool,
    position: DVec3,
    rotation: DQuat,
    scale: DVec3,
    kind: Kind,
    surface: [f64; 3],
    motion: Option<Motion>,
    follow: Option<(String, DVec3)>,
    glide: Option<Glide>,
}

impl Thing {
    fn transform(&self) -> Transform {
        let mut t = Transform {
            position: self.position,
            scale: self.scale,
            ..Transform::default()
        };
        if self.rotation != DQuat::IDENTITY {
            t.set_rotation(self.rotation);
        }
        t
    }

    fn object(&self, kind: ObjectKind) -> Object {
        Object {
            id: self.id,
            name: self.name.clone(),
            visible: self.visible,
            transform: self.transform(),
            kind,
        }
    }

    /// Box in its own frame at scale 1.
    fn local(&self) -> [DVec3; 2] {
        match &self.kind {
            Kind::Model(m) => m.bounds,
            Kind::Gas(g) => {
                let h = 0.5 * DVec3::from(g.size);
                [-h, h]
            }
            Kind::Source { radius, height, .. } => [
                DVec3::new(-radius, 0.0, -radius),
                DVec3::new(*radius, *height, *radius),
            ],
        }
    }

    /// Centre in the world and half the extent along the own axes of the box around it.
    fn oriented(&self) -> (DVec3, DVec3) {
        let [lo, hi] = self.local();
        let mid = self.rotation * (0.5 * self.scale * (lo + hi));
        (self.position + mid, 0.5 * self.scale * (hi - lo))
    }

    fn center(&self) -> DVec3 {
        self.oriented().0
    }

    /// Shape for collisions with its centre, `None` for gases.
    fn hull(&self) -> Option<(Hull, DVec3)> {
        if !matches!(self.kind, Kind::Model(_)) {
            return None;
        }
        let (center, half) = self.oriented();
        // A sheet needs some thickness to be hit.
        let half = half.max(DVec3::splat(1e-4));
        let ball = self.motion.as_ref().is_some_and(|m| m.ball);
        let hull = if ball {
            Hull::Ball(half.element_sum() / 3.0)
        } else {
            Hull::Box(half)
        };
        Some((hull, center))
    }

    fn body(&self) -> Option<Body> {
        let (hull, center) = self.hull()?;
        let still = Motion {
            mass: 1.0,
            fixed: true,
            velocity: DVec3::ZERO,
            spin: DVec3::ZERO,
            force: DVec3::ZERO,
            drag: 0.0,
            ball: false,
        };
        let m = self.motion.as_ref().unwrap_or(&still);
        // What the program moves by hand does not yield.
        let along = self.glide.as_ref().map(|g| (g.to - g.from) / g.seconds);
        let fixed = m.fixed || along.is_some();
        Some(Body {
            hull,
            center,
            rotation: self.rotation,
            velocity: along.unwrap_or(if m.fixed { DVec3::ZERO } else { m.velocity }),
            spin: if fixed { DVec3::ZERO } else { m.spin },
            mass: m.mass,
            fixed,
            surface: self.surface,
            force: m.force,
            drag: m.drag,
        })
    }
}

/// The scene.
pub struct Stage {
    things: Vec<Thing>,
    next_id: u64,
    ground: Option<Arc<Look>>,
    /// Document with the world, the camera and the settings, without things.
    base: Document,
    models: HashMap<String, Model>,
    pictures: HashMap<String, ImageData>,
    /// Pictures that formulas have asked for.
    tables: HashMap<String, Arc<Table>>,
    broken: HashMap<String, String>,
    ties: Vec<(String, String, Tie)>,
    floor: bool,
    pull: Option<[Field; 3]>,
    touching: BTreeSet<(String, String)>,
    hits: Vec<(String, String)>,
    camera_glide: Option<Glide>,
    camera_follow: Option<String>,
}

fn even(x: f64) -> Field {
    Arc::new(x.into())
}

/// The formula times a number.
fn times(f: &Field, k: f64) -> Result<Field, String> {
    let mut b = Builder::new();
    b.splice(f)?;
    b.push(Op::Const(k));
    b.push(Op::Two(Two::Mul));
    Ok(Arc::new(b.done()?))
}

/// Nothing for 0.
fn some(f: Field) -> Option<Field> {
    (f.constant() != Some(0.0)).then_some(f)
}

fn matte(reflectance: Field, index: f64, roughness: Field) -> Stuff {
    Stuff::Matte {
        reflectance,
        index,
        roughness,
        relief: None,
        through: 0.0,
        weave: Weave::default(),
    }
}

/// Grey without a gloss: what a thing is made of before a block says so. The reflectance is a choice.
fn plain(reflectance: f64) -> Look {
    Look {
        stuff: matte(even(reflectance), 1.0, even(1.0)),
        films: Vec::new(),
        shine: None,
        heat: None,
    }
}

/// Material for the document, with a colour for the quick view.
fn preview(look: &Arc<Look>, points: &[DVec3]) -> Material {
    let mean = |f: &dyn Fn([f64; 4]) -> f64, nm: f64| {
        let sum: f64 = points.iter().map(|p| f([p.x, p.y, p.z, nm])).sum();
        sum / points.len().max(1) as f64
    };
    let colour = |f: &dyn Fn([f64; 4]) -> f64| {
        data::colour(|nm| mean(f, nm).clamp(0.0, 1.0)).map(|x| x.clamp(0.0, 1.0))
    };
    let mut m = Material::matte("素材", [0.5; 3]);
    let base = match &look.stuff {
        Stuff::Matte {
            reflectance,
            roughness,
            ..
        } => {
            m.roughness = Scalar::new(mean(&|q| roughness.at(&q), 550.0).clamp(0.0, 1.0) as f32);
            colour(&|q| reflectance.at(&q))
        }
        Stuff::Metal {
            n, k, roughness, ..
        } => {
            m.metallic = Scalar::new(1.0);
            m.roughness = Scalar::new(*roughness as f32);
            colour(&|q| {
                // Fresnel's reflectance straight on.
                let (n, k) = (n.at(&q), k.at(&q));
                ((n - 1.0).powi(2) + k * k) / ((n + 1.0).powi(2) + k * k)
            })
        }
        Stuff::Clear {
            index, roughness, ..
        } => {
            m.transmission = Scalar::new(1.0);
            m.roughness = Scalar::new(*roughness as f32);
            m.clear = ClearKind::Constant(index.at(&[0.0, 0.0, 0.0, 550.0]).max(1.0) as f32);
            [1.0; 3]
        }
        Stuff::Dye { reflectance: f, .. } | Stuff::Back(f, _) => colour(&|q| f.at(&q)),
        Stuff::Filter(f) => {
            m.transmission = Scalar::new(1.0);
            m.thin = true;
            colour(&|q| f.at(&q))
        }
        Stuff::Polarizer(_) | Stuff::Retarder(..) => {
            m.transmission = Scalar::new(1.0);
            m.thin = true;
            [0.7; 3]
        }
    };
    m.base = BaseColor::Rgb {
        color: base,
        texture: None,
    };
    if let Some(f) = &look.shine {
        let light = data::luminance(|nm| mean(&|q| f.at(&q), nm).max(0.0));
        let most = (0..=40).map(|i| mean(&|q| f.at(&q), 400.0 + 7.5 * f64::from(i)));
        let most = most.fold(1e-300, f64::max);
        let c = data::colour(|nm| (mean(&|q| f.at(&q), nm) / most).max(0.0));
        m.emission = Some(EmissionSpec {
            color: EmissionColor::Rgb(c.map(|x| x.max(0.0))),
            luminance: light as f32,
            texture: None,
        });
    }
    m.own = Some(look.clone());
    m
}

/// Points from the numbers of a list.
fn points(v: &Value) -> Result<Vec<DVec3>, String> {
    let n = numbers(v)?;
    if !n.len().is_multiple_of(3) {
        return Err(format!(
            "点のリストには x、y、z を順に入れます（今は {} 個で、3 で割れません）",
            n.len()
        ));
    }
    Ok(n.chunks(3).map(DVec3::from_slice).collect())
}

fn numbers(v: &Value) -> Result<Vec<f64>, String> {
    match v {
        Value::List(l) => l.iter().map(Value::num).collect(),
        _ => Err("リストを選んでください".into()),
    }
}

fn positive(x: f64, what: &str) -> Result<f64, String> {
    (x > 0.0 && x.is_finite())
        .then_some(x)
        .ok_or_else(|| format!("{what}は 0 より大きくしてください"))
}

/// Largest distance from the origin, m.
const FAR: f64 = 1e9;

/// Name and colour of a string: raw cotton, linear reflectance (a choice).
const ROPE: &str = "ひも";
const ROPE_COLOR: [f32; 3] = [0.62, 0.56, 0.45];
/// Thickness of a string, m; shorter ones are thinner.
const ROPE_WIDTH: f64 = 0.004;
/// First identity of the pieces of strings in a document.
const ROPE_IDS: u64 = 1 << 48;

/// Points of a string of a length between its ends.
fn hanging(a: DVec3, b: DVec3, length: f64) -> Vec<DVec3> {
    const PIECES: usize = 12;
    if length <= a.distance(b) * 1.0005 {
        return vec![a, b];
    }
    let line = |sag: f64| -> Vec<DVec3> {
        (0..=PIECES)
            .map(|i| {
                let t = i as f64 / PIECES as f64;
                a.lerp(b, t) - DVec3::Y * (4.0 * sag * t * (1.0 - t))
            })
            .collect()
    };
    let long = |sag: f64| -> f64 { line(sag).windows(2).map(|p| p[0].distance(p[1])).sum() };
    // The curve is never deeper than its length and grows with the depth.
    let (mut lo, mut hi) = (0.0, length + a.distance(b));
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if long(mid) < length {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    line(lo)
}

fn place(p: DVec3) -> Result<DVec3, String> {
    (p.abs().max_element() <= FAR)
        .then_some(p)
        .ok_or_else(|| "場所が遠すぎます（1000000 km まで）".into())
}

fn degrees(v: DVec3) -> DQuat {
    Transform {
        rotation_deg: v,
        ..Transform::default()
    }
    .rotation()
}

/// The imported models, ready to be placed.
fn unpack(name: &str, data: &[u8]) -> Result<Model, String> {
    // The project format of echo-studio is read from a file.
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("echo-ide-{}-{n}.echostudio", std::process::id()));
    std::fs::write(&path, data).map_err(|e| format!("「{name}」を開けません: {e}"))?;
    let doc = echo_studio::project::load(&path);
    let _ = std::fs::remove_file(&path);
    let doc = doc.map_err(|e| format!("「{name}」: {e}"))?;
    let mut parts = Vec::new();
    for o in &doc.objects {
        if let ObjectKind::Model(list) = &o.kind {
            for p in list {
                parts.push((doc.meshes[p.mesh].clone(), p.material));
            }
        }
    }
    let bounds = parts
        .iter()
        .filter_map(|p| p.0.bounds())
        .reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])])
        .ok_or_else(|| format!("「{name}」に形がありません"))?;
    Ok(Model {
        parts,
        materials: doc.materials,
        images: doc.images,
        bounds: bounds.map(|p| p.as_dvec3()),
        look: None,
    })
}

impl Stage {
    /// Empty scene of a project: a clear day over a grey ground.
    pub fn new(project: &Project) -> Self {
        let mut base = Document::default();
        [base.render.width, base.render.height] = project.settings.size;
        base.render.seed = project.settings.seed;
        base.materials.clear();
        base.world.ground = None;
        let mut s = Self {
            things: Vec::new(),
            next_id: 1,
            ground: Some(Arc::new(plain(0.3))),
            base,
            models: HashMap::new(),
            pictures: HashMap::new(),
            tables: HashMap::new(),
            broken: HashMap::new(),
            ties: Vec::new(),
            floor: true,
            pull: None,
            touching: BTreeSet::new(),
            hits: Vec::new(),
            camera_glide: None,
            camera_follow: None,
        };
        for a in &project.assets {
            match a.kind {
                AssetKind::Model => match unpack(&a.name, &a.data) {
                    Ok(m) => {
                        s.models.insert(a.name.clone(), m);
                    }
                    Err(e) => {
                        s.broken.insert(a.name.clone(), e);
                    }
                },
                AssetKind::Image => {
                    let image = ImageData {
                        name: a.name.clone(),
                        encoded: a.data.clone(),
                    };
                    s.pictures.insert(a.name.clone(), image);
                }
            }
        }
        s
    }

    /// The scene as echo-studio and the renderer take it.
    pub fn document(&self) -> Document {
        let mut doc = self.base.clone();
        doc.next_id = self.next_id;
        if let Some(look) = &self.ground {
            let far = [
                DVec3::ZERO,
                DVec3::new(1.3, 0.0, 0.7),
                DVec3::new(-2.1, 0.0, 3.2),
            ];
            doc.world.ground = Some(doc.materials.len());
            let m = preview(look, &far);
            doc.materials.push(Material {
                name: GROUND.into(),
                ..m
            });
        }
        for t in &self.things {
            let kind = match &t.kind {
                Kind::Gas(g) => {
                    if t.visible {
                        doc.own.gases.push((t.transform().affine(), g.clone()));
                    }
                    continue;
                }
                Kind::Source {
                    radius,
                    height,
                    heat,
                    vapour,
                    smoke,
                } => {
                    if t.visible {
                        doc.own.sources.push(Source {
                            place: Place::Column {
                                foot: t.position.to_array(),
                                radius: radius * t.scale.x.max(t.scale.z),
                                height: height * t.scale.y,
                            },
                            heat: *heat,
                            vapour: *vapour,
                            smoke: *smoke,
                        });
                    }
                    continue;
                }
                Kind::Model(m) => {
                    let (first, images) = (doc.materials.len(), doc.images.len());
                    doc.images.extend(m.images.iter().cloned());
                    for m in &m.materials {
                        let mut m = m.clone();
                        m.textures_mut().into_iter().for_each(|t| t.image += images);
                        doc.materials.push(m);
                    }
                    let parts = m.parts.iter().map(|(mesh, material)| {
                        doc.meshes.push(mesh.clone());
                        Part {
                            name: t.name.clone(),
                            mesh: doc.meshes.len() - 1,
                            material: first + material,
                        }
                    });
                    ObjectKind::Model(parts.collect())
                }
            };
            doc.objects.push(t.object(kind));
        }
        self.draw_ropes(&mut doc);
        doc
    }

    /// Adds the strings between things: straight when tight, else hanging in the curve of a parabola of
    /// their length, which is close to that of a chain.
    fn draw_ropes(&self, doc: &mut Document) {
        let mut parts = 0;
        for (a, b, tie) in &self.ties {
            let (Tie::Rope(length), Ok(a), Ok(b)) = (tie, self.find(a), self.find(b)) else {
                continue;
            };
            if !a.visible || !b.visible {
                continue;
            }
            if parts == 0 {
                doc.meshes.push(shapes::tube());
                doc.materials.push(Material::matte(ROPE, ROPE_COLOR));
            }
            let (mesh, material) = (doc.meshes.len() - 1, doc.materials.len() - 1);
            let mut line = hanging(a.position, b.position, *length);
            if self.floor && line[0].y > 0.0 && line[line.len() - 1].y > 0.0 {
                line.iter_mut()
                    .for_each(|p| p.y = p.y.max(0.5 * ROPE_WIDTH));
            }
            for p in line.windows(2) {
                let way = p[1] - p[0];
                let Some(up) = way.try_normalize() else {
                    continue;
                };
                let thick = ROPE_WIDTH.min(length / 100.0);
                let mut transform = Transform {
                    position: 0.5 * (p[0] + p[1]),
                    scale: DVec3::new(thick, way.length(), thick),
                    ..Transform::default()
                };
                transform.set_rotation(DQuat::from_rotation_arc(DVec3::Y, up));
                doc.objects.push(Object {
                    // Far from those of the things.
                    id: ROPE_IDS + parts,
                    name: ROPE.into(),
                    visible: true,
                    transform,
                    kind: ObjectKind::Model(vec![Part {
                        name: ROPE.into(),
                        mesh,
                        material,
                    }]),
                });
                parts += 1;
            }
        }
    }

    /// Name of the thing behind an object of the document.
    pub fn name_of(&self, id: u64) -> Option<&str> {
        self.things
            .iter()
            .find(|t| t.id == id)
            .map(|t| t.name.as_str())
    }

    /// Name, kind and place of the things, for the list in the window.
    pub fn list(&self) -> Vec<(String, &'static str, DVec3)> {
        let kind = |t: &Thing| match &t.kind {
            Kind::Model(_) => "形",
            Kind::Gas(_) => "気体",
            Kind::Source { .. } => "もと",
        };
        self.things
            .iter()
            .map(|t| (t.name.clone(), kind(t), t.position))
            .collect()
    }

    /// Whether something goes on without a step of the program.
    pub fn moving(&self) -> bool {
        self.camera_glide.is_some()
            || self
                .things
                .iter()
                .any(|t| t.glide.is_some() || t.motion.as_ref().is_some_and(|m| !m.fixed))
    }

    /// Pairs that have begun to touch since the last call.
    pub fn take_hits(&mut self) -> Vec<(String, String)> {
        std::mem::take(&mut self.hits)
    }

    fn find(&self, name: &str) -> Result<&Thing, String> {
        self.things
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| missing(name))
    }

    fn find_mut(&mut self, name: &str) -> Result<&mut Thing, String> {
        self.things
            .iter_mut()
            .find(|t| t.name == name)
            .ok_or_else(|| missing(name))
    }

    fn put(&mut self, name: &str, at: DVec3, kind: Kind) -> Done {
        let name = name.trim();
        if name.is_empty() {
            return Err("物に名前を付けてください".into());
        }
        if name == GROUND {
            return Err("「地面」は、地面のための名前です。別の名前にしてください".into());
        }
        let position = place(at)?;
        let id = self.next_id;
        self.next_id += 1;
        let new = Thing {
            name: name.into(),
            id,
            visible: true,
            position,
            rotation: DQuat::IDENTITY,
            scale: DVec3::ONE,
            kind,
            surface: [0.5, 0.5, 0.4],
            motion: None,
            follow: None,
            glide: None,
        };
        let many = self.things.len();
        match self.things.iter_mut().find(|t| t.name == name) {
            // The same thing again: its place in the list and its identity stay.
            Some(t) => {
                *t = Thing { id: t.id, ..new };
            }
            None if many >= 5000 => return Err("物が多すぎます（5000 まで）".into()),
            None => self.things.push(new),
        }
        Ok(())
    }

    /// Corners of the box around a thing in the world.
    fn bounds(&self, name: &str) -> Result<[DVec3; 2], String> {
        let t = self.find(name)?;
        let (c, h) = t.oriented();
        let m = DMat3::from_quat(t.rotation);
        let e = m.x_axis.abs() * h.x + m.y_axis.abs() * h.y + m.z_axis.abs() * h.z;
        Ok([c - e, c + e])
    }

    /// Constants and laws of the world.
    ///
    /// # Errors
    /// Fails for a world that cannot be.
    pub fn laws(&self) -> Result<Arc<ParamSet>, String> {
        echo_studio::phenomena::params(&self.base.world.changes)
    }

    /// Picture of the project for formulas.
    ///
    /// # Errors
    /// Fails when there is none of that name or it cannot be read.
    pub fn picture(&mut self, name: &str) -> Result<Arc<Table>, String> {
        if let Some(t) = self.tables.get(name) {
            return Ok(t.clone());
        }
        let image = self
            .pictures
            .get(name)
            .ok_or_else(|| format!("画像「{name}」がありません"))?;
        let t = data::picture(image)?;
        self.tables.insert(name.into(), t.clone());
        Ok(t)
    }

    /// Changes the material of the ground or of a thing. What makes no sense is not taken.
    fn dress(&mut self, name: &str, f: impl FnOnce(&mut Look) -> Done) -> Done {
        let (old, samples, closed) = if name == GROUND {
            let old = self.ground.clone().ok_or("地面がありません")?;
            let at = |i: i32| DVec3::new(f64::from(i % 9) * 0.31, 0.0, f64::from(i / 9) * 0.37);
            (Some(old), (0..81).map(at).collect(), false)
        } else {
            match &self.find(name)?.kind {
                Kind::Model(m) => (m.look.clone(), m.samples(200), m.closed()),
                _ => return Err(format!("「{name}」は気体です。素材は形にだけ付けられます")),
            }
        };
        let mut new = old.map_or_else(|| plain(0.6), |l| (*l).clone());
        f(&mut new)?;
        if new.is_solid() && !closed {
            return Err("光が中を通る素材は、閉じた形にだけ使えます".into());
        }
        let samples: Vec<_> = samples.iter().map(|p| Vec3::new(p.x, p.y, p.z)).collect();
        let laws = self.laws()?;
        new.surface(&laws, &samples)?;
        let new = Arc::new(new);
        if name == GROUND {
            self.ground = Some(new);
        } else if let Kind::Model(m) = &mut self.find_mut(name)?.kind {
            m.wear(new);
        }
        Ok(())
    }

    /// Gas to change.
    fn gas(&mut self, name: &str) -> Result<&mut Gas, String> {
        match &mut self.find_mut(name)?.kind {
            Kind::Gas(g) => Ok(Arc::make_mut(g)),
            _ => Err(format!("「{name}」は気体ではありません")),
        }
    }

    fn motion(&mut self, name: &str) -> Result<&mut Motion, String> {
        let t = self.find_mut(name)?;
        t.motion.as_mut().filter(|m| !m.fixed).ok_or_else(|| {
            format!("「{name}」は動く物ではありません。先に「重さ…の動く物にする」を使います")
        })
    }

    fn set_position(&mut self, name: &str, p: DVec3) -> Done {
        let t = self.find_mut(name)?;
        t.position = place(p)?;
        t.glide = None;
        // Moved by hand, it keeps the new distance.
        let (follow, at) = (t.follow.clone(), t.position);
        if let Some((to, _)) = follow
            && let Ok(o) = self.find(&to)
        {
            let offset = at - o.position;
            self.find_mut(name)?.follow = Some((to, offset));
        }
        Ok(())
    }

    /// Moves a thing to a place within some seconds.
    ///
    /// # Errors
    /// Fails when there is no such thing.
    pub fn glide(&mut self, name: &str, to: DVec3, seconds: f64) -> Done {
        if seconds <= 0.0 {
            return self.set_position(name, to);
        }
        let to = place(to)?;
        let t = self.find_mut(name)?;
        t.glide = Some(Glide {
            from: t.position,
            to,
            done: 0.0,
            seconds,
        });
        Ok(())
    }

    /// Moves the camera to a place within some seconds.
    pub fn glide_camera(&mut self, to: DVec3, seconds: f64) {
        if seconds <= 0.0 {
            self.camera_glide = None;
            self.base.camera.eye = to;
            return;
        }
        self.camera_glide = Some(Glide {
            from: self.base.camera.eye,
            to,
            done: 0.0,
            seconds,
        });
    }

    /// Lets time pass: physics and movements.
    ///
    /// # Errors
    /// Fails when the world has no gravity value; nothing moves then.
    pub fn advance(&mut self, dt: f64) -> Done {
        let result = self.simulate(dt);
        for t in &mut self.things {
            if let Some(g) = &mut t.glide {
                g.done += dt;
                t.position = g.at();
                if g.done >= g.seconds - 1e-9 {
                    t.position = g.to;
                    t.glide = None;
                }
            }
        }
        if let Some(g) = &mut self.camera_glide {
            g.done += dt;
            self.base.camera.eye = g.at();
            if g.done >= g.seconds - 1e-9 {
                self.base.camera.eye = g.to;
                self.camera_glide = None;
            }
        }
        result
    }

    /// Brings along what follows something else. Called when the program has had its turn.
    pub fn settle(&mut self) {
        // A follows B follows C: at most as many rounds as there are things in the chain.
        for _ in 0..8 {
            let mut moved = false;
            for i in 0..self.things.len() {
                let Some((to, offset)) = &self.things[i].follow else {
                    continue;
                };
                let Some(o) = self.things.iter().find(|t| t.name == *to) else {
                    continue;
                };
                let p = o.position + *offset;
                if self.things[i].position != p {
                    self.things[i].position = p;
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        if let Some(name) = &self.camera_follow
            && let Ok(t) = self.find(name)
        {
            self.base.camera.target = t.center();
        }
    }

    fn simulate(&mut self, dt: f64) -> Done {
        let who: Vec<usize> = (0..self.things.len())
            .filter(|&i| self.things[i].motion.is_some())
            .collect();
        if who.is_empty() {
            self.touching.clear();
            return Ok(());
        }
        let params = self.laws()?;
        let get = |e: echo_params::ParamError| e.to_string();
        let around = Around {
            gravity: params
                .get::<Acceleration>("env.planet.surface_gravity")
                .map_err(get)?
                .value(),
            air: params
                .get::<Density>("fluid.existing_s05_c.air_density")
                .map_err(get)?
                .value(),
            ground: self.floor,
            pull: self.pull.as_ref().map(|p| [&*p[0], &*p[1], &*p[2]]),
        };
        let mut bodies: Vec<Body> = who.iter().filter_map(|&i| self.things[i].body()).collect();
        if bodies.len() != who.len() {
            return Err("気体は物理では動かせません".into());
        }
        let index = |name: &str| who.iter().position(|&i| self.things[i].name == name);
        let ties: Vec<(usize, usize, Tie)> = self
            .ties
            .iter()
            .filter_map(|(a, b, t)| Some((index(a)?, index(b)?, *t)))
            .collect();
        let old: Vec<DVec3> = bodies.iter().map(|b| b.center).collect();
        let pairs = physics::advance(&mut bodies, &ties, &around, dt);
        let name = |i: usize| match who.get(i) {
            Some(&k) => self.things[k].name.clone(),
            None => GROUND.into(),
        };
        debug_assert!(who.get(FLOOR).is_none());
        let now: BTreeSet<_> = pairs.iter().map(|&(i, k)| (name(i), name(k))).collect();
        self.hits.extend(now.difference(&self.touching).cloned());
        self.touching = now;
        for ((&i, b), old) in who.iter().zip(&bodies).zip(old) {
            let t = &mut self.things[i];
            if b.fixed {
                continue;
            }
            if !b.center.is_finite() || b.center.abs().max_element() > FAR {
                t.motion = None;
                return Err(format!(
                    "「{}」が遠くへ飛んでいったので、物理をやめました",
                    t.name
                ));
            }
            // The centre of the box may lie beside the origin of the thing.
            let offset = t.rotation.inverse() * (old - t.position);
            t.rotation = b.rotation;
            t.position = b.center - b.rotation * offset;
            if let Some(m) = &mut t.motion {
                (m.velocity, m.spin) = (b.velocity, b.spin);
            }
        }
        Ok(())
    }

    fn touches(&self, a: &str, b: &str) -> Result<bool, String> {
        let (a, b) = if a == GROUND { (b, a) } else { (a, b) };
        let solid = |n: &str| {
            self.find(n)?
                .body()
                .ok_or_else(|| format!("「{n}」は気体なので、触れたかどうかを調べられません"))
        };
        let x = solid(a)?;
        if b == GROUND {
            return Ok(physics::height(&x) < 2e-3);
        }
        Ok(physics::gap(&x, &solid(b)?).0 < 2e-3)
    }

    /// Changes parameters of the world. An impossible change is taken back.
    fn change(&mut self, f: impl FnOnce(&mut Changes)) -> Done {
        let old = self.base.world.changes.clone();
        f(&mut self.base.world.changes);
        match echo_studio::phenomena::params(&self.base.world.changes) {
            Ok(_) => Ok(()),
            Err(e) => {
                self.base.world.changes = old;
                Err(e)
            }
        }
    }

    fn air(&mut self) -> Result<&mut Air, String> {
        self.base
            .world
            .air
            .as_mut()
            .ok_or_else(|| "先に「全部の物が一つの空気を分け合うようにする」を使います".into())
    }

    /// Value of a block that asks about the scene.
    ///
    /// # Errors
    /// Fails when the block names something that is not there.
    pub fn ask(&self, op: &str, a: Args) -> Result<Value, String> {
        let camera = &self.base.camera;
        Ok(match op {
            "exists" => self.find(&a.text(0)).is_ok().into(),
            "things" => (self.things.len() as f64).into(),
            "prop" => {
                let (name, what) = (a.text(0), a.text(1));
                let t = self.find(&name)?;
                let turned = || {
                    let mut x = Transform::default();
                    x.set_rotation(t.rotation);
                    x.rotation_deg
                };
                let size = || self.bounds(&name).map(|[lo, hi]| hi - lo);
                let m = t.motion.as_ref();
                let v = match (&t.glide, m) {
                    (Some(g), _) => (g.to - g.from) / g.seconds,
                    (_, Some(m)) if !m.fixed => m.velocity,
                    _ => DVec3::ZERO,
                };
                match what.as_str() {
                    "x" => t.position.x,
                    "y" => t.position.y,
                    "z" => t.position.z,
                    "rx" => turned().x,
                    "ry" => turned().y,
                    "rz" => turned().z,
                    "w" => size()?.x,
                    "h" => size()?.y,
                    "d" => size()?.z,
                    "sx" => t.scale.x,
                    "sy" => t.scale.y,
                    "sz" => t.scale.z,
                    "volume" | "area" => {
                        let Kind::Model(m) = &t.kind else {
                            return Err(format!("「{name}」は気体なので、測れません"));
                        };
                        let (volume, area) = m.measure(t.scale);
                        if what == "volume" && !m.closed() {
                            return Err(format!(
                                "「{name}」は閉じた形ではないので、体積がありません"
                            ));
                        }
                        if what == "area" { area } else { volume }
                    }
                    "speed" => v.length(),
                    "vx" => v.x,
                    "vy" => v.y,
                    "vz" => v.z,
                    "mass" => m.map_or(0.0, |m| m.mass),
                    _ => energy(t),
                }
                .into()
            }
            "distance" => {
                let center = |n: &str| self.find(n).map(Thing::center);
                center(&a.text(0))?.distance(center(&a.text(1))?).into()
            }
            "touching" => self.touches(&a.text(0), &a.text(1))?.into(),
            "cam_get" => match a.text(0).as_str() {
                "x" => camera.eye.x,
                "y" => camera.eye.y,
                "z" => camera.eye.z,
                "tx" => camera.target.x,
                "ty" => camera.target.y,
                "tz" => camera.target.z,
                "lens" => camera.focal_mm,
                "f" => camera.f_number,
                _ => camera.eye.distance(camera.target),
            }
            .into(),
            "world_get" => {
                let p = self.laws()?;
                p.si_value(&a.text(0)).map_err(|e| e.to_string())?.into()
            }
            _ => return Err(format!("ブロック「{op}」はまだ動きません")),
        })
    }

    /// Runs a block that changes the scene.
    ///
    /// # Errors
    /// Fails when the block names something that is not there, or asks for something impossible.
    pub fn act(&mut self, op: &str, a: Args) -> Done {
        for part in [
            Self::things,
            Self::looks,
            Self::moves,
            Self::forces,
            Self::sky,
            Self::shoot,
        ] {
            if let Some(r) = part(self, op, a) {
                return r;
            }
        }
        Err(format!("ブロック「{op}」はまだ動きません"))
    }

    fn things(&mut self, op: &str, a: Args) -> Option<Done> {
        self.things_try(op, a).transpose()
    }

    fn things_try(&mut self, op: &str, a: Args) -> Result<Option<()>, String> {
        match op {
            "put_solid" => {
                let mesh = shapes::solid(&a.spot(0)?, a.vec(5)?, a.num(8)?.round() as usize)?;
                self.put(&a.text(1), a.vec(2)?, Kind::Model(Model::of(mesh)))?;
            }
            "put_surface" => {
                let f = [a.field(0)?, a.field(1)?, a.field(2)?];
                if f.iter().any(|f| (0..=NM).any(|i| f.uses(i))) {
                    return Err("面の式で使えるのは u と v です".into());
                }
                let steps = [a.num(7)?, a.num(8)?].map(|n| n.round() as usize);
                let mesh = shapes::sheet(&f, steps)?;
                self.put(&a.text(3), a.vec(4)?, Kind::Model(Model::of(mesh)))?;
            }
            "put_hull" => {
                let mesh = shapes::hull(&points(&a.0[0])?, a.num(1)?)?;
                self.put(&a.text(2), a.vec(3)?, Kind::Model(Model::of(mesh)))?;
            }
            "put_faces" => {
                let n: Vec<usize> = numbers(&a.0[1])?
                    .iter()
                    .map(|x| x.round() as usize)
                    .collect();
                if !n.len().is_multiple_of(3) {
                    return Err("三角形のリストには、点の番号を三つずつ入れます".into());
                }
                let t: Vec<[usize; 3]> = n.chunks(3).map(|t| [t[0], t[1], t[2]]).collect();
                let mesh = shapes::faces(&points(&a.0[0])?, &t, a.num(6)?)?;
                self.put(&a.text(2), a.vec(3)?, Kind::Model(Model::of(mesh)))?;
            }
            "put_model" => {
                let id = a.text(0);
                let Some(m) = self.models.get(&id).cloned() else {
                    let why = self.broken.get(&id).cloned();
                    return Err(why.unwrap_or_else(|| format!("モデル「{id}」がありません")));
                };
                self.put(&a.text(1), a.vec(2)?, Kind::Model(m))?;
            }
            "copy" => {
                let t = self.find(&a.text(0))?.clone();
                self.put(&a.text(1), t.position, t.kind.clone())?;
                let n = self.find_mut(a.text(1).trim())?;
                (n.rotation, n.scale) = (t.rotation, t.scale);
                (n.visible, n.surface) = (t.visible, t.surface);
            }
            "remove" => {
                let name = a.text(0);
                self.find(&name)?;
                self.things.retain(|t| t.name != name);
                self.ties.retain(|t| t.0 != name && t.1 != name);
            }
            "remove_all" => {
                self.things.clear();
                self.ties.clear();
            }
            "show" => self.find_mut(&a.text(0))?.visible = a.text(1) == "1",
            "follow" => {
                let (x, y) = (a.text(0), a.text(1));
                // Round in a circle nothing would lead.
                let mut next = Some(y.clone());
                for _ in 0..=self.things.len() {
                    if next.as_deref() == Some(&x) {
                        return Err(format!(
                            "「{y}」が「{x}」についていっているので、逆にはできません"
                        ));
                    }
                    next = next
                        .and_then(|n| self.find(&n).ok()?.follow.clone())
                        .map(|f| f.0);
                }
                let offset = self.find(&x)?.position - self.find(&y)?.position;
                self.find_mut(&x)?.follow = Some((y, offset));
            }
            "unfollow" => self.find_mut(&a.text(0))?.follow = None,
            "put_gas" => {
                let gas = Gas {
                    size: a.vec(4)?.to_array(),
                    cells: a.num(7)?.round().clamp(2.0, 256.0) as usize,
                    absorption: a.place(8)?,
                    scattering: a.place(9)?,
                    forward: Some(a.num(10)?.clamp(-0.99, 0.99)),
                    heat: None,
                    shine: None,
                    bend: None,
                };
                if a.vec(4)?.min_element() <= 0.0 {
                    return Err("気体の箱の大きさは 0 より大きくしてください".into());
                }
                self.put(&a.text(0), a.vec(1)?, Kind::Gas(Arc::new(gas)))?;
            }
            "gas_heat" => self.gas(&a.text(0))?.heat = some(a.spot(1)?),
            "gas_shine" => self.gas(&a.text(0))?.shine = some(a.place(1)?),
            "gas_bend" => self.gas(&a.text(0))?.bend = some(a.spot(1)?),
            "gas_tiny" => self.gas(&a.text(0))?.forward = None,
            "put_source" => {
                let kind = Kind::Source {
                    radius: positive(a.num(4)?, "半径")?,
                    height: positive(a.num(5)?, "高さ")?,
                    heat: a.num(6)?,
                    vapour: a.num(7)?.max(0.0) * 1e-3,
                    smoke: [a.num(8)?.max(0.0), a.num(9)?.max(0.0)],
                };
                self.put(&a.text(0), a.vec(1)?, kind)?;
            }
            _ => return Ok(None),
        }
        Ok(Some(()))
    }

    fn looks(&mut self, op: &str, a: Args) -> Option<Done> {
        op.starts_with("mat_").then(|| self.look(op, a))
    }

    fn look(&mut self, op: &str, a: Args) -> Done {
        let name = a.text(0);
        let share = |i: usize| a.num(i).map(|x| x.clamp(0.0, 1.0));
        // A new body: what lay on the old one goes, what shines goes on shining.
        let stuff = |l: &mut Look, s: Stuff| {
            l.stuff = s;
            l.films.clear();
            Ok(())
        };
        match op {
            "mat_matte" => {
                let s = matte(a.place(1)?, a.num(2)?.clamp(1.0, 4.0), a.spot(3)?);
                self.dress(&name, |l| stuff(l, s))
            }
            "mat_relief" | "mat_through" | "mat_cloth" => {
                let height = if op == "mat_relief" {
                    some(a.spot(1)?)
                } else {
                    None
                };
                let k = if op == "mat_through" { share(1)? } else { 0.0 };
                let cloth = if op == "mat_cloth" {
                    Weave {
                        open: share(1)?,
                        ahead: share(2)?,
                        spread: a.num(3)?.clamp(0.0, 90.0).to_radians(),
                        fuzz: a.num(4)?.max(0.0),
                    }
                } else {
                    Weave::default()
                };
                self.dress(&name, |l| {
                    let Stuff::Matte {
                        relief,
                        through,
                        weave,
                        ..
                    } = &mut l.stuff
                    else {
                        return Err("先に「不透明にする」を使います".into());
                    };
                    match op {
                        "mat_relief" => *relief = height,
                        "mat_through" => *through = k,
                        _ => *weave = cloth,
                    }
                    Ok(())
                })
            }
            "mat_conductor" => {
                let s = Stuff::Metal {
                    n: a.place(1)?,
                    k: a.place(2)?,
                    roughness: share(3)?,
                    grooves: None,
                };
                self.dress(&name, |l| stuff(l, s))
            }
            "mat_grooves" => {
                let new = Some((
                    a.num(1)? * 1e-9,
                    a.num(2)? * 1e-9,
                    share(3)?,
                    if a.text(4) == "round" {
                        Ways::Circles(a.vec(5)?.to_array())
                    } else {
                        Ways::Straight(a.vec(5)?.to_array())
                    },
                ));
                self.dress(&name, |l| match &mut l.stuff {
                    Stuff::Metal { grooves, .. } => {
                        *grooves = new;
                        Ok(())
                    }
                    _ => Err("先に「金属にする」を使います".into()),
                })
            }
            "mat_glass" => {
                let s = Stuff::Clear {
                    index: a.place(1)?,
                    roughness: share(2)?,
                    absorption: even(0.0),
                    scattering: even(0.0),
                    forward: 0.0,
                };
                self.dress(&name, |l| stuff(l, s))
            }
            "mat_inside" => {
                let (x, y, g) = (a.place(1)?, a.place(2)?, a.num(3)?.clamp(-0.99, 0.99));
                self.dress(&name, |l| match &mut l.stuff {
                    Stuff::Clear {
                        absorption,
                        scattering,
                        forward,
                        ..
                    } => {
                        (*absorption, *scattering, *forward) = (x, y, g);
                        Ok(())
                    }
                    _ => Err("先に「透明にする」を使います".into()),
                })
            }
            "mat_dye" => {
                let s = Stuff::Dye {
                    reflectance: a.place(1)?,
                    absorption: a.place(2)?,
                    emission: a.place(3)?,
                    yields: share(4)?,
                };
                self.dress(&name, |l| stuff(l, s))
            }
            "mat_back" => {
                let s = Stuff::Back(a.place(1)?, a.num(2)?.to_radians());
                self.dress(&name, |l| stuff(l, s))
            }
            "mat_filter" => {
                let s = Stuff::Filter(a.place(1)?);
                self.dress(&name, |l| stuff(l, s))
            }
            "mat_polarizer" => {
                let s = Stuff::Polarizer(a.vec(1)?.to_array());
                self.dress(&name, |l| stuff(l, s))
            }
            "mat_retarder" => {
                let s = Stuff::Retarder(times(&a.spot(1)?, 1e-9)?, a.vec(2)?.to_array());
                self.dress(&name, |l| stuff(l, s))
            }
            "mat_film" => {
                let film = Layer {
                    n: a.place(1)?,
                    k: a.place(2)?,
                    thickness: times(&a.spot(3)?, 1e-9)?,
                };
                self.dress(&name, |l| {
                    l.films.insert(0, film);
                    Ok(())
                })
            }
            "mat_film_off" => self.dress(&name, |l| {
                l.films.clear();
                Ok(())
            }),
            "mat_shine" => {
                let f = some(a.place(1)?);
                self.dress(&name, |l| {
                    l.shine = f;
                    Ok(())
                })
            }
            "mat_heat" => {
                let f = some(a.spot(1)?);
                self.dress(&name, |l| {
                    l.heat = f;
                    Ok(())
                })
            }
            _ => Err(format!("ブロック「{op}」はまだ動きません")),
        }
    }

    fn moves(&mut self, op: &str, a: Args) -> Option<Done> {
        self.moves_try(op, a).transpose()
    }

    fn moves_try(&mut self, op: &str, a: Args) -> Result<Option<()>, String> {
        let name = || a.text(0);
        match op {
            "move_to" => self.set_position(&name(), a.vec(1)?)?,
            "move_by" => {
                let p = self.find(&name())?.position + a.vec(1)?;
                self.set_position(&name(), p)?;
            }
            "set_axis" => {
                let mut p = self.find(&name())?.position;
                let v = a.num(2)?;
                match a.text(1).as_str() {
                    "x" => p.x = v,
                    "y" => p.y = v,
                    _ => p.z = v,
                }
                self.set_position(&name(), p)?;
            }
            "forward" => {
                let t = self.find(&name())?;
                let p = t.position + t.rotation * DVec3::Z * a.num(1)?;
                self.set_position(&name(), p)?;
            }
            "turn_to" => self.find_mut(&name())?.rotation = degrees(a.vec(1)?),
            "turn_about" => {
                let axis = a.vec(1)?.try_normalize().ok_or("軸の向きが 0 です")?;
                let q = DQuat::from_axis_angle(axis, a.num(4)?.to_radians());
                let t = self.find_mut(&name())?;
                t.rotation = (q * t.rotation).normalize();
            }
            "face" => {
                let d = self.find(&a.text(1))?.position - self.find(&name())?.position;
                let Some(z) = d.try_normalize() else {
                    return Err("二つの物が同じ場所にあります".into());
                };
                // The top stays up; straight up or down any side will do.
                let x = DVec3::Y.cross(z).try_normalize().unwrap_or(DVec3::X);
                let m = DMat3::from_cols(x, z.cross(x), z);
                self.find_mut(&name())?.rotation = DQuat::from_mat3(&m).normalize();
            }
            "scale_axes" => {
                let k = a.vec(1)?;
                if !(k.min_element() >= 1e-6 && k.max_element() <= 1e6) {
                    return Err("大きさは 0.000001〜1000000 倍にしてください".into());
                }
                self.find_mut(&name())?.scale = k;
            }
            "on_top" => {
                let (x, y) = (self.bounds(&name())?, self.bounds(&a.text(1))?);
                let mid = |b: [DVec3; 2]| 0.5 * (b[0] + b[1]);
                let mut d = mid(y) - mid(x);
                d.y = y[1].y - x[0].y;
                let p = self.find(&name())?.position + d;
                self.set_position(&name(), p)?;
            }
            _ => return Ok(None),
        }
        Ok(Some(()))
    }

    fn forces(&mut self, op: &str, a: Args) -> Option<Done> {
        self.forces_try(op, a).transpose()
    }

    fn forces_try(&mut self, op: &str, a: Args) -> Result<Option<()>, String> {
        let name = || a.text(0);
        match op {
            "phys_on" | "phys_fixed" => {
                let fixed = op == "phys_fixed";
                let mass = if fixed {
                    1.0
                } else {
                    positive(a.num(1)?, "重さ")?
                };
                let ball = a.text(if fixed { 1 } else { 2 }) == "ball";
                let t = self.find_mut(&name())?;
                if t.hull().is_none() {
                    return Err(format!(
                        "「{}」は気体なので、物理では動かせません。形を置いて隠し、気体をついていかせてください",
                        t.name
                    ));
                }
                let old = t.motion.take().filter(|m| !m.fixed && !fixed);
                t.motion = Some(match old {
                    Some(m) => Motion { mass, ball, ..m },
                    None => Motion {
                        mass,
                        fixed,
                        velocity: DVec3::ZERO,
                        spin: DVec3::ZERO,
                        force: DVec3::ZERO,
                        drag: 0.0,
                        ball,
                    },
                });
            }
            "phys_off" => self.find_mut(&name())?.motion = None,
            "phys_surface" => {
                let v = a.vec(1)?;
                let s = v.y.max(0.0);
                self.find_mut(&name())?.surface = [v.x.clamp(0.0, 1.0), s, v.z.clamp(0.0, s)];
            }
            "push" => {
                let j = a.vec(1)?;
                let m = self.motion(&name())?;
                m.velocity += j / m.mass;
            }
            "force" => self.motion(&name())?.force = a.vec(1)?,
            "velocity" => self.motion(&name())?.velocity = a.vec(1)?,
            "spin" => self.motion(&name())?.spin = a.vec(1)? * (std::f64::consts::PI / 180.0),
            "drag_set" => {
                self.motion(&name())?.drag = a.num(1)?.max(0.0) * a.num(2)?.max(0.0);
            }
            "accelerate" => {
                let f = [a.spot(0)?, a.spot(1)?, a.spot(2)?];
                let any = f.iter().any(|f| f.constant() != Some(0.0));
                self.pull = any.then_some(f);
            }
            "spring" | "rope" => {
                let (x, y) = (name(), a.text(1));
                if x == y {
                    return Err("別の物とつないでください".into());
                }
                for n in [&x, &y] {
                    if self.find(n)?.motion.is_none() {
                        return Err(format!(
                            "「{n}」は物理の物ではありません。先に「動く物にする」か「固定した物にする」を使います"
                        ));
                    }
                }
                let tie = if op == "rope" {
                    Tie::Rope(positive(a.num(2)?, "長さ")?)
                } else {
                    Tie::Spring(a.vec(2)?.max(DVec3::ZERO).to_array())
                };
                if self.ties.len() >= 5000 {
                    return Err("つなぎが多すぎます（5000 まで）".into());
                }
                self.ties.push((x, y, tie));
            }
            "unlink" => {
                let (x, y) = (name(), a.text(1));
                let same =
                    |t: &(String, String, Tie)| (t.0 == x && t.1 == y) || (t.0 == y && t.1 == x);
                self.ties.retain(|t| !same(t));
            }
            "floor" => self.floor = a.text(0) == "1",
            _ => return Ok(None),
        }
        Ok(Some(()))
    }

    fn sky(&mut self, op: &str, a: Args) -> Option<Done> {
        self.sky_try(op, a).transpose()
    }

    fn sky_try(&mut self, op: &str, a: Args) -> Result<Option<()>, String> {
        let world = &mut self.base.world;
        let own = &mut self.base.own;
        let on = |i: usize| a.text(i) == "1";
        let far = match world.sky {
            Sky::Physical { visibility, .. } => visibility,
            _ => 40.0,
        };
        match op {
            "sky_sun" => {
                let (elevation, azimuth) = (a.num(0)?, a.num(1)?);
                // In Tokyo the Sun gets to 66° in April and to 78° in June.
                let days = ["2026-04-20T00:30:00Z", "2026-06-21T00:30:00Z"];
                let turned = days.iter().find_map(|day| {
                    let start = Sky::Physical {
                        latitude: 35.68,
                        longitude: 139.77,
                        utc: (*day).into(),
                        north: 0.0,
                        visibility: far,
                    };
                    let mut sky = start.clone();
                    echo_studio::render::build::sun_at(&mut sky, elevation, azimuth);
                    (sky != start && elevation >= 1.0).then_some(sky)
                });
                world.sky = turned.ok_or("太陽の高さは 1〜77 度にしてください")?;
                own.sky = None;
            }
            "sky_place" => {
                let (latitude, longitude) = (a.num(0)?, a.num(1)?);
                if latitude.abs() > 90.0 || longitude.abs() > 180.0 {
                    return Err("緯度は −90〜90、経度は −180〜180 です".into());
                }
                world.sky = Sky::Physical {
                    latitude,
                    longitude,
                    utc: a.text(2).trim().into(),
                    north: a.num(3)?,
                    visibility: far,
                };
                own.sky = None;
            }
            "sky_own" => {
                let radiance = a.place(0)?;
                // For the quick view, about what comes from above.
                let ways = [
                    [0.0, 1.0, 0.0],
                    [0.8, 0.6, 0.0],
                    [-0.8, 0.6, 0.0],
                    [0.0, 0.6, 0.8],
                ];
                let light = data::luminance(|nm| {
                    let sum = ways
                        .iter()
                        .map(|w| radiance.at(&[w[0], w[1], w[2], nm]).max(0.0));
                    sum.sum::<f64>() / ways.len() as f64
                });
                world.sky = Sky::Uniform(light);
                own.sky = Some(Arc::new(OwnSky {
                    radiance,
                    sun: None,
                }));
            }
            "sky_disk" => {
                let Some(sky) = &mut own.sky else {
                    return Err("先に「空からの光を…にする」を使います".into());
                };
                let sun = OwnSun {
                    elevation: a.num(0)?.clamp(-90.0, 90.0),
                    azimuth: a.num(1)?,
                    through: a.place(2)?,
                };
                sun.spectrum()?;
                Arc::make_mut(sky).sun = Some(sun);
            }
            "sky_far" => {
                let km = positive(a.num(0)?, "見通し")?;
                let Sky::Physical { visibility, .. } = &mut world.sky else {
                    return Err("見通しは、晴れた空のときだけ変えられます".into());
                };
                *visibility = km;
            }
            "ground_on" => {
                self.ground.get_or_insert_with(|| Arc::new(plain(0.3)));
            }
            "ground_off" => self.ground = None,
            "air_on" => {
                let old = world.air.unwrap_or_default();
                world.air = Some(Air {
                    celsius: a.num(0)?.clamp(-60.0, 60.0),
                    humidity: a.num(1)?.clamp(0.0, 100.0),
                    ..old
                });
            }
            "air_off" => world.air = None,
            "air_wind" => self.air()?.wind = [a.num(0)?, a.num(1)?],
            "air_haze" => self.air()?.haze = on(0),
            "air_open" => self.air()?.open = on(0),
            "air_time" => self.air()?.time = Some(a.num(0)?.max(0.0)),
            "air_layers" => {
                self.air()?.layers = [a.num(0)?.max(0.0), a.num(1)?.max(0.0)];
            }
            "air_box" => {
                let s = a.vec(0)?;
                if s.min_element() <= 0.0 {
                    return Err("範囲は 0 より大きくしてください".into());
                }
                let cells = a.num(3)?.round().clamp(16.0, 300.0) as usize;
                let air = self.air()?;
                air.range = Some([[-0.5 * s.x, 0.0, -0.5 * s.z], [0.5 * s.x, s.y, 0.5 * s.z]]);
                air.cells = cells;
            }
            "world_set" => {
                let (id, v) = (a.text(0), a.num(1)?);
                self.change(|c| {
                    c.insert(id, v);
                })?;
            }
            "world_scale" => {
                let (id, k) = (a.text(0), a.num(1)?);
                let real = library::params().si_value(&id).map_err(|e| e.to_string())?;
                self.change(|c| {
                    c.insert(id, real * k);
                })?;
            }
            "world_reset" => {
                world.changes.remove(&a.text(0));
            }
            "world_real" => world.changes.clear(),
            _ => return Ok(None),
        }
        Ok(Some(()))
    }

    fn shoot(&mut self, op: &str, a: Args) -> Option<Done> {
        self.shoot_try(op, a).transpose()
    }

    fn shoot_try(&mut self, op: &str, a: Args) -> Result<Option<()>, String> {
        let on = |i: usize| a.text(i) == "1";
        if op == "size" {
            let side = |i: usize| a.num(i).map(|x| x.round().clamp(16.0, 8192.0) as u32);
            (self.base.render.width, self.base.render.height) = (side(0)?, side(1)?);
            return Ok(Some(()));
        }
        if matches!(op, "cam_look_at" | "cam_frame" | "cam_follow") {
            let [lo, hi] = self.bounds(&a.text(0))?;
            let aspect = f64::from(self.base.render.width) / f64::from(self.base.render.height);
            let c = &mut self.base.camera;
            if op == "cam_frame" {
                echo_studio::gui::view::frame_box(c, [lo, hi], aspect);
            } else {
                c.target = 0.5 * (lo + hi);
            }
            self.camera_follow = (op == "cam_follow").then(|| a.text(0));
            return Ok(Some(()));
        }
        let c: &mut Camera = &mut self.base.camera;
        let d: &mut Develop = &mut self.base.develop;
        match op {
            "cam_to" => {
                c.eye = place(a.vec(0)?)?;
                self.camera_glide = None;
            }
            "cam_look" => {
                c.target = place(a.vec(0)?)?;
                self.camera_follow = None;
            }
            "cam_unfollow" => self.camera_follow = None,
            "cam_orbit" => {
                let q = DQuat::from_rotation_y(a.num(0)?.to_radians());
                c.eye = c.target + q * (c.eye - c.target);
                self.camera_glide = None;
            }
            "cam_lens" => c.focal_mm = a.num(0)?.clamp(4.0, 2000.0),
            "cam_sensor" => c.sensor_mm = a.num(0)?.clamp(1.0, 200.0),
            "cam_f" => c.f_number = a.num(0)?.clamp(0.7, 128.0),
            "cam_focus" => c.focus = Some(a.num(0)?).filter(|&m| m > 0.0),
            "cam_roll" => c.roll = a.num(0)?,
            "cam_polarizer" => c.polarizer_deg = on(0).then_some(a.num(1)?),
            "cam_auto" => d.exposure = Exposure::Auto(a.num(0)?.clamp(-20.0, 20.0)),
            "cam_shutter" => {
                d.exposure = Exposure::Manual(positive(a.num(0)?, "シャッターの時間")?);
                d.iso = positive(a.num(1)?, "ISO")?;
            }
            "cam_white" => {
                let k = a.num(0)?;
                d.auto_white = k <= 0.0;
                d.white_k = (k > 0.0).then(|| k.clamp(1000.0, 40_000.0));
            }
            "cam_develop" => {
                let v = a.num(1)?;
                match a.text(0).as_str() {
                    "glare" => d.glare = v.clamp(0.0, 100.0),
                    "denoise" => d.denoise = v.clamp(0.0, 2.0),
                    "local" => d.local = v.clamp(0.0, 1.0),
                    _ => d.grain = v != 0.0,
                }
            }
            "cam_tone" => {
                d.tone = match a.text(0).as_str() {
                    "Clip" => Tone::Clip,
                    "SoftHighlights" => Tone::SoftHighlights,
                    _ => Tone::Camera,
                }
            }
            _ => return Ok(None),
        }
        Ok(Some(()))
    }
}

fn missing(name: &str) -> String {
    if name == GROUND {
        return "「地面」は、素材と「触れている」のブロックでだけ使えます".into();
    }
    format!("「{name}」という名前の物が、舞台にありません")
}

/// Kinetic energy, J.
fn energy(t: &Thing) -> f64 {
    let (Some(m), Some((hull, _))) = (&t.motion, t.hull()) else {
        return 0.0;
    };
    if m.fixed {
        return 0.0;
    }
    let w = t.rotation.inverse() * m.spin;
    let inertia = match hull {
        Hull::Ball(r) => DVec3::splat(0.4 * r * r),
        Hull::Box(h) => {
            let q = h * h;
            DVec3::new(q.y + q.z, q.z + q.x, q.x + q.y) / 3.0
        }
    };
    0.5 * m.mass * (m.velocity.length_squared() + inertia.dot(w * w))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::Take;
    use crate::formula::testing;
    use crate::program::Asset;

    /// Runs a block with values for its slots; the rest are the defaults.
    fn act(s: &mut Stage, op: &str, values: &[&str]) -> Done {
        s.act(op, Args(&args(op, values)))
    }

    fn args(op: &str, values: &[&str]) -> Vec<Value> {
        let spec = crate::blocks::find(op).unwrap();
        spec.slots()
            .enumerate()
            .map(|(i, (_, take, d))| {
                let v = values.get(i).map_or_else(|| d.value(), |v| Value::from(*v));
                match take {
                    Take::Num | Take::Field => testing::value(&v.text()),
                    _ => v,
                }
            })
            .collect()
    }

    fn num(s: &Stage, op: &str, values: &[&str]) -> f64 {
        s.ask(op, Args(&args(op, values))).unwrap().num().unwrap()
    }

    fn stage() -> Stage {
        Stage::new(&Project::default())
    }

    /// Box with its middle at a place.
    fn put_box(s: &mut Stage, name: &str, at: [&str; 3], size: [&str; 3]) {
        let v = [
            "1", name, at[0], at[1], at[2], size[0], size[1], size[2], "4",
        ];
        act(s, "put_solid", &v).unwrap();
    }

    fn put_ball(s: &mut Stage, name: &str, at: [&str; 3], wide: &str) {
        let f = format!("{wide}/2-length(x,y,z)");
        let v = [&f, name, at[0], at[1], at[2], wide, wide, wide, "24"];
        act(s, "put_solid", &v).unwrap();
    }

    #[test]
    fn things_become_a_document() {
        let mut s = stage();
        put_ball(&mut s, "玉", ["0", "2", "0"], "1");
        act(&mut s, "put_gas", &["煙"]).unwrap();
        act(&mut s, "put_source", &["もと"]).unwrap();
        act(
            &mut s,
            "mat_conductor",
            &["玉", "data(\"Au.n\")", "data(\"Au.k\")"],
        )
        .unwrap();
        act(&mut s, "mat_grooves", &["玉"]).unwrap();
        let mut d = s.document();
        d.check().unwrap();
        assert_eq!(
            (d.objects.len(), d.own.gases.len(), d.own.sources.len()),
            (1, 1, 1)
        );
        let gold = d.materials.last().unwrap();
        let Stuff::Metal { grooves, .. } = &gold.own.as_ref().unwrap().stuff else {
            panic!()
        };
        assert_eq!(grooves.as_ref().unwrap().0, 1600.0 * 1e-9);
        // Gold is yellow in the quick view, too.
        let BaseColor::Rgb {
            color: [r, _, b], ..
        } = gold.base
        else {
            panic!()
        };
        assert!(r > 1.5 * b, "{r} {b}");
        // The next frame shares the mesh, and the same thing again keeps its identity.
        put_ball(&mut s, "玉", ["1", "2", "0"], "1");
        let e = s.document();
        assert!(Arc::ptr_eq(&d.meshes[0], &e.meshes[0]));
        assert_eq!(d.objects[0].id, e.objects[0].id);
        assert!(
            act(&mut s, "mat_matte", &["煙"])
                .unwrap_err()
                .contains("気体")
        );
        assert!(act(&mut s, "gas_heat", &["玉"]).is_err());
        assert!(act(&mut s, "remove", &["ない"]).is_err());
    }

    #[test]
    fn materials_are_built_up() {
        let mut s = stage();
        put_box(&mut s, "箱", ["0", "1", "0"], ["1", "1", "1"]);
        let look = |s: &Stage| match &s.find("箱").unwrap().kind {
            Kind::Model(m) => m.look.clone().unwrap(),
            _ => panic!(),
        };
        act(&mut s, "mat_relief", &["箱"]).unwrap();
        act(&mut s, "mat_shine", &["箱", "shine(1,100)"]).unwrap();
        act(&mut s, "mat_film", &["箱"]).unwrap();
        act(&mut s, "mat_film", &["箱", "2"]).unwrap();
        let l = look(&s);
        assert_eq!((l.films.len(), l.films[0].n.constant()), (2, Some(2.0)));
        assert_eq!(l.films[0].thickness.constant(), Some(400.0 * 1e-9));
        // Another body has none of the films, but shines on.
        act(&mut s, "mat_glass", &["箱"]).unwrap();
        act(&mut s, "mat_inside", &["箱", "2", "1"]).unwrap();
        let l = look(&s);
        assert!(l.films.is_empty() && l.shine.is_some() && l.is_solid());
        assert!(act(&mut s, "mat_relief", &["箱"]).is_err());
        assert!(act(&mut s, "mat_grooves", &["箱"]).is_err());
        assert!(act(&mut s, "mat_matte", &["箱", "u"]).is_err());
        assert!(act(&mut s, "mat_shine", &["箱", "0"]).is_ok() && look(&s).shine.is_none());
        // Light cannot go through a thing that is open, nor through the ground.
        act(&mut s, "put_surface", &["u", "0", "v", "幕"]).unwrap();
        assert!(
            act(&mut s, "mat_glass", &["幕"])
                .unwrap_err()
                .contains("閉じた")
        );
        assert!(act(&mut s, "mat_glass", &[GROUND]).is_err());
        act(&mut s, "mat_matte", &[GROUND, "0.2+0.1*noise(x,0,z)"]).unwrap();
        s.document().check().unwrap();
        act(&mut s, "ground_off", &[]).unwrap();
        assert!(act(&mut s, "mat_matte", &[GROUND]).is_err());
    }

    #[test]
    fn shapes_come_from_points_and_have_a_volume() {
        let mut s = stage();
        let list = |v: &[f64]| Value::List(Arc::new(v.iter().map(|x| (*x).into()).collect()));
        let mut a = args("put_hull", &["", "0.5", "玉"]);
        a[0] = list(&[0.0, 1.0, 0.0]);
        s.act("put_hull", Args(&a)).unwrap();
        let v = num(&s, "prop", &["玉", "volume"]);
        assert!((v - std::f64::consts::PI / 6.0).abs() < 0.01, "{v}");
        a[0] = list(&[0.0, 1.0]);
        assert!(
            s.act("put_hull", Args(&a))
                .unwrap_err()
                .contains("3 で割れません")
        );
        put_box(&mut s, "箱", ["0", "0", "0"], ["1", "2", "3"]);
        act(&mut s, "scale_axes", &["箱", "2", "1", "0.5"]).unwrap();
        assert!((num(&s, "prop", &["箱", "volume"]) - 6.0).abs() < 1e-5);
        assert!((num(&s, "prop", &["箱", "area"]) - 20.0).abs() < 1e-4);
        assert!((num(&s, "prop", &["箱", "d"]) - 1.5).abs() < 1e-6);
        assert!(act(&mut s, "scale_axes", &["箱", "0"]).is_err());
        let mut a = args("put_faces", &["", "", "板"]);
        (a[0], a[1]) = (
            list(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            list(&[1.0, 2.0, 3.0]),
        );
        s.act("put_faces", Args(&a)).unwrap();
        assert!((num(&s, "prop", &["板", "area"]) - 0.5).abs() < 1e-7);
        let a = args("prop", &["板", "volume"]);
        assert!(s.ask("prop", Args(&a)).is_err());
    }

    /// A string has its length, tight or slack, and is seen between the things.
    #[test]
    fn strings_are_seen() {
        let (a, b) = (DVec3::new(0.0, 2.0, 0.0), DVec3::new(1.0, 1.5, 0.0));
        let line = hanging(a, b, 2.0);
        let long: f64 = line.windows(2).map(|p| p[0].distance(p[1])).sum();
        assert!((long - 2.0).abs() < 1e-6 && line[0] == a && line[12].distance(b) < 1e-12);
        assert!(line.iter().any(|p| p.y < 1.4));
        assert_eq!(hanging(a, b, 1.0).len(), 2);
        let mut s = stage();
        for (n, x) in [("一", "0"), ("二", "1")] {
            put_ball(&mut s, n, [x, "2", "0"], "0.1");
            act(&mut s, "phys_fixed", &[n]).unwrap();
        }
        act(&mut s, "rope", &["一", "二", "1"]).unwrap();
        let mut d = s.document();
        d.check().unwrap();
        assert_eq!(d.objects.len(), 3);
        let t = d.objects[2].transform.affine();
        let ends = [-0.5, 0.5].map(|y| t.transform_point3(DVec3::new(0.0, y, 0.0)).x);
        assert!(ends[0].min(ends[1]).abs() < 1e-6 && (ends[0].max(ends[1]) - 1.0).abs() < 1e-6);
        assert!(s.name_of(d.objects[2].id).is_none());
    }

    #[test]
    fn what_follows_comes_along() {
        let mut s = stage();
        put_box(&mut s, "箱", ["0", "1", "0"], ["1", "2", "1"]);
        act(&mut s, "put_gas", &["煙", "0", "2.5", "0"]).unwrap();
        act(&mut s, "follow", &["煙", "箱"]).unwrap();
        act(&mut s, "move_by", &["箱", "3", "0", "0"]).unwrap();
        s.settle();
        assert_eq!(num(&s, "prop", &["煙", "x"]), 3.0);
        assert!(act(&mut s, "follow", &["箱", "煙"]).is_err());
        act(&mut s, "unfollow", &["煙"]).unwrap();
        act(&mut s, "move_to", &["箱", "0", "0", "0"]).unwrap();
        s.settle();
        assert_eq!(num(&s, "prop", &["煙", "x"]), 3.0);
    }

    #[test]
    fn hands_and_eyes() {
        let mut s = stage();
        put_box(&mut s, "箱", ["0", "0.5", "0"], ["1", "1", "1"]);
        put_ball(&mut s, "玉", ["5", "3", "0"], "0.4");
        act(&mut s, "on_top", &["玉", "箱"]).unwrap();
        assert!((num(&s, "prop", &["玉", "y"]) - 1.2).abs() < 1e-3);
        assert_eq!(num(&s, "touching", &["玉", "箱"]), 1.0);
        assert_eq!(num(&s, "touching", &["地面", "箱"]), 1.0);
        assert_eq!(num(&s, "touching", &["玉", "地面"]), 0.0);
        act(&mut s, "move_to", &["玉", "3", "0.5", "4"]).unwrap();
        act(&mut s, "face", &["箱", "玉"]).unwrap();
        act(&mut s, "forward", &["箱", "5"]).unwrap();
        assert!(num(&s, "distance", &["箱", "玉"]) < 1e-3);
        act(&mut s, "turn_to", &["箱", "10", "20", "30"]).unwrap();
        for (k, v) in [("rx", 10.0), ("ry", 20.0), ("rz", 30.0)] {
            assert!((num(&s, "prop", &["箱", k]) - v).abs() < 1e-9);
        }
        // About an axis of the world, from the present direction.
        act(&mut s, "turn_to", &["箱", "0", "90", "0"]).unwrap();
        act(&mut s, "turn_about", &["箱", "0", "2", "0", "-30"]).unwrap();
        assert!((num(&s, "prop", &["箱", "ry"]) - 60.0).abs() < 1e-9);
        assert!(act(&mut s, "turn_about", &["箱", "0", "0", "0"]).is_err());
        // A quarter turn to the left from above: from z to x.
        act(&mut s, "cam_to", &["0", "0", "2"]).unwrap();
        act(&mut s, "cam_look", &["0", "0", "0"]).unwrap();
        act(&mut s, "cam_orbit", &["90"]).unwrap();
        assert!((num(&s, "cam_get", &["x"]) - 2.0).abs() < 1e-9);
        act(&mut s, "cam_follow", &["玉"]).unwrap();
        act(&mut s, "move_to", &["玉", "9", "1", "0"]).unwrap();
        s.settle();
        assert!((num(&s, "cam_get", &["tx"]) - 9.0).abs() < 1e-3);
    }

    #[test]
    fn physics_moves_things_and_reports_hits() {
        let mut s = stage();
        put_ball(&mut s, "玉", ["0", "1.1", "0"], "0.2");
        assert!(act(&mut s, "push", &["玉"]).is_err());
        act(&mut s, "phys_on", &["玉", "2", "ball"]).unwrap();
        for _ in 0..12 {
            s.advance(1.0 / 30.0).unwrap();
        }
        assert!(s.take_hits().is_empty());
        let (v, e) = (
            num(&s, "prop", &["玉", "speed"]),
            num(&s, "prop", &["玉", "energy"]),
        );
        assert!(
            (v - 9.798 * 0.4).abs() < 1e-2 && (e - v * v).abs() < 1e-9,
            "{v} {e}"
        );
        for _ in 0..3 {
            s.advance(1.0 / 30.0).unwrap();
        }
        assert_eq!(s.take_hits(), [("玉".to_string(), "地面".to_string())]);
        // On the Moon it takes longer.
        act(&mut s, "world_set", &["env.planet.surface_gravity", "1.62"]).unwrap();
        act(&mut s, "move_to", &["玉", "0", "50", "0"]).unwrap();
        act(&mut s, "velocity", &["玉", "0", "0", "0"]).unwrap();
        // And something pushes to the side, more where it is higher.
        act(&mut s, "accelerate", &["0.02*y", "0", "0"]).unwrap();
        for _ in 0..30 {
            s.advance(1.0 / 30.0).unwrap();
        }
        assert!((num(&s, "prop", &["玉", "vy"]) + 1.62).abs() < 1e-3);
        let v = num(&s, "prop", &["玉", "vx"]);
        assert!((v - 0.995).abs() < 5e-3, "{v}");
        assert!(act(&mut s, "accelerate", &["nm"]).is_err());
        assert!(act(&mut s, "world_set", &["env.planet.surface_gravity", "-5"]).is_err());
        assert_eq!(num(&s, "world_get", &["env.planet.surface_gravity"]), 1.62);
        act(&mut s, "put_gas", &["煙"]).unwrap();
        assert!(act(&mut s, "phys_on", &["煙"]).is_err());
    }

    #[test]
    fn the_sun_goes_where_it_should() {
        let mut s = stage();
        act(&mut s, "sky_sun", &["75", "90"]).unwrap();
        assert!(
            matches!(&s.document().world.sky, Sky::Physical { utc, .. } if utc.starts_with("2026-06-21"))
        );
        act(&mut s, "sky_far", &["10"]).unwrap();
        act(&mut s, "sky_sun", &["10", "90"]).unwrap();
        assert!(
            matches!(s.document().world.sky, Sky::Physical { visibility, .. } if visibility == 10.0)
        );
        assert!(act(&mut s, "sky_sun", &["85", "0"]).is_err());
        // A sky of one's own, and back.
        assert!(act(&mut s, "sky_disk", &[]).is_err());
        act(&mut s, "sky_own", &["shine(1,1000)*max(y,0)"]).unwrap();
        act(&mut s, "sky_disk", &["20"]).unwrap();
        let mut d = s.document();
        d.check().unwrap();
        assert!(d.own.sky.as_ref().unwrap().sun.is_some());
        act(&mut s, "sky_sun", &[]).unwrap();
        assert!(s.document().own.sky.is_none());
    }

    #[test]
    fn models_and_pictures_come_from_the_project() {
        let mut doc = Document::default();
        let mesh = shapes::solid(&even(1.0), DVec3::new(1.0, 2.0, 3.0), 4).unwrap();
        doc.meshes.push(mesh);
        let part = Part {
            name: String::new(),
            mesh: 0,
            material: 0,
        };
        doc.add("m", Transform::default(), ObjectKind::Model(vec![part]));
        let path =
            std::env::temp_dir().join(format!("echo-ide-test-{}.echostudio", std::process::id()));
        echo_studio::project::save(&doc, &path).unwrap();
        let data = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let mut p = Project::default();
        let asset = |name: &str, kind, data: Vec<u8>| Asset {
            name: name.into(),
            kind,
            data: Arc::new(data),
        };
        p.assets.push(asset("家", AssetKind::Model, data));
        p.assets.push(asset("悪", AssetKind::Model, vec![1, 2, 3]));
        p.assets.push(asset("絵", AssetKind::Image, vec![0]));
        let mut s = Stage::new(&p);
        act(&mut s, "put_model", &["家", "家"]).unwrap();
        assert!((num(&s, "prop", &["家", "h"]) - 2.0).abs() < 1e-6);
        assert!(act(&mut s, "put_model", &["悪", "悪"]).is_err());
        // It keeps its own materials until a block changes them.
        let mut d = s.document();
        d.check().unwrap();
        assert!(d.materials.last().unwrap().own.is_none());
        act(&mut s, "mat_matte", &["家"]).unwrap();
        assert!(s.document().materials.last().unwrap().own.is_some());
        assert!(s.picture("ない").is_err());
    }
}
