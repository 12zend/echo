//! The scene that a program builds: things with names, their materials and bodies, the sky and the camera.
//!
//! Every frame it becomes a [`Document`] of echo-studio, which the renderer of echo draws. Nothing here
//! draws or computes a phenomenon itself.
//!
//! Terms: PH-01-039

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use echo_core::units::{Acceleration, Density};
use echo_phenomena::{library, surfaces};
use echo_studio::doc::{
    Air, BaseColor, Camera, Changes, ClearKind, Develop, Document, EmissionColor, EmissionSpec,
    Exposure, ImageData, Interior, Lamp, LampShape, Material, MeshData, MetalKind, Object,
    ObjectKind, Part, Scalar, Sky, TexUse, Tone, Transform,
};
use echo_studio::phenomena::{Finish, Use};
use glam::{DMat3, DQuat, DVec3};

use crate::calc::Args;
use crate::menus::{self, BACKDROP, GROUND};
use crate::physics::{self, Around, Body, FLOOR, Hull, Tie};
use crate::program::{AssetKind, Project};
use crate::shapes;
use crate::value::Value;

type Done = Result<(), String>;

/// Shape with its materials.
#[derive(Debug, Clone)]
struct Model {
    parts: Vec<(Arc<MeshData>, usize)>,
    materials: Vec<Material>,
    images: Vec<ImageData>,
    /// Corners of the box around it.
    bounds: [DVec3; 2],
    /// Plain ball: rolls.
    ball: bool,
}

/// Course of time of a phenomenon.
#[derive(Debug, Clone, Copy)]
struct Play {
    rate: f64,
    again: bool,
}

#[derive(Debug, Clone)]
enum Kind {
    Model(Model),
    Lamp(Lamp),
    Phenomenon {
        what: Use,
        play: Option<Play>,
        /// The program has said which moment to show.
        timed: bool,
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
    drag: bool,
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
    scale: f64,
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
            scale: DVec3::splat(self.scale),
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

    /// Box in its own frame at scale 1. Phenomena are computed for it.
    fn local(&self, world: &Changes, air: Option<&Air>) -> Result<[DVec3; 2], String> {
        Ok(match &self.kind {
            Kind::Model(m) => m.bounds,
            Kind::Lamp(l) => match l.shape {
                LampShape::Panel([w, d]) => {
                    let h = DVec3::new(0.5 * w, 0.005, 0.5 * d);
                    [-h, h]
                }
                LampShape::Ball(r) => [DVec3::splat(-r), DVec3::splat(r)],
            },
            Kind::Phenomenon { what, .. } => {
                let at = echo_studio::phenomena::placement(&self.transform());
                let air = air.map(Air::setup);
                echo_studio::phenomena::wait(what, air.as_ref(), &at, world)?.bounds
            }
        })
    }

    /// Centre in the world and half the extent along the own axes of the box around it.
    fn oriented(&self, [lo, hi]: [DVec3; 2]) -> (DVec3, DVec3) {
        let mid = self.rotation * (0.5 * self.scale * (lo + hi));
        (self.position + mid, 0.5 * self.scale * (hi - lo))
    }

    /// Shape for collisions with its centre, `None` for phenomena.
    fn hull(&self) -> Option<(Hull, DVec3)> {
        let ball = match &self.kind {
            Kind::Phenomenon { .. } => return None,
            Kind::Model(m) => m.ball,
            Kind::Lamp(l) => matches!(l.shape, LampShape::Ball(_)),
        };
        let bounds = self.local(&Changes::new(), None).ok()?;
        let (center, half) = self.oriented(bounds);
        // A sheet needs some thickness to be hit.
        let half = half.max(DVec3::splat(1e-3));
        let hull = if ball {
            Hull::Ball(half.x)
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
            drag: false,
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
    ground: Option<Material>,
    images: Vec<ImageData>,
    /// Document with the world, the camera and the settings, without things.
    base: Document,
    panorama: Option<ImageData>,
    models: HashMap<String, Model>,
    pictures: HashMap<String, ImageData>,
    broken: HashMap<String, String>,
    ties: Vec<(String, String, Tie)>,
    floor: bool,
    touching: BTreeSet<(String, String)>,
    hits: Vec<(String, String)>,
    camera_glide: Option<Glide>,
    camera_follow: Option<String>,
}

fn rgb(text: &str) -> Result<[f32; 3], String> {
    let c = menus::color(text).ok_or_else(|| format!("「{text}」は色ではありません"))?;
    // IEC 61966-2-1
    Ok(c.map(|v| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    }))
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

/// Name of the material of a shape before a block gives it one.
const BARE: &str = "石こう";

/// Material from the list of echo.
fn finish(id: &str, name: &str) -> Material {
    let mut m = Material::matte(name, [0.2; 3]);
    m.finish = Some(Finish {
        id: id.into(),
        inputs: BTreeMap::new(),
    });
    m
}

fn place(p: DVec3) -> Result<DVec3, String> {
    (p.abs().max_element() <= FAR)
        .then_some(p)
        .ok_or_else(|| "場所が遠すぎます（1000000 km まで）".into())
}

fn axis(name: &str) -> DVec3 {
    match name {
        "x" => DVec3::X,
        "y" => DVec3::Y,
        _ => DVec3::Z,
    }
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
        ball: false,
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
            ground: Some(finish("concrete", GROUND)),
            images: Vec::new(),
            base,
            panorama: None,
            models: HashMap::new(),
            pictures: HashMap::new(),
            broken: HashMap::new(),
            ties: Vec::new(),
            floor: true,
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
        doc.images.clone_from(&self.images);
        if let Some(m) = &self.ground {
            doc.world.ground = Some(doc.materials.len());
            doc.materials.push(m.clone());
        }
        if let (Sky::Panorama { image, .. }, Some(p)) = (&mut doc.world.sky, &self.panorama) {
            *image = doc.images.len();
            doc.images.push(p.clone());
        }
        for t in &self.things {
            let kind = match &t.kind {
                Kind::Lamp(l) => ObjectKind::Lamp(*l),
                Kind::Phenomenon { what, .. } => ObjectKind::Phenomenon(what.clone()),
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
            let Ok(mesh) = shapes::mesh("cylinder", [1.0; 3]) else {
                return;
            };
            if parts == 0 {
                doc.meshes.push(mesh);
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
            Kind::Lamp(_) => "明かり",
            Kind::Phenomenon { what, .. } => {
                echo_phenomena::find(&what.id).map_or("現象", |p| p.label)
            }
        };
        self.things
            .iter()
            .map(|t| (t.name.clone(), kind(t), t.position))
            .collect()
    }

    /// Whether something goes on without a step of the program.
    pub fn moving(&self) -> bool {
        self.camera_glide.is_some()
            || self.things.iter().any(|t| {
                t.glide.is_some()
                    || t.motion.as_ref().is_some_and(|m| !m.fixed)
                    || matches!(&t.kind, Kind::Phenomenon { play: Some(_), .. })
            })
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
            scale: 1.0,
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

    fn phenomenon(&self, id: &str) -> Result<Kind, String> {
        let p =
            echo_phenomena::find(id).ok_or_else(|| format!("現象「{id}」はこの版にありません"))?;
        Ok(Kind::Phenomenon {
            what: Use {
                id: p.id.into(),
                inputs: BTreeMap::new(),
                // Somewhere in the middle there is something to see.
                time: 0.5 * p.duration.unwrap_or(0.0),
            },
            play: None,
            timed: false,
        })
    }

    /// Corners of the box around a thing in the world.
    fn bounds(&self, name: &str) -> Result<[DVec3; 2], String> {
        let t = self.find(name)?;
        let world = &self.base.world;
        let (c, h) = t.oriented(t.local(&world.changes, world.air.as_ref())?);
        let m = DMat3::from_quat(t.rotation);
        let e = m.x_axis.abs() * h.x + m.y_axis.abs() * h.y + m.z_axis.abs() * h.z;
        Ok([c - e, c + e])
    }

    /// Material to change: of the ground, or of all parts of a thing.
    fn material(&mut self, name: &str, mut f: impl FnMut(&mut Material) -> Done) -> Done {
        if name == GROUND {
            let m = self.ground.as_mut().ok_or("地面がありません")?;
            return f(m);
        }
        match &mut self.find_mut(name)?.kind {
            Kind::Model(m) => m.materials.iter_mut().try_for_each(f),
            Kind::Lamp(_) => Err(format!(
                "「{name}」は明かりです。明るさと色は、明かりのブロックで変えます"
            )),
            Kind::Phenomenon { .. } => Err(format!(
                "「{name}」は現象です。見た目は、現象の入力で変えます"
            )),
        }
    }

    /// Replaces the material. What shines goes on shining.
    fn dress(&mut self, name: &str, new: &Material) -> Done {
        self.material(name, |m| {
            let emission = m.emission.take();
            *m = new.clone();
            m.emission = emission.filter(|_| m.finish.is_none());
            Ok(())
        })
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

    /// Lets time pass: physics, movements and phenomena.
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
            if let Kind::Phenomenon {
                what,
                play: Some(p),
                ..
            } = &mut t.kind
            {
                let length = echo_phenomena::find(&what.id)
                    .and_then(|p| p.duration)
                    .unwrap_or(0.0);
                what.time += p.rate * dt;
                if p.again && length > 0.0 {
                    what.time = what.time.rem_euclid(length);
                } else {
                    what.time = what.time.clamp(0.0, length);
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
            let c = t.hull().map_or(t.position, |h| h.1);
            self.base.camera.target = c;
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
        let params = echo_studio::phenomena::params(&self.base.world.changes)?;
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
        };
        let mut bodies: Vec<Body> = who.iter().filter_map(|&i| self.things[i].body()).collect();
        if bodies.len() != who.len() {
            return Err("現象は物理では動かせません".into());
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
                .ok_or_else(|| format!("「{n}」は現象なので、触れたかどうかを調べられません"))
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
            "ph_get" => {
                let (name, key) = (a.text(0), a.text(1));
                let Kind::Phenomenon { what, .. } = &self.find(&name)?.kind else {
                    return Err(not_phenomenon(&name));
                };
                let i = input(&what.id, &key)?;
                what.inputs.get(&key).copied().unwrap_or(i.default).into()
            }
            "ph_now" | "ph_length" => {
                let name = a.text(0);
                let Kind::Phenomenon { what, .. } = &self.find(&name)?.kind else {
                    return Err(not_phenomenon(&name));
                };
                if op == "ph_now" {
                    what.time
                } else {
                    let p = echo_phenomena::find(&what.id);
                    p.and_then(|p| p.duration).unwrap_or(0.0)
                }
                .into()
            }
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
                    "scale" => t.scale,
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
                let center = |n: &str| -> Result<DVec3, String> {
                    let t = self.find(n)?;
                    Ok(t.hull().map_or(t.position, |h| h.1))
                };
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
                let p = echo_studio::phenomena::params(&self.base.world.changes)?;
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
            "put_shape" => {
                let size = a.vec(5)?;
                let shape = a.text(0);
                let mesh = shapes::mesh(&shape, size.to_array())?;
                // A sheet is as deep as a sheet is.
                let bounds = mesh.bounds().unwrap_or_default().map(|p| p.as_dvec3());
                let even = size.max_element() - size.min_element() < 1e-6 * size.max_element();
                let model = Model {
                    parts: vec![(mesh, 0)],
                    materials: vec![finish("plaster", BARE)],
                    images: Vec::new(),
                    bounds,
                    ball: shape == "ball" && even,
                };
                self.put(&a.text(1), a.vec(2)?, Kind::Model(model))?;
            }
            "put_phenomenon" => {
                let kind = self.phenomenon(&a.text(0))?;
                self.put(&a.text(1), a.vec(2)?, kind)?;
            }
            "put_on" => {
                let (name, to) = (a.text(1), a.text(2));
                let kind = self.phenomenon(&a.text(0))?;
                if name.trim() == to {
                    return Err("重ねる物には、別の名前を付けてください".into());
                }
                let t = self.find(&to)?;
                let base = t.position;
                let foot = if matches!(t.kind, Kind::Phenomenon { .. }) {
                    base
                } else {
                    let [lo, hi] = self.bounds(&to)?;
                    DVec3::new(0.5 * (lo.x + hi.x), lo.y, 0.5 * (lo.z + hi.z))
                };
                self.put(&name, foot, kind)?;
                self.find_mut(name.trim())?.follow = Some((to, foot - base));
            }
            "put_lamp" => {
                let size = positive(a.num(7)?, "大きさ")?;
                let lamp = Lamp {
                    shape: if a.text(0) == "panel" {
                        LampShape::Panel([size; 2])
                    } else {
                        LampShape::Ball(0.5 * size)
                    },
                    lumens: a.num(5)?.max(0.0),
                    color: EmissionColor::Blackbody(a.num(6)? as f32),
                };
                self.put(&a.text(1), a.vec(2)?, Kind::Lamp(lamp))?;
            }
            "lamp_set" | "lamp_color" => {
                let name = a.text(0);
                let Kind::Lamp(l) = &mut self.find_mut(&name)?.kind else {
                    return Err(format!("「{name}」は明かりではありません"));
                };
                if op == "lamp_set" {
                    l.lumens = a.num(1)?.max(0.0);
                    l.color = EmissionColor::Blackbody(a.num(2)? as f32);
                } else {
                    l.color = EmissionColor::Rgb(rgb(&a.text(1))?);
                }
            }
            "put_model" => {
                let id = a.text(0);
                let Some(m) = self.models.get(&id).cloned() else {
                    let why = self.broken.get(&id).cloned();
                    return Err(why.unwrap_or_else(|| format!("モデル「{id}」がありません")));
                };
                self.put(&a.text(1), a.vec(2)?, Kind::Model(m))?;
            }
            "put_place" => {
                let kind = self.phenomenon(&a.text(0))?;
                self.put(BACKDROP, DVec3::ZERO, kind)?;
                // The place has a ground of its own.
                self.ground = None;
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
            "ph_view" => {
                self.settle();
                let name = a.text(0);
                let id = self.find(&name)?.id;
                if !matches!(self.find(&name)?.kind, Kind::Phenomenon { .. }) {
                    return Err(not_phenomenon(&name));
                }
                let mut doc = self.document();
                let known = doc.objects.len();
                doc.show(id);
                self.base.camera = doc.camera;
                self.base.world.sky = doc.world.sky.clone();
                self.camera_follow = None;
                self.camera_glide = None;
                self.ground = doc.world.ground.map(|g| doc.materials[g].clone());
                // The surroundings of the example come as a thing of their own.
                if let Some(o) = doc.objects.get(known)
                    && let ObjectKind::Phenomenon(u) = &o.kind
                {
                    let kind = self.phenomenon(&u.id)?;
                    self.put(BACKDROP, o.transform.position, kind)?;
                }
            }
            "ph_set" | "ph_reset" | "ph_time" | "ph_play" | "ph_pause" => {
                let name = a.text(0);
                let Kind::Phenomenon { what, play, timed } = &mut self.find_mut(&name)?.kind else {
                    return Err(not_phenomenon(&name));
                };
                let p = echo_phenomena::find(&what.id).ok_or("この現象はありません")?;
                let still = || format!("「{}」は、時間で変わる現象ではありません", p.label);
                match op {
                    "ph_set" => {
                        let key = a.text(1);
                        let i = input(&what.id, &key)?;
                        what.inputs.insert(key, a.num(2)?.clamp(i.min, i.max));
                    }
                    "ph_reset" => what.inputs.clear(),
                    "ph_time" => {
                        what.time = a.num(1)?.clamp(0.0, p.duration.ok_or_else(still)?);
                        *timed = true;
                    }
                    "ph_play" => {
                        p.duration.ok_or_else(still)?;
                        if !*timed {
                            what.time = 0.0;
                            *timed = true;
                        }
                        *play = Some(Play {
                            rate: a.num(1)?,
                            again: a.text(2) == "loop",
                        });
                    }
                    _ => *play = None,
                }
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
        let rough = |i: usize| a.num(i).map(|x| Scalar::new(x.clamp(0.0, 1.0) as f32));
        match op {
            "mat_color" => self.dress(&name, &Material::matte(&*name, rgb(&a.text(1))?)),
            "mat_image" => {
                let id = a.text(1);
                let image = self
                    .pictures
                    .get(&id)
                    .cloned()
                    .ok_or_else(|| format!("画像「{id}」がありません"))?;
                if name == GROUND {
                    return Err("地面には画像を貼れません。板を置いて貼ってください".into());
                }
                let mut new = Material::matte(&*name, [1.0; 3]);
                new.base = BaseColor::Rgb {
                    color: [1.0; 3],
                    texture: Some(TexUse::new(0, echo_studio::doc::ColorSpace::Srgb)),
                };
                self.dress(&name, &new)?;
                if let Kind::Model(m) = &mut self.find_mut(&name)?.kind {
                    m.images = vec![image];
                }
                Ok(())
            }
            "mat_finish" => {
                let id = a.text(1);
                let f = surfaces::find(&id)
                    .ok_or_else(|| format!("素材「{id}」はこの版にありません"))?;
                self.dress(&name, &finish(&id, f.label))
            }
            "mat_input" => {
                let (key, v) = (a.text(1), a.num(2)?);
                self.material(&name, |m| {
                    let f = m.finish.as_mut().ok_or("先に「素材を…にする」を使います")?;
                    let known =
                        surfaces::find(&f.id).and_then(|s| s.inputs.iter().find(|i| i.key == key));
                    let i = known.ok_or_else(|| format!("この素材に入力「{key}」はありません"))?;
                    f.inputs.insert(key.clone(), v.clamp(i.min, i.max));
                    Ok(())
                })
            }
            "mat_metal" => {
                let id = a.text(1);
                let mut new = Material::matte(&*name, library::metal_color(&id).map(|x| x as f32));
                new.metal = MetalKind::Measured(id);
                new.metallic = Scalar::new(1.0);
                new.roughness = rough(2)?;
                self.dress(&name, &new)
            }
            "mat_clear" => {
                let mut new = Material::matte(&*name, [1.0; 3]);
                new.transmission = Scalar::new(1.0);
                new.clear = ClearKind::Measured(a.text(1));
                new.roughness = rough(2)?;
                self.dress(&name, &new)
            }
            "mat_tint" | "mat_cloudy" => {
                let d = positive(a.num(1)?, "長さ")? as f32;
                let color = if op == "mat_tint" {
                    rgb(&a.text(2))?
                } else {
                    [1.0; 3]
                };
                self.material(&name, |m| {
                    if m.transmission.value < 1.0 || m.finish.is_some() {
                        return Err("先に「透明な…にする」を使います".into());
                    }
                    let i = m.interior.get_or_insert(Interior {
                        color: [1.0; 3],
                        distance: d,
                        scattering: 0.0,
                        g: 0.0,
                    });
                    if op == "mat_tint" {
                        (i.color, i.distance) = (color, d);
                    } else {
                        i.scattering = 1.0 / d;
                    }
                    Ok(())
                })
            }
            "mat_surface" => {
                let mut new = Material::matte(&*name, [0.5; 3]);
                new.base = BaseColor::Measured(a.text(1));
                self.dress(&name, &new)
            }
            "mat_glow" | "mat_screen" => {
                let color = if op == "mat_glow" {
                    EmissionColor::Blackbody(a.num(1)?.clamp(800.0, 40_000.0) as f32)
                } else {
                    EmissionColor::Rgb(rgb(&a.text(1))?)
                };
                let nits = a.num(2)?.max(0.0) as f32;
                self.material(&name, |m| {
                    if m.name == BARE {
                        *m = Material::matte(&*name, [0.5; 3]);
                    }
                    if m.finish.is_some() {
                        return Err(
                            "一覧から選んだ素材は光らせられません。先に色のブロックを使います"
                                .into(),
                        );
                    }
                    m.emission = (nits > 0.0).then_some(EmissionSpec {
                        color,
                        luminance: nits,
                        texture: None,
                    });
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
            "turn_by" => {
                let q = DQuat::from_axis_angle(axis(&a.text(1)), a.num(2)?.to_radians());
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
            "scale_to" => {
                let k = positive(a.num(1)?, "大きさ")?;
                if !(1e-6..=1e6).contains(&k) {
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
                let t = self.find_mut(&name())?;
                if t.hull().is_none() {
                    return Err(format!(
                        "「{}」は現象なので、物理では動かせません。箱などの形を置いて隠し、現象をついていかせてください",
                        t.name
                    ));
                }
                let old = t.motion.take().filter(|m| !m.fixed && !fixed);
                t.motion = Some(match old {
                    Some(m) => Motion { mass, ..m },
                    None => Motion {
                        mass,
                        fixed,
                        velocity: DVec3::ZERO,
                        spin: DVec3::ZERO,
                        force: DVec3::ZERO,
                        drag: false,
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
            "drag" => self.motion(&name())?.drag = a.text(1) == "1",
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
            }
            "sky_when" => {
                let (latitude, longitude) = (a.num(0)?, a.num(1)?);
                if latitude.abs() > 90.0 || longitude.abs() > 180.0 {
                    return Err("緯度は −90〜90、経度は −180〜180 です".into());
                }
                world.sky = Sky::Physical {
                    latitude,
                    longitude,
                    utc: a.text(2).trim().into(),
                    north: 0.0,
                    visibility: far,
                };
            }
            "sky_uniform" => world.sky = Sky::Uniform(a.num(0)?.max(0.0)),
            "sky_black" => world.sky = Sky::Black,
            "sky_space" => {
                world.sky = Sky::Space {
                    elevation: a.num(0)?,
                    azimuth: a.num(1)?,
                };
            }
            "sky_image" => {
                let id = a.text(0);
                let image = self.pictures.get(&id);
                self.panorama = Some(
                    image
                        .cloned()
                        .ok_or_else(|| format!("画像「{id}」がありません"))?,
                );
                world.sky = Sky::Panorama {
                    image: 0,
                    luminance: a.num(1)?.max(0.0),
                    rotation: a.num(2)?,
                };
            }
            "sky_far" => {
                let km = positive(a.num(0)?, "見通し")?;
                let Sky::Physical { visibility, .. } = &mut world.sky else {
                    return Err("見通しは、晴れた空のときだけ変えられます".into());
                };
                *visibility = km;
            }
            "ground_on" => self.ground = Some(Material::matte(GROUND, rgb(&a.text(0))?)),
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

fn not_phenomenon(name: &str) -> String {
    format!("「{name}」は現象ではありません")
}

fn input(id: &str, key: &str) -> Result<&'static echo_phenomena::Input, String> {
    let p = echo_phenomena::find(id).ok_or("この現象はありません")?;
    p.inputs
        .iter()
        .find(|i| i.key == key)
        .ok_or_else(|| format!("「{}」に入力「{key}」はありません", p.label))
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
    use crate::program::Asset;

    /// Runs a block with values for its slots; the rest are the defaults.
    fn act(s: &mut Stage, op: &str, values: &[&str]) -> Done {
        s.act(op, Args(&args(op, values)))
    }

    fn args(op: &str, values: &[&str]) -> Vec<Value> {
        let spec = crate::blocks::find(op).unwrap();
        spec.slots()
            .enumerate()
            .map(|(i, (_, _, d))| values.get(i).map_or_else(|| d.value(), |v| Value::from(*v)))
            .collect()
    }

    fn num(s: &Stage, op: &str, values: &[&str]) -> f64 {
        s.ask(op, Args(&args(op, values))).unwrap().num().unwrap()
    }

    fn stage() -> Stage {
        Stage::new(&Project::default())
    }

    #[test]
    fn things_become_a_document() {
        let mut s = stage();
        act(
            &mut s,
            "put_shape",
            &["ball", "玉", "0", "2", "0", "1", "1", "1"],
        )
        .unwrap();
        act(&mut s, "put_phenomenon", &["candle", "火"]).unwrap();
        act(&mut s, "put_lamp", &[]).unwrap();
        act(&mut s, "mat_metal", &["玉", "Au"]).unwrap();
        act(&mut s, "ph_set", &["火", "soot", "1e9"]).unwrap();
        let mut d = s.document();
        d.check().unwrap();
        assert_eq!(d.objects.len(), 3);
        assert_eq!(d.materials[1].metal, MetalKind::Measured("Au".into()));
        let most = input("candle", "soot").unwrap().max;
        assert_eq!(num(&s, "ph_get", &["火", "soot"]), most);
        // The next frame shares the mesh, and the same thing again keeps its identity.
        act(
            &mut s,
            "put_shape",
            &["ball", "玉", "1", "2", "0", "1", "1", "1"],
        )
        .unwrap();
        let e = s.document();
        assert!(Arc::ptr_eq(&d.meshes[0], &e.meshes[0]));
        assert_eq!(d.objects[0].id, e.objects[0].id);
        assert!(
            act(&mut s, "mat_color", &["火"])
                .unwrap_err()
                .contains("現象")
        );
        assert!(act(&mut s, "remove", &["ない"]).is_err());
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
            act(
                &mut s,
                "put_shape",
                &["ball", n, x, "2", "0", "0.1", "0.1", "0.1"],
            )
            .unwrap();
            act(&mut s, "phys_fixed", &[n]).unwrap();
        }
        act(&mut s, "rope", &["一", "二", "1"]).unwrap();
        let mut d = s.document();
        d.check().unwrap();
        assert_eq!(d.objects.len(), 3);
        let t = d.objects[2].transform.affine();
        let ends = [-0.5, 0.5].map(|y| t.transform_point3(DVec3::new(0.0, y, 0.0)).x);
        assert!(ends[0].min(ends[1]).abs() < 1e-9 && (ends[0].max(ends[1]) - 1.0).abs() < 1e-9);
        assert!(s.name_of(d.objects[2].id).is_none());
        // A shape without a material of its own may still glow.
        act(&mut s, "mat_glow", &["一"]).unwrap();
    }

    #[test]
    fn what_follows_comes_along() {
        let mut s = stage();
        act(
            &mut s,
            "put_shape",
            &["box", "箱", "0", "1", "0", "1", "2", "1"],
        )
        .unwrap();
        act(&mut s, "put_on", &["campfire", "火", "箱"]).unwrap();
        assert_eq!(num(&s, "prop", &["火", "y"]), 0.0);
        act(&mut s, "move_by", &["箱", "3", "0", "0"]).unwrap();
        s.settle();
        assert_eq!(num(&s, "prop", &["火", "x"]), 3.0);
        assert!(act(&mut s, "follow", &["箱", "火"]).is_err());
        act(&mut s, "unfollow", &["火"]).unwrap();
        act(&mut s, "move_to", &["箱", "0", "0", "0"]).unwrap();
        s.settle();
        assert_eq!(num(&s, "prop", &["火", "x"]), 3.0);
    }

    #[test]
    fn hands_and_eyes() {
        let mut s = stage();
        act(
            &mut s,
            "put_shape",
            &["box", "箱", "0", "0.5", "0", "1", "1", "1"],
        )
        .unwrap();
        act(
            &mut s,
            "put_shape",
            &["ball", "玉", "5", "3", "0", "0.4", "0.4", "0.4"],
        )
        .unwrap();
        act(&mut s, "on_top", &["玉", "箱"]).unwrap();
        assert!((num(&s, "prop", &["玉", "y"]) - 1.2).abs() < 1e-6);
        assert_eq!(num(&s, "touching", &["玉", "箱"]), 1.0);
        assert_eq!(num(&s, "touching", &["地面", "箱"]), 1.0);
        assert_eq!(num(&s, "touching", &["玉", "地面"]), 0.0);
        act(&mut s, "move_to", &["玉", "3", "0.5", "4"]).unwrap();
        act(&mut s, "face", &["箱", "玉"]).unwrap();
        act(&mut s, "forward", &["箱", "5"]).unwrap();
        assert!(num(&s, "distance", &["箱", "玉"]) < 1e-9);
        act(&mut s, "turn_to", &["箱", "10", "20", "30"]).unwrap();
        for (k, v) in [("rx", 10.0), ("ry", 20.0), ("rz", 30.0)] {
            assert!((num(&s, "prop", &["箱", k]) - v).abs() < 1e-9);
        }
        // A quarter turn to the left from above: from z to x.
        act(&mut s, "cam_to", &["0", "0", "2"]).unwrap();
        act(&mut s, "cam_look", &["0", "0", "0"]).unwrap();
        act(&mut s, "cam_orbit", &["90"]).unwrap();
        assert!((num(&s, "cam_get", &["x"]) - 2.0).abs() < 1e-9);
        act(&mut s, "cam_follow", &["玉"]).unwrap();
        act(&mut s, "move_to", &["玉", "9", "1", "0"]).unwrap();
        s.settle();
        assert_eq!(num(&s, "cam_get", &["tx"]), 9.0);
    }

    #[test]
    fn physics_moves_things_and_reports_hits() {
        let mut s = stage();
        act(
            &mut s,
            "put_shape",
            &["ball", "玉", "0", "1.1", "0", "0.2", "0.2", "0.2"],
        )
        .unwrap();
        assert!(act(&mut s, "push", &["玉"]).is_err());
        act(&mut s, "phys_on", &["玉", "2"]).unwrap();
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
        for _ in 0..30 {
            s.advance(1.0 / 30.0).unwrap();
        }
        assert!((num(&s, "prop", &["玉", "vy"]) + 1.62).abs() < 1e-3);
        assert!(act(&mut s, "world_set", &["env.planet.surface_gravity", "-5"]).is_err());
        assert_eq!(num(&s, "world_get", &["env.planet.surface_gravity"]), 1.62);
        act(&mut s, "put_phenomenon", &["candle", "火"]).unwrap();
        assert!(act(&mut s, "phys_on", &["火"]).is_err());
    }

    #[test]
    fn time_of_a_phenomenon() {
        let mut s = stage();
        let p = echo_phenomena::entries()
            .find(|p| p.duration.is_some())
            .unwrap();
        let length = p.duration.unwrap();
        act(&mut s, "put_phenomenon", &[p.id, "変"]).unwrap();
        assert_eq!(num(&s, "ph_now", &["変"]), 0.5 * length);
        act(&mut s, "ph_play", &["変", "1", "hold"]).unwrap();
        s.advance(0.25 * length).unwrap();
        assert!((num(&s, "ph_now", &["変"]) - 0.25 * length).abs() < 1e-9 * length);
        s.advance(length).unwrap();
        assert_eq!(num(&s, "ph_now", &["変"]), length);
        act(&mut s, "put_phenomenon", &["candle", "火"]).unwrap();
        assert!(act(&mut s, "ph_play", &["火"]).is_err());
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
    }

    #[test]
    fn models_and_pictures_come_from_the_project() {
        let mut doc = Document::default();
        doc.meshes
            .push(shapes::mesh("box", [1.0, 2.0, 3.0]).unwrap());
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
        assert_eq!(num(&s, "prop", &["家", "h"]), 2.0);
        assert!(act(&mut s, "put_model", &["悪", "悪"]).is_err());
        act(&mut s, "put_shape", &["sheet", "幕"]).unwrap();
        act(&mut s, "mat_image", &["幕", "絵"]).unwrap();
        act(&mut s, "sky_image", &["絵"]).unwrap();
        let mut d = s.document();
        d.check().unwrap();
        assert_eq!(d.images.len(), 2);
    }
}
