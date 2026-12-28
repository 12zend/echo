//! Phenomena of `echo-phenomena` in a document: they are computed once, away from the window, and kept.
//!
//! Terms: PH-08-001, PH-31-011

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use echo_core::math::Vec3;
use echo_light::geometry::{Herd, HerdCopy, Mesh, Shape, icosphere};
use echo_light::integrator::{PrimitiveShape, SpectralSurface};
use echo_params::{Overrides, ParamSet};
use echo_phenomena::air::Setup;
use echo_phenomena::gallery::{Light, Setting};
use echo_phenomena::{Input, Parts, Phenomenon, Placement};
use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::doc::{Changes, Document, MeshData, Sky, Transform};
use crate::library;

/// Phenomenon of the catalogue as an object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Use {
    /// Name in the catalogue.
    pub id: String,
    /// Inputs that differ from the real defaults.
    #[serde(default)]
    pub inputs: BTreeMap<String, f64>,
    /// Time since its start, s.
    #[serde(default)]
    pub time: f64,
}

/// Finish of the catalogue in place of a material.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Finish {
    /// Name in the list.
    pub id: String,
    /// Inputs that differ from the real defaults.
    #[serde(default)]
    pub inputs: BTreeMap<String, f64>,
}

/// Inputs as the catalogue takes them.
pub fn pairs(inputs: &BTreeMap<String, f64>) -> Vec<(String, f64)> {
    inputs.iter().map(|(k, &v)| (k.clone(), v)).collect()
}

/// Parameters of a world with changes. The last few sets are kept.
///
/// # Errors
/// Fails for an unknown parameter or a value outside its range.
///
/// Terms: PH-01-039
pub fn params(changes: &Changes) -> Result<Arc<ParamSet>, String> {
    static KEPT: Mutex<Vec<(Changes, Arc<ParamSet>)>> = Mutex::new(Vec::new());
    let mut kept = lock(&KEPT);
    if let Some(k) = kept.iter().find(|k| k.0 == *changes) {
        return Ok(k.1.clone());
    }
    let mut all = Overrides::new();
    for (id, &value) in changes {
        all.set(id, value);
    }
    let set = library::registry()
        .with_overrides(&all)
        .map_err(|e| format!("もしもの値: {e}"))?;
    kept.truncate(7);
    kept.insert(0, (changes.clone(), Arc::new(set)));
    Ok(kept[0].1.clone())
}

/// Inputs that the air of the scene decides, when there is one.
pub const OF_AIR: [&str; 5] = ["wind", "draught", "room", "humidity", "stability"];

/// Whether the user can set an input of an entry in a scene with a shared air.
pub fn own_input(entry: &Phenomenon, i: &Input) -> bool {
    use echo_phenomena::Group;
    !(OF_AIR.contains(&i.key) || entry.group == Group::Air && i.key == "seed")
}

/// Piece of the light view: a mesh with a colour, and whether it shines.
#[derive(Debug, Clone)]
pub struct Piece {
    /// Shape in the frame of the object.
    pub mesh: Arc<MeshData>,
    /// Linear colour.
    pub color: [f32; 3],
    /// Metal.
    pub metal: bool,
    /// Gives off light.
    pub shines: bool,
}

/// Computed phenomenon in its own frame.
#[derive(Debug)]
pub struct Built {
    /// For the renderer.
    pub parts: Parts,
    /// For the light view.
    pub pieces: Vec<Piece>,
    /// Corners of the box around it, m.
    pub bounds: [DVec3; 2],
}

/// What a computation depends on. The air is that of the scene, seen from the object.
#[derive(Debug, Clone, PartialEq)]
struct Key {
    what: Use,
    air: Option<Setup>,
    scale: u64,
    changes: Changes,
}

impl Key {
    fn new(what: &Use, air: Option<&Setup>, at: &Placement, changes: &Changes) -> Self {
        let mut what = what.clone();
        let air = air.map(|a| {
            if let Some(p) = echo_phenomena::find(&what.id) {
                // What the air decides cannot be said twice.
                what.inputs
                    .retain(|k, _| p.inputs.iter().any(|i| i.key == k && own_input(p, i)));
                if p.group == echo_phenomena::Group::Air {
                    what.time = 0.0;
                }
            }
            a.seen_from(at)
        });
        let scale = if air.is_some() { at.scale.to_bits() } else { 0 };
        let changes = changes.clone();
        Self {
            what,
            air,
            scale,
            changes,
        }
    }

    fn compute(&self) -> Result<Built, String> {
        let entry = echo_phenomena::find(&self.what.id)
            .ok_or_else(|| format!("現象「{}」はこの版にありません", self.what.id))?;
        let still = Placement::default();
        let parts = entry.build_in(
            &*params(&self.changes)?,
            &pairs(&self.what.inputs),
            self.what.time,
            self.air.as_ref().map(|a| (a, &still)),
        )?;
        Ok(built(parts))
    }
}

enum State {
    Working,
    Done(Result<Arc<Built>, String>),
}

/// Results, most recently used last.
#[derive(Default)]
struct Store {
    list: Vec<(Key, State)>,
    /// Asked for by the window, not started yet: the latest wish of each object.
    wishes: HashMap<u64, Key>,
}

struct Shared {
    store: Mutex<Store>,
    change: Condvar,
    notify: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
}

/// Most results kept.
const KEEP: usize = 48;

fn shared() -> &'static Shared {
    static S: OnceLock<Shared> = OnceLock::new();
    S.get_or_init(|| {
        std::thread::spawn(work);
        Shared {
            store: Mutex::default(),
            change: Condvar::new(),
            notify: Mutex::new(None),
        }
    })
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Called after each finished computation.
pub fn on_change(f: impl Fn() + Send + Sync + 'static) {
    *lock(&shared().notify) = Some(Box::new(f));
}

/// Works through the wishes of the window.
fn work() {
    let s = shared();
    loop {
        let key = {
            let mut store = lock(&s.store);
            loop {
                let next = store.wishes.keys().next().copied();
                if let Some(key) = next.and_then(|id| store.wishes.remove(&id)) {
                    break key;
                }
                store = s
                    .change
                    .wait(store)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };
        let _ = get(&key);
        if let Some(f) = &*lock(&s.notify) {
            f();
        }
    }
}

/// The result, computed here if nobody has or is at it.
fn get(key: &Key) -> Result<Arc<Built>, String> {
    let s = shared();
    let mut store = lock(&s.store);
    loop {
        match store.list.iter().position(|e| e.0 == *key) {
            None => break,
            Some(i) => {
                if let State::Done(r) = &store.list[i].1 {
                    let r = r.clone();
                    let e = store.list.remove(i);
                    store.list.push(e);
                    return r;
                }
                store = s
                    .change
                    .wait(store)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
    }
    store.list.push((key.clone(), State::Working));
    drop(store);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| key.compute()))
        .unwrap_or_else(|_| Err("現象の計算中に内部エラーが起きました".into()))
        .map(Arc::new);
    let mut store = lock(&s.store);
    if let Some(e) = store.list.iter_mut().find(|e| e.0 == *key) {
        e.1 = State::Done(result.clone());
    }
    while store.list.len() > KEEP {
        let Some(i) = store
            .list
            .iter()
            .position(|e| matches!(e.1, State::Done(_)))
        else {
            break;
        };
        store.list.remove(i);
    }
    drop(store);
    s.change.notify_all();
    result
}

/// The result, waiting for it as long as it takes.
///
/// # Errors
/// Fails outside the range of the model.
pub fn wait(
    what: &Use,
    air: Option<&Setup>,
    at: &Placement,
    changes: &Changes,
) -> Result<Arc<Built>, String> {
    get(&Key::new(what, air, at, changes))
}

/// The result if it is there. Otherwise it is computed in the background, `None` until then.
pub fn peek(
    object: u64,
    what: &Use,
    air: Option<&Setup>,
    at: &Placement,
    changes: &Changes,
) -> Option<Result<Arc<Built>, String>> {
    let key = Key::new(what, air, at, changes);
    let s = shared();
    let mut store = lock(&s.store);
    match store.list.iter().find(|e| e.0 == key) {
        Some((_, State::Done(r))) => {
            let r = r.clone();
            store.wishes.remove(&object);
            Some(r)
        }
        Some(_) => None,
        None => {
            store.wishes.insert(object, key);
            s.change.notify_all();
            None
        }
    }
}

/// Placement of an object. Phenomena keep their proportions: the scale is that along x.
pub fn placement(t: &Transform) -> Placement {
    let m = glam::DMat3::from_quat(t.rotation())
        .transpose()
        .to_cols_array_2d();
    Placement {
        position: Vec3::new(t.position.x, t.position.y, t.position.z),
        rotation: echo_core::math::Mat3::from_rows(m),
        scale: t.scale.x.abs().max(1e-9),
    }
}

fn point(p: Vec3<f64>) -> DVec3 {
    DVec3::new(p.x, p.y, p.z)
}

fn data(m: &Mesh) -> MeshData {
    let m = m.mesh();
    MeshData {
        positions: m
            .vertices
            .iter()
            .map(|p| [p.x as f32, p.y as f32, p.z as f32])
            .collect(),
        triangles: m.triangles.clone(),
        ..MeshData::default()
    }
}

/// Most triangles of the light view of one object; finer meshes are drawn as every n-th triangle
/// would leave holes, so they are thinned by merging points on a grid.
const LIGHT: usize = 60_000;

/// Mesh with points merged on a grid, so that about `most` triangles remain.
fn thinned(m: MeshData, most: usize) -> MeshData {
    if m.triangles.len() <= most {
        return m;
    }
    let Some([lo, hi]) = m.bounds() else {
        return m;
    };
    let size = (hi - lo).max_element().max(1e-30);
    // A surface over `n × n` cells has about `2 n²` triangles.
    let cell = size / (0.5 * most as f32).sqrt();
    let mut cells: HashMap<[i32; 3], u32> = HashMap::new();
    let mut positions = Vec::new();
    let map: Vec<u32> = m
        .positions
        .iter()
        .map(|p| {
            let k = std::array::from_fn(|i| ((p[i] - lo[i]) / cell) as i32);
            *cells.entry(k).or_insert_with(|| {
                positions.push(*p);
                positions.len() as u32 - 1
            })
        })
        .collect();
    let triangles = m
        .triangles
        .iter()
        .map(|t| t.map(|i| map[i as usize]))
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0])
        .collect();
    MeshData {
        positions,
        triangles,
        ..MeshData::default()
    }
}

/// Box with the corners `lo` and `hi`.
fn crate_of(lo: DVec3, hi: DVec3) -> MeshData {
    let c = |i: usize| {
        let pick = |b: usize, a: f64, z: f64| if i >> b & 1 == 1 { z } else { a };
        [
            pick(0, lo.x, hi.x),
            pick(1, lo.y, hi.y),
            pick(2, lo.z, hi.z),
        ]
        .map(|x| x as f32)
    };
    let quads = [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ];
    MeshData {
        positions: (0..8).map(c).collect(),
        triangles: quads
            .iter()
            .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
            .collect(),
        ..MeshData::default()
    }
}

fn herd_size(h: &Herd) -> usize {
    h.copies()
        .iter()
        .map(|c| h.meshes()[c.mesh as usize].mesh().triangles.len())
        .sum()
}

/// Some of the copies of a herd as one mesh of at most about `most` triangles: the nearest to the middle of
/// the place, which are the ones that are seen.
fn sketch(h: &Herd, most: usize) -> MeshData {
    let mut out = MeshData::default();
    let mut copies: Vec<_> = h.copies().iter().collect();
    copies.sort_by(|a, b| a.position.norm().total_cmp(&b.position.norm()));
    for c in copies {
        let m = data(&h.meshes()[c.mesh as usize]);
        if out.triangles.len() + m.triangles.len() > most {
            if out.triangles.is_empty() {
                // One copy alone is too large: a coarse picture of it.
                let mut m = thinned(m, most);
                move_to(&mut m, c);
                return m;
            }
            break;
        }
        let n = out.positions.len() as u32;
        let mut m = m;
        move_to(&mut m, c);
        out.positions.extend(m.positions);
        out.triangles
            .extend(m.triangles.iter().map(|t| t.map(|i| i + n)));
    }
    out
}

fn move_to(m: &mut MeshData, c: &HerdCopy) {
    for p in &mut m.positions {
        let q = c.point(Vec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])));
        *p = [q.x as f32, q.y as f32, q.z as f32];
    }
}

fn built(parts: Parts) -> Built {
    let mut pieces = Vec::new();
    let mut around: Option<[DVec3; 2]> = None;
    let mut grow = |lo: DVec3, hi: DVec3| {
        around = Some(around.map_or([lo, hi], |b| [b[0].min(lo), b[1].max(hi)]));
    };
    let total: usize = parts
        .primitives
        .iter()
        .map(|p| match &p.shape {
            PrimitiveShape::Mesh(m) => m.mesh().triangles.len(),
            PrimitiveShape::Analytic(_) => 80,
            PrimitiveShape::Many(h) => herd_size(h),
        })
        .sum();
    for p in &parts.primitives {
        let mesh = match &p.shape {
            PrimitiveShape::Mesh(m) => {
                let d = data(m);
                let most = LIGHT * d.triangles.len() / total.max(1) + 200;
                thinned(d, most)
            }
            PrimitiveShape::Analytic(Shape::Sphere(s)) => {
                let Ok(mut m) = icosphere(s.radius, 1) else {
                    continue;
                };
                m.vertices.iter_mut().for_each(|p| *p = *p + s.center);
                data(&Mesh::new(m))
            }
            PrimitiveShape::Many(h) => sketch(h, LIGHT * herd_size(h) / total.max(1) + 400),
            PrimitiveShape::Analytic(_) => continue,
        };
        if let Some([lo, hi]) = mesh.bounds() {
            grow(lo.as_dvec3(), hi.as_dvec3());
        }
        let (color, metal) = colour(&p.material.surface);
        pieces.push(Piece {
            mesh: Arc::new(mesh),
            color,
            metal,
            shines: p.material.emission.value() > 0.0
                || p.material.emission_spectrum.is_some()
                || p.material.thermal.is_some(),
        });
    }
    // Flames, clouds and glows: their box, when nothing solid shows where they are.
    for v in &parts.volumes {
        let (b, map) = v.local_box();
        let Some(back) = invert(&map) else { continue };
        let corners: Vec<DVec3> = (0..8)
            .map(|i| {
                let pick = |bit: usize, a: f64, z: f64| if i >> bit & 1 == 1 { z } else { a };
                back(DVec3::new(
                    pick(0, b.min.x, b.max.x),
                    pick(1, b.min.y, b.max.y),
                    pick(2, b.min.z, b.max.z),
                ))
            })
            .collect();
        let lo = corners.iter().copied().fold(DVec3::INFINITY, DVec3::min);
        let hi = corners
            .iter()
            .copied()
            .fold(DVec3::NEG_INFINITY, DVec3::max);
        grow(lo, hi);
        if parts.primitives.is_empty() {
            pieces.push(Piece {
                mesh: Arc::new(crate_of(lo, hi)),
                color: [0.55, 0.6, 0.7],
                metal: false,
                shines: v.is_emissive(),
            });
        }
    }
    let bounds = around.unwrap_or([DVec3::splat(-0.1), DVec3::splat(0.1)]);
    Built {
        parts,
        pieces,
        bounds,
    }
}

/// Inverse of the map from the world into a volume.
fn invert(
    map: &echo_light::integrator::extended::ToLocal,
) -> Option<impl Fn(DVec3) -> DVec3 + use<>> {
    let at = |p: Vec3<f64>| point(map.point(p));
    let o = at(Vec3::zero());
    let m = glam::DMat3::from_cols(
        at(Vec3::new(1.0, 0.0, 0.0)) - o,
        at(Vec3::new(0.0, 1.0, 0.0)) - o,
        at(Vec3::new(0.0, 0.0, 1.0)) - o,
    );
    let back = m.inverse();
    back.is_finite().then_some(move |p: DVec3| back * (p - o))
}

/// Colour for the light view.
fn colour(s: &SpectralSurface) -> ([f32; 3], bool) {
    let rgb = |s: &echo_core::spectral::Spectrum| {
        // Red, green and blue samples are enough for a drawing.
        [610.0, 545.0, 465.0].map(|nm| {
            s.eval(echo_core::units::Length::new(nm * 1e-9))
                .clamp(0.0, 1.0) as f32
        })
    };
    match s {
        SpectralSurface::Lambert { albedo } => (rgb(albedo), false),
        SpectralSurface::Conductor { .. } => ([0.75; 3], true),
        SpectralSurface::Dielectric { .. } => ([0.75, 0.85, 0.9], false),
        _ => ([0.5; 3], false),
    }
}

impl Document {
    /// Air of the scene as an entry sees it, before it moves.
    pub fn air(&self) -> Option<Setup> {
        self.world.air.as_ref().map(crate::doc::Air::setup)
    }

    /// Sets camera, sky and ground to the suggestion of an entry for the object `id`.
    pub fn show(&mut self, id: u64) {
        let Some(o) = self.object(id) else { return };
        let crate::doc::ObjectKind::Phenomenon(u) = &o.kind else {
            return;
        };
        let Some(p) = echo_phenomena::find(&u.id) else {
            return;
        };
        let (view, at) = (p.view, o.transform.affine());
        let at_position = o.transform.position;
        let c = &mut self.camera;
        c.eye = at.transform_point3(DVec3::from_array(view.eye));
        c.target = at.transform_point3(DVec3::from_array(view.target));
        c.roll = 0.0;
        c.focus = None;
        let aspect = f64::from(self.render.height) / f64::from(self.render.width);
        c.focal_mm =
            (0.5 * c.sensor_mm * aspect / (0.5 * view.fov.to_radians()).tan()).clamp(4.0, 2000.0);
        // Close things need a small opening to be sharp.
        c.f_number = if c.eye.distance(c.target) < 1.0 {
            16.0
        } else {
            8.0
        };
        let day = || Self::default().world.sky;
        let (sky, ground) = match view.light {
            Light::Day(..) => (day(), Some([0.25; 3])),
            Light::Sky(..) | Light::Bare(..) => (day(), None),
            Light::Overcast => (Sky::Uniform(5000.0), Some([0.25; 3])),
            Light::Studio => (Sky::Uniform(600.0), Some([0.05; 3])),
            Light::Dark => (Sky::Black, Some([0.05; 3])),
            Light::Void => (Sky::Black, None),
            Light::Space(elevation, azimuth) => (Sky::Space { elevation, azimuth }, None),
        };
        // Real surroundings replace the plain ones; only the dark stays dark.
        let setting = echo_phenomena::gallery::setting(p.id);
        let sky = match (setting, &sky) {
            (Some(_), Sky::Uniform(_)) => day(),
            _ => sky,
        };
        self.world.sky = sky;
        // The Sun stands where the entry wants it: beside the window, behind a shower, low over sand.
        if let Light::Day(elevation, azimuth)
        | Light::Sky(elevation, azimuth)
        | Light::Bare(elevation, azimuth) = view.light
        {
            crate::render::build::sun_at(&mut self.world.sky, elevation, azimuth);
        }
        let mut soil = |m: crate::doc::Material| {
            self.materials.push(m);
            self.materials.len() - 1
        };
        self.world.ground = match setting {
            None => ground.map(|c| soil(crate::doc::Material::matte("地面", c))),
            Some(Setting::Place(_)) => None,
            Some(Setting::Ground(finish)) => {
                let name = echo_phenomena::surfaces::find(finish).map_or(finish, |f| f.label);
                let mut m = crate::doc::Material::matte(name, [0.2; 3]);
                m.finish = Some(Finish {
                    id: finish.into(),
                    inputs: BTreeMap::new(),
                });
                Some(soil(m))
            }
        };
        // One place for all the things of the scene.
        if let Some(Setting::Place(place)) = setting
            && !self
                .objects
                .iter()
                .any(|o| matches!(&o.kind, crate::doc::ObjectKind::Phenomenon(u) if u.id == place))
        {
            let kind = crate::doc::ObjectKind::Phenomenon(Use {
                id: place.into(),
                inputs: BTreeMap::new(),
                time: 0.0,
            });
            let label = echo_phenomena::find(place).map_or(place, |p| p.label);
            let at = crate::doc::Transform {
                position: at_position,
                ..Default::default()
            };
            self.add(label, at, kind);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc::ObjectKind;

    fn doc(id: &str) -> (Document, u64) {
        let mut d = Document::default();
        let kind = ObjectKind::Phenomenon(Use {
            id: id.into(),
            inputs: BTreeMap::new(),
            time: 0.0,
        });
        let id = d.add("x", Transform::default(), kind);
        d.show(id);
        (d, id)
    }

    /// A candle put into an empty document gives light, moves with its object and survives a save.
    #[test]
    fn a_candle_shines_and_is_saved() {
        let (mut d, id) = doc("candle");
        let file =
            std::env::temp_dir().join(format!("echo-candle-{}.echostudio", std::process::id()));
        crate::project::save(&d, &file).unwrap();
        assert_eq!(crate::project::load(&file).unwrap().objects, d.objects);
        std::fs::remove_file(&file).unwrap();
        let light = |d: &Document| {
            let p = crate::render::engine::render(d, (24, 18), 8).unwrap();
            p.xyz.iter().map(|c| f64::from(c[1])).sum::<f64>()
        };
        let there = light(&d);
        assert!(there > 0.0);
        d.object_mut(id).unwrap().transform.position.x = 50.0;
        assert!(light(&d) < 0.05 * there);
        let b = d.world_bounds(d.object(id).unwrap()).unwrap();
        assert!((b[0].x - 50.0).abs() < 0.1, "{b:?}");
    }

    /// Two entries in one air: the smoke is there, and a wind moves it.
    #[test]
    fn entries_share_the_air() {
        let (mut d, _) = doc("incense");
        d.world.sky = Sky::Uniform(1000.0);
        let air = crate::doc::Air {
            cells: 40,
            haze: false,
            wind: [0.15, 0.0],
            ..crate::doc::Air::default()
        };
        d.world.air = Some(air);
        let scene = |d: &Document| {
            crate::render::build::Builder::default()
                .build(d, &d.camera, (16, 12), 100)
                .unwrap()
                .scene
        };
        let middle = |d: &Document| {
            let s = scene(d);
            let b = s.volumes().last().expect("smoke").local_box().0;
            0.5 * (b.min.x + b.max.x)
        };
        let right = middle(&d);
        d.world.air.as_mut().unwrap().wind = [-0.15, 0.0];
        assert!(right > 0.01 && middle(&d) < -0.01);
    }

    /// The Sun stands where the entry wants it, high or low.
    #[test]
    fn the_sun_follows_the_entry() {
        for id in ["living_room", "ice_halo"] {
            let usual = Document::default().world.sky;
            let (d, _) = doc(id);
            assert_ne!(d.world.sky, usual, "{id}");
        }
    }

    /// Every entry has a view, and one that is not computed yet is asked for in the background.
    #[test]
    fn the_window_never_waits() {
        let what = Use {
            id: "soap_bubble".into(),
            inputs: BTreeMap::from([("thickness".to_string(), 333.0)]),
            time: 0.0,
        };
        let at = Placement::default();
        assert!(peek(1, &what, None, &at, &Changes::new()).is_none());
        // The other tests may keep the processor busy.
        for _ in 0..6000 {
            if let Some(r) = peek(1, &what, None, &at, &Changes::new()) {
                assert!(!r.unwrap().pieces.is_empty());
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("never finished");
    }
}
