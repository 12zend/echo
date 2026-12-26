//! Model import.
//!
//! OBJ/MTL and glTF describe looks (RGB factors, a "metallic" slider, a Phong exponent); echo needs
//! physics (reflectance spectra, complex indices, absorption coefficients). [`mtl`] and [`gltf`]
//! map one to the other. The rules are fixed and every material carries a report with three kinds
//! of lines: converted (same physical meaning), assumed (the file does not say; the value used is
//! stated) and dropped (not used, with the reason). `docs/guides/studio.md` lists the
//! rules.
//!
//! Measured data that fits a material (gold for a yellow metal) is only suggested: the file's own
//! colours stay until the user accepts it.

pub mod gltf;
pub mod mtl;
pub mod obj;
pub mod usd;

use std::path::Path;
use std::sync::Arc;

use glam::DVec3;

use crate::doc::{
    BaseColor, Camera, ClearKind, Document, ImageData, Lamp, Material, MeshData, Note, NoteLevel,
    ObjectKind, Part, Suggestion, Transform,
};
use crate::library;

/// Luminance given to an emission of 1.0 when the file has no absolute unit: the reference display
/// white of IEC 61966-2-1 (sRGB), 80 cd/m².
pub const DISPLAY_WHITE: f32 = 80.0;

/// A camera found in a file. The focal length depends on the picture format, so it is resolved
/// at insertion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FileCamera {
    /// Position.
    pub eye: DVec3,
    /// View direction.
    pub forward: DVec3,
    /// Vertical field of view, rad.
    pub yfov: f64,
}

/// Content of a model file.
#[derive(Debug, Clone, Default)]
pub struct Imported {
    /// File stem.
    pub name: String,
    /// Meshes, in metres and `y` up.
    pub meshes: Vec<MeshData>,
    /// Images.
    pub images: Vec<ImageData>,
    /// Materials with their reports.
    pub materials: Vec<Material>,
    /// Parts (indices into the lists above).
    pub parts: Vec<Part>,
    /// Lamps.
    pub lamps: Vec<(String, Transform, Lamp)>,
    /// First camera.
    pub camera: Option<FileCamera>,
    /// Notes about the file as a whole.
    pub notes: Vec<Note>,
}

impl Imported {
    fn note(&mut self, level: NoteLevel, text: impl Into<String>) {
        self.notes.push(Note {
            level,
            text: text.into(),
        });
    }

    /// Largest extent, m.
    pub fn extent(&self) -> f64 {
        self.meshes
            .iter()
            .filter_map(MeshData::bounds)
            .reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])])
            .map_or(0.0, |b| f64::from((b[1] - b[0]).max_element()))
    }

    /// Number of triangles.
    pub fn triangles(&self) -> usize {
        self.meshes.iter().map(|m| m.triangles.len()).sum()
    }
}

/// Whether the extension is a supported model format.
pub fn is_model(path: &Path) -> bool {
    matches!(
        extension(path).as_str(),
        "obj" | "gltf" | "glb" | "usda" | "usd"
    )
}

fn extension(path: &Path) -> String {
    path.extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

/// Loads a model file.
pub fn load(path: &Path) -> Result<Imported, String> {
    let mut out = match extension(path).as_str() {
        "obj" => obj::load(path)?,
        "gltf" | "glb" => gltf::load(path)?,
        "usda" | "usd" => usd::load(path)?,
        "fbx" | "blend" | "usdz" | "usdc" | "stl" | "ply" | "dae" => {
            return Err(
                "この形式は読めません。Blender などで GLB または OBJ に書き出してください".into(),
            );
        }
        e => return Err(format!("対応していない拡張子です: {e}")),
    };
    out.name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    if out.triangles() == 0 {
        return Err("三角形が一つもありません".into());
    }
    finish(&mut out);
    Ok(out)
}

/// Decisions that need the geometry or apply to every format.
fn finish(out: &mut Imported) {
    let mut open = vec![false; out.materials.len()];
    let mut chord = vec![(0.0, 0.0); out.materials.len()];
    let mut flipped = vec![false; out.materials.len()];
    for p in &out.parts {
        let m = &out.materials[p.material];
        if m.transmission.value <= 0.0 && m.transmission.texture.is_none() {
            continue;
        }
        let mesh = &mut out.meshes[p.mesh];
        if mesh.is_closed() {
            // The inside of a solid is behind its faces, so the winding matters here.
            if mesh.volume_area().0 < 0.0 {
                mesh.flip();
                flipped[p.material] = true;
            }
            let (v, a) = mesh.volume_area();
            chord[p.material].0 += v;
            chord[p.material].1 += a;
        } else {
            open[p.material] = true;
        }
    }
    for (i, m) in out.materials.iter_mut().enumerate() {
        let clear = m.transmission.value > 0.0 || m.transmission.texture.is_some();
        if clear {
            m.thin = open[i];
            if m.thin {
                m.note(
                    NoteLevel::Assumed,
                    "形状が閉じていないので、中身の詰まった立体ではなく厚さ 3 mm の板にした",
                );
                if m.interior.take().is_some() {
                    m.note(NoteLevel::Dropped, "薄い板にしたので、内部の吸収は使わない");
                }
            } else {
                m.note(
                    NoteLevel::Assumed,
                    "形状が閉じているので、中身の詰まった立体として屈折させる",
                );
                tint_to_absorption(m, chord[i]);
            }
            if flipped[i] {
                m.note(NoteLevel::Converted, "面の裏表が逆だったので直した");
            }
        }
        if m.roughness.texture.is_some() && (clear || m.metallic.value > 0.0) {
            m.note(
                NoteLevel::Assumed,
                "粗さの画像は平均値にした（粗さは面ごとに一つ）",
            );
        }
        if m.metallic.value > 0.0
            && matches!(
                &m.base,
                BaseColor::Rgb {
                    texture: Some(_),
                    ..
                }
            )
        {
            m.note(
                NoteLevel::Assumed,
                "金属の部分の色は、画像の平均色にした（n, k は一組）",
            );
        }
        suggest(m);
        check_reflectance(m);
    }
    let extent = out.extent();
    if !(5e-3..=200.0).contains(&extent) {
        out.note(
            NoteLevel::Assumed,
            format!(
                "全体の大きさが {} です。実物と違うなら拡大率を直してください。吸収、ぼけ、影の半影は実寸で決まります",
                length(extent)
            ),
        );
    }
}

/// Index of refraction suggested by a name, for files that cannot say that something is clear.
pub(crate) fn clear_by_name(name: &str) -> Option<f32> {
    let n = name.to_lowercase();
    let any = |w: &[&str]| w.iter().any(|w| n.contains(w));
    if any(&[
        "frame",
        "glasses",
        "fiber",
        "fibre",
        "bottlecap",
        "フレーム",
        "枠",
        "水色",
        "watermelon",
    ]) {
        return None;
    }
    if any(&["water", "水面", "水中"]) || n == "水" {
        return Some(1.333);
    }
    any(&["glass", "ガラス", "硝子", "crystal", "クリスタル"]).then_some(1.5)
}

/// The renderer has no gloss over a diffuse base yet.
pub(crate) fn gloss_note(m: &mut Material) {
    if m.metallic.value < 1.0 || m.metallic.texture.is_some() {
        m.note(
            NoteLevel::Dropped,
            "塗装や樹脂のつやは出ない（echo の面は、つや消し・金属・透明体のどれか）。つや消しとして計算する",
        );
    }
}

/// Relative luminance of a linear sRGB colour.
pub(crate) fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Length for people.
pub fn length(m: f64) -> String {
    match m {
        m if m >= 1000.0 => format!("{:.2} km", m / 1000.0),
        m if m >= 1.0 => format!("{m:.2} m"),
        m if m >= 0.01 => format!("{:.1} cm", m * 100.0),
        m => format!("{:.2} mm", m * 1000.0),
    }
}

/// A coloured clear material multiplies light by its colour at each surface. A real solid absorbs
/// along the way. The colour is moved into an absorption that gives the same product over the mean
/// chord `4 V / A` of the body, entering and leaving once.
fn tint_to_absorption(m: &mut Material, (volume, area): (f64, f64)) {
    let BaseColor::Rgb { color, texture } = &m.base else {
        return;
    };
    let full = m.transmission.value >= 1.0 && m.transmission.texture.is_none();
    if m.interior.is_some() || color.iter().all(|&c| c > 0.995) || area <= 0.0 {
        return;
    }
    let distance = (4.0 * volume / area) as f32;
    let squared = color.map(|c| (c * c).clamp(1e-4, 1.0));
    let textured = texture.is_some();
    m.interior = Some(crate::doc::Interior {
        color: squared,
        distance,
        scattering: 0.0,
        g: 0.0,
    });
    m.note(
        NoteLevel::Assumed,
        format!(
            "透過色を内部の吸収に置き換えた（平均の光路長 {} で元の色の 2 乗になる濃さ）",
            length(f64::from(distance))
        ),
    );
    if textured && full {
        m.note(
            NoteLevel::Dropped,
            "透過色のテクスチャは使わない（吸収は立体の内部で一様）",
        );
    }
}

/// Offers measured data that matches the name or the numbers.
fn suggest(m: &mut Material) {
    let name = m.name.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| name.contains(w));
    if m.metallic.value > 0.5 {
        let named = if has(&["gold", "金色", "ゴールド"]) {
            Some("Au")
        } else if has(&["copper", "銅", "カッパー"]) {
            Some("Cu")
        } else if has(&["silver", "銀", "シルバー"]) {
            Some("Ag")
        } else if has(&["iron", "steel", "鉄", "鋼", "スチール"]) {
            Some("Fe")
        } else if has(&["titanium", "チタン"]) {
            Some("Ti")
        } else if has(&["chrome", "chromium", "クロム"]) {
            Some("Cr")
        } else if has(&["alumin", "アルミ"]) {
            Some("Al")
        } else if has(&["mercury", "水銀"]) {
            Some("Hg")
        } else {
            None
        };
        let near = match &m.base {
            BaseColor::Rgb {
                color,
                texture: None,
            } => library::METALS
                .iter()
                .map(|(id, _)| {
                    let c = library::metal_color(id);
                    let d: f64 = (0..3).map(|k| (c[k] - f64::from(color[k])).powi(2)).sum();
                    (*id, d.sqrt())
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .filter(|x| x.1 < 0.2)
                .map(|x| x.0),
            _ => None,
        };
        if let Some(id) = named.or(near) {
            m.suggestions.push(Suggestion::Metal(id.into()));
        }
    }
    if m.transmission.value > 0.5
        && !m.thin
        && let ClearKind::Constant(n) = m.clear
    {
        let id = if has(&["water", "水"]) || (n - 1.333).abs() < 0.008 {
            "water"
        } else if has(&["quartz", "silica", "石英"]) || (n - 1.458).abs() < 0.004 {
            "fused_silica"
        } else {
            "N-BK7"
        };
        m.suggestions.push(Suggestion::Clear(id.into()));
    }
}

fn check_reflectance(m: &mut Material) {
    if let BaseColor::Rgb {
        color,
        texture: None,
    } = &m.base
        && m.metallic.value < 0.5
        && m.transmission.value < 0.5
        && color.iter().all(|&c| c > 0.95)
    {
        m.note(
            NoteLevel::Assumed,
            "拡散反射率がほぼ 1 です。光をほとんど吸わないので、室内などでは明るさが不自然に溜まります",
        );
    }
}

/// Adds the content to a document. Returns the ids of the new objects, the model first.
pub fn insert(doc: &mut Document, file: Imported, transform: Transform) -> Vec<u64> {
    let first = doc.objects.is_empty();
    let (m0, s0, i0) = (doc.materials.len(), doc.meshes.len(), doc.images.len());
    doc.images.extend(file.images);
    doc.meshes.extend(file.meshes.into_iter().map(Arc::new));
    for mut m in file.materials {
        for t in m.textures_mut() {
            t.image += i0;
        }
        doc.materials.push(m);
    }
    let parts = file
        .parts
        .into_iter()
        .map(|p| Part {
            name: p.name,
            mesh: p.mesh + s0,
            material: p.material + m0,
        })
        .collect();
    let mut ids = vec![doc.add(file.name, transform, ObjectKind::Model(parts))];
    let place = transform.affine();
    for (name, t, lamp) in file.lamps {
        let mut at = t;
        at.position = place.transform_point3(t.position);
        at.set_rotation(transform.rotation() * t.rotation());
        ids.push(doc.add(name, at, ObjectKind::Lamp(lamp)));
    }
    if let (true, Some(c)) = (first, file.camera) {
        doc.camera = resolve_camera(&c, doc);
    }
    ids
}

fn resolve_camera(c: &FileCamera, doc: &Document) -> Camera {
    let sensor_h =
        doc.camera.sensor_mm * f64::from(doc.render.height) / f64::from(doc.render.width);
    let center = doc
        .objects
        .iter()
        .filter_map(|o| doc.world_bounds(o))
        .reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])])
        .map_or(DVec3::ZERO, |b| (b[0] + b[1]) * 0.5);
    let distance = (center - c.eye).dot(c.forward).max(0.1);
    Camera {
        eye: c.eye,
        target: c.eye + c.forward * distance,
        roll: 0.0,
        focal_mm: 0.5 * sensor_h / (0.5 * c.yfov).tan(),
        ..doc.camera
    }
}
