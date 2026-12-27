//! The document: what the user edits and what a project file stores.
//!
//! Units are SI (metres), `y` is up, colours are linear sRGB. Meshes and images sit behind `Arc`,
//! so a snapshot for undo or for the render thread is cheap.

use std::sync::Arc;

use glam::{DAffine3, DMat3, DQuat, DVec3, EulerRot, Vec3};
use serde::{Deserialize, Serialize};

/// Triangle mesh in the frame of its object. Attributes are per triangle corner.
#[derive(Debug, Clone, Default)]
pub struct MeshData {
    /// Vertex positions, m.
    pub positions: Vec<[f32; 3]>,
    /// Vertex indices, counter-clockwise from the front.
    pub triangles: Vec<[u32; 3]>,
    /// Unit shading normals.
    pub normals: Option<Vec<[[f32; 3]; 3]>>,
    /// Texture coordinates, `v = 0` at the top of the image.
    pub uvs: Option<Vec<[[f32; 2]; 3]>>,
    /// Linear RGBA.
    pub colors: Option<Vec<[[f32; 4]; 3]>>,
}

/// Identity, not content: meshes are never edited in place, and the window compares documents every
/// frame.
impl PartialEq for MeshData {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl MeshData {
    /// Corners of the bounding box, `None` for an empty mesh.
    pub fn bounds(&self) -> Option<[Vec3; 2]> {
        let mut it = self
            .triangles
            .iter()
            .flatten()
            .map(|&i| Vec3::from(self.positions[i as usize]));
        let first = it.next()?;
        Some(it.fold([first, first], |[lo, hi], p| [lo.min(p), hi.max(p)]))
    }

    /// Enclosed volume (m³, positive for outward winding) and surface area (m²).
    pub fn volume_area(&self) -> (f64, f64) {
        let mut out = (0.0, 0.0);
        for t in &self.triangles {
            let [a, b, c] = t.map(|i| Vec3::from(self.positions[i as usize]).as_dvec3());
            out.0 += a.dot(b.cross(c)) / 6.0;
            out.1 += 0.5 * (b - a).cross(c - a).length();
        }
        out
    }

    /// Whether every edge, with coincident vertices merged, is shared by two opposite triangles.
    pub fn is_closed(&self) -> bool {
        use std::collections::HashMap;
        let mut ids: HashMap<[u32; 3], u32> = HashMap::new();
        let id: Vec<u32> = self
            .positions
            .iter()
            .map(|p| {
                let n = ids.len() as u32;
                // `+ 0.0` merges the two zeros.
                *ids.entry(p.map(|x| (x + 0.0).to_bits())).or_insert(n)
            })
            .collect();
        let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
        for t in &self.triangles {
            let [a, b, c] = t.map(|i| id[i as usize]);
            if a == b || b == c || a == c {
                continue;
            }
            for (x, y) in [(a, b), (b, c), (c, a)] {
                *edges.entry((x.min(y), x.max(y))).or_insert(0) += if x < y { 1 } else { -1 };
            }
        }
        !edges.is_empty() && edges.values().all(|&n| n == 0)
    }

    /// Reverses the winding and the shading normals.
    pub fn flip(&mut self) {
        self.triangles.iter_mut().for_each(|t| t.swap(1, 2));
        if let Some(n) = &mut self.normals {
            for t in n {
                t.swap(1, 2);
                t.iter_mut().for_each(|v| *v = v.map(|x| -x));
            }
        }
        if let Some(u) = &mut self.uvs {
            u.iter_mut().for_each(|t| t.swap(1, 2));
        }
        if let Some(c) = &mut self.colors {
            c.iter_mut().for_each(|t| t.swap(1, 2));
        }
    }
}

/// Encoding of the stored values of an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorSpace {
    /// Colours with the sRGB transfer function.
    Srgb,
    /// Data (roughness, normals) or linear light.
    Linear,
}

/// Image of the document, kept as the bytes of its file.
#[derive(Debug, Clone)]
pub struct ImageData {
    /// File name or label.
    pub name: String,
    /// Encoded file (PNG, JPEG, WebP, ...).
    pub encoded: Arc<Vec<u8>>,
}

/// Identity of the bytes, as for [`MeshData`].
impl PartialEq for ImageData {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.encoded, &other.encoded) && self.name == other.name
    }
}

/// Texture addressing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WrapMode {
    /// Tile.
    #[default]
    Repeat,
    /// Mirrored tile.
    Mirror,
    /// Edge.
    Clamp,
}

/// Use of an image by a material.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TexUse {
    /// Index into [`Document::images`].
    pub image: usize,
    /// Encoding.
    pub space: ColorSpace,
    /// `uv' = M uv + t`, rows of a 2×3 matrix.
    pub transform: [[f32; 3]; 2],
    /// Addressing.
    pub wrap: [WrapMode; 2],
}

impl TexUse {
    /// Image `image` without a transform.
    pub fn new(image: usize, space: ColorSpace) -> Self {
        Self {
            image,
            space,
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [WrapMode::Repeat; 2],
        }
    }
}

/// Scalar with an optional texture channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scalar {
    /// Factor.
    pub value: f32,
    /// Texture and channel (0 = R … 3 = A).
    pub texture: Option<(TexUse, u8)>,
    /// Use `1 − texel` (a glossiness map).
    #[serde(default)]
    pub invert: bool,
}

impl Scalar {
    /// Constant.
    pub fn new(value: f32) -> Self {
        Self {
            value,
            texture: None,
            invert: false,
        }
    }
}

/// Where the reflectance comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BaseColor {
    /// Linear sRGB and an optional texture; the spectrum is the smooth one with that colour.
    Rgb {
        /// Factor.
        color: [f32; 3],
        /// Texture.
        texture: Option<TexUse>,
    },
    /// Measured reflectance of [`crate::library`].
    Measured(String),
}

/// Optical constants of a metal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MetalKind {
    /// From the base colour as normal-incidence reflectance.
    FromColor,
    /// Measured `n`, `k` (`Au`, `Ag`, `Cu`).
    Measured(String),
}

/// Refractive index of a clear material.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ClearKind {
    /// Constant (no dispersion).
    Constant(f32),
    /// Measured dispersion of [`crate::library`].
    Measured(String),
}

/// What fills a closed clear object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Interior {
    /// Colour of white light after `distance` metres, by absorption alone.
    pub color: [f32; 3],
    /// Distance, m.
    pub distance: f32,
    /// Scattering coefficient, m⁻¹.
    pub scattering: f32,
    /// Henyey–Greenstein asymmetry.
    pub g: f32,
}

/// Spectrum of an emitter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum EmissionColor {
    /// Blackbody, K.
    Blackbody(f32),
    /// Linear sRGB under D65.
    Rgb([f32; 3]),
}

/// Self-emission.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmissionSpec {
    /// Spectrum.
    pub color: EmissionColor,
    /// Luminance, cd/m² (where the texture is white).
    pub luminance: f32,
    /// Texture.
    pub texture: Option<TexUse>,
}

/// How far a converted property can be trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum NoteLevel {
    /// Same physical meaning in the file and here.
    Converted,
    /// The file does not determine the value; a stated assumption fills it.
    Assumed,
    /// Present in the file and not used.
    Dropped,
}

/// One line of the conversion report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Note {
    /// Kind.
    pub level: NoteLevel,
    /// Text for the user.
    pub text: String,
}

/// Measured data that fits a converted material. Applied only when the user accepts it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Suggestion {
    /// Measured metal.
    Metal(String),
    /// Measured glass or liquid.
    Clear(String),
}

impl Suggestion {
    /// Label of the data.
    pub fn label(&self) -> &'static str {
        let (id, table): (_, &[(&str, &'static str)]) = match self {
            Self::Metal(id) => (id, &crate::library::METALS),
            Self::Clear(id) => (id, &crate::library::CLEARS),
        };
        table.iter().find(|x| x.0 == id).map_or("?", |x| x.1)
    }
}

/// Physical material.
///
/// A part is matte, metal, clear, or metal in places by an image; see [`crate::render::prepare`].
/// `coating` and `normal_map` keep what the file said, but the renderer has no use for them yet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Material {
    /// Name.
    pub name: String,
    /// Finish of the catalogue (soap film, varnish, glowing steel, ...), in place of all below.
    #[serde(default)]
    pub finish: Option<crate::phenomena::Finish>,
    /// Reflectance.
    pub base: BaseColor,
    /// Metal share.
    pub metallic: Scalar,
    /// Metal constants.
    pub metal: MetalKind,
    /// Roughness `r`, GGX `α = r²`.
    pub roughness: Scalar,
    /// Refractive index of the coating over the substrate. `None`: bare matte surface.
    pub coating: Option<f32>,
    /// Clear share.
    pub transmission: Scalar,
    /// Index of the clear part.
    pub clear: ClearKind,
    /// Clear part is a thin sheet.
    pub thin: bool,
    /// Interior of a closed clear object.
    pub interior: Option<Interior>,
    /// Coverage.
    pub opacity: Scalar,
    /// Threshold of the coverage.
    pub cutoff: Option<f32>,
    /// Emission.
    pub emission: Option<EmissionSpec>,
    /// Normal map and its scale.
    pub normal_map: Option<(TexUse, f32)>,
    /// Conversion report.
    #[serde(default)]
    pub notes: Vec<Note>,
    /// Measured data on offer.
    #[serde(default)]
    pub suggestions: Vec<Suggestion>,
}

impl Material {
    /// Matte paint of linear colour `color`.
    pub fn matte(name: impl Into<String>, color: [f32; 3]) -> Self {
        Self {
            name: name.into(),
            finish: None,
            base: BaseColor::Rgb {
                color,
                texture: None,
            },
            metallic: Scalar::new(0.0),
            metal: MetalKind::FromColor,
            roughness: Scalar::new(0.5),
            coating: None,
            transmission: Scalar::new(0.0),
            clear: ClearKind::Constant(1.5),
            thin: false,
            interior: None,
            opacity: Scalar::new(1.0),
            cutoff: None,
            emission: None,
            normal_map: None,
            notes: Vec::new(),
            suggestions: Vec::new(),
        }
    }

    /// Records a line of the report.
    pub fn note(&mut self, level: NoteLevel, text: impl Into<String>) {
        self.notes.push(Note {
            level,
            text: text.into(),
        });
    }

    /// Accepts a suggestion.
    pub fn apply(&mut self, s: &Suggestion) {
        match s {
            Suggestion::Metal(id) => self.metal = MetalKind::Measured(id.clone()),
            Suggestion::Clear(id) => self.clear = ClearKind::Measured(id.clone()),
        }
        self.suggestions.retain(|x| x != s);
        self.note(
            NoteLevel::Converted,
            format!("実測データに差し替え: {}", s.label()),
        );
    }

    /// Mutable references to all texture uses.
    pub fn textures_mut(&mut self) -> Vec<&mut TexUse> {
        let mut out = Vec::new();
        if let BaseColor::Rgb {
            texture: Some(t), ..
        } = &mut self.base
        {
            out.push(t);
        }
        for s in [
            &mut self.metallic,
            &mut self.roughness,
            &mut self.transmission,
            &mut self.opacity,
        ] {
            if let Some((t, _)) = &mut s.texture {
                out.push(t);
            }
        }
        if let Some(EmissionSpec {
            texture: Some(t), ..
        }) = &mut self.emission
        {
            out.push(t);
        }
        if let Some((t, _)) = &mut self.normal_map {
            out.push(t);
        }
        out
    }
}

/// Mesh with its material.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Part {
    /// Name of the source object or material group.
    pub name: String,
    /// Index into [`Document::meshes`].
    pub mesh: usize,
    /// Index into [`Document::materials`].
    pub material: usize,
}

/// Placement of an object.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    /// Position, m.
    pub position: DVec3,
    /// Rotation about x, y, z, degrees, applied in the order x, then y, then z.
    pub rotation_deg: DVec3,
    /// Scale along the object's axes.
    pub scale: DVec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: DVec3::ZERO,
            rotation_deg: DVec3::ZERO,
            scale: DVec3::ONE,
        }
    }
}

impl Transform {
    /// Rotation.
    pub fn rotation(&self) -> DQuat {
        let r = self.rotation_deg * (std::f64::consts::PI / 180.0);
        DQuat::from_euler(EulerRot::ZYX, r.z, r.y, r.x)
    }

    /// Sets the rotation.
    pub fn set_rotation(&mut self, q: DQuat) {
        let (z, y, x) = q.normalize().to_euler(EulerRot::ZYX);
        self.rotation_deg = DVec3::new(x, y, z).map(f64::to_degrees);
    }

    /// Object to world.
    pub fn affine(&self) -> DAffine3 {
        DAffine3::from_scale_rotation_translation(self.scale, self.rotation(), self.position)
    }
}

/// Shape of a lamp.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LampShape {
    /// Rectangle emitting along the object's `−y`, width and depth in m.
    Panel([f64; 2]),
    /// Sphere, radius in m.
    Ball(f64),
}

/// Lamp: a uniformly bright Lambertian emitter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Lamp {
    /// Shape.
    pub shape: LampShape,
    /// Luminous flux, lm.
    pub lumens: f64,
    /// Spectrum.
    pub color: EmissionColor,
}

impl Lamp {
    /// Emitting area for unit scale, m².
    pub fn area(&self) -> f64 {
        match self.shape {
            LampShape::Panel([a, b]) => a * b,
            LampShape::Ball(r) => 4.0 * std::f64::consts::PI * r * r,
        }
    }

    /// Luminance, cd/m²: a Lambertian emitter of area `A` sends `Φ = π A L`.
    pub fn luminance(&self) -> f64 {
        self.lumens / (std::f64::consts::PI * self.area())
    }
}

/// What an object is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ObjectKind {
    /// Meshes.
    Model(Vec<Part>),
    /// Lamp.
    Lamp(Lamp),
    /// Phenomenon of the catalogue.
    Phenomenon(crate::phenomena::Use),
}

/// Object of the scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Object {
    /// Stable identity (selection, caches).
    pub id: u64,
    /// Name.
    pub name: String,
    /// Shown and rendered.
    pub visible: bool,
    /// Placement.
    pub transform: Transform,
    /// Content.
    pub kind: ObjectKind,
}

/// Visibility on a clear day, km (WMO: "clear" is 20 to 50 km).
fn clear_day() -> f64 {
    40.0
}

/// Light from outside the scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Sky {
    /// Sun and sky computed from place and time (US 1976 atmosphere of echo).
    Physical {
        /// Latitude, degrees north.
        latitude: f64,
        /// Longitude, degrees east.
        longitude: f64,
        /// UTC, `YYYY-MM-DDTHH:MM:SSZ`.
        utc: String,
        /// World angle of north from `+x` towards `+z`, degrees.
        north: f64,
        /// How far one can see, km: the dust in the air hides far things.
        #[serde(default = "clear_day")]
        visibility: f64,
    },
    /// Uniform sky of a luminance (cd/m²) with the colour of D65. Not a real sky: a light tent.
    Uniform(f64),
    /// Panorama (equirectangular) image. `luminance` is the luminance of the value 1, cd/m².
    Panorama {
        /// Index into [`Document::images`].
        image: usize,
        /// Luminance of the value 1, cd/m².
        luminance: f64,
        /// Rotation about the vertical, degrees.
        rotation: f64,
    },
    /// No light from outside.
    Black,
    /// The Sun at the distance of the Earth in a black sky, without air.
    Space {
        /// Height above the plane of the ground, degrees.
        elevation: f64,
        /// Angle from `+x` towards `+z`, degrees.
        azimuth: f64,
    },
}

/// Air that all things of the scene share.
///
/// Terms: PH-05-029, PH-05-054, PH-08-108
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Air {
    /// Box of air, lowest and highest corner, m. `None`: around the things.
    pub range: Option<[[f64; 3]; 2]>,
    /// Cells along the longest side of the final picture.
    pub cells: usize,
    /// Temperature, °C.
    pub celsius: f64,
    /// Relative humidity, %.
    pub humidity: f64,
    /// Wind along x and z, m/s.
    pub wind: [f64; 2],
    /// Fresh air at the sides. Otherwise the scene goes on in the same way.
    pub open: bool,
    /// Height of the well-mixed air (m), and the rise of the potential temperature above it (K/km).
    pub layers: [f64; 2],
    /// Share of the heat of the sunlit ground that evaporates water.
    pub wet: f64,
    /// Whether warm air bends the light.
    pub haze: bool,
    /// Time that the air has moved, s. `None`: until the plumes have filled the box.
    pub time: Option<f64>,
    /// Seed of the turbulence.
    pub seed: u64,
}

impl Default for Air {
    fn default() -> Self {
        Self {
            range: None,
            cells: 72,
            celsius: 20.0,
            humidity: 50.0,
            wind: [0.0; 2],
            open: true,
            layers: [0.0; 2],
            wet: 0.5,
            haze: true,
            time: None,
            seed: 1,
        }
    }
}

impl Air {
    /// For the solver, still without a box.
    pub fn setup(&self) -> echo_phenomena::air::Setup {
        echo_phenomena::air::Setup {
            cells: self.cells.clamp(16, 300),
            open: self.open,
            celsius: self.celsius,
            humidity: self.humidity.clamp(0.0, 100.0) / 100.0,
            wind: self.wind,
            layers: (self.layers[0], self.layers[1] * 1e-3),
            haze: self.haze,
            start: (self.seed, 0.05),
            ..echo_phenomena::air::Setup::default()
        }
    }
}

/// World settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct World {
    /// Sky.
    pub sky: Sky,
    /// Infinite ground plane at `y = 0` with this material.
    pub ground: Option<usize>,
    /// Air that all things share. `None`: phenomena that need air move their own.
    #[serde(default)]
    pub air: Option<Air>,
}

/// Camera.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    /// Position of the lens, m.
    pub eye: DVec3,
    /// Point the camera turns around and looks at, m.
    pub target: DVec3,
    /// Roll about the axis, degrees.
    pub roll: f64,
    /// Focal length, mm.
    pub focal_mm: f64,
    /// Sensor width, mm. The height follows from the image size.
    pub sensor_mm: f64,
    /// f-number.
    pub f_number: f64,
    /// Focus distance, m. `None`: the distance to `target`.
    pub focus: Option<f64>,
    /// Ideal linear polarizer in front of the sensor, degrees. `None`: no filter.
    #[serde(default)]
    pub polarizer_deg: Option<f64>,
}

impl Camera {
    /// Axes in world coordinates: right, up, forward.
    pub fn axes(&self) -> DMat3 {
        let forward = (self.target - self.eye).normalize_or(DVec3::NEG_Z);
        let hint = if forward.y.abs() > 0.9999 {
            DVec3::NEG_Z
        } else {
            DVec3::Y
        };
        let right = forward.cross(hint).normalize();
        let up = right.cross(forward);
        let q = DQuat::from_axis_angle(forward, self.roll.to_radians());
        DMat3::from_cols(q * right, q * up, forward)
    }

    /// Focus distance in effect, m. The thin lens needs more than the focal length.
    pub fn focus_distance(&self) -> f64 {
        self.focus
            .unwrap_or_else(|| self.eye.distance(self.target))
            .max(self.focal_mm * 1.1e-3)
    }
}

/// Exposure rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Exposure {
    /// Shutter time chosen so that the log-average of the frame is middle grey, with a
    /// compensation in stops. The brightest tenth stays below white.
    Auto(f64),
    /// Shutter time, s.
    Manual(f64),
}

/// Rendering of the exposed image to the display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tone {
    /// sRGB, values above 1 clip.
    Clip,
    /// Highlights are compressed smoothly (not physical).
    SoftHighlights,
    /// Curve of a camera: an S over the logarithm of the light.
    Camera,
}

/// Development.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Develop {
    /// ISO sensitivity.
    pub iso: f64,
    /// Shutter.
    pub exposure: Exposure,
    /// Colour temperature that becomes neutral, K. `None`: D65, or found by itself with `auto_white`.
    pub white_k: Option<f64>,
    /// Finds the colour temperature of the light in the picture, as cameras do.
    #[serde(default)]
    pub auto_white: bool,
    /// Share of the light that strays in the lens, %.
    #[serde(default)]
    pub glare: f64,
    /// Removal of the grain that is left by the number of samples, 0 to 2. It is an estimate.
    #[serde(default)]
    pub denoise: f64,
    /// Compression of the large differences of brightness, 0 (one exposure) to 1, as phones do it.
    #[serde(default)]
    pub local: f64,
    /// Tone rendering.
    pub tone: Tone,
}

/// Final render settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RenderSettings {
    /// Width, px.
    pub width: u32,
    /// Height, px.
    pub height: u32,
    /// Samples per pixel.
    pub spp: u32,
    /// Seed.
    pub seed: u64,
}

/// The document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Document {
    /// Objects.
    pub objects: Vec<Object>,
    /// Materials.
    pub materials: Vec<Material>,
    /// Meshes (stored outside the JSON part of a project).
    #[serde(skip)]
    pub meshes: Vec<Arc<MeshData>>,
    /// Images (stored outside the JSON part of a project).
    #[serde(skip)]
    pub images: Vec<ImageData>,
    /// World.
    pub world: World,
    /// Camera.
    pub camera: Camera,
    /// Development.
    pub develop: Develop,
    /// Final render.
    pub render: RenderSettings,
    /// Next object id.
    pub next_id: u64,
}

impl Default for Document {
    fn default() -> Self {
        let mut ground = Material::matte("地面", [0.35; 3]);
        ground.note(
            NoteLevel::Assumed,
            "灰色の仮の地面。反射率に出典はない（変更可）",
        );
        Self {
            objects: Vec::new(),
            materials: vec![ground],
            meshes: Vec::new(),
            images: Vec::new(),
            world: World {
                sky: Sky::Physical {
                    latitude: 35.68,
                    longitude: 139.77,
                    utc: "2026-04-20T00:30:00Z".into(),
                    north: 0.0,
                    visibility: clear_day(),
                },
                ground: Some(0),
                air: None,
            },
            camera: Camera {
                eye: DVec3::new(2.6, 1.7, 3.6),
                target: DVec3::new(0.0, 0.5, 0.0),
                roll: 0.0,
                focal_mm: 50.0,
                sensor_mm: 36.0,
                f_number: 8.0,
                focus: None,
                polarizer_deg: None,
            },
            develop: Develop {
                iso: 100.0,
                exposure: Exposure::Auto(0.0),
                white_k: None,
                auto_white: true,
                // A modern coated lens.
                glare: 1.0,
                denoise: 1.0,
                local: 0.45,
                tone: Tone::Camera,
            },
            render: RenderSettings {
                width: 1280,
                height: 720,
                spp: 256,
                seed: 1,
            },
            next_id: 1,
        }
    }
}

impl Document {
    /// Adds an object and returns its id.
    pub fn add(&mut self, name: impl Into<String>, transform: Transform, kind: ObjectKind) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.objects.push(Object {
            id,
            name: name.into(),
            visible: true,
            transform,
            kind,
        });
        id
    }

    /// Object by id.
    pub fn object(&self, id: u64) -> Option<&Object> {
        self.objects.iter().find(|o| o.id == id)
    }

    /// Mutable object by id.
    pub fn object_mut(&mut self, id: u64) -> Option<&mut Object> {
        self.objects.iter_mut().find(|o| o.id == id)
    }

    /// Bounding box of an object in its own frame.
    pub fn local_bounds(&self, o: &Object) -> Option<[DVec3; 2]> {
        match &o.kind {
            ObjectKind::Model(parts) => parts
                .iter()
                .filter_map(|p| self.meshes.get(p.mesh)?.bounds())
                .map(|b| b.map(|p| p.as_dvec3()))
                .reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])]),
            ObjectKind::Lamp(l) => Some(match l.shape {
                LampShape::Panel([w, d]) => [
                    DVec3::new(-w / 2.0, 0.0, -d / 2.0),
                    DVec3::new(w / 2.0, 0.0, d / 2.0),
                ],
                LampShape::Ball(r) => [DVec3::splat(-r), DVec3::splat(r)],
            }),
            // Until it is computed, a box as large as the suggested view.
            ObjectKind::Phenomenon(u) => {
                let at = crate::phenomena::placement(&o.transform);
                match crate::phenomena::peek(o.id, u, self.air().as_ref(), &at) {
                    Some(Ok(b)) => Some(b.bounds),
                    _ => echo_phenomena::find(&u.id).map(|p| {
                        let (e, t) = (
                            DVec3::from_array(p.view.eye),
                            DVec3::from_array(p.view.target),
                        );
                        let r = 0.5 * e.distance(t) * (0.5 * p.view.fov.to_radians()).tan();
                        [t - DVec3::splat(r), t + DVec3::splat(r)]
                    }),
                }
            }
        }
    }

    /// World-space box of the transformed local box.
    pub fn world_bounds(&self, o: &Object) -> Option<[DVec3; 2]> {
        let b = self.local_bounds(o)?;
        let m = o.transform.affine();
        (0..8)
            .map(|i| {
                m.transform_point3(DVec3::new(b[i & 1].x, b[(i >> 1) & 1].y, b[(i >> 2) & 1].z))
            })
            .map(|p| [p, p])
            .reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])])
    }

    /// Drops meshes, images and materials that nothing refers to.
    pub fn compact(&mut self) {
        let mut used = vec![false; self.materials.len()];
        let mut meshes = vec![false; self.meshes.len()];
        if let Some(g) = self.world.ground {
            used[g] = true;
        }
        for p in self.parts_mut() {
            used[p.material] = true;
            meshes[p.mesh] = true;
        }
        let mat = retain(&mut self.materials, &used);
        let mesh = retain(&mut self.meshes, &meshes);
        self.world.ground = self.world.ground.map(|g| mat[g]);
        for p in self.parts_mut() {
            p.material = mat[p.material];
            p.mesh = mesh[p.mesh];
        }
        let mut images = vec![false; self.images.len()];
        if let Sky::Panorama { image, .. } = &self.world.sky {
            images[*image] = true;
        }
        for m in &mut self.materials {
            for t in m.textures_mut() {
                images[t.image] = true;
            }
        }
        let img = retain(&mut self.images, &images);
        if let Sky::Panorama { image, .. } = &mut self.world.sky {
            *image = img[*image];
        }
        for m in &mut self.materials {
            for t in m.textures_mut() {
                t.image = img[t.image];
            }
        }
    }

    fn parts_mut(&mut self) -> impl Iterator<Item = &mut Part> {
        self.objects
            .iter_mut()
            .filter_map(|o| match &mut o.kind {
                ObjectKind::Model(parts) => Some(parts.iter_mut()),
                ObjectKind::Lamp(_) | ObjectKind::Phenomenon(_) => None,
            })
            .flatten()
    }

    /// Checks that every index points into its list (a project file may be damaged).
    pub fn check(&mut self) -> Result<(), String> {
        let (nm, ns, ni) = (self.materials.len(), self.meshes.len(), self.images.len());
        let bad = || "参照先の無い材質・形状・画像があります".to_string();
        if self.world.ground.is_some_and(|g| g >= nm)
            || self.parts_mut().any(|p| p.material >= nm || p.mesh >= ns)
            || matches!(&self.world.sky, Sky::Panorama { image, .. } if *image >= ni)
            || self
                .materials
                .iter_mut()
                .any(|m| m.textures_mut().iter().any(|t| t.image >= ni))
        {
            return Err(bad());
        }
        for m in &self.meshes {
            let (n, t) = (m.positions.len() as u32, m.triangles.len());
            if m.triangles.iter().flatten().any(|&i| i >= n)
                || m.normals.as_ref().is_some_and(|x| x.len() != t)
                || m.uvs.as_ref().is_some_and(|x| x.len() != t)
                || m.colors.as_ref().is_some_and(|x| x.len() != t)
            {
                return Err("形状データが壊れています".into());
            }
        }
        Ok(())
    }
}

/// Keeps the flagged items and returns the new index of each old one.
fn retain<T>(items: &mut Vec<T>, keep: &[bool]) -> Vec<usize> {
    let mut next = 0;
    let map = keep
        .iter()
        .map(|&k| {
            next += usize::from(k);
            next.saturating_sub(1)
        })
        .collect();
    let mut it = keep.iter();
    items.retain(|_| *it.next().unwrap_or(&false));
    map
}

/// Undo history of whole-document snapshots.
#[derive(Default)]
pub struct History {
    past: Vec<Document>,
    future: Vec<Document>,
}

impl History {
    /// Records the state before an edit.
    pub fn push(&mut self, before: Document) {
        if self.past.last() != Some(&before) {
            self.past.push(before);
            if self.past.len() > 200 {
                self.past.remove(0);
            }
        }
        self.future.clear();
    }

    /// Numbers of steps that can be undone and redone.
    pub fn len(&self) -> (usize, usize) {
        (self.past.len(), self.future.len())
    }

    /// Whether there is nothing to undo or redo.
    pub fn is_empty(&self) -> bool {
        self.len() == (0, 0)
    }

    /// Steps back.
    pub fn undo(&mut self, doc: &mut Document) -> bool {
        self.past.pop().is_some_and(|d| {
            self.future.push(std::mem::replace(doc, d));
            true
        })
    }

    /// Steps forward.
    pub fn redo(&mut self, doc: &mut Document) -> bool {
        self.future.pop().is_some_and(|d| {
            self.past.push(std::mem::replace(doc, d));
            true
        })
    }
}
