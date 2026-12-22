//! Scene file schema (TOML). The file is parsed here; [`crate::setup`] turns it into a render setup.
//!
//! Terms: PH-08-087, PH-28-001, PH-28-004

use std::collections::BTreeMap;

use serde::Deserialize;

/// A whole scene file, as written in `scenes/*.echo.toml`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneFile {
    /// Free-form description, copied into the reproduction metadata.
    #[serde(default)]
    pub meta: Meta,
    /// Image size, sample count and seed.
    pub render: RenderSection,
    /// Parameter overrides (`id = value`, SI units). Recorded as non-default in the metadata.
    #[serde(default)]
    pub params: BTreeMap<String, f64>,
    /// Camera: thin lens or sequential lens (see [`CameraSection`]).
    pub camera: CameraSection,
    /// Sun direction. Its size and temperature come from `params/astro/`.
    pub sun: SunSection,
    /// Lambertian ground with a spectrally constant albedo.
    pub ground: GroundSection,
    /// Spheres, in order of appearance.
    #[serde(default, rename = "sphere")]
    pub spheres: Vec<SphereSection>,
    /// Sensor (test values, see the scene file comments).
    pub sensor: SensorSection,
    /// Exposure rule.
    pub exposure: ExposureSection,
    /// Preview (non-physical display) options.
    #[serde(default)]
    pub preview: PreviewSection,
}

/// Preview options. They change only the sRGB preview, never the RAW.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreviewSection {
    /// `"sun"`: adapt the preview from the Sun's white (T0, Bradford, ADR-0003 §4) to D65.
    /// Absent means no white balance.
    #[serde(default)]
    pub white_balance: Option<String>,
}

/// Free-form metadata.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Meta {
    /// Short title.
    #[serde(default)]
    pub title: String,
    /// Longer note.
    #[serde(default)]
    pub note: String,
}

/// Image size, samples and seed.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderSection {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Samples per pixel.
    pub spp: u32,
    /// Seed of the counter-based random numbers.
    pub seed: u64,
    /// Caustic estimator. `"light_tracer"` adds the light tracer for the paths `E D S⁺ L` and
    /// makes the path tracer discard exactly that class (ADR-0004). Absent means off, and the
    /// render is the same as before the light tracer existed.
    #[serde(default)]
    pub caustics: Option<String>,
}

/// Camera in world coordinates (metres).
///
/// `model = "thin_lens"` takes `focal_length_m` and `f_number`. `model = "lens"` takes
/// `lens_file` instead; the focal length and the exposure f-number then come from the
/// prescription (T-0050), so `focal_length_m` and `f_number` must be absent.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraSection {
    /// Lens centre. For `"lens"` this is the front vertex of the prescription.
    pub eye: [f64; 3],
    /// Point the optical axis passes through.
    pub target: [f64; 3],
    /// Up hint; it only fixes the roll.
    pub up: [f64; 3],
    /// `"thin_lens"` or `"lens"` (sequential spherical lens, T-0035).
    pub model: String,
    /// Focal length `f` (m). Required for `"thin_lens"`, forbidden for `"lens"`.
    #[serde(default)]
    pub focal_length_m: Option<f64>,
    /// Working f-number `N`. Required for `"thin_lens"`, forbidden for `"lens"`.
    #[serde(default)]
    pub f_number: Option<f64>,
    /// Prescription file, relative to the scene file's directory. Required for `"lens"`.
    /// Its glass names resolve to the `glass/` directory next to the `lenses/` directory that
    /// holds the file (`data/optics/lenses/x.toml` → `data/optics/glass/`).
    #[serde(default)]
    pub lens_file: Option<String>,
    /// Object distance in focus `s_f` (m), measured from the lens centre.
    pub focus_distance_m: f64,
    /// Sensor width (m). The sensor has `render.width` pixels across.
    pub sensor_width_m: f64,
    /// Sensor height (m). The sensor has `render.height` pixels down.
    pub sensor_height_m: f64,
}

/// Sun direction. Zenith is measured from the ground normal (+y), azimuth from +x towards +z.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SunSection {
    /// Zenith angle in degrees (0 < z < 90).
    pub zenith_deg: f64,
    /// Azimuth in degrees.
    #[serde(default)]
    pub azimuth_deg: f64,
}

/// Lambertian ground.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundSection {
    /// Spectrally constant albedo in `[0, 1]`. Test surface, not a real material.
    pub albedo: f64,
}

/// One sphere.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SphereSection {
    /// Centre (m).
    pub center: [f64; 3],
    /// Radius (m).
    pub radius_m: f64,
    /// `"n-bk7"` (needs `glass_file`), `"lambert"` (needs `albedo`) or `"copper"` (needs
    /// `ggx_alpha`).
    pub material: String,
    /// Path to a glass file, relative to the scene file's directory.
    pub glass_file: Option<String>,
    /// Spectrally constant albedo for `"lambert"`.
    pub albedo: Option<f64>,
    /// GGX roughness `α` of a conductor (`"copper"`). Zero is a smooth mirror.
    pub ggx_alpha: Option<f64>,
}

/// Sensor. The values are test values, not measured data.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorSection {
    /// Quantum efficiency, spectrally flat (test value, in `[0, 1]`).
    pub qe: f64,
    /// Conversion gain (e⁻ per DN).
    pub gain_e_per_dn: f64,
    /// Full-well capacity (e⁻).
    pub full_well_e: f64,
    /// Readout noise (e⁻ rms).
    pub read_noise_e_rms: f64,
    /// Dark current (e⁻/s).
    pub dark_rate_e_per_s: f64,
    /// Black level (DN).
    pub black_level_dn: u16,
    /// ADC bit depth, `1..=16`.
    pub adc_bits: u32,
}

/// Exposure rule.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExposureSection {
    /// Only `"sunny16"` is supported.
    pub rule: String,
    /// ISO-style sensitivity number used by the rule.
    pub iso: f64,
}
