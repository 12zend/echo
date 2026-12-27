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
    /// Sun direction. Its size and temperature come from `params/astro/`. With `place_time` the
    /// direction comes from the place and the time instead (T-0078).
    pub sun: SunSection,
    /// Place and time (T-0078). Absent means the sun is given by `[sun]` and the sky is the
    /// provisional one (or black).
    #[serde(default)]
    pub place_time: Option<PlaceTimeSection>,
    /// Physical atmosphere (T-0078), required with `place_time`.
    #[serde(default)]
    pub atmosphere: Option<AtmosphereSection>,
    /// Lambertian ground with a spectrally constant albedo.
    pub ground: GroundSection,
    /// Spheres, in order of appearance.
    #[serde(default, rename = "sphere")]
    pub spheres: Vec<SphereSection>,
    /// Solid boxes, each a closed Lambertian solid (T-0063: desk top and legs).
    #[serde(default, rename = "box")]
    pub boxes: Vec<BoxSection>,
    /// Lambertian parallelograms, one surface each (T-0063: room walls and ceiling).
    #[serde(default, rename = "quad")]
    pub quads: Vec<QuadSection>,
    /// Windows: parallelograms with no surface, through which the sky is seen (T-0063).
    #[serde(default, rename = "window")]
    pub windows: Vec<WindowSection>,
    /// Glass cups with optional water and floating ice (T-0063).
    #[serde(default, rename = "cup")]
    pub cups: Vec<CupSection>,
    /// Entries of the catalogue of phenomena (`echo-cli phenomena` lists them).
    #[serde(default, rename = "phenomenon")]
    pub phenomena: Vec<PhenomenonSection>,
    /// Monitors that show the result of a lab or a picture.
    #[serde(default, rename = "screen")]
    pub screens: Vec<ScreenSection>,
    /// Air that all things of the scene share. Absent means that the phenomena which need air move
    /// their own.
    #[serde(default)]
    pub air: Option<AirSection>,
    /// Spectral sky radiance seen through the windows (provisional, T-0063). Absent means a
    /// black sky, as before.
    #[serde(default)]
    pub sky: Option<SkySection>,
    /// Sensor (test values, see the scene file comments).
    pub sensor: SensorSection,
    /// Exposure rule.
    pub exposure: ExposureSection,
    /// Preview (non-physical display) options.
    #[serde(default)]
    pub preview: PreviewSection,
    /// Photograph, developed as a camera does it. Absent means none.
    #[serde(default)]
    pub photo: Option<PhotoSection>,
    /// What a person at the place of the camera sees (`eye.png`). Absent means none.
    #[serde(default)]
    pub eye: Option<EyeSection>,
    /// What a person at the place of the camera hears (`sound.wav`). Absent means none.
    #[serde(default)]
    pub ears: Option<EarsSection>,
    /// Movement while the shutter is open. Absent means that everything stands still.
    #[serde(default)]
    pub motion: Option<MotionSection>,
    /// Output options beyond the RAW, preview and metadata (T-0065). Absent means none.
    #[serde(default)]
    pub output: OutputSection,
}

/// Development of a photograph (`photo.png`). The RAW and the preview do not change.
///
/// Terms: PH-28-001, PH-28-004, PH-28-013
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PhotoSection {
    /// Brighter or darker than the exposure rule, stops.
    pub stops: f64,
    /// Colour temperature that becomes neutral (K). Absent: found from the picture, or D65.
    pub white_k: Option<f64>,
    /// Finds the colour temperature of the light in the picture, as cameras do.
    pub auto_white: bool,
    /// Share of the light that strays in the lens (%). A coated lens has 0.5 to 3.
    pub glare_percent: f64,
    /// Removal of the grain that the number of samples leaves, 0 to 2. An estimate.
    pub denoise: f64,
    /// Compression of large differences of brightness, 0 (one exposure) to 1, as phones do it.
    pub local: f64,
    /// Noise of the photons and of the readout.
    pub grain: bool,
    /// `"Camera"`, `"Clip"` or `"SoftHighlights"`.
    pub tone: crate::develop::Tone,
    /// Writes `photo.jpg` too, with this quality (1 to 100).
    pub jpeg_quality: Option<u8>,
}

impl Default for PhotoSection {
    fn default() -> Self {
        Self {
            stops: 0.0,
            white_k: None,
            auto_white: true,
            glare_percent: 1.0,
            denoise: 1.0,
            local: 0.45,
            grain: true,
            tone: crate::develop::Tone::Camera,
            jpeg_quality: None,
        }
    }
}

/// Eye of a person at the place of the camera.
///
/// Terms: PH-16-010, PH-16-017, PH-16-031
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EyeSection {
    /// Age (years). The lens scatters more with the years.
    pub age: f64,
    /// Colour of the iris: 0 black, 0.5 brown, 1 blue, 1.2 very light.
    pub pigment: f64,
    /// Luminance (cd/m²) that the eye had been adapted to before. Absent: adapted to the scene.
    pub before_cd_m2: Option<f64>,
    /// Time (s) since then.
    pub seconds: f64,
    /// Where the eye looks: share of the width and of the height, from the upper left. The picture gets
    /// blurred away from there as the retina does it. Absent: sharp everywhere, for a person who looks
    /// around in the picture.
    pub gaze: Option<[f64; 2]>,
    /// Number of floaters in the vitreous body whose shadows drift over the retina.
    pub floaters: u32,
    /// Distance between the eyes (m), 0.063 for most adults. Writes `eye_left.png` and `eye_right.png`,
    /// both turned to the point in focus.
    pub between_m: Option<f64>,
}

impl Default for EyeSection {
    fn default() -> Self {
        Self {
            age: 30.0,
            pigment: 0.5,
            before_cd_m2: None,
            seconds: 0.0,
            gaze: None,
            floaters: 0,
            between_m: None,
        }
    }
}

/// Ears of a person at the place of the camera, who looks where the camera looks.
///
/// Terms: PH-17-001, PH-16-046
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EarsSection {
    /// Length of the sound (s), from the time of the phenomena on.
    pub seconds: f64,
    /// Temperature of the air (°C).
    pub temperature_c: f64,
    /// Relative humidity (%).
    pub humidity_percent: f64,
    /// Share of the pressure that the ground sends back in the open: 1 for water and concrete, less for
    /// grass.
    pub ground_echo: f64,
    /// Lower corner of a box-shaped room (m). Absent: the walls of the phenomenon `room`, or none.
    pub room_min: Option<[f64; 3]>,
    /// Upper corner.
    pub room_max: Option<[f64; 3]>,
    /// Share of the sound energy that walls, floor and ceiling take in. 0.2 for a furnished room.
    pub wall_absorption: f64,
}

impl Default for EarsSection {
    fn default() -> Self {
        Self {
            seconds: 5.0,
            temperature_c: 20.0,
            humidity_percent: 50.0,
            ground_echo: 0.7,
            room_min: None,
            room_max: None,
            wall_absorption: 0.2,
        }
    }
}

/// Movement while the shutter is open. The time of the shutter is that of `[exposure]`. The phenomena
/// go on by themselves; their `velocity_m_s` and `spin_deg_s` move them as a whole.
///
/// Terms: PH-28-002, PH-28-003
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MotionSection {
    /// Moments at which the light is gathered. The scene is computed anew for each.
    pub slices: usize,
    /// Time that the sensor takes to read its rows from the top to the bottom (s). 0 is a global
    /// shutter; sensors of phones take 10 to 30 ms.
    pub readout_s: f64,
    /// Velocity of the camera (m/s).
    pub camera_velocity_m_s: [f64; 3],
    /// Turn of the camera (degrees/s): to the right, upwards, clockwise.
    pub camera_turn_deg_s: [f64; 3],
}

impl Default for MotionSection {
    fn default() -> Self {
        Self {
            slices: 8,
            readout_s: 0.0,
            camera_velocity_m_s: [0.0; 3],
            camera_turn_deg_s: [0.0; 3],
        }
    }
}

/// Output options (T-0065).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputSection {
    /// Writes `spectral.exr`: the irradiance per wavelength bin, the physical stage with no
    /// develop step (ADR-0003 §4).
    #[serde(default)]
    pub spectral_exr: bool,
    /// Width of the wavelength bins (nm). Default 5 nm; the sampled range is 360–830 nm.
    #[serde(default = "default_bin_width_nm")]
    pub bin_width_nm: f64,
}

fn default_bin_width_nm() -> f64 {
    5.0
}

impl Default for OutputSection {
    fn default() -> Self {
        Self {
            spectral_exr: false,
            bin_width_nm: default_bin_width_nm(),
        }
    }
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
    /// Caustic irradiance map (T-0101): `caustic_map = { cell_mm = 0.2 }`. Absent means off. The
    /// map is read by the path tracer for the class `E S⁺ D S⁺ L` at Lambertian targets. Needs the
    /// sun, a sphere, cup or ice (for the bounding sphere), and the thin lens without a polarizer.
    #[serde(default)]
    pub caustic_map: Option<CausticMapSection>,
    /// Stratified hero wavelength over the samples of a pixel (T-0107). Absent means on; `false`
    /// gives the independent draws of the earlier renders.
    #[serde(default = "default_hero_stratified")]
    pub hero_stratified: bool,
    /// Camera-side specular branching (T-0107): the number of smooth dielectric vertices, from
    /// the camera, that both branches are followed at (`0..=3`). Absent means 0 (off). The path
    /// count grows by up to `2^k`. Not with a polarizer.
    #[serde(default)]
    pub camera_branch: u32,
}

/// Default of `render.hero_stratified` (T-0107).
fn default_hero_stratified() -> bool {
    true
}

/// Caustic irradiance map settings (T-0101).
///
/// Terms: PH-08-051
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausticMapSection {
    /// Side of a grid cell on the target face, in millimetres. Must be positive. The default
    /// of the design is 0.2 mm; halving it changes the map's smoothing bias (see the metadata).
    pub cell_mm: f64,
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
    /// Ideal linear polarizer in front of the sensor (T-0065), angle in degrees. Zero is the
    /// camera `x` axis (`RenderSetup::axes[0]`); the angle is measured towards the second Stokes
    /// axis `propagation × reference` (ADR-0005). Only `"thin_lens"`; it renders the polarized
    /// path tracer and cannot be combined with `caustics = "light_tracer"`, `sensor.cfa` or
    /// `output.spectral_exr`. Absent means no polarizer.
    #[serde(default)]
    pub polarizer_deg: Option<f64>,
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

/// Place and time of the scene (T-0078). The sun is computed from them (`echo_cosmos`, T-0073).
///
/// Frames: `y` is the local vertical, the azimuth is measured from `+x` towards `+z`, and
/// `north_azimuth_deg` is the world angle of geographic north (`0`: `+x` is north, `+z` is east).
///
/// Terms: PH-18-054
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlaceTimeSection {
    /// Geodetic latitude (degrees, north positive).
    pub latitude_deg: f64,
    /// Longitude (degrees, east positive).
    pub longitude_deg: f64,
    /// Height above the ellipsoid (m).
    #[serde(default)]
    pub height_m: f64,
    /// Time in UTC, `YYYY-MM-DDTHH:MM:SSZ`.
    pub utc: String,
    /// `TT − UT1` in seconds at the time of the render. An input: the scene's author takes the
    /// value for the date from the IERS table.
    pub delta_t_s: f64,
    /// World angle of geographic north (degrees, from `+x` towards `+z`).
    #[serde(default)]
    pub north_azimuth_deg: f64,
}

/// The physical atmosphere (T-0078). Its parameters are the `env.atmos.*` and `env.planet.*`
/// values in effect, changed through `[params]`.
///
/// Terms: PH-08-024, PH-08-106
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtmosphereSection {
    /// Atmosphere model. Only `"us1976"` (U.S. Standard Atmosphere 1976 with the mid-latitude
    /// ozone table).
    pub model: String,
    /// Lambertian albedo of the ground outside the room, seen by the sky. A test value, not
    /// measured.
    pub ground_albedo: f64,
    /// Number of paths of each `trace_sky` run of the sky table.
    pub paths: u64,
    /// Seed of the sky table's random numbers.
    pub seed: u64,
    /// Number of azimuth nodes of the sky table (even, at least 4).
    #[serde(default = "default_azimuth_nodes")]
    pub azimuth_nodes: usize,
    /// How far one can see (km). The air between the camera and far things then takes light away and adds
    /// its own. Absent means no air between the things of the scene.
    #[serde(default)]
    pub visibility_km: Option<f64>,
    /// Atmospheric refraction of the direct sunlight and of the Sun's position (T-0089). The
    /// default `true` is the real atmosphere; `false` is the straight-line counterfactual.
    #[serde(default = "default_true")]
    pub refraction: bool,
}

fn default_azimuth_nodes() -> usize {
    24
}

/// Sun direction. Zenith is measured from the ground normal (+y), azimuth from +x towards +z.
///
/// With `[place_time]` the zenith and the azimuth must be absent (the sun comes from the place and
/// the time); without it they are required.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SunSection {
    /// Zenith angle in degrees (0 < z < 90). Absent with `[place_time]`.
    #[serde(default)]
    pub zenith_deg: Option<f64>,
    /// Azimuth in degrees. Absent with `[place_time]`.
    #[serde(default)]
    pub azimuth_deg: Option<f64>,
    /// Whether the solar disk is in the scene. `false` keeps the direction (and the sky's
    /// normalisation, which is taken from the Sun) but adds no disk: a sky-only render, used by
    /// the tests (T-0063). The caustic estimator needs `true`.
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

/// Surface from the list of finishes of `echo-phenomena`: soap film, varnish, hot steel, ...
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FinishSection {
    /// Name in the list.
    pub id: String,
    /// Inputs that differ from the real defaults, in the units of the list.
    #[serde(default)]
    pub inputs: BTreeMap<String, f64>,
}

/// Phenomenon of the catalogue placed in the scene.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhenomenonSection {
    /// Name in the catalogue.
    pub kind: String,
    /// Where its origin goes (m). It stands on its own `y = 0`.
    #[serde(default)]
    pub position: [f64; 3],
    /// Rotation about x, then y, then z (degrees).
    #[serde(default)]
    pub rotation_deg: [f64; 3],
    /// Scale of the model. Not physical: the phenomenon is computed at its own size.
    #[serde(default = "default_scale")]
    pub scale: f64,
    /// Time since its start (s).
    #[serde(default)]
    pub time_s: f64,
    /// Velocity as a whole (m/s), for `[motion]` and series of pictures.
    #[serde(default)]
    pub velocity_m_s: [f64; 3],
    /// Change of `rotation_deg` (degrees/s).
    #[serde(default)]
    pub spin_deg_s: [f64; 3],
    /// Inputs that differ from the real defaults, in the units of the catalogue.
    #[serde(default)]
    pub inputs: BTreeMap<String, f64>,
}

/// Monitor on a stand: the display of an instrument.
///
/// Terms: PH-28-013, PH-20-007
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScreenSection {
    /// Lab whose picture it shows (`echo-cli lab list`).
    #[serde(default)]
    pub lab: Option<String>,
    /// Which picture of the lab, from 0. Its curves come after its images.
    #[serde(default)]
    pub image: usize,
    /// Picture file (PNG or JPEG) in place of a lab, relative to the scene file.
    #[serde(default)]
    pub file: Option<String>,
    /// Where its foot stands (m).
    #[serde(default)]
    pub position: [f64; 3],
    /// Turn about the vertical (degrees). 0 looks along `+z`.
    #[serde(default)]
    pub turn_deg: f64,
    /// Width of the lit area (m).
    #[serde(default = "default_screen_width")]
    pub width_m: f64,
    /// Luminance of white (cd/m²).
    #[serde(default = "default_screen_white")]
    pub white_cd_m2: f64,
}

impl Default for ScreenSection {
    fn default() -> Self {
        Self {
            lab: None,
            image: 0,
            file: None,
            position: [0.0; 3],
            turn_deg: 0.0,
            width_m: default_screen_width(),
            white_cd_m2: default_screen_white(),
        }
    }
}

fn default_screen_width() -> f64 {
    0.52
}

/// Usual for an office monitor.
fn default_screen_white() -> f64 {
    200.0
}

/// Air of the scene: a room, a garden or a landscape. Every flame, lamp, hot body, cup of water and
/// stick of incense gives its heat, vapour and smoke to it, all solid things stand in its way, and
/// the sunlit ground warms it.
///
/// Terms: PH-05-029, PH-05-054, PH-08-108, PH-09-013
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct AirSection {
    /// Lowest corner (m). Its height is that of the floor. Absent, together with `max`, means a box
    /// around the things.
    pub min: Option<[f64; 3]>,
    /// Highest corner (m).
    pub max: Option<[f64; 3]>,
    /// Cells along the longest side.
    pub cells: usize,
    /// `"open"`: fresh air at the sides and above. `"repeat"`: the scene goes on in the same way
    /// sideways, as a wide landscape does.
    pub sides: String,
    /// Temperature at the ground (°C).
    pub temperature_c: f64,
    /// Relative humidity at the ground (%).
    pub humidity_percent: f64,
    /// Pressure at the ground (Pa).
    pub pressure_pa: f64,
    /// Wind along x and z (m/s).
    pub wind_m_s: [f64; 2],
    /// Height of the well-mixed air (m).
    pub mixed_height_m: f64,
    /// Rise of the potential temperature above it (K/km).
    pub stability_k_per_km: f64,
    /// Roughness length of the ground (m).
    pub roughness_m: f64,
    /// Whether the Sun of the scene warms the ground and the tops of things.
    pub sun_warms: bool,
    /// Share of the heat of the ground that evaporates water: 0 for dry sand, about 0.5 for grass.
    pub ground_wet: f64,
    /// Heat of the ground (W/m²) in place of that from the Sun.
    pub ground_heat_w_m2: Option<f64>,
    /// Droplets per m³ of cloudy air. Absent means 3e8 for clouds and 5e10 for steam.
    pub nuclei_per_m3: Option<f64>,
    /// Whether warm air bends the light.
    pub haze: bool,
    /// Time that the air has moved before the picture (s). Absent means until the plumes have
    /// filled the box.
    pub time_s: Option<f64>,
    /// Seed of the turbulence.
    pub seed: u64,
}

impl Default for AirSection {
    fn default() -> Self {
        Self {
            min: None,
            max: None,
            cells: 72,
            sides: "open".into(),
            temperature_c: 20.0,
            humidity_percent: 50.0,
            pressure_pa: 101_325.0,
            wind_m_s: [0.0; 2],
            mixed_height_m: 0.0,
            stability_k_per_km: 0.0,
            roughness_m: 1e-3,
            sun_warms: true,
            ground_wet: 0.5,
            ground_heat_w_m2: None,
            nuclei_per_m3: None,
            haze: true,
            time_s: None,
            seed: 1,
        }
    }
}

fn default_scale() -> f64 {
    1.0
}

/// Stands for a missing albedo; the range check refuses it.
fn no_albedo() -> f64 {
    f64::NAN
}

/// Solid box `min ≤ x ≤ max` (metres, world coordinates), Lambertian.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoxSection {
    /// Lower corner (m).
    pub min: [f64; 3],
    /// Upper corner (m).
    pub max: [f64; 3],
    /// Spectrally constant albedo in `[0, 1]`. Provisional value, not measured (T-0063). Not
    /// needed with `finish`.
    #[serde(default = "no_albedo")]
    pub albedo: f64,
    /// Finish in place of the plain surface.
    #[serde(default)]
    pub finish: Option<FinishSection>,
}

/// Parallelogram `origin + a edge_u + b edge_v`, `a, b` in `[0, 1]`, Lambertian and one-sided
/// in the sense of the other surfaces (both sides reflect the same way).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuadSection {
    /// Corner (m).
    pub origin: [f64; 3],
    /// First edge (m).
    pub edge_u: [f64; 3],
    /// Second edge (m).
    pub edge_v: [f64; 3],
    /// Spectrally constant albedo in `[0, 1]`. Provisional value, not measured (T-0063). Not
    /// needed with `finish`.
    #[serde(default = "no_albedo")]
    pub albedo: f64,
    /// Finish in place of the plain surface.
    #[serde(default)]
    pub finish: Option<FinishSection>,
}

/// Parallelogram opening through which the sky is seen (a portal, no surface).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowSection {
    /// Corner (m).
    pub origin: [f64; 3],
    /// First edge (m).
    pub edge_u: [f64; 3],
    /// Second edge (m).
    pub edge_v: [f64; 3],
}

/// A glass cup. Its own frame has `z` up and the base on `z = 0` on the axis; `base` puts the
/// centre of the outer base in world coordinates (`y` up). See `crate::objects` for the mapping.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CupSection {
    /// Centre of the outer base (world metres).
    pub base: [f64; 3],
    /// Outer radius at the wall (m).
    pub outer_radius_m: f64,
    /// Inner radius of the cavity (m).
    pub inner_radius_m: f64,
    /// Outer height from the base to the rim (m).
    pub height_m: f64,
    /// Thickness of the solid base (m).
    pub bottom_thickness_m: f64,
    /// Rim rounding radius (m).
    pub rim_radius_m: f64,
    /// Radius of the rounded outer edge between the wall and the base (m). Absent or `0` keeps
    /// the sharp edge. At most the base thickness and the wall thickness (see
    /// `CupSpec::surfaces_rounded`).
    #[serde(default)]
    pub base_round_m: f64,
    /// Glass file of the wall, relative to the scene file's directory (N-BK7 in the repository;
    /// the soda-lime glass of a real cup has no sourced data, see the scene comments).
    pub glass_file: String,
    /// Water in the cavity. Absent means an empty cup.
    #[serde(default)]
    pub water: Option<WaterSection>,
    /// Ice cubes floating in the water.
    #[serde(default)]
    pub ice: Vec<IceSection>,
}

/// Water in a cup (IAPWS R9-97 index, Segelstein absorption).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaterSection {
    /// Free-surface height above the outer base of the cup (m).
    pub fill_m: f64,
    /// Temperature (°C). The IAPWS formula is endorsed over its range.
    pub temperature_c: f64,
    /// Density (kg m⁻³) at that temperature. It sets the floating height of the ice.
    pub density_kg_m3: f64,
}

/// One ice cube, floating in the water of its cup.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IceSection {
    /// Horizontal position `(x, y)` in the cup frame (m), relative to the cup axis.
    pub position_m: [f64; 2],
    /// Side length of the cube before the chamfer (m). Test dimension.
    pub side_m: f64,
    /// Seed of the cube's shape (the shape is a function of the seed).
    pub seed: u64,
    /// Jitter of the facet planes, in `[0, 0.5)`. Test value.
    pub jitter: f64,
    /// Chamfer depth, in `(0, 1)`. Test value.
    pub chamfer: f64,
    /// Density (kg m⁻³) of the ice. Sets the floating height.
    pub density_kg_m3: f64,
}

/// Spectral sky (provisional, T-0063). Its spectral shape is a blackbody at `temperature_k`
/// times `λ⁻⁴`; its level is set so that the sky's horizontal irradiance is `horizontal_ratio`
/// times the direct solar horizontal irradiance. A P2 atmosphere replaces it.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkySection {
    /// Temperature of the blackbody shape (K). Provisional.
    pub temperature_k: f64,
    /// Ratio of the sky's horizontal irradiance to the direct solar horizontal irradiance,
    /// in `(0, 1]`. Provisional.
    pub horizontal_ratio: f64,
}

/// Lambertian ground.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroundSection {
    /// Spectrally constant albedo in `[0, 1]`. Test surface, not a real material.
    pub albedo: f64,
    /// `false` leaves the ground out (soap film in the air, things in space).
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Finish of the ground in place of the even one. `albedo` then only tells how much light the ground
    /// sends back to the sky.
    #[serde(default)]
    pub finish: Option<FinishSection>,
}

/// One sphere.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SphereSection {
    /// Centre (m).
    pub center: [f64; 3],
    /// Radius (m).
    pub radius_m: f64,
    /// `"n-bk7"` (needs `glass_file`), `"lambert"` (needs `albedo`), `"copper"` (needs
    /// `ggx_alpha`) or `"finish"` (needs `finish`).
    pub material: String,
    /// Path to a glass file, relative to the scene file's directory.
    pub glass_file: Option<String>,
    /// Spectrally constant albedo for `"lambert"`.
    pub albedo: Option<f64>,
    /// GGX roughness `α` of a conductor (`"copper"`). Zero is a smooth mirror.
    pub ggx_alpha: Option<f64>,
    /// Finish for `"finish"`.
    #[serde(default)]
    pub finish: Option<FinishSection>,
    /// Homogeneous medium inside the sphere (T-0065). Absent means no medium inside.
    #[serde(default)]
    pub interior: Option<InteriorSection>,
}

/// Participating medium inside a sphere. Coefficients are `[wavelength (nm), value]` points,
/// the value in m⁻¹ (the same unit as `sigma_a` and `sigma_s` of `echo_light::volume`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InteriorSection {
    /// Absorption coefficient `σ_a` (m⁻¹) at wavelengths in nm.
    pub sigma_a: Vec<[f64; 2]>,
    /// Scattering coefficient `σ_s` (m⁻¹) at wavelengths in nm.
    pub sigma_s: Vec<[f64; 2]>,
    /// Henyey–Greenstein asymmetry `g` in `(−1, 1)`.
    pub g: f64,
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
    /// CCD without anti-blooming: electrons above the full well run over along the column.
    #[serde(default)]
    pub blooming: bool,
    /// Share of the shutter time during which a CCD shifts the picture past the light, 0 to 1. A bright
    /// spot then draws a line over its whole column.
    #[serde(default)]
    pub smear: f64,
    /// Colour filter array phase: `"rggb"`, `"grbg"`, `"gbrg"` or `"bggr"` (T-0065). Absent means
    /// a monochrome sensor, the same as before the CFA existed.
    #[serde(default)]
    pub cfa: Option<String>,
    /// Per-channel QE of the CFA (test values, flat over wavelength, in `[0, 1]`). Required with
    /// `cfa`; the flat `qe` above is then not used.
    #[serde(default)]
    pub cfa_qe: Option<ChannelQeSection>,
}

/// Flat per-channel quantum efficiency of a CFA sensor (test values).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChannelQeSection {
    /// Red channel QE.
    pub r: f64,
    /// Green channel QE.
    pub g: f64,
    /// Blue channel QE.
    pub b: f64,
}

/// Exposure rule.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExposureSection {
    /// `"sunny16"`, `"manual"` (needs `time_s`), or `"auto"`: a small test picture sets the time,
    /// as the meter of a camera does. Flames, lamps and the night need one of the last two.
    pub rule: String,
    /// Shutter time (s) for `"manual"`.
    #[serde(default)]
    pub time_s: Option<f64>,
    /// ISO-style sensitivity number used by the rule.
    pub iso: f64,
}
