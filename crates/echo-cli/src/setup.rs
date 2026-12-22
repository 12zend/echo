//! Builds the render setup (scene, camera, sensor, sun) from a parsed scene file and the parameter registry.
//!
//! Constants and solar values are read from `params/` (ADR-0002 §2). Nothing physical is typed in here.
//!
//! Terms: PH-08-087, PH-08-059, PH-08-038, PH-28-001, PH-28-004

use std::path::Path;

use echo_core::math::Vec3;
use echo_core::spectral::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, Spectrum};
use echo_core::units::{Area, Frequency, Length, SpectralRadiance, Time};
use echo_light::geometry::{Plane, Shape, Sphere};
use echo_light::integrator::light::LightConfig;
use echo_light::integrator::{
    Material, PathConfig, Primitive, Scene, SpectralSurface, SunDisk, angular_radius,
};
use echo_observer::camera::ThinLensCamera;
use echo_observer::sensor::SensorParams;
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;
use echo_optmat::metal::MetalIor;
use echo_params::{NonDefault, Overrides, Registry};

use crate::caustics::bounding_sphere;
use crate::config::{CameraSection, SceneFile};
use crate::{CliError, err};

/// Everything the renderer needs. Built once from a scene file.
pub struct RenderSetup {
    /// Title copied from the scene file.
    pub title: String,
    /// Geometry, materials and the solar disk.
    pub scene: Scene,
    /// Thin-lens camera (camera frame: lens at `z = 0`, optical axis `+z`).
    pub camera: ThinLensCamera,
    /// Lens centre in world coordinates (m).
    pub eye: Vec3<f64>,
    /// Camera-frame axes in world coordinates: `[x, y, z]`. Sensor `+x` is image right,
    /// sensor `-y` is image top. `x` is `-right` because the thin lens inverts the image.
    pub axes: [Vec3<f64>; 3],
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Samples per pixel.
    pub spp: u32,
    /// Seed of all random numbers in the render.
    pub seed: u64,
    /// Path tracer settings (defaults).
    pub path: PathConfig,
    /// Sensor quantum efficiency (flat test value).
    pub qe: echo_core::spectral::Spectrum,
    /// Sensor parameters, including pixel area and exposure time.
    pub sensor: SensorParams,
    /// Pixel pitch `(x, y)` on the sensor.
    pub pitch: (Length, Length),
    /// Planck constants from `params/`.
    pub constants: PlanckConstants,
    /// Simplified Sun model from `params/`.
    pub sun_model: SunModel,
    /// Unit direction from the scene towards the Sun.
    pub sun_direction: Vec3<f64>,
    /// Angular radius of the Sun (rad), `asin(R / 1 au)` from `params/`.
    pub sun_half_angle: f64,
    /// Ground albedo (flat).
    pub ground_albedo: f64,
    /// Parameter overrides in effect that differ from the defaults.
    pub non_default: Vec<NonDefault>,
    /// Hash of the parameter defaults (see `params/DEFAULTS.lock`).
    pub defaults_hash: String,
    /// Materials in the scene, for the reproduction metadata.
    pub materials: Vec<String>,
    /// ISO number of the exposure rule.
    pub iso: f64,
    /// Light-tracer configuration. `Some` when the caustic estimator is on (ADR-0004); then the
    /// path tracer discards `E D S⁺ L` in [`RenderSetup::path`].
    pub caustic_light: Option<LightConfig>,
    /// Whether the preview is adapted from the Sun's white to D65 (T-0041).
    pub white_balance: bool,
}

/// Parses `text` as a scene file and builds the setup. Relative paths in the file are resolved
/// against `base_dir`.
///
/// Terms: PH-08-087, PH-28-004
pub fn build(text: &str, base_dir: &Path, registry: &Registry) -> Result<RenderSetup, CliError> {
    let file: SceneFile = toml::from_str(text).map_err(err)?;
    build_from_file(&file, base_dir, registry)
}

/// Builds the setup from a parsed scene file.
///
/// Terms: PH-08-087, PH-28-004
pub fn build_from_file(
    file: &SceneFile,
    base_dir: &Path,
    registry: &Registry,
) -> Result<RenderSetup, CliError> {
    let mut overrides = Overrides::new();
    for (id, &value) in &file.params {
        overrides.set(id.clone(), value);
    }
    let params = registry.with_overrides(&overrides).map_err(err)?;

    let r = &file.render;
    if r.width == 0 || r.height == 0 || r.spp == 0 {
        return Err(CliError(
            "render width, height and spp must be positive".into(),
        ));
    }

    // Sun: direction from the scene file; size and temperature from params/.
    let constants = PlanckConstants::from_params(&params).map_err(err)?;
    let sun_model = SunModel::from_params(&params).map_err(err)?;
    let sun_radius = params.get::<Length>("astro.sun.radius").map_err(err)?;
    let au = params.get::<Length>("astro.au").map_err(err)?;
    let sun_half_angle = angular_radius(sun_radius, au);
    let zenith = file.sun.zenith_deg;
    if !(zenith > 0.0 && zenith < 90.0) {
        return Err(CliError("sun zenith must be in (0, 90) degrees".into()));
    }
    let (sz, cz) = zenith.to_radians().sin_cos();
    let (sa, ca) = file.sun.azimuth_deg.to_radians().sin_cos();
    let sun_direction = Vec3::new(sz * ca, cz, sz * sa);

    // Camera and its axes in world coordinates.
    let camera = build_camera(&file.camera)?;
    let (eye, axes) = camera_axes(&file.camera);
    let pitch = (
        Length::new(file.camera.sensor_width_m / r.width as f64),
        Length::new(file.camera.sensor_height_m / r.height as f64),
    );

    // Scene: ground, spheres and the solar disk.
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    let albedo = file.ground.albedo;
    check_unit_interval("ground albedo", albedo)?;
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        )),
        Material::lambertian(flat_spectrum(albedo)?),
    ));
    let mut materials = vec![format!("ground: lambert, albedo {albedo} (test surface)")];
    for sphere in &file.spheres {
        if !sphere.radius_m.is_finite() || sphere.radius_m <= 0.0 {
            return Err(CliError("sphere radius must be positive".into()));
        }
        let material = match sphere.material.as_str() {
            "n-bk7" => {
                let rel = sphere
                    .glass_file
                    .as_deref()
                    .ok_or_else(|| CliError("material n-bk7 needs glass_file".into()))?;
                let glass = Glass::load(&base_dir.join(rel)).map_err(err)?;
                let surface = SpectralSurface::dielectric(glass, 0.0).map_err(err)?;
                materials.push(format!("sphere: n-bk7 ({rel}), r = {} m", sphere.radius_m));
                Material::surface(surface)
            }
            "lambert" => {
                let a = sphere
                    .albedo
                    .ok_or_else(|| CliError("material lambert needs albedo".into()))?;
                check_unit_interval("sphere albedo", a)?;
                materials.push(format!("sphere: lambert, albedo {a}"));
                Material::lambertian(flat_spectrum(a)?)
            }
            "copper" => {
                let alpha = sphere
                    .ggx_alpha
                    .ok_or_else(|| CliError("material copper needs ggx_alpha".into()))?;
                if !(alpha.is_finite() && (0.0..=1.0).contains(&alpha)) {
                    return Err(CliError(format!(
                        "ggx_alpha must be in [0, 1], got {alpha}"
                    )));
                }
                let (n, k) = copper_spectra()?;
                materials.push(format!(
                    "sphere: copper (Johnson & Christy 1972, data/optics/metal/Cu.csv), GGX alpha {alpha}, r = {} m",
                    sphere.radius_m
                ));
                Material::surface(SpectralSurface::conductor(n, k, alpha))
            }
            other => return Err(CliError(format!("unknown sphere material: {other}"))),
        };
        scene.push(Primitive::new(
            Shape::Sphere(Sphere::new(
                Vec3::new(sphere.center[0], sphere.center[1], sphere.center[2]),
                sphere.radius_m,
            )),
            material,
        ));
    }
    scene.set_sun(SunDisk::new(
        sun_model,
        constants,
        sun_direction,
        sun_half_angle,
    ));

    // Caustic estimator (ADR-0004). The emission disk of the light tracer covers the bounding
    // sphere of every finite object (the spheres; the ground is infinite and needs no bound).
    let caustic_on = match r.caustics.as_deref() {
        None => false,
        Some("light_tracer") => true,
        Some(other) => {
            return Err(CliError(format!(
                "unknown caustics estimator: {other} (only light_tracer)"
            )));
        }
    };
    let path = PathConfig {
        light_split: caustic_on,
        ..PathConfig::default()
    };
    let caustic_light = if caustic_on {
        let spheres: Vec<([f64; 3], f64)> = file
            .spheres
            .iter()
            .map(|s| (s.center, s.radius_m))
            .collect();
        let (center, radius) = bounding_sphere(&spheres).ok_or_else(|| {
            CliError("caustics = \"light_tracer\" needs at least one sphere".into())
        })?;
        materials.push("caustics: light tracer (E D S+ L split, ADR-0004)".into());
        Some(LightConfig {
            center,
            radius,
            max_depth: path.max_depth,
        })
    } else {
        None
    };

    let white_balance = match file.preview.white_balance.as_deref() {
        None => false,
        Some("sun") => true,
        Some(other) => {
            return Err(CliError(format!(
                "unknown preview white balance: {other} (only sun)"
            )));
        }
    };

    // Sensor and exposure. The sunny-16 rule gives t = (N/16)^2 / ISO, so N^2 / t is fixed.
    let s = &file.sensor;
    check_unit_interval("sensor qe", s.qe)?;
    if file.exposure.rule != "sunny16" {
        return Err(CliError(format!(
            "unknown exposure rule: {} (only sunny16)",
            file.exposure.rule
        )));
    }
    if !file.exposure.iso.is_finite() || file.exposure.iso <= 0.0 {
        return Err(CliError("iso must be positive".into()));
    }
    let exposure_s = (file.camera.f_number / 16.0).powi(2) / file.exposure.iso;
    let pixel_area = pitch.0.value() * pitch.1.value();
    let sensor = SensorParams {
        pixel_area: Area::new(pixel_area),
        exposure: Time::new(exposure_s),
        dark_rate: Frequency::new(s.dark_rate_e_per_s),
        full_well_e: s.full_well_e,
        gain_e_per_dn: s.gain_e_per_dn,
        read_noise_e_rms: s.read_noise_e_rms,
        black_level_dn: s.black_level_dn,
        adc_bits: s.adc_bits,
    };
    let qe = flat_spectrum(s.qe)?;

    Ok(RenderSetup {
        title: file.meta.title.clone(),
        scene,
        camera,
        eye,
        axes,
        width: r.width,
        height: r.height,
        spp: r.spp,
        seed: r.seed,
        path,
        qe,
        sensor,
        pitch,
        constants,
        sun_model,
        sun_direction,
        sun_half_angle,
        ground_albedo: albedo,
        non_default: params.non_default(),
        defaults_hash: params.defaults_hash(),
        materials,
        iso: file.exposure.iso,
        caustic_light,
        white_balance,
    })
}

/// Complex index of copper `(n, k)` as spectra over the sampled range, every 5 nm, from the
/// Johnson & Christy (1972) table of `echo-optmat` (linear interpolation in the table).
///
/// Terms: PH-08-078, PH-08-010
fn copper_spectra() -> Result<(Spectrum, Spectrum), CliError> {
    let metal = MetalIor::load("Cu").map_err(err)?;
    let mut n = Vec::new();
    let mut k = Vec::new();
    let mut nm = LAMBDA_MIN_NM;
    while nm <= LAMBDA_MAX_NM {
        let lambda = Length::new(nm * 1e-9);
        let ior = metal.ior_at(lambda).map_err(err)?;
        n.push((lambda, ior.n));
        k.push((lambda, ior.k));
        nm += 5.0;
    }
    Ok((
        Spectrum::new(&n).map_err(err)?,
        Spectrum::new(&k).map_err(err)?,
    ))
}

fn build_camera(c: &CameraSection) -> Result<ThinLensCamera, CliError> {
    if c.model != "thin_lens" {
        return Err(CliError(format!("unknown camera model: {}", c.model)));
    }
    ThinLensCamera::new(
        Length::new(c.focal_length_m),
        c.f_number,
        Length::new(c.focus_distance_m),
        Length::new(c.sensor_width_m),
        Length::new(c.sensor_height_m),
    )
    .map_err(err)
}

/// Lens centre and camera-frame axes `[x, y, z]` in world coordinates.
///
/// With `forward` the viewing direction and `right = forward × up`, the true image-right is
/// `right`. The thin lens maps scene `+X` to sensor `-x`, so the camera `x` axis is `-right`.
/// The camera `y` axis is the true up and `z` the forward direction. These three form a
/// right-handed frame.
fn camera_axes(c: &CameraSection) -> (Vec3<f64>, [Vec3<f64>; 3]) {
    let eye = v3(c.eye);
    let target = v3(c.target);
    let up = v3(c.up);
    let forward = (target - eye).normalized();
    let right = forward.cross(up).normalized();
    let true_up = right.cross(forward);
    (eye, [right * -1.0, true_up, forward])
}

fn v3(a: [f64; 3]) -> Vec3<f64> {
    Vec3::new(a[0], a[1], a[2])
}

fn check_unit_interval(what: &str, x: f64) -> Result<(), CliError> {
    if x.is_finite() && (0.0..=1.0).contains(&x) {
        Ok(())
    } else {
        Err(CliError(format!("{what} must be in [0, 1], got {x}")))
    }
}

/// A spectrum with the same value over the sampled range.
fn flat_spectrum(value: f64) -> Result<Spectrum, CliError> {
    Spectrum::new(&[
        (Length::new(LAMBDA_MIN_NM * 1e-9), value),
        (Length::new(LAMBDA_MAX_NM * 1e-9), value),
    ])
    .map_err(err)
}
