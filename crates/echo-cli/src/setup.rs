//! Builds the render setup (scene, camera, sensor, sun) from a parsed scene file and the parameter registry.
//!
//! Constants and solar values are read from `params/` (ADR-0002 §2). Nothing physical is typed in here.
//!
//! Terms: PH-08-087, PH-08-059, PH-08-038, PH-28-001, PH-28-004

use std::path::Path;

use echo_atmos::air::Obstacle;
use echo_core::math::Vec3;
use echo_core::spectral::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, LAMBDA_RANGE_NM, Spectrum};
use echo_core::units::{Area, Density, Frequency, Length, SpectralRadiance, Temperature, Time};
use echo_light::geometry::{ConvexSolid, HalfSpace, Mesh, Plane, Shape, Sphere, TriangleMesh};
use echo_light::integrator::extended::Haze;
use echo_light::integrator::light::LightConfig;
use echo_light::integrator::{CausticMap, CausticMapConfig, build_caustic_map};
use echo_light::integrator::{
    Material, PathConfig, Portal, Primitive, Scene, SpectralSurface, SunDisk, angular_radius,
};
use echo_light::volume::MediumSpec;
use echo_observer::camera::ThinLensCamera;
use echo_observer::lens::Lens;
use echo_observer::lens_camera::LensCamera;
use echo_observer::output::exr::SpectralBin;
use echo_observer::sensor::SensorParams;
use echo_observer::sensor::cfa::{BayerPattern, ChannelQe};
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;
use echo_optmat::metal::MetalIor;
use echo_optmat::transparent::{IceOptics, WaterOptics};
use echo_params::{NonDefault, Overrides, ParamSet, Registry};

use crate::caustics::bounding_sphere_with_points;
use crate::config::{CameraSection, InteriorSection, SceneFile};
use crate::objects::{CupFrame, CupOptics, add_cup_rounded, bounding_points, cup_spec, world_ice};
use crate::{CliError, err};
use crate::{atmos, sky};
use echo_cosmos::earth::EarthModel;

/// Wavelength at which a sequential lens is focused and its paraxial values are taken: the
/// helium d line, 587.5618 nm (vacuum). The value is the one used by the observer tests; it is
/// a reference choice, not a material constant.
pub const LAMBDA_REF_M: f64 = 587.5618e-9;

/// Optics of a `model = "lens"` camera (T-0050). The rays come from [`LensCamera`]; the thin
/// lens of the same focal length and f-number is kept in [`RenderSetup::camera`] for the
/// metadata and the exposure rule only.
pub struct LensOptics {
    /// Lens camera focused on the object distance `focus_distance_m` at [`LAMBDA_REF_M`].
    pub camera: LensCamera,
    /// Prescription name.
    pub lens_name: String,
    /// Paraxial effective focal length at [`LAMBDA_REF_M`] (m).
    pub focal_length_m: f64,
    /// Entrance-pupil diameter (m), `2 a` of the aperture stop. The stop must be the first
    /// surface, so the entrance pupil is the stop itself.
    pub entrance_pupil_diameter_m: f64,
    /// Effective f-number `f_eff / D_en`. The exposure rule uses this number.
    pub f_number: f64,
    /// Lens frame in world coordinates: `[x, y, z]`. `x` and `y` are the thin-lens camera
    /// axes; `z` is `-forward`, because the lens's light travels in `+z` and the object is at
    /// negative `z`. The sensor sits at `z = last vertex + sensor distance`.
    pub axes: [Vec3<f64>; 3],
}

/// Colour filter array of the sensor (T-0065). Test QE values, flat over wavelength.
pub struct CfaSetup {
    /// Phase of the Bayer tile.
    pub pattern: BayerPattern,
    /// Per-channel QE spectra (flat).
    pub qe: ChannelQe,
    /// The flat QE values `[R, G, B]` as written in the scene file.
    pub qe_values: [f64; 3],
}

/// Wavelength bins of the spectral EXR (T-0065): `[360, 830)` nm split into bins of equal width,
/// the last bin clipped to 830 nm.
pub struct SpectralBins {
    /// Bins in ascending order.
    pub bins: Vec<SpectralBin>,
    /// Lower edge of the first bin (nm).
    pub lower_nm: f64,
    /// Nominal bin width (nm).
    pub width_nm: f64,
}

impl SpectralBins {
    /// Index of the bin that contains `lambda`. The sampled range is `[360, 830)` nm, so the
    /// index is always in range.
    pub fn index(&self, lambda: Length) -> usize {
        let nm = lambda.value() * 1e9;
        let k = ((nm - self.lower_nm) / self.width_nm).floor();
        (k.max(0.0) as usize).min(self.bins.len() - 1)
    }
}

/// Bins of `width_nm` over the sampled range (T-0065).
///
/// # Errors
/// Returns an error for a width outside `(0, 470]` nm.
pub fn spectral_bins(width_nm: f64) -> Result<SpectralBins, CliError> {
    if !(width_nm.is_finite() && width_nm > 0.0 && width_nm <= LAMBDA_RANGE_NM) {
        return Err(CliError(format!(
            "bin_width_nm must be in (0, {LAMBDA_RANGE_NM}], got {width_nm}"
        )));
    }
    let lower = LAMBDA_MIN_NM;
    let count = ((LAMBDA_MAX_NM - lower) / width_nm).ceil() as usize;
    let bins = (0..count)
        .map(|k| {
            let a = lower + k as f64 * width_nm;
            let b = (a + width_nm).min(LAMBDA_MAX_NM);
            SpectralBin {
                center: Length::new(0.5 * (a + b) * 1e-9),
                width: Length::new((b - a) * 1e-9),
            }
        })
        .collect();
    Ok(SpectralBins {
        bins,
        lower_nm: lower,
        width_nm,
    })
}

/// Everything the renderer needs. Built once from a scene file.
pub struct RenderSetup {
    /// Title copied from the scene file.
    pub title: String,
    /// Geometry, materials and the solar disk.
    pub scene: Scene,
    /// Thin-lens camera (camera frame: lens at `z = 0`, optical axis `+z`). For `model = "lens"`
    /// this is the equivalent thin lens (see [`LensOptics`]).
    pub camera: ThinLensCamera,
    /// Sequential-lens optics. `Some` for `model = "lens"`; the rays then come from it.
    pub lens: Option<LensOptics>,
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
    /// Rows to render, from the top; the others stay black. `None` renders all.
    pub rows: Option<Vec<bool>>,
    /// Seed of all random numbers in the render.
    pub seed: u64,
    /// Path tracer settings (defaults).
    pub path: PathConfig,
    /// Sensor quantum efficiency (flat test value).
    pub qe: echo_core::spectral::Spectrum,
    /// Sensor parameters, including pixel area and exposure time.
    pub sensor: SensorParams,
    /// Charge runs over along the columns (CCD), and the share of the time of its transfer.
    pub overflow: (bool, f64),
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
    /// Name of the exposure rule.
    pub exposure_rule: String,
    /// Shutter time of the sunny-16 rule for the same lens and ISO number. The preview shows a
    /// surface in sunlight at its real reflectance for this time, and brighter for a longer one.
    pub sunny16: Time,
    /// ISO number of the exposure rule.
    pub iso: f64,
    /// Light-tracer configuration. `Some` when the caustic estimator is on (ADR-0004); then the
    /// path tracer discards `E D S⁺ L` in [`RenderSetup::path`].
    pub caustic_light: Option<LightConfig>,
    /// Caustic irradiance map (T-0101), built from the light paths `spp × width × height` of the
    /// seed. `Some` makes the thin-lens path tracer read it and discard its class.
    pub caustic_map: Option<CausticMap>,
    /// Whether the preview is adapted from the Sun's white to D65 (T-0041).
    pub white_balance: bool,
    /// Colour filter array (T-0065). `Some` makes the RAW a Bayer mosaic.
    pub cfa: Option<CfaSetup>,
    /// Spectral EXR bins (T-0065). `Some` writes `spectral.exr`.
    pub spectral: Option<SpectralBins>,
    /// Ideal linear polarizer angle (rad), measured from the camera `x` axis
    /// ([`RenderSetup::axes`]`[0]`) towards the second Stokes axis (T-0065). `Some` renders the
    /// polarized path tracer.
    pub polarizer: Option<f64>,
    /// The provisional sky (T-0063). `None` is a black sky.
    pub sky: Option<SkyRecord>,
    /// The physical sky of `[place_time]` and `[atmosphere]` (T-0078). `None` otherwise.
    pub atmos: Option<atmos::AtmosRecord>,
}

/// The provisional sky of a scene, for the metadata (T-0063).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyRecord {
    /// Temperature of the blackbody shape (K).
    pub temperature_k: f64,
    /// Ratio of the sky's to the direct sun's horizontal irradiance.
    pub horizontal_ratio: f64,
    /// Scale `s` of the spectral radiance `s g(λ)` (see [`crate::sky`]).
    pub scale: f64,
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
    build_inner(file, base_dir, registry, None, &Overrides::new())
}

/// Builds the setup from the text of a scene file, with `extra` applied over the scene's own
/// parameters. Returns the parameters in effect too.
///
/// Terms: PH-01-039, PH-28-004
pub fn build_in_world(
    text: &str,
    base_dir: &Path,
    registry: &Registry,
    extra: &Overrides,
) -> Result<(RenderSetup, ParamSet), CliError> {
    let file: SceneFile = toml::from_str(text).map_err(err)?;
    build_file_in_world(&file, base_dir, registry, extra)
}

/// [`build_in_world`] for a parsed scene file.
///
/// Terms: PH-01-039, PH-28-004
pub fn build_file_in_world(
    file: &SceneFile,
    base_dir: &Path,
    registry: &Registry,
    extra: &Overrides,
) -> Result<(RenderSetup, ParamSet), CliError> {
    let setup = build_inner(file, base_dir, registry, None, extra)?;
    let mut overrides = Overrides::new();
    for (id, &value) in &file.params {
        overrides.set(id.clone(), value);
    }
    overrides.merge(extra);
    let params = registry.with_overrides(&overrides).map_err(err)?;
    Ok((setup, params))
}

/// Builds the setup of a `model = "lens"` scene with `lens` in place of the prescription named
/// by `lens_file`. Used by the tests to vary the aperture without writing files.
///
/// Terms: PH-08-047, PH-28-007
pub fn build_from_file_with_lens(
    file: &SceneFile,
    base_dir: &Path,
    registry: &Registry,
    lens: Lens,
) -> Result<RenderSetup, CliError> {
    build_inner(file, base_dir, registry, Some(lens), &Overrides::new())
}

fn build_inner(
    file: &SceneFile,
    base_dir: &Path,
    registry: &Registry,
    lens_override: Option<Lens>,
    extra: &Overrides,
) -> Result<RenderSetup, CliError> {
    let mut overrides = Overrides::new();
    for (id, &value) in &file.params {
        overrides.set(id.clone(), value);
    }
    overrides.merge(extra);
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
    // Sun direction: from `[sun]` (zenith and azimuth), or from the place and the time with the
    // physical sky (`[place_time]` and `[atmosphere]`, T-0078).
    let place_info: Option<(atmos::Place, EarthModel)> = match (&file.place_time, &file.atmosphere)
    {
        (None, None) => None,
        (Some(_), None) => {
            return Err(CliError(
                "[place_time] needs an [atmosphere] section".into(),
            ));
        }
        (None, Some(_)) => {
            return Err(CliError("[atmosphere] needs a [place_time] section".into()));
        }
        (Some(pt), Some(_)) => {
            if file.sun.zenith_deg.is_some() || file.sun.azimuth_deg.is_some() {
                return Err(CliError(
                    "[sun] zenith_deg and azimuth_deg must be absent with [place_time]".into(),
                ));
            }
            if file.sky.is_some() {
                return Err(CliError(
                    "[sky] cannot be combined with [place_time]".into(),
                ));
            }
            let place = atmos::Place {
                latitude_deg: pt.latitude_deg,
                longitude_east_deg: pt.longitude_deg,
                height_m: pt.height_m,
                utc_seconds_j2000: atmos::parse_utc(&pt.utc)?,
                delta_t_s: pt.delta_t_s,
                north_azimuth_deg: pt.north_azimuth_deg,
            };
            Some((place, EarthModel::from_params(&params).map_err(err)?))
        }
    };
    let sun_geometry = match &place_info {
        Some((place, earth)) => Some(atmos::sun_geometry(place, earth)?),
        None => None,
    };
    // The apparent size of the Sun follows its distance at the render time (T-0082). Without
    // `[place_time]` the Sun is at 1 au.
    let sun_half_angle = match &sun_geometry {
        Some(geometry) => angular_radius(sun_radius, geometry.distance),
        None => angular_radius(sun_radius, au),
    };
    let sun_direction = match &sun_geometry {
        Some(geometry) => geometry.direction,
        None => {
            let zenith = file.sun.zenith_deg.ok_or_else(|| {
                CliError("[sun] zenith_deg is required without [place_time]".into())
            })?;
            if !(zenith > 0.0 && zenith < 90.0) {
                return Err(CliError("sun zenith must be in (0, 90) degrees".into()));
            }
            let (sz, cz) = zenith.to_radians().sin_cos();
            let (sa, ca) = file.sun.azimuth_deg.unwrap_or(0.0).to_radians().sin_cos();
            Vec3::new(sz * ca, cz, sz * sa)
        }
    };

    // Camera and its axes in world coordinates.
    let (eye, thin_axes) = camera_axes(&file.camera);
    let (camera, lens_optics) = match file.camera.model.as_str() {
        "thin_lens" => {
            if lens_override.is_some() {
                return Err(CliError(
                    "a lens override needs camera model = \"lens\"".into(),
                ));
            }
            (build_camera(&file.camera)?, None)
        }
        "lens" => {
            let lens = match lens_override {
                Some(lens) => lens,
                None => load_prescription(&file.camera, base_dir)?,
            };
            let optics = build_lens_optics(lens, &file.camera, &thin_axes)?;
            let equivalent = ThinLensCamera::new(
                Length::new(optics.focal_length_m),
                optics.f_number,
                Length::new(file.camera.focus_distance_m),
                Length::new(file.camera.sensor_width_m),
                Length::new(file.camera.sensor_height_m),
            )
            .map_err(err)?;
            (equivalent, Some(optics))
        }
        other => return Err(CliError(format!("unknown camera model: {other}"))),
    };
    let axes = match &lens_optics {
        Some(o) => o.axes,
        None => thin_axes,
    };
    let polarizer = match file.camera.polarizer_deg {
        None => None,
        Some(deg) => {
            if !deg.is_finite() {
                return Err(CliError("polarizer_deg must be finite".into()));
            }
            if lens_optics.is_some() {
                return Err(CliError(
                    "polarizer_deg needs camera model = \"thin_lens\" (the polarized tracer \
                     is not connected to the sequential lens yet, T-0065)"
                        .into(),
                ));
            }
            Some(deg.to_radians())
        }
    };
    let pitch = (
        Length::new(file.camera.sensor_width_m / r.width as f64),
        Length::new(file.camera.sensor_height_m / r.height as f64),
    );

    // Scene: ground, spheres and the solar disk.
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    let albedo = file.ground.albedo;
    check_unit_interval("ground albedo", albedo)?;
    let mut materials = Vec::new();
    if file.ground.enabled {
        let far = Vec3::new(1e4, 0.0, 1e4);
        let material = match &file.ground.finish {
            Some(f) => crate::phenomena::finish(f, &params, (far * -1.0, far), &mut materials)?,
            None => {
                materials.push(format!("ground: lambert, albedo {albedo} (test surface)"));
                Material::lambertian(flat_spectrum(albedo)?)
            }
        };
        scene.push(Primitive::new(
            Shape::Plane(Plane::new(
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            )),
            material,
        ));
    }
    let uses_catalogue = crate::phenomena::used(file);
    if uses_catalogue {
        for (on, what) in [
            (r.caustic_map.is_some(), "render.caustic_map"),
            (r.camera_branch > 0, "render.camera_branch"),
        ] {
            if on {
                return Err(CliError(format!(
                    "{what} does not work with phenomena and finishes: their light paths use the \
                     extended path tracer"
                )));
            }
        }
    }
    let mut air = match &file.air {
        Some(section) => Some(crate::phenomena::SharedAir::new(section)?),
        None => None,
    };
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
            "finish" => {
                let f = sphere.finish.as_ref().ok_or_else(|| {
                    CliError("material finish needs finish = { id = ... }".into())
                })?;
                let (c, r) = (v3(sphere.center), sphere.radius_m);
                let half = Vec3::new(r, r, r);
                crate::phenomena::finish(f, &params, (c - half, c + half), &mut materials)?
            }
            other => return Err(CliError(format!("unknown sphere material: {other}"))),
        };
        if let Some(air) = &mut air {
            let r = sphere.radius_m;
            let size = (4.0 * std::f64::consts::PI * r * r, 2.0 * r);
            air.body(
                Obstacle::Ball(sphere.center, r),
                sphere.finish.as_ref(),
                size,
                &params,
            )?;
        }
        let material = match &sphere.interior {
            None => material,
            Some(interior) => {
                materials.push(format!(
                    "sphere interior: homogeneous medium (sigma_a, sigma_s in m^-1, g = {}), test input",
                    interior.g
                ));
                material.with_interior(medium_of(interior)?)
            }
        };
        scene.push(Primitive::new(
            Shape::Sphere(Sphere::new(
                Vec3::new(sphere.center[0], sphere.center[1], sphere.center[2]),
                sphere.radius_m,
            )),
            material,
        ));
    }
    // Room and desk (T-0063): closed boxes, Lambertian parallelograms, and windows (portals).
    // Each provisional albedo is recorded as a non-physical input in the metadata.
    for b in &file.boxes {
        let solid = box_solid(b.min, b.max)?;
        if let Some(air) = &mut air {
            let [x, y, z]: [f64; 3] = std::array::from_fn(|k| b.max[k] - b.min[k]);
            let size = (2.0 * (x * y + y * z + z * x), x.max(y).max(z));
            let body = Obstacle::Box(b.min, b.max);
            air.body(body, b.finish.as_ref(), size, &params)?;
        }
        if let Some(f) = &b.finish {
            let m = crate::phenomena::finish(f, &params, (v3(b.min), v3(b.max)), &mut materials)?;
            scene.push(Primitive::new(Mesh::new(solid.mesh()), m));
            continue;
        }
        check_unit_interval("box albedo", b.albedo)?;
        materials.push(format!(
            "box: lambert, albedo {} (provisional, not measured)",
            b.albedo
        ));
        scene.push(Primitive::new(
            Mesh::new(solid.mesh()),
            Material::lambertian(flat_spectrum(b.albedo)?),
        ));
    }
    for q in &file.quads {
        if let Some(air) = &mut air {
            let (u, w) = (v3(q.edge_u), v3(q.edge_v));
            let size = (2.0 * u.cross(w).norm(), u.norm().max(w.norm()));
            let sheet = Obstacle::Sheet(q.origin, [q.edge_u, q.edge_v]);
            air.body(sheet, q.finish.as_ref(), size, &params)?;
        }
        if let Some(f) = &q.finish {
            let mesh = quad_mesh(q.origin, q.edge_u, q.edge_v)?;
            let (lo, hi) =
                mesh.vertices
                    .iter()
                    .fold((v3(q.origin), v3(q.origin)), |(lo, hi), p| {
                        (
                            Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z)),
                            Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z)),
                        )
                    });
            let m = crate::phenomena::finish(f, &params, (lo, hi), &mut materials)?;
            scene.push(Primitive::new(Mesh::new(mesh), m));
            continue;
        }
        check_unit_interval("quad albedo", q.albedo)?;
        materials.push(format!(
            "quad: lambert, albedo {} (provisional, not measured)",
            q.albedo
        ));
        scene.push(Primitive::new(
            Mesh::new(quad_mesh(q.origin, q.edge_u, q.edge_v)?),
            Material::lambertian(flat_spectrum(q.albedo)?),
        ));
    }
    for w in &file.windows {
        scene.add_portal(Portal::new(v3(w.origin), v3(w.edge_u), v3(w.edge_v)));
    }
    if !file.windows.is_empty() {
        materials.push("windows: openings with no glass (the sky is seen through them)".into());
    }

    for p in &file.phenomena {
        crate::phenomena::add(p, &params, air.as_mut(), &mut scene, &mut materials)?;
    }

    for s in &file.screens {
        crate::screen::add(s, &params, base_dir, &mut scene, &mut materials)?;
    }

    // Cups with water and ice (T-0063). The cup frame is mapped to the scene in `objects`.
    let mut cup_points: Vec<Vec3<f64>> = Vec::new();
    for c in &file.cups {
        if let Some(air) = &mut air {
            air.cup(c);
        }
        let frame = CupFrame::new(c.base);
        let spec = cup_spec(c);
        let glass = Glass::load(&base_dir.join(&c.glass_file)).map_err(err)?;
        materials.push(format!(
            "cup: wall glass {} (N-BK7 from the repository; no sourced data for soda-lime glass), \
             outer radius {} m, inner {} m, height {} m, base {} m, rim {} m (test dimensions)",
            c.glass_file,
            c.outer_radius_m,
            c.inner_radius_m,
            c.height_m,
            c.bottom_thickness_m,
            c.rim_radius_m
        ));
        if c.base_round_m > 0.0 {
            materials.push(format!(
                "cup: outer bottom edge rounded with radius {} m (test value, no source)",
                c.base_round_m
            ));
        }
        let (optics, fill, ices) = match &c.water {
            None => {
                if !c.ice.is_empty() {
                    return Err(CliError("ice needs water in its cup".into()));
                }
                (
                    CupOptics {
                        glass,
                        water: None,
                        water_medium: None,
                        ice: None,
                        ice_medium: None,
                    },
                    None,
                    Vec::new(),
                )
            }
            Some(w) => {
                let water_optics = WaterOptics::load().map_err(err)?;
                let temperature = Temperature::new(w.temperature_c + 273.15);
                let water_glass = water_optics
                    .glass_at(temperature, Density::new(w.density_kg_m3))
                    .map_err(err)?;
                let lambdas = wavelengths();
                let water_medium = MediumSpec::new(
                    water_optics.absorption_spectrum(&lambdas).map_err(err)?,
                    flat_spectrum(0.0)?,
                    0.0,
                )
                .map_err(err)?;
                materials.push(format!(
                    "water: IAPWS R9-97 index at {} °C, density {} kg m^-3 (provisional, \
                     density not checked against the original), absorption Segelstein 1981",
                    w.temperature_c, w.density_kg_m3
                ));
                let (ice_glass, ice_medium) = if c.ice.is_empty() {
                    (None, None)
                } else {
                    let ice_optics = IceOptics::load().map_err(err)?;
                    let ice_medium = MediumSpec::new(
                        ice_optics.absorption_spectrum(&lambdas).map_err(err)?,
                        flat_spectrum(0.0)?,
                        0.0,
                    )
                    .map_err(err)?;
                    materials.push(
                        "ice: Warren & Brandt 2008 index and absorption; cube shapes and \
                         densities are test values (ice 917 kg m^-3 provisional)"
                            .into(),
                    );
                    (Some(ice_optics.glass().map_err(err)?), Some(ice_medium))
                };
                let ices = world_ice(&frame, &c.ice, w.fill_m, w.density_kg_m3, c.inner_radius_m)?;
                (
                    CupOptics {
                        glass,
                        water: Some(water_glass),
                        water_medium: Some(water_medium),
                        ice: ice_glass,
                        ice_medium,
                    },
                    Some(w.fill_m),
                    ices,
                )
            }
        };
        add_cup_rounded(
            &mut scene,
            &frame,
            &spec,
            c.base_round_m,
            fill,
            &optics,
            &ices,
        )
        .map_err(err)?;
        cup_points.extend(bounding_points(&frame, c.outer_radius_m, c.height_m, &ices));
    }

    // Sun and sky. The sky's level is a ratio of the direct solar horizontal irradiance, so it
    // needs the Sun.
    // The disk's direction is the apparent one when the physical sky is present (T-0089); the sky
    // and the disk must share it.
    let disk_direction = match (&place_info, &file.atmosphere, &sun_geometry) {
        (Some(_), Some(section), Some(geometry)) => {
            let model = atmos::atmosphere_model(&params)?;
            atmos::sun_disk_direction(&model, geometry, section.refraction)?
        }
        _ => sun_direction,
    };
    let sun_model_disk = SunDisk::new(sun_model, constants, disk_direction, sun_half_angle);
    // Physical sky (T-0078): the environment map and the disk's transmittance.
    let physical = match (&place_info, &file.atmosphere) {
        (Some((place, earth)), Some(section)) => Some(atmos::physical_sky(
            &params,
            place,
            earth,
            section,
            &sun_model_disk,
            section.refraction,
        )?),
        _ => None,
    };
    let sun_disk = file.sun.enabled.then(|| match &physical {
        Some(p) => sun_model_disk
            .clone()
            .with_transmittance(p.sun_transmittance.clone()),
        None => sun_model_disk.clone(),
    });
    if let Some(p) = &physical {
        scene.set_environment_map(p.map.clone());
        let s = &p.record.summary;
        materials.push(format!(
            "sky: physical, {} (US1976 with ozone; Ciddor refractive index; Bodhaine King factor), \
             Rayleigh scattering with polarization, ground albedo {}; sky table {} runs of {} paths, \
             median relative standard error {:.2e}; direct horizontal {:.1} lx, scattered {:.1} lx",
            p.record.model,
            p.record.grid.ground_albedo,
            p.record.runs,
            p.record.grid.paths,
            p.record.median_relative_std_error,
            s.direct_horizontal_lx,
            s.scattered_horizontal_lx
        ));
    }
    let sky = match &file.sky {
        None => None,
        Some(s) => {
            let (spectrum, scale) = sky::sky_spectrum(
                &constants,
                &sun_model_disk,
                Vec3::new(0.0, 1.0, 0.0),
                s.temperature_k,
                s.horizontal_ratio,
            )?;
            scene.set_environment(spectrum);
            materials.push(format!(
                "sky: blackbody {} K times lambda^-4 shape, scaled to {} of the direct solar horizontal \
                 irradiance (provisional stand-in for the P2 atmosphere; scale {scale:e})",
                s.temperature_k, s.horizontal_ratio
            ));
            Some(SkyRecord {
                temperature_k: s.temperature_k,
                horizontal_ratio: s.horizontal_ratio,
                scale,
            })
        }
    };
    if let Some(sun) = sun_disk.clone() {
        scene.set_sun(sun);
    }
    if let Some(km) = file.atmosphere.as_ref().and_then(|a| a.visibility_km) {
        let haze = Haze::new(&scene, km * 1e3, albedo)
            .ok_or_else(|| CliError("atmosphere.visibility_km must be positive".into()))?;
        scene.set_haze(haze);
        materials.push(format!("air: visibility {km} km (PH-09-023)"));
    }
    if uses_catalogue {
        scene.use_extended();
    }
    if let Some(air) = air {
        let day = daylight(
            &params,
            &sun_model_disk,
            file.sun.enabled,
            physical.as_ref().map(|p| &p.record.summary),
            file.sky.as_ref().map(|s| s.horizontal_ratio),
        )?;
        let ground = file.ground.enabled.then_some(albedo);
        air.blow(&params, ground, &day, &mut scene, &mut materials)?;
    }

    // Caustic estimator (ADR-0004). The emission disk of the light tracer covers the bounding
    // sphere of every finite object that the Sun can reach through a specular chain: the spheres,
    // the cups (their box) and the ice (its vertices). The ground is infinite and needs no bound.
    let caustic_on = match r.caustics.as_deref() {
        None => false,
        Some("light_tracer") => true,
        Some(other) => {
            return Err(CliError(format!(
                "unknown caustics estimator: {other} (only light_tracer)"
            )));
        }
    };
    if caustic_on && lens_optics.is_some() {
        return Err(CliError(
            "caustics = \"light_tracer\" needs the thin lens: a multi-surface lens cannot connect a \
             point to the image directly (T-0050)"
                .into(),
        ));
    }
    if caustic_on && !(scene.volumes().is_empty() && scene.benders().is_empty()) {
        return Err(CliError(
            "caustics = \"light_tracer\" follows straight rays through clear air: it cannot be \
             combined with smoke, clouds, flames or curved rays"
                .into(),
        ));
    }
    if caustic_on && polarizer.is_some() {
        // The light tracer is scalar and unpolarized (ADR-0004, ADR-0005): it cannot add to the
        // Stokes vector of the polarized path tracer.
        return Err(CliError(
            "caustics = \"light_tracer\" is scalar and unpolarized: it cannot be combined with \
             polarizer_deg"
                .into(),
        ));
    }
    if caustic_on && sun_disk.is_none() {
        return Err(CliError(
            "caustics = \"light_tracer\" needs the sun section (its paths start on the solar disk)"
                .into(),
        ));
    }
    if file.preview.white_balance.is_some() && file.sensor.cfa.is_some() {
        return Err(CliError(
            "preview.white_balance is not applied to the CFA preview (sensor-space RGB); \
             remove one of them"
                .into(),
        ));
    }
    if r.camera_branch > 3 {
        return Err(CliError("render.camera_branch must be 0..=3".into()));
    }
    if r.camera_branch > 0 && polarizer.is_some() {
        // The polarized tracer follows its own walk: it has no branching (T-0107).
        return Err(CliError(
            "render.camera_branch is not implemented for the polarized tracer; remove \
             polarizer_deg or set camera_branch = 0"
                .into(),
        ));
    }
    let path = PathConfig {
        light_split: caustic_on,
        hero_stratified: r.hero_stratified,
        camera_branch: r.camera_branch,
        ..PathConfig::default()
    };
    let map_light = match &r.caustic_map {
        None => None,
        // A sky-only scene (the sun disabled) has no class to map: the map is off there, so the
        // D1 scene still builds for the sky tests.
        Some(_) if sun_disk.is_none() => None,
        Some(section) => {
            if !(section.cell_mm.is_finite() && section.cell_mm > 0.0) {
                return Err(CliError("caustic_map.cell_mm must be positive".into()));
            }
            if polarizer.is_some() || lens_optics.is_some() {
                return Err(CliError(
                    "caustic_map needs the thin lens without a polarizer (the lens model and the \
                     polarized tracer are not connected to the map)"
                        .into(),
                ));
            }
            let spheres: Vec<([f64; 3], f64)> = file
                .spheres
                .iter()
                .map(|s| (s.center, s.radius_m))
                .collect();
            let (center, radius) =
                bounding_sphere_with_points(&spheres, &cup_points).ok_or_else(|| {
                    CliError("caustic_map needs at least one sphere, cup or ice".into())
                })?;
            Some((
                LightConfig {
                    center,
                    radius,
                    max_depth: path.max_depth,
                },
                section.cell_mm * 1e-3,
            ))
        }
    };
    let caustic_light = if caustic_on {
        // Shiny and clear bodies of the catalogue send light on as well.
        if uses_catalogue {
            for p in scene.primitives() {
                if let echo_light::integrator::PrimitiveShape::Mesh(m) = &p.shape
                    && p.material.surface.is_specular()
                {
                    cup_points.extend(m.mesh().vertices.iter().copied());
                }
            }
        }
        let spheres: Vec<([f64; 3], f64)> = file
            .spheres
            .iter()
            .map(|s| (s.center, s.radius_m))
            .collect();
        let (center, radius) =
            bounding_sphere_with_points(&spheres, &cup_points).ok_or_else(|| {
                CliError("caustics = \"light_tracer\" needs at least one sphere, cup or ice".into())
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
    check_unit_interval("sensor smear", s.smear)?;
    let manual = match (file.exposure.rule.as_str(), file.exposure.time_s) {
        ("sunny16" | "auto", None) => None,
        ("manual", Some(t)) if t.is_finite() && t > 0.0 => Some(t),
        ("sunny16" | "auto", Some(_)) => {
            return Err(CliError("exposure.time_s needs rule = \"manual\"".into()));
        }
        ("manual", _) => {
            return Err(CliError(
                "exposure rule manual needs a positive time_s".into(),
            ));
        }
        (other, _) => {
            return Err(CliError(format!(
                "unknown exposure rule: {other} (sunny16, manual or auto)"
            )));
        }
    };
    if !file.exposure.iso.is_finite() || file.exposure.iso <= 0.0 {
        return Err(CliError("iso must be positive".into()));
    }
    // The exposure rule uses the working f-number: the thin lens's `N`, or the effective
    // `f_eff / D_en` of a sequential lens (T-0050).
    let working_n = match &lens_optics {
        Some(o) => o.f_number,
        None => file.camera.f_number.unwrap_or(f64::NAN),
    };
    let sunny16_s = (working_n / 16.0).powi(2) / file.exposure.iso;
    let exposure_s = manual.unwrap_or(sunny16_s);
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
    let cfa = match s.cfa.as_deref() {
        None => None,
        Some(name) => {
            let pattern = match name {
                "rggb" => BayerPattern::Rggb,
                "grbg" => BayerPattern::Grbg,
                "gbrg" => BayerPattern::Gbrg,
                "bggr" => BayerPattern::Bggr,
                other => {
                    return Err(CliError(format!(
                        "unknown cfa pattern: {other} (rggb, grbg, gbrg or bggr)"
                    )));
                }
            };
            let q = s.cfa_qe.as_ref().ok_or_else(|| {
                CliError("sensor.cfa needs sensor.cfa_qe (test values per channel)".into())
            })?;
            for (what, v) in [("cfa_qe.r", q.r), ("cfa_qe.g", q.g), ("cfa_qe.b", q.b)] {
                check_unit_interval(what, v)?;
                if v == 0.0 {
                    // The CFA preview divides by the channel QE.
                    return Err(CliError(format!("{what} must be positive")));
                }
            }
            materials.push(format!(
                "sensor: CFA {name}, flat test QE r/g/b = {}/{}/{}",
                q.r, q.g, q.b
            ));
            Some(CfaSetup {
                pattern,
                qe: ChannelQe::new(
                    flat_spectrum(q.r)?,
                    flat_spectrum(q.g)?,
                    flat_spectrum(q.b)?,
                ),
                qe_values: [q.r, q.g, q.b],
            })
        }
    };
    let spectral = if file.output.spectral_exr {
        Some(spectral_bins(file.output.bin_width_nm)?)
    } else {
        None
    };

    // The caustic map is built from as many light paths as the path tracer has samples (as the
    // light tracer does). The result does not depend on the thread count (T-0101).
    let caustic_map = match map_light {
        None => None,
        Some((light, cell_m)) => {
            let paths =
                u32::try_from(u64::from(r.spp) * (r.width * r.height) as u64).map_err(|_| {
                    CliError("spp × width × height must fit in u32 for the caustic map".into())
                })?;
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            let config = CausticMapConfig {
                cell_m,
                bin_nm: 10.0,
            };
            Some(build_caustic_map(
                &scene, &light, &config, paths, r.seed, threads,
            ))
        }
    };

    let mut setup = RenderSetup {
        title: file.meta.title.clone(),
        scene,
        caustic_map,
        camera,
        eye,
        axes,
        width: r.width,
        height: r.height,
        spp: r.spp,
        rows: None,
        seed: r.seed,
        path,
        qe,
        sensor,
        overflow: (s.blooming, s.smear),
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
        lens: lens_optics,
        cfa,
        spectral,
        polarizer,
        sky,
        atmos: physical.map(|p| p.record),
        exposure_rule: file.exposure.rule.clone(),
        sunny16: Time::new(sunny16_s),
    };
    if file.exposure.rule == "auto" {
        crate::render::meter(&mut setup)?;
    }
    Ok(setup)
}

/// Wavelengths of the scene's spectra (nm → m), the grid of [`crate::sky`].
fn wavelengths() -> Vec<Length> {
    sky::wavelengths_nm()
        .into_iter()
        .map(|nm| Length::new(nm * 1e-9))
        .collect()
}

/// Box `min ≤ x ≤ max` as a closed convex solid (six facets).
/// Light of the Sun and the sky on level ground over all wavelengths. The share of the light outside
/// 360–830 nm is that of sunlight above the atmosphere.
fn daylight(
    params: &ParamSet,
    sun: &SunDisk,
    shines: bool,
    physical: Option<&atmos::SkySummary>,
    sky_ratio: Option<f64>,
) -> Result<crate::phenomena::Daylight, CliError> {
    let si = |id: &str| params.si_value(id).map_err(err);
    let kelvin = si("astro.sun.effective_temperature")?;
    // Irradiance of a disk with the mean radiance σ T⁴/π.
    let normal = si("const.sigma_SB")? * kelvin.powi(4) * sun.half_angle().sin().powi(2);
    let (direct, sky) = match physical {
        Some(s) => {
            let nm = sky::wavelengths_nm();
            let band: f64 = atmos::solar_normal_irradiance(sun, &nm).iter().sum::<f64>()
                * (nm[1] - nm[0])
                * 1e-9;
            let whole = normal / band;
            (
                s.direct_horizontal_w_m2 * whole,
                s.scattered_horizontal_w_m2 * whole,
            )
        }
        None => {
            let direct = normal * sun.direction().y.max(0.0);
            (direct, sky_ratio.unwrap_or(0.0) * direct)
        }
    };
    Ok(crate::phenomena::Daylight {
        direction: sun.direction(),
        direct: if shines { direct } else { 0.0 },
        sky,
    })
}

fn box_solid(min: [f64; 3], max: [f64; 3]) -> Result<ConvexSolid, CliError> {
    if (0..3).any(|k| max[k].partial_cmp(&min[k]) != Some(std::cmp::Ordering::Greater)) {
        return Err(CliError("box max must exceed min on every axis".into()));
    }
    let mut hs = Vec::new();
    for k in 0..3 {
        let mut n = [0.0; 3];
        n[k] = 1.0;
        hs.push(HalfSpace::new(v3(n), max[k]));
        n[k] = -1.0;
        hs.push(HalfSpace::new(v3(n), -min[k]));
    }
    ConvexSolid::from_half_spaces(&hs).map_err(err)
}

/// Parallelogram `origin + a edge_u + b edge_v` as two triangles.
fn quad_mesh(
    origin: [f64; 3],
    edge_u: [f64; 3],
    edge_v: [f64; 3],
) -> Result<TriangleMesh, CliError> {
    let (o, u, w) = (v3(origin), v3(edge_u), v3(edge_v));
    if u.cross(w).norm_sq() == 0.0 {
        return Err(CliError("quad edges must not be parallel".into()));
    }
    let vertices = vec![o, o + u, o + u + w, o + w];
    TriangleMesh::new(vertices, vec![[0, 1, 2], [0, 2, 3]])
        .map_err(|e| CliError(format!("quad mesh: {e:?}")))
}

/// Homogeneous medium of an interior section (coefficients in m⁻¹ at wavelengths in nm).
fn medium_of(i: &InteriorSection) -> Result<MediumSpec, CliError> {
    let spectrum = |points: &[[f64; 2]], what: &str| -> Result<Spectrum, CliError> {
        if points.is_empty() {
            return Err(CliError(format!(
                "interior {what} needs at least one point"
            )));
        }
        let pts: Vec<(Length, f64)> = points
            .iter()
            .map(|p| (Length::new(p[0] * 1e-9), p[1]))
            .collect();
        Spectrum::new(&pts).map_err(err)
    };
    MediumSpec::new(
        spectrum(&i.sigma_a, "sigma_a")?,
        spectrum(&i.sigma_s, "sigma_s")?,
        i.g,
    )
    .map_err(err)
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
    if c.lens_file.is_some() {
        return Err(CliError("lens_file needs camera model = \"lens\"".into()));
    }
    let (Some(focal_length_m), Some(f_number)) = (c.focal_length_m, c.f_number) else {
        return Err(CliError(
            "camera model thin_lens needs focal_length_m and f_number".into(),
        ));
    };
    ThinLensCamera::new(
        Length::new(focal_length_m),
        f_number,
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
/// Lens centre and camera-frame axes of a camera.
pub(crate) fn camera_axes(c: &CameraSection) -> (Vec3<f64>, [Vec3<f64>; 3]) {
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

/// Reads the prescription named by `lens_file` (relative to the scene directory). Glass names
/// resolve to the `glass/` directory beside the `lenses/` directory that holds the file.
fn load_prescription(c: &CameraSection, base_dir: &Path) -> Result<Lens, CliError> {
    let rel = c
        .lens_file
        .as_deref()
        .ok_or_else(|| CliError("camera model lens needs lens_file".into()))?;
    if c.focal_length_m.is_some() || c.f_number.is_some() {
        return Err(CliError(
            "camera model lens takes its focal length and f-number from the prescription; \
             remove focal_length_m and f_number"
                .into(),
        ));
    }
    let path = base_dir.join(rel);
    let glass_dir = path
        .parent()
        .and_then(Path::parent)
        .map(|p| p.join("glass"))
        .ok_or_else(|| CliError(format!("lens file has no lenses/ directory: {rel}")))?;
    Lens::load(&path, &glass_dir).map_err(err)
}

/// Focuses `lens` on the object distance of `c` at [`LAMBDA_REF_M`] and derives the paraxial
/// focal length, the entrance pupil and the working f-number. `thin_axes` are the thin-lens
/// camera axes of the same scene; the lens frame reuses them with `z` reversed.
///
/// Terms: PH-08-047, PH-08-049
pub fn build_lens_optics(
    lens: Lens,
    c: &CameraSection,
    thin_axes: &[Vec3<f64>; 3],
) -> Result<LensOptics, CliError> {
    let lambda = Length::new(LAMBDA_REF_M);
    let stop = lens.aperture_stop();
    if stop != 0 {
        return Err(CliError(format!(
            "lens camera: the aperture stop must be the first surface (got surface {stop}); \
             the entrance pupil of other stops is not computed yet (T-0050)"
        )));
    }
    let lens_name = lens.name().to_string();
    let entrance_pupil_diameter_m = 2.0 * lens.surfaces()[0].semi_aperture.value();
    let focal_length_m = lens
        .paraxial(lambda)
        .map_err(err)?
        .effective_focal_length
        .value();
    if !(focal_length_m.is_finite() && focal_length_m > 0.0) {
        return Err(CliError(format!(
            "lens {lens_name} is not converging at the reference wavelength (f = {focal_length_m} m)"
        )));
    }
    if !(c.focus_distance_m.is_finite() && c.focus_distance_m > focal_length_m) {
        return Err(CliError(
            "focus_distance_m must exceed the focal length of the lens".into(),
        ));
    }
    let camera = LensCamera::focused(
        lens,
        lambda,
        Length::new(c.focus_distance_m),
        Length::new(c.sensor_width_m),
        Length::new(c.sensor_height_m),
    )
    .map_err(err)?;
    let [ex, ey, ez] = *thin_axes;
    Ok(LensOptics {
        camera,
        lens_name,
        focal_length_m,
        entrance_pupil_diameter_m,
        f_number: focal_length_m / entrance_pupil_diameter_m,
        axes: [ex, ey, ez * -1.0],
    })
}
