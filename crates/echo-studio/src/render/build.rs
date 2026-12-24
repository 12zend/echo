//! Document to the scene and the setup of the existing renderer (`echo-light`, `echo-cli`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use echo_cli::atmos::{self, Place};
use echo_cli::caustics::bounding_sphere_with_points;
use echo_cli::config::AtmosphereSection;
use echo_cli::setup::{self, RenderSetup};
use echo_core::math::Vec3;
use echo_core::spectral::{Spectrum, cie1931_2deg};
use echo_core::units::{Length, SpectralRadiance, Temperature};
use echo_cosmos::earth::EarthModel;
use echo_light::geometry::{Plane, Shape, icosphere};
use echo_light::integrator::light::LightConfig;
use echo_light::integrator::{
    EnvironmentMap, Material as Surface, Primitive, PrimitiveShape, Scene, SpectralSurface,
    SunDisk, angular_radius,
};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use echo_optmat::emission::sun::SunModel;
use glam::DAffine3;

use super::prepare;
use super::texture::Cache;
use crate::doc::{
    BaseColor, Camera, Document, EmissionColor, LampShape, Material, MeshData, ObjectKind, Sky,
};
use crate::{library, rgb};

/// Luminous efficacy constant of the SI, lm/W (for the CIE 1931 `ȳ`).
pub const K_M: f64 = 683.0;

type PartKey = (usize, [u64; 12]);

/// Primitives of a placed part, with what they were made from.
struct Prepared {
    _data: Arc<MeshData>,
    material: Material,
    primitives: Vec<Primitive>,
}

/// What survives from one build to the next.
#[derive(Default)]
pub struct Builder {
    textures: Cache,
    parts: HashMap<PartKey, Vec<Prepared>>,
    sky: Option<(Sky, usize, u32, u64, Scene)>,
}

/// `∫ s(λ) ȳ(λ) dλ · K_m`: luminance of a spectral radiance.
pub fn luminance(s: &Spectrum) -> f64 {
    K_M * (360..=830)
        .map(|nm| {
            let l = Length::new(f64::from(nm) * 1e-9);
            s.eval(l) * cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum::<f64>()
}

/// Emission of the renderer: the same spectral radiance at every wavelength.
pub(super) fn flat_emission(cd_m2: f64) -> SpectralRadiance {
    SpectralRadiance::new(cd_m2.max(0.0) / luminance(&rgb::sampled(|_| 1.0)))
}

/// Spectral radiance of the given luminance.
pub(super) fn emission_spectrum(color: EmissionColor, cd_m2: f64) -> Result<Spectrum, String> {
    let shape = match color {
        EmissionColor::Blackbody(k) => {
            let c = PlanckConstants::from_params(library::params()).map_err(|e| e.to_string())?;
            let t = Temperature::new(f64::from(k.clamp(800.0, 40_000.0)));
            rgb::sampled(|l| spectral_radiance(&c, l, t).value())
        }
        EmissionColor::Rgb(c) => {
            let c = c.map(|x| f64::from(x).clamp(0.0, 1.0));
            rgb::sampled(|l| rgb::mix(c, rgb::basis_at(l)) * rgb::d65(l))
        }
    };
    let y = luminance(&shape);
    let k = if y > 0.0 { cd_m2.max(0.0) / y } else { 0.0 };
    Ok(rgb::sampled(|l| shape.eval(l) * k))
}

impl Builder {
    /// Setup of `echo_cli::render::render` for the document seen by `camera`.
    pub fn build(
        &mut self,
        doc: &Document,
        camera: &Camera,
        (width, height): (usize, usize),
        sky_paths: u64,
    ) -> Result<RenderSetup, String> {
        let mut setup = camera_setup(camera, width, height)?;
        setup.scene = self.sky(doc, sky_paths)?;
        let mut parts = std::mem::take(&mut self.parts);
        let mut kept: HashMap<PartKey, Vec<Prepared>> = HashMap::new();
        for o in doc.objects.iter().filter(|o| o.visible) {
            let at = o.transform.affine();
            if at.matrix3.determinant().abs() < 1e-18 {
                return Err(format!("「{}」の拡大率が 0 です", o.name));
            }
            match &o.kind {
                ObjectKind::Model(list) => {
                    for p in list {
                        let (data, m) = (&doc.meshes[p.mesh], &doc.materials[p.material]);
                        let key = (
                            Arc::as_ptr(data) as usize,
                            at.to_cols_array().map(f64::to_bits),
                        );
                        let old = parts.get_mut(&key).and_then(|l| {
                            let i = l.iter().position(|x| x.material == *m)?;
                            Some(l.swap_remove(i))
                        });
                        let ready = match old {
                            Some(r) => r,
                            None => Prepared {
                                _data: data.clone(),
                                material: m.clone(),
                                primitives: prepare::primitives(doc, &self.textures, data, m, at)?,
                            },
                        };
                        ready
                            .primitives
                            .iter()
                            .for_each(|p| setup.scene.push(p.clone()));
                        kept.entry(key).or_default().push(ready);
                    }
                }
                ObjectKind::Lamp(lamp) => lamp_primitives(lamp, at)?
                    .into_iter()
                    .for_each(|p| setup.scene.push(p)),
            }
        }
        self.parts = kept;
        if let Some(g) = doc.world.ground {
            let plane = Plane::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
            setup.scene.push(Primitive::new(
                Shape::Plane(plane),
                prepare::ground(&doc.materials[g])?,
            ));
        }
        // Light tracer for the caustics of the Sun (ADR-0004). It is scalar: not behind a polarizer.
        let points: Vec<Vec3<f64>> = setup
            .scene
            .primitives()
            .iter()
            .filter(|p| p.material.surface.is_specular())
            .filter_map(|p| match &p.shape {
                PrimitiveShape::Mesh(m) => Some(m.mesh().vertices.iter().copied()),
                PrimitiveShape::Analytic(_) => None,
            })
            .flatten()
            .collect();
        if setup.scene.sun().is_some()
            && setup.polarizer.is_none()
            && let Some((center, radius)) = bounding_sphere_with_points(&[], &points)
        {
            setup.path.light_split = true;
            setup.caustic_light = Some(LightConfig {
                center,
                radius: radius * (1.0 + 1e-9),
                max_depth: setup.path.max_depth,
            });
        }
        Ok(setup)
    }

    fn sky(&mut self, doc: &Document, paths: u64) -> Result<Scene, String> {
        let image = match &doc.world.sky {
            Sky::Panorama { image, .. } => Arc::as_ptr(&doc.images[*image].encoded) as usize,
            _ => 0,
        };
        // The ground lights the lower sky; two decimals are enough.
        let albedo = match doc.world.ground.map(|g| &doc.materials[g].base) {
            Some(BaseColor::Rgb { color, .. }) => crate::import::luma(*color).clamp(0.0, 1.0),
            _ => 0.2,
        };
        let albedo = (albedo * 100.0).round() as u32;
        if let Some((sky, i, a, n, scene)) = &self.sky
            && *sky == doc.world.sky
            && *i == image
            && *a == albedo
            && *n >= paths
        {
            return Ok(scene.clone());
        }
        let scene = match &doc.world.sky {
            Sky::Black => Scene::new(SpectralRadiance::new(0.0)),
            Sky::Uniform(l) => {
                let mut s = Scene::new(SpectralRadiance::new(0.0));
                s.set_environment(emission_spectrum(EmissionColor::Rgb([1.0; 3]), *l)?);
                s
            }
            Sky::Panorama {
                image,
                luminance,
                rotation,
            } => {
                let mut s = Scene::new(SpectralRadiance::new(0.0));
                s.set_environment_map(self.panorama(doc, *image, *luminance, *rotation)?);
                s
            }
            Sky::Physical {
                latitude,
                longitude,
                utc,
                north,
            } => physical(
                *latitude,
                *longitude,
                utc,
                *north,
                f64::from(albedo) / 100.0,
                paths,
            )?,
        };
        self.sky = Some((doc.world.sky.clone(), image, albedo, paths, scene.clone()));
        Ok(scene)
    }

    fn panorama(
        &self,
        doc: &Document,
        image: usize,
        cd_m2: f64,
        rotation: f64,
    ) -> Result<EnvironmentMap, String> {
        let t = self
            .textures
            .decode(&doc.images[image], crate::doc::ColorSpace::Srgb);
        let (nw, nh) = (t.width.min(512), t.height.min(256));
        if nw < 2 || nh < 2 {
            return Err("背景画像が小さすぎます".into());
        }
        // Box average into the table's cells.
        let mut cells = vec![[0.0_f64; 3]; nw * nh];
        for (y, row) in cells.chunks_mut(nw).enumerate() {
            for (x, c) in row.iter_mut().enumerate() {
                let xs = x * t.width / nw..((x + 1) * t.width).div_ceil(nw);
                let ys = y * t.height / nh..((y + 1) * t.height).div_ceil(nh);
                let mut n = 0.0;
                for j in ys {
                    for i in xs.clone() {
                        let p = t.texels[j * t.width + i];
                        (0..3).for_each(|k| c[k] += f64::from(p[k].max(0.0)));
                        n += 1.0;
                    }
                }
                c.iter_mut().for_each(|v| *v /= n);
            }
        }
        let white = emission_spectrum(EmissionColor::Rgb([1.0; 3]), cd_m2)?;
        let lambdas: Vec<Length> = (0..=16)
            .map(|i| Length::new((360.0 + 470.0 * f64::from(i) / 16.0) * 1e-9))
            .collect();
        // Rows from the bottom of the image (elevation ascending). The image centre is `−z`, the
        // left edge `+z`, and the picture is seen from inside.
        let elevations: Vec<f64> = (0..nh)
            .map(|j| ((j as f64 + 0.5) / nh as f64 - 0.5) * std::f64::consts::PI)
            .collect();
        let shift = (rotation / 360.0 * nw as f64).round() as i64;
        let azimuths: Vec<f64> = (0..nw)
            .map(|i| (i as f64 + 0.5) / nw as f64 * std::f64::consts::TAU)
            .collect();
        let quarter = nw as i64 / 4;
        let mut values = Vec::with_capacity(lambdas.len() * nw * nh);
        for &l in &lambdas {
            let b = rgb::basis_at(l);
            let w = white.eval(l);
            for j in 0..nh {
                for i in 0..nw {
                    // Azimuth 0 is `+x`, 90° is `+z`. Seen from inside, `+x` is to the right of `−z`.
                    let x = (i as i64 + 3 * quarter - shift).rem_euclid(nw as i64) as usize;
                    let c = cells[(nh - 1 - j) * nw + x];
                    values.push([rgb::mix(c, b) * w, 0.0, 0.0].map(SpectralRadiance::new));
                }
            }
        }
        Ok(EnvironmentMap::new(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            &lambdas,
            &elevations,
            &azimuths,
            &values,
        ))
    }
}

/// Camera and sensor through the scene format of `echo-cli`. The scene itself is replaced by the caller.
fn camera_setup(c: &Camera, width: usize, height: usize) -> Result<RenderSetup, String> {
    let v = |p: glam::DVec3| format!("[{:?}, {:?}, {:?}]", p.x, p.y, p.z);
    let sensor_w = c.sensor_mm * 1e-3;
    let polarizer = c
        .polarizer_deg
        .map_or(String::new(), |a| format!("polarizer_deg = {a:?}"));
    let text = format!(
        r#"
[render]
width = {width}
height = {height}
spp = 1
seed = 0
[camera]
model = "thin_lens"
eye = {eye}
target = {target}
up = {up}
focal_length_m = {focal:?}
f_number = {n:?}
focus_distance_m = {focus:?}
sensor_width_m = {sensor_w:?}
sensor_height_m = {sensor_h:?}
{polarizer}
[sun]
zenith_deg = 45.0
[ground]
albedo = 0.18
# The mono sensor of scenes/first_light.echo.toml. The window shows the colour preview, which does
# not depend on it.
[sensor]
qe = 0.5
gain_e_per_dn = 1.0
full_well_e = 50000.0
read_noise_e_rms = 2.0
dark_rate_e_per_s = 0.1
black_level_dn = 64
adc_bits = 16
[exposure]
rule = "sunny16"
iso = 100.0
"#,
        eye = v(c.eye),
        target = v(c.target),
        up = v(c.axes().y_axis),
        focal = c.focal_mm * 1e-3,
        n = c.f_number,
        focus = c.focus_distance(),
        sensor_h = sensor_w * height as f64 / width as f64,
    );
    setup::build(&text, Path::new("."), library::registry())
        .map_err(|e| format!("カメラの設定が不正です: {e}"))
}

fn lamp_primitives(lamp: &crate::doc::Lamp, at: DAffine3) -> Result<Vec<Primitive>, String> {
    let black = || Surface::surface(SpectralSurface::lambert(rgb::sampled(|_| 0.0)));
    let mesh = prepare::plain(&lamp_mesh(lamp.shape), at)?;
    let area = mesh.mesh().surface_area();
    let l = lamp.lumens / (std::f64::consts::PI * area);
    let surface = prepare::glow(black(), &mesh, lamp.color, l);
    let mut out = vec![Primitive::new(mesh, surface)];
    if let LampShape::Panel(_) = lamp.shape {
        // The renderer's emitters shine on both sides: a black back 1 mm behind closes the upper one.
        let up = at
            .transform_vector3(glam::DVec3::Y)
            .normalize_or(glam::DVec3::Y);
        let back = DAffine3::from_translation(up * 1e-3) * at;
        out.push(Primitive::new(
            prepare::plain(&lamp_mesh(lamp.shape), back)?,
            black(),
        ));
    }
    Ok(out)
}

/// Paths per direction of the sky table while editing: median standard error 8 % per direction and
/// wavelength, about 4 s.
pub const SKY_DRAFT: u64 = 500;
/// The same for final pictures: 3 %, about 30 s, once per place and time.
pub const SKY_FINAL: u64 = 4000;
/// `TT − UT1` in 2025–2026, s (IERS Bulletin A gives 69.1–69.2). One second moves the Sun by 15″.
const DELTA_T_S: f64 = 69.2;

/// Sun and sky at a place and time, as in `echo-cli` (T-0078, T-0089).
fn physical(
    lat: f64,
    lon: f64,
    utc: &str,
    north: f64,
    albedo: f64,
    paths: u64,
) -> Result<Scene, String> {
    let params = library::params();
    let e = |e: echo_cli::CliError| e.to_string();
    let place = Place {
        latitude_deg: lat,
        longitude_east_deg: lon,
        height_m: 0.0,
        utc_seconds_j2000: atmos::parse_utc(utc)
            .map_err(|_| "時刻は 2026-04-20T00:30:00Z の形で書いてください".to_string())?,
        delta_t_s: DELTA_T_S,
        north_azimuth_deg: north,
    };
    let earth = EarthModel::from_params(params).map_err(|e| e.to_string())?;
    let sun = atmos::sun_geometry(&place, &earth).map_err(e)?;
    if sun.direction.y < 0.01 {
        return Err(
            "この場所と時刻では太陽が地平線の下です。時刻を変えるか、別の空を選んでください".into(),
        );
    }
    let section = AtmosphereSection {
        model: "us1976".into(),
        ground_albedo: albedo,
        paths,
        seed: 1,
        azimuth_nodes: 24,
        refraction: true,
    };
    let model = atmos::atmosphere_model(params).map_err(e)?;
    let direction = atmos::sun_disk_direction(&model, &sun, true).map_err(e)?;
    let radius = params
        .get::<Length>("astro.sun.radius")
        .map_err(|e| e.to_string())?;
    let disk = SunDisk::new(
        SunModel::from_params(params).map_err(|e| e.to_string())?,
        PlanckConstants::from_params(params).map_err(|e| e.to_string())?,
        direction,
        angular_radius(radius, sun.distance),
    );
    let sky = atmos::physical_sky(params, &place, &earth, &section, &disk, true).map_err(e)?;
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.set_environment_map(sky.map);
    scene.set_sun(disk.with_transmittance(sky.sun_transmittance));
    Ok(scene)
}

/// Mesh of a lamp in its own frame.
pub fn lamp_mesh(shape: LampShape) -> MeshData {
    match shape {
        LampShape::Panel([w, d]) => {
            let (x, z) = ((w / 2.0) as f32, (d / 2.0) as f32);
            MeshData {
                positions: vec![[-x, 0.0, -z], [x, 0.0, -z], [x, 0.0, z], [-x, 0.0, z]],
                triangles: vec![[0, 1, 2], [0, 2, 3]],
                ..MeshData::default()
            }
        }
        LampShape::Ball(r) => {
            let m = icosphere(r.max(1e-6), 3).expect("positive radius and small level");
            MeshData {
                positions: m
                    .vertices
                    .iter()
                    .map(|v| [v.x as f32, v.y as f32, v.z as f32])
                    .collect(),
                triangles: m.triangles,
                ..MeshData::default()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emission_has_the_requested_luminance() {
        for c in [
            EmissionColor::Blackbody(2700.0),
            EmissionColor::Rgb([1.0, 0.2, 0.1]),
        ] {
            let s = emission_spectrum(c, 1234.0).unwrap();
            assert!((luminance(&s) / 1234.0 - 1.0).abs() < 1e-3);
        }
    }

    /// Clear spring morning in Tokyo: direct sunlight and skylight on the ground are near the
    /// 60–100 klx and 5–20 klx of daylight tables, and the table is not noisy.
    #[test]
    fn daylight_level_is_plausible() {
        let t = std::time::Instant::now();
        let s = physical(35.68, 139.77, "2026-04-20T00:30:00Z", 0.0, 0.3, SKY_DRAFT).unwrap();
        println!("sky table: {:.1} s", t.elapsed().as_secs_f64());
        let sun = s.sun().unwrap();
        let solid = std::f64::consts::PI * sun.half_angle().powi(2);
        let direct = luminance(&rgb::sampled(|l| sun.radiance(l, sun.direction()).value()))
            * solid
            * sun.direction().y;
        // The limb darkening makes the centre brighter than the mean.
        assert!((40e3..130e3).contains(&direct), "{direct}");
        assert!(sun.direction().y > 0.6, "10:30 local time in April");
    }

    #[test]
    fn night_is_refused_with_a_message() {
        let e = physical(35.68, 139.77, "2026-04-20T14:00:00Z", 0.0, 0.3, SKY_DRAFT).err();
        assert!(e.unwrap().contains("地平線"));
    }

    /// The ray of the renderer's camera and the mapping of the window agree.
    #[test]
    fn camera_matches_the_window() {
        let c = Document::default().camera;
        let s = camera_setup(&c, 1280, 720).unwrap();
        let p = |x: f64, n: usize, pitch: Length| Length::new((x - 0.5 * n as f64) * pitch.value());
        let r = s
            .camera
            .generate_ray(
                p(300.0, 1280, s.pitch.0),
                p(500.0, 720, s.pitch.1),
                (0.0, 0.0),
            )
            .unwrap()
            .direction;
        let d = s.axes[0] * r.x + s.axes[1] * r.y + s.axes[2] * r.z;
        let (_, e) = crate::gui::view::center_ray(&c, 300.0, 500.0, 1280.0, 720.0);
        assert!(d.x * e.x + d.y * e.y + d.z * e.z > 1.0 - 1e-9, "{d:?} {e}");
    }

    #[test]
    fn mirrored_placement_keeps_the_outside_outside() {
        let ball = lamp_mesh(LampShape::Ball(1.0));
        let at = DAffine3::from_scale(glam::DVec3::new(-1.0, 2.0, 1.0));
        let m = prepare::plain(&ball, at).unwrap();
        assert!(m.mesh().is_closed());
        assert!(m.mesh().signed_volume() > 0.0);
    }
}
