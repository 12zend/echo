//! Document to the scene and the setup of the existing renderer (`echo-light`, `echo-cli`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use echo_atmos::air::{Obstacle, Source};
use echo_cli::atmos::{self, Place};
use echo_cli::caustics::bounding_sphere_with_points;
use echo_cli::config::AtmosphereSection;
use echo_cli::setup::{self, RenderSetup};
use echo_core::math::Vec3;
use echo_core::spectral::{Spectrum, cie1931_2deg};
use echo_core::units::{Length, SpectralRadiance, Temperature};
use echo_cosmos::earth::EarthModel;
use echo_light::geometry::{Plane, Shape, icosphere};
use echo_light::integrator::extended::{Bender, Haze, Volume};
use echo_light::integrator::light::LightConfig;
use echo_light::integrator::{
    EnvironmentMap, Material as Surface, Primitive, PrimitiveShape, Scene, SpectralSurface,
    SunDisk, angular_radius,
};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use echo_optmat::emission::sun::SunModel;
use echo_params::ParamSet;
use echo_phenomena::air::{Daylight, Shared};
use echo_phenomena::{Parts, Placement, surfaces};
use glam::DAffine3;

use super::prepare;
use super::texture::Cache;
use crate::doc::{
    BaseColor, Camera, Changes, Document, EmissionColor, LampShape, Material, MeshData, ObjectKind,
    Sky,
};
use crate::own::{Gas, OwnSky};
use crate::phenomena::{self, Built};
use crate::{library, rgb};

pub use echo_cli::develop::K_M;

type PartKey = (usize, [u64; 12]);

/// Primitives of a placed part, with what they were made from.
struct Prepared {
    _data: Arc<MeshData>,
    material: Material,
    primitives: Vec<Primitive>,
}

/// Volume of a gas and the bending of light in it.
type MadeGas = (Vec<Volume>, Option<Bender>);

/// What survives from one build to the next.
#[derive(Default)]
pub struct Builder {
    textures: Cache,
    finishes: prepare::Finishes,
    parts: HashMap<PartKey, Vec<Prepared>>,
    /// Phenomena in their places, by object.
    placed: HashMap<u64, (Arc<Built>, Placement, Parts)>,
    /// Gases of a program, each in its own frame.
    gases: Vec<(Arc<Gas>, MadeGas)>,
    /// Sky of a program.
    own_sky: Option<(Arc<OwnSky>, Scene)>,
    /// Surface of the ground: some finishes take a while to prepare.
    ground: Option<(Material, Surface)>,
    /// Last run of the shared air, with what it came from.
    air: Option<(Shared, Vec<Source>, Vec<Obstacle>, Parts)>,
    sky: Option<(Sky, usize, u32, u64, Scene)>,
    /// Changes of the world that all of these were made with.
    changes: Changes,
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
        let draft = sky_paths < SKY_FINAL;
        if self.changes != doc.world.changes {
            // Another world: nothing of the old one stays.
            *self = Self {
                changes: doc.world.changes.clone(),
                ..Self::default()
            };
        }
        let params = phenomena::params(&doc.world.changes)?;
        let mut setup = camera_setup(camera, width, height)?;
        setup.scene = self.sky(doc, sky_paths)?;
        let mut parts = std::mem::take(&mut self.parts);
        let mut kept: HashMap<PartKey, Vec<Prepared>> = HashMap::new();
        let mut placed = HashMap::new();
        let (mut sources, mut obstacles) = (Vec::new(), Vec::new());
        let shared = doc.air();
        sources.extend(doc.own.sources.iter().copied());
        for o in doc.objects.iter().filter(|o| o.visible) {
            let at = o.transform.affine();
            if at.matrix3.determinant().abs() < 1e-18 {
                return Err(format!("「{}」の拡大率が 0 です", o.name));
            }
            match &o.kind {
                ObjectKind::Model(list) => {
                    for p in list {
                        let (data, m) = (&doc.meshes[p.mesh], &doc.materials[p.material]);
                        if let Some(air) = &shared {
                            in_the_air(
                                (data, m, at),
                                (&params, air.celsius),
                                &mut sources,
                                &mut obstacles,
                            )?;
                        }
                        // Rough bare metal looks the same wherever it is: its fine mesh is made once.
                        let (at, place) = if prepare::bare_metal(m) {
                            let t = &o.transform;
                            let there = prepare::copy(t.rotation(), t.position);
                            (DAffine3::from_scale(t.scale), Some(there))
                        } else {
                            (at, None)
                        };
                        let key = (
                            Arc::as_ptr(data) as usize,
                            at.to_cols_array().map(f64::to_bits),
                        );
                        let used = kept
                            .get(&key)
                            .and_then(|l| l.iter().find(|x| place.is_some() && x.material == *m));
                        if let (Some(r), Some(place)) = (used, place) {
                            let l = r.primitives.iter().map(|p| prepare::placed(p, place));
                            l.for_each(|p| setup.scene.push(p));
                            continue;
                        }
                        let old = parts.get_mut(&key).and_then(|l| {
                            let i = l.iter().position(|x| x.material == *m)?;
                            Some(l.swap_remove(i))
                        });
                        let ready = match old {
                            Some(r) => r,
                            None => Prepared {
                                _data: data.clone(),
                                material: m.clone(),
                                primitives: prepare::primitives(
                                    doc,
                                    (&self.textures, &self.finishes),
                                    o.id,
                                    data,
                                    m,
                                    at,
                                )?,
                            },
                        };
                        ready
                            .primitives
                            .iter()
                            .map(|p| place.map_or_else(|| p.clone(), |at| prepare::placed(p, at)))
                            .for_each(|p| setup.scene.push(p));
                        kept.entry(key).or_default().push(ready);
                    }
                }
                ObjectKind::Lamp(lamp) => lamp_primitives(lamp, at)?
                    .into_iter()
                    .for_each(|p| setup.scene.push(p)),
                ObjectKind::Phenomenon(u) => {
                    let place = phenomena::placement(&o.transform);
                    let done = phenomena::wait(u, shared.as_ref(), &place, &doc.world.changes)
                        .map_err(|e| format!("「{}」{e}", o.name))?;
                    let parts = match self.placed.remove(&o.id) {
                        Some((b, p, parts)) if Arc::ptr_eq(&b, &done) && p == place => parts,
                        _ => done.parts.clone().placed(&place)?,
                    };
                    sources.extend(parts.sources.iter().copied());
                    obstacles.extend(parts.obstacles.iter().copied());
                    parts.clone().add_to(&mut setup.scene);
                    placed.insert(o.id, (done, place, parts));
                }
            }
        }
        let mut gases = Vec::new();
        for (at, gas) in &doc.own.gases {
            if at.matrix3.determinant().abs() < 1e-18 {
                return Err("気体の拡大率が 0 です".into());
            }
            let old = self
                .gases
                .iter()
                .position(|g| Arc::ptr_eq(&g.0, gas) || g.0 == *gas);
            let ready = match old {
                Some(i) => self.gases.swap_remove(i),
                None => (gas.clone(), gas.build(&params)?),
            };
            let map = crate::own::into_frame(at);
            let (volumes, bend) = &ready.1;
            for v in volumes {
                setup.scene.add_volume(v.clone().placed(&map));
            }
            if let Some(b) = bend {
                setup.scene.add_bender(b.clone().placed(&map));
            }
            gases.push(ready);
        }
        self.gases = gases;
        self.parts = kept;
        self.placed = placed;
        if let Some(g) = doc.world.ground {
            let plane = Plane::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
            let m = &doc.materials[g];
            let surface = match &self.ground {
                Some((old, s)) if old == m => s.clone(),
                _ => prepare::ground(m, &params)?,
            };
            self.ground = Some((m.clone(), surface.clone()));
            setup
                .scene
                .push(Primitive::new(Shape::Plane(plane), surface));
        }
        if let Some(air) = shared {
            self.blow(doc, air, draft, (sources, obstacles), &mut setup.scene)?;
        }
        if doc.own.sky.is_none()
            && let Sky::Physical { visibility, .. } = &doc.world.sky
            && let Some(h) = Haze::new(&setup.scene, visibility * 1e3, 0.15)
        {
            setup.scene.set_haze(h);
        }
        // It also finds the sunlight that comes through the surface of water.
        setup.scene.use_extended();
        // The light tracer follows straight rays through clear air only.
        if !setup.scene.volumes().is_empty() || !setup.scene.benders().is_empty() {
            return Ok(setup);
        }
        // Light tracer for the caustics of the Sun (ADR-0004). It is scalar: not behind a polarizer.
        let points: Vec<Vec3<f64>> = setup
            .scene
            .primitives()
            .iter()
            .filter(|p| p.material.surface.is_specular())
            .filter_map(|p| match &p.shape {
                PrimitiveShape::Mesh(m) => Some(m.mesh().vertices.iter().copied()),
                PrimitiveShape::Analytic(_) | PrimitiveShape::Many(_) => None,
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

    /// Runs the air that all things share, unless nothing changed, and puts it into the scene.
    fn blow(
        &mut self,
        doc: &Document,
        mut setup: echo_phenomena::air::Setup,
        draft: bool,
        (sources, obstacles): (Vec<Source>, Vec<Obstacle>),
        scene: &mut Scene,
    ) -> Result<(), String> {
        let Some(air) = &doc.world.air else {
            return Ok(());
        };
        if draft {
            setup.cells = setup.cells * 3 / 5;
        }
        let shared = Shared {
            setup,
            range: air.range.map(|[lo, hi]| (lo, hi)),
            time: air.time,
            nuclei: None,
            heat: None,
            day: daylight(doc, scene, air.wet)?,
        };
        if let Some((s, a, b, parts)) = &self.air
            && *s == shared
            && *a == sources
            && *b == obstacles
        {
            parts.clone().add_to(scene);
            return Ok(());
        }
        let (parts, _) = shared
            .blow(
                &*phenomena::params(&doc.world.changes)?,
                &sources,
                &obstacles,
            )
            .map_err(|e| format!("空気: {e}"))?;
        parts.clone().add_to(scene);
        self.air = Some((shared, sources, obstacles, parts));
        Ok(())
    }

    fn sky(&mut self, doc: &Document, paths: u64) -> Result<Scene, String> {
        if let Some(sky) = &doc.own.sky {
            if let Some((old, scene)) = &self.own_sky
                && (Arc::ptr_eq(old, sky) || old == sky)
            {
                return Ok(scene.clone());
            }
            let mut scene = sky.scene();
            if let Some(s) = &sky.sun {
                let params = phenomena::params(&doc.world.changes)?;
                let sun = bare_sun(&params, s.elevation, s.azimuth)?;
                scene.set_sun(sun.with_transmittance(s.spectrum()?));
            }
            self.own_sky = Some((sky.clone(), scene.clone()));
            return Ok(scene);
        }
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
        let params = phenomena::params(&doc.world.changes)?;
        let scene = match &doc.world.sky {
            Sky::Black => Scene::new(SpectralRadiance::new(0.0)),
            Sky::Space { elevation, azimuth } => {
                let mut s = Scene::new(SpectralRadiance::new(0.0));
                s.set_sun(bare_sun(&params, *elevation, *azimuth)?);
                s
            }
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
                ..
            } => physical(
                &params,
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

/// Sun at one astronomical unit without air in between.
fn bare_sun(params: &ParamSet, elevation: f64, azimuth: f64) -> Result<SunDisk, String> {
    let length = |id: &str| params.get::<Length>(id).map_err(|e| e.to_string());
    let ((se, ce), (sa, ca)) = (
        elevation.to_radians().sin_cos(),
        azimuth.to_radians().sin_cos(),
    );
    Ok(SunDisk::new(
        SunModel::from_params(params).map_err(|e| e.to_string())?,
        PlanckConstants::from_params(params).map_err(|e| e.to_string())?,
        Vec3::new(ce * ca, se, ce * sa),
        angular_radius(length("astro.sun.radius")?, length("astro.au")?),
    ))
}

/// Light of the Sun of the scene on the ground, over all wavelengths. The light of the sky is counted as
/// a sixth of it, as under a clear sky.
fn daylight(doc: &Document, scene: &Scene, wet: f64) -> Result<Option<Daylight>, String> {
    let (Some(sun), Some(ground)) = (scene.sun(), doc.world.ground) else {
        return Ok(None);
    };
    let d = sun.direction();
    if d.y <= 0.0 {
        return Ok(None);
    }
    let nm: Vec<f64> = (0..=94).map(|k| 360.0 + 5.0 * f64::from(k)).collect();
    let band = |f: &dyn Fn(f64) -> f64| nm.iter().map(|&x| f(x)).sum::<f64>();
    let params = phenomena::params(&doc.world.changes)?;
    let si = |id: &str| params.si_value(id).map_err(|e| e.to_string());
    let normal = si("const.sigma_SB")?
        * si("astro.sun.effective_temperature")?.powi(4)
        * sun.half_angle().sin().powi(2);
    // The share that the air lets through, as a mean over the visible range.
    let through = sun.transmittance().map_or(1.0, |t| {
        band(&|x| t.eval(Length::new(x * 1e-9))) / nm.len() as f64
    });
    let direct = normal * through * d.y;
    let albedo = match &doc.materials[ground].base {
        BaseColor::Rgb { color, .. } => f64::from(crate::import::luma(*color)).clamp(0.0, 1.0),
        BaseColor::Measured(_) => 0.2,
    };
    Ok(Some(Daylight {
        direction: [d.x, d.y, d.z],
        direct,
        sky: if through < 1.0 { direct / 6.0 } else { 0.0 },
        albedo,
        wet,
    }))
}

/// A part of a model in the shared air: its triangles stand in the way, and a hot finish warms it.
fn in_the_air(
    (data, m, at): (&MeshData, &Material, DAffine3),
    (params, room): (&ParamSet, f64),
    sources: &mut Vec<Source>,
    obstacles: &mut Vec<Obstacle>,
) -> Result<(), String> {
    let p: Vec<glam::DVec3> = data
        .positions
        .iter()
        .map(|p| at.transform_point3(glam::Vec3::from(*p).as_dvec3()))
        .collect();
    let mut area = 0.0;
    for t in &data.triangles {
        let [a, b, c] = t.map(|i| p[i as usize]);
        area += 0.5 * (b - a).cross(c - a).length();
        obstacles.push(Obstacle::Triangle(
            a.to_array(),
            [(b - a).to_array(), (c - a).to_array()],
        ));
    }
    let Some(f) = &m.finish else { return Ok(()) };
    let finish =
        surfaces::find(&f.id).ok_or_else(|| format!("仕上げ「{}」はこの版にありません", f.id))?;
    let lo = p
        .iter()
        .copied()
        .fold(glam::DVec3::INFINITY, glam::DVec3::min);
    let hi = p
        .iter()
        .copied()
        .fold(glam::DVec3::NEG_INFINITY, glam::DVec3::max);
    if lo.is_finite() {
        let body = Obstacle::Box(lo.to_array(), hi.to_array());
        let size = (area, (hi - lo).max_element().max(1e-6));
        sources.extend(finish.warms(params, &phenomena::pairs(&f.inputs), body, size, room)?);
    }
    Ok(())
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

/// Turns a computed sky to the afternoon hour of its day at which the Sun stands `elevation` degrees high,
/// and to the north that brings the Sun to `azimuth` (degrees from `+x` towards `+z`). A sky of another kind,
/// or a day on which the Sun does not come so low or so high, stays as it is.
pub fn sun_at(sky: &mut Sky, elevation: f64, azimuth: f64) {
    let Sky::Physical {
        latitude,
        longitude,
        utc,
        north,
        ..
    } = sky
    else {
        return;
    };
    let (Ok(start), Ok(earth)) = (
        atmos::parse_utc(utc),
        EarthModel::from_params(library::params()),
    ) else {
        return;
    };
    let sun = |minutes: u32| {
        let place = Place {
            latitude_deg: *latitude,
            longitude_east_deg: *longitude,
            height_m: 0.0,
            utc_seconds_j2000: start + 60.0 * f64::from(minutes),
            delta_t_s: DELTA_T_S,
            north_azimuth_deg: 0.0,
        };
        atmos::sun_geometry(&place, &earth).ok()
    };
    // The next time that the Sun sinks through the height.
    let height = |m: u32| sun(m).map_or(-90.0, |s| s.altitude_rad.to_degrees());
    let Some(at) = (0..1440).find(|&m| height(m) >= elevation && height(m + 1) < elevation) else {
        return;
    };
    let (Some(s), Some((day, time))) = (sun(at), utc.split_once('T')) else {
        return;
    };
    let mut clock = time.split(':').map(|x| x.parse::<u32>().unwrap_or(0));
    let minutes = clock.next().unwrap_or(0) * 60 + clock.next().unwrap_or(0) + at;
    if minutes >= 1440 {
        return;
    }
    *utc = format!("{day}T{:02}:{:02}:00Z", minutes / 60, minutes % 60);
    let turn = s.direction.z.atan2(s.direction.x).to_degrees();
    *north = (azimuth - turn + 180.0).rem_euclid(360.0).round() - 180.0;
}

/// Sun and sky at a place and time, as in `echo-cli` (T-0078, T-0089).
fn physical(
    params: &ParamSet,
    lat: f64,
    lon: f64,
    utc: &str,
    north: f64,
    albedo: f64,
    paths: u64,
) -> Result<Scene, String> {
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
        visibility_km: None,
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
    fn the_sun_goes_where_the_view_wants_it() {
        let mut sky = crate::doc::Document::default().world.sky;
        sun_at(&mut sky, 12.0, 160.0);
        let Sky::Physical { utc, north, .. } = &sky else {
            unreachable!()
        };
        let place = Place {
            latitude_deg: 35.68,
            longitude_east_deg: 139.77,
            height_m: 0.0,
            utc_seconds_j2000: atmos::parse_utc(utc).unwrap(),
            delta_t_s: DELTA_T_S,
            north_azimuth_deg: *north,
        };
        let earth = EarthModel::from_params(library::params()).unwrap();
        let s = atmos::sun_geometry(&place, &earth).unwrap();
        assert!((s.altitude_rad.to_degrees() - 12.0).abs() < 0.5, "{utc}");
        let a = s.direction.z.atan2(s.direction.x).to_degrees();
        assert!((a - 160.0).abs() < 1.0, "{a}");
    }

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
        let s = physical(
            library::params(),
            35.68,
            139.77,
            "2026-04-20T00:30:00Z",
            0.0,
            0.3,
            SKY_DRAFT,
        )
        .unwrap();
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
        let e = physical(
            library::params(),
            35.68,
            139.77,
            "2026-04-20T14:00:00Z",
            0.0,
            0.3,
            SKY_DRAFT,
        )
        .err();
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

    /// A turned and moved metal ring, whose mesh is made once, stops the same rays as the ring made there.
    ///
    /// Terms: PH-08-002
    #[test]
    fn metal_keeps_its_mesh_when_it_moves() {
        let mut doc = Document::default();
        doc.world.ground = None;
        let mut metal = Material::matte("鉄", [0.5; 3]);
        metal.metallic.value = 1.0;
        doc.materials.push(metal);
        doc.meshes.push(Arc::new(lamp_mesh(LampShape::Ball(1.0))));
        let mut t = crate::doc::Transform {
            position: glam::DVec3::new(0.4, 1.0, -0.3),
            scale: glam::DVec3::new(0.5, 1.5, 1.0),
            ..crate::doc::Transform::default()
        };
        t.set_rotation(glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.4, 1.1, -0.7));
        doc.objects.push(crate::doc::Object {
            id: 1,
            name: "玉".into(),
            visible: true,
            transform: t,
            kind: ObjectKind::Model(vec![crate::doc::Part {
                name: "玉".into(),
                mesh: 0,
                material: doc.materials.len() - 1,
            }]),
        });
        let mut b = Builder::default();
        let setup = b.build(&doc, &doc.camera, (16, 12), SKY_DRAFT).unwrap();
        let p = &setup.scene.primitives()[0];
        assert!(matches!(p.shape, PrimitiveShape::Many(_)));
        let there = prepare::plain(&doc.meshes[0], t.affine()).unwrap();
        let mut hits = 0;
        for i in 0..400 {
            let (x, y) = (f64::from(i % 20) * 0.2 - 1.6, f64::from(i / 20) * 0.2 - 0.9);
            let ray =
                echo_light::geometry::Ray::new(Vec3::new(x, y, 5.0), Vec3::new(0.0, 0.0, -1.0));
            let (a, b) = (p.shape.intersect(&ray), there.intersect(&ray));
            // The outline differs by the fineness of the two meshes only.
            if let (Some(a), Some(b)) = (a, b) {
                assert!((a.t - b.hit.t).abs() < 1e-2, "{x} {y}");
                hits += 1;
            }
        }
        assert!(hits > 20, "{hits}");
        // The next frame uses the mesh again.
        let mesh = |s: &RenderSetup| match &s.scene.primitives()[0].shape {
            PrimitiveShape::Many(h) => h.meshes()[0].clone(),
            _ => unreachable!(),
        };
        let first = mesh(&setup);
        doc.objects[0].transform.position.x += 1.0;
        doc.objects[0].transform.rotation_deg.y += 7.0;
        let next = b.build(&doc, &doc.camera, (16, 12), SKY_DRAFT).unwrap();
        assert!(Arc::ptr_eq(&first, &mesh(&next)));
    }

    /// A change of the world reaches the light, and going back restores reality exactly.
    ///
    /// Terms: PH-01-039
    #[test]
    fn a_changed_world_has_another_sun() {
        let mut doc = Document::default();
        doc.world.sky = Sky::Space {
            elevation: 40.0,
            azimuth: 120.0,
        };
        let mut b = Builder::default();
        let mut size = |doc: &Document| {
            let s = b.build(doc, &doc.camera, (16, 12), SKY_DRAFT).unwrap();
            s.scene.sun().unwrap().half_angle()
        };
        let real = size(&doc);
        let radius = library::params().si_value("astro.sun.radius").unwrap();
        doc.world
            .changes
            .insert("astro.sun.radius".into(), 1.5 * radius);
        assert!((size(&doc) / real - 1.5).abs() < 1e-3);
        doc.world.changes.clear();
        assert_eq!(size(&doc), real);
        doc.world.changes.insert("no.such.thing".into(), 1.0);
        assert!(b.build(&doc, &doc.camera, (16, 12), SKY_DRAFT).is_err());
    }
}
