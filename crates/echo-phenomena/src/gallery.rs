//! Sample pictures: an entry of the catalogue in its default view.
//!
//! The view (camera and light) is a suggestion for looking at the entry. Light of the day is a sun
//! at 5772 K with a plain sky, not a computed atmosphere; scene files and ECHO Studio have that.
//!
//! Terms: PH-08-001

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledWavelengths, cie1931_2deg};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Plane, Ray, Shape, Sphere};
use echo_light::integrator::{
    Material, PathConfig, Primitive, Scene, SunDisk, angular_radius, trace_path_mapped,
};
use echo_observer::output::xyz_to_linear_srgb;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;
use echo_params::ParamSet;
use rayon::prelude::*;

use crate::surfaces::{Body, Finish};
use crate::{Parts, rgb};

/// Light of a view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Light {
    /// Sun at the elevation and azimuth (degrees, 0 is `+x`, 90 is `+z`) with a blue sky and a
    /// grey ground.
    Day(f64, f64),
    /// The same without a ground.
    Sky(f64, f64),
    /// White cloudy sky, grey ground.
    Overcast,
    /// Dark room with a large white panel above and behind the camera's left.
    Studio,
    /// Nothing but the light of the entry, above a dark ground.
    Dark,
    /// Sun in a black sky, no ground.
    Space(f64, f64),
    /// Nothing at all around.
    Void,
    /// Sun and sky as for [`Light::Day`], for an entry that brings its own ground.
    Bare(f64, f64),
}

/// Camera and light that show an entry well.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    /// Camera, m.
    pub eye: [f64; 3],
    /// Point in the middle of the picture, m.
    pub target: [f64; 3],
    /// Vertical field of view, degrees.
    pub fov: f64,
    /// Light.
    pub light: Light,
}

/// Surroundings that suit an entry in a sample picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Setting {
    /// Entry of the section "place", at the same origin.
    Place(&'static str),
    /// Ground at `y = 0` with a finish of the list.
    Ground(&'static str),
}

/// Where to show the entry `id`: small things on the table of a room, large ones outdoors. `None` for
/// entries that bring their own surroundings or stand in space.
///
/// Terms: PH-08-001
pub fn setting(id: &str) -> Option<Setting> {
    Some(match id {
        "incense"
        | "hot_drink"
        | "ferrofluid"
        | "iron_filings"
        | "levitation"
        | "gas_tube"
        | "candle"
        | "gas_burner"
        | "flame_test"
        | "light_bulb"
        | "hot_bar"
        | "soap_bubble"
        | "soap_frame"
        | "compact_disc"
        | "tablecloth"
        | "flipping_card"
        | "dominoes"
        | "grain_pile"
        | "pendulum_wave"
        | "hanging_chain"
        | "bent_ruler"
        | "turing_pattern"
        | "spiral_waves"
        | "dendrite"
        | "goosebumps"
        | "sprouts"
        | "tap_stream"
        | "soda"
        | "laser_beam"
        | "capillary_tubes"
        | "rod_climbing"
        | "smoke_ring"
        | "chladni"
        | "acoustic_levitation"
        | "climbing_arc" => Setting::Place("room"),
        "campfire" | "dam_break" => Setting::Place("gravel"),
        "whip" | "mist" | "tree" | "ice_storm" | "dewy_web" | "fault_offset" => {
            Setting::Place("meadow")
        }
        "karman_film" | "sparks" | "bouncing_ball" | "wall_hit" | "temper_bar" => {
            Setting::Ground("concrete")
        }
        "oil_slick" | "heat_haze" => Setting::Ground("asphalt"),
        "fireball" | "lava_lake" | "basalt_columns" | "mud_cracks" | "needle_ice" => {
            Setting::Ground("soil")
        }
        "sand_dunes" | "wind_ripples" | "dust_devil" => Setting::Ground("sand"),
        "ice_halo" | "leaf_drops" | "starry_sky" => Setting::Ground("turf"),
        "chimney" | "cumulus" | "flock" | "mountains" | "tornado" | "contrail" | "lenticular" => {
            Setting::Ground("countryside")
        }
        _ => return crate::settings().find(|s| s.0 == id).map(|s| s.1),
    })
}

/// Adds the [`setting`] of the entry `id` to its parts and adapts the light of the view.
///
/// # Errors
/// Fails like the entry of the place.
pub fn furnish(
    id: &str,
    parts: &mut Parts,
    view: &mut View,
    params: &ParamSet,
) -> Result<(), String> {
    match setting(id) {
        Some(Setting::Place(place)) => {
            let place = crate::find(place).ok_or("no such place")?;
            let more = place.build(params, &[], 0.0)?;
            parts.primitives.extend(more.primitives);
            parts.portals.extend(more.portals);
            view.light = match view.light {
                Light::Dark => Light::Void,
                Light::Day(a, b) if place.id != "room" => Light::Bare(a, b),
                _ => place.view.light,
            };
        }
        Some(Setting::Ground(finish)) => {
            let far = Vec3::new(1e4, 0.0, 1e4);
            let body = Body {
                lo: far * -1.0,
                hi: far,
            };
            let m = crate::surfaces::find(finish)
                .ok_or("no such finish")?
                .build(params, &[], 0.0, &body)?;
            let plane = Plane::new(Vec3::zero(), Vec3::new(0.0, 1.0, 0.0));
            parts
                .primitives
                .push(Primitive::new(Shape::Plane(plane), m));
            view.light = match view.light {
                Light::Dark => Light::Void,
                Light::Day(a, b) => Light::Bare(a, b),
                _ => Light::Bare(45.0, 130.0),
            };
        }
        None => {}
    }
    Ok(())
}

impl View {
    /// Shorthand for the tables.
    pub(crate) const fn new(eye: [f64; 3], target: [f64; 3], fov: f64, light: Light) -> Self {
        Self {
            eye,
            target,
            fov,
            light,
        }
    }
}

/// Linear XYZ radiance (`∫ L ȳ dλ`, W m⁻² sr⁻¹) of a picture.
#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    /// Width, px.
    pub width: usize,
    /// Height, px.
    pub height: usize,
    /// Values, rows from the top.
    pub xyz: Vec<[f64; 3]>,
}

/// Scene of a view with the parts in it.
///
/// # Errors
/// Fails when the parameters of the Sun are missing.
pub fn stage(parts: Parts, view: &View, params: &ParamSet) -> Result<Scene, String> {
    let e = |e: echo_params::ParamError| e.to_string();
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    let sun = match view.light {
        Light::Day(a, b) | Light::Sky(a, b) | Light::Space(a, b) | Light::Bare(a, b) => {
            Some((a, b))
        }
        Light::Dark | Light::Void | Light::Overcast | Light::Studio => None,
    };
    if let Some((elevation, azimuth)) = sun {
        let (se, ce) = elevation.to_radians().sin_cos();
        let (sa, ca) = azimuth.to_radians().sin_cos();
        let radius: Length = params.get("astro.sun.radius").map_err(e)?;
        let au: Length = params.get("astro.au").map_err(e)?;
        scene.set_sun(SunDisk::new(
            SunModel::from_params(params).map_err(e)?,
            PlanckConstants::from_params(params).map_err(e)?,
            Vec3::new(ce * ca, se, ce * sa),
            angular_radius(radius, au),
        ));
    }
    if matches!(
        view.light,
        Light::Day(..) | Light::Sky(..) | Light::Bare(..)
    ) {
        // Blue sky of about 4000 cd/m².
        scene.set_environment(rgb::sampled(|l| {
            8.0e7 * (0.55e-6 / l.value()).powi(3) * rgb::d65(l) / 100.0
        }));
    }
    if view.light == Light::Overcast {
        scene.set_environment(rgb::sampled(|l| 6.0e7 * rgb::d65(l) / 100.0));
    }
    if view.light == Light::Studio {
        // Panels of the size of the distance to the target.
        let v = |a: [f64; 3]| Vec3::new(a[0], a[1], a[2]);
        let (eye, at) = (v(view.eye), v(view.target));
        let d = (at - eye).norm();
        let side = (at - eye).cross(Vec3::new(0.0, 1.0, 0.0)).normalized();
        let light = rgb::sampled(|l| 5.0e7 * rgb::d65(l) / 100.0);
        for (center, a, b) in [
            (
                at + Vec3::new(0.0, 1.3 * d, 0.0),
                side * (0.7 * d),
                Vec3::new(0.0, 1.0, 0.0).cross(side) * (0.45 * d),
            ),
            (
                at - side * (1.2 * d) + Vec3::new(0.0, 0.5 * d, 0.0),
                Vec3::new(0.0, 0.5 * d, 0.0),
                Vec3::new(0.0, 1.0, 0.0).cross(side) * (0.35 * d),
            ),
        ] {
            let panel = crate::shapes::Surf::grid(1, 1, false, |u, w| {
                center + a * (2.0 * u - 1.0) + b * (2.0 * w - 1.0)
            });
            scene.push(panel.with(
                Material::lambertian(crate::flat(0.8)).with_emission_spectrum(light.clone()),
            )?);
        }
    }
    let ground = match view.light {
        Light::Day(..) | Light::Overcast => Some(0.25),
        Light::Dark | Light::Studio => Some(0.05),
        _ => None,
    };
    if let Some(albedo) = ground {
        let plane = Plane::new(Vec3::zero(), Vec3::new(0.0, 1.0, 0.0));
        scene.push(Primitive::new(
            Shape::Plane(plane),
            Material::lambertian(crate::flat(albedo)),
        ));
    }
    parts.add_to(&mut scene);
    scene.use_extended();
    Ok(scene)
}

/// Ball of the radius 5 cm with a material of the list, on the ground, and its view.
///
/// # Errors
/// Fails like [`Finish::build`].
pub fn sample_ball(
    finish: &Finish,
    params: &ParamSet,
    given: &[(String, f64)],
    time: f64,
) -> Result<(Parts, View), String> {
    let r = 0.05;
    let body = Body {
        lo: Vec3::new(-r, 0.0, -r),
        hi: Vec3::new(r, 2.0 * r, r),
    };
    let ball = Shape::Sphere(Sphere::new(Vec3::new(0.0, r, 0.0), r));
    let m = finish.build(params, given, time, &body)?;
    let view = View::new([0.05, 0.13, 0.36], [0.0, 0.047, 0.0], 22.0, Light::Studio);
    Ok((vec![Primitive::new(ball, m)].into(), view))
}

/// Traces `spp` paths per pixel.
pub fn shoot(
    scene: &Scene,
    view: &View,
    (width, height): (usize, usize),
    spp: u32,
    seed: u64,
) -> Shot {
    let eye = Vec3::new(view.eye[0], view.eye[1], view.eye[2]);
    let to = Vec3::new(view.target[0], view.target[1], view.target[2]) - eye;
    let forward = to.normalized();
    let up = if forward.y.abs() > 0.999 {
        Vec3::new(0.0, 0.0, -1.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let right = forward.cross(up).normalized();
    let up = right.cross(forward);
    let half = (0.5 * view.fov.to_radians()).tan();
    let config = PathConfig {
        max_depth: 24,
        ..PathConfig::default()
    };
    let rng = Rng::new(seed, 0x6A11);
    let norm = (830e-9 - 360e-9) / (f64::from(spp) * 4.0);
    let xyz = (0..width * height)
        .into_par_iter()
        .map(|i| {
            let mut sum = [0.0; 3];
            for s in 0..spp {
                let u = |k| rng.uniform_f64(i as u32, s, k);
                let x = ((i % width) as f64 + u(0) - 0.5 * width as f64) * 2.0 / height as f64;
                let y = 1.0 - 2.0 * ((i / width) as f64 + u(1)) / height as f64;
                let d = (forward + right * (x * half) + up * (y * half)).normalized();
                let waves = SampledWavelengths::<4>::sample_hero(u(2));
                let ray = Ray::new(eye, d);
                let l = trace_path_mapped(scene, ray, &waves, &rng, i as u32, s, &config, None);
                for (l, w) in l.iter().zip(waves.wavelengths()) {
                    let c = cie1931_2deg().eval(w);
                    (0..3).for_each(|k| sum[k] += c[k] * l.value());
                }
            }
            sum.map(|v| v * norm)
        })
        .collect();
    Shot { width, height, xyz }
}

impl Shot {
    /// 8-bit sRGB with an exposure from the picture itself: the brightness that a tenth of the lit
    /// pixels exceed becomes a light grey, `stops` brighter or darker.
    pub fn developed(&self, stops: f64) -> Vec<u8> {
        let mut lit: Vec<f64> = self.xyz.iter().map(|c| c[1]).filter(|&y| y > 0.0).collect();
        lit.sort_by(f64::total_cmp);
        let at = |permille: usize| lit.get(lit.len() * permille / 1000).copied().unwrap_or(1.0);
        // A small bright thing in the dark must not burn out.
        let bright = at(900).max(0.4 * at(993));
        let gain = 0.6 * stops.exp2() / bright.max(1e-300);
        self.xyz
            .iter()
            .flat_map(|c| {
                xyz_to_linear_srgb(c.map(|v| v * gain)).map(|v| {
                    // Soft shoulder above one half.
                    let v = v.max(0.0);
                    let v = if v <= 0.5 {
                        v
                    } else {
                        1.0 - 0.5 * (1.0 - 2.0 * v).exp()
                    };
                    (echo_observer::output::srgb_encode(v) * 255.0 + 0.5) as u8
                })
            })
            .collect()
    }
}
