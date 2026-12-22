//! Dielectric interfaces between two media (T-0061, PH-08-008, PH-08-009).
//!
//! A dielectric surface has an inside medium (`glass`, on the side opposite to the normal) and
//! an outside medium (`exterior`, on the side the normal points to; `None` is vacuum, n = 1).
//! `Hit::normal` is always outward from the primitive, so a ray that arrives from the inside
//! sees the index ratio inverted. Every test below covers both sides.
//!
//! Baseline (`exterior = None`): the path tracers must produce bit-identical output to the
//! version before the interface model was extended. The checksums in this file were pinned on
//! that version (T-0061 acceptance: output with `exterior = None` is unchanged).
//!
//! Terms: PH-08-008, PH-08-009

use std::path::Path;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledWavelengths, Spectrum};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Plane, Ray, Shape, Sphere};
use echo_light::integrator::light::{
    CameraConnector, LightConfig, Sensor, trace_light_sample,
};
use echo_light::integrator::polarized::trace_path_polarized;
use echo_light::integrator::{
    Material, PathConfig, Primitive, Scene, SpectralSurface, SunDisk, trace_path,
};
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn params() -> &'static echo_params::ParamSet {
    static PARAMS: std::sync::OnceLock<echo_params::ParamSet> = std::sync::OnceLock::new();
    PARAMS.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params");
        echo_params::Registry::load_dir(dir)
            .expect("load params")
            .with_overrides(&echo_params::Overrides::new())
            .expect("default param set")
    })
}

fn constants() -> PlanckConstants {
    PlanckConstants::from_params(params()).expect("planck constants")
}

fn sun_model() -> SunModel {
    SunModel::from_params(params()).expect("sun model")
}

fn spectrum(points: &[(f64, f64)]) -> Spectrum {
    let pts: Vec<(Length, f64)> = points
        .iter()
        .map(|&(nm, val)| (Length::new(nm * 1e-9), val))
        .collect();
    Spectrum::new(&pts).unwrap()
}

/// Dispersive N-BK7 from the data file.
fn nbk7() -> Glass {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/glass/N-BK7.toml");
    Glass::load(&path).expect("N-BK7 data file")
}

/// Scene of the baseline: a smooth N-BK7 sphere in air over a Lambertian floor, lit by a Sun.
/// No interface uses an exterior medium.
fn baseline_scene() -> Scene {
    let sun_dir = v(0.3, 1.0, 0.2).normalized();
    let sun = SunDisk::new(sun_model(), constants(), sun_dir, 0.02);
    let mut scene = Scene::new(SpectralRadiance::new(0.3));
    let surface = SpectralSurface::dielectric(nbk7(), 0.0).expect("range");
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 1.0, 0.0), 1.0)),
        Material::surface(surface),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(spectrum(&[(360.0, 0.3), (600.0, 0.6), (830.0, 0.5)])),
    ));
    scene.set_sun(sun);
    scene
}

fn fnv(acc: u64, bits: u64) -> u64 {
    (acc ^ bits).wrapping_mul(0x0000_0100_0000_01B3)
}

fn rays() -> [Ray; 3] {
    [
        Ray::new(v(0.1, 3.0, -4.0), v(0.0, -0.6, 1.0)),
        Ray::new(v(0.0, 0.5, -4.0), v(0.02, 0.0, 1.0)),
        Ray::new(v(-2.0, 2.0, -3.0), v(0.5, -0.5, 1.0)),
    ]
}

fn scalar_checksum(scene: &Scene) -> u64 {
    let config = PathConfig::default();
    let rng = Rng::new(0x5EED_0061, 1);
    let mut acc = 0xcbf2_9ce4_8422_2325_u64;
    for (r, ray) in rays().iter().enumerate() {
        for s in 0..400_u32 {
            let u = (f64::from(s) + 0.5) / 400.0;
            let waves = SampledWavelengths::<4>::sample_hero(u);
            let l = trace_path(scene, *ray, &waves, &rng, r as u32, s, &config);
            for li in l {
                acc = fnv(acc, li.value().to_bits());
            }
        }
    }
    acc
}

fn polarized_checksum(scene: &Scene) -> u64 {
    let config = PathConfig::default();
    let rng = Rng::new(0x5EED_0061, 1);
    let mut acc = 0xcbf2_9ce4_8422_2325_u64;
    for (r, ray) in rays().iter().enumerate() {
        for s in 0..200_u32 {
            let u = (f64::from(s) + 0.5) / 200.0;
            let waves = SampledWavelengths::<4>::sample_hero(u);
            let st = trace_path_polarized(
                scene,
                *ray,
                &waves,
                &rng,
                r as u32,
                s,
                &config,
                v(1.0, 0.0, 0.0),
            );
            for si in st {
                for c in si.s {
                    acc = fnv(acc, c.to_bits());
                }
            }
        }
    }
    acc
}

/// Pinhole connector for the light tracer, written from the pinhole model directly.
struct Pinhole {
    eye: Vec3<f64>,
    forward: Vec3<f64>,
    right: Vec3<f64>,
    up: Vec3<f64>,
    focal_px: f64,
    width: f64,
    height: f64,
}

impl Pinhole {
    fn new(eye: Vec3<f64>, target: Vec3<f64>, focal_px: f64, (w, h): (usize, usize)) -> Self {
        let forward = (target - eye).normalized();
        let right = forward.cross(v(0.0, 1.0, 0.0)).normalized();
        let up = right.cross(forward);
        Self {
            eye,
            forward,
            right,
            up,
            focal_px,
            width: w as f64,
            height: h as f64,
        }
    }
}

impl CameraConnector for Pinhole {
    fn eye(&self, _u: [f64; 2]) -> Vec3<f64> {
        self.eye
    }

    fn sensor(&self, eye: Vec3<f64>, point: Vec3<f64>) -> Option<Sensor> {
        let d = point - eye;
        let z = d.dot(self.forward);
        if z <= 0.0 {
            return None;
        }
        let x = d.dot(self.right) / z * self.focal_px + 0.5 * self.width;
        let y = -d.dot(self.up) / z * self.focal_px + 0.5 * self.height;
        // dx dy / dω = f² / cos³θ for a pinhole of focal length f (pixels).
        let cos = z / d.norm_sq().sqrt();
        Some(Sensor {
            x,
            y,
            inv_jacobian: self.focal_px * self.focal_px / (cos * cos * cos),
        })
    }
}

fn light_checksum(scene: &Scene) -> u64 {
    let connector = Pinhole::new(v(0.0, 2.0, -5.0), v(0.0, 1.0, 0.0), 80.0, (64, 64));
    let config = LightConfig {
        center: v(0.0, 1.0, 0.0),
        radius: 3.0,
        max_depth: 8,
    };
    let mut acc = 0xcbf2_9ce4_8422_2325_u64;
    for index in 0..4000_u32 {
        if let Some(s) = trace_light_sample(scene, &connector, &config, 0x5EED_0061, index) {
            acc = fnv(acc, s.sensor.x.to_bits());
            acc = fnv(acc, s.sensor.y.to_bits());
            for d in s.deposit {
                acc = fnv(acc, d.to_bits());
            }
        }
    }
    acc
}

/// Pinned checksums of the baseline (see the module documentation).
const BASELINE_SCALAR: u64 = 0x2b5e_b8bc_4d52_6231;
const BASELINE_POLARIZED: u64 = 0x9150_c210_2350_51a5;
const BASELINE_LIGHT: u64 = 0xf34b_7109_17ab_b7ca;

#[test]
fn exterior_none_output_is_bit_identical_to_baseline() {
    let scene = baseline_scene();
    let s = scalar_checksum(&scene);
    let p = polarized_checksum(&scene);
    let l = light_checksum(&scene);
    eprintln!("baseline scalar = {s:#018x}");
    eprintln!("baseline polarized = {p:#018x}");
    eprintln!("baseline light = {l:#018x}");
    assert_eq!(s, BASELINE_SCALAR);
    assert_eq!(p, BASELINE_POLARIZED);
    assert_eq!(l, BASELINE_LIGHT);
}
