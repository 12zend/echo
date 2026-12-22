//! Participating media in the reference path tracer (T-0051).
//!
//! Terms: PH-08-021, PH-08-022, PH-08-093

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledWavelengths, Spectrum};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Plane, Ray, Shape, Sphere};
use echo_light::integrator::SunDisk;
use echo_light::integrator::{Material, PathConfig, Primitive, Scene, trace_path};
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn constant_glass(n: f64) -> Glass {
    let b1 = n * n - 1.0;
    let text = format!(
        "name = \"const\"\n[sellmeier]\nB = [{b1}, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n"
    );
    Glass::from_toml_str(&text).expect("constant glass")
}

fn spectrum(points: &[(f64, f64)]) -> Spectrum {
    let pts: Vec<(Length, f64)> = points
        .iter()
        .map(|&(nm, val)| (Length::new(nm * 1e-9), val))
        .collect();
    Spectrum::new(&pts).unwrap()
}

fn fnv(acc: u64, bits: u64) -> u64 {
    (acc ^ bits).wrapping_mul(0x0000_0100_0000_01B3)
}

/// Scene without any medium: a glass sphere and a Lambertian floor under a Sun and a uniform
/// environment. Used to pin the path tracer output (no medium: bit-identical, T-0051).
fn baseline_scene() -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.3));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 1.0, 0.0), 1.0)),
        Material::surface(
            echo_light::integrator::SpectralSurface::dielectric(constant_glass(1.5), 0.0)
                .expect("range"),
        ),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(spectrum(&[(360.0, 0.3), (600.0, 0.6), (830.0, 0.5)])),
    ));
    let constants = PlanckConstants::from_params(params()).expect("constants");
    let model = SunModel::from_params(params()).expect("sun");
    scene.set_sun(SunDisk::new(model, constants, v(0.3, 1.0, 0.2), 0.02));
    scene
}

fn params() -> &'static echo_params::ParamSet {
    static PARAMS: std::sync::OnceLock<echo_params::ParamSet> = std::sync::OnceLock::new();
    PARAMS.get_or_init(|| {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params");
        echo_params::Registry::load_dir(dir)
            .expect("load params")
            .with_overrides(&echo_params::Overrides::new())
            .expect("default param set")
    })
}

/// Checksum of the path tracer output over a fixed set of rays and paths.
fn baseline_checksum() -> u64 {
    let scene = baseline_scene();
    let config = PathConfig::default();
    let rng = Rng::new(0x5EED_0051, 1);
    let rays = [
        Ray::new(v(0.1, 3.0, -4.0), v(0.0, -0.6, 1.0)),
        Ray::new(v(0.0, 0.5, -4.0), v(0.02, 0.0, 1.0)),
        Ray::new(v(-2.0, 2.0, -3.0), v(0.5, -0.5, 1.0)),
    ];
    let mut acc = 0xcbf2_9ce4_8422_2325_u64;
    for (r, ray) in rays.iter().enumerate() {
        for s in 0..400_u32 {
            let u = (f64::from(s) + 0.5) / 400.0;
            let waves = SampledWavelengths::<4>::sample_hero(u);
            let l = trace_path(&scene, *ray, &waves, &rng, r as u32, s, &config);
            for li in l {
                acc = fnv(acc, li.value().to_bits());
            }
        }
    }
    acc
}

/// Pinned before the medium integration (T-0051 acceptance: no-medium output is bit-identical).
const BASELINE_CHECKSUM: u64 = 0x6de8_fb2c_84e4_ad59;

#[test]
fn no_medium_output_is_bit_identical_to_baseline() {
    let got = baseline_checksum();
    eprintln!("baseline checksum = {got:#018x}");
    assert_eq!(got, BASELINE_CHECKSUM);
}
