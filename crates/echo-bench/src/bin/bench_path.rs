//! Reference path tracer: white furnace (convex Lambertian sphere, albedo 1, uniform
//! environment L = 1), 64 x 64 pixels, 16 spp, one thread.
//!
//! Before timing, every pixel is checked against L (closed form: a single bounce returns L
//! exactly), so a broken tracer fails the benchmark instead of reporting a fast wrong result.
//!
//! Terms: PH-08-007, PH-08-085

use echo_bench::measure;
use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::{Camera, Material, PathConfig, Primitive, Scene, render};

const IMAGE: (usize, usize) = (64, 64);
const SPP: u32 = 16;
const SEED: u64 = 0x5EED_0002;
const REL_TOL: f64 = 1e-6;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn flat(rho: f64) -> Spectrum {
    Spectrum::new(&[(Length::new(360e-9), rho), (Length::new(830e-9), rho)])
        .expect("valid spectrum")
}

fn main() {
    let env = SpectralRadiance::from_w_per_sr_m2_nm(1.0);
    let mut scene = Scene::new(env);
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::lambertian(flat(1.0)),
    ));
    let camera = Camera::look_at(v(0.0, 0.0, -10.0), v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.12);
    let config = PathConfig::default();

    let check = render(&scene, &camera, IMAGE, SPP, SEED, 1, &config);
    for (i, px) in check.iter().enumerate() {
        for l in px {
            let err = ((l.value() - env.value()) / env.value()).abs();
            assert!(
                err <= REL_TOL,
                "white furnace pixel {i}: relative error {err:e}"
            );
        }
    }

    let m = measure("path_white_furnace_64x64_16spp", 2, 10, || {
        render(&scene, &camera, IMAGE, SPP, SEED, 1, &config)
    });
    println!(
        "{}",
        serde_json::to_string(&m).expect("measurement serialises")
    );
}
