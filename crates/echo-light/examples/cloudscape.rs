//! Renders two cloud images, front-lit (sun behind the observer) and back-lit (sun on the far side
//! of the cloud), as binary PPM files in `target/cloudscape/` of this checkout.
//!
//! Scene: a procedural cumulus-like cloud of liquid water over a Lambertian ground. The droplet
//! optics are Mie theory at 550 nm for a 10 µm effective radius, with a liquid water content of
//! 0.3 g m⁻³ at unit density. The cloud shape is a visual stand-in (see `cloudscape::cumulus`).
//! The sky is a uniform placeholder radiance, not a physical sky model. Air between the cloud and
//! the observer is not scattering (not yet modelled).
//!
//! Output: the radiance factor `π L / (F₀ μ₀)` (a reflectance-like value: 1 is a white
//! Lambertian surface under the sun) with the display transform `v^(1/2.2)`. Nothing is tuned to
//! look better. The exposure is fixed by `F₀ = 1`.
//!
//! Run with `cargo run --release -p echo-light --example cloudscape`.
//!
//! Terms: PH-08-026, PH-08-090, PH-09-036

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::SampledSpectrum;
use echo_core::units::{InverseLength, Length};
use echo_light::cloudscape::cumulus::{CumulusShape, cumulus_density};
use echo_light::cloudscape::droplet::{droplet_optics, extinction_from_water};
use echo_light::cloudscape::{Cloudscape, Phase, Sky, Sun};
use echo_light::volume::HomogeneousMedium;
use echo_light::volume::heterogeneous::Aabb;
use echo_optmat::fresnel::ComplexIor;
use rayon::prelude::*;

const WIDTH: usize = 256;
const HEIGHT: usize = 256;
const SPP: u32 = 16;
const SEED: u64 = 0x0223_C10D;
const SUN_ELEVATION_DEG: f64 = 35.0;
/// Angular radius of the solar disk (about 0.27°).
const SUN_RADIUS_RAD: f64 = 4.65e-3;
const GROUND_ALBEDO: f64 = 0.2;

fn sky() -> Sky<3> {
    // Placeholder: a uniform bluish radiance (not a physical sky).
    Box::new(|_| SampledSpectrum::new([0.30, 0.36, 0.45]))
}

fn build(
    sun_dir: Vec3<f64>,
    density: echo_light::volume::heterogeneous::Density,
    reference: &HomogeneousMedium<3>,
    phase: &Phase,
    domain: Aabb,
) -> Cloudscape<3> {
    let sun = Sun {
        direction: sun_dir,
        angular_radius: SUN_RADIUS_RAD,
        irradiance: SampledSpectrum::splat(1.0),
    };
    Cloudscape::new(
        reference,
        density,
        domain,
        Length::new(100.0),
        GROUND_ALBEDO,
        sun,
        phase.clone(),
        sky(),
    )
    .expect("valid cloudscape")
}

fn render(cloud: &Cloudscape<3>, camera: Vec3<f64>, target: Vec3<f64>, mu0: f64) -> Vec<[f64; 3]> {
    let forward = (target - camera).normalized();
    let right = cross(forward, Vec3::new(0.0, 0.0, 1.0)).normalized();
    let up = cross(right, forward).normalized();
    let half = (20.0f64).to_radians().tan();
    let rng = Rng::new(SEED, 0);
    (0..HEIGHT)
        .into_par_iter()
        .flat_map_iter(|py| {
            (0..WIDTH).map(move |px| {
                let pixel = (py * WIDTH + px) as u32;
                let mut sum = [0.0f64; 3];
                for s in 0..SPP {
                    let mut dim = 0u32;
                    let mut u = || {
                        dim += 1;
                        rng.uniform_f64(pixel, s, dim)
                    };
                    let jx = (px as f64 + u()) / WIDTH as f64;
                    let jy = (py as f64 + u()) / HEIGHT as f64;
                    let a = (2.0 * jx - 1.0) * half;
                    let b = (1.0 - 2.0 * jy) * half;
                    let dir = (forward + right * a + up * b).normalized();
                    let l = cloud.radiance(camera, dir, &mut u);
                    for (acc, v) in sum.iter_mut().zip(l.values()) {
                        *acc += v;
                    }
                }
                // Radiance factor π L / (F₀ μ₀); F₀ = 1 and μ₀ is the sun's height.
                sum.map(|v| std::f64::consts::PI * v / (SPP as f64 * mu0))
            })
        })
        .collect()
}

fn cross(a: Vec3<f64>, b: Vec3<f64>) -> Vec3<f64> {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

fn write_ppm(path: &PathBuf, pixels: &[[f64; 3]]) -> std::io::Result<()> {
    let mut bytes = format!("P6\n{WIDTH} {HEIGHT}\n255\n").into_bytes();
    for p in pixels {
        for &v in p {
            let encoded = v.clamp(0.0, 1.0).powf(1.0 / 2.2);
            bytes.push((encoded * 255.0).round() as u8);
        }
    }
    let mut file = std::fs::File::create(path)?;
    file.write_all(&bytes)
}

fn main() {
    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("target")
        .join("cloudscape");
    std::fs::create_dir_all(&out_dir).expect("create output directory");

    let domain = Aabb::new(
        Vec3::new(-1500.0, -1500.0, 0.0),
        Vec3::new(1500.0, 1500.0, 1000.0),
    )
    .expect("domain");

    // Droplets: Mie optics at 550 nm for r_e = 10 µm, n = 1.33 (visible water, no absorption).
    let radius = Length::new(10.0e-6);
    let optics = droplet_optics(
        radius,
        Length::new(550.0e-9),
        ComplexIor::new(1.33, 0.0),
        4001,
    )
    .expect("droplet optics");
    // LWC = 0.3 g m⁻³ = 3e-4 kg m⁻³ at unit density.
    let sigma = extinction_from_water(3.0e-4, radius, optics.q_ext).expect("extinction");
    let reference =
        HomogeneousMedium::new([InverseLength::new(0.0); 3], [sigma; 3]).expect("medium");
    let phase = Phase::Tabulated(optics.phase.clone());

    let density = cumulus_density(
        &domain,
        Length::new(25.0),
        &CumulusShape {
            seed: SEED,
            base_cell: Length::new(400.0),
            octaves: 4,
            threshold: 0.45,
        },
    )
    .expect("cumulus density");

    let el = SUN_ELEVATION_DEG.to_radians();
    let camera = Vec3::new(0.0, -2600.0, 1900.0);
    let target = Vec3::new(0.0, 0.0, 300.0);
    let cases = [
        ("front_lit", Vec3::new(0.0, -el.cos(), el.sin())),
        ("back_lit", Vec3::new(0.0, el.cos(), el.sin())),
    ];
    for (name, sun_dir) in cases {
        let cloud = build(sun_dir, density.clone(), &reference, &phase, domain);
        let start = Instant::now();
        let pixels = render(&cloud, camera, target, sun_dir.z);
        let elapsed = start.elapsed().as_secs_f64();
        let path = out_dir.join(format!("cloudscape_{name}.ppm"));
        write_ppm(&path, &pixels).expect("write image");
        let mean: f64 = pixels.iter().map(|p| p[1]).sum::<f64>() / pixels.len() as f64;
        println!(
            "{name}: {} ({WIDTH}x{HEIGHT}, {SPP} spp, {elapsed:.1} s, mean green factor {mean:.3})",
            path.display()
        );
    }
}
