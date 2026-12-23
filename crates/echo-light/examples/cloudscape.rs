//! Renders isolated cumulus-like clouds as binary PPM files in `target/cloudscape/` of this checkout.
//!
//! Scene. A procedural cloud of liquid water, an ellipsoidal body of semi-axes 600 × 600 × 400 m
//! centred at 900 m, with its base at 500 m above a Lambertian ground (reflectance 0.2) that casts
//! shadows. The droplets have a gamma size distribution (effective radius 10 µm, effective variance
//! 0.1), averaged over sizes at three wavelengths (450, 550 and 650 nm), each with its own phase
//! table and extinction. The liquid water content is 0.3 g m⁻³ at unit density. The camera is 3.5 km
//! away horizontally and 0.5 km high, looking at the cloud centre with a half field of view of 14°.
//! The sky is a placeholder: a uniform radiance (not a physical sky). Air between the cloud and the
//! observer is not scattering (not yet modelled).
//!
//! Output. The radiance factor `π L / (F₀ μ₀)`, which is 1 for a white Lambertian surface under the
//! sun, with the display transform `v^(1/2.2)`. The exposure is fixed by `F₀ = 1`.
//!
//! Statistics printed. Two independent groups of samples give a per-pixel standard error `|A − B|/2`
//! (the image is their mean). The mean of the radiance factor over the cloud silhouette (the pixels
//! whose camera ray hits the body) is printed for comparison with the plane-parallel reference.
//!
//! Run with `RAYON_NUM_THREADS=4 cargo run --release -p echo-light --example cloudscape`.
//!
//! Noise: bright single pixels remain even at thousands of samples. They come from paths that happen
//! to point within a degree or two of the sun, where the forward peak of the droplets is of the order
//! of 1000. Nothing is clamped, so the mean is unbiased.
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
use echo_light::cloudscape::population::gamma_population;
use echo_light::cloudscape::{Cloudscape, LateralBoundary, Phase, Setup, Sky, Sun};
use echo_light::volume::HomogeneousMedium;
use echo_light::volume::heterogeneous::{Aabb, HeterogeneousMedium};
use echo_optmat::fresnel::ComplexIor;
use rayon::prelude::*;

const WIDTH: usize = 240;
const HEIGHT: usize = 200;
/// Samples per pixel, split into two independent groups of `SPP / 2`.
const SPP: u32 = 3072;
const SEED: u64 = 0x0223_C10D;
const SUN_ELEVATION_DEG: f64 = 35.0;
/// Angular radius of the solar disk (about 0.27°).
const SUN_RADIUS_RAD: f64 = 4.65e-3;
const GROUND_ALBEDO: f64 = 0.2;
/// Liquid water content at unit density, kg m⁻³ (0.3 g m⁻³).
const LWC: f64 = 3.0e-4;
const R_EFF: f64 = 10.0e-6;
const V_EFF: f64 = 0.1;
const WAVELENGTHS_NM: [f64; 3] = [450.0, 550.0, 650.0];
const CLOUD_CENTER: Vec3<f64> = Vec3 {
    x: 0.0,
    y: 0.0,
    z: 800.0,
};
const CLOUD_RADII: Vec3<f64> = Vec3 {
    x: 850.0,
    y: 850.0,
    z: 700.0,
};
const CAMERA_HALF_FOV_DEG: f64 = 14.0;

/// Placeholder sky (not physical), dimmed so that it does not clip the frame.
fn sky() -> Sky<3> {
    Box::new(|_| SampledSpectrum::new([0.030, 0.036, 0.045]))
}

fn cross(a: Vec3<f64>, b: Vec3<f64>) -> Vec3<f64> {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

/// Whether the ray `o + t d` (t ≥ 0) meets the cloud body ellipsoid.
fn hits_body(o: Vec3<f64>, d: Vec3<f64>) -> bool {
    let oc = Vec3::new(
        (o.x - CLOUD_CENTER.x) / CLOUD_RADII.x,
        (o.y - CLOUD_CENTER.y) / CLOUD_RADII.y,
        (o.z - CLOUD_CENTER.z) / CLOUD_RADII.z,
    );
    let dc = Vec3::new(
        d.x / CLOUD_RADII.x,
        d.y / CLOUD_RADII.y,
        d.z / CLOUD_RADII.z,
    );
    let a = dc.dot(dc);
    let b = 2.0 * oc.dot(dc);
    let c = oc.dot(oc) - 1.0;
    b * b - 4.0 * a * c >= 0.0
}

/// Per-pixel mean radiance factor of `group` (0 or 1) of the samples, for each pixel.
fn render_group(
    cloud: &Cloudscape<3>,
    camera: Vec3<f64>,
    target: Vec3<f64>,
    mu0: f64,
    group: u32,
) -> Vec<[f64; 3]> {
    let forward = (target - camera).normalized();
    let right = cross(forward, Vec3::new(0.0, 0.0, 1.0)).normalized();
    let up = cross(right, forward).normalized();
    let half = CAMERA_HALF_FOV_DEG.to_radians().tan();
    let rng = Rng::new(SEED, 0);
    let per_group = SPP / 2;
    (0..HEIGHT)
        .into_par_iter()
        .flat_map_iter(|py| {
            (0..WIDTH).map(move |px| {
                let pixel = (py * WIDTH + px) as u32;
                let mut sum = [0.0f64; 3];
                for s in 0..per_group {
                    // Interleaved sample indices: group 0 takes the even ones, group 1 the odd ones.
                    let index = 2 * s + group;
                    let mut dim = 0u32;
                    let mut u = || {
                        dim += 1;
                        rng.uniform_f64(pixel, index, dim)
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
                sum.map(|v| std::f64::consts::PI * v / (per_group as f64 * mu0))
            })
        })
        .collect()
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
        Vec3::new(1500.0, 1500.0, 1500.0),
    )
    .expect("domain");
    let radius_eff = Length::new(R_EFF);

    // Size-averaged Mie optics per wavelength.
    let mut sigma = [0.0; 3];
    let mut albedo = [0.0; 3];
    let phases: [Phase; 3] = std::array::from_fn(|i| {
        let optics = gamma_population(
            radius_eff,
            V_EFF,
            Length::new(WAVELENGTHS_NM[i] * 1e-9),
            ComplexIor::new(1.33, 0.0),
            40,
            1500,
        )
        .expect("population optics");
        sigma[i] = LWC * optics.extinction_per_lwc;
        albedo[i] = optics.albedo;
        println!(
            "λ {} nm: σ_t {:.4} m⁻¹, albedo {:.6}, asymmetry {:.4}",
            WAVELENGTHS_NM[i], sigma[i], optics.albedo, optics.asymmetry
        );
        Phase::Tabulated(optics.phase)
    });
    // One phase table (550 nm) for the three wavelengths. The tables differ little (asymmetry 0.865 to
    // 0.867), but over the tens of scatterings of a thick cloud the small ratios multiply and leave
    // each path with the weight of a single wavelength, which shows as coloured noise. The extinction
    // stays per wavelength. The tiny spectral difference of the phase is lost in this picture.
    let phases: [Phase; 3] = std::array::from_fn(|_| phases[1].clone());
    let reference = HomogeneousMedium::new(
        std::array::from_fn(|i| InverseLength::new(sigma[i] * (1.0 - albedo[i]))),
        std::array::from_fn(|i| InverseLength::new(sigma[i] * albedo[i])),
    )
    .expect("medium");

    let density = cumulus_density(
        &domain,
        Length::new(20.0),
        &CumulusShape {
            seed: SEED,
            base_cell: Length::new(250.0),
            octaves: 4,
            threshold: 0.12,
            softness: 0.2,
            body_center: CLOUD_CENTER,
            body_radii: CLOUD_RADII,
            rim: 0.3,
            billow: 0.9,
            base_height: 600.0,
        },
    )
    .expect("cumulus density");

    // Optical depth through the centre, vertically (the green channel).
    let medium = HeterogeneousMedium::new(&reference, density.clone(), domain, Length::new(100.0))
        .expect("medium");
    let dz = 0.5;
    let mut column = 0.0;
    let mut z = dz / 2.0;
    while z < 1500.0 {
        column += medium.density_at(Vec3::new(0.0, 0.0, z)) * dz;
        z += dz;
    }
    println!(
        "vertical optical depth at the centre (green): {:.2}",
        column * sigma[1]
    );

    let el = SUN_ELEVATION_DEG.to_radians();
    let camera = Vec3::new(0.0, -3500.0, 500.0);
    let target = CLOUD_CENTER;
    let mu_front = el.sin();
    let cases = [
        // Sun behind the observer (front-lit).
        ("front", Vec3::new(0.0, -el.cos(), el.sin())),
        // Sun from the side.
        ("side", Vec3::new(el.cos(), 0.0, el.sin())),
    ];
    for (name, sun_dir) in cases {
        let sun = Sun {
            direction: sun_dir,
            angular_radius: SUN_RADIUS_RAD,
            irradiance: SampledSpectrum::splat(1.0),
        };
        let cloud = Cloudscape::new(
            &reference,
            density.clone(),
            domain,
            Length::new(100.0),
            Setup {
                lateral: LateralBoundary::Open,
                ground_albedo: GROUND_ALBEDO,
                sun,
                phases: phases.clone(),
            },
            sky(),
        )
        .expect("valid cloudscape");
        let mu0 = sun_dir.z;
        let start = Instant::now();
        let a = render_group(&cloud, camera, target, mu0, 0);
        let b = render_group(&cloud, camera, target, mu0, 1);
        let elapsed = start.elapsed().as_secs_f64();
        let image: Vec<[f64; 3]> = a
            .iter()
            .zip(&b)
            .map(|(p, q)| std::array::from_fn(|c| 0.5 * (p[c] + q[c])))
            .collect();

        // Per-pixel standard error of the mean of the two groups: |A − B| / 2 (green channel).
        let se: Vec<f64> = a
            .iter()
            .zip(&b)
            .map(|(p, q)| 0.5 * (p[1] - q[1]).abs())
            .collect();
        let mean_se = se.iter().sum::<f64>() / se.len() as f64;
        let mean_value = image.iter().map(|p| p[1]).sum::<f64>() / image.len() as f64;
        let max_value = image.iter().map(|p| p[1]).fold(0.0, f64::max);

        // Silhouette: pixels whose camera ray hits the body.
        let forward = (target - camera).normalized();
        let right = cross(forward, Vec3::new(0.0, 0.0, 1.0)).normalized();
        let up = cross(right, forward).normalized();
        let half = CAMERA_HALF_FOV_DEG.to_radians().tan();
        let mut silhouette = Vec::new();
        for py in 0..HEIGHT {
            for px in 0..WIDTH {
                let jx = (px as f64 + 0.5) / WIDTH as f64;
                let jy = (py as f64 + 0.5) / HEIGHT as f64;
                let dir =
                    (forward + right * ((2.0 * jx - 1.0) * half) + up * ((1.0 - 2.0 * jy) * half))
                        .normalized();
                if hits_body(camera, dir) {
                    silhouette.push(image[py * WIDTH + px][1]);
                }
            }
        }
        let sil_mean = silhouette.iter().sum::<f64>() / silhouette.len().max(1) as f64;
        silhouette.sort_by(|x, y| y.partial_cmp(x).expect("finite"));
        let top_quarter = &silhouette[..silhouette.len() / 4];
        let top_mean = top_quarter.iter().sum::<f64>() / top_quarter.len().max(1) as f64;

        let path = out_dir.join(format!("cloudscape_{name}.ppm"));
        write_ppm(&path, &image).expect("write image");
        println!(
            "{name}: {} ({WIDTH}x{HEIGHT}, {SPP} spp in 2 groups, {elapsed:.1} s)",
            path.display()
        );
        println!(
            "  green factor: image mean {mean_value:.4}, max {max_value:.3}; per-pixel SE mean {mean_se:.4} (relative {:.3})",
            mean_se / mean_value
        );
        println!(
            "  silhouette ({} px): mean {sil_mean:.4}, brightest quarter mean {top_mean:.4}; μ₀ {mu_front:.3}",
            silhouette.len()
        );
    }
}
