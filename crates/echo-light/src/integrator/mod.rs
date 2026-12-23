//! `integrator`: reference unidirectional path tracer (CPU, `f64`) and image rendering.
//!
//! Terms: PH-08-007, PH-08-085, PH-08-001, PH-08-002, PH-08-038, PH-08-087

mod camera;
pub mod caustic_map;
mod environment;
pub mod light;
mod lobe;
pub mod manifold;
mod path;
pub mod polarized;
mod scene;
mod sun;
mod surface;

pub use camera::Camera;
pub use caustic_map::{CausticMap, CausticMapConfig, build_caustic_map};
pub use environment::EnvironmentMap;
pub use path::{ManifoldConfig, PathConfig, SunSampling, trace_path, trace_path_mapped};
pub use scene::{ClipHalfSpace, Material, Portal, Primitive, PrimitiveShape, Scene};
pub use sun::{SunDisk, SunSample, angular_radius};
pub use surface::{Scattering, SpectralSurface};

use echo_core::rng::Rng;
use echo_core::spectral::SampledWavelengths;
use echo_core::units::SpectralRadiance;

/// Number of hero wavelengths carried by each path.
pub const HERO_WAVELENGTHS: usize = 4;

/// Random stream reserved for the path tracer (independent of other consumers of a seed).
const STREAM_PATH: u32 = 1;

/// Estimates the radiance of one pixel with `spp` samples.
///
/// Terms: PH-08-038
#[allow(clippy::too_many_arguments)]
fn render_pixel(
    scene: &Scene,
    camera: &Camera,
    width: usize,
    height: usize,
    pixel: u32,
    (x, y): (usize, usize),
    spp: u32,
    rng: &Rng,
    config: &PathConfig,
    map: Option<&CausticMap>,
) -> [SpectralRadiance; HERO_WAVELENGTHS] {
    let mut sum = [SpectralRadiance::new(0.0); HERO_WAVELENGTHS];
    for s in 0..spp {
        let jx = rng.uniform_f64(pixel, s, 0);
        let jy = rng.uniform_f64(pixel, s, 1);
        let u_hero = rng.uniform_f64(pixel, s, 2);
        let wavelengths = SampledWavelengths::<HERO_WAVELENGTHS>::sample_hero(u_hero);
        let ray = camera.primary_ray(x as f64 + jx, y as f64 + jy, width, height);
        let l = trace_path_mapped(scene, ray, &wavelengths, rng, pixel, s, config, map);
        for (acc, v) in sum.iter_mut().zip(l) {
            *acc += v;
        }
    }
    let inv = 1.0 / f64::from(spp);
    sum.map(|v| v * inv)
}

/// Renders a `width x height` image, row-major, with `spp` samples per pixel.
///
/// The result does not depend on `threads`: each pixel draws from counter-based random
/// numbers keyed by its index, so the work split is irrelevant (AGENTS.md §1.6). Threads
/// come from `std::thread::scope`.
///
/// Terms: PH-08-001, PH-08-085
pub fn render(
    scene: &Scene,
    camera: &Camera,
    size: (usize, usize),
    spp: u32,
    seed: u64,
    threads: usize,
    config: &PathConfig,
) -> Vec<[SpectralRadiance; HERO_WAVELENGTHS]> {
    render_mapped(scene, camera, size, spp, seed, threads, config, None)
}

/// [`render`] with the caustic irradiance map (T-0101). `None` is the path tracer alone.
///
/// Terms: PH-08-001, PH-08-051
#[allow(clippy::too_many_arguments)]
pub fn render_mapped(
    scene: &Scene,
    camera: &Camera,
    (width, height): (usize, usize),
    spp: u32,
    seed: u64,
    threads: usize,
    config: &PathConfig,
    map: Option<&CausticMap>,
) -> Vec<[SpectralRadiance; HERO_WAVELENGTHS]> {
    assert!(width > 0 && height > 0, "image must be non-empty");
    assert!(spp > 0, "spp must be positive");
    let rng = Rng::new(seed, STREAM_PATH);
    let total = width * height;
    let mut out = vec![[SpectralRadiance::new(0.0); HERO_WAVELENGTHS]; total];
    let threads = threads.clamp(1, total);
    let chunk = total.div_ceil(threads);

    std::thread::scope(|scope| {
        for (chunk_index, slice) in out.chunks_mut(chunk).enumerate() {
            let rng = &rng;
            scope.spawn(move || {
                let base = chunk_index * chunk;
                for (offset, slot) in slice.iter_mut().enumerate() {
                    let index = base + offset;
                    *slot = render_pixel(
                        scene,
                        camera,
                        width,
                        height,
                        index as u32,
                        (index % width, index / width),
                        spp,
                        rng,
                        config,
                        map,
                    );
                }
            });
        }
    });
    out
}
