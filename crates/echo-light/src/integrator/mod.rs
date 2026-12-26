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
pub mod texture;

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

/// Random dimension of the strata keys of [`HeroStrata`], disjoint from the path's ranges.
const STRATUM_DIM: u32 = 1 << 23;
/// Dimension of the hero wavelength's position within its stratum (or the free draw).
const HERO_DIM: u32 = 2;

/// Hero-wavelength numbers of one pixel's samples (T-0107, PH-08-038).
///
/// Stratified: sample `s` gets `u = (k(s) + ξ_s) / spp`, where `k` is a random permutation of
/// `0..spp` (from the keys `ξ'_s`, sorted) and `ξ_s` is uniform. Each `u` is uniform on `[0, 1)`
/// with the same law as an independent draw, so the expectation is unchanged: the mean over the
/// strata of a function of `u` is the integral over `[0, 1)` of that function, and the permutation
/// does not change the set of samples' laws. Unstratified: `u = ξ_s`, the independent draw.
///
/// The permutation depends only on the seed, the pixel and `spp`, so it does not depend on the
/// thread count.
///
/// Terms: PH-08-038
#[derive(Debug, Clone)]
pub struct HeroStrata {
    spp: u32,
    /// Stratum of each sample, when stratified.
    order: Option<Vec<u32>>,
}

/// Reusable scratch buffers for [`HeroStrata::fill_scratch`], avoiding per-pixel allocations.
#[derive(Debug, Default, Clone)]
pub struct HeroStrataScratch {
    pairs: Vec<(f64, u32)>,
    order: Vec<u32>,
}

impl HeroStrataScratch {
    /// Creates empty scratch storage.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Populates the strata permutation for `pixel` and returns the hero-wavelength number for
    /// sample `s` via [`Self::uniform`].
    #[inline]
    pub fn prepare(&mut self, rng: &Rng, pixel: u32, spp: u32, stratified: bool) {
        if !stratified {
            self.order.clear();
            return;
        }
        let n = spp as usize;
        self.pairs.clear();
        self.pairs.reserve(n.saturating_sub(self.pairs.capacity()));
        for s in 0..spp {
            self.pairs.push((rng.uniform_f64(pixel, s, STRATUM_DIM), s));
        }
        self.pairs
            .sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        self.order.resize(n, 0);
        for (rank, &(_, s)) in self.pairs.iter().enumerate() {
            self.order[s as usize] = rank as u32;
        }
    }

    /// Hero-wavelength number of sample `s`, in `[0, 1)`.
    #[inline]
    pub fn uniform(&self, rng: &Rng, pixel: u32, s: u32, spp: u32) -> f64 {
        let xi = rng.uniform_f64(pixel, s, HERO_DIM);
        if self.order.is_empty() {
            xi
        } else {
            let u = (f64::from(self.order[s as usize]) + xi) / f64::from(spp);
            u.min(1.0 - f64::EPSILON / 2.0)
        }
    }
}

impl HeroStrata {
    /// Strata of the `spp` samples of `pixel`. `rng` is the stream of the samples.
    ///
    /// Terms: PH-08-038
    pub fn new(rng: &Rng, pixel: u32, spp: u32, stratified: bool) -> Self {
        let order = stratified.then(|| {
            let mut pairs: Vec<(f64, u32)> = (0..spp)
                .map(|s| (rng.uniform_f64(pixel, s, STRATUM_DIM), s))
                .collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut stratum = vec![0; spp as usize];
            for (rank, &(_, s)) in pairs.iter().enumerate() {
                stratum[s as usize] = rank as u32;
            }
            stratum
        });
        Self { spp, order }
    }

    /// Hero-wavelength number of sample `s`, in `[0, 1)`.
    ///
    /// Terms: PH-08-038
    #[inline]
    pub fn uniform(&self, rng: &Rng, pixel: u32, s: u32) -> f64 {
        let xi = rng.uniform_f64(pixel, s, HERO_DIM);
        match &self.order {
            None => xi,
            Some(order) => {
                let u = (f64::from(order[s as usize]) + xi) / f64::from(self.spp);
                // The largest value below one, in case the quotient rounds up.
                u.min(1.0 - f64::EPSILON / 2.0)
            }
        }
    }
}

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
    scratch: &mut HeroStrataScratch,
) -> [SpectralRadiance; HERO_WAVELENGTHS] {
    let mut sum = [SpectralRadiance::new(0.0); HERO_WAVELENGTHS];
    scratch.prepare(rng, pixel, spp, config.hero_stratified);
    for s in 0..spp {
        let jx = rng.uniform_f64(pixel, s, 0);
        let jy = rng.uniform_f64(pixel, s, 1);
        let u_hero = scratch.uniform(rng, pixel, s, spp);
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
    if threads == 1 {
        let mut scratch = HeroStrataScratch::new();
        for (index, slot) in out.iter_mut().enumerate() {
            *slot = render_pixel(
                scene,
                camera,
                width,
                height,
                index as u32,
                (index % width, index / width),
                spp,
                &rng,
                config,
                map,
                &mut scratch,
            );
        }
        return out;
    }

    const TILE: usize = 64;
    let work = std::sync::Mutex::new(out.chunks_mut(TILE).enumerate());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let rng = &rng;
            let work = &work;
            scope.spawn(move || {
                let mut scratch = HeroStrataScratch::new();
                loop {
                    let next = work.lock().expect("tile queue poisoned").next();
                    let Some((tile_idx, slice)) = next else {
                        break;
                    };
                    let base = tile_idx * TILE;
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
                            &mut scratch,
                        );
                    }
                }
            });
        }
    });
    out
}
