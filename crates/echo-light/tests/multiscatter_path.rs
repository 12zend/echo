//! Multiple-scattering microfacet BSDFs in the path tracer (T-0068, PH-08-084).
//!
//! Reference values do not use the path tracer's own sampling code:
//! - White furnace: a lossless rough interface (glass, with or without a water exterior) and a
//!   perfect reflector (conductor with `n = 0`, which has `|r| = 1` at every angle) under a
//!   uniform environment return the environment. Every path ends at the environment with
//!   throughput 1; the η² convention of the radiance makes the refraction factors telescope.
//! - Strategy agreement: next-event estimation of the Sun only, BSDF sampling only, and MIS
//!   estimate the same integral, so their means agree within the combined standard error.
//! - Wavelength carrying: a copper sphere with four wavelengths carried in one path equals
//!   four single-wavelength runs, one per wavelength (the walk of a conductor does not depend on
//!   the wavelength, only its Fresnel weights do).
//!
//! Statistics: each pixel (or path) is an independent estimate. The standard error comes from
//! the spread of the estimates. Every check is a 5σ test of the difference of two means, and
//! the relative standard error of the furnace image is asserted to be below 0.3 %.
//!
//! Terms: PH-08-084, PH-08-087, PH-08-038

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, SampledWavelengths, Spectrum};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Ray, Shape, Sphere};
use echo_light::integrator::{
    Camera, Material, PathConfig, Primitive, Scattering, Scene, SpectralSurface, SunDisk,
    SunSampling, render, trace_path,
};
use echo_optmat::bsdf::Bsdf;
use echo_optmat::bsdf::multiscatter::Multiscatter;
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;
use echo_optmat::metal::MetalIor;

const IMAGE: (usize, usize) = (16, 16);
const SEED: u64 = 0x5EED_0068;
/// Samples per pixel of the furnace images.
const SPP: u32 = 1024;
/// Paths per strategy in the Sun tests. The BSDF-only strategy hits the broadened Sun rarely, so
/// it needs many paths for the 5σ check to have power.
const PATHS: u32 = 1_000_000;
/// Acceptance of the furnace: relative standard error of the image mean.
const FURNACE_SE_REL: f64 = 3e-3;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

/// Spectrum flat over the sampled range.
fn flat(value: f64) -> Spectrum {
    Spectrum::new(&[(Length::new(360e-9), value), (Length::new(830e-9), value)]).unwrap()
}

/// Constant-index glass (no dispersion).
fn constant_index(n: f64) -> Glass {
    let b1 = n * n - 1.0;
    let text = format!(
        "name = \"const\"\n[sellmeier]\nB = [{b1}, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n"
    );
    Glass::from_toml_str(&text).expect("constant index")
}

/// Complex index of copper `(n, k)` on the sampled range, every 5 nm, from the Johnson &
/// Christy (1972) table of `echo-optmat` (the same table the CLI uses).
fn copper() -> (Spectrum, Spectrum) {
    let metal = MetalIor::load("Cu").expect("load Cu");
    let (mut n, mut k) = (Vec::new(), Vec::new());
    let mut nm = LAMBDA_MIN_NM;
    while nm <= LAMBDA_MAX_NM {
        let lambda = Length::new(nm * 1e-9);
        let ior = metal.ior_at(lambda).expect("Cu ior");
        n.push((lambda, ior.n));
        k.push((lambda, ior.k));
        nm += 5.0;
    }
    (Spectrum::new(&n).unwrap(), Spectrum::new(&k).unwrap())
}

/// Perfect reflector: `n = 0` gives `|r_s| = |r_p| = 1` at every angle (`ε = -k²`).
fn perfect_reflector_surface(alpha: f64) -> SpectralSurface {
    SpectralSurface::conductor(flat(0.0), flat(3.0), alpha)
}

/// Mean and standard error of the image, from the spread of the per-pixel means.
fn mean_and_std_error(image: &[[SpectralRadiance; 4]]) -> (f64, f64) {
    let pixel_means: Vec<f64> = image
        .iter()
        .map(|px| px.iter().map(|l| l.value()).sum::<f64>() / 4.0)
        .collect();
    let n = pixel_means.len() as f64;
    let mean = pixel_means.iter().sum::<f64>() / n;
    let var = pixel_means.iter().map(|m| (m - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Mean and standard error of a list of independent estimates.
fn stats(samples: &[f64]) -> (f64, f64) {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Asserts that two means agree within 5 combined standard errors.
fn assert_five_sigma(a: (f64, f64), b: (f64, f64), what: &str) {
    let (ma, sa) = a;
    let (mb, sb) = b;
    let sigma = (sa * sa + sb * sb).sqrt();
    let z = (ma - mb).abs() / sigma;
    println!("{what}: {ma:.6} ± {sa:.2e} vs {mb:.6} ± {sb:.2e}, |diff| / σ = {z:.2}");
    assert!(
        z <= 5.0,
        "{what}: {ma} vs {mb}, difference is {z:.2} σ (> 5 σ)"
    );
}

/// Unit sphere at the origin with `surface`, in a uniform environment, seen by a camera at
/// `z = -10` with a narrow field of view (the image is on the sphere).
fn sphere_furnace(surface: SpectralSurface, env: SpectralRadiance) -> (f64, f64) {
    let mut scene = Scene::new(env);
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::surface(surface),
    ));
    let camera = Camera::look_at(v(0.0, 0.0, -10.0), v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.12);
    let image = render(&scene, &camera, IMAGE, SPP, SEED, 2, &PathConfig::default());
    mean_and_std_error(&image)
}

/// The white-furnace check: the mean is the environment within 5σ and the standard error is
/// below `FURNACE_SE_REL` of it.
fn assert_furnace(name: &str, surface: SpectralSurface) {
    let env = SpectralRadiance::from_w_per_sr_m2_nm(1.0);
    let (mean, se) = sphere_furnace(surface, env);
    let expected = env.value();
    let rel = (mean - expected) / expected;
    println!(
        "{name}: mean {mean:.6}, relative standard error {:.3e}, deviation {rel:+.3e} ({:.2} σ)",
        se / expected,
        (mean - expected).abs() / se
    );
    assert!(
        se / expected <= FURNACE_SE_REL,
        "{name}: relative standard error {:e} above {FURNACE_SE_REL:e}",
        se / expected
    );
    assert!(
        (mean - expected).abs() <= 5.0 * se,
        "{name}: mean {mean} differs from {expected} by more than 5 σ (σ = {se:e})"
    );
}

#[test]
fn glass_furnace_rough_alpha_005() {
    let s = SpectralSurface::dielectric(constant_index(1.5), 0.05).unwrap();
    assert_furnace("glass n=1.5 alpha=0.05", s);
}

#[test]
fn glass_furnace_rough_alpha_020() {
    let s = SpectralSurface::dielectric(constant_index(1.5), 0.2).unwrap();
    assert_furnace("glass n=1.5 alpha=0.2", s);
}

#[test]
fn glass_furnace_rough_alpha_040() {
    let s = SpectralSurface::dielectric(constant_index(1.5), 0.4).unwrap();
    assert_furnace("glass n=1.5 alpha=0.4", s);
}

/// The index order of the multiple-scattering model follows the single-scattering convention
/// of `Bsdf::RoughDielectric` (`eta_i` on the side of the viewer for `front_face`, both for a
/// glass with a water exterior and in vacuum). The furnace cannot see this: a uniform
/// environment makes a lossless sphere look like 1 under any consistent inversion of the
/// indices, so this structural check is the one that detects a swapped order.
#[test]
fn multiscatter_index_order_follows_single_scattering_convention() {
    let lambda = Length::new(550e-9);
    let surfaces = [
        SpectralSurface::dielectric(constant_index(1.5), 0.2).unwrap(),
        SpectralSurface::dielectric_between(constant_index(1.5), Some(constant_index(1.33)), 0.2)
            .unwrap(),
    ];
    for surface in &surfaces {
        for front_face in [true, false] {
            let single = surface.bsdf_at(lambda, front_face);
            let multi = surface
                .multiscatter_at(lambda, front_face)
                .expect("rough multiple-scattering surface");
            let Bsdf::RoughDielectric {
                eta_i: s_i,
                eta_t: s_t,
                ..
            } = single
            else {
                panic!("rough dielectric expected");
            };
            let Multiscatter::Dielectric {
                eta_i: m_i,
                eta_t: m_t,
                ..
            } = multi
            else {
                panic!("dielectric model expected");
            };
            assert!(
                (m_i - s_i).abs() < 1e-12 && (m_t - s_t).abs() < 1e-12,
                "front_face={front_face}: multiscatter ({m_i}, {m_t}) vs single ({s_i}, {s_t})"
            );
        }
    }
}

/// Glass with water (`n = 1.33`) outside: the rays from the water side see the same sphere
/// with the indices of the water and glass exchanged.
#[test]
fn glass_in_water_furnace_rough() {
    let s =
        SpectralSurface::dielectric_between(constant_index(1.5), Some(constant_index(1.33)), 0.2)
            .unwrap();
    assert_furnace("glass n=1.5 in water 1.33, alpha=0.2", s);
}

#[test]
fn perfect_reflector_furnace_alpha_005() {
    assert_furnace("reflector alpha=0.05", perfect_reflector_surface(0.05));
}

#[test]
fn perfect_reflector_furnace_alpha_020() {
    assert_furnace("reflector alpha=0.2", perfect_reflector_surface(0.2));
}

#[test]
fn perfect_reflector_furnace_alpha_040() {
    assert_furnace("reflector alpha=0.4", perfect_reflector_surface(0.4));
}

/// Reports the single-scattering values of the same glass spheres for comparison (T-0068
/// acceptance). Not an acceptance check: the single-scattering model loses energy by design.
#[test]
fn single_scattering_glass_reference_is_reported() {
    let env = SpectralRadiance::from_w_per_sr_m2_nm(1.0);
    for alpha in [0.05, 0.2, 0.4] {
        let s = SpectralSurface::dielectric(constant_index(1.5), alpha)
            .unwrap()
            .with_scattering(Scattering::Single);
        let (mean, se) = sphere_furnace(s, env);
        println!(
            "single scattering glass alpha={alpha}: {:.4} (standard error {:.1e})",
            mean / env.value(),
            se / env.value()
        );
    }
}

/// Sun as a broadened disk centred on the mirror direction of the camera ray at the hit point
/// `(-0.5, 0, √3/2)` of the unit sphere: the view is `(0, 0, 1)`, so the mirror direction is
/// `(-√3/2, 0, 1/2)`. Both the Sun and the BSDF sample matter there (MIS weights are not
/// degenerate), and the direction is oblique (60° from the normal).
fn sun(half_angle: f64) -> SunDisk {
    SunDisk::new(
        sun_model(),
        constants(),
        v(-0.866_025_4, 0.0, 0.5).normalized(),
        half_angle,
    )
}

/// Default parameter set loaded from `params/` (constants and solar values).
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

fn constants() -> PlanckConstants {
    static C: std::sync::OnceLock<PlanckConstants> = std::sync::OnceLock::new();
    *C.get_or_init(|| PlanckConstants::from_params(params()).expect("planck constants"))
}

fn sun_model() -> SunModel {
    static S: std::sync::OnceLock<SunModel> = std::sync::OnceLock::new();
    *S.get_or_init(|| SunModel::from_params(params()).expect("sun model"))
}

/// Mean over `PATHS` paths of the channel average of one strategy. The hero offset is
/// stratified over the paths.
fn strategy_estimate(scene: &Scene, ray: Ray, config: &PathConfig, stream: u32) -> (f64, f64) {
    let rng = Rng::new(SEED, stream);
    let samples: Vec<f64> = (0..PATHS)
        .map(|s| {
            let u = (f64::from(s) + 0.5) / f64::from(PATHS);
            let waves = SampledWavelengths::<4>::sample_hero(u);
            let l = trace_path(scene, ray, &waves, &rng, 0, s, config);
            l.iter().map(|x| x.value()).sum::<f64>() / 4.0
        })
        .collect();
    stats(&samples)
}

/// Strategy agreement for one surface on a sphere lit by a broadened Sun from an oblique
/// direction. The camera ray hits the lit side.
fn sun_strategies_agree(name: &str, surface: SpectralSurface) {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::surface(surface),
    ));
    // A broad disk (0.4 rad): with a narrow one the MIS weight of the BSDF strategy is near zero
    // and the weights are insensitive to the density.
    scene.set_sun(sun(0.4));
    let ray = Ray::new(v(-0.5, 0.0, 6.0), v(0.0, 0.0, -1.0));
    let config = |sun_sampling| PathConfig {
        sun_sampling,
        ..PathConfig::default()
    };
    let nee = strategy_estimate(&scene, ray, &config(SunSampling::NeeOnly), 1);
    let bsdf = strategy_estimate(&scene, ray, &config(SunSampling::BsdfOnly), 2);
    let mis = strategy_estimate(&scene, ray, &config(SunSampling::Mis), 3);
    assert!(
        nee.0 > 0.0 && bsdf.0 > 0.0 && mis.0 > 0.0,
        "{name}: no signal"
    );
    assert_five_sigma(nee, bsdf, &format!("{name}: NEE vs BSDF"));
    assert_five_sigma(mis, bsdf, &format!("{name}: MIS vs BSDF"));
    assert_five_sigma(mis, nee, &format!("{name}: MIS vs NEE"));
}

#[test]
fn sun_strategies_agree_rough_copper() {
    let (n, k) = copper();
    sun_strategies_agree("copper alpha=0.4", SpectralSurface::conductor(n, k, 0.4));
}

#[test]
fn sun_strategies_agree_rough_glass() {
    let surface = SpectralSurface::dielectric(constant_index(1.5), 0.2).unwrap();
    sun_strategies_agree("glass n=1.5 alpha=0.2", surface);
}

/// Copper sphere under a spectrally flat environment. The four wavelengths carried in one
/// path give the same per-wavelength radiance as four separate single-wavelength runs.
#[test]
fn copper_four_wavelengths_match_single_wavelength_runs() {
    let (n, k) = copper();
    let mut scene = Scene::new(SpectralRadiance::from_w_per_sr_m2_nm(1.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::surface(SpectralSurface::conductor(n, k, 0.4)),
    ));
    let ray = Ray::new(v(0.0, 0.0, -5.0), v(0.0, 0.0, 1.0));
    let config = PathConfig::default();

    // Four wavelengths carried together, one hero offset fixed for every path.
    let waves4 = SampledWavelengths::<4>::sample_hero(0.37);
    let nm4 = waves4.nm();
    let rng = Rng::new(SEED, 4);
    let mut per_channel: [Vec<f64>; 4] = Default::default();
    for s in 0..PATHS {
        let l = trace_path(&scene, ray, &waves4, &rng, 0, s, &config);
        for (c, x) in per_channel.iter_mut().zip(l) {
            c.push(x.value());
        }
    }
    let carried: Vec<(f64, f64)> = per_channel.iter().map(|c| stats(c)).collect();

    // One wavelength per run, at the same wavelength as the carried channel.
    let mut means = Vec::new();
    for c in 0..4 {
        // `sample_hero(u)` puts the hero at `LAMBDA_MIN_NM + u · range`.
        let u = (nm4[c] - LAMBDA_MIN_NM) / (LAMBDA_MAX_NM - LAMBDA_MIN_NM);
        let waves1 = SampledWavelengths::<1>::sample_hero(u);
        let rng1 = Rng::new(SEED, 5 + c as u32);
        let samples: Vec<f64> = (0..PATHS)
            .map(|s| trace_path(&scene, ray, &waves1, &rng1, 0, s, &config)[0].value())
            .collect();
        let single = stats(&samples);
        assert_five_sigma(
            carried[c],
            single,
            &format!("copper at {:.1} nm: 4 carried vs 1 run", nm4[c]),
        );
        means.push(single.0);
    }
    // The copper reflectance varies across the range, so the agreement above is not trivial.
    let hi = means.iter().cloned().fold(f64::MIN, f64::max);
    let lo = means.iter().cloned().fold(f64::MAX, f64::min);
    assert!(hi / lo > 1.1, "copper channels too similar: {lo} .. {hi}");
}
