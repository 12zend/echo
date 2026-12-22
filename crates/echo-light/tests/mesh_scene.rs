//! Scene-level checks for the path tracers (T-0064).
//!
//! Exterior media of dielectric surfaces (item 5, PH-08-093): a ray that leaves a surface from
//! inside continues in the surface's exterior medium, not in the ambient medium.
//!
//! The reference values are closed forms of Beer–Lambert transmittance along the chord of a
//! ray through two concentric spheres. All interfaces have index 1 on both sides, so the rays
//! go straight and the Fresnel terms vanish; only the medium bookkeeping is tested.
//!
//! Terms: PH-08-093, PH-08-008

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledWavelengths, Spectrum};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Mesh, Ray, Shape, Sphere, icosphere};
use echo_light::integrator::polarized::trace_path_polarized;
use echo_light::integrator::{Material, PathConfig, Primitive, Scene, SpectralSurface, trace_path};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

/// Constant-index material `n` (no dispersion). Its Sellmeier term is zero, so the index is
/// exactly `n` at every wavelength.
fn constant_index(n: f64) -> Glass {
    let b1 = n * n - 1.0;
    let text = format!(
        "name = \"const\"\n[sellmeier]\nB = [{b1}, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n"
    );
    Glass::from_toml_str(&text).expect("constant glass")
}

/// Spectrally flat coefficient (m⁻¹) over the sampled range.
fn flat(value: f64) -> Spectrum {
    let pts: Vec<(Length, f64)> = [360.0, 830.0]
        .iter()
        .map(|&nm| (Length::new(nm * 1e-9), value))
        .collect();
    Spectrum::new(&pts).expect("flat spectrum")
}

/// Absorbing medium with coefficient `sigma_a` (m⁻¹) and no scattering.
fn absorber(sigma_a: f64) -> MediumSpec {
    MediumSpec::new(flat(sigma_a), flat(0.0), 0.0).expect("absorbing medium")
}

const SIGMA_A: f64 = 0.5; // medium inside the inner sphere, m⁻¹
const SIGMA_B: f64 = 0.2; // medium in the shell between the spheres, m⁻¹

/// Outer sphere (radius 2 m): interior B, exterior vacuum. Inner sphere (radius 1 m): interior A,
/// exterior B. Both interfaces have index 1 on both sides.
fn nested_scene(inner_exterior: Option<MediumSpec>) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 2.0)),
        Material::surface(
            SpectralSurface::dielectric_between(constant_index(1.0), None, 0.0).expect("range"),
        )
        .with_interior(absorber(SIGMA_B)),
    ));
    let mut inner = Material::surface(
        SpectralSurface::dielectric_between(constant_index(1.0), Some(constant_index(1.0)), 0.0)
            .expect("range"),
    )
    .with_interior(absorber(SIGMA_A));
    if let Some(medium) = inner_exterior {
        inner = inner.with_exterior(medium);
    }
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        inner,
    ));
    scene
}

/// Ray from outside the outer sphere through its centre: 4 boundary crossings (enter B, enter
/// A, leave A into the shell, leave the shell into vacuum). The chord lengths are 1 m of shell,
/// 2 m of A and 1 m of shell.
fn centre_ray() -> Ray {
    Ray::new(v(0.0, 0.0, -5.0), v(0.0, 0.0, 1.0))
}

/// Mean and standard error of the samples.
fn mean_and_error(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Closed form: shell (1 m in front, 1 m behind the inner sphere, both in B) and A (2 m).
fn expected_transmittance() -> f64 {
    (-(2.0 * SIGMA_B) - 2.0 * SIGMA_A).exp()
}

/// A ray that leaves the inner sphere from inside must be attenuated by the exterior medium.
///
/// Terms: PH-08-093
#[test]
fn leaving_a_surface_enters_its_exterior_medium() {
    const N: u32 = 40_000;
    const SIGMA_LIMIT: f64 = 5.0;
    let scene = nested_scene(Some(absorber(SIGMA_B)));
    let config = PathConfig::default();
    let rng = Rng::new(0x0064_0005, 1);
    let mut values = Vec::with_capacity(N as usize);
    for i in 0..N {
        let u = rng.uniform_f64(i, 0, 0);
        let waves = SampledWavelengths::<4>::sample_hero(u);
        let l = trace_path(&scene, centre_ray(), &waves, &rng, i, 0, &config);
        values.push(l.iter().map(|x| x.value()).sum::<f64>() / 4.0);
    }
    let (mean, err) = mean_and_error(&values);
    let expected = expected_transmittance();
    eprintln!(
        "exterior: mean {mean:.5} ± {err:.1e}, expected {expected:.5}, |Δ|/σ = {:.2}",
        (mean - expected).abs() / err
    );
    assert!(
        (mean - expected).abs() <= SIGMA_LIMIT * err,
        "transmittance {mean} differs from the closed form {expected} by more than {SIGMA_LIMIT} σ"
    );
}

/// The polarized path tracer must apply the same medium bookkeeping: its intensity S0 agrees
/// with the closed form (the interfaces are index-matched, so no polarization is created).
///
/// Terms: PH-08-093, PH-08-008
#[test]
fn polarized_path_leaves_a_surface_into_its_exterior_medium() {
    const N: u32 = 20_000;
    const SIGMA_LIMIT: f64 = 5.0;
    let scene = nested_scene(Some(absorber(SIGMA_B)));
    let config = PathConfig::default();
    let rng = Rng::new(0x0064_0006, 1);
    let mut values = Vec::with_capacity(N as usize);
    for i in 0..N {
        let u = rng.uniform_f64(i, 0, 0);
        let waves = SampledWavelengths::<4>::sample_hero(u);
        let st = trace_path_polarized(
            &scene,
            centre_ray(),
            &waves,
            &rng,
            i,
            0,
            &config,
            v(1.0, 0.0, 0.0),
        );
        values.push(st.iter().map(|s| s.s[0]).sum::<f64>() / 4.0);
    }
    let (mean, err) = mean_and_error(&values);
    let expected = expected_transmittance();
    assert!(
        (mean - expected).abs() <= SIGMA_LIMIT * err,
        "polarized S0 {mean} differs from the closed form {expected} by more than {SIGMA_LIMIT} σ (σ = {err:.1e})"
    );
}

/// The refraction angle at an air-to-water surface, with the IAPWS index, agrees with Snell law
/// evaluated with the index from the formula itself (1e-12).
///
/// Terms: PH-08-008, PH-08-038
#[test]
fn water_surface_refracts_by_snell_law_with_iapws_index() {
    use echo_core::units::{Density, Temperature};
    use echo_optmat::bsdf::Bsdf;
    use echo_optmat::transparent::WaterOptics;

    let water = WaterOptics::load().expect("water data");
    let t = Temperature::new(293.15);
    let rho = Density::new(998.2);
    let glass = water.glass_at(t, rho).expect("endorsed state");
    let surface = SpectralSurface::dielectric(glass, 0.0).expect("range");
    let lambda = Length::new(550.0e-9);
    // Independent index: the formula itself, not the surface.
    let n_water = water.optical_constants_at(lambda, t, rho).expect("range").n;
    // Arriving from air (front face), transmitting into water. The lobe is chosen by u[2]: a
    // value above the Fresnel reflectance (about 2 % at normal incidence) selects refraction.
    for deg in [5.0_f64, 30.0, 60.0, 80.0] {
        let theta = deg.to_radians();
        let wo = v(theta.sin(), 0.0, theta.cos());
        let bsdf: Bsdf = surface.bsdf_at(lambda, true);
        let sample = bsdf.sample(wo, [0.0, 0.0, 0.5]).expect("transmitted lobe");
        assert!(
            sample.wi.z < 0.0,
            "{deg} deg: the transmitted lobe goes into the water"
        );
        let sin_t = (sample.wi.x * sample.wi.x + sample.wi.y * sample.wi.y).sqrt();
        let expected = theta.sin() / n_water;
        assert!(
            (sin_t - expected).abs() <= 1e-12,
            "{deg} deg: sin theta_t = {sin_t}, Snell gives {expected}"
        );
    }
}

/// Closed icosphere of radius 1 m with a smooth dielectric of the given index (no dispersion).
fn glass_mesh_scene(subdivisions: u32, index: f64) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    let mesh = icosphere(1.0, subdivisions).expect("icosphere");
    scene.push(Primitive::new(
        Mesh::new(mesh),
        Material::surface(SpectralSurface::dielectric(constant_index(index), 0.0).expect("range")),
    ));
    scene
}

/// Unit direction from two uniform numbers (uniform on the sphere).
fn sphere_dir(u1: f64, u2: f64) -> Vec3<f64> {
    let z = 2.0 * u1 - 1.0;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = 2.0 * std::f64::consts::PI * u2;
    v(r * phi.cos(), r * phi.sin(), z)
}

/// White furnace of a closed mesh of glass: a lossless interface system under a uniform
/// environment returns the environment radiance (1) for a ray from outside (even number of
/// boundary crossings). A ray from inside crosses the boundary once, and the radiance grows by
/// the factor `n^2` (the invariant is `L / n^2`, so the radiance seen from inside a denser medium
/// is `n^2` times the outside radiance). This odd case checks the `eta^2` factor.
///
/// Terms: PH-08-002, PH-08-008, PH-08-009
#[test]
fn closed_glass_mesh_is_a_white_furnace_from_outside_and_inside() {
    const N: u32 = 20_000;
    const SIGMA_LIMIT: f64 = 5.0;
    let index = 1.5_f64;
    let scene = glass_mesh_scene(3, index);
    let config = PathConfig {
        max_depth: 4096,
        ..PathConfig::default()
    };
    let rng = Rng::new(0x0064_0101, 3);
    for inside in [false, true] {
        let mut values = Vec::with_capacity(N as usize);
        for i in 0..N {
            let dir = sphere_dir(rng.uniform_f64(i, 1, 0), rng.uniform_f64(i, 1, 1));
            let ray = if inside {
                // A ray from the centre: one boundary crossing, to the outside.
                Ray::new(v(0.0, 0.0, 0.0), dir)
            } else {
                // A ray from a point outside the sphere, aimed at the disk of radius 0.9.
                let start = v(0.0, 0.0, -5.0);
                let aim = v(0.9 * dir.x, 0.9 * dir.y, 0.0);
                Ray::new(start, aim - start)
            };
            let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(i, 1, 2));
            let l = trace_path(&scene, ray, &waves, &rng, i, 0, &config);
            values.push(l.iter().map(|x| x.value()).sum::<f64>() / 4.0);
        }
        let (mean, err) = mean_and_error(&values);
        // Outside: 1. Inside: n^2 (one crossing, L / n^2 invariant).
        let expected = if inside { index * index } else { 1.0 };
        eprintln!(
            "mesh furnace (inside = {inside}): mean {mean:.6} ± {err:.1e}, expected {expected}, |mean - expected|/σ = {:.2}",
            (mean - expected).abs() / err
        );
        assert!(
            (mean - expected).abs() <= SIGMA_LIMIT * err + 1e-12,
            "inside = {inside}: furnace mean {mean} differs from {expected} by more than {SIGMA_LIMIT} σ"
        );
    }
}

/// The mesh intersection converges to the analytic sphere: the largest error of the hit
/// distance over random rays falls at least by a factor 8 from subdivision 2 to 5 (second order
/// in the chord length, as the icosphere vertices lie on the sphere).
///
/// Terms: PH-08-002
#[test]
fn icosphere_hits_converge_to_the_analytic_sphere() {
    let analytic = Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0));
    let rng = Rng::new(0x0064_0102, 3);
    let rays: Vec<Ray> = (0..2_000)
        .map(|i| {
            let origin = v(0.0, 0.0, -3.0);
            // Uniform on a disk of radius 0.8 m, so that every ray hits the unit sphere.
            let r = 0.8 * rng.uniform_f64(i, 2, 0).sqrt();
            let phi = 2.0 * std::f64::consts::PI * rng.uniform_f64(i, 2, 1);
            let aim = v(r * phi.cos(), r * phi.sin(), 0.0);
            Ray::new(origin, aim - origin)
        })
        .collect();
    let mut worst = Vec::new();
    for subdivisions in [2_u32, 5] {
        let mesh = Mesh::new(icosphere(1.0, subdivisions).expect("icosphere"));
        let mut max_err = 0.0_f64;
        for ray in &rays {
            let t_exact = analytic.intersect(ray).expect("hit").t;
            let t_mesh = mesh.intersect(ray).expect("hit").hit.t;
            max_err = max_err.max((t_mesh - t_exact).abs());
        }
        eprintln!("subdivisions {subdivisions}: max |Δt| = {max_err:.3e} m");
        worst.push(max_err);
    }
    assert!(
        worst[1] * 8.0 <= worst[0],
        "error did not fall by a factor 8: {:?}",
        worst
    );
}

/// Linear ramp environment `0.2` at 360 nm to `0.8` at 830 nm, evaluated by hand (not by
/// `Spectrum::eval`): the reference for the escape radiance of each wavelength.
fn ramp_environment(lambda: Length) -> f64 {
    let nm = lambda.value() * 1e9;
    0.2 + 0.6 * (nm - 360.0) / (830.0 - 360.0)
}

fn ramp_spectrum() -> Spectrum {
    let pts = [(360.0, 0.2), (830.0, 0.8)];
    let points: Vec<(Length, f64)> = pts
        .iter()
        .map(|&(nm, value)| (Length::new(nm * 1e-9), value))
        .collect();
    Spectrum::new(&points).expect("ramp spectrum")
}

/// A ray that escapes returns the environment at each of its hero wavelengths, for the scalar
/// and the polarized path tracer, and a convex diffuse sphere of albedo 1 (which sends every
/// ray to the environment after one bounce) returns it too.
///
/// Terms: PH-08-001, PH-08-085
#[test]
fn spectral_environment_is_seen_per_wavelength() {
    let mut empty = Scene::new(SpectralRadiance::new(1.0));
    empty.set_environment(ramp_spectrum());
    let mut sphere = Scene::new(SpectralRadiance::new(1.0));
    sphere.set_environment(ramp_spectrum());
    sphere.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::lambertian(flat(1.0)),
    ));
    let config = PathConfig::default();
    let rng = Rng::new(0x0064_0201, 5);
    let ray = Ray::new(v(0.0, 0.0, -5.0), v(0.0, 0.0, 1.0));
    for i in 0..8_u32 {
        let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(i, 0, 0));
        let lambdas: [Length; 4] = waves.wavelengths();
        let escaped = trace_path(&empty, ray, &waves, &rng, i, 0, &config);
        for (k, lambda) in lambdas.iter().enumerate() {
            let expected = ramp_environment(*lambda);
            assert!(
                (escaped[k].value() - expected).abs() <= 1e-12,
                "escape at {} nm: {} vs {expected}",
                lambda.value() * 1e9,
                escaped[k].value()
            );
        }
        // The sphere (diffuse, albedo 1) hit from outside: the ray leaves to the environment.
        let through_sphere = trace_path(&sphere, ray, &waves, &rng, i, 0, &config);
        for (k, lambda) in lambdas.iter().enumerate() {
            let expected = ramp_environment(*lambda);
            assert!(
                (through_sphere[k].value() - expected).abs() <= 1e-12,
                "sphere at {} nm: {} vs {expected}",
                lambda.value() * 1e9,
                through_sphere[k].value()
            );
        }
        let st = trace_path_polarized(&empty, ray, &waves, &rng, i, 0, &config, v(1.0, 0.0, 0.0));
        for (k, lambda) in lambdas.iter().enumerate() {
            let expected = ramp_environment(*lambda);
            assert!(
                (st[k].s[0] - expected).abs() <= 1e-12,
                "polarized escape at {} nm: S0 {} vs {expected}",
                lambda.value() * 1e9,
                st[k].s[0]
            );
        }
    }
}

/// A constant spectrum gives bit-identical output to the uniform environment (the path of a
/// scene without a spectrum is unchanged).
///
/// Terms: PH-08-001
#[test]
fn constant_spectral_environment_is_bit_identical_to_uniform() {
    let mut uniform = Scene::new(SpectralRadiance::new(0.7));
    let mut spectral = Scene::new(SpectralRadiance::new(0.7));
    spectral.set_environment(flat(0.7));
    for scene in [&mut uniform, &mut spectral] {
        scene.push(Primitive::new(
            Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
            Material::surface(
                SpectralSurface::dielectric(constant_index(1.5), 0.0).expect("range"),
            ),
        ));
    }
    let config = PathConfig::default();
    let rng = Rng::new(0x0064_0202, 5);
    for i in 0..64_u32 {
        let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(i, 0, 0));
        let ray = Ray::new(
            v(0.0, 0.0, -5.0),
            v(0.3 * (rng.uniform_f64(i, 0, 1) - 0.5), 0.0, 1.0),
        );
        let a = trace_path(&uniform, ray, &waves, &rng, i, 0, &config);
        let b = trace_path(&spectral, ray, &waves, &rng, i, 0, &config);
        for k in 0..4 {
            assert_eq!(
                a[k].value().to_bits(),
                b[k].value().to_bits(),
                "sample {i}, channel {k}"
            );
        }
    }
}
