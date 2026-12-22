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
use echo_light::geometry::{Ray, Shape, Sphere};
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
