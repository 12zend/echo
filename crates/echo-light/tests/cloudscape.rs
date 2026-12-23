//! Cloudscape transport tests (T-0223).
//!
//! Reference values do not come from the tracking code:
//! - a periodic plane-parallel slab: a one-dimensional discrete-ordinate solver written in
//!   `support/dom.rs` (azimuth-averaged phase, Gauss nodes, adding-doubling), compared per
//!   wavelength with the forward photon tracer within 5 combined standard errors; its energy
//!   conservation (R + T = 1 without absorption) is checked to round-off;
//! - the energy budget of the tracer: reflection + transmission + absorption (+ lateral escape in
//!   an open box) = 1 per wavelength;
//! - the sideways wrap: the exact Beer–Lambert value of a uniform slab along a ray that crosses
//!   the periodic boundary several times;
//! - the bare ground: the Lambert formula `A F₀ μ₀ / π` for direct sunlight, exact;
//! - the white furnace: uniform sky, unit albedos, returns the sky radiance;
//! - a density that varies strongly in space: Simpson quadrature of `∫ ρ ds` on the clipped ray,
//!   with oblique rays in both directions;
//! - reciprocity: exchanging sun and observer leaves the bidirectional reflectance unchanged;
//! - the standard error itself: independent seeds spread the same as their reported errors.
//!
//! Seeds are fixed, so the tests are deterministic. Terms: PH-08-026, PH-08-090, PH-09-036

// Shared by several test programs; each uses only a part of it.
#[allow(dead_code)]
#[path = "support/dom.rs"]
mod dom;

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::SampledSpectrum;
use echo_core::units::{InverseLength, Length};
use echo_light::cloudscape::{Cloudscape, LateralBoundary, Phase, PhotonTally, Setup, Sky, Sun};
use echo_light::volume::heterogeneous::{Aabb, Density};
use echo_light::volume::{HenyeyGreenstein, HomogeneousMedium};

const SEED: u64 = 0x5EED_0223;
const TOL_SE: f64 = 5.0;
const HALF: f64 = 10.0;
const HEIGHT: f64 = 1.0;
const G: f64 = 0.85;
const THETA0_DEG: f64 = 40.0;

/// Uniform stream for one sample: each call uses a new dimension of the counter-based RNG.
fn uniforms(rng: &Rng, sample: u32) -> impl FnMut() -> f64 + '_ {
    let mut dim = 0u32;
    move || {
        dim += 1;
        rng.uniform_f64(sample, 0, dim)
    }
}

/// Mean and standard error of the mean.
fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Checks `|mean − reference| ≤ 5 se`. The standard error is floored at `1e-4`, the resolution of a
/// probability estimated from about 10⁴ photons: a zero-variance estimate of a tiny probability
/// would otherwise fail on its own rounding.
fn assert_within(name: &str, mean: f64, se: f64, reference: f64) {
    let se = se.max(1e-4);
    let dev = (mean - reference).abs();
    assert!(
        dev <= TOL_SE * se,
        "{name}: estimate {mean} vs reference {reference}, |dev| {dev} > 5 se ({se})"
    );
}

fn sun_direction() -> Vec3<f64> {
    let t = THETA0_DEG.to_radians();
    Vec3::new(t.sin(), 0.0, t.cos())
}

fn slab_domain() -> Aabb {
    Aabb::new(Vec3::new(-HALF, -HALF, 0.0), Vec3::new(HALF, HALF, HEIGHT)).expect("valid domain")
}

fn uniform_density() -> Density {
    Density::Linear {
        rho0: 1.0,
        gradient: Vec3::new(0.0, 0.0, 0.0),
    }
}

/// Reference medium with extinction `sigma_t` and single-scattering albedo `albedo` per
/// wavelength (coefficients in m⁻¹).
fn medium<const N: usize>(sigma_t: [f64; N], albedo: [f64; N]) -> HomogeneousMedium<N> {
    let sa = std::array::from_fn(|i| sigma_t[i] * (1.0 - albedo[i]));
    let ss = std::array::from_fn(|i| sigma_t[i] * albedo[i]);
    HomogeneousMedium::new(sa.map(InverseLength::new), ss.map(InverseLength::new))
        .expect("valid medium")
}

fn zero_sky<const N: usize>() -> Sky<N> {
    Box::new(|_| SampledSpectrum::splat(0.0))
}

fn unit_sun<const N: usize>() -> Sun<N> {
    Sun {
        direction: sun_direction(),
        angular_radius: 0.0,
        irradiance: SampledSpectrum::splat(1.0),
    }
}

fn hg_phases<const N: usize>() -> [Phase; N] {
    std::array::from_fn(|_| Phase::HenyeyGreenstein(HenyeyGreenstein::new(G).expect("valid g")))
}

fn build<const N: usize>(
    reference: &HomogeneousMedium<N>,
    lateral: LateralBoundary,
    ground: f64,
    sun: Sun<N>,
    sky: Sky<N>,
) -> Cloudscape<N> {
    Cloudscape::new(
        reference,
        uniform_density(),
        slab_domain(),
        Length::new(0.25),
        Setup {
            lateral,
            ground_albedo: ground,
            sun,
            phases: hg_phases(),
        },
        sky,
    )
    .expect("valid cloud")
}

/// Per-wavelength mean and standard error of one channel of the photon tallies.
fn channel<const N: usize>(
    tallies: &[PhotonTally<N>],
    pick: fn(&PhotonTally<N>) -> SampledSpectrum<N>,
) -> ([f64; N], [f64; N]) {
    let mut mean = [0.0; N];
    let mut se = [0.0; N];
    for i in 0..N {
        let xs: Vec<f64> = tallies.iter().map(|t| pick(t).values()[i]).collect();
        (mean[i], se[i]) = mean_se(&xs);
    }
    (mean, se)
}

/// Forward photon tallies: each photon starts on the top face at a uniform point and travels
/// along `-sun`. Returns the per-photon tallies.
fn forward<const N: usize>(cloud: &Cloudscape<N>, n: u32, stream: u32) -> Vec<PhotonTally<N>> {
    let rng = Rng::new(SEED, stream);
    let s = sun_direction();
    (0..n)
        .map(|k| {
            let mut u = uniforms(&rng, k);
            let x = (2.0 * u() - 1.0) * HALF;
            let y = (2.0 * u() - 1.0) * HALF;
            let origin = Vec3::new(x, y, HEIGHT);
            cloud.trace_photon(origin, s * -1.0, &mut u)
        })
        .collect()
}

/// Discrete-ordinate reference for the slab at `sigma_t`, `albedo`: `(R, T, A)`.
fn reference_rta(sigma_t: f64, albedo: f64) -> (f64, f64, f64) {
    // The slab has H = 1 m, so τ = σ_t H.
    let mu0 = THETA0_DEG.to_radians().cos();
    let (r, t) = dom::slab_rt(sigma_t * HEIGHT, albedo, G, mu0, 32, 256, 30);
    (r, t, 1.0 - r - t)
}

/// Periodic conservative and absorbing slabs: the forward tracer's reflection, transmission and
/// absorption agree with the discrete-ordinate reference, and the budget closes.
#[test]
fn periodic_slab_matches_discrete_ordinates() {
    for (k, (tau, albedo)) in [(1.0, 1.0), (10.0, 1.0), (10.0, 0.9)]
        .into_iter()
        .enumerate()
    {
        let reference = medium([tau], [albedo]);
        let cloud = build(
            &reference,
            LateralBoundary::Periodic,
            0.0,
            unit_sun(),
            zero_sky(),
        );
        let tallies = forward(&cloud, 20_000, k as u32);
        let (r, r_se) = channel(&tallies, |t| t.reflected);
        let (t, t_se) = channel(&tallies, |t| t.ground_absorbed);
        let (a, a_se) = channel(&tallies, |t| t.medium_absorbed);
        let (l, _) = channel(&tallies, |t| t.lateral);
        assert!(l[0] == 0.0, "periodic: no lateral escape");
        let (rr, tr, ar) = reference_rta(tau, albedo);
        assert_within(&format!("R τ={tau} ω={albedo}"), r[0], r_se[0], rr);
        assert_within(&format!("T τ={tau} ω={albedo}"), t[0], t_se[0], tr);
        assert_within(&format!("A τ={tau} ω={albedo}"), a[0], a_se[0], ar);
        let totals: Vec<f64> = tallies
            .iter()
            .map(|p| {
                p.reflected.values()[0]
                    + p.ground_absorbed.values()[0]
                    + p.medium_absorbed.values()[0]
            })
            .collect();
        let (tot, tot_se) = mean_se(&totals);
        assert_within(&format!("budget τ={tau} ω={albedo}"), tot, tot_se, 1.0);
        eprintln!(
            "τ={tau} ω={albedo}: R {:.4} ({rr:.4}) T {:.4} ({tr:.4}) A {:.4} ({ar:.4}); R+T+A {:.4}",
            r[0],
            t[0],
            a[0],
            r[0] + t[0] + a[0]
        );
    }
}

/// The reference itself: converged in the number of nodes, and conservative to round-off.
#[test]
fn discrete_ordinate_reference_is_converged_and_conservative() {
    let mu0 = THETA0_DEG.to_radians().cos();
    for tau in [1.0, 10.0, 50.0] {
        let _ = dom::slab_rt(tau, 1.0, G, mu0, 16, 256, 30);
        let (r32, t32) = dom::slab_rt(tau, 1.0, G, mu0, 32, 256, 30);
        let (r48, t48) = dom::slab_rt(tau, 1.0, G, mu0, 48, 256, 30);
        assert!(
            (r32 + t32 - 1.0).abs() < 1e-5,
            "τ={tau}: R+T = {}",
            r32 + t32
        );
        assert!(
            (r48 - r32).abs() < 2e-3 && (t48 - t32).abs() < 2e-3,
            "τ={tau}: not converged"
        );
        eprintln!(
            "reference τ={tau}: R+T (n=32) {:.8}; R n=32/48 {r32:.6}/{r48:.6}",
            r32 + t32
        );
    }
}

/// Along a ray that crosses the periodic boundary several times, the transmittance of a uniform
/// slab is the exact Beer–Lambert value of the optical depth in the slab (the wrap does not change
/// it). The ray starts inside the slab and rises through it at a shallow angle.
#[test]
fn periodic_wrap_preserves_beer_lambert() {
    let sigma = 0.04;
    let reference = medium([sigma], [1.0]);
    let cloud = build(
        &reference,
        LateralBoundary::Periodic,
        0.0,
        unit_sun(),
        zero_sky(),
    );
    let sin = 0.02f64;
    let dir = Vec3::new((1.0 - sin * sin).sqrt(), 0.0, sin);
    let origin = Vec3::new(-9.5, 0.3, 0.5);
    // Distance in the slab: from z = 0.5 up to z = 1 at slope `sin`.
    let length = 0.5 / sin;
    let reference_t = (-sigma * length).exp();
    let rng = Rng::new(SEED, 90);
    let samples: Vec<f64> = (0..20_000u32)
        .map(|k| {
            let mut u = uniforms(&rng, k);
            cloud.transmittance(origin, dir, None, &mut u).values()[0]
        })
        .collect();
    let (m, se) = mean_se(&samples);
    assert_within("periodic wrap Beer–Lambert", m, se, reference_t);
}

/// Absorbing slab with three wavelengths of different extinction and albedo, periodic: each
/// wavelength's R, T, A agree with the discrete-ordinate reference within 5 standard errors.
#[test]
fn spectral_albedo_spread_matches_discrete_ordinates() {
    let sigma_t = [10.0, 11.0, 12.0];
    let albedo = [0.95, 0.8, 0.3];
    let reference = medium(sigma_t, albedo);
    let cloud = build(
        &reference,
        LateralBoundary::Periodic,
        0.0,
        unit_sun(),
        zero_sky(),
    );
    let tallies = forward(&cloud, 20_000, 7);
    let (r, r_se) = channel(&tallies, |t| t.reflected);
    let (t, t_se) = channel(&tallies, |t| t.ground_absorbed);
    let (a, a_se) = channel(&tallies, |t| t.medium_absorbed);
    for i in 0..3 {
        let (rr, tr, ar) = reference_rta(sigma_t[i], albedo[i]);
        assert_within(&format!("R λ{i}"), r[i], r_se[i], rr);
        assert_within(&format!("T λ{i}"), t[i], t_se[i], tr);
        assert_within(&format!("A λ{i}"), a[i], a_se[i], ar);
        let totals: Vec<f64> = tallies
            .iter()
            .map(|p| {
                p.reflected.values()[i]
                    + p.ground_absorbed.values()[i]
                    + p.medium_absorbed.values()[i]
            })
            .collect();
        let (tot, tot_se) = mean_se(&totals);
        assert_within(&format!("budget λ{i}"), tot, tot_se, 1.0);
        eprintln!(
            "spread λ{i}: R {:.4}±{:.4} ({rr:.4}) T {:.4}±{:.4} ({tr:.4}) A {:.4}±{:.4} ({ar:.4})",
            r[i], r_se[i], t[i], t_se[i], a[i], a_se[i]
        );
    }
}

/// The standard error is honest: eight independent seeds give means whose spread matches the
/// standard error reported within each run (ratio within a factor of two), for every wavelength.
#[test]
fn spectral_standard_error_matches_seed_spread() {
    let sigma_t = [10.0, 11.0, 12.0];
    let albedo = [0.95, 0.8, 0.3];
    let reference = medium(sigma_t, albedo);
    let cloud = build(
        &reference,
        LateralBoundary::Periodic,
        0.0,
        unit_sun(),
        zero_sky(),
    );
    let runs = 16u32;
    let mut means = vec![[0.0f64; 3]; runs as usize];
    let mut ses = vec![[0.0f64; 3]; runs as usize];
    for seed in 0..runs {
        let tallies = forward(&cloud, 3_000, 200 + seed);
        let (r, r_se) = channel(&tallies, |t| t.reflected);
        means[seed as usize] = r;
        ses[seed as usize] = r_se;
    }
    for i in 0..3 {
        let xs: Vec<f64> = means.iter().map(|m| m[i]).collect();
        // `mean_se` gives the error of the grand mean; the spread of one run's mean is the
        // standard deviation, `√runs` times that.
        let (grand, grand_se) = mean_se(&xs);
        let spread_se = grand_se * (runs as f64).sqrt();
        let mean_reported: f64 = ses.iter().map(|s| s[i]).sum::<f64>() / runs as f64;
        let ratio = spread_se / mean_reported;
        eprintln!(
            "seed spread λ{i}: mean {grand:.4}, spread {spread_se:.5}, reported {mean_reported:.5}, ratio {ratio:.2}"
        );
        assert!(
            (0.5..=2.0).contains(&ratio),
            "λ{i}: seed spread {spread_se} vs reported standard error {mean_reported} (ratio {ratio})"
        );
    }
}

/// Open box: photons that leave sideways are counted, and the four channels close the budget.
#[test]
fn open_box_budget_closes_with_lateral_loss() {
    let reference = medium([10.0, 10.0], [0.9, 0.9]);
    let cloud = build(
        &reference,
        LateralBoundary::Open,
        0.0,
        unit_sun(),
        zero_sky(),
    );
    let tallies = forward(&cloud, 20_000, 11);
    let (r, _) = channel(&tallies, |t| t.reflected);
    let (t, _) = channel(&tallies, |t| t.ground_absorbed);
    let (a, _) = channel(&tallies, |t| t.medium_absorbed);
    let (l, l_se) = channel(&tallies, |t| t.lateral);
    assert!(l[0] > 0.0, "open box loses photons sideways");
    let totals: Vec<f64> = tallies
        .iter()
        .map(|p| {
            p.reflected.values()[0]
                + p.ground_absorbed.values()[0]
                + p.medium_absorbed.values()[0]
                + p.lateral.values()[0]
        })
        .collect();
    let (tot, tot_se) = mean_se(&totals);
    assert_within("open budget", tot, tot_se.max(l_se[0]), 1.0);
    eprintln!(
        "open box: R {:.4} T {:.4} A {:.4} lateral {:.4}",
        r[0], t[0], a[0], l[0]
    );
}

/// White furnace: uniform sky radiance, unit ground and medium albedo, no sun. Every path
/// returns the sky radiance (the lateral escapes also see the same sky).
#[test]
fn white_furnace_returns_sky_radiance() {
    let sky_value = [1.0, 0.5];
    let reference = medium([5.0, 5.0], [1.0, 1.0]);
    let sun = Sun {
        direction: sun_direction(),
        angular_radius: 0.0,
        irradiance: SampledSpectrum::splat(0.0),
    };
    let sky: Sky<2> = Box::new(move |_| SampledSpectrum::new(sky_value));
    let cloud = build(&reference, LateralBoundary::Open, 1.0, sun, sky);
    let rng = Rng::new(SEED, 3);
    let mut samples = [Vec::new(), Vec::new()];
    for k in 0..4000u32 {
        let mut u = uniforms(&rng, k);
        let origin = Vec3::new(
            (2.0 * u() - 1.0) * HALF * 0.5,
            (2.0 * u() - 1.0) * HALF * 0.5,
            u() * HEIGHT,
        );
        let mu = 2.0 * u() - 1.0;
        let phi = 2.0 * PI * u();
        let s = (1.0 - mu * mu).sqrt();
        let dir = Vec3::new(s * phi.cos(), s * phi.sin(), mu);
        let l = cloud.radiance(origin, dir, &mut u);
        for (column, &value) in samples.iter_mut().zip(l.values().iter()) {
            column.push(value);
        }
    }
    for (i, column) in samples.iter().enumerate() {
        let (m, se) = mean_se(column);
        assert_within(&format!("furnace λ{i}"), m, se, sky_value[i]);
    }
}

/// No medium: a Lambertian ground under direct sunlight. The direct term is exactly `A F₀ μ₀ / π`
/// (no sky), and the sky term is `A L_sky` in expectation.
#[test]
fn bare_ground_matches_lambert_formula() {
    let albedo = 0.3;
    let f0 = 2.0;
    let reference = medium([0.0], [0.0]);
    let sun = Sun {
        direction: sun_direction(),
        angular_radius: 0.0,
        irradiance: SampledSpectrum::splat(f0),
    };
    let cloud = build(&reference, LateralBoundary::Open, albedo, sun, zero_sky());
    let rng = Rng::new(SEED, 4);
    let mut u = uniforms(&rng, 0);
    let origin = Vec3::new(0.0, 0.0, HEIGHT - 0.5);
    let l = cloud.radiance(origin, Vec3::new(0.0, 0.0, -1.0), &mut u);
    let expected = albedo * f0 * sun_direction().z / PI;
    assert!(
        (l.values()[0] - expected).abs() <= 1e-12 * expected,
        "direct ground radiance {} vs {}",
        l.values()[0],
        expected
    );

    let sky: Sky<1> = Box::new(|_| SampledSpectrum::splat(1.0));
    let sun0 = Sun {
        direction: sun_direction(),
        angular_radius: 0.0,
        irradiance: SampledSpectrum::splat(0.0),
    };
    let cloud = build(&reference, LateralBoundary::Open, albedo, sun0, sky);
    let samples: Vec<f64> = (0..4000u32)
        .map(|k| {
            let mut u = uniforms(&rng, 100 + k);
            cloud
                .radiance(origin, Vec3::new(0.0, 0.0, -1.0), &mut u)
                .values()[0]
        })
        .collect();
    let (m, se) = mean_se(&samples);
    assert_within("ground sky term", m, se, albedo);
}

/// A density that varies strongly in space: the ratio-tracking transmittance along oblique rays
/// (both signs of direction, and origins inside and outside the domain) matches a Simpson
/// quadrature of the optical depth on the clipped ray.
#[test]
fn ratio_transmittance_matches_quadrature_on_varying_density() {
    let sigma = [2.0, 5.0];
    let reference = medium(sigma, [1.0, 1.0]);
    let center = Vec3::new(0.0, 0.0, 0.5);
    let blob_sigma = 0.2;
    let rho0 = 3.0;
    let density = Density::Gaussian {
        rho0,
        center,
        sigma: Length::new(blob_sigma),
    };
    let domain = Aabb::new(Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, 1.0, 1.0)).expect("domain");
    let cloud = Cloudscape::new(
        &reference,
        density,
        domain,
        Length::new(0.25),
        Setup {
            lateral: LateralBoundary::Open,
            ground_albedo: 0.0,
            sun: unit_sun(),
            phases: hg_phases(),
        },
        zero_sky(),
    )
    .expect("valid cloud");
    let rays = [
        (Vec3::new(-0.9, 0.2, 1.5), Vec3::new(0.6, 0.2, -0.77)),
        (Vec3::new(0.8, -0.3, -0.4), Vec3::new(-0.5, 0.7, 0.5)),
        (Vec3::new(0.3, 0.1, 0.6), Vec3::new(0.2, -0.9, -0.3)),
    ];
    for (ri, (o, d0)) in rays.into_iter().enumerate() {
        let d = d0.normalized();
        let (t0, t1) = clip_box(o, d, domain);
        let n = 8000usize;
        let h = (t1 - t0) / n as f64;
        let mut integral = 0.0;
        for k in 0..=n {
            let t = t0 + k as f64 * h;
            let p = o + d * t;
            let r2 = (p - center).norm_sq();
            let rho = rho0 * (-r2 / (2.0 * blob_sigma * blob_sigma)).exp();
            let w = if k == 0 || k == n {
                1.0
            } else if k % 2 == 1 {
                4.0
            } else {
                2.0
            };
            integral += w * rho;
        }
        integral *= h / 3.0;
        let rng = Rng::new(SEED, 40 + ri as u32);
        let samples: Vec<[f64; 2]> = (0..4000u32)
            .map(|k| {
                let mut u = uniforms(&rng, k);
                let tr = cloud.transmittance(o, d, None, &mut u);
                [tr.values()[0], tr.values()[1]]
            })
            .collect();
        for i in 0..2 {
            let xs: Vec<f64> = samples.iter().map(|s| s[i]).collect();
            let (m, se) = mean_se(&xs);
            let reference_t = (-sigma[i] * integral).exp();
            assert_within(&format!("ray {ri} λ{i}"), m, se, reference_t);
        }
    }
}

/// Slab clip for the quadrature (independent of the tracer): parameter range of the ray in the
/// box, with `t ≥ 0`.
fn clip_box(o: Vec3<f64>, d: Vec3<f64>, b: Aabb) -> (f64, f64) {
    let mut t0 = 0.0f64;
    let mut t1 = f64::INFINITY;
    for (oc, dc, lo, hi) in [
        (o.x, d.x, b.min.x, b.max.x),
        (o.y, d.y, b.min.y, b.max.y),
        (o.z, d.z, b.min.z, b.max.z),
    ] {
        let ta = (lo - oc) / dc;
        let tb = (hi - oc) / dc;
        t0 = t0.max(ta.min(tb));
        t1 = t1.min(ta.max(tb));
    }
    (t0, t1)
}

/// Reciprocity: the bidirectional reflectance of a uniform periodic slab is the same when the sun
/// and the observer exchange directions. f(s → ω) = L_ω / (F₀ s_z) and f(ω → s) = L_s / (F₀ ω_z).
#[test]
fn slab_reflectance_is_reciprocal() {
    let reference = medium([5.0], [0.9]);
    let s = sun_direction();
    let w = Vec3::new(0.3, -0.4, 0.7).normalized();
    let camera = |sun_dir: Vec3<f64>, out: Vec3<f64>, stream: u32| -> (f64, f64) {
        let sun = Sun {
            direction: sun_dir,
            angular_radius: 0.0,
            irradiance: SampledSpectrum::splat(1.0),
        };
        let cloud = build(&reference, LateralBoundary::Periodic, 0.0, sun, zero_sky());
        let rng = Rng::new(SEED, stream);
        let samples: Vec<f64> = (0..20_000u32)
            .map(|k| {
                let mut u = uniforms(&rng, k);
                let origin = Vec3::new((2.0 * u() - 1.0) * HALF, (2.0 * u() - 1.0) * HALF, HEIGHT);
                cloud.radiance(origin, out * -1.0, &mut u).values()[0]
            })
            .collect();
        mean_se(&samples)
    };
    let (l1, se1) = camera(s, w, 50);
    let (l2, se2) = camera(w, s, 51);
    let f1 = l1 / s.z;
    let f2 = l2 / w.z;
    let se_f1 = se1 / s.z;
    let se_f2 = se2 / w.z;
    eprintln!("reciprocity SE: f1 {se_f1:.5}, f2 {se_f2:.5}");
    assert_within(
        "reciprocity",
        f1,
        (se_f1 * se_f1 + se_f2 * se_f2).sqrt(),
        f2,
    );
    eprintln!("reciprocity: f(s->w) {f1:.5}, f(w->s) {f2:.5}");
}
