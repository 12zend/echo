//! The camera pipeline against the reference (T-0223): the hemispherical reflectance of a uniform
//! cloud, estimated from radiance sampled by camera rays at the top face, equals the
//! discrete-ordinate value for the same optical depth. This ties the image path (camera rays,
//! next-event estimation, MIS) to the independent solver.
//!
//! `R = 2π E_ω[L(ω) ω_z] / (F₀ μ₀)` with uniform `ω` over the upper hemisphere, the camera origin
//! uniform over a periodic footprint, and the sun at 40° from the zenith.
//!
//! Terms: PH-08-026, PH-08-090, PH-09-036

// Shared by several test programs; each uses only a part of it.
#[allow(dead_code)]
#[path = "support/dom.rs"]
mod dom;

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::SampledSpectrum;
use echo_core::units::{InverseLength, Length};
use echo_light::cloudscape::{Cloudscape, LateralBoundary, Phase, Setup, Sky, Sun};
use echo_light::volume::heterogeneous::{Aabb, Density};
use echo_light::volume::{HenyeyGreenstein, HomogeneousMedium};

const SEED: u64 = 0x5EED_0A11;
const G: f64 = 0.85;
const HALF: f64 = 10.0;
const HEIGHT: f64 = 1.0;

fn hemisphere_estimate(tau: f64, samples: u32) -> (f64, f64) {
    let mu0 = 40f64.to_radians().cos();
    let sun_dir = Vec3::new(40f64.to_radians().sin(), 0.0, mu0);
    let reference = HomogeneousMedium::new(
        [InverseLength::new(0.0)],
        [InverseLength::new(tau / HEIGHT)],
    )
    .expect("medium");
    let domain =
        Aabb::new(Vec3::new(-HALF, -HALF, 0.0), Vec3::new(HALF, HALF, HEIGHT)).expect("domain");
    let sky: Sky<1> = Box::new(|_| SampledSpectrum::splat(0.0));
    let cloud = Cloudscape::new(
        &reference,
        Density::Linear {
            rho0: 1.0,
            gradient: Vec3::new(0.0, 0.0, 0.0),
        },
        domain,
        Length::new(0.25),
        Setup {
            lateral: LateralBoundary::Periodic,
            ground_albedo: 0.0,
            sun: Sun {
                direction: sun_dir,
                angular_radius: 0.0,
                irradiance: SampledSpectrum::splat(1.0),
            },
            phases: [Phase::HenyeyGreenstein(
                HenyeyGreenstein::new(G).expect("g"),
            )],
        },
        sky,
    )
    .expect("cloud");
    let rng = Rng::new(SEED, 1);
    let mut vals = Vec::with_capacity(samples as usize);
    for k in 0..samples {
        let mut dim = 0u32;
        let mut u = || {
            dim += 1;
            rng.uniform_f64(k, 0, dim)
        };
        let origin = Vec3::new((2.0 * u() - 1.0) * HALF, (2.0 * u() - 1.0) * HALF, HEIGHT);
        // Uniform direction in the upper hemisphere (pdf 1/2π): μ uniform in [0, 1].
        let mu = u();
        let phi = 2.0 * PI * u();
        let s = (1.0 - mu * mu).sqrt();
        let omega = Vec3::new(s * phi.cos(), s * phi.sin(), mu);
        // The camera ray travels against ω (downward); its radiance is the upward radiance along ω.
        let l = cloud.radiance(origin, omega * -1.0, &mut u).values()[0];
        vals.push(2.0 * PI * l * mu / mu0);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Camera-sampled hemispherical reflectance against the reference, periodic slab, τ = 10 (fast).
#[test]
fn camera_hemisphere_matches_reference() {
    let tau = 10.0;
    let (r, se) = hemisphere_estimate(tau, 60_000);
    let mu0 = 40f64.to_radians().cos();
    let (rr, _) = dom::slab_rt(tau, 1.0, G, mu0, 32, 256, 30);
    let dev = (r - rr).abs();
    eprintln!("camera hemisphere τ={tau}: {r:.4} ± {se:.4} vs reference {rr:.4}");
    assert!(
        dev <= 5.0 * se.max(1e-4),
        "camera {r} vs reference {rr}, se {se}"
    );
}

/// Same check at τ = 30.4, the centre optical depth of the rendered 1 km cloud (see the example).
/// Run in release: `cargo test --release -p echo-light --test cloudscape_hemisphere -- --ignored --nocapture`.
#[test]
#[ignore = "slow in debug builds; run in release"]
fn camera_hemisphere_matches_reference_tau30() {
    let tau = 30.4;
    let (r, se) = hemisphere_estimate(tau, 400_000);
    let mu0 = 40f64.to_radians().cos();
    let (rr, _) = dom::slab_rt(tau, 1.0, G, mu0, 32, 256, 30);
    eprintln!("camera hemisphere τ={tau}: {r:.4} ± {se:.4} vs reference {rr:.4}");
    assert!(
        (r - rr).abs() <= 5.0 * se.max(1e-4),
        "camera {r} vs reference {rr}, se {se}"
    );
}

/// Same check at τ = 20, the optical depth of a dense cumulus, with more samples. Run in release:
/// `cargo test --release -p echo-light --test cloudscape_hemisphere -- --ignored --nocapture`.
#[test]
#[ignore = "slow in debug builds; run in release"]
fn camera_hemisphere_matches_reference_tau20() {
    let tau = 20.0;
    let (r, se) = hemisphere_estimate(tau, 400_000);
    let mu0 = 40f64.to_radians().cos();
    let (rr, _) = dom::slab_rt(tau, 1.0, G, mu0, 32, 256, 30);
    eprintln!("camera hemisphere τ={tau}: {r:.4} ± {se:.4} vs reference {rr:.4}");
    assert!(
        (r - rr).abs() <= 5.0 * se.max(1e-4),
        "camera {r} vs reference {rr}, se {se}"
    );
}
