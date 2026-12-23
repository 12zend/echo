//! Tests for `echo_optmat::ice_halo` (T-0209).
//!
//! Independent references used in these tests (none is the implementation's own
//! formula):
//! - Prism minimum deviation: direct numerical minimization of
//!   `D(i) = i + asin(n sin(A − asin(sin i / n))) − A` (Snell's law only).
//! - Energy conservation: algebraic sum of outgoing and truncated powers.
//! - Normal incidence Fresnel reflectance: `((n − 1)/(n + 1))²` (normal-incidence
//!   limit of the Fresnel equations).
//! - Brewster angle: `atan(n)`, where p-polarized reflection vanishes.
//! - Orientation density normalization: composite Simpson quadrature of the
//!   stated densities and closed-form moments (Langevin function for von
//!   Mises–Fisher; quadrature for the horizontal band).
//! - Cauchy's surface-area formula: mean projected area of a convex body over
//!   uniform random rotations is `S / 4`.
//! - Parhelion and circumzenith relations: independent Snell-law derivations in
//!   `ice_halo::prism` checked against ray tracing.
//!
//! Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115

use core::f64::consts::{FRAC_PI_2, PI};

use echo_core::math::{Quat, Vec3};
use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_optmat::ice_halo::prism::{
    circumzenith_sun_elevation_limit, minimum_deviation, parhelion_azimuth_offset,
};
use echo_optmat::ice_halo::{
    FaceId, FaceKind, HaloModel, HexPrism, Orientation, OrientationDistribution, PathKind,
    ScatteredEnsemble, SkyGrid, TraceConfig, WeightedRay, sun_direction, trace_ray,
};

const N_ICE: f64 = 1.31;
const RAY_SEED: u64 = 0x51_A7_3C_9E;

fn length_um(um: f64) -> Length {
    Length::new(um * 1e-6)
}

fn column() -> HexPrism {
    HexPrism::column(length_um(50.0), length_um(100.0)).expect("column shape")
}

fn plate() -> HexPrism {
    HexPrism::plate(length_um(50.0), length_um(30.0)).expect("plate shape")
}

fn constant_index(n: f64) -> impl Fn(Length) -> f64 {
    move |_| n
}

/// Approximate visible ice dispersion used only as a test input:
/// `n(450 nm) = 1.318`, `n(650 nm) = 1.307` (linear interpolation).
/// These values are plausible literature-order indices and are *unverified*
/// against the original Warren & Brandt (2008) table inside this test; they are
/// test inputs, not defaults of the module.
fn test_ice_index(wavelength: Length) -> f64 {
    let nm = wavelength.value() * 1e9;
    let t = ((650.0 - nm) / (650.0 - 450.0)).clamp(0.0, 1.0);
    1.307 + t * (1.318 - 1.307)
}

fn scattering_angle(sun: Vec3<f64>, direction: Vec3<f64>) -> f64 {
    sun.dot(direction).clamp(-1.0, 1.0).acos()
}

fn is_60_prism(entry: FaceId, exit: FaceId) -> bool {
    match (entry, exit) {
        (FaceId::Prism(a), FaceId::Prism(b)) => {
            let d = (a + 6 - b) % 6;
            d == 2 || d == 4
        }
        _ => false,
    }
}

fn is_90_prism(entry: FaceId, exit: FaceId) -> bool {
    (entry.kind() == FaceKind::Basal && exit.kind() == FaceKind::Prism)
        || (entry.kind() == FaceKind::Prism && exit.kind() == FaceKind::Basal)
}

/// Minimum scattering angle and total cross-section among rays matching `pred`.
fn min_angle_and_flux(
    ensemble: &ScatteredEnsemble,
    pred: impl Fn(&WeightedRay) -> bool,
) -> (Option<f64>, f64, usize) {
    let mut min_angle: Option<f64> = None;
    let mut flux = 0.0;
    let mut count = 0usize;
    for ray in &ensemble.rays {
        if !pred(ray) {
            continue;
        }
        let angle = scattering_angle(ensemble.sun_direction, ray.direction);
        min_angle = Some(match min_angle {
            Some(a) => a.min(angle),
            None => angle,
        });
        flux += ray.s0;
        count += 1;
    }
    (min_angle, flux, count)
}

fn direct_prism(ray: &WeightedRay, predicate: fn(FaceId, FaceId) -> bool) -> bool {
    ray.internal_reflections == 0
        && matches!(
            ray.path,
            PathKind::Transmitted { entry, exit } if predicate(entry, exit)
        )
}

/// Composite Simpson integral of `f` on `[a, b]` with `n` (even) intervals.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(a + h * i as f64);
    }
    sum * h / 3.0
}

/// Numerical reference deviation for a prism apex angle `a` and real index `n`.
/// Parameterized by the internal angle `r` at the first face:
/// `D(r) = asin(n sin r) + asin(n sin(a − r)) − a` (Snell's law only), minimized
/// over the interval where both faces admit real rays.
fn numeric_minimum_deviation(n: f64, a: f64) -> f64 {
    let r_critical = (1.0 / n).asin();
    let mut lo = (a - r_critical).max(0.0);
    let mut hi = a.min(r_critical);
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let deviation = |r: f64| -> f64 {
        let i1 = (n * r.sin()).clamp(-1.0, 1.0).asin();
        let i2 = (n * (a - r).sin()).clamp(-1.0, 1.0).asin();
        i1 + i2 - a
    };
    let mut x1 = hi - phi * (hi - lo);
    let mut x2 = lo + phi * (hi - lo);
    let mut f1 = deviation(x1);
    let mut f2 = deviation(x2);
    for _ in 0..120 {
        if f1 < f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - phi * (hi - lo);
            f1 = deviation(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + phi * (hi - lo);
            f2 = deviation(x2);
        }
    }
    deviation(0.5 * (x1 + x2))
}

#[test]
fn prism_minimum_deviation_matches_numeric_minimum_and_known_halos() {
    let d60 = minimum_deviation(N_ICE, PI / 3.0).expect("60 deg prism");
    let d90 = minimum_deviation(N_ICE, FRAC_PI_2).expect("90 deg prism");
    let n60 = numeric_minimum_deviation(N_ICE, PI / 3.0);
    let n90 = numeric_minimum_deviation(N_ICE, FRAC_PI_2);
    println!(
        "minimum deviation n=1.31: 60 deg = {:.4} deg (numeric {:.4}), 90 deg = {:.4} deg (numeric {:.4})",
        d60.to_degrees(),
        n60.to_degrees(),
        d90.to_degrees(),
        n90.to_degrees()
    );
    assert!(
        (d60 - n60).abs() < 1e-7,
        "60 deg formula vs numerical minimum: {} vs {} rad",
        d60,
        n60
    );
    assert!(
        (d90 - n90).abs() < 1e-7,
        "90 deg formula vs numerical minimum: {} vs {} rad",
        d90,
        n90
    );
    // Known halo radii (Greenler 1980; PH-08-054): about 22° and 46°.
    assert!((d60.to_degrees() - 22.0).abs() < 0.5);
    assert!((d90.to_degrees() - 46.0).abs() < 0.6);

    // Non-degenerate other index/angle checks against numeric minimization.
    for &(n, apex_deg) in &[(1.25, 60.0), (1.4, 60.0), (1.25, 90.0), (1.38, 90.0)] {
        let a = apex_rad(apex_deg);
        let analytic = minimum_deviation(n, a).expect("prism solution");
        let numeric = numeric_minimum_deviation(n, a);
        assert!(
            (analytic - numeric).abs() < 2e-7,
            "n={n} A={apex_deg}: {analytic} vs {numeric}"
        );
    }

    // Monotonic in n: larger n gives larger minimum deviation.
    let d_low = minimum_deviation(1.30, PI / 3.0).expect("n=1.30");
    let d_high = minimum_deviation(1.32, PI / 3.0).expect("n=1.32");
    assert!(d_high > d_low + 0.02);

    // No real transmission when n sin(A/2) > 1.
    assert!(minimum_deviation(1.31, 2.0).is_err());
}

fn apex_rad(deg: f64) -> f64 {
    deg.to_radians()
}

#[test]
fn circumzenith_arc_threshold_and_disappearance() {
    let limit = circumzenith_sun_elevation_limit(N_ICE).expect("threshold");
    let limit_deg = limit.to_degrees();
    println!("circumzenith elevation limit n=1.31: {limit_deg:.4} deg");
    assert!((limit_deg - 32.2).abs() < 0.5);

    let shape = plate();
    let model = HaloModel::new(
        shape,
        OrientationDistribution::plate_horizontal(),
        TraceConfig::default(),
    )
    .expect("model");
    let index = constant_index(N_ICE);
    let rng = Rng::new(RAY_SEED, 11);
    let grid = SkyGrid::uniform(4, 4).expect("grid");

    let top_to_prism = |ray: &WeightedRay| -> bool {
        ray.internal_reflections == 0
            && matches!(
                ray.path,
                PathKind::Transmitted {
                    entry: FaceId::BasalTop,
                    exit: FaceId::Prism(_)
                }
            )
    };

    for &h_deg in &[10.0, 20.0, limit_deg - 0.2] {
        let ensemble = model
            .scatter_at(
                h_deg.to_radians(),
                Length::new(550.0e-9),
                &index,
                30_000,
                &rng,
            )
            .expect("scatter");
        let (_, flux, count) = min_angle_and_flux(&ensemble, top_to_prism);
        // All direct top-to-prism rays exit upward toward the zenith.
        let upward_flux: f64 = ensemble
            .rays
            .iter()
            .filter(|r| top_to_prism(r))
            .map(|r| {
                assert!(r.direction.z > 0.0, "circumzenith ray must go upward");
                r.s0
            })
            .sum();
        println!(
            "  h={h_deg:.2} deg: top->prism count={count}, flux={flux:.3e} m^2, upward={upward_flux:.3e}"
        );
        assert!(count > 100, "expected circumzenith rays at h={h_deg}");
        assert!((flux - upward_flux).abs() <= 1e-15 * flux.abs().max(1.0));

        // Sky distribution per solid angle at a zenith-ish cell is positive.
        let sky = ensemble
            .to_sky_distribution(&grid)
            .expect("sky distribution");
        let zenith_flux: f64 = sky.s0.iter().sum();
        assert!(zenith_flux > 0.0);
    }

    for &h_deg in &[limit_deg + 0.1, 35.0, 45.0, 60.0] {
        let ensemble = model
            .scatter_at(
                h_deg.to_radians(),
                Length::new(550.0e-9),
                &index,
                30_000,
                &rng,
            )
            .expect("scatter");
        let (angle, flux, count) = min_angle_and_flux(&ensemble, top_to_prism);
        println!(
            "  h={h_deg:.2} deg: top->prism count={count}, flux={flux:.3e} m^2, min angle={angle:?}"
        );
        assert_eq!(
            count, 0,
            "circumzenith arc must vanish above the threshold at h={h_deg} deg"
        );
        assert_eq!(flux, 0.0);
    }
}

#[test]
fn halo_inner_edges_match_22_and_46_degree_minimum_deviations() {
    let model = HaloModel::new(
        column(),
        OrientationDistribution::random(),
        TraceConfig::default(),
    )
    .expect("model");
    let index = constant_index(N_ICE);
    let predicted60 = minimum_deviation(N_ICE, PI / 3.0).expect("60");
    let predicted90 = minimum_deviation(N_ICE, FRAC_PI_2).expect("90");
    let tol = 0.1_f64.to_radians();
    let mut previous_errors = [f64::INFINITY; 2];
    for &samples in &[10_000u32, 40_000, 160_000] {
        // The same seed/stream and sample indices make the ensembles nested
        // as the sample count grows, so the extreme-value edges converge.
        let rng = Rng::new(RAY_SEED, 21);
        let ensemble = model
            .scatter_at(
                20.0_f64.to_radians(),
                Length::new(550.0e-9),
                &index,
                samples,
                &rng,
            )
            .expect("scatter");
        let (edge60, flux60, count60) =
            min_angle_and_flux(&ensemble, |r| direct_prism(r, is_60_prism));
        let (edge90, flux90, count90) =
            min_angle_and_flux(&ensemble, |r| direct_prism(r, is_90_prism));
        let edge60 = edge60.expect("60 deg prism rays");
        let edge90 = edge90.expect("90 deg prism rays");
        let error60 = edge60 - predicted60;
        let error90 = edge90 - predicted90;
        println!(
            "halo inner edges (N={samples}, random column): 60 deg prism: edge={:.4} deg, analytic={:.4} deg, error={:.4} deg, rays={count60}, flux={flux60:.3e}; 90 deg prism: edge={:.4} deg, analytic={:.4} deg, error={:.4} deg, rays={count90}, flux={flux90:.3e}",
            edge60.to_degrees(),
            predicted60.to_degrees(),
            error60.to_degrees(),
            edge90.to_degrees(),
            predicted90.to_degrees(),
            error90.to_degrees()
        );
        assert!(edge60 >= predicted60 - 1e-9);
        assert!(edge90 >= predicted90 - 1e-9);
        assert!(error60 <= previous_errors[0] + 1e-12);
        assert!(error90 <= previous_errors[1] + 1e-12);
        previous_errors = [error60, error90];
        assert!(count60 > 500);
        assert!(count90 > 500);
        if samples >= 160_000 {
            assert!(error60 <= tol, "60 deg edge too far above analytic");
            assert!(error90 <= tol, "90 deg edge too far above analytic");
        }
    }
    // Error decreases towards the analytic inner edge as samples grow.
    assert!(previous_errors[0] < 0.05_f64.to_radians());
    assert!(previous_errors[1] < 0.05_f64.to_radians());
    assert!(predicted90 > predicted60 + 0.3);
}

#[test]
fn red_is_inside_blue_via_dispersion() {
    let model = HaloModel::new(
        column(),
        OrientationDistribution::random(),
        TraceConfig::default(),
    )
    .expect("model");
    let model_rng = Rng::new(RAY_SEED, 22);
    let red_wl = Length::new(650.0e-9);
    let blue_wl = Length::new(450.0e-9);
    let red = model
        .scatter_at(
            20.0_f64.to_radians(),
            red_wl,
            &test_ice_index,
            80_000,
            &model_rng,
        )
        .expect("red");
    let blue = model
        .scatter_at(
            20.0_f64.to_radians(),
            blue_wl,
            &test_ice_index,
            80_000,
            &model_rng,
        )
        .expect("blue");

    let n_red = test_ice_index(red_wl);
    let n_blue = test_ice_index(blue_wl);
    assert!(n_red < n_blue);
    let analytic_red = minimum_deviation(n_red, PI / 3.0).expect("red prism");
    let analytic_blue = minimum_deviation(n_blue, PI / 3.0).expect("blue prism");
    assert!(analytic_red < analytic_blue);

    let (edge_red, ..) = min_angle_and_flux(&red, |r| direct_prism(r, is_60_prism));
    let (edge_blue, ..) = min_angle_and_flux(&blue, |r| direct_prism(r, is_60_prism));
    let edge_red = edge_red.expect("red edge");
    let edge_blue = edge_blue.expect("blue edge");
    println!(
        "dispersion: n_red={n_red:.4} analytic D={:.4} deg traced={:.4} deg; n_blue={n_blue:.4} analytic D={:.4} deg traced={:.4} deg; difference={:.4} deg",
        analytic_red.to_degrees(),
        edge_red.to_degrees(),
        analytic_blue.to_degrees(),
        edge_blue.to_degrees(),
        (edge_blue - edge_red).to_degrees()
    );
    let tol = 0.12_f64.to_radians();
    assert!((edge_red - analytic_red).abs() < tol);
    assert!((edge_blue - analytic_blue).abs() < tol);
    assert!(
        edge_red < edge_blue - 0.005,
        "red inner edge must be inside blue (smaller angle)"
    );
}

#[test]
fn parhelion_azimuth_follows_solar_elevation_relation() {
    let model = HaloModel::new(
        plate(),
        OrientationDistribution::plate_horizontal(),
        TraceConfig::default(),
    )
    .expect("model");
    let index = constant_index(N_ICE);
    let rng = Rng::new(RAY_SEED, 31);
    let mut previous = 0.0_f64;
    for &h_deg in &[0.0_f64, 10.0, 20.0, 30.0] {
        let h = h_deg.to_radians();
        let ensemble = model
            .scatter_at(h, Length::new(550.0e-9), &index, 60_000, &rng)
            .expect("scatter");
        let mut min_abs_az: Option<f64> = None;
        let mut positive = 0usize;
        let mut negative = 0usize;
        let mut max_elevation_error = 0.0_f64;
        let mut max_az = 0.0_f64;
        for ray in &ensemble.rays {
            if ray.internal_reflections != 0 {
                continue;
            }
            let PathKind::Transmitted { entry, exit } = ray.path else {
                continue;
            };
            if !is_60_prism(entry, exit) {
                continue;
            }
            let elevation = ray.direction.z.clamp(-1.0, 1.0).asin();
            max_elevation_error = max_elevation_error.max((elevation - h).abs());
            let az = ray.direction.y.atan2(ray.direction.x);
            if az >= 0.0 {
                positive += 1;
            } else {
                negative += 1;
            }
            max_az = max_az.max(az.abs());
            let abs_az = az.abs();
            min_abs_az = Some(match min_abs_az {
                Some(v) => v.min(abs_az),
                None => abs_az,
            });
        }
        let measured = min_abs_az.expect("parhelion rays");
        let analytic = parhelion_azimuth_offset(N_ICE, h).expect("analytic parhelion");
        println!(
            "parhelion h={h_deg:.0} deg: azimuth offset traced={:.4} deg, analytic={:.4} deg, max elevation error={:.2e} rad, rays +{positive}/-{negative}, max |az|={:.2} deg",
            measured.to_degrees(),
            analytic.to_degrees(),
            max_elevation_error,
            max_az.to_degrees()
        );
        assert!(
            (measured - analytic).abs() < 0.15_f64.to_radians(),
            "parhelion azimuth at h={h_deg}: traced {:.4} vs analytic {:.4} deg",
            measured.to_degrees(),
            analytic.to_degrees()
        );
        assert!(measured >= analytic - 1e-6);
        assert!(max_elevation_error < 1e-9, "vertical wave vector conserved");
        assert!(positive > 100 && negative > 100, "both parhelia appear");
        assert!(analytic >= previous);
        previous = analytic;
    }
    // As the sun rises the parhelion moves outward from the sun.
    let d0 = parhelion_azimuth_offset(N_ICE, 0.0).expect("h=0");
    let d30 = parhelion_azimuth_offset(N_ICE, 30.0_f64.to_radians()).expect("h=30");
    assert!(d30 > d0 + 0.1);
}

#[test]
fn energy_is_conserved_and_truncation_is_reported() {
    let shape = column();
    let index = constant_index(N_ICE);
    let rng = Rng::new(RAY_SEED, 41);
    let sun = sun_direction(25.0_f64.to_radians()).expect("sun");
    let orientation_dist = OrientationDistribution::random();

    // Per-ray: outgoing S0 + truncated S0 = 1, and |S1| <= S0.
    let config = TraceConfig::default();
    let mut worst_energy = 0.0_f64;
    for i in 0..2000u32 {
        let orientation = orientation_dist.sample(&rng, i, 0);
        let trace =
            trace_ray(&shape, &orientation, sun, N_ICE, &config, &rng, i, 0).expect("trace");
        let outgoing: f64 = trace.rays.iter().map(|r| r.s0).sum();
        let error = (outgoing + trace.truncated_s0 - 1.0).abs();
        worst_energy = worst_energy.max(error);
        for ray in &trace.rays {
            assert!(ray.s0 >= 0.0);
            assert!(
                ray.s1.abs() <= ray.s0 + 1e-12,
                "|S1| <= S0 violated: s0={} s1={}",
                ray.s0,
                ray.s1
            );
            assert!((ray.direction.norm() - 1.0).abs() < 1e-12);
        }
    }
    assert!(worst_energy < 1e-12, "per-ray energy error {worst_energy}");

    // Normal-incidence external reflectance is the Fresnel limit.
    let plate_shape = plate();
    let identity = Orientation::identity();
    let zenith_sun = Vec3::new(0.0, 0.0, 1.0);
    let expected_r = ((N_ICE - 1.0) / (N_ICE + 1.0)).powi(2);
    for i in 0..200u32 {
        let trace = trace_ray(
            &plate_shape,
            &identity,
            zenith_sun,
            N_ICE,
            &config,
            &rng,
            9000 + i,
            0,
        )
        .expect("trace");
        let external: Vec<_> = trace
            .rays
            .iter()
            .filter(|r| {
                r.path
                    == PathKind::ExternalReflection {
                        entry: FaceId::BasalTop,
                    }
            })
            .collect();
        assert_eq!(
            external.len(),
            1,
            "one external reflection at normal incidence"
        );
        let ray = external[0];
        assert!((ray.s0 - expected_r).abs() < 1e-12);
        assert!((ray.direction - Vec3::new(0.0, 0.0, -1.0)).norm() < 1e-12);
    }
    println!("normal-incidence Fresnel R = {expected_r:.10}");

    // Brewster-angle reflection from the top basal face is pure s polarization.
    let brewster = N_ICE.atan();
    let h_brewster = FRAC_PI_2 - brewster;
    let sun_brewster = sun_direction(h_brewster).expect("sun");
    let mut brewster_checked = 0usize;
    for i in 0..200u32 {
        let trace = trace_ray(
            &plate_shape,
            &identity,
            sun_brewster,
            N_ICE,
            &config,
            &rng,
            8000 + i,
            0,
        )
        .expect("trace");
        for ray in &trace.rays {
            if matches!(
                ray.path,
                PathKind::ExternalReflection {
                    entry: FaceId::BasalTop
                }
            ) {
                assert!(ray.s0 > 0.0);
                let ratio = ray.s1 / ray.s0;
                assert!(
                    (ratio - 1.0).abs() < 1e-6,
                    "Brewster reflection should be s-polarized, S1/S0={ratio}"
                );
                brewster_checked += 1;
            }
        }
    }
    assert!(brewster_checked > 20);
    println!("Brewster reflection checked on {brewster_checked} rays");

    // Ensemble energy: outgoing + truncated = mean projected area.
    let model = HaloModel::new(shape, orientation_dist, config).expect("model");
    let ensemble = model
        .scatter_at(
            25.0_f64.to_radians(),
            Length::new(550.0e-9),
            &index,
            5000,
            &rng,
        )
        .expect("ensemble");
    let total = ensemble.total_cross_section();
    println!(
        "default config N=5000: mean projected area={:.6e} m^2, outgoing={:.6e}, truncated={:.6e} (relative {:.3e})",
        ensemble.mean_projected_area,
        ensemble.outgoing_cross_section(),
        ensemble.truncated_cross_section,
        ensemble.truncated_cross_section / ensemble.mean_projected_area
    );
    assert!((total - ensemble.mean_projected_area).abs() <= 1e-11 * ensemble.mean_projected_area);
    assert!(ensemble.truncated_cross_section / ensemble.mean_projected_area < 0.01);

    // Truncating after one internal hit produces explicit, nonzero truncation
    // while still conserving the incident energy.
    let truncated_model = HaloModel::new(
        shape,
        orientation_dist,
        TraceConfig {
            max_internal_hits: 1,
            min_power: 1e-9,
        },
    )
    .expect("truncated model");
    let truncated = truncated_model
        .scatter_at(
            25.0_f64.to_radians(),
            Length::new(550.0e-9),
            &index,
            5000,
            &rng,
        )
        .expect("truncated ensemble");
    let relative_truncation = truncated.truncated_cross_section / truncated.mean_projected_area;
    println!(
        "max_internal_hits=1 N=5000: truncated={:.6e} m^2 (relative {:.4}), outgoing+truncated={:.6e}, mean area={:.6e}",
        truncated.truncated_cross_section,
        relative_truncation,
        truncated.total_cross_section(),
        truncated.mean_projected_area
    );
    assert!(relative_truncation > 1e-3);
    assert!(
        (truncated.total_cross_section() - truncated.mean_projected_area).abs()
            <= 1e-11 * truncated.mean_projected_area
    );

    // Power-threshold truncation also conserves the accounting.
    let threshold_model = HaloModel::new(
        shape,
        orientation_dist,
        TraceConfig {
            max_internal_hits: 16,
            min_power: 0.05,
        },
    )
    .expect("threshold model");
    let thresholded = threshold_model
        .scatter_at(
            25.0_f64.to_radians(),
            Length::new(550.0e-9),
            &index,
            2000,
            &rng,
        )
        .expect("thresholded ensemble");
    println!(
        "min_power=0.05 N=2000: truncated={:.6e} m^2 (relative {:.4}), total={:.6e}, mean area={:.6e}",
        thresholded.truncated_cross_section,
        thresholded.truncated_cross_section / thresholded.mean_projected_area,
        thresholded.total_cross_section(),
        thresholded.mean_projected_area
    );
    assert!(thresholded.truncated_cross_section > 0.0);
    assert!(
        (thresholded.total_cross_section() - thresholded.mean_projected_area).abs()
            <= 1e-11 * thresholded.mean_projected_area
    );
}

#[test]
fn invalid_inputs_return_errors_instead_of_panicking() {
    let shape = column();
    let orientation = Orientation::identity();
    let sun = Vec3::new(0.0, 0.0, 1.0);
    let rng = Rng::new(1, 2);
    let config = TraceConfig::default();
    assert!(HexPrism::new(Length::new(0.0), Length::new(1.0)).is_err());
    assert!(HexPrism::new(Length::new(f64::NAN), Length::new(1.0)).is_err());
    assert!(
        trace_ray(
            &shape,
            &orientation,
            Vec3::new(0.0, 0.0, 0.0),
            N_ICE,
            &config,
            &rng,
            0,
            0
        )
        .is_err()
    );
    assert!(trace_ray(&shape, &orientation, sun, 1.0, &config, &rng, 0, 0).is_err());
    assert!(
        trace_ray(
            &shape,
            &orientation,
            sun,
            N_ICE,
            &TraceConfig {
                max_internal_hits: 0,
                min_power: 1e-6,
            },
            &rng,
            0,
            0
        )
        .is_err()
    );
    assert!(minimum_deviation(N_ICE, 0.0).is_err());
    assert!(minimum_deviation(1.0, PI / 3.0).is_err());
    assert!(parhelion_azimuth_offset(N_ICE, FRAC_PI_2).is_err());
    assert!(circumzenith_sun_elevation_limit(1.5).is_err());
    assert!(OrientationDistribution::around_zenith(0.0).is_err());
    assert!(OrientationDistribution::around_horizon(-1.0).is_err());
    assert!(sun_direction(2.0).is_err());
    assert!(SkyGrid::uniform(0, 4).is_err());
    assert!(SkyGrid::from_edges(vec![0.0, 0.0], vec![-PI, PI]).is_err());
    assert!(Orientation::from_quat(Quat::new(0.0, 0.0, 0.0, 0.0)).is_err());
    let model = HaloModel::new(shape, OrientationDistribution::random(), config).expect("model");
    let index = constant_index(N_ICE);
    assert!(
        model
            .scatter_at(0.0, Length::new(550.0e-9), &index, 0, &rng)
            .is_err()
    );
    assert!(
        model
            .scatter_at(0.0, Length::new(0.0), &index, 10, &rng)
            .is_err()
    );
    assert!(
        model
            .scatter_at(0.0, Length::new(550.0e-9), &constant_index(0.9), 10, &rng)
            .is_err()
    );
}

#[test]
fn orientation_distributions_are_normalized_and_sample_correctly() {
    // Uniform random orientation.
    let random = OrientationDistribution::random();
    let density = random
        .axis_density(Vec3::new(0.3, -0.4, 0.5))
        .expect("density");
    assert!((density - 1.0 / (4.0 * PI)).abs() < 1e-15);
    let orient = Orientation::from_axis_angle(Vec3::new(1.0, 2.0, 3.0), 0.4).expect("orient");
    let od = random
        .orientation_density(&orient)
        .expect("orientation density");
    assert!((od - 1.0 / (8.0 * PI * PI)).abs() < 1e-15);

    // Continuous distributions integrate to 1 over the sphere and match the
    // analytic/quadrature moments in Monte Carlo samples.
    let rng = Rng::new(RAY_SEED, 51);
    let n_samples = 60_000u32;
    for &kappa in &[0.5_f64, 4.0, 25.0] {
        let dist = OrientationDistribution::around_zenith(kappa).expect("around zenith");
        let mass = 2.0
            * PI
            * simpson(
                |mu| {
                    dist.axis_density(Vec3::new((1.0 - mu * mu).max(0.0).sqrt(), 0.0, mu))
                        .expect("density")
                },
                -1.0,
                1.0,
                4000,
            );
        assert!(
            (mass - 1.0).abs() < 1e-8,
            "zenith kappa={kappa} mass={mass}"
        );
        let expected_mean = 1.0 + 2.0 / (2.0 * kappa).exp_m1() - 1.0 / kappa;
        let expected_sq = 1.0 - 2.0 * expected_mean / kappa;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for i in 0..n_samples {
            let o = dist.sample(&rng, i, 0);
            let c = o.c_axis();
            assert!((c.norm() - 1.0).abs() < 1e-12);
            sum += c.z;
            sum_sq += c.z * c.z;
        }
        let mean = sum / f64::from(n_samples);
        let mean_sq = sum_sq / f64::from(n_samples);
        let variance = (expected_sq - expected_mean * expected_mean).max(0.0);
        let sigma = 5.0 * (variance / f64::from(n_samples)).sqrt();
        println!(
            "around_zenith kappa={kappa}: mass={mass:.12}, mean c_z={mean:.5} (expected {expected_mean:.5} +- {sigma:.5}), mean c_z^2={mean_sq:.5} (expected {expected_sq:.5})"
        );
        assert!((mean - expected_mean).abs() < sigma + 1e-9);
        let sigma_sq = 5.0 * ((expected_sq.max(0.0) / f64::from(n_samples)).sqrt());
        assert!((mean_sq - expected_sq).abs() < sigma_sq + 1e-6);
    }

    for &kappa in &[0.5_f64, 4.0, 16.0] {
        let dist = OrientationDistribution::around_horizon(kappa).expect("around horizon");
        let mass = 2.0
            * PI
            * simpson(
                |mu| {
                    dist.axis_density(Vec3::new((1.0 - mu * mu).max(0.0).sqrt(), 0.0, mu))
                        .expect("density")
                },
                -1.0,
                1.0,
                4000,
            );
        assert!(
            (mass - 1.0).abs() < 1e-8,
            "horizon kappa={kappa} mass={mass}"
        );
        // Independent quadrature for E[mu^2]: integrate mu^2 p, with spherical
        // weighting 2 pi dmu; p is the density per sr.
        let norm = simpson(|mu| (-kappa * mu * mu).exp(), -1.0, 1.0, 4000);
        let second = simpson(|mu| mu * mu * (-kappa * mu * mu).exp(), -1.0, 1.0, 4000) / norm;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for i in 0..n_samples {
            let o = dist.sample(&rng, i, 0);
            let c = o.c_axis();
            assert!((c.norm() - 1.0).abs() < 1e-12);
            sum += c.z;
            sum_sq += c.z * c.z;
        }
        let mean = sum / f64::from(n_samples);
        let mean_sq = sum_sq / f64::from(n_samples);
        let sigma_mean = 5.0 * (second / f64::from(n_samples)).sqrt();
        let sigma_sq = 5.0 * ((second / f64::from(n_samples)).sqrt());
        println!(
            "around_horizon kappa={kappa}: mass={mass:.12}, mean c_z={mean:.5} (expected 0 +- {sigma_mean:.5}), mean c_z^2={mean_sq:.5} (expected {second:.5} +- {sigma_sq:.5})"
        );
        assert!(mean.abs() < sigma_mean + 1e-9);
        assert!((mean_sq - second).abs() < sigma_sq + 1e-6);
    }

    // Random-sphere moments: each component has mean 0 and variance 1/3.
    let mut sum = Vec3::new(0.0, 0.0, 0.0);
    let mut sum_sq = Vec3::new(0.0, 0.0, 0.0);
    for i in 0..n_samples {
        let o = random.sample(&rng, 10_000 + i, 0);
        let c = o.c_axis();
        assert!((c.norm() - 1.0).abs() < 1e-12);
        sum = sum + c;
        sum_sq = sum_sq + Vec3::new(c.x * c.x, c.y * c.y, c.z * c.z);
    }
    let nf = f64::from(n_samples);
    for (label, mean, sq) in [
        ("x", sum.x / nf, sum_sq.x / nf),
        ("y", sum.y / nf, sum_sq.y / nf),
        ("z", sum.z / nf, sum_sq.z / nf),
    ] {
        assert!(
            mean.abs() < 5.0 * (1.0 / 3.0 / nf).sqrt(),
            "random orientation component {label} mean {mean}"
        );
        assert!(
            (sq - 1.0 / 3.0).abs() < 5.0 * (0.2_f64 / nf).sqrt(),
            "random orientation component {label} second moment {sq}"
        );
    }

    // Degenerate distributions.
    let horizontal_plate = OrientationDistribution::plate_horizontal();
    assert!(
        horizontal_plate
            .axis_density(Vec3::new(0.0, 0.0, 1.0))
            .is_none()
    );
    for i in 0..1000u32 {
        let o = horizontal_plate.sample(&rng, 30_000 + i, 0);
        assert!((o.c_axis() - Vec3::new(0.0, 0.0, 1.0)).norm() < 1e-12);
    }
    let horizontal_column = OrientationDistribution::column_horizontal();
    assert!(
        horizontal_column
            .axis_density(Vec3::new(1.0, 0.0, 0.0))
            .is_none()
    );
    let mut quadrant_counts = [0usize; 4];
    for i in 0..1000u32 {
        let o = horizontal_column.sample(&rng, 40_000 + i, 0);
        let c = o.c_axis();
        assert!(c.z.abs() < 1e-12);
        assert!((c.norm() - 1.0).abs() < 1e-12);
        let q = ((c.x < 0.0) as usize) * 2 + ((c.y < 0.0) as usize);
        quadrant_counts[q] += 1;
    }
    assert!(quadrant_counts.iter().all(|&v| v > 150), "azimuth uniform");
}

#[test]
fn projected_area_identity_and_random_rotation_invariance() {
    // Exact projected areas of a horizontal plate.
    let shape = plate();
    let identity = Orientation::identity();
    let r = shape.circumradius.value();
    let h = shape.height.value();
    let basal_area = 1.5 * 3.0_f64.sqrt() * r * r;
    let zenith_area = shape
        .projected_area(&identity, Vec3::new(0.0, 0.0, 1.0))
        .expect("projected area")
        .value();
    assert!((zenith_area - basal_area).abs() < 1e-15 * basal_area);
    let side_area = shape
        .projected_area(&identity, Vec3::new(1.0, 0.0, 0.0))
        .expect("projected area")
        .value();
    assert!((side_area - 2.0 * r * h).abs() < 1e-15 * side_area);

    // Mean projected area over uniform random orientations = S / 4 (Cauchy).
    let model = HaloModel::new(
        column(),
        OrientationDistribution::random(),
        TraceConfig::default(),
    )
    .expect("model");
    let index = constant_index(N_ICE);
    let rng_base = Rng::new(RAY_SEED, 61);
    let n_base = 40_000u32;
    let base = model
        .scatter_at(
            20.0_f64.to_radians(),
            Length::new(550.0e-9),
            &index,
            n_base,
            &rng_base,
        )
        .expect("base ensemble");
    let expected_mean = model.shape.surface_area().value() / 4.0;
    let relative_mean_error = (base.mean_projected_area - expected_mean).abs() / expected_mean;
    println!(
        "random orientation mean projected area={:.6e} m^2, Cauchy S/4={:.6e} m^2, relative error={:.4}",
        base.mean_projected_area, expected_mean, relative_mean_error
    );
    assert!(relative_mean_error < 0.01);

    // Rotating every sampled crystal by a fixed world rotation must leave the
    // uniform orientation distribution unchanged (statistically identical
    // radial scattering distribution around the sun).
    let rotation = Quat::from_axis_angle(Vec3::new(0.3, -0.5, 0.8), 0.7);
    let sun = sun_direction(20.0_f64.to_radians()).expect("sun");
    let rng_rot = Rng::new(RAY_SEED, 62);
    let n_rot = 40_000u32;
    let mut rotated_rays = Vec::new();
    let mut rotated_mean_area = 0.0;
    let mut rotated_truncated = 0.0;
    for i in 0..n_rot {
        let orientation = OrientationDistribution::random().sample(&rng_rot, i, 0);
        let orientation = orientation.rotated_by(rotation).expect("rotated");
        let trace = trace_ray(
            &model.shape,
            &orientation,
            sun,
            N_ICE,
            &model.trace,
            &rng_rot,
            i,
            0,
        )
        .expect("trace");
        let weight = trace.projected_area.value() / f64::from(n_rot);
        rotated_mean_area += weight;
        rotated_truncated += trace.truncated_s0 * weight;
        for ray in trace.rays {
            rotated_rays.push(WeightedRay {
                direction: ray.direction,
                s0: ray.s0 * weight,
                s1: ray.s1 * weight,
                path: ray.path,
                internal_reflections: ray.internal_reflections,
            });
        }
    }
    let rotated = ScatteredEnsemble {
        rays: rotated_rays,
        samples: n_rot,
        wavelength: Length::new(550.0e-9),
        sun_direction: sun,
        mean_projected_area: rotated_mean_area,
        truncated_cross_section: rotated_truncated,
    };

    let radial = |ensemble: &ScatteredEnsemble| -> Vec<f64> {
        let mut bins = vec![0.0_f64; 18];
        for ray in &ensemble.rays {
            let theta = scattering_angle(ensemble.sun_direction, ray.direction).to_degrees();
            let k = ((theta / 10.0).floor() as usize).min(17);
            bins[k] += ray.s0;
        }
        bins
    };
    let base_radial = radial(&base);
    let rotated_radial = radial(&rotated);
    let base_total: f64 = base_radial.iter().sum();
    let rotated_total: f64 = rotated_radial.iter().sum();
    println!(
        "rotation invariance: total cross-section base={:.6e} m^2, rotated={:.6e} m^2 (ratio {:.4})",
        base_total,
        rotated_total,
        rotated_total / base_total
    );
    assert!((rotated_total / base_total - 1.0).abs() < 0.02);
    let mut worst_relative = 0.0_f64;
    for (a, b) in base_radial.iter().zip(rotated_radial.iter()) {
        let combined = a + b;
        if combined > 0.0 {
            let relative = (a - b).abs() / combined;
            worst_relative = worst_relative.max(relative);
            println!("  radial bin: base={a:.3e} rotated={b:.3e} rel_diff={relative:.3}");
        }
    }
    println!("rotation invariance: worst radial-bin relative difference = {worst_relative:.3}");
    assert!(
        worst_relative < 0.12,
        "radial distribution changed under rotation"
    );

    // The rotated sky distribution on a grid also has the same integrated flux.
    let grid = SkyGrid::uniform(36, 72).expect("grid");
    let sky_base = base.to_sky_distribution(&grid).expect("sky base");
    let sky_rot = rotated.to_sky_distribution(&grid).expect("sky rotated");
    assert!((sky_base.integrated_s0() - base_total).abs() < 1e-12);
    assert!((sky_rot.integrated_s0() - rotated_total).abs() < 1e-12);
}

#[test]
fn sky_distribution_is_per_solid_angle_and_conserves_flux() {
    let model = HaloModel::new(
        column(),
        OrientationDistribution::random(),
        TraceConfig::default(),
    )
    .expect("model");
    let index = constant_index(N_ICE);
    let rng = Rng::new(RAY_SEED, 71);
    let samples = 20_000;
    let ensemble = model
        .scatter_at(
            20.0_f64.to_radians(),
            Length::new(550.0e-9),
            &index,
            samples,
            &rng,
        )
        .expect("ensemble");
    let coarse_grid = SkyGrid::uniform(18, 36).expect("coarse grid");
    let fine_grid = SkyGrid::uniform(36, 72).expect("fine grid");
    let coarse = ensemble.to_sky_distribution(&coarse_grid).expect("coarse");
    let fine = ensemble.to_sky_distribution(&fine_grid).expect("fine");
    // The convenience method gives the same binned distribution for the same
    // deterministic seed/stream.
    let via_model = model
        .sky_distribution(
            20.0_f64.to_radians(),
            Length::new(550.0e-9),
            &index,
            samples,
            &coarse_grid,
            &rng,
        )
        .expect("sky distribution via model");
    assert_eq!(via_model, coarse);
    assert_eq!(coarse.s0.len(), 18 * 36);
    assert_eq!(fine.s0.len(), 36 * 72);
    assert!((coarse.integrated_s0() - coarse.outgoing_cross_section).abs() < 1e-15);
    assert!((fine.integrated_s0() - fine.outgoing_cross_section).abs() < 1e-15);
    assert!((coarse.outgoing_cross_section - ensemble.outgoing_cross_section()).abs() < 1e-15);
    assert!((coarse.mean_projected_area - ensemble.mean_projected_area).abs() < 1e-15);

    // Refining the grid splits each coarse cell into 2x2 fine cells; the
    // integral over the four fine cells equals the coarse cell value.
    let mut worst = 0.0_f64;
    for i_el in 0..18 {
        for i_az in 0..36 {
            let coarse_value =
                coarse.s0[i_el * 36 + i_az] * coarse.grid.cell_solid_angle(i_el, i_az);
            let mut fine_sum = 0.0;
            for d_el in 0..2 {
                for d_az in 0..2 {
                    let fe = 2 * i_el + d_el;
                    let fa = 2 * i_az + d_az;
                    fine_sum += fine.s0[fe * 72 + fa] * fine.grid.cell_solid_angle(fe, fa);
                }
            }
            let scale = coarse_value.abs().max(1e-30);
            worst = worst.max((coarse_value - fine_sum).abs() / scale);
        }
    }
    assert!(worst < 1e-12, "grid refinement changed cell flux: {worst}");

    // The binned density in a cell equals the directly summed ray weights in
    // that cell divided by its solid angle (per solid angle, m^2 sr^-1).
    let naz = coarse.grid.n_azimuth();
    let mut best_idx = 0usize;
    for (idx, value) in coarse.s0.iter().enumerate() {
        if *value > coarse.s0[best_idx] {
            best_idx = idx;
        }
    }
    let i_el = best_idx / naz;
    let i_az = best_idx % naz;
    let el_lo = coarse.grid.elevations[i_el];
    let el_hi = coarse.grid.elevations[i_el + 1];
    let az_lo = coarse.grid.azimuths[i_az];
    let az_hi = coarse.grid.azimuths[i_az + 1];
    let mut direct_weight = 0.0;
    for ray in &ensemble.rays {
        let u = ray.direction * (1.0 / ray.direction.norm());
        let el = u.z.clamp(-1.0, 1.0).asin();
        let az = u.y.atan2(u.x);
        if el >= el_lo && el < el_hi && az >= az_lo && az < az_hi {
            direct_weight += ray.s0;
        }
    }
    let omega = coarse.grid.cell_solid_angle(i_el, i_az);
    let expected_density = direct_weight / omega;
    println!(
        "brightest coarse cell ({i_el},{i_az}): binned density={:.6e}, direct sum weight/omega={:.6e} m^2/sr",
        coarse.s0[best_idx], expected_density
    );
    assert!(direct_weight > 0.0);
    assert!(
        (coarse.s0[best_idx] - expected_density).abs() <= 1e-12 * expected_density.abs().max(1e-30)
    );
    assert_eq!(
        coarse.s0_at_direction(coarse.grid.cell_center_direction(i_el, i_az)),
        Some(coarse.s0[best_idx])
    );
}

/// A grid over part of the sky must drop the rays outside it, not pile them up in its edge cells:
/// inside the window it has to agree with the full-sky grid cell by cell.
#[test]
fn partial_sky_grid_matches_the_full_grid() {
    let model = HaloModel::new(
        HexPrism::plate(length_um(50.0), length_um(30.0)).expect("shape"),
        OrientationDistribution::random(),
        TraceConfig::default(),
    )
    .expect("model");
    let rng = Rng::new(RAY_SEED, 0);
    let ensemble = model
        .scatter_at(0.35, Length::new(550e-9), &|_| N_ICE, 4000, &rng)
        .expect("ensemble");
    let full = SkyGrid::uniform(36, 72).expect("grid");
    let window = SkyGrid::from_edges(
        full.elevations[15..=28].to_vec(),
        full.azimuths[30..=45].to_vec(),
    )
    .expect("window");
    let all = ensemble.to_sky_distribution(&full).expect("full sky");
    let part = ensemble.to_sky_distribution(&window).expect("window");
    for i in 0..window.n_elevation() {
        for j in 0..window.n_azimuth() {
            let a = part.s0[i * window.n_azimuth() + j];
            let b = all.s0[(i + 15) * full.n_azimuth() + j + 30];
            assert!((a - b).abs() <= 1e-9 * b, "cell {i},{j}: {a} vs {b}");
        }
    }
}
