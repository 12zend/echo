//! Planet from space (T-0100): the sea sampler, the glint position, the vacuum limit of the ground
//! reflection, the determinism, and the geometry of the image.
//!
//! The reference values are independent of the implementation: a midpoint quadrature of the BRDF
//! over the hemisphere (the sampler is checked against it), the mirror point solved by bisection on
//! the great circle of the sun and the observer, the single-bounce term `f cosθ` of the vacuum
//! limit, and the invariance of the water body's BRDF under a rotation about the vertical.
//!
//! Terms: PH-08-024, PH-18-054

use std::f64::consts::{PI, TAU};
use std::path::Path;

use echo_cli::atmos::{AtmosphereModel, SpectralAtmosphere, atmosphere_model, spectral_atmosphere};
use echo_cli::planet_view::{
    Camera, Coverage, LocalFrame, PlanetFile, PlanetGround, SeaMask, SeaSpec,
    VACUUM_PRESSURE_FACTOR, body_brdf, enu_to_fixed, from_lat_lon, render_planet_view, unit,
    wavelength_nodes_nm,
};
use echo_cli::{default_params, load_registry};
use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Area, Length, Radiance};
use echo_geo::terrain::{TerrainModel, TerrainParams};
use echo_light::atmosphere::shell::{AtmosphereNode, SphericalAtmosphere};
use echo_light::atmosphere::space::space_radiance;
use echo_light::atmosphere::trace::{GroundReflectance, SkySettings, SunBeam};
use echo_params::ParamSet;

fn params_dir() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../params"))
}

fn params() -> ParamSet {
    let registry = load_registry(params_dir()).expect("registry");
    default_params(&registry).expect("defaults")
}

/// The US1976 atmosphere with its Rayleigh and ozone cross sections multiplied by `factor`.
///
/// The optical depths of the air and the ozone are linear in their densities, so this is the
/// same atmosphere as the surface pressure multiplied by `factor` (the registry does not accept
/// a pressure below 5 kPa, so the cross sections are scaled instead).
fn thin_atmosphere(model: &AtmosphereModel, lambda_m: f64, factor: f64) -> SpectralAtmosphere {
    let s = spectral_atmosphere(model, lambda_m).expect("spectral");
    let a = &s.atmosphere;
    let nodes: Vec<AtmosphereNode> = model
        .profile
        .nodes()
        .iter()
        .map(|n| AtmosphereNode {
            altitude: n.altitude.length(),
            air_number_density: n.air_number_density,
            ozone_number_density: n.ozone_number_density,
            temperature: n.temperature,
        })
        .collect();
    let h_ref = 1.0e4;
    let sigma_r = Area::new(a.scattering(h_ref) / a.air_number_density(h_ref) * factor);
    let sigma_o3: Vec<Area> = nodes
        .iter()
        .map(|n| {
            let h = n.altitude.value();
            let o3 = a.ozone_number_density(h);
            let sigma = if o3 > 0.0 { a.absorption(h) / o3 } else { 0.0 };
            Area::new(sigma * factor)
        })
        .collect();
    let atmosphere =
        SphericalAtmosphere::new(Length::new(model.radius_m), &nodes, sigma_r, &sigma_o3)
            .expect("thin atmosphere");
    SpectralAtmosphere {
        lambda_m,
        atmosphere,
        king: s.king,
    }
}

fn sea(wind_m_s: f64, lambda_nm: f64, upwind_rad: f64) -> SeaSpec {
    SeaSpec::new(lambda_nm * 1e-9, wind_m_s, upwind_rad).expect("sea")
}

/// Vector helpers on `[f64; 3]` for the tests.
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f64; 3], k: f64) -> [f64; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn len3(a: [f64; 3]) -> [Length; 3] {
    [Length::new(a[0]), Length::new(a[1]), Length::new(a[2])]
}

/// Midpoint quadrature of `∫ f(wi, wo) cosθ_i dω_i` over the upper hemisphere of `wi`.
fn hemispherical_integral(sea: &SeaSpec, wo: Vec3<f64>, n_theta: usize, n_phi: usize) -> f64 {
    let dt = 0.5 * PI / n_theta as f64;
    let dp = TAU / n_phi as f64;
    let mut sum = 0.0;
    for i in 0..n_theta {
        let th = (i as f64 + 0.5) * dt;
        let (st, ct) = th.sin_cos();
        for j in 0..n_phi {
            let ph = (j as f64 + 0.5) * dp;
            let wi = Vec3::new(st * ph.cos(), st * ph.sin(), ct);
            sum += sea.brdf_local(wi, wo) * ct * st * dt * dp;
        }
    }
    sum
}

/// Mean and standard error of the sampler's throughput, with the branch and weight given.
fn sampled_mean(
    sea: &SeaSpec,
    wo: Vec3<f64>,
    n: u32,
    branch: f64,
    glint_weight: f64,
    seed: u64,
) -> (f64, f64) {
    let rng = Rng::new(seed, 0);
    let (mut s1, mut s2) = (0.0, 0.0);
    for p in 0..n {
        let u1 = rng.uniform_f64(p, 0, 0);
        let u2 = rng.uniform_f64(p, 1, 0);
        let (_wi, thr) = sea.sample_local(wo, u1, u2, branch, glint_weight);
        s1 += thr;
        s2 += thr * thr;
    }
    let nf = f64::from(n);
    let mean = s1 / nf;
    let var = (s2 / nf - mean * mean).max(0.0);
    (mean, (var / nf).sqrt())
}

#[test]
fn local_frame_is_right_handed_and_orthonormal() {
    // Equator, longitude 0: north is +z, east is +y, the vertical is +x.
    for &(p, az) in &[
        ([1.0, 0.0, 0.0], 0.0),
        ([0.6, 0.48, 0.64], 0.7),
        ([-0.2, 0.3, -0.93], 2.4),
    ] {
        let f = LocalFrame::at(p, az);
        assert!((dot(f.u, f.u) - 1.0).abs() < 1e-12);
        assert!((dot(f.c, f.c) - 1.0).abs() < 1e-12);
        assert!(dot(f.u, f.n).abs() < 1e-12 && dot(f.c, f.n).abs() < 1e-12);
        // u × c = n (right-handed).
        let cross = [
            f.u[1] * f.c[2] - f.u[2] * f.c[1],
            f.u[2] * f.c[0] - f.u[0] * f.c[2],
            f.u[0] * f.c[1] - f.u[1] * f.c[0],
        ];
        for (c, n) in cross.iter().zip(f.n) {
            assert!((c - n).abs() < 1e-12);
        }
    }
    let f = LocalFrame::at([1.0, 0.0, 0.0], 0.0);
    // Upwind at azimuth 0 is north (+z) on the equator at longitude 0.
    assert!((f.u[2] - 1.0).abs() < 1e-12);
}

#[test]
fn sun_direction_from_the_local_frame_has_the_stated_azimuth() {
    // Altitude 0, azimuth 90° (east) at longitude 0, the equator: +y.
    let e = enu_to_fixed(0.0, 0.0, 0.0, PI / 2.0);
    assert!(e[1] > 1.0 - 1e-12);
    // Altitude 90° is the local vertical (+x at the equator, lon 0).
    let up = enu_to_fixed(0.0, 0.0, PI / 2.0, 0.3);
    assert!((up[0] - 1.0).abs() < 1e-12);
}

#[test]
fn sea_sampler_matches_hemispherical_quadrature_within_5_sigma() {
    // Wind 7 m/s, observer 37° from the vertical, not on the plane of symmetry.
    let s = sea(7.0, 550.0, 0.7);
    let wo = Vec3::new(0.3, -0.5, 0.8).normalized();
    let quad = hemispherical_integral(&s, wo, 400, 1000);
    let n = 200_000;
    let (mean, se) = sampled_mean(&s, wo, n, 0.5, 0.5, 2026);
    eprintln!(
        "sea directional albedo: quadrature {quad:.6e}, sampler {mean:.6e} ± {se:.2e} ({:.2} sigma)",
        (mean - quad) / se
    );
    assert!(
        (mean - quad).abs() < 5.0 * se,
        "sampler {mean} vs quadrature {quad}, se {se}"
    );
    // The glint is a visible part of the albedo: check that the test does test the glint.
    let body_only = {
        let mut sum = 0.0;
        let (n_t, n_p) = (400, 1000);
        let dt = 0.5 * PI / n_t as f64;
        let dp = TAU / n_p as f64;
        for i in 0..n_t {
            let th = (i as f64 + 0.5) * dt;
            let (st, ct) = th.sin_cos();
            for j in 0..n_p {
                let ph = (j as f64 + 0.5) * dp;
                let wi = Vec3::new(st * ph.cos(), st * ph.sin(), ct);
                sum += body_brdf(&s.body, wi, wo) * ct * st * dt * dp;
            }
        }
        sum
    };
    assert!(
        body_only < quad,
        "the glint must contribute: body {body_only}, total {quad}"
    );
}

#[test]
fn a_wrong_branch_weight_is_detected() {
    // Branch probability 0.3 with the density weight 0.5: the estimator is biased, and the test
    // must see it (the weights are the thing being checked).
    let s = sea(7.0, 550.0, 0.7);
    let wo = Vec3::new(0.3, -0.5, 0.8).normalized();
    let quad = hemispherical_integral(&s, wo, 400, 1000);
    let (mean, se) = sampled_mean(&s, wo, 200_000, 0.3, 0.5, 7);
    eprintln!(
        "wrong weights: sampler {mean:.6e} ± {se:.2e} vs quadrature {quad:.6e} ({:.1} sigma)",
        (mean - quad) / se
    );
    assert!(
        (mean - quad).abs() > 5.0 * se,
        "the wrong weights must be detected"
    );
}

#[test]
fn body_brdf_is_invariant_under_rotation_about_the_vertical() {
    let s = sea(7.0, 550.0, 0.0);
    let (wi, wo) = (
        Vec3::new(0.5, 0.2, 0.84).normalized(),
        Vec3::new(-0.3, 0.6, 0.74).normalized(),
    );
    let a = body_brdf(&s.body, wi, wo);
    for &rot in &[0.0_f64, 0.9, 2.2, -1.4] {
        let (sn, cs) = rot.sin_cos();
        let r = |v: Vec3<f64>| Vec3::new(cs * v.x - sn * v.y, sn * v.x + cs * v.y, v.z);
        let b = body_brdf(&s.body, r(wi), r(wo));
        assert!(
            (a - b).abs() <= 1e-12 * a.abs().max(1e-300),
            "rotation {rot}: {a} vs {b}"
        );
    }
    assert!(a > 0.0);
}

#[test]
fn glint_is_brightest_at_the_mirror_point_and_spreads_with_wind() {
    let p = params();
    let radius = atmosphere_model(&p).expect("model").radius_m;
    let altitude = 35_786_000.0;
    let nadir = unit([0.8, -0.1, 0.4]);
    let sun = unit([0.5, 0.2, 0.8]);
    let observer = scale(nadir, radius + altitude);

    // The mirror point, solved independently: on the great circle of the sun and the observer,
    // the point where the angle to the sun equals the angle to the observer.
    let t_dir = unit(sub(sun, scale(nadir, dot(sun, nadir))));
    let on_circle = |theta: f64| {
        let (st, ct) = theta.sin_cos();
        [
            ct * nadir[0] + st * t_dir[0],
            ct * nadir[1] + st * t_dir[1],
            ct * nadir[2] + st * t_dir[2],
        ]
    };
    let misfit = |theta: f64| {
        let n = on_circle(theta);
        let b = unit(sub(observer, scale(n, radius)));
        dot(sun, n) - dot(b, n)
    };
    let mut lo = -PI / 2.0 + 1e-6;
    let mut hi = PI / 2.0 - 1e-6;
    // Bracket a sign change on a coarse scan of the visible arc.
    let scan: Vec<f64> = (0..=4000)
        .map(|k| -PI / 2.0 + PI * k as f64 / 4000.0)
        .collect();
    let mut bracket = None;
    for w in scan.windows(2) {
        if misfit(w[0]) * misfit(w[1]) < 0.0 && dot(sun, on_circle(w[0])) > 0.0 {
            bracket = Some((w[0], w[1]));
            break;
        }
    }
    let (a0, b0) = bracket.expect("a mirror point on the visible arc");
    lo = lo.max(a0);
    hi = hi.min(b0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if misfit(lo) * misfit(mid) <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let mirror = on_circle(0.5 * (lo + hi));
    let mirror = scale(mirror, radius);

    let (w, h) = (128, 128);
    let camera = Camera::new(nadir, radius, altitude, 1.2, w, h);
    let mut widths = Vec::new();
    for wind in [3.0, 10.0] {
        let ground = PlanetGround {
            coverage: Coverage::Uniform(true),
            sea: sea(wind, 550.0, 0.0),
            land_albedo: 0.2,
        };
        let mut values = vec![0.0; w * h];
        for py in 0..h {
            for px in 0..w {
                let d = camera.ray_direction(px, py);
                // First intersection of the ray with the sphere.
                let b = dot(camera.observer, d);
                let c = dot(camera.observer, camera.observer) - radius * radius;
                let disc = b * b - c;
                if disc < 0.0 {
                    continue;
                }
                let t = -b - disc.sqrt();
                let pt = [
                    camera.observer[0] + t * d[0],
                    camera.observer[1] + t * d[1],
                    camera.observer[2] + t * d[2],
                ];
                let to_obs = unit(sub(camera.observer, pt));
                let cos_s = dot(unit(pt), sun);
                if cos_s <= 0.0 {
                    continue;
                }
                values[py * w + px] = ground.brdf(pt, sun, to_obs) * cos_s;
            }
        }
        let (mut bx, mut by, mut bv) = (0, 0, f64::NEG_INFINITY);
        for py in 0..h {
            for px in 0..w {
                if values[py * w + px] > bv {
                    bv = values[py * w + px];
                    bx = px;
                    by = py;
                }
            }
        }
        if wind == 3.0 {
            let (x, y) = camera.project(mirror).expect("mirror point in view");
            let dx = x - (bx as f64 + 0.5);
            let dy = y - (by as f64 + 0.5);
            let dist = (dx * dx + dy * dy).sqrt();
            eprintln!(
                "brightest pixel ({bx}, {by}), mirror point at ({x:.2}, {y:.2}): {dist:.3} px"
            );
            assert!(
                dist <= 1.0,
                "the glint centre is {dist} px from the mirror point"
            );
        }
        // Angular spread: the number of pixels above half of the peak.
        let half = 0.5 * bv;
        widths.push(values.iter().filter(|v| **v >= half).count());
    }
    eprintln!(
        "pixels above half peak: 3 m/s {}, 10 m/s {}",
        widths[0], widths[1]
    );
    assert!(widths[1] > widths[0], "the glint spreads with the wind");
}

#[test]
fn ground_reflection_matches_brdf_times_sun_cosine_in_vacuum() {
    // Surface pressure × 1e-6: the atmosphere is absent to the precision of the test. Then the
    // ground's radiance is the direct term `f(sun, observer) cosθ_sun` (flux 1), and the night
    // side gives zero.
    let p = params();
    let model = atmosphere_model(&p).expect("model");
    let spectral = thin_atmosphere(&model, 550e-9, VACUUM_PRESSURE_FACTOR);
    let radius = model.radius_m;
    let altitude = 35_786_000.0;
    let nadir = unit([0.1, 0.6, 0.8]);
    let observer = scale(nadir, radius + altitude);
    let sun = unit([0.4, 0.5, 0.75]);
    let beam = SunBeam {
        propagation: scale(sun, -1.0),
        flux: Radiance::new(1.0),
    };
    let sea_ground = PlanetGround {
        coverage: Coverage::Uniform(true),
        sea: sea(7.0, 550.0, 1.0),
        land_albedo: 0.2,
    };
    let land_ground = PlanetGround {
        coverage: Coverage::Uniform(false),
        ..sea_ground
    };
    // An orthonormal basis of the tangent plane at the nadir.
    let e1 = unit(sub([0.0, 0.0, 1.0], scale(nadir, nadir[2])));
    let e2 = [
        nadir[1] * e1[2] - nadir[2] * e1[1],
        nadir[2] * e1[0] - nadir[0] * e1[2],
        nadir[0] * e1[1] - nadir[1] * e1[0],
    ];
    let settings = |seed: u64| SkySettings {
        ground_albedo: 0.0,
        king: spectral.king,
        polarized: true,
        paths: 64,
        seed,
        max_scatterings: None,
    };
    let (mut lit_sea, mut lit_land, mut night) = (0, 0, 0);
    // A deterministic spread of points over the visible cap (a golden-angle spiral).
    for k in 0..120usize {
        // Offsets up to tan 76° from the nadir. The visible cap ends at 81.3° (R/(R+h) = 0.151),
        // and the sun is 17.6° from the nadir, so the night side (more than 90° from the sun)
        // starts at about 72° from the nadir and lies inside the cap.
        let r = 4.0 * (k as f64 + 0.5) / 120.0;
        let phi = k as f64 * 2.399_963_229_728_653;
        let (sp, cp) = phi.sin_cos();
        let n = unit([
            nadir[0] + r * (cp * e1[0] + sp * e2[0]),
            nadir[1] + r * (cp * e1[1] + sp * e2[1]),
            nadir[2] + r * (cp * e1[2] + sp * e2[2]),
        ]);
        let sun_cos = dot(n, sun);
        if sun_cos.abs() < 0.05 {
            continue;
        }
        let point = scale(n, radius);
        let to_obs = unit(sub(observer, point));
        let d = unit(sub(point, observer));
        let is_sea = k % 2 == 0;
        let ground = if is_sea { &sea_ground } else { &land_ground };
        let expected = if sun_cos > 0.0 {
            ground.brdf(point, sun, to_obs) * sun_cos
        } else {
            0.0
        };
        let est = space_radiance(
            &spectral.atmosphere,
            &beam,
            len3(observer),
            scale(d, -1.0),
            &settings(9 + k as u64),
            ground,
        );
        let got = est.stokes[0];
        let tol = 1e-3 * expected.abs() + 5.0 * est.std_error[0] + 1e-12;
        assert!(
            (got - expected).abs() <= tol,
            "point {k} ({}): got {got:.6e}, expected {expected:.6e}, se {:.2e}",
            if is_sea { "sea" } else { "land" },
            est.std_error[0]
        );
        match (sun_cos > 0.0, is_sea) {
            (true, true) => lit_sea += 1,
            (true, false) => lit_land += 1,
            (false, _) => night += 1,
        }
    }
    eprintln!("vacuum check: lit sea {lit_sea}, lit land {lit_land}, night {night}");
    assert!(
        lit_sea >= 5 && lit_land >= 5,
        "lit sea {lit_sea}, lit land {lit_land}"
    );
    assert!(night >= 2, "night points {night}");
}

#[test]
fn camera_ray_and_projection_are_inverse() {
    let camera = Camera::new(unit([0.2, -0.4, 0.9]), 6.371e6, 3.5786e7, 1.2, 64, 48);
    for &(px, py) in &[(0usize, 0usize), (10, 20), (63, 47), (31, 24)] {
        let d = camera.ray_direction(px, py);
        let point = [
            camera.observer[0] + 4.0e7 * d[0],
            camera.observer[1] + 4.0e7 * d[1],
            camera.observer[2] + 4.0e7 * d[2],
        ];
        let (x, y) = camera.project(point).expect("ahead");
        assert!((x - (px as f64 + 0.5)).abs() < 1e-6, "x {x} for px {px}");
        assert!((y - (py as f64 + 0.5)).abs() < 1e-6, "y {y} for py {py}");
    }
    // East is to the right, north is up (seen from outside at lon 0 on the equator).
    let cam = Camera::new([1.0, 0.0, 0.0], 6.371e6, 3.5786e7, 1.2, 64, 64);
    assert!(cam.right[1] > 0.99, "east at lon 0 is +y: {:?}", cam.right);
    assert!(cam.up[2] > 0.99, "north is up: {:?}", cam.up);
}

#[test]
fn sea_mask_reproduces_terrain_at_cell_centres_and_has_the_ocean_fraction() {
    let terrain = TerrainModel::new(20260, 40, &TerrainParams::earth());
    let (nlat, nlon) = (45, 90);
    let mask = SeaMask::from_terrain(&terrain, nlat, nlon);
    for i in (0..nlat).step_by(7) {
        for j in (0..nlon).step_by(11) {
            let lat = -0.5 * PI + (i as f64 + 0.5) * PI / nlat as f64;
            let lon = -PI + (j as f64 + 0.5) * TAU / nlon as f64;
            let dir = from_lat_lon(lat, lon);
            let direct = terrain.elevation(dir).value() <= 0.0;
            assert_eq!(mask.lookup(dir), direct, "cell ({i}, {j})");
        }
    }
    let frac = mask.sea_area_fraction();
    let ocean = TerrainParams::earth().ocean_fraction;
    eprintln!("sea area fraction: mask {frac:.4}, terrain parameter {ocean:.4}");
    assert!(
        (frac - ocean).abs() < 0.03,
        "mask {frac} vs parameter {ocean}"
    );
}

#[test]
fn render_is_bit_identical_for_any_thread_count() {
    let dir = std::env::temp_dir().join(format!("echo_planet_threads_{}", std::process::id()));
    let file = small_scene();
    let p = params();
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool")
        .install(|| render_planet_view(&p, &file, None, &dir).expect("render"));
    let many = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("pool")
        .install(|| render_planet_view(&p, &file, None, &dir).expect("render"));
    assert_eq!(one.pixels, many.pixels);
    assert_eq!(one.median_relative_error, many.median_relative_error);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wavelength_nodes_span_400_to_700() {
    let nodes = wavelength_nodes_nm(20.0);
    assert_eq!(nodes.first().copied(), Some(400.0));
    assert_eq!(nodes.last().copied(), Some(700.0));
    assert_eq!(nodes.len(), 16);
}

/// CIE 1976 `u′v′` of the luminance-weighted solar spectrum, integrated on the nodes of `step_nm`.
fn solar_uv_prime(step_nm: f64) -> (f64, f64) {
    use echo_cli::atmos::solar_normal_irradiance;
    use echo_core::spectral::cie::cie1931_2deg;
    use echo_light::integrator::{SunDisk, angular_radius};
    use echo_optmat::emission::planck::PlanckConstants;
    use echo_optmat::emission::sun::SunModel;

    let p = params();
    let r_sun = p.get::<Length>("astro.sun.radius").expect("radius");
    let disk = SunDisk::new(
        SunModel::from_params(&p).expect("sun model"),
        PlanckConstants::from_params(&p).expect("constants"),
        Vec3::new(0.0, 1.0, 0.0),
        angular_radius(r_sun, Length::new(149_597_870_700.0)),
    );
    let nm = wavelength_nodes_nm(step_nm);
    let e = solar_normal_irradiance(&disk, &nm);
    let cmf = cie1931_2deg();
    let mut xyz = [0.0f64; 3];
    for (k, &x) in nm.iter().enumerate() {
        let c = cmf.eval(Length::new(x * 1e-9));
        for j in 0..3 {
            xyz[j] += c[j] * e[k] * step_nm;
        }
    }
    let den = xyz[0] + 15.0 * xyz[1] + 3.0 * xyz[2];
    (4.0 * xyz[0] / den, 9.0 * xyz[1] / den)
}

#[test]
fn twenty_nm_nodes_shift_the_solar_colour_by_less_than_a_just_noticeable_difference() {
    // The reference is a 5 nm grid. The CIE 1976 u′v′ difference of the 20 nm grid (and of 10 nm)
    // from it is the colour effect of the node spacing on the source spectrum alone. The
    // JND is about 0.004 in u′v′.
    let (u5, v5) = solar_uv_prime(5.0);
    let (u10, v10) = solar_uv_prime(10.0);
    let (u20, v20) = solar_uv_prime(20.0);
    let d10 = ((u10 - u5).powi(2) + (v10 - v5).powi(2)).sqrt();
    let d20 = ((u20 - u5).powi(2) + (v20 - v5).powi(2)).sqrt();
    eprintln!(
        "solar u'v' (5 nm): ({u5:.5}, {v5:.5}); delta u'v' at 10 nm {d10:.2e}, at 20 nm {d20:.2e}"
    );
    assert!(d20 < 0.004, "20 nm nodes shift the colour by {d20}");
}

fn small_scene() -> PlanetFile {
    let text = r#"
[view]
utc = "2026-03-20T12:00:00Z"
delta_t_s = 69.2
subpoint_latitude_deg = 10.0
subpoint_longitude_deg = 20.0
altitude_m = 35786000.0
width = 16
height = 16
field_factor = 1.2
wavelength_step_nm = 100.0
white_luminance_cd_m2 = 15000.0

[atmosphere]
model = "us1976"
paths = 4
seed = 5

[terrain]
seed = 20260
lmax = 20
mask_nlat = 30
mask_nlon = 60

[ground]
wind_speed_m_s = 7.0
wind_upwind_azimuth_deg = 0.0
land_albedo = 0.2
"#;
    toml::from_str(text).expect("scene")
}
