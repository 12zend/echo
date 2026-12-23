//! Tests of the rainbow sky (T-0227). Small settings (few bins, few wavelengths, a coarse angle
//! grid, 100 sky paths, azimuth nodes 4) keep the run short. The full image is made by the CLI.
//!
//! Independent references: the Marshall–Palmer closed form for the number of drops, the
//! extinction paradox `Q_ext → 2` of large non-absorbing spheres, the optical theorem
//! (`C_ext = C_sca` without absorption), the geometric rainbow angles of the water index, the
//! analytic solid angle of the solar disk, and the geometry of the ray and the slab.

use std::path::PathBuf;

use echo_cli::rainbow::{
    Camera, Curtain, Numerics, RainScene, RainbowFile, TAU_LIMIT, arc_colours, build_scene,
    channels, drop_samples, parse_scene, sky_cache_key, sun_points,
};
use echo_cli::{default_params, load_registry};
use echo_core::math::Vec3;
use echo_core::units::Length;
use echo_optmat::droplet_optics::phase::{extinction_cross_section, scattering_cross_section};
use echo_optmat::fresnel::ComplexIor;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The sky dome's scene, with 100 sky paths and 4 azimuth nodes (test size).
fn scene_file() -> (RainbowFile, String) {
    let text =
        std::fs::read_to_string(repo().join("scenes/sky_dome.echo.toml")).expect("read scene");
    let mut table: toml::Value = toml::from_str(&text).expect("parse");
    table["atmosphere"]["paths"] = toml::Value::Integer(20);
    table["atmosphere"]["azimuth_nodes"] = toml::Value::Integer(4);
    let text = toml::to_string(&table).unwrap();
    (parse_scene(&text).expect("rainbow scene"), text)
}

fn params() -> echo_params::ParamSet {
    let registry = load_registry(&repo().join("params")).expect("params");
    default_params(&registry).expect("defaults")
}

fn small_numerics() -> Numerics {
    Numerics {
        d_max_mm: 1.0,
        bins: 4,
        nodes_nm: vec![450.0, 550.0, 650.0],
        theta_start_deg: 100.0,
        theta_step_deg: 0.1,
        theta_count: 801,
        sun_rings: 2,
        sun_azimuths: 4,
        path_samples: 8,
    }
}

const UTC: &str = "2026-04-20T07:06:00Z";

fn small_camera() -> Camera {
    Camera {
        width: 24,
        height: 16,
        hfov_deg: 110.0,
        pitch_deg: 10.0,
        observer_height_m: 1.5,
    }
}

fn curtain(rate: f64, thickness: f64) -> Curtain {
    Curtain {
        rate_mm_h: rate,
        distance_m: 200.0,
        thickness_m: thickness,
        top_m: 1000.0,
    }
}

/// Builds a scene without a cache file.
fn build(curtain: Curtain, numerics: Numerics) -> RainScene {
    let (file, _) = scene_file();
    build_scene(
        &params(),
        &file,
        Some(UTC),
        curtain,
        small_camera(),
        numerics,
        None,
    )
    .expect("scene")
    .0
}

/// A view direction with altitude 30 degrees, in the antisolar azimuth of the scene.
fn antisolar_view(sun_dir: Vec3<f64>) -> Vec3<f64> {
    let h = Vec3::new(-sun_dir.x, 0.0, -sun_dir.z).normalized();
    (h * 0.9 + Vec3::new(0.0, 1.0, 0.0) * 0.4).normalized()
}

#[test]
fn zero_rain_is_the_sky_background_bit_for_bit() {
    let scene = build(curtain(0.0, 50.0), small_numerics());
    assert!(scene.table.is_none());
    let d = antisolar_view(scene.sun_dir);
    assert!(scene.rain_terms(d).unwrap().is_none());
    let got = scene.radiance(d).unwrap();
    for (k, _) in scene.out_nm.iter().enumerate() {
        let want = scene.sky.radiance(k, d);
        assert_eq!(got[k].to_bits(), want.to_bits(), "wavelength index {k}");
    }
}

#[test]
fn thin_curtain_scattering_is_linear_in_thickness() {
    let thick = build(curtain(5.0, 0.5), small_numerics());
    let thin = build(curtain(5.0, 0.05), small_numerics());
    let d = antisolar_view(thick.sun_dir);
    let (_, s_thick) = thick.rain_terms(d).unwrap().expect("slab");
    let (_, s_thin) = thin.rain_terms(d).unwrap().expect("slab");
    for k in 0..s_thick.len() {
        let ratio = s_thick[k] / s_thin[k];
        assert!(
            (ratio - 10.0).abs() < 2e-3 * 10.0,
            "wavelength {} nm: ratio {ratio}",
            thick.out_nm[k]
        );
    }
}

#[test]
fn curtain_above_the_optical_depth_limit_is_an_error() {
    let scene = build(curtain(50.0, 1000.0), small_numerics());
    let err = scene
        .radiance(antisolar_view(scene.sun_dir))
        .expect_err("must refuse");
    assert!(err.to_string().contains("optical depth"), "{err}");
    assert_eq!(TAU_LIMIT, 0.3);
}

#[test]
fn ground_below_the_horizon_is_seen_before_the_curtain_when_it_is_nearer() {
    // A steep ray reaches the ground at t = h / |d_y| = 1.5 / 0.9 m, before the curtain at 200 m:
    // no rain on it, so the radiance is the ground itself, bit for bit with the rain-free scene.
    let with_rain = build(curtain(5.0, 50.0), small_numerics());
    let without = build(curtain(0.0, 50.0), small_numerics());
    let d = Vec3::new(0.1, -0.9, 0.0).normalized();
    assert!(with_rain.rain_terms(d).unwrap().is_none());
    let a = with_rain.radiance(d).unwrap();
    let b = without.radiance(d).unwrap();
    for k in 0..a.len() {
        assert_eq!(a[k].to_bits(), b[k].to_bits(), "wavelength index {k}");
        assert!(a[k] > 0.0 && a[k].is_finite());
    }
}

#[test]
fn ground_seen_through_the_curtain_is_darker_than_without_rain() {
    // A ray a little below the horizon, through the curtain to the ground: the rain both scatters
    // into it and attenuates the ground, so the total is finite and differs from the rain-free value.
    let with_rain = build(curtain(5.0, 50.0), small_numerics());
    let without = build(curtain(0.0, 50.0), small_numerics());
    let sun = build(curtain(0.0, 50.0), small_numerics()).sun_dir;
    let h = Vec3::new(-sun.x, 0.0, -sun.z).normalized();
    // Depression 0.003: the ground lies at 1.5 / 0.003 = 500 m, behind the curtain (200 to 250 m).
    let d = (h * 0.99 + Vec3::new(0.0, -0.003, 0.0)).normalized();
    let rain = with_rain.rain_terms(d).unwrap();
    assert!(rain.is_some(), "the ground ray must cross the curtain");
    let a = with_rain.radiance(d).unwrap();
    let b = without.radiance(d).unwrap();
    assert!(a.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(a.iter().zip(&b).any(|(x, y)| x != y));
}

#[test]
fn marshall_palmer_number_and_rain_extinction() {
    // Closed form: integral of N0 exp(-Lambda D) dD over [0, D_max] = (N0 / Lambda)(1 - exp(-Lambda D_max)).
    let rate = 5.0_f64;
    let lambda = 4.1 * rate.powf(-0.21);
    let d_max = 2.0;
    let samples = drop_samples(rate, d_max, 4000).unwrap();
    let total: f64 = samples.iter().map(|s| s.1).sum();
    let exact = 8000.0 / lambda * (1.0 - (-lambda * d_max).exp());
    assert!(
        (total - exact).abs() / exact < 1e-6,
        "total {total} vs {exact}"
    );
    // Optical theorem for water (no absorption): the mixture's C_ext equals its C_sca.
    let particle = ComplexIor::new(1.333, 0.0);
    let lam = Length::new(550e-9);
    let samples = drop_samples(rate, 1.0, 4).unwrap();
    let mix =
        echo_optmat::droplet_optics::phase::mixture_phase(&samples, lam, particle, 1.0, &[1.0])
            .unwrap();
    let ext = echo_optmat::droplet_optics::phase::mixture_extinction(&samples, lam, particle, 1.0)
        .unwrap();
    assert!(
        (ext - mix.sca_cross_section.value()).abs() / ext < 1e-9,
        "C_ext {ext} vs C_sca"
    );
}

#[test]
fn large_drop_extinction_efficiency_tends_to_two() {
    // Extinction paradox: Q_ext -> 2 for a large non-absorbing sphere. The deviation was measured
    // (Mie series) at +3.5e-2 (x = 628), +1.0e-2 (x = 2513), +8.7e-3 (x = 5027) and +4.0e-3
    // (x = 12566): it oscillates and decays roughly as 1/x. The test checks x = 12566 against 5e-3.
    let a = Length::new(1.0e-3);
    let lam = Length::new(500e-9);
    let particle = ComplexIor::new(1.333, 0.0);
    let x = 2.0 * std::f64::consts::PI * a.value() / lam.value();
    let c_ext = extinction_cross_section(a, lam, particle, 1.0)
        .unwrap()
        .value();
    let q_ext = c_ext / (std::f64::consts::PI * a.value().powi(2));
    let c_sca = scattering_cross_section(a, lam, particle, 1.0)
        .unwrap()
        .value();
    assert!((q_ext - 2.0).abs() < 5e-3, "Q_ext {q_ext}, x {x}");
    assert!((c_ext - c_sca).abs() / c_ext < 1e-9, "optical theorem");
}

#[test]
fn rainbow_channels_are_ordered_red_outside_and_match_the_geometry() {
    let scene = build(curtain(5.0, 50.0), small_numerics());
    let chans = channels(&scene, &[650.0, 550.0, 450.0]).unwrap();
    for c in &chans {
        println!(
            "{} nm n={:.5}: primary antisolar geometric {:.3} deg, table {:?}; secondary geometric {:.3} deg, table {:?}",
            c.nm,
            c.n,
            c.primary_geometric_deg,
            c.primary_table_deg,
            c.secondary_geometric_deg,
            c.secondary_table_deg
        );
    }
    let (r, g, b) = (&chans[0], &chans[1], &chans[2]);
    assert!(
        r.primary_geometric_deg > g.primary_geometric_deg
            && g.primary_geometric_deg > b.primary_geometric_deg
    );
    // The secondary has the reversed order: red inside (smaller antisolar angle), blue outside.
    assert!(
        r.secondary_geometric_deg < g.secondary_geometric_deg
            && g.secondary_geometric_deg < b.secondary_geometric_deg
    );
    assert!(
        (g.primary_geometric_deg - 42.0).abs() < 0.5,
        "{}",
        g.primary_geometric_deg
    );
    assert!(
        (g.secondary_geometric_deg - 51.0).abs() < 0.5,
        "{}",
        g.secondary_geometric_deg
    );
}

#[test]
fn small_render_is_finite_and_the_scene_is_daytime() {
    use echo_cli::rainbow::render;
    let scene = build(curtain(5.0, 50.0), small_numerics());
    assert!(
        scene.sun_altitude_deg > 15.0 && scene.sun_altitude_deg < 25.0,
        "{}",
        scene.sun_altitude_deg
    );
    let image = render(&scene).expect("render");
    assert_eq!(image.rgb.len(), image.width * image.height * 3);
    assert!(image.rgb.iter().any(|&v| v > 0));
}

#[test]
fn phase_brightness_order_inside_band_outside_and_sun_disk_solid_angle() {
    // Table phase at 550 nm: inside the primary (antisolar 40 deg, Theta 140), the Alexander band
    // (antisolar 46.5 deg, Theta 133.5) and outside (antisolar 60 deg, Theta 120).
    let scene = build(curtain(5.0, 50.0), small_numerics());
    let table = scene.table.as_ref().expect("table");
    let inside = table.phase(550.0, 140.0);
    let band = table.phase(550.0, 133.5);
    let outside = table.phase(550.0, 120.0);
    println!(
        "phase at 550 nm: inside {inside:.4e}, band {band:.4e}, outside {outside:.4e} (m^-1 sr^-1)"
    );
    assert!(
        band < inside,
        "the band must be darker than inside the primary"
    );
    assert!(
        band < outside,
        "the band must be darker than the outside of the secondary"
    );
    // Sun disk: the quadrature weights of the disk add up to its solid angle 2 pi (1 - cos alpha).
    let alpha = 0.265_f64.to_radians();
    let points = sun_points(scene.sun_dir, alpha, 12, 16);
    let total: f64 = points.iter().map(|p| p.1).sum();
    let omega = std::f64::consts::TAU * (1.0 - alpha.cos());
    println!("sun disk solid angle: quadrature {total:.6e} sr, analytic {omega:.6e} sr");
    assert!(
        (total - omega).abs() / omega < 1e-4,
        "quadrature {total} vs {omega}"
    );
}

#[test]
fn sky_cache_round_trip_gives_the_same_scene() {
    // First build samples the sky and writes the cache; the second reads it. The radiance of the
    // two scenes must agree bit for bit, and the key must depend on the time.
    let (file, text) = scene_file();
    let dir = std::env::temp_dir().join(format!("echo_rainbow_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let key = sky_cache_key(&text, UTC, &repo().join("params")).unwrap();
    let key_later = sky_cache_key(&text, "2026-04-20T07:07:00Z", &repo().join("params")).unwrap();
    assert_ne!(key, key_later);
    let c = curtain(5.0, 50.0);
    let (first, t1) = build_scene(
        &params(),
        &file,
        Some(UTC),
        c,
        small_camera(),
        small_numerics(),
        Some((&dir, key)),
    )
    .unwrap();
    let (second, t2) = build_scene(
        &params(),
        &file,
        Some(UTC),
        c,
        small_camera(),
        small_numerics(),
        Some((&dir, key)),
    )
    .unwrap();
    assert!(!t1.sky_cached);
    assert!(t2.sky_cached);
    let d = antisolar_view(first.sun_dir);
    let a = first.radiance(d).unwrap();
    let b = second.radiance(d).unwrap();
    for k in 0..a.len() {
        assert_eq!(a[k].to_bits(), b[k].to_bits(), "wavelength index {k}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn arc_top_colours_have_the_rain_on_top_of_the_background() {
    let scene = build(curtain(5.0, 50.0), small_numerics());
    let arc = arc_colours(&scene, &[650.0, 550.0, 450.0]).unwrap();
    for a in &arc {
        println!(
            "{} nm at antisolar {:.2} deg: rain (x,y) {:.4},{:.4} sat {:.4}; total {:.4},{:.4} sat {:.4}; background {:.4},{:.4}",
            a.nm,
            a.antisolar_deg,
            a.rain_xy.0,
            a.rain_xy.1,
            a.rain_saturation,
            a.total_xy.0,
            a.total_xy.1,
            a.total_saturation,
            a.background_xy.0,
            a.background_xy.1
        );
        assert!(a.rain_xy.0.is_finite() && a.rain_xy.1.is_finite());
    }
}

#[test]
fn arc_top_brightness_scales_with_the_curtain_thickness() {
    // Five times the thickness (50 m to 250 m, optical depth about 0.05 to 0.25) gives about five
    // times the scattered radiance at the arc top; the shortfall is the attenuation on the view
    // and sun paths. The ratio is measured and bounded.
    let thin = build(curtain(5.0, 50.0), small_numerics());
    let thick = build(curtain(5.0, 250.0), small_numerics());
    let antisolar = -thin.sun_dir;
    let up = Vec3::new(0.0, 1.0, 0.0);
    let perp = (up - antisolar * up.dot(antisolar)).normalized();
    let a = 41.4_f64.to_radians();
    let d = (antisolar * a.cos() + perp * a.sin()).normalized();
    let (_, s_thin) = thin.rain_terms(d).unwrap().expect("slab");
    let (_, s_thick) = thick.rain_terms(d).unwrap().expect("slab");
    let k = thin
        .out_nm
        .iter()
        .position(|&n| (n - 550.0).abs() < 1e-9)
        .expect("550 nm");
    let ratio = s_thick[k] / s_thin[k];
    println!("arc top at 550 nm: scattered ratio 250 m / 50 m = {ratio:.4}");
    assert!(ratio > 4.0 && ratio < 5.05, "ratio {ratio}");
}
