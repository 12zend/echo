//! Tests of the rainbow sky (T-0227). Small settings (few bins, few wavelengths, a coarse
//! angle grid, 200 sky paths) keep the run short. The full image is made by the CLI.
//!
//! Independent references: the Marshall–Palmer closed form for the number of drops, the
//! anomalous-diffraction limit `Q_ext → 2` of large non-absorbing spheres, the optical theorem
//! (`C_ext = C_sca` without absorption), the geometric rainbow angles of the water index, and the
//! sky map itself for the background.

use std::path::PathBuf;

use echo_cli::rainbow::{
    Camera, Curtain, Numerics, RainbowFile, TAU_LIMIT, build_scene, channels, drop_samples,
    parse_scene, sun_points,
};
use echo_cli::{default_params, load_registry};
use echo_core::math::Vec3;
use echo_core::units::Length;
use echo_optmat::droplet_optics::phase::{extinction_cross_section, scattering_cross_section};
use echo_optmat::fresnel::ComplexIor;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The sky dome's scene, at 07:06 UTC (sun about 20 degrees high), with 200 sky paths.
fn scene_file() -> RainbowFile {
    let text =
        std::fs::read_to_string(repo().join("scenes/sky_dome.echo.toml")).expect("read scene");
    let mut table: toml::Value = toml::from_str(&text).expect("parse");
    table["atmosphere"]["paths"] = toml::Value::Integer(100);
    table["atmosphere"]["azimuth_nodes"] = toml::Value::Integer(4);
    parse_scene(&toml::to_string(&table).unwrap()).expect("rainbow scene")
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
    }
}

/// A view direction with altitude 30 degrees, in the antisolar azimuth of the scene.
fn antisolar_view(sun_dir: Vec3<f64>) -> Vec3<f64> {
    let h = Vec3::new(-sun_dir.x, 0.0, -sun_dir.z).normalized();
    (h * 0.9 + Vec3::new(0.0, 1.0, 0.0) * 0.4).normalized()
}

#[test]
fn zero_rain_is_the_sky_background_bit_for_bit() {
    let file = scene_file();
    let curtain = Curtain {
        rate_mm_h: 0.0,
        distance_m: 200.0,
        thickness_m: 50.0,
        top_m: 1000.0,
    };
    let scene = build_scene(
        &params(),
        &file,
        Some(UTC),
        curtain,
        small_camera(),
        small_numerics(),
    )
    .expect("scene");
    assert!(scene.table.is_none());
    let d = antisolar_view(scene.sun_dir);
    assert!(scene.rain_terms(d).unwrap().is_none());
    let got = scene.radiance(d).unwrap();
    for (k, &nm) in scene.out_nm.iter().enumerate() {
        let want = scene
            .physical
            .map
            .radiance_stokes(Length::new(nm * 1e-9), d)[0]
            .value();
        assert_eq!(got[k].to_bits(), want.to_bits(), "wavelength {nm} nm");
    }
}

#[test]
fn thin_curtain_scattering_is_linear_in_thickness() {
    let file = scene_file();
    let numerics = small_numerics();
    let make = |thickness: f64| {
        let curtain = Curtain {
            rate_mm_h: 5.0,
            distance_m: 200.0,
            thickness_m: thickness,
            top_m: 1000.0,
        };
        build_scene(
            &params(),
            &file,
            Some(UTC),
            curtain,
            small_camera(),
            numerics.clone(),
        )
        .expect("scene")
    };
    let thick = make(0.5);
    let thin = make(0.05);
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
    let file = scene_file();
    let curtain = Curtain {
        rate_mm_h: 50.0,
        distance_m: 200.0,
        thickness_m: 1000.0,
        top_m: 1000.0,
    };
    let scene = build_scene(
        &params(),
        &file,
        Some(UTC),
        curtain,
        small_camera(),
        small_numerics(),
    )
    .expect("scene");
    let err = scene
        .radiance(antisolar_view(scene.sun_dir))
        .expect_err("must refuse");
    assert!(err.to_string().contains("optical depth"), "{err}");
    assert_eq!(TAU_LIMIT, 0.3);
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
    let mix = echo_optmat::droplet_optics::phase::mixture_phase(
        &drop_samples(rate, 1.0, 4).unwrap(),
        lam,
        particle,
        1.0,
        &[1.0],
    )
    .unwrap();
    let ext = echo_optmat::droplet_optics::phase::mixture_extinction(
        &drop_samples(rate, 1.0, 4).unwrap(),
        lam,
        particle,
        1.0,
    )
    .unwrap();
    assert!(
        (ext - mix.sca_cross_section.value()).abs() / ext < 1e-9,
        "C_ext {ext} vs C_sca"
    );
}

#[test]
fn large_drop_extinction_efficiency_tends_to_two() {
    // Extinction paradox: Q_ext -> 2 for a large non-absorbing sphere. The deviation was measured
    // (T-0227, Mie series) at +3.5e-2 (x = 628), +1.0e-2 (x = 2513), +8.7e-3 (x = 5027) and
    // +4.0e-3 (x = 12566): it oscillates and decays roughly as 1/x. The test checks the
    // deviation at x = 12566 (radius 1 mm, 500 nm) against a bound of 5e-3. The envelope's
    // origin (Fresnel reflection, the interference of the surface waves) is not derived here.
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
    // Optical theorem: without absorption the extinction equals the scattering.
    assert!((c_ext - c_sca).abs() / c_ext < 1e-9, "optical theorem");
}

#[test]
fn rainbow_channels_are_ordered_red_outside_and_match_the_geometry() {
    let file = scene_file();
    let curtain = Curtain {
        rate_mm_h: 5.0,
        distance_m: 200.0,
        thickness_m: 50.0,
        top_m: 1000.0,
    };
    let scene = build_scene(
        &params(),
        &file,
        Some(UTC),
        curtain,
        small_camera(),
        small_numerics(),
    )
    .expect("scene");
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
    // The geometric primary is about 42 degrees and the secondary about 51 (antisolar).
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
    let file = scene_file();
    let curtain = Curtain {
        rate_mm_h: 5.0,
        distance_m: 200.0,
        thickness_m: 50.0,
        top_m: 1000.0,
    };
    let scene = build_scene(
        &params(),
        &file,
        Some(UTC),
        curtain,
        small_camera(),
        small_numerics(),
    )
    .expect("scene");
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
    let file = scene_file();
    let curtain = Curtain {
        rate_mm_h: 5.0,
        distance_m: 200.0,
        thickness_m: 50.0,
        top_m: 1000.0,
    };
    let scene = build_scene(
        &params(),
        &file,
        Some(UTC),
        curtain,
        small_camera(),
        small_numerics(),
    )
    .expect("scene");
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
