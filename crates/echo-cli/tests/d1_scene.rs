//! The D1 scene (T-0063): the frame map of the cup, the cup's and the ice's media, the bounding
//! sphere of the light tracer, the provisional sky, the sky-only window irradiance and the output
//! identities of the caustic with the CFA and the spectral EXR.
//!
//! Reference values never use the code under test:
//! - the frame map is checked against a closed-form ray hit on the outer cylinder;
//! - the Sun's horizontal irradiance is checked against `π sin²α B(λ, T_eff) cos θ_z`, which is the
//!   closed form of the disk (the limb law `(2 + 3μ)/5` integrates to `4/5` over the projected disk);
//! - the window irradiance is checked against Lambert's formula for a polygon source (the
//!   solid-angle integral of a polygon, written out as a sum over its edges), with the walls black
//!   and the cup removed, so the window is the only light;
//! - the binned irradiance is checked against the photoelectrons of the same samples, with the
//!   bound `Δλ / (2 λ_min)` that follows from the samples being non-negative.
//!
//! Terms: PH-08-051, PH-08-087, PH-28-004, PH-03-030, PH-08-002

use std::path::{Path, PathBuf};

use echo_cli::caustics::{bounding_sphere_with_points, light_estimate};
use echo_cli::config::SceneFile;
use echo_cli::load_registry;
use echo_cli::objects::{
    CupFrame, CupOptics, add_cup, bounding_points, cup_spec, floating_ice_cup_frame, world_ice,
};
use echo_cli::render::render;
use echo_cli::setup::{RenderSetup, build_from_file};
use echo_cli::sky;
use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::SampledWavelengths;
use echo_core::units::{Density, Length, Temperature};
use echo_light::geometry::Ray;
use echo_light::integrator::{Scene, trace_path};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::spectral_radiance;
use echo_optmat::transparent::{IceOptics, WaterOptics};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The D1 scene file, parsed. Its physical sky (T-0078) uses 200 paths per run here, so that the
/// tests build quickly; the accuracy of the sky table is checked in `tests/sky_table.rs`.
fn d1_file() -> SceneFile {
    let text = std::fs::read_to_string(repo_root().join("scenes/d1_window_glass.echo.toml"))
        .expect("read D1 scene");
    let mut table: toml::Value = toml::from_str(&text).expect("parse D1 scene");
    table["atmosphere"]["paths"] = toml::Value::Integer(200);
    toml::from_str(&toml::to_string(&table).unwrap()).expect("parse D1 scene")
}

/// D1 with the provisional sky of T-0063 (a uniform sky, `[sky]`) and the Sun given by zenith and
/// azimuth, instead of the physical sky. The tests of the sun's disk and of the sky's shape and
/// level use it, since their closed forms assume a uniform sky without attenuation.
fn d1_provisional(sun_enabled: bool) -> SceneFile {
    let table = d1_provisional_table(sun_enabled);
    toml::from_str(&toml::to_string(&table).unwrap()).expect("parse provisional D1")
}

/// The TOML table of [`d1_provisional`], for tests that edit it further.
fn d1_provisional_table(sun_enabled: bool) -> toml::Value {
    let text = std::fs::read_to_string(repo_root().join("scenes/d1_window_glass.echo.toml"))
        .expect("read D1 scene");
    let mut table: toml::Value = toml::from_str(&text).expect("parse D1 scene");
    let t = table.as_table_mut().unwrap();
    t.remove("place_time");
    t.remove("atmosphere");
    let mut sun = toml::map::Map::new();
    sun.insert("zenith_deg".into(), toml::Value::Float(60.0));
    sun.insert("azimuth_deg".into(), toml::Value::Float(0.0));
    sun.insert("enabled".into(), toml::Value::Boolean(sun_enabled));
    t.insert("sun".into(), toml::Value::Table(sun));
    let mut sky = toml::map::Map::new();
    sky.insert("temperature_k".into(), toml::Value::Float(5772.0));
    sky.insert("horizontal_ratio".into(), toml::Value::Float(0.15));
    t.insert("sky".into(), toml::Value::Table(sky));
    table
}

fn setup_of(file: &SceneFile) -> Result<RenderSetup, echo_cli::CliError> {
    let registry = load_registry(&repo_root().join("params")).expect("load params");
    build_from_file(file, &repo_root().join("scenes"), &registry)
}

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

/// Wavelengths of the sky grid (360..=830 nm every 5 nm), in metres.
fn grid_m() -> Vec<Length> {
    sky::wavelengths_nm()
        .into_iter()
        .map(|nm| Length::new(nm * 1e-9))
        .collect()
}

#[test]
fn cup_frame_maps_the_axis_to_y_and_is_a_proper_rotation() {
    let frame = CupFrame::new([0.3, 0.75, -0.2]);
    let (ex, ey, ez) = (v(1.0, 0.0, 0.0), v(0.0, 1.0, 0.0), v(0.0, 0.0, 1.0));
    assert_eq!(frame.direction(ez), v(0.0, 1.0, 0.0), "cup z is up");
    assert_eq!(frame.direction(ex), v(1.0, 0.0, 0.0));
    assert_eq!(frame.direction(ey), v(0.0, 0.0, -1.0));
    // det = (R e_x) · ((R e_y) × (R e_z)) = +1: no reflection, so meshes and sides keep their sense.
    let (rx, ry, rz) = (
        frame.direction(ex),
        frame.direction(ey),
        frame.direction(ez),
    );
    assert_eq!(rx.dot(ry.cross(rz)), 1.0);
    // The base centre is the origin of the cup frame.
    assert_eq!(frame.point(Vec3::zero()), v(0.3, 0.75, -0.2));
}

#[test]
fn outer_wall_hit_after_the_frame_map_is_the_closed_form() {
    let file = d1_file();
    let c = &file.cups[0];
    let frame = CupFrame::new(c.base);
    let spec = cup_spec(c);
    let surfaces = spec
        .surfaces(Some(c.water.as_ref().unwrap().fill_m))
        .unwrap();
    let outer = &surfaces.faces[0];
    let world = frame.shape(&outer.shape).expect("map");
    // A ray from +x in the horizontal plane at world height y0, aimed at the axis.
    let y0 = c.base[1] + 0.03;
    let ray = Ray::new(v(5.0, y0, c.base[2]), v(-1.0, 0.0, 0.0));
    let hit = world.intersect(&ray).expect("the outer wall is hit");
    // Closed form: the outer radius is the first crossing, at world height y0 and normal +x.
    let ro = c.outer_radius_m;
    assert!(
        (hit.point.x - (c.base[0] + ro)).abs() < 1e-12,
        "x = {}",
        hit.point.x
    );
    assert!((hit.point.y - y0).abs() < 1e-12, "y = {}", hit.point.y);
    assert!(
        (hit.normal.x - 1.0).abs() < 1e-12,
        "normal {:?}",
        hit.normal
    );
    // The same point in the cup frame is (ro, 0, z0): the map sends it to the world point.
    let local = Vec3::new(ro, 0.0, 0.03);
    assert!(
        (frame.point(local) - v(c.base[0] + ro, y0, c.base[2]))
            .norm_sq()
            .sqrt()
            < 1e-12
    );
}

#[test]
fn floating_height_is_the_density_ratio_and_the_mapped_volume_is_kept() {
    let file = d1_file();
    let c = &file.cups[0];
    let fill = c.water.as_ref().unwrap().fill_m;
    let rho_w = c.water.as_ref().unwrap().density_kg_m3;
    let frame = CupFrame::new(c.base);
    for section in &c.ice {
        let local = floating_ice_cup_frame(section, fill, rho_w).expect("ice");
        let below = local.volume_below(fill).expect("below");
        let fraction = below / local.volume();
        assert!(
            (fraction - section.density_kg_m3 / rho_w).abs() < 1e-9,
            "submerged fraction {fraction}"
        );
        let world = frame.solid(&local).expect("map");
        assert!((world.volume() - local.volume()).abs() < 1e-15 * local.volume().max(1.0));
        // Chirality: the cup-frame position (x, y) of the cube is the world (x, z) = (x, −y) about
        // the base. The vertex mean is the centroid for a cube with a symmetric jitter only in
        // expectation, so the check uses the mean over the mapped vertices against the mapped mean.
        let mean = |s: &echo_light::geometry::ConvexSolid| {
            let n = s.vertices().len() as f64;
            s.vertices().iter().fold(v(0.0, 0.0, 0.0), |a, p| a + *p) * (1.0 / n)
        };
        let local_mean = mean(&local);
        let world_mean = mean(&world);
        let expected = frame.point(local_mean);
        assert!(
            (world_mean - expected).norm_sq().sqrt() < 1e-12,
            "world centroid {world_mean:?} vs mapped {expected:?}"
        );
        assert!(
            (local_mean.x - section.position_m[0]).abs() < 0.02
                && (local_mean.y - section.position_m[1]).abs() < 0.02,
            "the cube is near its cup-frame position"
        );
        let relative = world_mean - frame.point(v(0.0, 0.0, 0.0));
        assert!((relative.x - local_mean.x).abs() < 1e-12);
        assert!((relative.z + local_mean.y).abs() < 1e-12, "z = −y");
    }
}

#[test]
fn light_tracer_bound_contains_the_cup_and_the_ice() {
    let file = d1_file();
    let setup = setup_of(&file).expect("D1 builds");
    let light = setup
        .caustic_light
        .expect("the D1 scene uses the light tracer");
    let c = &file.cups[0];
    let frame = CupFrame::new(c.base);
    let fill = c.water.as_ref().unwrap().fill_m;
    let ices = world_ice(
        &frame,
        &c.ice,
        fill,
        c.water.as_ref().unwrap().density_kg_m3,
        c.inner_radius_m,
    )
    .expect("ice");
    // Every point of the cup (its bounding box) and of the ice lies inside the bound.
    let points = bounding_points(&frame, c.outer_radius_m, c.height_m, &ices);
    for p in &points {
        let d = (*p - light.center).norm_sq().sqrt();
        assert!(
            d <= light.radius + 1e-12,
            "point {p:?} outside the bound by {}",
            d - light.radius
        );
    }
    // The bound is the one of these points: no other sphere of the scene adds to it.
    let (centre, radius) = bounding_sphere_with_points(&[], &points).expect("bound");
    assert!((centre - light.center).norm_sq().sqrt() < 1e-12);
    assert!((radius - light.radius).abs() < 1e-12);
}

#[test]
fn light_tracer_runs_on_the_cup_with_the_sun_side_check() {
    // A small render of the whole D1 pipeline: the light tracer must not panic (the sun side of its
    // emission disk holds no specular object, T-0071), and it must add something.
    let mut file = d1_file();
    file.render.width = 24;
    file.render.height = 24;
    file.render.spp = 8;
    let setup = setup_of(&file).expect("D1 builds");
    let light = setup.caustic_light.expect("light tracer");
    let (mu, _, _) = light_estimate(&setup, &light, 2).expect("light estimate");
    let total: f64 = mu.iter().map(|m| m[0]).sum();
    assert!(total > 0.0, "the light tracer adds nothing");
    let frame = render(&setup, 2).expect("render");
    assert_eq!(frame.raw.len(), 24 * 24);
}

/// The physical D1 (T-0078): the Sun from the place and the time is at zenith 60.06° and world
/// azimuth 0.27° (the task's 60° ± 1° and 0° ± 1°), and the record of the sky is present.
#[test]
fn d1_sun_from_the_place_and_time_is_the_stated_geometry() {
    let file = d1_file();
    let setup = setup_of(&file).expect("D1 builds with the physical sky");
    let d = setup.sun_direction;
    let zenith = d.y.clamp(-1.0, 1.0).acos().to_degrees();
    let azimuth = d.z.atan2(d.x).to_degrees();
    assert!((zenith - 60.0).abs() < 1.0, "zenith {zenith}");
    assert!(azimuth.abs() < 1.0, "world azimuth {azimuth}");
    let rec = setup.atmos.as_ref().expect("the physical sky is recorded");
    assert!(setup.sky.is_none(), "the provisional sky is off in D1");
    assert!(rec.summary.direct_horizontal_lx > rec.summary.scattered_horizontal_lx);
    assert!(setup.scene.sun().is_some());
}

#[test]
fn direct_sun_on_the_desk_is_the_closed_form_of_the_disk() {
    // The provisional sky and the Sun without transmittance: the closed form is the disk alone.
    let file = d1_provisional(true);
    let setup = setup_of(&file).expect("D1 builds");
    let sun = setup.scene.sun().expect("the D1 scene has the Sun");
    let nm = sky::wavelengths_nm();
    let got = sky::direct_horizontal_irradiance(sun, v(0.0, 1.0, 0.0), &nm);
    let alpha = setup.sun_half_angle;
    let cos_z = setup.sun_direction.y;
    for (k, &lambda_nm) in nm.iter().enumerate() {
        let b = spectral_radiance(
            &setup.constants,
            Length::new(lambda_nm * 1e-9),
            setup.sun_model.t_eff,
        )
        .value();
        // The projected-disk form of the closed form (the cosine of the angle at the disk's rim is
        // taken as one, an error of order sin²α ≈ 2·10⁻⁵).
        let closed = std::f64::consts::PI * alpha.sin().powi(2) * b * cos_z;
        let rel = (got[k] - closed).abs() / closed;
        assert!(rel < 1e-4, "{lambda_nm} nm: relative error {rel}");
    }
}

#[test]
fn sky_has_the_blackbody_lambda_minus_four_shape_and_the_horizontal_ratio() {
    // The provisional sky of T-0063 (`[sky]`), which the physical sky of T-0078 replaces in D1.
    let file = d1_provisional(true);
    let setup = setup_of(&file).expect("D1 builds");
    let record = setup.sky.expect("the D1 scene has a sky");
    let grid = grid_m();
    let nm = sky::wavelengths_nm();
    let sky_l: Vec<f64> = grid
        .iter()
        .map(|&l| setup.scene.environment_at(l).value())
        .collect();
    // Shape: L / (B(λ, T_sky) λ⁻⁴) is one constant over the grid.
    let t = Temperature::new(record.temperature_k);
    let ratio_shape: Vec<f64> = grid
        .iter()
        .zip(&sky_l)
        .map(|(&l, &value)| {
            let shape = spectral_radiance(&setup.constants, l, t).value()
                * (l.value() * 1e9 / 550.0).powi(-4);
            value / shape
        })
        .collect();
    for r in &ratio_shape {
        assert!(
            (r / ratio_shape[0] - 1.0).abs() < 1e-9,
            "shape is not blackbody × λ⁻⁴"
        );
    }
    // Level: π ∫ L_sky dλ = horizontal_ratio ∫ E_sun dλ.
    let sun = setup.scene.sun().expect("sun");
    let e_sun = sky::direct_horizontal_irradiance(sun, v(0.0, 1.0, 0.0), &nm);
    let integrate = |values: &[f64]| -> f64 {
        values
            .windows(2)
            .zip(nm.windows(2))
            .map(|(y, x)| 0.5 * (y[0] + y[1]) * (x[1] - x[0]) * 1e-9)
            .sum()
    };
    let e_sky = std::f64::consts::PI * integrate(&sky_l);
    let got = e_sky / integrate(&e_sun);
    assert!(
        (got - record.horizontal_ratio).abs() < 1e-9,
        "horizontal ratio {got}"
    );
}

/// Lambert's formula: the solid-angle integral `∫ (n·ω) dΩ` over a polygon seen from `x`, as a
/// sum over its edges (the same identity as in `echo-light`'s window test, written out again here).
fn polygon_cos_solid_angle(x: Vec3<f64>, n: Vec3<f64>, corners: &[Vec3<f64>]) -> f64 {
    let mut sum = 0.0;
    for i in 0..corners.len() {
        let a = (corners[i] - x).normalized();
        let b = (corners[(i + 1) % corners.len()] - x).normalized();
        let gamma = a.dot(b).clamp(-1.0, 1.0).acos();
        let e = a.cross(b).normalized();
        sum += gamma * n.dot(e);
    }
    0.5 * sum.abs()
}

#[test]
fn window_light_on_the_open_desk_matches_the_polygon_formula() {
    // The D1 scene with no Sun and no cup, and black walls: the desk top sees only the sky through
    // the window, and the sky is uniform. The radiance leaving a Lambertian desk of albedo ρ is
    // L = ρ/π · E, with E = L_sky · Φ, Φ = ∫_window (n·ω) dΩ.
    let mut table = d1_provisional_table(true);
    {
        let t = table.as_table_mut().unwrap();
        t.remove("cup");
        t.get_mut("render")
            .unwrap()
            .as_table_mut()
            .unwrap()
            .remove("caustics");
        t.get_mut("sun")
            .unwrap()
            .as_table_mut()
            .unwrap()
            .insert("enabled".into(), toml::Value::Boolean(false));
        for q in t.get_mut("quad").unwrap().as_array_mut().unwrap() {
            q.as_table_mut()
                .unwrap()
                .insert("albedo".into(), toml::Value::Float(0.0));
        }
    }
    let file: SceneFile = toml::from_str(&toml::to_string(&table).unwrap()).expect("file");
    let setup = setup_of(&file).expect("builds without the Sun");
    assert!(
        setup.scene.sun().is_none(),
        "the sky-only scene has no disk"
    );

    let albedo = 0.5; // the desk's albedo in the scene file
    let p = v(-0.2, 0.75, 0.1); // a point of the desk top, away from the legs
    let window = &file.windows[0];
    let (o, eu, ev) = (v3(window.origin), v3(window.edge_u), v3(window.edge_v));
    let corners = [o, o + eu, o + eu + ev, o + ev];
    let phi = polygon_cos_solid_angle(p, v(0.0, 1.0, 0.0), &corners);
    let expected_ratio = albedo / std::f64::consts::PI * phi; // radiance / sky radiance

    // Estimate: camera-like rays from above reach the desk at p, then the path tracer's radiance
    // at the four sampled wavelengths, divided by the sky at each of them.
    let config = echo_light::integrator::PathConfig::default();
    let rng = Rng::new(63, 7);
    let u_rng = Rng::new(63, 8);
    let n = 40_000_u32;
    let mut samples = Vec::with_capacity(n as usize);
    for k in 0..n {
        let waves = SampledWavelengths::<4>::sample_hero(u_rng.uniform_f64(0, k, 0));
        let ray = Ray::new(p + v(0.0, 0.5, 0.0), v(0.0, -1.0, 0.0));
        let radiance = trace_path(&setup.scene, ray, &waves, &rng, 0, k, &config);
        let lambdas = waves.wavelengths();
        let mut per = 0.0;
        for i in 0..4 {
            per += radiance[i].value() / setup.scene.environment_at(lambdas[i]).value();
        }
        samples.push(per / 4.0);
    }
    let mean = samples.iter().sum::<f64>() / f64::from(n);
    let var = samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (f64::from(n) - 1.0);
    let sigma = (var / f64::from(n)).sqrt();
    eprintln!(
        "window on the desk: estimate {mean:.6e} ± {sigma:.1e} (relative {:.2e}), closed form {expected_ratio:.6e}, |diff|/σ = {:.2}",
        sigma / mean,
        (mean - expected_ratio).abs() / sigma
    );
    assert!(
        (mean - expected_ratio).abs() <= 5.0 * sigma,
        "estimate {mean} vs {expected_ratio}: {:.2} σ",
        (mean - expected_ratio).abs() / sigma
    );
}

/// The computed sky seen through the window: the light leaving the desk matches a quadrature of the
/// sky table over the window, with and without sampling the opening. The sky depends on the
/// direction, so a window sampled in the wrong place or a mirrored azimuth shows up here.
#[test]
fn computed_sky_through_the_window_matches_a_quadrature_over_the_window() {
    let mut file = d1_file();
    file.cups.clear();
    file.render.caustics = None;
    file.sun.enabled = false;
    for q in &mut file.quads {
        q.albedo = 0.0;
    }
    let setup = setup_of(&file).expect("builds without the Sun");
    let map = setup.scene.environment_map().expect("computed sky");
    let waves = SampledWavelengths::<4>::sample_hero(0.3);
    let lambdas = waves.wavelengths();

    let p = v(-0.2, 0.75, 0.1);
    let window = &file.windows[0];
    let (o, eu, ev) = (v3(window.origin), v3(window.edge_u), v3(window.edge_v));
    let area_normal = eu.cross(ev);
    let m = 400;
    let mut expected = 0.0;
    for i in 0..m {
        for j in 0..m {
            let (a, b) = (
                (f64::from(i) + 0.5) / f64::from(m),
                (f64::from(j) + 0.5) / f64::from(m),
            );
            let r = o + eu * a + ev * b - p;
            let dist = r.norm();
            let d = r * (1.0 / dist);
            let d_omega = area_normal.dot(d).abs() / (dist * dist * f64::from(m * m));
            let l: f64 = lambdas.iter().map(|&w| map.radiance(w, d).value()).sum();
            expected += 0.5 / std::f64::consts::PI * d.y.max(0.0) * d_omega * l / 4.0;
        }
    }

    let rng = Rng::new(78, 7);
    let n = 60_000_u32;
    for portal_sampling in [true, false] {
        let config = echo_light::integrator::PathConfig {
            portal_sampling,
            ..Default::default()
        };
        let samples: Vec<f64> = (0..n)
            .map(|k| {
                let ray = Ray::new(p + v(0.0, 0.5, 0.0), v(0.0, -1.0, 0.0));
                let l = trace_path(&setup.scene, ray, &waves, &rng, 0, k, &config);
                l.iter().map(|x| x.value()).sum::<f64>() / 4.0
            })
            .collect();
        let mean = samples.iter().sum::<f64>() / f64::from(n);
        let var = samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (f64::from(n) - 1.0);
        let sigma = (var / f64::from(n)).sqrt();
        eprintln!(
            "computed sky on the desk, portal {portal_sampling}: {mean:.5e} ± {:.1e} relative, quadrature {expected:.5e}, {:.2} σ",
            sigma / mean,
            (mean - expected).abs() / sigma
        );
        assert!(
            (mean - expected).abs() <= 5.0 * sigma,
            "{mean} vs {expected}"
        );
    }
}

fn v3(a: [f64; 3]) -> Vec3<f64> {
    Vec3::new(a[0], a[1], a[2])
}

/// Glass cup, water and ice of the D1 scene in an empty scene: the media of the cup's faces.
fn cup_scene(file: &SceneFile, with_ice: bool) -> (Scene, CupFrame) {
    let c = &file.cups[0];
    let frame = CupFrame::new(c.base);
    let spec = cup_spec(c);
    let w = c.water.as_ref().unwrap();
    let glass = Glass::load(&repo_root().join("data/optics/glass/N-BK7.toml")).unwrap();
    let water_optics = WaterOptics::load().unwrap();
    let water = water_optics
        .glass_at(
            Temperature::new(w.temperature_c + 273.15),
            Density::new(w.density_kg_m3),
        )
        .unwrap();
    let lambdas = grid_m();
    let water_medium = MediumSpec::new(
        water_optics.absorption_spectrum(&lambdas).unwrap(),
        flat(0.0),
        0.0,
    )
    .unwrap();
    let ice_optics = IceOptics::load().unwrap();
    let ice_medium = MediumSpec::new(
        ice_optics.absorption_spectrum(&lambdas).unwrap(),
        flat(0.0),
        0.0,
    )
    .unwrap();
    let optics = CupOptics {
        glass,
        water: Some(water),
        water_medium: Some(water_medium),
        ice: Some(ice_optics.glass().unwrap()),
        ice_medium: Some(ice_medium),
    };
    let ice_sections: &[echo_cli::config::IceSection] = if with_ice { &c.ice } else { &[] };
    let ices = world_ice(
        &frame,
        ice_sections,
        w.fill_m,
        w.density_kg_m3,
        c.inner_radius_m,
    )
    .unwrap();
    let mut scene = Scene::new(echo_core::units::SpectralRadiance::new(0.0));
    add_cup(&mut scene, &frame, &spec, Some(w.fill_m), &optics, &ices).unwrap();
    (scene, frame)
}

fn flat(value: f64) -> echo_core::spectral::Spectrum {
    echo_core::spectral::Spectrum::new(&[
        (Length::new(360e-9), value),
        (Length::new(830e-9), value),
    ])
    .unwrap()
}

#[test]
fn every_face_of_the_cup_has_the_water_absorption_where_it_faces_water() {
    let file = d1_file();
    let (scene, frame) = cup_scene(&file, false);
    let c = &file.cups[0];
    let fill = c.water.as_ref().unwrap().fill_m;
    let ro = c.outer_radius_m;
    let ri = c.inner_radius_m;
    let base = frame.point(Vec3::zero());
    let y_surface = frame.point(v(0.0, 0.0, fill)).y;

    // The water surface, from above: water inside (medium on the water side), air outside.
    let ray = Ray::new(v(base.x, y_surface + 0.2, base.z), v(0.0, -1.0, 0.0));
    let (hit, prim) = scene.intersect(&ray).expect("the surface is hit");
    assert!((hit.point.y - y_surface).abs() < 1e-12);
    assert!(
        prim.material.interior.is_some(),
        "water surface: water inside"
    );
    assert!(
        prim.material.exterior.is_none(),
        "water surface: air outside"
    );

    // The inner wall, from inside the water: glass inside, water outside.
    let y_water = base.y + 0.03;
    let ray = Ray::new(v(base.x, y_water, base.z), v(1.0, 0.0, 0.0));
    let (hit, prim) = scene.intersect(&ray).expect("the inner wall is hit");
    let r = (hit.point.x - base.x).abs();
    assert!((r - ri).abs() < 1e-9, "inner wall at radius {r}");
    assert!(
        prim.material.interior.is_none(),
        "glass inside has no absorption"
    );
    assert!(
        prim.material.exterior.is_some(),
        "the wall faces water on its outside"
    );

    // The outer wall, from outside: air outside, glass inside.
    let ray = Ray::new(v(base.x + 1.0, y_water, base.z), v(-1.0, 0.0, 0.0));
    let (hit, prim) = scene.intersect(&ray).expect("the outer wall is hit");
    assert!((hit.point.x - base.x - ro).abs() < 1e-9);
    assert!(prim.material.interior.is_none());
    assert!(prim.material.exterior.is_none(), "outer wall faces air");
}

#[test]
fn ice_faces_have_the_ice_and_water_media_where_they_face_water() {
    let file = d1_file();
    let (scene, frame) = cup_scene(&file, true);
    let c = &file.cups[0];
    let fill = c.water.as_ref().unwrap().fill_m;
    let ices = world_ice(
        &frame,
        &c.ice,
        fill,
        c.water.as_ref().unwrap().density_kg_m3,
        c.inner_radius_m,
    )
    .unwrap();
    let ice = &ices[0];
    // Centre of the ice, in world coordinates, at its own position.
    let count = ice.solid.vertices().len() as f64;
    let centre = ice
        .solid
        .vertices()
        .iter()
        .fold(v(0.0, 0.0, 0.0), |a, p| a + *p)
        * (1.0 / count);
    // From above, through the part above the water: ice inside, air outside.
    let top = ice
        .solid
        .vertices()
        .iter()
        .fold(f64::MIN, |m, p| m.max(p.y));
    let ray = Ray::new(v(centre.x, top + 0.2, centre.z), v(0.0, -1.0, 0.0));
    let (_, prim) = scene.intersect(&ray).expect("ice top");
    assert!(
        prim.material.interior.is_some(),
        "ice inside: ice absorption"
    );
    assert!(
        prim.material.exterior.is_none(),
        "ice above water faces air"
    );
    // From the side, below the water surface: ice inside, water outside.
    let y_water = frame.point(v(0.0, 0.0, fill)).y;
    let y_below = y_water - 0.002;
    let ray = Ray::new(v(centre.x + 0.03, y_below, centre.z), v(-1.0, 0.0, 0.0));
    let (hit, prim) = scene.intersect(&ray).expect("ice side");
    assert!(hit.point.y < y_water + 1e-12);
    assert!(
        prim.material.interior.is_some(),
        "ice below water: ice absorption"
    );
    assert!(
        prim.material.exterior.is_some(),
        "ice below water faces water"
    );
}

#[test]
fn cup_with_caustics_refuses_polarizer_and_needs_the_sun() {
    let mut file = d1_file();
    file.camera.polarizer_deg = Some(0.0);
    // The polarized tracer has no camera-side branching (T-0107).
    file.render.camera_branch = 0;
    assert!(
        setup_of(&file).is_err(),
        "polarizer with the light tracer is refused"
    );

    let mut file = d1_file();
    file.sun.enabled = false;
    assert!(
        setup_of(&file).is_err(),
        "the light tracer needs the Sun disk"
    );
}

#[test]
fn caustic_with_cfa_and_spectral_output_is_accepted_and_consistent() {
    let mut file = d1_file();
    file.render.width = 24;
    file.render.height = 24;
    file.render.spp = 16;
    file.render.seed = 5;
    // Variant with a flat QE equal to the three CFA QE values, so that the CFA changes nothing.
    let mut flat = file.clone();
    flat.sensor.cfa = None;
    flat.sensor.cfa_qe = None;
    flat.sensor.qe = 0.5;
    let mut cfa = file.clone();
    cfa.sensor.cfa_qe = Some(echo_cli::config::ChannelQeSection {
        r: 0.5,
        g: 0.5,
        b: 0.5,
    });
    let flat_setup = setup_of(&flat).expect("flat variant");
    let cfa_setup = setup_of(&cfa).expect("CFA variant with the spectral EXR");
    let flat_frame = render(&flat_setup, 4).expect("flat render");
    let cfa_frame = render(&cfa_setup, 4).expect("CFA render");

    // (1) The CFA photosites with equal channel QE are the flat expectation, exactly.
    let n = flat_frame.expected_e.len();
    let max_mu = flat_frame
        .expected_e
        .iter()
        .cloned()
        .fold(0.0_f64, f64::max);
    assert!(max_mu > 0.0);
    let worst = flat_frame
        .expected_e
        .iter()
        .zip(&cfa_frame.expected_e)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        worst <= 1e-12 * max_mu,
        "CFA with equal QE differs by {worst} (max {max_mu})"
    );

    // (2) The bins integrate to the photoelectrons of the same samples. Each sample sits in one bin
    // and carries a non-negative weight, so the bin-centre wavelength differs from the sample's by at
    // most Δλ/2, and the relative error is at most (Δλ/2) / 360 nm.
    let bins = flat_setup.spectral.as_ref().expect("spectral output");
    let total = n;
    let bound = 0.5 * bins.width_nm * 1e-9 / 360e-9;
    let qe = 0.5;
    let (h, c) = (
        flat_setup.constants.h.value(),
        flat_setup.constants.c.value(),
    );
    let area_time = flat_setup.sensor.pixel_area.value() * flat_setup.sensor.exposure.value();
    let spectral = flat_frame.spectral.as_ref().expect("spectral frame");
    let mut worst_rel = 0.0_f64;
    for p in 0..total {
        let mu = flat_frame.expected_e[p];
        if mu <= 0.0 {
            continue;
        }
        let mut from_bins = 0.0;
        for (k, bin) in bins.bins.iter().enumerate() {
            let e = spectral[k * total + p];
            from_bins += e * bin.width.value() * bin.center.value() * qe / (h * c) * area_time;
        }
        let rel = (from_bins - mu).abs() / mu;
        worst_rel = worst_rel.max(rel);
    }
    eprintln!(
        "bins vs photoelectrons: worst relative difference {worst_rel:.3e}, bound {bound:.3e}"
    );
    assert!(worst_rel <= bound, "{worst_rel} > {bound}");

    // (3) The caustic is the same in the two renders: the brightness of the bright pixels agrees.
    let (mut a, mut b) = (0.0, 0.0);
    for p in 0..total {
        a += flat_frame.expected_e[p];
        b += cfa_frame.expected_e[p];
    }
    assert!(
        ((a - b) / a).abs() < 1e-12,
        "total photoelectrons {a} vs {b}"
    );
}

#[test]
fn d1_is_bit_identical_across_thread_counts_on_a_small_render() {
    let mut file = d1_file();
    file.render.width = 32;
    file.render.height = 32;
    file.render.spp = 8;
    let setup = setup_of(&file).expect("D1 builds");
    let one = render(&setup, 1).expect("one thread");
    let many = render(&setup, 5).expect("five threads");
    assert_eq!(one.raw, many.raw);
    assert_eq!(one.expected_e, many.expected_e);
    assert_eq!(one.spectral, many.spectral);
}
