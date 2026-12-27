//! T-0065: the `echo-cli` options of the spectral EXR, the CFA, the polarizer and the sphere
//! interior medium, checked against closed forms and against the render's own expectations.
//!
//! Analytic scenes. The plate scene is a dielectric plane `z = 0` (N-BK7, dispersive) in front of
//! an emissive ground `y = 0`, clipped to `z ≤ 0`. Nothing else emits, the environment is black,
//! and the ground behind the plate is clipped away. So the camera sees only the plate's Fresnel
//! reflection of the ground, `I(λ) = R(λ, θ)`-weighted emission, and the transmitted rays escape
//! to black. The reflectances come from the Fresnel formulas written here, with the index taken
//! from the N-BK7 data file (not from the code under test). A fixed per-pixel pinhole direction
//! stands in for the thin-lens projection (the aperture is `f/1000`).
//!
//! The emissive ground alone (no plate) gives an unpolarized, spatially uniform, deterministic
//! radiance, so it is the reference for the CFA and the `½` rule of an ideal polarizer.
//!
//! Terms: PH-28-004, PH-28-010, PH-08-033, PH-08-038, PH-08-093, PH-08-087

use std::path::{Path, PathBuf};

use echo_cli::config::SceneFile;
use echo_cli::load_registry;
use echo_cli::output::{SPECTRAL_FILE, write_outputs};
use echo_cli::render::{Frame, render};
use echo_cli::setup::{RenderSetup, build_from_file};
use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Plane, Shape};
use echo_light::integrator::{ClipHalfSpace, Material, Primitive, Scene, SpectralSurface};
use echo_observer::camera::camera_equation_spectral_irradiance;
use echo_observer::output::exr::read_spectral_exr;
use echo_observer::sensor::expected_photoelectrons;
use echo_optmat::dispersion::Glass;

/// Radiance of the emissive ground (W sr⁻¹ m⁻² m⁻¹), flat over wavelength. The order of the sun
/// on the ground is `6 × 10⁷`.
const GROUND_EMISSION: f64 = 1.0e8;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn build(text: &str) -> RenderSetup {
    let file: SceneFile = toml::from_str(text).expect("parse scene");
    let registry = load_registry(&repo_root().join("params")).expect("load params");
    build_from_file(&file, &repo_root().join("scenes"), &registry).expect("build setup")
}

fn glass() -> Glass {
    Glass::load(&repo_root().join("data/optics/glass/N-BK7.toml")).expect("load N-BK7")
}

fn flat(value: f64) -> Spectrum {
    Spectrum::new(&[(Length::new(360e-9), value), (Length::new(830e-9), value)])
        .expect("flat spectrum")
}

/// Plate scene: N-BK7 plane at `z = 0` facing the camera, the ground emitting for `z ≤ 0`.
fn plate_scene() -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    let ground = Primitive::new(
        Shape::Plane(Plane::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        )),
        Material::lambertian(flat(0.0)).with_emission(SpectralRadiance::new(GROUND_EMISSION)),
    )
    .clipped(ClipHalfSpace::new(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
    ));
    let plate = Primitive::new(
        Shape::Plane(Plane::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
        )),
        Material::surface(SpectralSurface::dielectric(glass(), 0.0).expect("dielectric")),
    );
    scene.push(ground);
    scene.push(plate);
    scene
}

/// Ground-only scene (no plate): the emissive ground at `z ≤ 0`, nothing else.
fn ground_scene() -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    let ground = Primitive::new(
        Shape::Plane(Plane::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        )),
        Material::lambertian(flat(0.0)).with_emission(SpectralRadiance::new(GROUND_EMISSION)),
    )
    .clipped(ClipHalfSpace::new(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
    ));
    scene.push(ground);
    scene
}

/// Plate-scene camera: a thin lens with `f/1000` (near pinhole), looking at the plate at 56°.
fn plate_toml(
    width: usize,
    height: usize,
    spp: u32,
    extra_sensor: &str,
    extra_output: &str,
) -> String {
    plate_toml_eye(
        "[0.0, 1.8, -1.0]",
        width,
        height,
        spp,
        extra_sensor,
        extra_output,
    )
}

/// Plate-scene camera with the eye at `eye` (a TOML array), looking at `(0, 0.3, 0)`.
fn plate_toml_eye(
    eye: &str,
    width: usize,
    height: usize,
    spp: u32,
    extra_sensor: &str,
    extra_output: &str,
) -> String {
    format!(
        "[render]\nwidth = {width}\nheight = {height}\nspp = {spp}\nseed = 65\n\n\
         [camera]\neye = {eye}\ntarget = [0.0, 0.3, 0.0]\nup = [0.6, 1.0, 0.0]\n\
         model = \"thin_lens\"\nfocal_length_m = 0.05\nf_number = 1000.0\nfocus_distance_m = 1.8\n\
         sensor_width_m = 0.004\nsensor_height_m = 0.004\n\n\
         [sun]\nzenith_deg = 40.0\n\n[ground]\nalbedo = 0.0\n\n{extra_output}\n\
         [sensor]\nqe = 0.5\ngain_e_per_dn = 1000.0\nfull_well_e = 6.5e7\n\
         read_noise_e_rms = 10.0\ndark_rate_e_per_s = 0.0\nblack_level_dn = 64\nadc_bits = 16\n\
         {extra_sensor}\n\
         [exposure]\nrule = \"sunny16\"\niso = 100.0\n"
    )
}

/// Ground-only camera: looks at the emissive ground near `z = -0.5`, `N = 16`.
fn ground_toml(
    width: usize,
    height: usize,
    spp: u32,
    extra_sensor: &str,
    extra_camera: &str,
) -> String {
    format!(
        "[render]\nwidth = {width}\nheight = {height}\nspp = {spp}\nseed = 66\n\n\
         [camera]\neye = [0.0, 1.0, -1.0]\ntarget = [0.0, 0.0, -0.5]\nup = [0.0, 1.0, 0.0]\n\
         model = \"thin_lens\"\nfocal_length_m = 0.05\nf_number = 16.0\nfocus_distance_m = 1.1\n\
         sensor_width_m = 0.002\nsensor_height_m = 0.002\n{extra_camera}\n\n\
         [sun]\nzenith_deg = 40.0\n\n[ground]\nalbedo = 0.0\n\n\
         [sensor]\nqe = 0.5\ngain_e_per_dn = 1000.0\nfull_well_e = 6.5e7\n\
         read_noise_e_rms = 10.0\ndark_rate_e_per_s = 0.0\nblack_level_dn = 64\nadc_bits = 16\n\
         {extra_sensor}\n\
         [exposure]\nrule = \"sunny16\"\niso = 100.0\n"
    )
}

/// Pinhole limit of the thin-lens camera for pixel `(px, py)`: world origin and unit direction
/// of the ray through the lens centre.
fn pixel_ray(setup: &RenderSetup, px: usize, py: usize) -> (f64, f64, Vec3<f64>) {
    let (w, h) = (setup.width as f64, setup.height as f64);
    let sx = (px as f64 + 0.5 - 0.5 * w) * setup.pitch.0.value();
    let sy = (py as f64 + 0.5 - 0.5 * h) * setup.pitch.1.value();
    let r = setup
        .camera
        .generate_ray(Length::new(sx), Length::new(sy), (0.0, 0.0))
        .expect("inside the sensor");
    let [ex, ey, ez] = setup.axes;
    let dir = ex * r.direction.x + ey * r.direction.y + ez * r.direction.z;
    (sx, sy, dir.normalized())
}

/// Unpolarized Fresnel reflectances `(R_s, R_p)` at a boundary from air (`n1 = 1`) into index
/// `n2`, for an incidence cosine `cos_i`. Born & Wolf §1.5, written out here as the reference.
fn fresnel_reflectances(cos_i: f64, n2: f64) -> (f64, f64) {
    let sin_i2 = 1.0 - cos_i * cos_i;
    let cos_t = (1.0 - sin_i2 / (n2 * n2)).sqrt();
    let r_s = (cos_i - n2 * cos_t) / (cos_i + n2 * cos_t);
    let r_p = (n2 * cos_i - cos_t) / (n2 * cos_i + cos_t);
    (r_s * r_s, r_p * r_p)
}

/// Analytic expected photoelectrons of one pixel of the plate scene, with the polarizer at
/// `polarizer` (rad) or without it. The reflection is the Fresnel reflection of the unpolarized
/// ground at each wavelength; the camera equation and the sensor integral are the same closed
/// forms as in the observer, applied to the analytic irradiance.
fn analytic_plate_pixel(
    setup: &RenderSetup,
    glass: &Glass,
    px: usize,
    py: usize,
    polarizer: Option<f64>,
) -> f64 {
    let (sx, sy, dir) = pixel_ray(setup, px, py);
    let plate_normal = Vec3::new(0.0, 0.0, -1.0);
    // Propagation of the light at the camera: from the plate back to the eye.
    let k = dir * -1.0;
    let cos_i = k.dot(plate_normal);
    // s direction of the plate: normal to the plane of incidence.
    let s_hat = plate_normal.cross(dir).normalized();
    // Stokes frame of the camera (ADR-0005): reference `e1` from the sensor x axis, `e2 = k × e1`.
    let reference = setup.axes[0];
    let e1 = (reference - k * reference.dot(k)).normalized();
    let e2 = k.cross(e1);
    let phi = s_hat.dot(e2).atan2(s_hat.dot(e1));
    let field_angle = (sx * sx + sy * sy)
        .sqrt()
        .atan2(setup.camera.sensor_distance().value());
    let (n_f, m) = (setup.camera.f_number(), setup.camera.magnification());
    let table: Vec<(Length, SpectralRadiance)> = (360..=830)
        .map(|nm| {
            let lambda = Length::new(f64::from(nm) * 1e-9);
            let n2 = glass.refractive_index(lambda).expect("index in range");
            let (r_s, r_p) = fresnel_reflectances(cos_i, n2);
            let (i_s, i_p) = (r_s * GROUND_EMISSION / 2.0, r_p * GROUND_EMISSION / 2.0);
            let intensity = match polarizer {
                None => i_s + i_p,
                Some(theta) => 0.5 * ((i_s + i_p) + (i_s - i_p) * (2.0 * (theta - phi)).cos()),
            };
            let e = camera_equation_spectral_irradiance(
                SpectralRadiance::new(intensity),
                1.0,
                n_f,
                m,
                field_angle,
            );
            (lambda, e)
        })
        .collect();
    expected_photoelectrons(
        &table,
        &setup.qe,
        setup.sensor.pixel_area,
        setup.sensor.exposure,
    )
    .expect("table is valid")
}

/// Mean and standard error of the mean of `values`, the error from the sample spread.
fn mean_and_se(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Channel of the photosite `(x, y)` in a Bayer pattern given by the scene's `cfa` string.
fn channel_index(pattern: &str, x: usize, y: usize) -> usize {
    let tile: [[usize; 2]; 2] = match pattern {
        "rggb" => [[0, 1], [1, 2]],
        "grbg" => [[1, 0], [2, 1]],
        "gbrg" => [[1, 2], [0, 1]],
        "bggr" => [[2, 1], [1, 0]],
        other => panic!("unknown pattern {other}"),
    };
    tile[y % 2][x % 2]
}

#[test]
fn spectral_exr_bins_integrate_to_the_expected_photoelectrons() {
    // Dispersive plate; the bins must integrate to the same render's expected photoelectrons
    // within the bin-width bound. Also checks the EXR file round trip and thread invariance.
    let text = plate_toml(
        16,
        16,
        512,
        "",
        "[output]\nspectral_exr = true\nbin_width_nm = 5.0\n",
    );
    let mut setup = build(&text);
    setup.scene = plate_scene();
    let one = render(&setup, 1).expect("render");
    let four = render(&setup, 4).expect("render");
    assert_eq!(one.raw, four.raw, "RAW is thread-invariant");
    assert_eq!(
        one.spectral, four.spectral,
        "spectral bins are thread-invariant"
    );

    let frame: &Frame = &four;
    let bins = setup.spectral.as_ref().expect("bins on");
    let values = frame.spectral.as_ref().expect("spectral values");
    let total = frame.width * frame.height;
    let qe = setup.qe.eval(Length::new(600e-9));
    let (hc, area, t) = (
        setup.constants.h.value() * setup.constants.c.value(),
        setup.sensor.pixel_area.value(),
        setup.sensor.exposure.value(),
    );
    let mut integral = 0.0;
    let mut mass = 0.0;
    for (k, bin) in bins.bins.iter().enumerate() {
        let (d, centre) = (bin.width.value(), bin.center.value());
        for p in 0..total {
            let e = values[k * total + p];
            integral += e * d * qe * centre / hc * area * t;
            mass += e * d;
        }
    }
    let expected: f64 = frame.expected_e.iter().sum();
    let max_half_width = 0.5 * bins.bins[0].width.value();
    let bound = max_half_width * qe / hc * area * t * mass;
    let difference = integral - expected;
    println!(
        "EXR integral {integral:.6e}, expected {expected:.6e}, diff {difference:.3e}, bin-width bound {bound:.3e}"
    );
    assert!(
        difference.abs() <= bound,
        "bins {integral} vs expected {expected}, bound {bound}"
    );

    // The file holds the same values (f32 rounding only).
    let dir = std::env::temp_dir().join(format!("echo-t0065-exr-{}", std::process::id()));
    write_outputs(&dir, &setup, frame).expect("write outputs");
    let image = read_spectral_exr(dir.join(SPECTRAL_FILE)).expect("read exr");
    assert_eq!(image.bins().len(), bins.bins.len());
    for (i, v) in image.values().iter().enumerate() {
        let stored = v.value() as f64;
        let rendered = values[i];
        let tol = 1e-6 * rendered.abs() + 1e-30;
        assert!(
            (stored - rendered).abs() <= tol,
            "value {i}: file {stored} vs {rendered}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn spectral_bins_follow_the_dispersive_plate_per_range_5sigma() {
    // Per pixel, the bins of three ranges (blue, green, red) against the analytic integral of
    // the Fresnel reflection. The residual spread over the pixels gives the standard error.
    let text = plate_toml(
        16,
        16,
        2048,
        "",
        "[output]\nspectral_exr = true\nbin_width_nm = 5.0\n",
    );
    let mut setup = build(&text);
    setup.scene = plate_scene();
    let frame = render(&setup, 4).expect("render");
    let bins = setup.spectral.as_ref().expect("bins on");
    let values = frame.spectral.as_ref().expect("spectral values");
    let total = frame.width * frame.height;
    let glass = glass();
    let ranges = [(360.0, 480.0), (480.0, 600.0), (600.0, 830.0)];
    for (lo, hi) in ranges {
        let mut residuals = Vec::with_capacity(total);
        for p in 0..total {
            let (px, py) = (p % frame.width, p / frame.width);
            let rendered: f64 = bins
                .bins
                .iter()
                .enumerate()
                .filter(|(_, b)| {
                    let nm = b.center.value() * 1e9;
                    nm > lo && nm < hi
                })
                .map(|(k, b)| values[k * total + p] * b.width.value())
                .sum();
            // Analytic irradiance integral over the same range (1 nm grid).
            let (sx, sy, dir) = pixel_ray(&setup, px, py);
            let field_angle = (sx * sx + sy * sy)
                .sqrt()
                .atan2(setup.camera.sensor_distance().value());
            let analytic: f64 = (lo as i32..hi as i32)
                .map(|nm| {
                    let lambda = f64::from(nm) + 0.5;
                    let l = Length::new(lambda * 1e-9);
                    let n2 = glass.refractive_index(l).expect("index");
                    let cos_i = (dir * -1.0).dot(Vec3::new(0.0, 0.0, -1.0));
                    let (r_s, r_p) = fresnel_reflectances(cos_i, n2);
                    let intensity = (r_s + r_p) * GROUND_EMISSION / 2.0;
                    let e = camera_equation_spectral_irradiance(
                        SpectralRadiance::new(intensity),
                        1.0,
                        setup.camera.f_number(),
                        setup.camera.magnification(),
                        field_angle,
                    )
                    .value();
                    e * 1e-9
                })
                .sum();
            residuals.push(rendered - analytic);
        }
        let (mean, se) = mean_and_se(&residuals);
        let scale: f64 = residuals.iter().map(|r| r.abs()).sum::<f64>() / total as f64;
        println!(
            "range {lo}-{hi} nm: mean residual {mean:.4e}, SE {se:.3e} ({:.2} % of mean |value| {scale:.3e}), {:.2} sigma",
            100.0 * se / scale,
            mean / se
        );
        assert!(mean.abs() <= 5.0 * se, "range {lo}-{hi}: {mean} vs SE {se}");
    }
}

#[test]
fn polarizer_on_the_dispersive_plate_follows_malus_law_5sigma() {
    // Incidence 56.3° (near Brewster for n = 1.5): the eye on the line 1.8 m from (0, 0.3, 0).
    check_malus_law(&plate_toml(16, 16, 2048, "", ""), "56.3 deg");
}

#[test]
fn polarizer_on_the_dispersive_plate_at_30_degrees_follows_malus_law_5sigma() {
    // A general, non-Brewster incidence of 30°: eye at (0, 1.2, -1.559), 1.8 m from the aim point.
    check_malus_law(
        &plate_toml_eye("[0.0, 1.2, -1.559]", 16, 16, 2048, "", ""),
        "30 deg",
    );
}

/// Several polarizer angles on one plate geometry. Every pixel is checked against the analytic
/// Malus law of the Fresnel reflection of the dispersive plate, with the standard error from the
/// pixel-to-pixel spread.
fn check_malus_law(text: &str, label: &str) {
    let mut setup = build(text);
    setup.scene = plate_scene();
    let glass = glass();
    let total = setup.width * setup.height;
    for deg in [0.0_f64, 25.0, 60.0, 90.0, 135.0] {
        setup.polarizer = Some(deg.to_radians());
        let frame = render(&setup, 4).expect("render");
        let mut residuals = Vec::with_capacity(total);
        let mut mean_mu = 0.0;
        #[allow(clippy::needless_range_loop)]
        for p in 0..total {
            let (px, py) = (p % setup.width, p / setup.width);
            let analytic = analytic_plate_pixel(&setup, &glass, px, py, Some(deg.to_radians()));
            residuals.push(frame.expected_e[p] - analytic);
            mean_mu += analytic / total as f64;
        }
        let (mean, se) = mean_and_se(&residuals);
        println!(
            "[{label}] polarizer {deg:>5.1} deg: mean residual {mean:+.4e} e-, SE {se:.3e} e- ({:.3} % of the mean {mean_mu:.4e} e-), {:+.2} sigma",
            100.0 * se / mean_mu,
            mean / se
        );
        assert!(
            mean.abs() <= 5.0 * se,
            "polarizer {deg} deg: residual {mean} vs SE {se}"
        );
    }
}

#[test]
fn polarizer_on_unpolarized_ground_transmits_one_half_at_every_angle() {
    // No plate: the ground emits unpolarized light, so the ideal polarizer passes exactly ½.
    let text = ground_toml(8, 8, 4, "", "");
    let mut setup = build(&text);
    setup.scene = ground_scene();
    setup.polarizer = None;
    let open = render(&setup, 2).expect("render");
    for deg in [0.0_f64, 17.0, 45.0, 90.0, 133.0] {
        setup.polarizer = Some(deg.to_radians());
        let polarized = render(&setup, 2).expect("render");
        for (p, (a, b)) in polarized
            .expected_e
            .iter()
            .zip(&open.expected_e)
            .enumerate()
        {
            let ratio = a / b;
            assert!(
                (ratio - 0.5).abs() < 1e-12,
                "pixel {p} at {deg} deg: ratio {ratio}"
            );
        }
    }
}

#[test]
fn cfa_raw_matches_the_per_channel_prediction_5sigma() {
    // Emissive ground, RGGB with flat test QEs 0.3 / 0.5 / 0.7. Each photosite is checked
    // against the prediction of the channel it records; the residual spread gives the SE.
    let text = ground_toml(
        32,
        32,
        64,
        "cfa = \"rggb\"\n[sensor.cfa_qe]\nr = 0.3\ng = 0.5\nb = 0.7\n",
        "",
    );
    let mut setup = build(&text);
    setup.scene = ground_scene();
    let frame = render(&setup, 4).expect("render");
    let qe_values = setup.cfa.as_ref().expect("cfa on").qe_values;
    let (w, h) = (setup.width, setup.height);
    let mut per_channel: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut raw_per_channel: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            let c = channel_index("rggb", x, y);
            // Analytic photoelectrons of the ground at this pixel, with the channel's flat QE.
            let (sx, sy, _) = pixel_ray(&setup, x, y);
            let field_angle = (sx * sx + sy * sy)
                .sqrt()
                .atan2(setup.camera.sensor_distance().value());
            let table: Vec<(Length, SpectralRadiance)> = (360..=830)
                .map(|nm| {
                    let e = camera_equation_spectral_irradiance(
                        SpectralRadiance::new(GROUND_EMISSION),
                        1.0,
                        setup.camera.f_number(),
                        setup.camera.magnification(),
                        field_angle,
                    );
                    (Length::new(f64::from(nm) * 1e-9), e)
                })
                .collect();
            let qe = flat(qe_values[c]);
            let predicted = expected_photoelectrons(
                &table,
                &qe,
                setup.sensor.pixel_area,
                setup.sensor.exposure,
            )
            .expect("table");
            per_channel[c].push(frame.expected_e[p] - predicted);
            let predicted_dn =
                f64::from(setup.sensor.black_level_dn) + predicted / setup.sensor.gain_e_per_dn;
            raw_per_channel[c].push(f64::from(frame.raw[p]) - predicted_dn);
        }
    }
    for (c, name) in ["R", "G", "B"].iter().enumerate() {
        let (mean, se) = mean_and_se(&per_channel[c]);
        let (raw_mean, raw_se) = mean_and_se(&raw_per_channel[c]);
        println!(
            "CFA {name}: expected_e residual {mean:+.4e} e- (SE {se:.3e}, {:+.2} sigma); RAW residual {raw_mean:+.3} DN (SE {raw_se:.3} DN, {:+.2} sigma)",
            mean / se,
            raw_mean / raw_se
        );
        assert!(
            mean.abs() <= 5.0 * se,
            "{name} expected residual {mean} vs SE {se}"
        );
        assert!(
            raw_mean.abs() <= 5.0 * raw_se,
            "{name} RAW residual {raw_mean} vs SE {raw_se}"
        );
    }
}

#[test]
fn cfa_preview_is_neutral_like_the_white_balanced_mono_preview() {
    // Sun-lit grey ground. With equal flat channel QEs the CFA preview is neutral, and the
    // monochrome preview with the sun white balance is neutral too. The chroma is compared.
    let sun = "[sun]\nzenith_deg = 40.0\nazimuth_deg = 0.0\n";
    let base = format!(
        "[render]\nwidth = 24\nheight = 24\nspp = 512\nseed = 67\n\n\
         [camera]\neye = [0.0, 2.0, 0.0]\ntarget = [0.0, 0.0, 0.0]\nup = [0.0, 0.0, -1.0]\n\
         model = \"thin_lens\"\nfocal_length_m = 0.05\nf_number = 8.0\nfocus_distance_m = 2.0\n\
         sensor_width_m = 0.015\nsensor_height_m = 0.015\n\n{sun}\n[ground]\nalbedo = 0.18\n\n"
    );
    let sensor = "[sensor]\nqe = 0.5\ngain_e_per_dn = 1000.0\nfull_well_e = 6.5e7\n\
                  read_noise_e_rms = 10.0\ndark_rate_e_per_s = 0.0\nblack_level_dn = 64\nadc_bits = 16\n";
    let exposure = "[exposure]\nrule = \"sunny16\"\niso = 100.0\n";
    let cfa_text = format!(
        "{base}{sensor}cfa = \"rggb\"\n[sensor.cfa_qe]\nr = 0.5\ng = 0.5\nb = 0.5\n\n{exposure}"
    );
    let mono_text = format!("{base}[preview]\nwhite_balance = \"sun\"\n\n{sensor}\n{exposure}");
    let chroma = |frame: &Frame| -> [f64; 2] {
        let mut sum = [0.0_f64; 3];
        for y in 8..16 {
            for x in 8..16 {
                let rgb = frame.preview.pixels()[y * frame.width + x];
                for k in 0..3 {
                    sum[k] += rgb[k];
                }
            }
        }
        [sum[0] / sum[1], sum[2] / sum[1]]
    };
    let cfa_setup = build(&cfa_text);
    let cfa = render(&cfa_setup, 4).expect("cfa render");
    let mono_setup = build(&mono_text);
    let mono = render(&mono_setup, 4).expect("mono render");
    let [cfa_rg, cfa_bg] = chroma(&cfa);
    let [mono_rg, mono_bg] = chroma(&mono);
    println!(
        "CFA preview R/G {cfa_rg:.5}, B/G {cfa_bg:.5}; mono (sun WB) R/G {mono_rg:.5}, B/G {mono_bg:.5}"
    );
    // The demosaic mixes neighbouring photosites, whose sampling noise differs, so the CFA
    // chroma is neutral only up to that noise (the channels agree exactly at each photosite).
    assert!(
        (cfa_rg - 1.0).abs() < 0.01 && (cfa_bg - 1.0).abs() < 0.01,
        "CFA preview not neutral"
    );
    assert!(
        (mono_rg - 1.0).abs() < 0.01 && (mono_bg - 1.0).abs() < 0.01,
        "mono WB preview not neutral"
    );
}

#[test]
fn sphere_interior_medium_absorbs_the_light_that_passes_through_it() {
    // An N-BK7 sphere on the emissive ground, with and without an absorbing interior. The
    // medium is the only difference, so the expected photoelectrons of the frame must drop.
    let text = ground_toml(8, 8, 64, "", "");
    let total = |sigma_a: f64| -> f64 {
        let mut setup = build(&text);
        let mut scene = ground_scene();
        let sphere =
            Material::surface(SpectralSurface::dielectric(glass(), 0.0).expect("dielectric"));
        let sphere = if sigma_a > 0.0 {
            sphere.with_interior(
                echo_light::volume::MediumSpec::new(flat(sigma_a), flat(0.0), 0.0).expect("medium"),
            )
        } else {
            sphere
        };
        scene.push(Primitive::new(
            Shape::Sphere(echo_light::geometry::Sphere::new(
                Vec3::new(0.0, 0.05, -0.5),
                0.05,
            )),
            sphere,
        ));
        setup.scene = scene;
        render(&setup, 2).expect("render").expected_e.iter().sum()
    };
    let clear = total(0.0);
    let absorbing = total(400.0);
    println!("interior medium: clear {clear:.4e} e-, absorbing (400 m^-1) {absorbing:.4e} e-");
    assert!(
        absorbing < 0.9 * clear,
        "absorbing interior must darken the image"
    );
}

/// Checks that `text` is rejected with a message containing `keyword`.
fn rejected(text: &str, keyword: &str) {
    let registry = load_registry(&repo_root().join("params")).expect("load params");
    let file: SceneFile = toml::from_str(text).expect("parse scene");
    match build_from_file(&file, &repo_root().join("scenes"), &registry) {
        Ok(_) => panic!("accepted, expected a rejection mentioning `{keyword}`"),
        Err(e) => assert!(
            e.to_string().contains(keyword),
            "message `{e}` does not mention `{keyword}`"
        ),
    }
}

#[test]
fn invalid_option_combinations_are_rejected() {
    // Caustic light tracer with a polarizer.
    let caustic_polarized = plate_toml(8, 8, 4, "", "")
        .replace("[render]\n", "[render]\ncaustics = \"light_tracer\"\n")
        .replace(
            "model = \"thin_lens\"",
            "model = \"thin_lens\"\npolarizer_deg = 30.0",
        );
    rejected(&caustic_polarized, "cannot be combined");
    // Polarizer on the sequential lens (the prescription of the lens scene).
    let lens_text =
        std::fs::read_to_string(repo_root().join("scenes/lens.echo.toml")).expect("lens scene");
    let lens_polarized =
        lens_text.replace("model = \"lens\"", "model = \"lens\"\npolarizer_deg = 30.0");
    rejected(&lens_polarized, "thin_lens");
    // CFA without its channel QE, with an unknown phase, with a zero QE, with white balance.
    rejected(&plate_toml(8, 8, 4, "cfa = \"rggb\"\n", ""), "cfa_qe");
    rejected(
        &plate_toml(
            8,
            8,
            4,
            "cfa = \"xxxx\"\n[sensor.cfa_qe]\nr = 0.1\ng = 0.1\nb = 0.1\n",
            "",
        ),
        "unknown cfa pattern",
    );
    rejected(
        &plate_toml(
            8,
            8,
            4,
            "cfa = \"rggb\"\n[sensor.cfa_qe]\nr = 0.0\ng = 0.1\nb = 0.1\n",
            "",
        ),
        "must be positive",
    );
    let wb_cfa = plate_toml(
        8,
        8,
        4,
        "cfa = \"rggb\"\n[sensor.cfa_qe]\nr = 0.1\ng = 0.1\nb = 0.1\n",
        "",
    )
    .replace("[ground]", "[preview]\nwhite_balance = \"sun\"\n\n[ground]");
    rejected(&wb_cfa, "white_balance");
    // CFA with the light tracer is accepted since T-0063 (the light tracer adds to every channel
    // and bin); the polarizer is still refused (above). The zero spectral bin width is refused.
    let caustic_cfa = plate_toml(
        8,
        8,
        4,
        "cfa = \"rggb\"\n[sensor.cfa_qe]\nr = 0.1\ng = 0.1\nb = 0.1\n",
        "",
    )
    .replace("[render]\n", "[render]\ncaustics = \"light_tracer\"\n");
    // The light tracer needs a finite object for its bound: a small Lambertian sphere.
    let caustic_cfa = format!(
        "{caustic_cfa}\n[[sphere]]\ncenter = [0.0, 0.1, 0.0]\nradius_m = 0.05\nmaterial = \"lambert\"\nalbedo = 0.5\n"
    );
    let registry = load_registry(&repo_root().join("params")).expect("load params");
    let file: SceneFile = toml::from_str(&caustic_cfa).expect("parse scene");
    build_from_file(&file, &repo_root().join("scenes"), &registry)
        .expect("light tracer with CFA is accepted (T-0063)");
    rejected(
        &plate_toml(
            8,
            8,
            4,
            "",
            "[output]\nspectral_exr = true\nbin_width_nm = 0.0\n",
        ),
        "bin_width_nm",
    );
}
