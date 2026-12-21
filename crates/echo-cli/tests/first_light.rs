//! First image (T-0037): the `echo-cli` render of the sun, ground and glass sphere.
//!
//! The reference values do not run the path tracer:
//! - The mean RAW DN of the unoccluded ground equals the closed-form prediction of
//!   `echo_cli::reference` (sun disk irradiance, thin-lens camera equation, sensor QE and
//!   exposure). It is checked over the whole frame with the sphere removed.
//! - Determinism: the same seed gives bit-identical RAW for any thread count.
//! - Shadow: the glass sphere darkens the ground below the sun's blocked cone.
//! - Caustic: a 3 x 3 region of the ground is brighter than its unoccluded value (8192 spp).
//!
//! Terms: PH-08-087, PH-08-038, PH-28-004, PH-28-007

use std::path::{Path, PathBuf};

use echo_cli::config::SceneFile;
use echo_cli::load_registry;
use echo_cli::reference::{predicted_expected_e, predicted_ground_mean_dn};
use echo_cli::render::{Frame, render};
use echo_cli::setup::{RenderSetup, build_from_file};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scene_file() -> SceneFile {
    let path = repo_root().join("scenes/first_light.echo.toml");
    let text = std::fs::read_to_string(&path).expect("read first_light scene");
    toml::from_str(&text).expect("parse first_light scene")
}

/// Builds the setup of `file` with the defaults from `params/` and the scene directory as base.
fn setup_of(file: &SceneFile) -> RenderSetup {
    let registry = load_registry(&repo_root().join("params")).expect("load params");
    build_from_file(file, &repo_root().join("scenes"), &registry).expect("build setup")
}

fn mean_dn(frame: &Frame) -> f64 {
    frame.raw.iter().map(|&v| f64::from(v)).sum::<f64>() / frame.raw.len() as f64
}

/// Per-pixel ratio of the rendered to the unoccluded ground signal.
fn ground_ratio(setup: &RenderSetup, frame: &Frame) -> Vec<f64> {
    let predicted = predicted_expected_e(setup);
    frame
        .expected_e
        .iter()
        .zip(&predicted)
        .map(|(&measured, &expected)| measured / expected)
        .collect()
}

/// Brightest mean over any 3 x 3 pixel block of `values` (row-major, `w` x `h`).
fn brightest_3x3(values: &[f64], w: usize, h: usize) -> f64 {
    let mut brightest: f64 = 0.0;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let mut sum = 0.0;
            for dy in 0..3 {
                for dx in 0..3 {
                    sum += values[(y + dy - 1) * w + (x + dx - 1)];
                }
            }
            brightest = brightest.max(sum / 9.0);
        }
    }
    brightest
}

/// Ground only (no sphere): the mean DN matches the closed-form prediction over the whole frame.
///
/// The frame keeps the 128 x 128 pixel pitch of the scene. A larger pixel collects more
/// electrons than the test full well (6.5e7 e⁻) and clips, which would hide the comparison.
#[test]
fn ground_mean_dn_matches_closed_form_prediction() {
    let mut file = scene_file();
    file.spheres.clear();
    file.render.spp = 16;
    let setup = setup_of(&file);

    let frame = render(&setup, 4).expect("render");
    let predicted = predicted_ground_mean_dn(&setup);
    let measured = mean_dn(&frame);
    let rel = (measured - predicted).abs() / predicted;
    eprintln!("ground mean DN: measured {measured:.2}, predicted {predicted:.2}, rel {rel:.4}");
    assert!(
        rel <= 0.05,
        "mean DN {measured} differs from the prediction {predicted} by {rel}"
    );
}

/// The same seed gives bit-identical RAW for one and several threads, and repeated runs agree.
#[test]
fn same_seed_gives_bit_identical_raw() {
    let mut file = scene_file();
    file.render.width = 32;
    file.render.height = 32;
    file.render.spp = 8;
    let setup = setup_of(&file);

    let one = render(&setup, 1).expect("render 1 thread");
    let many = render(&setup, 3).expect("render 3 threads");
    let again = render(&setup, 3).expect("render again");
    assert_eq!(one.raw, many.raw, "thread count changed the RAW");
    assert_eq!(many.raw, again.raw, "repeated run changed the RAW");
}

/// The glass sphere casts a shadow: somewhere the ground is much darker than its unoccluded
/// value (the sun is blocked by the sphere and the ground is lit by nothing else).
#[test]
fn glass_sphere_casts_a_shadow() {
    let file = scene_file();
    let setup = setup_of(&file);
    let frame = render(&setup, 4).expect("render");
    let ratio = ground_ratio(&setup, &frame);
    let darkest = ratio.iter().cloned().fold(f64::INFINITY, f64::min);
    eprintln!("ground ratio: darkest pixel {darkest:.4}");
    assert!(
        darkest < 0.5,
        "no shadow darker than the unoccluded ground: {darkest}"
    );
}

/// Caustic under the glass sphere: some 3 x 3 pixel block of the ground is brighter than its
/// unoccluded value.
///
/// The caustic reaches the camera only through a diffuse bounce that hits the sphere and then
/// leaves into the 0.27° solar disk, so it converges slowly. At 64 spp (the demo setting) no
/// block is brighter than about 1.01x. At 8192 spp the brightest block is 1.8x to 2.9x for
/// seeds 37, 1 and 2, but the signal is still noisy (fireflies dominate). The test uses
/// 8192 spp at seed 37 and is deterministic. The region is not checked for convergence.
#[test]
fn glass_sphere_shows_caustic_region() {
    let mut file = scene_file();
    file.render.spp = 8192;
    let setup = setup_of(&file);
    let frame = render(&setup, 8).expect("render");
    let ratio = ground_ratio(&setup, &frame);
    let block = brightest_3x3(&ratio, frame.width, frame.height);
    eprintln!("ground ratio: brightest 3x3 block {block:.3}");
    assert!(
        block > 1.05,
        "no caustic region brighter than the unoccluded ground: {block}"
    );
}
