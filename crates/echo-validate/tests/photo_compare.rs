//! L6 real-photo protocol tests: `echo_validate::photo_compare` (T-0206).
//!
//! Reference values, none taken from the implementation:
//! - sRGB transfer function: IEC 61966-2-1:1999 (threshold 0.04045, linear slope 12.92,
//!   exponent 2.4, offset 0.055). The value at encoded 0.5 is an independent evaluation of
//!   the formula with a calculator, rounded to 7 digits.
//! - Primaries and white: sRGB primaries (0.64, 0.33), (0.30, 0.60), (0.15, 0.06) and the D65
//!   white point (0.3127, 0.3290), from IEC 61966-2-1 and CIE 15:2004.
//! - Analytic ramps and exponentials: the expected slope and width are the generator's
//!   parameters, not the implementation's output.
//!
//! Terms: PH-30-015

use echo_validate::photo::LinearImage;
use echo_validate::photo_compare::{
    chromaticity_xy, linear_to_srgb, linearize, log2_slope_per_sample, measure, srgb_to_linear,
    transition_width_samples,
};

fn grey(w: usize, h: usize, f: impl Fn(usize, usize) -> f64) -> LinearImage {
    let mut data = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            data.push(f(x, y));
        }
    }
    LinearImage::new(w, h, 1, data).expect("valid size")
}

#[test]
fn srgb_inverse_matches_iec_value_at_half() {
    // 0.5 encoded -> ((0.5 + 0.055) / 1.055)^2.4 = 0.2140414 (7-digit calculator value).
    assert!((srgb_to_linear(0.5) - 0.2140414).abs() < 1e-6);
    assert_eq!(srgb_to_linear(0.0), 0.0);
    assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-12);
}

#[test]
fn srgb_inverse_is_continuous_at_the_threshold() {
    // The linear and power branches must meet at 0.04045 (both give about 0.0031308).
    let t = 0.04045;
    let linear_branch = t / 12.92;
    let power_branch = ((t + 0.055) / 1.055_f64).powf(2.4);
    assert!((linear_branch - power_branch).abs() < 2e-7);
    assert!((srgb_to_linear(t) - linear_branch).abs() < 1e-12);
}

#[test]
fn srgb_round_trip_over_a_grid() {
    for i in 0..=1000 {
        let v = f64::from(i) / 1000.0;
        assert!(
            (linear_to_srgb(srgb_to_linear(v)) - v).abs() < 1e-12,
            "v = {v}"
        );
    }
}

#[test]
fn srgb_inverse_is_not_identity() {
    // Guards the linearisation step: an encoded mid-grey is far from its linear value.
    assert!(srgb_to_linear(0.5) - 0.5 < -0.25);
}

#[test]
fn linearize_applies_the_inverse_to_every_sample() {
    let img = LinearImage::new(2, 1, 3, vec![0.5, 0.0, 1.0, 1.0, 1.0, 1.0]).expect("valid");
    let lin = linearize(&img).expect("rebuilds");
    assert!((lin.rgb(0, 0)[0] - 0.2140414).abs() < 1e-6);
    assert_eq!(lin.rgb(0, 0)[1], 0.0);
    assert!((lin.rgb(1, 0)[2] - 1.0).abs() < 1e-12);
}

#[test]
fn chromaticity_of_srgb_primaries_and_white() {
    let close = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-3 && (a.1 - b.1).abs() < 1e-3;
    assert!(close(
        chromaticity_xy([1.0, 1.0, 1.0]).unwrap(),
        (0.3127, 0.3290)
    ));
    assert!(close(
        chromaticity_xy([1.0, 0.0, 0.0]).unwrap(),
        (0.640, 0.330)
    ));
    assert!(close(
        chromaticity_xy([0.0, 1.0, 0.0]).unwrap(),
        (0.300, 0.600)
    ));
    assert!(close(
        chromaticity_xy([0.0, 0.0, 1.0]).unwrap(),
        (0.150, 0.060)
    ));
    assert_eq!(chromaticity_xy([0.0, 0.0, 0.0]), None);
}

#[test]
fn transition_width_of_a_known_ramp_is_eighty_percent_of_its_length() {
    // 0.1 plateau for rows < 50, straight ramp 0.1 -> 0.9 over rows [50, 150), then 0.9.
    // Levels: 10 % at 0.18 (row 60), 90 % at 0.82 (row 140). Width = 80.
    let profile: Vec<f64> = (0..200)
        .map(|y| {
            let y = y as f64;
            if y < 50.0 {
                0.1
            } else if y < 150.0 {
                0.1 + 0.8 * (y - 50.0) / 100.0
            } else {
                0.9
            }
        })
        .collect();
    let w = transition_width_samples(&profile).expect("has a transition");
    assert!((w - 80.0).abs() < 1e-6, "width = {w}");
}

#[test]
fn transition_width_does_not_depend_on_direction() {
    let rising: Vec<f64> = (0..200).map(|y| 0.1 + 0.8 * (y as f64) / 199.0).collect();
    let falling: Vec<f64> = rising.iter().rev().copied().collect();
    let a = transition_width_samples(&rising).unwrap();
    let b = transition_width_samples(&falling).unwrap();
    assert!((a - b).abs() < 1e-9);
    // Full-range linear ramp over 199 samples: width = 0.8 * 199.
    assert!((a - 0.8 * 199.0).abs() < 1e-6);
}

#[test]
fn flat_profile_has_no_transition() {
    assert_eq!(transition_width_samples(&[0.3; 20]), None);
}

#[test]
fn log2_slope_recovers_an_exponential_decay_exactly() {
    // profile = exp(k y) has log2 slope k / ln 2 per sample.
    let k = 0.01;
    let p: Vec<f64> = (0..300).map(|y| (k * y as f64).exp()).collect();
    let s = log2_slope_per_sample(&p).unwrap();
    assert!((s - k / std::f64::consts::LN_2).abs() < 1e-9, "slope = {s}");
    // Two stops per 10 samples, downwards.
    let q: Vec<f64> = (0..100).map(|y| 2f64.powf(-0.2 * y as f64)).collect();
    assert!((log2_slope_per_sample(&q).unwrap() + 0.2).abs() < 1e-9);
}

#[test]
fn border_ring_ratio_is_exact_for_a_two_level_frame() {
    // Centre box [10, 20) x [10, 20) at 1.0; everything else at 0.5 (outside the centre box,
    // so the border ring is entirely 0.5). Expected ratio 0.5.
    let img = grey(30, 30, |x, y| {
        if (10..20).contains(&x) && (10..20).contains(&y) {
            1.0
        } else {
            0.5
        }
    });
    let m = measure(&img).unwrap();
    assert!((m.border_to_centre - 0.5).abs() < 1e-12);
    assert!((m.centre_luminance - 1.0).abs() < 1e-12);
}

#[test]
fn flat_grey_image_gives_unit_falloff_white_chromaticity_and_no_gradient() {
    let img = grey(40, 40, |_, _| 0.5);
    let m = measure(&img).unwrap();
    assert!((m.border_to_centre - 1.0).abs() < 1e-12);
    assert!((m.top_xy.0 - 0.3127).abs() < 1e-3 && (m.top_xy.1 - 0.3290).abs() < 1e-3);
    assert!(m.vertical_slope_stops_per_row.abs() < 1e-12);
    assert_eq!(m.transition_width_rows, None);
}

#[test]
fn measure_rejects_tiny_images() {
    let img = grey(5, 5, |_, _| 0.5);
    assert!(measure(&img).is_err());
}

/// Measures every PFM in `target/reference_photos/pfm` (real) and `pfm_echo` (echo renders)
/// and writes one TSV line per image to `target/reference_photos/measure.tsv`. Run with:
/// `cargo test -p echo-validate --test photo_compare -- --ignored measure_reference_set`.
/// The input PFMs hold transfer-encoded values; they are linearised here.
#[test]
#[ignore = "reads the local reference photos; run once by hand"]
fn measure_reference_set() {
    use echo_validate::photo::{analyze, read_pfm};
    let root = std::env::var_os("ECHO_REFERENCE_DIR").map_or_else(
        || std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference_photos"),
        std::path::PathBuf::from,
    );
    let mut lines = vec![
        "set\tname\tcentre_Y\tborder_to_centre\ttop_x\ttop_y\tbottom_x\tbottom_y\tslope_stops_per_row\ttransition_rows\tlocal_contrast\tlum_below\thist16".to_string(),
    ];
    for set in ["pfm", "pfm_echo"] {
        let dir = root.join(set);
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut paths: Vec<_> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "pfm"))
            .collect();
        paths.sort();
        for path in paths {
            let bytes = std::fs::read(&path).expect("read pfm");
            let encoded = read_pfm(&bytes).expect("valid pfm");
            let img = linearize(&encoded).expect("rebuild");
            let m = measure(&img).expect("protocol");
            let a = analyze(&img, &[]).expect("analyze");
            let hist: Vec<String> = a.luminance_hist.iter().map(u64::to_string).collect();
            lines.push(format!(
                "{set}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{}\t{:.6}\t{}\t{}",
                path.file_stem().unwrap().to_string_lossy(),
                m.centre_luminance,
                m.border_to_centre,
                m.top_xy.0,
                m.top_xy.1,
                m.bottom_xy.0,
                m.bottom_xy.1,
                m.vertical_slope_stops_per_row,
                m.transition_width_rows
                    .map_or("-".to_string(), |v| format!("{v:.2}")),
                a.local_contrast,
                a.luminance_below,
                hist.join(",")
            ));
        }
    }
    std::fs::write(root.join("measure.tsv"), lines.join("\n") + "\n").expect("write tsv");
}
