//! Tests for the preview output stage (T-0029).
//!
//! Reference values are independent of the implementation: the sRGB matrix is
//! re-derived from the IEC 61966-2-1 primaries, the transfer function is
//! checked against a hand-computed value, and file round trips compare bits.

use std::io::Cursor;
use std::path::PathBuf;

use echo_observer::output::color::{
    XYZ_TO_LINEAR_SRGB, srgb_decode, srgb_encode, xyz_to_linear_srgb,
};
use echo_observer::output::{
    Develop, LinearSrgbImage, OutputError, PfmImage, PpmImage, read_pfm, read_ppm, write_pfm,
    write_ppm,
};

/// D65 tristimulus (CIE 1931 2°), as in the acceptance criteria.
const D65_XYZ: [f64; 3] = [0.95047, 1.0, 1.08883];

/// Unique temp path under `std::env::temp_dir()`. Removed by the caller.
fn temp_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "echo-observer-output-test-{}-{}",
        std::process::id(),
        tag
    ))
}

/// Solves the 3×3 linear system `a · x = b` by Cramer's rule.
fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(a);
    std::array::from_fn(|col| {
        let mut m = a;
        for row in 0..3 {
            m[row][col] = b[row];
        }
        det(m) / d
    })
}

/// Inverts a 3×3 matrix via its columns.
fn invert3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let unit = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let cols: Vec<[f64; 3]> = unit.iter().map(|&e| solve3(m, e)).collect();
    // cols[j] is the j-th column of the inverse.
    std::array::from_fn(|i| std::array::from_fn(|j| cols[j][i]))
}

/// XYZ of a chromaticity `(x, y)` with `Y = 1`.
fn xyz_from_xy(x: f64, y: f64) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

#[test]
fn d65_white_maps_to_unit_linear_srgb() {
    let rgb = xyz_to_linear_srgb(D65_XYZ);
    for c in rgb {
        assert!((c - 1.0).abs() < 1e-4, "channel {c} not within 1e-4 of 1");
    }
}

#[test]
fn srgb_matrix_matches_rederivation_from_primaries() {
    // IEC 61966-2-1:1999 primaries (x, y): R, G, B.
    let primaries = [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)];
    // RGB→XYZ columns are the primaries' XYZ scaled by S, where P · S = white.
    let p = {
        let c: Vec<[f64; 3]> = primaries.iter().map(|&(x, y)| xyz_from_xy(x, y)).collect();
        [
            [c[0][0], c[1][0], c[2][0]],
            [c[0][1], c[1][1], c[2][1]],
            [c[0][2], c[1][2], c[2][2]],
        ]
    };
    let s = solve3(p, D65_XYZ);
    let rgb_to_xyz = std::array::from_fn(|i| std::array::from_fn(|j| p[i][j] * s[j]));
    let xyz_to_rgb = invert3(rgb_to_xyz);
    for i in 0..3 {
        for j in 0..3 {
            let diff = (xyz_to_rgb[i][j] - XYZ_TO_LINEAR_SRGB[i][j]).abs();
            assert!(diff < 1e-6, "entry ({i},{j}) differs by {diff}");
        }
    }
}

#[test]
fn srgb_transfer_known_point_and_endpoints() {
    // 0.5^(1/2.4) · 1.055 − 0.055 = 0.7353569830524495 (IEC 61966-2-1 Eq. 1).
    assert!((srgb_encode(0.5) - 0.735_356_9).abs() < 1e-6);
    assert_eq!(srgb_encode(0.0), 0.0);
    assert!((srgb_encode(1.0) - 1.0).abs() < 1e-12);
    assert!((srgb_decode(0.735_356_9) - 0.5).abs() < 1e-6);
}

#[test]
fn srgb_transfer_is_continuous_at_breakpoints() {
    // Encoding breakpoint 0.0031308: linear branch 12.92·x equals power branch.
    let b: f64 = 0.0031308;
    let linear_branch = 12.92 * b;
    let power_branch = 1.055 * b.powf(1.0 / 2.4) - 0.055;
    assert!((linear_branch - power_branch).abs() < 1e-6);
    let eps = 1e-12;
    assert!((srgb_encode(b - eps) - srgb_encode(b + eps)).abs() < 1e-6);
    // Decoding breakpoint 0.04045: encoded value e = 0.04045 gives x = e / 12.92.
    let e = 0.04045;
    let lin = e / 12.92;
    assert!((srgb_decode(e - eps) - srgb_decode(e + eps)).abs() < 1e-6);
    assert!((srgb_decode(e) - lin).abs() < 1e-6);
    // Round trip across the range.
    for i in 0..=1000 {
        let x = i as f64 / 1000.0;
        assert!((srgb_decode(srgb_encode(x)) - x).abs() < 1e-12);
    }
}

fn test_image() -> LinearSrgbImage {
    // 3 × 2 image of XYZ values. The first pixel is D65 white.
    let xyz = vec![
        D65_XYZ,
        [0.2, 0.1, 0.05],
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.01, 0.02, 0.03],
        [0.9, 0.8, 0.7],
    ];
    LinearSrgbImage::from_xyz(3, 2, &xyz).expect("valid dimensions")
}

#[test]
fn ppm_d65_white_is_255() {
    let img = LinearSrgbImage::from_xyz(1, 1, &[D65_XYZ]).unwrap();
    let mut out = Vec::new();
    write_ppm(&img, Develop::default(), &mut out).unwrap();
    assert!(out.starts_with(b"P6\n1 1\n255\n"));
    assert_eq!(&out[out.len() - 3..], &[255, 255, 255]);
}

#[test]
fn ppm_round_trip_is_bit_identical() {
    let img = test_image();
    let develop = Develop { exposure: 0.8 };
    let mut written = Vec::new();
    write_ppm(&img, develop, &mut written).unwrap();

    let path = temp_path("roundtrip.ppm");
    std::fs::write(&path, &written).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let back: PpmImage = read_ppm(&mut Cursor::new(&bytes)).unwrap();
    std::fs::remove_file(&path).unwrap();

    assert_eq!((back.width, back.height), (3, 2));
    // Writing the read-back pixels again reproduces the file byte for byte.
    let mut rewritten = format!("P6\n{} {}\n255\n", back.width, back.height).into_bytes();
    rewritten.extend(back.rgb.iter().flatten());
    assert_eq!(rewritten, written);
}

#[test]
fn ppm_clips_out_of_range_values() {
    // Linear sRGB above 1 clips to 255; negative values clip to 0.
    let img = LinearSrgbImage::from_linear_srgb(1, 1, vec![[2.0, -0.5, 0.0]]).unwrap();
    let mut out = Vec::new();
    write_ppm(&img, Develop::default(), &mut out).unwrap();
    assert_eq!(&out[out.len() - 3..], &[255, 0, 0]);
}

#[test]
fn ppm_encodes_known_mid_grey() {
    // Linear 0.5 encodes to 0.7353569… · 255 = 187.5… → rounds to 188.
    let img = LinearSrgbImage::from_linear_srgb(1, 1, vec![[0.5, 0.5, 0.5]]).unwrap();
    let mut out = Vec::new();
    write_ppm(&img, Develop::default(), &mut out).unwrap();
    assert_eq!(&out[out.len() - 3..], &[188, 188, 188]);
}

#[test]
fn pfm_round_trip_is_bit_identical_and_flipped() {
    let img = test_image();
    let develop = Develop { exposure: 1.5 };
    let mut written = Vec::new();
    write_pfm(&img, develop, &mut written).unwrap();

    let path = temp_path("roundtrip.pfm");
    std::fs::write(&path, &written).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let back: PfmImage = read_pfm(&mut Cursor::new(&bytes)).unwrap();
    std::fs::remove_file(&path).unwrap();

    assert_eq!((back.width, back.height), (3, 2));
    assert_eq!(back.scale, -1.0);
    for (got, px) in back.pixels.iter().zip(img.pixels()) {
        for k in 0..3 {
            let expected = (px[k] * develop.exposure) as f32;
            assert_eq!(got[k].to_bits(), expected.to_bits());
        }
    }
    // The first scanline in the file is the bottom row: the header is
    // "PF\n3 2\n-1.0\n" (12 bytes), then the first pixel's red value is the
    // bottom-left pixel (row 1, column 0).
    let header_len = b"PF\n3 2\n-1.0\n".len();
    let first_red = f32::from_le_bytes(written[header_len..header_len + 4].try_into().unwrap());
    let bottom_left = (img.pixels()[3][0] * develop.exposure) as f32;
    assert_eq!(first_red.to_bits(), bottom_left.to_bits());
}

#[test]
fn pfm_reads_big_endian() {
    // Positive scale means big-endian. A 1 × 1 image with RGB = (1.0, 0.5, 0.25).
    let mut bytes = b"PF\n1 1\n1.0\n".to_vec();
    for v in [1.0f32, 0.5, 0.25] {
        bytes.extend_from_slice(&v.to_be_bytes());
    }
    let img = read_pfm(&mut Cursor::new(&bytes)).unwrap();
    assert_eq!(img.pixels, vec![[1.0, 0.5, 0.25]]);
}

#[test]
fn pfm_does_not_apply_transfer_or_clip() {
    let img = LinearSrgbImage::from_linear_srgb(1, 1, vec![[2.0, 0.5, -1.0]]).unwrap();
    let mut written = Vec::new();
    write_pfm(&img, Develop::default(), &mut written).unwrap();
    let back = read_pfm(&mut Cursor::new(&written)).unwrap();
    assert_eq!(back.pixels, vec![[2.0, 0.5, -1.0]]);
}

#[test]
fn size_mismatch_is_an_error() {
    let err = LinearSrgbImage::from_xyz(2, 2, &[D65_XYZ; 3]).unwrap_err();
    assert!(matches!(
        err,
        OutputError::SizeMismatch {
            expected: 4,
            actual: 3
        }
    ));
    let err = LinearSrgbImage::from_xyz(0, 2, &[]).unwrap_err();
    assert!(matches!(err, OutputError::Empty));
}

#[test]
fn ppm_rejects_wrong_magic() {
    let bytes = b"P5\n1 1\n255\n\x00";
    assert!(matches!(
        read_ppm(&mut Cursor::new(&bytes[..])),
        Err(OutputError::Format(_))
    ));
}
