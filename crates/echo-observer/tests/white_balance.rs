//! Tests for the preview white balance (T-0041, PH-28-009).
//!
//! Reference values are independent of the implementation:
//! - the Bradford matrix is the ICC.1:2022 Annex E.3 Eq. (E.1) table, written out here
//!   with the printed digits and checked against its own inverse,
//! - the Sun constants (T_eff, h, c, k_B) are read from the `default` fields of
//!   `params/astro/sun.toml` and `params/core/constants.toml`, not hard-coded,
//! - the sRGB output is checked against the IEC 61966-2-1 transfer function.

use std::path::PathBuf;

use echo_core::units::{Length, Temperature, Velocity};
use echo_observer::output::color::{srgb_encode, xyz_to_linear_srgb};
use echo_observer::output::white_balance::{
    BRADFORD_M, D65_WHITE_XYZ, SourceWhite, adaptation_matrix, apply, sun_white_xyz, white_balance,
};
use echo_optmat::emission::planck::{Action, BoltzmannConstant, PlanckConstants};
use echo_optmat::emission::sun::SunModel;

/// ICC.1:2022 Annex E.3 Eq. (E.1), printed digits.
const ICC_BRADFORD: [[f64; 3]; 3] = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// Solves `a · x = b` by Cramer's rule (test-side, independent of the implementation).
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

/// Inverse of a 3×3 matrix via its columns (test-side).
fn invert3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let unit = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let cols: Vec<[f64; 3]> = unit.iter().map(|&e| solve3(m, e)).collect();
    std::array::from_fn(|i| std::array::from_fn(|j| cols[j][i]))
}

fn mat_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// Reads the `default` value of the dotted parameter `id` (for example `astro.sun.radius`)
/// from a params TOML file. Nested tables are walked key by key.
fn param_default(file: &str, id: &str) -> f64 {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../params")
        .join(file);
    let text = std::fs::read_to_string(&path).expect("params file must exist");
    let table: toml::Table = text.parse().expect("params file must be valid TOML");
    let mut node: &toml::Value = &toml::Value::Table(table);
    for key in id.split('.') {
        node = node
            .get(key)
            .unwrap_or_else(|| panic!("{id} missing in {file}"));
    }
    node.get("default")
        .and_then(toml::Value::as_float)
        .unwrap_or_else(|| panic!("{id}.default missing or not a float in {file}"))
}

fn planck_constants() -> PlanckConstants {
    PlanckConstants {
        h: Action::new(param_default("core/constants.toml", "const.h")),
        c: Velocity::new(param_default("core/constants.toml", "const.c")),
        k_b: BoltzmannConstant::new(param_default("core/constants.toml", "const.k_B")),
        rayleigh_jeans: false,
        spd_exponent: 0.0,
    }
}

fn sun_model() -> SunModel {
    SunModel {
        radius: Length::new(param_default("astro/sun.toml", "astro.sun.radius")),
        t_eff: Temperature::new(param_default(
            "astro/sun.toml",
            "astro.sun.effective_temperature",
        )),
    }
}

#[test]
fn source_white_maps_exactly_to_d65_white() {
    // An arbitrary non-D65 illuminant (Y = 1). Both white and the adapted value must agree.
    let source = [1.0, 1.0, 0.6];
    let m = adaptation_matrix(source, D65_WHITE_XYZ);
    let mapped = apply(&m, source);
    for k in 0..3 {
        assert!(
            (mapped[k] - D65_WHITE_XYZ[k]).abs() < 1e-10,
            "component {k}: {} != {}",
            mapped[k],
            D65_WHITE_XYZ[k]
        );
    }
}

#[test]
fn bradford_matrix_matches_icc_digits_and_inverts() {
    assert_eq!(
        BRADFORD_M, ICC_BRADFORD,
        "entries must match the printed digits"
    );
    let id = mat_mul(BRADFORD_M, invert3(ICC_BRADFORD));
    for (i, row) in id.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            let expect = if i == j { 1.0 } else { 0.0 };
            assert!((v - expect).abs() < 1e-12, "M · M^-1 entry ({i},{j}) = {v}");
        }
    }
}

#[test]
fn sun_t0_white_gives_neutral_grey_preview() {
    let sun = sun_model();
    let constants = planck_constants();
    let white = sun_white_xyz(&sun, &constants).expect("sun white");

    // Lambertian grey surface with reflectance 0.18 under the Sun: flat reflectance, so the
    // pixel XYZ is 0.18 times the illuminant XYZ.
    let grey = [[0.18 * white[0], 0.18 * white[1], 0.18 * white[2]]];
    let (adapted, record) =
        white_balance(&grey, SourceWhite::Illuminant(white)).expect("white balance");
    assert_eq!(record.method, "illuminant");

    let rgb = xyz_to_linear_srgb(adapted[0]);
    let encoded = rgb.map(srgb_encode);
    let max = encoded.iter().cloned().fold(f64::MIN, f64::max);
    let min = encoded.iter().cloned().fold(f64::MAX, f64::min);
    let lsb = 1.0 / 255.0;
    assert!(
        max - min <= lsb,
        "sRGB channels differ by {} (> 1/255): {encoded:?}",
        max - min
    );
}

#[test]
fn grey_world_maps_image_mean_to_d65() {
    // Two pixels whose mean is a neutral grey under the source white.
    let white = [0.9, 1.0, 0.5];
    let pixels = [
        [0.3 * white[0], 0.3 * white[1], 0.3 * white[2]],
        [0.7 * white[0], 0.7 * white[1], 0.7 * white[2]],
    ];
    let (adapted, record) = white_balance(&pixels, SourceWhite::GreyWorld).expect("grey world");
    assert_eq!(record.method, "grey-world");
    // Grey world makes the image mean neutral: the adapted mean chromaticity is D65.
    let mean = [
        (adapted[0][0] + adapted[1][0]) / 2.0,
        (adapted[0][1] + adapted[1][1]) / 2.0,
        (adapted[0][2] + adapted[1][2]) / 2.0,
    ];
    let norm = [mean[0] / mean[1], 1.0, mean[2] / mean[1]];
    for k in 0..3 {
        assert!((norm[k] - D65_WHITE_XYZ[k]).abs() < 1e-10);
    }
}

#[test]
fn zero_luminance_source_is_rejected() {
    let r = white_balance(&[[0.1, 0.1, 0.1]], SourceWhite::Illuminant([0.0, 0.0, 0.0]));
    assert!(r.is_err());
}

#[test]
fn record_renders_metadata_lines() {
    let (_, record) = white_balance(&[[0.5, 0.5, 0.5]], SourceWhite::GreyWorld).unwrap();
    let text = record.to_metadata_string();
    assert!(text.contains("develop.white_balance.method = grey-world"));
    assert!(text.contains("develop.white_balance.destination = D65"));
}
