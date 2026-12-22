//! Tests for the spectral OpenEXR output (T-0053).
//!
//! Reference values are independent of the implementation:
//! - channel names are checked against the examples in Fichet, Pacanowski and
//!   Wilkie, "An OpenEXR Layout for Spectral Images", JCGT 10(3), 2021
//!   (§4.1.2 and Table 1 on p.7, Appendix A.2 on p.15);
//! - header attributes are read back through the `exr` crate's own reader, not
//!   through this crate's reader (Table 2 and Table 3 on p.8);
//! - FNV-1a 64 is checked against the published test vectors of its reference
//!   description (Fowler, Noll, Vo);
//! - the XYZ integral is computed directly from the analytic spectrum on a 0.1 nm
//!   grid, and the allowed error is the bin-width bound derived in its test.
//!
//! Terms: PH-28-004

use std::io::Cursor;

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Length, SpectralRadiance};
use echo_observer::output::exr::{
    ExrError, SpectralBin, SpectralImage, SpectralMetadata, channel_name, fnv1a64,
    read_spectral_exr, read_spectral_exr_bytes, write_spectral_exr, write_spectral_exr_bytes,
};
use exr::prelude::{ReadChannels, ReadLayers};

/// Wavelength in nm as a typed length.
fn nm(value: f64) -> Length {
    Length::new(value * 1e-9)
}

fn metadata() -> SpectralMetadata {
    SpectralMetadata {
        scene_name: "test-scene".to_string(),
        seed: 0x0123_4567_89ab_cdef,
        parameter_hash: "0123456789abcdef".to_string(),
    }
}

/// Uniform bins of width `width_nm` covering `[start_nm, end_nm)`.
fn uniform_bins(start_nm: f64, end_nm: f64, width_nm: f64) -> Vec<SpectralBin> {
    let count = ((end_nm - start_nm) / width_nm).round() as usize;
    (0..count)
        .map(|i| SpectralBin {
            center: nm(start_nm + width_nm * (i as f64 + 0.5)),
            width: nm(width_nm),
        })
        .collect()
}

/// Deterministic pseudo-random f32 values with edge cases (LCG, test-only).
fn test_values(count: usize) -> Vec<f32> {
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    (0..count)
        .map(|i| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (state >> 40) as f32 / (1u64 << 24) as f32;
            match i % 8 {
                0 => 0.0,
                1 => f32::MIN_POSITIVE,
                2 => 1.0e-40, // subnormal
                3 => f32::MAX,
                _ => u * 1.0e3,
            }
        })
        .collect()
}

fn image_from(
    width: usize,
    height: usize,
    bins: Vec<SpectralBin>,
    values: Vec<f32>,
) -> Result<SpectralImage, ExrError> {
    let typed = values.into_iter().map(SpectralRadiance::new).collect();
    SpectralImage::new(width, height, bins, typed, metadata())
}

/// Reads the header through the `exr` crate and returns its custom attributes as text.
fn exr_crate_text_attributes(bytes: &[u8]) -> Vec<(String, String)> {
    let image = exr::image::read::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_buffered(Cursor::new(bytes))
        .expect("the exr crate reads the file");
    let layer = &image.layer_data;
    layer
        .attributes
        .other
        .iter()
        .filter_map(|(name, value)| match value {
            exr::meta::attribute::AttributeValue::Text(text) => {
                Some((name.to_string(), text.to_string()))
            }
            _ => None,
        })
        .collect()
}

fn exr_crate_channel_names(bytes: &[u8]) -> Vec<String> {
    let image = exr::image::read::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_buffered(Cursor::new(bytes))
        .expect("the exr crate reads the file");
    image
        .layer_data
        .channel_data
        .list
        .iter()
        .map(|c| c.name.to_string())
        .collect()
}

#[test]
fn round_trip_is_bit_exact() {
    let bins = uniform_bins(400.0, 430.0, 10.0); // 3 bins
    let (w, h) = (3, 2);
    let values = test_values(w * h * bins.len());
    let image = image_from(w, h, bins.clone(), values.clone()).expect("valid image");

    let bytes = write_spectral_exr_bytes(&image).expect("write");
    let back = read_spectral_exr_bytes(&bytes).expect("read");

    assert_eq!(back.width(), w);
    assert_eq!(back.height(), h);
    assert_eq!(back.bins(), bins.as_slice());
    assert_eq!(back.metadata(), &metadata());
    assert_eq!(back.values().len(), values.len());
    for (i, (a, b)) in values.iter().zip(back.values()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.value().to_bits(),
            "bit mismatch at sample {i}"
        );
    }
}

#[test]
fn file_round_trip_is_bit_exact() {
    let bins = uniform_bins(500.0, 510.0, 5.0);
    let values = test_values(4 * bins.len());
    let image = image_from(2, 2, bins, values.clone()).expect("valid image");
    let path = std::env::temp_dir().join(format!(
        "echo-observer-exr-test-{}-file.exr",
        std::process::id()
    ));
    write_spectral_exr(&path, &image).expect("write file");
    let back = read_spectral_exr(&path).expect("read file");
    std::fs::remove_file(&path).ok();
    for (a, b) in values.iter().zip(back.values()) {
        assert_eq!(a.to_bits(), b.value().to_bits());
    }
}

#[test]
fn rejects_non_finite_values_with_index() {
    let bins = uniform_bins(400.0, 420.0, 10.0); // 2 bins, so 2 x 1 pixels give 4 values
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut values = test_values(2 * bins.len());
        values[3] = bad;
        let err = image_from(2, 1, bins.clone(), values).expect_err("must reject");
        assert!(
            matches!(err, ExrError::NonFinite { index: 3 }),
            "expected NonFinite at 3, got {err:?}"
        );
    }
}

#[test]
fn rejects_size_mismatch_empty_and_bad_bins() {
    let bins = uniform_bins(400.0, 420.0, 10.0); // 2 bins
    let values = test_values(4 * bins.len());

    // 2 x 1 pixels x 2 bins needs 4 values, 8 are given.
    let err = image_from(2, 1, bins.clone(), values.clone()).expect_err("too many values");
    assert!(
        matches!(
            err,
            ExrError::SizeMismatch {
                expected: 4,
                actual: 8
            }
        ),
        "got {err:?}"
    );

    let err = image_from(0, 2, bins.clone(), vec![]).expect_err("empty");
    assert!(matches!(err, ExrError::Empty), "got {err:?}");

    // Bins must be strictly ascending: channel names must be unique and ordered.
    let mut reversed = bins.clone();
    reversed.reverse();
    let err = image_from(2, 2, reversed, values.clone()).expect_err("unsorted bins");
    assert!(matches!(err, ExrError::InvalidBin(_)), "got {err:?}");

    // A non-positive wavelength cannot be named.
    let zero = vec![SpectralBin {
        center: nm(0.0),
        width: nm(10.0),
    }];
    let err = image_from(1, 1, zero, vec![1.0]).expect_err("zero wavelength");
    assert!(matches!(err, ExrError::InvalidBin(_)), "got {err:?}");
}

#[test]
fn channel_names_follow_the_paper_convention() {
    // Paper, §4.1.2 and Table 1 (p.7): "S0.560,5nm" is an S0 component at 560.5 nm.
    assert_eq!(channel_name(nm(560.5)).unwrap(), "S0.560,5nm");
    // Integer wavelengths carry no decimal comma (the value is "real" with optional part).
    assert_eq!(channel_name(nm(560.0)).unwrap(), "S0.560nm");
    assert_eq!(channel_name(nm(362.5)).unwrap(), "S0.362,5nm");
    assert_eq!(channel_name(nm(827.5)).unwrap(), "S0.827,5nm");
}

#[test]
fn written_file_has_paper_channel_names_and_header_attributes() {
    let bins = uniform_bins(560.0, 561.0, 0.5); // centers 560.25 and 560.75
    let image = image_from(1, 1, bins, vec![1.0, 2.0]).expect("valid");
    let bytes = write_spectral_exr_bytes(&image).expect("write");

    let mut names = exr_crate_channel_names(&bytes);
    names.sort();
    assert_eq!(
        names,
        vec!["S0.560,25nm".to_string(), "S0.560,75nm".to_string()]
    );

    // Table 2 (p.8): spectralLayoutVersion = "1.0".
    // Table 3 (p.8): emissiveUnits is one of the four listed values; the
    // per-metre density is recorded separately (see SpectralMetadata docs).
    let attrs = exr_crate_text_attributes(&bytes);
    let find = |key: &str| {
        attrs
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| panic!("attribute {key} missing: {attrs:?}"))
    };
    assert_eq!(find("spectralLayoutVersion"), "1.0");
    assert_eq!(find("emissiveUnits"), "W.m^-2");
    assert_eq!(find("sceneName"), "test-scene");
    assert_eq!(find("seed"), "81985529216486895");
    assert_eq!(find("parameterHash"), "0123456789abcdef");
    assert_eq!(find("developStage"), "none");
}

#[test]
fn output_bytes_are_deterministic() {
    let bins = uniform_bins(400.0, 700.0, 25.0);
    let values = test_values(6 * bins.len());
    let image = image_from(3, 2, bins, values).expect("valid");
    let first = write_spectral_exr_bytes(&image).expect("write");
    // Each write builds a fresh attribute map with a random iteration order, so
    // repeated writes exercise the attribute-order normalisation.
    for _ in 0..30 {
        assert_eq!(write_spectral_exr_bytes(&image).expect("write"), first);
    }
}

#[test]
fn fnv1a64_matches_published_vectors() {
    // Fowler, Noll, Vo: FNV-1a 64-bit test values.
    assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
}

/// Analytic test spectrum: two Gaussian lobes, units of W m^-2 m^-1 (scaled).
fn analytic_spectrum(lambda_nm: f64) -> f64 {
    let g = |c: f64, s: f64, a: f64| a * (-(lambda_nm - c).powi(2) / (2.0 * s * s)).exp();
    g(470.0, 35.0, 1.0) + g(610.0, 60.0, 0.3)
}

#[test]
fn integrated_xyz_matches_direct_integral_within_bin_bound() {
    // Bins: 5 nm wide over 360–830 nm, values at bin centres.
    let bin_nm = 5.0;
    let bins = uniform_bins(360.0, 830.0, bin_nm);
    let values: Vec<f32> = bins
        .iter()
        .map(|b| analytic_spectrum(b.center.value() * 1e9) as f32)
        .collect();
    let image = image_from(1, 1, bins.clone(), values.clone()).expect("valid");
    let back = read_spectral_exr_bytes(&write_spectral_exr_bytes(&image).unwrap()).unwrap();

    // XYZ from the stored bins: sum of value * CMF(centre) * width.
    let cmf = cie1931_2deg();
    let mut from_file = [0.0f64; 3];
    for (bin, v) in back.bins().iter().zip(back.values()) {
        let xyz = cmf.eval(bin.center);
        for k in 0..3 {
            from_file[k] += f64::from(v.value()) * xyz[k] * bin.width.value() * 1e9;
        }
    }

    // Direct integral of the analytic spectrum on a 0.1 nm grid, and the integrand
    // f_k(λ) = S(λ) x̄_k(λ) whose second derivative sets the midpoint-rule error.
    let step: f64 = 0.1;
    let mut direct = [0.0f64; 3];
    let n = ((830.0 - 360.0) / step).round() as usize;
    let integrand = |lambda: f64| {
        let s = analytic_spectrum(lambda);
        let xyz = cmf.eval(nm(lambda));
        [s * xyz[0], s * xyz[1], s * xyz[2]]
    };
    for i in 0..n {
        let lambda = 360.0 + step * (i as f64 + 0.5);
        let f = integrand(lambda);
        for k in 0..3 {
            direct[k] += f[k] * step;
        }
    }

    // Each bin stores S(centre), so the file value is the midpoint rule for f_k. The
    // midpoint rule error on one bin is Δ³/24 · f''(ξ), so the total is bounded by
    // N · Δ³/24 · max|f''|. max|f''| is estimated from second differences with
    // h = 0.5 nm (the truncation term is O(h²·f'''') and negligible for these Gaussians).
    let h = 0.5;
    let mut max_second = [0.0f64; 3];
    for i in 0..((830.0 - 360.0 - 2.0 * h) / step) as usize {
        let lambda = 360.0 + h + step * i as f64;
        let (a, b, c) = (
            integrand(lambda - h),
            integrand(lambda),
            integrand(lambda + h),
        );
        for k in 0..3 {
            let second = (a[k] - 2.0 * b[k] + c[k]) / (h * h);
            max_second[k] = max_second[k].max(second.abs());
        }
    }
    let count = bins.len() as f64;
    for k in 0..3 {
        let bound = count * bin_nm.powi(3) / 24.0 * max_second[k];
        let diff = (from_file[k] - direct[k]).abs();
        assert!(
            diff <= bound,
            "component {k}: |file - direct| = {diff:.6e} exceeds bound {bound:.6e}"
        );
        eprintln!(
            "component {k}: file {:.6e}, direct {:.6e}, |diff| {diff:.3e}, bound {bound:.3e} ({:.2} % of direct)",
            from_file[k],
            direct[k],
            100.0 * bound / direct[k]
        );
    }
}
