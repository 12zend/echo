//! Tests for the spectral OpenEXR output (T-0053).
//!
//! Reference values are independent of the implementation:
//! - channel names: Fichet, Pacanowski and Wilkie, "An OpenEXR Layout for Spectral
//!   Images", JCGT 10(3), 2021, §4.1.2 and Table 1 (p.7), Appendix A.2 (p.15);
//! - header attributes: Table 2 and Table 3 (p.8), read through the `exr` crate's own
//!   reader rather than this crate's reader;
//! - units: §3.1 (p.3), "Le(λ) is expressed in W · m−2 · sr−1 · nm−1";
//! - file values: the expected bits are computed here as `((v as f64) * 1e-9) as f32`,
//!   and read back through the `exr` crate;
//! - FNV-1a 64: the published test vectors (Fowler, Noll, Vo);
//! - XYZ: a 0.1 nm midpoint sum of the analytic spectrum, compared with a Richardson
//!   estimate of the 5 nm midpoint-rule error obtained from the 5 nm and 10 nm sums.
//!
//! Terms: PH-28-004

use std::io::Cursor;

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Length, SpectralRadiance};
use echo_observer::output::exr::{
    ExrError, SpectralBin, SpectralImage, SpectralMetadata, channel_name, fnv1a64,
    read_spectral_exr, read_spectral_exr_bytes, write_spectral_exr, write_spectral_exr_bytes,
};
use exr::image::{AnyChannel, AnyChannels, Encoding, FlatSamples, Image, Layer};
use exr::meta::attribute::{AttributeValue, Text};
use exr::meta::header::LayerAttributes;
use exr::prelude::{ReadChannels, ReadLayers, WritableImage};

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

/// SI values (`W m^-2 m^-1`) spread log-uniformly over 1e-25 .. 1e25, with 0 and
/// f32::MAX as edge cases. Test-only LCG. All non-zero values are in the range where
/// the relative round-trip bound holds.
fn test_values(count: usize) -> Vec<f32> {
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    (0..count)
        .map(|i| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            match i % 16 {
                0 => 0.0,
                1 => 1.0e38,
                _ => 10f64.powf(-25.0 + 50.0 * u) as f32,
            }
        })
        .collect()
}

fn image_from(
    width: usize,
    height: usize,
    bins: Vec<SpectralBin>,
    si_values: Vec<f32>,
) -> Result<SpectralImage, ExrError> {
    let typed = si_values.into_iter().map(SpectralRadiance::new).collect();
    SpectralImage::new(width, height, bins, typed, metadata())
}

/// Reads the header through the `exr` crate and returns its text attributes.
fn exr_crate_text_attributes(bytes: &[u8]) -> Vec<(String, String)> {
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
        .attributes
        .other
        .iter()
        .filter_map(|(name, value)| match value {
            AttributeValue::Text(text) => Some((name.to_string(), text.to_string())),
            _ => None,
        })
        .collect()
}

/// Channel name and raw 32-bit file values, read through the `exr` crate.
fn exr_crate_channels(bytes: &[u8]) -> Vec<(String, Vec<f32>)> {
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
        .map(|c| {
            let FlatSamples::F32(data) = c.sample_data.clone() else {
                panic!("channel {} is not f32", c.name);
            };
            (c.name.to_string(), data)
        })
        .collect()
}

/// Writes a file with the exr crate directly, with a raw file value (`W m^-2 nm^-1`),
/// so that values outside the SI f32 range can be tested on the reading side.
fn file_with_raw_value(raw: f32) -> Vec<u8> {
    let mut attributes = LayerAttributes::default();
    let pairs = [
        ("spectralLayoutVersion", "1.0"),
        ("emissiveUnits", "W.m^-2"),
        ("echoValueUnit", "W.m^-2.nm^-1"),
        ("developStage", "none"),
        ("spectralBinWidthsNm", "5"),
        ("sceneName", "overflow"),
        ("seed", "1"),
        ("parameterHash", "0000000000000000"),
    ];
    for (name, value) in pairs {
        attributes.other.insert(
            Text::new_or_none(name).unwrap(),
            AttributeValue::Text(Text::new_or_none(value).unwrap()),
        );
    }
    let channel = AnyChannel::new("S0.560nm", FlatSamples::F32(vec![raw]));
    let layer = Layer::new(
        (1, 1),
        attributes,
        Encoding::UNCOMPRESSED,
        AnyChannels::sort(vec![channel].into_iter().collect()),
    );
    let mut buffer = Cursor::new(Vec::new());
    Image::from_layer(layer)
        .write()
        .to_buffered(&mut buffer)
        .expect("exr crate writes the file");
    buffer.into_inner()
}

#[test]
fn file_values_are_the_nm_conversion_bit_for_bit() {
    // Expected file bits: v × 1e-9 in f64, rounded to f32 (spec of T-0053 unit handling).
    let bins = uniform_bins(400.0, 430.0, 10.0); // 3 bins
    let (w, h) = (3, 2);
    let si = test_values(w * h * bins.len());
    let image = image_from(w, h, bins.clone(), si.clone()).expect("valid image");
    let bytes = write_spectral_exr_bytes(&image).expect("write");

    let channels = exr_crate_channels(&bytes);
    assert_eq!(channels.len(), bins.len());
    let pixels = w * h;
    for (b, bin) in bins.iter().enumerate() {
        let expected_name = channel_name(bin.center).unwrap();
        let (name, data) = channels
            .iter()
            .find(|(n, _)| *n == expected_name)
            .unwrap_or_else(|| panic!("channel {expected_name} missing"));
        assert_eq!(name, &expected_name);
        for p in 0..pixels {
            let v = si[b * pixels + p];
            let expected = ((f64::from(v)) * 1e-9) as f32;
            assert_eq!(
                data[p].to_bits(),
                expected.to_bits(),
                "file value mismatch at bin {b}, pixel {p}: SI {v:e}"
            );
        }
    }
}

#[test]
fn typed_round_trip_is_within_relative_2_4e_minus_7() {
    let bins = uniform_bins(400.0, 430.0, 10.0);
    let (w, h) = (3, 2);
    let si = test_values(w * h * bins.len());
    let image = image_from(w, h, bins.clone(), si.clone()).expect("valid image");

    let back =
        read_spectral_exr_bytes(&write_spectral_exr_bytes(&image).expect("write")).expect("read");
    assert_eq!(back.width(), w);
    assert_eq!(back.height(), h);
    assert_eq!(back.bins(), bins.as_slice());
    assert_eq!(back.metadata(), &metadata());
    for (i, (&a, b)) in si.iter().zip(back.values()).enumerate() {
        let b = b.value();
        if a == 0.0 {
            assert_eq!(b, 0.0, "zero must stay zero at {i}");
            continue;
        }
        let rel = ((f64::from(b) - f64::from(a)) / f64::from(a)).abs();
        assert!(
            rel <= 2.4e-7,
            "relative error {rel:e} at sample {i} (SI {a:e})"
        );
    }
}

#[test]
fn values_below_the_file_subnormal_range_flush_to_zero() {
    // 1e-40 W m^-2 m^-1 × 1e-9 = 1e-49 is below the f32 subnormal range (1.4e-45).
    assert_eq!(echo_observer::output::exr::to_file_value(1e-40), 0.0);
    let bins = uniform_bins(500.0, 505.0, 5.0);
    let image = image_from(1, 1, bins, vec![1e-40]).expect("valid");
    let back = read_spectral_exr_bytes(&write_spectral_exr_bytes(&image).unwrap()).unwrap();
    assert_eq!(back.values()[0].value(), 0.0);
}

#[test]
fn file_value_beyond_f32_si_range_is_an_overflow_error() {
    // Raw 1e30 W m^-2 nm^-1 would be 1e39 W m^-2 m^-1, which does not fit in f32.
    let bytes = file_with_raw_value(1.0e30);
    let err = read_spectral_exr_bytes(&bytes).expect_err("must overflow");
    assert!(
        matches!(err, ExrError::Overflow { index: 0 }),
        "got {err:?}"
    );

    // A value that fits still reads, and gives the SI value by the f64 product.
    let ok = read_spectral_exr_bytes(&file_with_raw_value(2.0)).expect("fits");
    assert_eq!(ok.values()[0].value(), (2.0f64 * 1e9) as f32);
}

#[test]
fn rejects_non_finite_values_with_index() {
    let bins = uniform_bins(400.0, 420.0, 10.0); // 2 bins, so 2 x 1 pixels give 4 values
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut si = test_values(2 * bins.len());
        si[3] = bad;
        let err = image_from(2, 1, bins.clone(), si).expect_err("must reject");
        assert!(
            matches!(err, ExrError::NonFinite { index: 3 }),
            "expected NonFinite at 3, got {err:?}"
        );
    }
}

#[test]
fn file_round_trip_is_bit_exact_in_file_values() {
    let bins = uniform_bins(500.0, 510.0, 5.0);
    let si = test_values(4 * bins.len());
    let image = image_from(2, 2, bins, si.clone()).expect("valid image");
    let path = std::env::temp_dir().join(format!(
        "echo-observer-exr-test-{}-file.exr",
        std::process::id()
    ));
    write_spectral_exr(&path, &image).expect("write file");
    let from_file = read_spectral_exr(&path).expect("read file");
    std::fs::remove_file(&path).ok();
    let from_bytes = read_spectral_exr_bytes(&write_spectral_exr_bytes(&image).unwrap()).unwrap();
    assert_eq!(from_file, from_bytes);
}

#[test]
fn rejects_size_mismatch_empty_and_bad_bins() {
    let bins = uniform_bins(400.0, 420.0, 10.0); // 2 bins
    let si = test_values(4 * bins.len());

    // 2 x 1 pixels x 2 bins needs 4 values, 8 are given.
    let err = image_from(2, 1, bins.clone(), si.clone()).expect_err("too many values");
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
    let err = image_from(2, 2, reversed, si.clone()).expect_err("unsorted bins");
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
    // Paper §4.1.2 and Table 1 (p.7): "S0.560,5nm" is an S0 component at 560.5 nm.
    assert_eq!(channel_name(nm(560.5)).unwrap(), "S0.560,5nm");
    assert_eq!(channel_name(nm(560.0)).unwrap(), "S0.560nm");
    assert_eq!(channel_name(nm(362.5)).unwrap(), "S0.362,5nm");
    assert_eq!(channel_name(nm(827.5)).unwrap(), "S0.827,5nm");
}

#[test]
fn written_file_has_paper_channel_names_and_header_attributes() {
    let bins = uniform_bins(560.0, 561.0, 0.5); // centres 560.25 and 560.75
    let image = image_from(1, 1, bins, vec![1.0, 2.0]).expect("valid");
    let bytes = write_spectral_exr_bytes(&image).expect("write");

    let mut names: Vec<String> = exr_crate_channels(&bytes)
        .into_iter()
        .map(|c| c.0)
        .collect();
    names.sort();
    assert_eq!(
        names,
        vec!["S0.560,25nm".to_string(), "S0.560,75nm".to_string()]
    );

    // Table 2 (p.8): spectralLayoutVersion = "1.0".
    // Table 3 (p.8): emissiveUnits = "W.m^-2" (the spectral part is omitted there).
    // §3.1 (p.3): the spectral unit is nm^-1, recorded in echoValueUnit.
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
    assert_eq!(find("echoValueUnit"), "W.m^-2.nm^-1");
    assert_eq!(find("sceneName"), "test-scene");
    assert_eq!(find("seed"), "81985529216486895");
    assert_eq!(find("parameterHash"), "0123456789abcdef");
    assert_eq!(find("developStage"), "none");
}

#[test]
fn output_bytes_are_deterministic() {
    let bins = uniform_bins(400.0, 700.0, 25.0);
    let si = test_values(6 * bins.len());
    let image = image_from(3, 2, bins, si).expect("valid");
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

/// Analytic test spectrum in W m^-2 nm^-1: two Gaussian lobes.
fn analytic_spectrum(lambda_nm: f64) -> f64 {
    let g = |c: f64, s: f64, a: f64| a * (-(lambda_nm - c).powi(2) / (2.0 * s * s)).exp();
    g(470.0, 35.0, 1.0) + g(610.0, 60.0, 0.3)
}

/// Midpoint sum of `S(λ) x̄_k(λ)` over `[360, 830]` nm with bin width `width_nm`.
/// The values are the analytic spectrum at the bin centres, in f64.
fn midpoint_sum(width_nm: f64) -> [f64; 3] {
    let cmf = cie1931_2deg();
    let n = ((830.0 - 360.0) / width_nm).round() as usize;
    let mut sum = [0.0f64; 3];
    for i in 0..n {
        let c = 360.0 + width_nm * (i as f64 + 0.5);
        let xyz = cmf.eval(nm(c));
        for k in 0..3 {
            sum[k] += analytic_spectrum(c) * xyz[k] * width_nm;
        }
    }
    sum
}

#[test]
fn writer_rejects_values_the_reader_cannot_return() {
    // f32::MAX × 1e-9, rounded to f32 and scaled back, rounds up to infinity.
    let bins = uniform_bins(500.0, 505.0, 5.0);
    let image = image_from(1, 1, bins, vec![f32::MAX]).expect("valid");
    let err = write_spectral_exr_bytes(&image).expect_err("must not write an unreadable file");
    assert!(
        matches!(err, ExrError::Overflow { index: 0 }),
        "got {err:?}"
    );
}

#[test]
fn xyz_from_file_matches_direct_integral_within_richardson_estimate() {
    let cmf = cie1931_2deg();

    // Direct reference: 0.01 nm midpoint sum of the analytic spectrum (no file).
    let direct = {
        let step: f64 = 0.01;
        let n = ((830.0 - 360.0) / step).round() as usize;
        let mut sum = [0.0f64; 3];
        for i in 0..n {
            let lambda = 360.0 + step * (i as f64 + 0.5);
            let xyz = cmf.eval(nm(lambda));
            for k in 0..3 {
                sum[k] += analytic_spectrum(lambda) * xyz[k] * step;
            }
        }
        sum
    };

    // The file's 5 nm sum: the stored SI values, converted back to W m^-2 nm^-1.
    let bins = uniform_bins(360.0, 830.0, 5.0);
    let si: Vec<f32> = bins
        .iter()
        .map(|b| (analytic_spectrum(b.center.value() * 1e9) * 1e9) as f32)
        .collect();
    let image = image_from(1, 1, bins.clone(), si.clone()).expect("valid");
    let back = read_spectral_exr_bytes(&write_spectral_exr_bytes(&image).unwrap()).unwrap();
    let mut m5_file = [0.0f64; 3];
    for (bin, v) in back.bins().iter().zip(back.values()) {
        let per_nm = f64::from(v.value()) * 1e-9;
        let xyz = cmf.eval(bin.center);
        for k in 0..3 {
            m5_file[k] += per_nm * xyz[k] * bin.width.value() * 1e9;
        }
    }

    // Analytic midpoint sums at 5, 2.5 and 1.25 nm (no file), and the f32 rounding bound.
    //
    // The CMF table is 1 nm with linear interpolation, so the integrand has kinks at
    // integer nm. A 10 nm grid puts its centres on those kinks and is outside the h²
    // regime, so it is not used. The 5 nm and 2.5 nm centres are not on the kinks.
    // Richardson: M(h) = I + C h² + O(h⁴), so the error of M(5) is (4/3)(M(5) − M(2.5)).
    let m5 = midpoint_sum(5.0);
    let m2_5 = midpoint_sum(2.5);
    let m1_25 = midpoint_sum(1.25);

    // Rounding bound for the file pipeline: two f32 roundings per value (2^-24 each),
    // weighted by x̄ and the bin width.
    let mut f32_bound = [0.0f64; 3];
    for bin in &bins {
        let c = bin.center.value() * 1e9;
        let xyz = cmf.eval(bin.center);
        let s = analytic_spectrum(c);
        for k in 0..3 {
            f32_bound[k] += s * xyz[k].abs() * 5.0 * 2f64.powi(-23);
        }
    }

    for k in 0..3 {
        let err_m5_est = (4.0 / 3.0) * (m5[k] - m2_5[k]);
        // Regime check: the error must fall by about 4 from 2.5 nm to 1.25 nm.
        let ratio = (m2_5[k] - direct[k]) / (m1_25[k] - direct[k]);
        // (a) the file adds only f32 rounding to the 5 nm sum;
        let pipeline = (m5_file[k] - m5[k]).abs();
        // (b) the file's 5 nm sum is within 3 times the Richardson error of the direct integral.
        let discretisation = (m5_file[k] - direct[k]).abs();
        eprintln!(
            "component {k}: direct {:.9e}, M5 file {:.9e}, M5 {:.9e}, est. err(M5) {:.4e}, \
             |M5-D| {:.4e} (3 x est {:.4e}), |file-M5| {:.2e} (f32 bound {:.2e}), \
             err(2.5)/err(1.25) {:.3}",
            direct[k],
            m5_file[k],
            m5[k],
            err_m5_est,
            discretisation,
            3.0 * err_m5_est.abs(),
            pipeline,
            f32_bound[k],
            ratio
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "component {k}: error ratio {ratio:.3} is outside the h² regime"
        );
        assert!(
            pipeline <= f32_bound[k],
            "component {k}: file differs from the analytic 5 nm sum by {pipeline:.3e} \
             (f32 bound {:.3e})",
            f32_bound[k]
        );
        assert!(
            discretisation <= 3.0 * err_m5_est.abs(),
            "component {k}: |M5 - direct| = {discretisation:.3e} exceeds 3 x estimated error {:.3e}",
            3.0 * err_m5_est.abs()
        );
    }
}
