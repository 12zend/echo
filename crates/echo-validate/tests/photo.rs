//! L6 photo comparison metrics: tests for `echo_validate::photo` (T-0066).
//!
//! Reference values:
//! - CIEDE2000: Sharma, Wu, Dalal, Color Res. Appl. 30(1), 21-30 (2005), DOI 10.1002/col.20070,
//!   Table I (34 pairs, printed to 4 decimal places). Transcribed from the paper's PDF text.
//! - D65 chromaticity (x, y) = (0.3127, 0.3290): CIE 15:2004 / IEC 61966-2-1.
//! - Synthetic recovery cases use known gain, read noise and exponent; the expected values
//!   are the generator's parameters, never the implementation's output.
//!
//! Five-sigma checks use an ensemble of independent frames. The standard error of the mean
//! over frames is `sd / sqrt(K)`, and it is printed as a relative value.
//!
//! Terms: PH-30-015, PH-28-004, PH-20-016

use echo_core::rng::Rng;
use echo_validate::photo::{
    D65_WHITE_XYZ, LinearImage, Rect, SRGB_TO_XYZ, analyze, chart_delta_e, ciede2000,
    comparison_markdown, fft2_in_place, linear_srgb_to_lab, local_contrast, luminance_histogram_ev,
    mean_and_variance, photon_transfer, read_linear_image, read_pfm, read_pgm16, region_mean,
    spectral_exponent,
};

/// Sharma, Wu, Dalal (2005) Table I: `(L1, a1, b1)`, `(L2, a2, b2)`, expected dE00.
/// Pairs 1-34 in order.
const SHARMA_2005_TABLE_I: [([f64; 3], [f64; 3], f64); 34] = [
    ([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485], 2.0425),
    ([50.0, 3.1571, -77.2803], [50.0, 0.0, -82.7485], 2.8615),
    ([50.0, 2.8361, -74.0200], [50.0, 0.0, -82.7485], 3.4412),
    ([50.0, -1.3802, -84.2814], [50.0, 0.0, -82.7485], 1.0000),
    ([50.0, -1.1848, -84.8006], [50.0, 0.0, -82.7485], 1.0000),
    ([50.0, -0.9009, -85.5211], [50.0, 0.0, -82.7485], 1.0000),
    ([50.0, 0.0, 0.0], [50.0, -1.0, 2.0], 2.3669),
    ([50.0, -1.0, 2.0], [50.0, 0.0, 0.0], 2.3669),
    ([50.0, 2.4900, -0.0010], [50.0, -2.4900, 0.0009], 7.1792),
    ([50.0, 2.4900, -0.0010], [50.0, -2.4900, 0.0010], 7.1792),
    ([50.0, 2.4900, -0.0010], [50.0, -2.4900, 0.0011], 7.2195),
    ([50.0, 2.4900, -0.0010], [50.0, -2.4900, 0.0012], 7.2195),
    ([50.0, -0.0010, 2.4900], [50.0, 0.0009, -2.4900], 4.8045),
    ([50.0, -0.0010, 2.4900], [50.0, 0.0010, -2.4900], 4.8045),
    ([50.0, -0.0010, 2.4900], [50.0, 0.0011, -2.4900], 4.7461),
    ([50.0, 2.5000, 0.0000], [50.0, 0.0000, -2.5000], 4.3065),
    ([50.0, 2.5000, 0.0000], [73.0, 25.0, -18.0], 27.1492),
    ([50.0, 2.5000, 0.0000], [61.0, -5.0, 29.0], 22.8977),
    ([50.0, 2.5000, 0.0000], [56.0, -27.0, -3.0], 31.9030),
    ([50.0, 2.5000, 0.0000], [58.0, 24.0, 15.0], 19.4535),
    ([50.0, 2.5000, 0.0000], [50.0, 3.1736, 0.5854], 1.0000),
    ([50.0, 2.5000, 0.0000], [50.0, 3.2972, 0.0000], 1.0000),
    ([50.0, 2.5000, 0.0000], [50.0, 1.8634, 0.5757], 1.0000),
    ([50.0, 2.5000, 0.0000], [50.0, 3.2592, 0.3350], 1.0000),
    (
        [60.2574, -34.0099, 36.2677],
        [60.4626, -34.1751, 39.4387],
        1.2644,
    ),
    (
        [63.0109, -31.0961, -5.8663],
        [62.8187, -29.7946, -4.0864],
        1.2630,
    ),
    (
        [61.2901, 3.7196, -5.3901],
        [61.4292, 2.2480, -4.9620],
        1.8731,
    ),
    (
        [35.0831, -44.1164, 3.7933],
        [35.0232, -40.0716, 1.5901],
        1.8645,
    ),
    (
        [22.7233, 20.0904, -46.6940],
        [23.0331, 14.9730, -42.5619],
        2.0373,
    ),
    (
        [36.4612, 47.8580, 18.3852],
        [36.2715, 50.5065, 21.2231],
        1.4146,
    ),
    (
        [90.8027, -2.0831, 1.4410],
        [91.1528, -1.6435, 0.0447],
        1.4441,
    ),
    (
        [90.9257, -0.5406, -0.9208],
        [88.6381, -0.8985, -0.7239],
        1.5381,
    ),
    (
        [6.7747, -0.2908, -2.4247],
        [5.8714, -0.0985, -2.2286],
        0.6377,
    ),
    (
        [2.0776, 0.0795, -1.1350],
        [0.9033, -0.0636, -0.5514],
        0.9082,
    ),
];

/// Standard Gaussian from two counter-based uniforms (Box-Muller).
fn gaussian(rng: &Rng, pixel: u32, sample: u32, dim: u32) -> f64 {
    let u1 = 1.0 - rng.uniform_f64(pixel, sample, dim); // (0, 1]
    let u2 = rng.uniform_f64(pixel, sample, dim + 1);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Mean, sample standard deviation and standard error of the mean.
fn ensemble_stats(v: &[f64]) -> (f64, f64, f64) {
    let k = v.len() as f64;
    let m = v.iter().sum::<f64>() / k;
    let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (k - 1.0)).sqrt();
    (m, sd, sd / k.sqrt())
}

// ---------------------------------------------------------------------------
// CIEDE2000
// ---------------------------------------------------------------------------

#[test]
fn ciede2000_matches_sharma_2005_table_i_to_printed_digits() {
    let mut max_diff: f64 = 0.0;
    for (i, (lab1, lab2, expected)) in SHARMA_2005_TABLE_I.iter().enumerate() {
        let got = ciede2000(*lab1, *lab2);
        let diff = (got - expected).abs();
        max_diff = max_diff.max(diff);
        // Table I is printed to 4 decimal places, so the computed value must round to it.
        assert!(
            diff <= 5e-5,
            "pair {}: got {got:.6}, expected {expected:.4} (diff {diff:.2e})",
            i + 1
        );
    }
    eprintln!("CIEDE2000 Table I: 34 pairs, max |diff| = {max_diff:.2e}");
}

#[test]
fn ciede2000_is_symmetric_on_table_i() {
    for (i, (lab1, lab2, _)) in SHARMA_2005_TABLE_I.iter().enumerate() {
        let ab = ciede2000(*lab1, *lab2);
        let ba = ciede2000(*lab2, *lab1);
        assert!(
            (ab - ba).abs() < 1e-9,
            "pair {} not symmetric: {ab} vs {ba}",
            i + 1
        );
    }
}

#[test]
fn ciede2000_identity_is_zero() {
    for (lab1, _, _) in &SHARMA_2005_TABLE_I {
        assert_eq!(ciede2000(*lab1, *lab1), 0.0);
    }
}

#[test]
fn d65_white_row_sums_match_chromaticity() {
    // Each row sum of the sRGB matrix is the XYZ of linear white (1,1,1); the D65 white is
    // derived independently from the CIE chromaticity (x, y) = (0.3127, 0.3290).
    for (row, expected) in SRGB_TO_XYZ.iter().zip(D65_WHITE_XYZ) {
        let sum: f64 = row.iter().sum();
        assert!(
            (sum - expected).abs() < 1e-4,
            "row sum {sum} vs white {expected}"
        );
    }
    let lab = linear_srgb_to_lab([1.0, 1.0, 1.0]);
    assert!(
        (lab[0] - 100.0).abs() < 1e-2 && lab[1].abs() < 1e-2 && lab[2].abs() < 1e-2,
        "{lab:?}"
    );
}

#[test]
fn chart_delta_e_requires_matching_lengths() {
    assert!(chart_delta_e(&[[0.5; 3]], &[]).is_none());
    let lab = linear_srgb_to_lab([0.2, 0.4, 0.6]);
    let de = chart_delta_e(&[[0.2, 0.4, 0.6]], &[lab]).unwrap();
    assert!(de[0].abs() < 1e-9);
}

// ---------------------------------------------------------------------------
// Readers
// ---------------------------------------------------------------------------

#[test]
fn pfm_little_endian_flips_rows_to_top_first() {
    // 1 x 2 image: file order is the bottom row first.
    let mut bytes = b"PF\n1 2\n-1.0\n".to_vec();
    for v in [10.0f32, 11.0, 12.0] {
        bytes.extend_from_slice(&v.to_le_bytes()); // bottom row
    }
    for v in [1.0f32, 2.0, 3.0] {
        bytes.extend_from_slice(&v.to_le_bytes()); // top row
    }
    let img = read_pfm(&bytes).unwrap();
    assert_eq!((img.width(), img.height()), (1, 2));
    assert_eq!(img.rgb(0, 0), [1.0, 2.0, 3.0]);
    assert_eq!(img.rgb(0, 1), [10.0, 11.0, 12.0]);
}

#[test]
fn pfm_big_endian_is_read_when_scale_is_positive() {
    let mut bytes = b"PF\n1 1\n1.0\n".to_vec();
    for v in [0.25f32, 0.5, 2.0] {
        bytes.extend_from_slice(&v.to_be_bytes());
    }
    let img = read_linear_image(&bytes).unwrap();
    assert_eq!(img.rgb(0, 0), [0.25, 0.5, 2.0]);
}

#[test]
fn pfm_rejects_truncated_data() {
    let mut bytes = b"PF\n2 2\n-1.0\n".to_vec();
    bytes.extend_from_slice(&[0u8; 12]);
    assert!(read_pfm(&bytes).is_err());
}

#[test]
fn pgm16_is_big_endian_and_normalised() {
    let mut bytes = b"P5\n2 1\n65535\n".to_vec();
    bytes.extend_from_slice(&[0x80, 0x00, 0xFF, 0xFF]);
    let img = read_pgm16(&bytes).unwrap();
    assert_eq!(img.channels(), 1);
    assert!((img.data()[0] - 32768.0 / 65535.0).abs() < 1e-12);
    assert_eq!(img.data()[1], 1.0);
    let mut bad = b"P5\n1 1\n255\n".to_vec();
    bad.push(7);
    assert!(read_pgm16(&bad).is_err());
}

// ---------------------------------------------------------------------------
// Histogram, region, contrast
// ---------------------------------------------------------------------------

#[test]
fn histogram_places_known_luminances_in_stops() {
    let vals = [2f64.powi(-10), 2f64.powi(-2), 2f64.powi(3), 0.0];
    let data: Vec<f64> = vals.iter().flat_map(|v| [*v, *v, *v]).collect();
    let img = LinearImage::new(4, 1, 3, data).unwrap();
    // Range [-12, 4) with 16 bins gives unit-stop bins: bin = floor(ev + 12).
    let (hist, below) = luminance_histogram_ev(&img, -12.0, 4.0, 16);
    assert_eq!(hist[2], 1); // -10 EV
    assert_eq!(hist[10], 1); // -2 EV
    assert_eq!(hist[15], 1); // +3 EV
    assert_eq!(below, 1); // black
    assert_eq!(hist.iter().sum::<u64>() + below, 4);
}

#[test]
fn region_mean_and_flat_contrast() {
    let data = vec![0.3f64; 8 * 8 * 3];
    let img = LinearImage::new(8, 8, 3, data).unwrap();
    let m = region_mean(
        &img,
        Rect {
            x0: 2,
            y0: 2,
            x1: 6,
            y1: 6,
        },
    )
    .unwrap();
    assert!(m.iter().all(|v| (v - 0.3).abs() < 1e-12));
    assert!(
        region_mean(
            &img,
            Rect {
                x0: 6,
                y0: 0,
                x1: 9,
                y1: 4
            }
        )
        .is_none()
    );
    assert!(local_contrast(&img, 2) < 1e-12);
}

#[test]
fn local_contrast_is_positive_on_a_two_level_pattern() {
    let data: Vec<f64> = (0..16 * 16)
        .flat_map(|p| {
            let v = if (p % 16) < 8 { 0.2 } else { 0.8 };
            [v, v, v]
        })
        .collect();
    let img = LinearImage::new(16, 16, 3, data).unwrap();
    assert!(local_contrast(&img, 1) > 0.1);
}

// ---------------------------------------------------------------------------
// FFT and spectrum
// ---------------------------------------------------------------------------

#[test]
fn fft2_matches_naive_dft_on_8x8() {
    let n = 8;
    let rng = Rng::new(7, 0);
    let re0: Vec<f64> = (0..n * n)
        .map(|p| rng.uniform_f64(p as u32, 0, 0) - 0.5)
        .collect();
    let im0: Vec<f64> = (0..n * n)
        .map(|p| rng.uniform_f64(p as u32, 0, 1) - 0.5)
        .collect();
    let mut re = re0.clone();
    let mut im = im0.clone();
    fft2_in_place(&mut re, &mut im, n, false).unwrap();
    for ky in 0..n {
        for kx in 0..n {
            let (mut sr, mut si) = (0.0, 0.0);
            for y in 0..n {
                for x in 0..n {
                    let ang = -2.0 * std::f64::consts::PI * ((kx * x) as f64 + (ky * y) as f64)
                        / n as f64;
                    let (s, c) = ang.sin_cos();
                    let (a, b) = (re0[y * n + x], im0[y * n + x]);
                    sr += a * c - b * s;
                    si += a * s + b * c;
                }
            }
            assert!((re[ky * n + kx] - sr).abs() < 1e-9);
            assert!((im[ky * n + kx] - si).abs() < 1e-9);
        }
    }
    // Round trip.
    fft2_in_place(&mut re, &mut im, n, true).unwrap();
    for p in 0..n * n {
        assert!((re[p] - re0[p]).abs() < 1e-12 && (im[p] - im0[p]).abs() < 1e-12);
    }
}

/// Synthetic greyscale image with power `P(f) ~ f^-beta` (`beta = 0` gives white noise),
/// made by filtering white Gaussian noise in the Fourier domain.
fn power_law_image(n: usize, beta: f64, rng: &Rng, frame: u32) -> LinearImage {
    let mut re: Vec<f64> = (0..n * n)
        .map(|p| gaussian(rng, p as u32 + 1_000_000, frame, 0))
        .collect();
    let mut im = vec![0.0; n * n];
    fft2_in_place(&mut re, &mut im, n, false).unwrap();
    for ky in 0..n {
        for kx in 0..n {
            let fx = if kx <= n / 2 {
                kx as f64
            } else {
                kx as f64 - n as f64
            };
            let fy = if ky <= n / 2 {
                ky as f64
            } else {
                ky as f64 - n as f64
            };
            let f = (fx * fx + fy * fy).sqrt();
            let gain = if f == 0.0 { 0.0 } else { f.powf(-beta / 2.0) };
            re[ky * n + kx] *= gain;
            im[ky * n + kx] *= gain;
        }
    }
    fft2_in_place(&mut re, &mut im, n, true).unwrap();
    let data: Vec<f64> = re.iter().map(|v| 0.5 + 0.01 * v).collect();
    LinearImage::new(n, n, 1, data).unwrap()
}

#[test]
fn spectral_exponent_recovers_one_over_f_power() {
    // Natural-image power spectra fall as f^-2 (amplitude 1/f). Ensemble of 8 frames, 256 px.
    let rng = Rng::new(20260101, 1);
    let betas: Vec<f64> = (0..8)
        .map(|k| spectral_exponent(&power_law_image(256, 2.0, &rng, k)).unwrap())
        .collect();
    let (mean, sd, se) = ensemble_stats(&betas);
    eprintln!(
        "1/f: beta mean {mean:.4}, sd {sd:.4}, SE {se:.4} (relative {:.2}%)",
        100.0 * se / mean
    );
    assert!((mean - 2.0).abs() < 5.0 * se, "beta {mean} +- {se}");
}

#[test]
fn spectral_exponent_of_white_noise_is_near_zero() {
    let rng = Rng::new(20260102, 1);
    let betas: Vec<f64> = (0..8)
        .map(|k| spectral_exponent(&power_law_image(256, 0.0, &rng, k)).unwrap())
        .collect();
    let (mean, _, se) = ensemble_stats(&betas);
    eprintln!("white: beta mean {mean:.4}, SE {se:.4}");
    assert!(mean.abs() < 5.0 * se, "beta {mean} +- {se}");
}

// ---------------------------------------------------------------------------
// Noise: photon transfer
// ---------------------------------------------------------------------------

#[test]
fn photon_transfer_is_exact_on_its_own_model() {
    // var = 0.25 * mean + 1.0 exactly: gain 0.25 DN/e, read noise sqrt(1.0)/0.25 = 4 e-.
    let pts: Vec<(f64, f64)> = [50.0, 100.0, 400.0, 1600.0]
        .iter()
        .map(|m| (*m, 0.25 * m + 1.0))
        .collect();
    let fit = photon_transfer(&pts).unwrap();
    assert!((fit.gain_dn_per_e - 0.25).abs() < 1e-12);
    assert!((fit.read_noise_e - 4.0).abs() < 1e-9);
}

#[test]
fn photon_transfer_recovers_gain_and_read_noise_within_five_sigma() {
    // Truth: gain 0.25 DN/e, read noise 4 e-. Each flat patch is 128 x 128 pixels with a mean
    // electron count N. (At 64 x 64 one frame in the ensemble gave a negative intercept, so
    // the intercept's noise was too large for this read-noise level.) Shot noise uses the normal approximation to Poisson (N >= 40), which
    // has the same mean-variance relation; the statistics are not affected by the skewness.
    const GAIN: f64 = 0.25;
    const READ_E: f64 = 4.0;
    const LEVELS: [f64; 8] = [40.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0, 5120.0];
    const FRAMES: u32 = 16;
    let rng = Rng::new(20260103, 2);
    let mut gains = Vec::new();
    let mut reads = Vec::new();
    for frame in 0..FRAMES {
        let mut pts = Vec::new();
        for (li, n_e) in LEVELS.iter().enumerate() {
            let values: Vec<f64> = (0..128 * 128)
                .map(|p| {
                    let pixel = (li as u32) * 100_000 + p as u32;
                    let electrons = n_e
                        + n_e.sqrt() * gaussian(&rng, pixel, frame, 0)
                        + READ_E * gaussian(&rng, pixel, frame, 2);
                    GAIN * electrons
                })
                .collect();
            pts.push(mean_and_variance(&values).unwrap());
        }
        let fit = photon_transfer(&pts).expect("fit");
        gains.push(fit.gain_dn_per_e);
        reads.push(fit.read_noise_e);
    }
    let (gm, gsd, gse) = ensemble_stats(&gains);
    let (rm, rsd, rse) = ensemble_stats(&reads);
    eprintln!(
        "gain: {gm:.5} (truth {GAIN}), SE {gse:.5} = {:.3}% of mean",
        100.0 * gse / gm
    );
    eprintln!(
        "read noise: {rm:.4} e- (truth {READ_E}), SE {rse:.4} = {:.3}% of mean (sd {rsd:.4})",
        100.0 * rse / rm
    );
    let _ = gsd;
    assert!((gm - GAIN).abs() < 5.0 * gse, "gain {gm} +- {gse}");
    assert!((rm - READ_E).abs() < 5.0 * rse, "read noise {rm} +- {rse}");
}

// ---------------------------------------------------------------------------
// Whole pipeline and report
// ---------------------------------------------------------------------------

#[test]
fn analyze_and_markdown_report_run_end_to_end() {
    let n = 64;
    let rng = Rng::new(5, 0);
    let img = power_law_image(n, 2.0, &rng, 0);
    let rect = Rect {
        x0: 0,
        y0: 0,
        x1: 16,
        y1: 16,
    };
    let lab = linear_srgb_to_lab(region_mean(&img, rect).unwrap());
    let real = analyze(&img, &[(rect, lab)]).unwrap();
    assert!(real.delta_e_patches[0].abs() < 1e-9);
    let echo = analyze(&img, &[]).unwrap();
    let md = comparison_markdown(&real, &echo);
    assert!(md.contains("L6 写真比較レポート") && md.contains("CIEDE2000"));
    let json = real.to_report("d1_test").to_json().unwrap();
    assert!(json.contains("\"L6\""));
    let bad = analyze(
        &img,
        &[(
            Rect {
                x0: 60,
                y0: 0,
                x1: 70,
                y1: 4,
            },
            lab,
        )],
    );
    assert!(bad.is_err());
}
