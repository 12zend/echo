//! Tests for the colour filter array and demosaicing (T-0055).
//!
//! References are independent of the implementation: the QE integral is the
//! closed form of a constant QE and a constant irradiance, linear fields are
//! reproduced exactly by any symmetric unit-DC-gain filter, and the aliasing
//! metric is defined from the scene chromaticity, not from the code under test.
//!
//! All QE curves and the sensor parameters here are test values, not measured
//! sensor data.
//!
//! Terms: PH-28-010

use echo_core::spectral::Spectrum;
use echo_core::units::{Area, Length, SpectralRadiance, Time};
use echo_observer::output::demosaic::{bilinear, malvar_he_cutler};
use echo_observer::sensor::cfa::{
    BayerPattern, Channel, ChannelQe, channel_expected_electrons, sample_mosaic,
};

const ALL_PATTERNS: [BayerPattern; 4] = [
    BayerPattern::Rggb,
    BayerPattern::Grbg,
    BayerPattern::Gbrg,
    BayerPattern::Bggr,
];

/// Planck constant (exact SI value) and speed of light (exact), restated here
/// so the analytic reference does not depend on the implementation.
const H: f64 = 6.626_070_15e-34;
const C: f64 = 299_792_458.0;

/// Constant-QE spectrum on [400, 700] nm (zero outside, as `Spectrum` defines it).
fn box_qe(value: f64) -> Spectrum {
    Spectrum::new(&[(Length::new(400e-9), value), (Length::new(700e-9), value)]).unwrap()
}

/// Constant irradiance table on the same interval.
fn flat_irradiance(e: f64) -> Vec<(Length, SpectralRadiance)> {
    [400e-9, 500e-9, 600e-9, 700e-9]
        .iter()
        .map(|&l| (Length::new(l), SpectralRadiance::new(e)))
        .collect()
}

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
}

#[test]
fn bayer_channel_layout_for_each_phase() {
    use Channel::{B, G, R};
    // Top-left 2×2 tile for each phase, read as [row 0 | row 1].
    let expect = [
        (BayerPattern::Rggb, [[R, G], [G, B]]),
        (BayerPattern::Grbg, [[G, R], [B, G]]),
        (BayerPattern::Gbrg, [[G, B], [R, G]]),
        (BayerPattern::Bggr, [[B, G], [G, R]]),
    ];
    for (pattern, tile) in expect {
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(
                    pattern.channel_at(x, y),
                    tile[y % 2][x % 2],
                    "{pattern:?} at ({x},{y})"
                );
            }
        }
    }
}

#[test]
fn bayer_green_is_half_and_red_blue_are_quarter() {
    // In a Bayer tile of 2×2 sites, G is 1/2 and R, B are 1/4 each (Bayer 1976).
    for pattern in ALL_PATTERNS {
        let (w, h) = (8, 6);
        let mut count = [0usize; 3];
        for y in 0..h {
            for x in 0..w {
                count[pattern.channel_at(x, y).index()] += 1;
            }
        }
        let n = (w * h) as f64;
        assert_eq!(count[Channel::G.index()] as f64 / n, 0.5);
        assert_eq!(count[Channel::R.index()] as f64 / n, 0.25);
        assert_eq!(count[Channel::B.index()] as f64 / n, 0.25);
    }
}

#[test]
fn expected_electrons_match_closed_form_qe_integral() {
    // Constant QE q_c on [400, 700] nm and constant irradiance E:
    // N = A · t · E · q_c · (λ2² − λ1²) / (2 h c). Exact for these inputs.
    let area = 1.0e-12;
    let t = 1.0;
    let e = 1.0e9;
    let qe_levels = [0.5, 0.8, 0.3];
    let qe = ChannelQe::new(
        box_qe(qe_levels[0]),
        box_qe(qe_levels[1]),
        box_qe(qe_levels[2]),
    );
    let got = channel_expected_electrons(&flat_irradiance(e), &qe, Area::new(area), Time::new(t))
        .unwrap();
    let span = (700e-9f64).powi(2) - (400e-9f64).powi(2);
    for (i, &q) in qe_levels.iter().enumerate() {
        let want = area * t * e * q * span / (2.0 * H * C);
        assert!(
            rel_err(got[i], want) <= 1e-12,
            "channel {i}: {} vs closed form {want}, rel err {}",
            got[i],
            rel_err(got[i], want)
        );
    }
}

#[test]
fn uniform_illumination_gives_exact_channel_values_after_demosaic() {
    let (w, h) = (7usize, 5usize);
    let expected = [1.25e6, 2.5e6, 0.75e6];
    let per_channel = vec![expected; w * h];
    for pattern in ALL_PATTERNS {
        let mosaic = sample_mosaic(pattern, w, h, &per_channel).unwrap();
        for y in 0..h {
            for x in 0..w {
                let c = pattern.channel_at(x, y);
                assert_eq!(mosaic[y * w + x], expected[c.index()]);
            }
        }
        for (name, rgb) in [
            ("bilinear", bilinear(pattern, w, h, &mosaic).unwrap()),
            ("malvar", malvar_he_cutler(pattern, w, h, &mosaic).unwrap()),
        ] {
            for (i, px) in rgb.iter().enumerate() {
                for c in 0..3 {
                    assert!(
                        rel_err(px[c], expected[c]) <= 1e-12,
                        "{name} {pattern:?} pixel {i} channel {c}: {} vs {}",
                        px[c],
                        expected[c]
                    );
                }
            }
        }
    }
}

/// Channel functions f_c(x, y) = a_c x + b_c y + d_c, sampled into a mosaic.
fn linear_scene(w: usize, h: usize) -> Vec<[f64; 3]> {
    let coef = [(0.31, -0.17, 2.0), (-0.22, 0.41, 3.5), (0.05, 0.12, 1.25)];
    let mut px = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let (xf, yf) = (x as f64, y as f64);
            px.push([0, 1, 2].map(|c| coef[c].0 * xf + coef[c].1 * yf + coef[c].2));
        }
    }
    px
}

#[test]
fn bilinear_reproduces_linear_fields_in_interior() {
    let (w, h) = (9usize, 8usize);
    let scene = linear_scene(w, h);
    for pattern in ALL_PATTERNS {
        let mosaic = sample_mosaic(pattern, w, h, &scene).unwrap();
        let rgb = bilinear(pattern, w, h, &mosaic).unwrap();
        // Bilinear uses the 3×3 neighbourhood, so pixels one step from the border are exact.
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                for c in 0..3 {
                    let want = scene[y * w + x][c];
                    let got = rgb[y * w + x][c];
                    assert!(
                        (got - want).abs() <= 1e-10,
                        "{pattern:?} ({x},{y}) c={c}: {got} vs {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn malvar_reproduces_linear_fields_in_interior() {
    // Each kernel is symmetric and sums to 8/8, so it reproduces linear fields
    // exactly. The 5×5 support needs a 2-pixel margin.
    let (w, h) = (11usize, 10usize);
    let scene = linear_scene(w, h);
    for pattern in ALL_PATTERNS {
        let mosaic = sample_mosaic(pattern, w, h, &scene).unwrap();
        let rgb = malvar_he_cutler(pattern, w, h, &mosaic).unwrap();
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                for c in 0..3 {
                    let want = scene[y * w + x][c];
                    let got = rgb[y * w + x][c];
                    assert!(
                        (got - want).abs() <= 1e-10,
                        "{pattern:?} ({x},{y}) c={c}: {got} vs {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn bilinear_matches_hand_computed_neighbour_means() {
    // 4×4 RGGB mosaic, recorded values chosen so the means are easy to check by hand.
    // Row 0: R=1 G=2 R=3 G=4; Row 1: G=5 B=6 G=7 B=8; Row 2: R=9 G=10 R=11 G=12; Row 3: G=13 B=14 G=15 B=16.
    let mosaic: Vec<f64> = (1..=16).map(f64::from).collect();
    let rgb = bilinear(BayerPattern::Rggb, 4, 4, &mosaic).unwrap();
    // Site (1,1) is B=6. Its G neighbours are (1,0)=2, (0,1)=5, (2,1)=7, (1,2)=10: mean 6.0.
    assert_eq!(rgb[5][1], 6.0);
    // Its R neighbours are the diagonals (0,0)=1, (2,0)=3, (0,2)=9, (2,2)=11: mean 6.0.
    assert_eq!(rgb[5][0], 6.0);
    // Site (1,0) is G=2. Its R neighbours are (0,0)=1 and (2,0)=3: mean 2.0.
    assert_eq!(rgb[1][0], 2.0);
    // Its only B neighbour is (1,1)=6. The reflected row -1 maps to row 1 and
    // contributes the same sample again, so the mean is still 6.0.
    assert_eq!(rgb[1][2], 6.0);
}

/// Colour error of a demosaiced image against an achromatic scene with a fixed
/// chromaticity `k`. The pixel value is `I(x) · k_c` (scene intensity I). The
/// error is the normalised spread of `out_c / k_c` against `out_G / k_G`, which is
/// zero for any intensity if the chromaticity is preserved. Pixels with no green
/// signal are excluded.
fn mean_colour_error(rgb: &[[f64; 3]], k: [f64; 3]) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for px in rgb {
        let g_norm = px[1] / k[1];
        if g_norm <= 1e-3 {
            continue;
        }
        let e = (0..3)
            .map(|c| (px[c] / k[c] - g_norm).abs() / g_norm)
            .fold(0.0f64, f64::max);
        sum += e;
        n += 1;
    }
    sum / n as f64
}

/// Achromatic stripes along x with period `period` pixels (50 % duty), chromaticity k.
fn stripe_scene(w: usize, h: usize, period: usize, k: [f64; 3]) -> Vec<[f64; 3]> {
    let half = period / 2;
    let mut px = Vec::with_capacity(w * h);
    for _y in 0..h {
        for x in 0..w {
            let i = if (x / half) % 2 == 0 { 1.0 } else { 0.0 };
            px.push([i * k[0], i * k[1], i * k[2]]);
        }
    }
    px
}

#[test]
fn nyquist_stripes_alias_into_false_colour_and_coarse_stripes_do_not() {
    // Test chromaticity (not a real scene). Without the mosaic the colour error is 0.
    let k = [1.0, 0.6, 0.3];
    let (w, h) = (512usize, 32usize);
    let pattern = BayerPattern::Rggb;

    let metric = |period: usize| {
        let scene = stripe_scene(w, h, period, k);
        let mosaic = sample_mosaic(pattern, w, h, &scene).unwrap();
        let rgb = bilinear(pattern, w, h, &mosaic).unwrap();
        mean_colour_error(&rgb, k)
    };
    let nyquist = metric(2);
    let coarse = metric(64);
    eprintln!("colour error: nyquist(period 2) = {nyquist:.4}, coarse(period 64) = {coarse:.4}");

    assert!(
        nyquist > 0.1,
        "Nyquist stripes should show false colour, got {nyquist}"
    );
    assert!(
        coarse < nyquist / 10.0,
        "coarse stripes (period 64) should lose the false colour: {coarse} vs {nyquist}"
    );
}

#[test]
fn mosaic_size_errors_are_reported() {
    let per_channel = vec![[1.0, 2.0, 3.0]; 6];
    assert!(sample_mosaic(BayerPattern::Rggb, 0, 6, &per_channel).is_err());
    assert!(sample_mosaic(BayerPattern::Rggb, 3, 3, &per_channel).is_err());
    let mosaic = vec![1.0; 5];
    assert!(bilinear(BayerPattern::Rggb, 3, 2, &mosaic).is_err());
    assert!(malvar_he_cutler(BayerPattern::Rggb, 3, 2, &mosaic).is_err());
}
