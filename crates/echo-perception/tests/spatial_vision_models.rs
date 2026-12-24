//! Model tests for `echo_perception::spatial_vision` (T-0389).

use echo_perception::spatial_vision as sv;

#[test]
fn weber_and_mach_properties() {
    assert!((sv::weber_contrast(0.5, 0.2).unwrap() - 1.5).abs() < 1e-12);
    assert!((sv::weber_contrast(0.5, 0.8).unwrap() + 0.375).abs() < 1e-12);
    assert!(sv::weber_contrast(0.5, 0.0).is_err());
    let uniform = vec![0.3_f64.ln(); 33];
    let out = sv::lateral_inhibition(&uniform, 0.8, 2.0).unwrap();
    for v in out {
        assert!((v - 0.3_f64.ln()).abs() < 1e-12);
    }
    assert!(sv::lateral_inhibition(&uniform, 1.0, 2.0).is_err());
    // Mach band: bright side overshoots and dark side undershoots the far values.
    let mut step = vec![0.2; 64];
    step.extend(vec![0.8; 64]);
    let resp = sv::mach_band_response(&step, 0.8, 1.5, 3.0).unwrap();
    assert!(resp[65] > resp[60], "bright side overshoot");
    assert!(resp[62] < resp[58], "dark side undershoot");
    assert!((resp[10] / ((1.0 - 0.8) * 0.2) - 1.0).abs() < 1e-9);
}

#[test]
fn visual_field_geometry_matches_card() {
    let sym = sv::visual_field(60.0, 100.0, 60.0, 100.0).unwrap();
    assert!((sym.left_width_deg - 160.0).abs() < 1e-12);
    assert!((sym.union_width_deg - 200.0).abs() < 1e-12);
    assert!((sym.overlap_width_deg - 120.0).abs() < 1e-12);
    let asym = sv::visual_field(55.0, 95.0, 60.0, 100.0).unwrap();
    assert!((asym.union_width_deg - 195.0).abs() < 1e-12);
    assert!((asym.overlap_width_deg - 115.0).abs() < 1e-12);
    assert!(sv::visual_field(-1.0, 100.0, 60.0, 100.0).is_err());
}

#[test]
fn acuity_blur_and_weber_fechner_match_card() {
    assert!((sv::relative_acuity(10.0, 2.5).unwrap() - 0.2).abs() < 1e-12);
    assert!((sv::relative_acuity(10.0, 2.0).unwrap() - 1.0 / 6.0).abs() < 1e-12);
    assert!((sv::relative_acuity(0.0, 2.5).unwrap() - 1.0).abs() < 1e-12);
    assert!((sv::blur_sigma_deg(2.5, 0.05, 2.5).unwrap() - 0.1).abs() < 1e-12);
    let k = 0.02;
    let s1 = sv::weber_fechner(10.0, 1.0, k).unwrap();
    let s2 = sv::weber_fechner(10.0 * (1.0 + k), 1.0, k).unwrap();
    assert!((s2 - s1 - 1.0).abs() < 1e-12);
    assert!(
        (sv::weber_fechner(10.0, 1.0, k).unwrap() - 10.0_f64.ln() / (1.0 + k).ln()).abs() < 1e-12
    );
    assert!(sv::weber_fechner(0.0, 1.0, k).is_err());
}

#[test]
fn cortex_crowding_and_masking_match_card() {
    assert!((sv::contrast_normalization(0.2, 0.1, 2.0).unwrap() - 0.8).abs() < 1e-12);
    assert_eq!(sv::contrast_normalization(0.0, 0.1, 2.0).unwrap(), 0.0);
    assert!((sv::contrast_normalization(0.1, 0.1, 2.0).unwrap() - 0.5).abs() < 1e-12);
    assert!((sv::crowding_critical_spacing(10.0, 0.5).unwrap() - 5.0).abs() < 1e-12);
    assert!((sv::crowding_index(2.5, 10.0, 0.5).unwrap() - 0.5).abs() < 1e-12);
    assert!(sv::crowding_index(1.0, 0.0, 0.5).is_err());
    let t0 = 0.05;
    assert!((sv::masking_threshold(0.0, t0, 0.1, 1.0).unwrap() - t0).abs() < 1e-12);
    let a = sv::masking_threshold(0.1, t0, 0.1, 1.0).unwrap();
    let b = sv::masking_threshold(0.2, t0, 0.1, 1.0).unwrap();
    assert!(b > a);
    let r = sv::divisive_response(0.1, 0.1, 0.1, 2.0, 1.0).unwrap();
    assert!((r - 0.01 / 0.2).abs() < 1e-12);
    assert!((sv::backward_mask_window(0.0, 0.1).unwrap() - 1.0).abs() < 1e-12);
    assert!((sv::backward_mask_window(0.1, 0.1).unwrap() - (-1.0_f64).exp()).abs() < 1e-12);
}

#[test]
fn gabor_prefers_its_orientation() {
    const G: usize = 40;
    let theta = 0.6_f64;
    let lambda = 8.0;
    let mut img = vec![0.0; G * G];
    let (s, c) = theta.sin_cos();
    for y in 0..G {
        for x in 0..G {
            let (dx, dy) = (x as f64 - 20.0, y as f64 - 20.0);
            let along = dx * c + dy * s;
            let r2 = dx * dx + dy * dy;
            img[y * G + x] = 0.5
                + 0.5 * (-r2 / 200.0).exp() * (2.0 * std::f64::consts::PI * along / lambda).cos();
        }
    }
    let hit = sv::gabor_orientation_energy(&img, G, G, theta, lambda, 4.0).unwrap();
    let miss =
        sv::gabor_orientation_energy(&img, G, G, theta + std::f64::consts::FRAC_PI_2, lambda, 4.0)
            .unwrap();
    assert!(hit > 4.0 * miss, "hit {hit} vs orthogonal {miss}");
}

#[test]
fn retinex_is_illumination_invariant_and_blind_spot_fills() {
    let (w, h) = (32usize, 16usize);
    let mut img = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            img[y * w + x] = if x < w / 2 { 0.8 } else { 0.2 } * 1.5;
        }
    }
    let l1 = sv::retinex_lightness(&img, w, h, 3.0).unwrap();
    let scaled: Vec<f64> = img.iter().map(|v| v * 10.0).collect();
    let l2 = sv::retinex_lightness(&scaled, w, h, 3.0).unwrap();
    for (a, b) in l1.iter().zip(l2.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
    assert!(sv::retinex_lightness(&[0.0, 1.0], 2, 1, 1.0).is_err());
    assert!((sv::illusion_amount(12.0, 10.0).unwrap() - 0.2).abs() < 1e-12);
    let q90 = sv::mueller_lyer_perceived_length(10.0, std::f64::consts::FRAC_PI_2, 0.2).unwrap();
    assert!((q90 - 10.0).abs() < 1e-12);
    let acute = sv::mueller_lyer_perceived_length(10.0, 0.5, 0.2).unwrap();
    let obtuse = sv::mueller_lyer_perceived_length(10.0, std::f64::consts::PI - 0.5, 0.2).unwrap();
    assert!(acute > 10.0 && obtuse < 10.0);
    let wc = sv::blind_spot_weight(15.0, 0.0, 15.0, 0.0, 2.75, 3.75, 0.5).unwrap();
    let wo = sv::blind_spot_weight(20.0, 0.0, 15.0, 0.0, 2.75, 3.75, 0.5).unwrap();
    assert!((wc - 1.0).abs() < 1e-12 && wo == 0.0);
    let scene = vec![0.8; 64 * 32];
    let filled =
        sv::fill_blind_spot(&scene, 64, 32, 15.0, 0.0, 2.75, 3.75, 0.5, 25.0, 12.0).unwrap();
    assert!(filled.iter().all(|v| (v - 0.8).abs() < 1e-12));
}
