//! Model tests for `echo_perception::depth_attention` (T-0391).

use echo_core::units::Length;
use echo_perception::depth_attention as da;

fn m(x: f64) -> Length {
    Length::new(x)
}

#[test]
fn stereopsis_card_examples_and_errors() {
    let exact = da::binocular_disparity(m(1.0), m(1.01), m(0.065)).unwrap() * da::ARCSEC_PER_RAD;
    assert!((exact - 132.6).abs() < 1.0, "exact = {exact}");
    let small = da::binocular_disparity_small(m(1.0), m(1.01), m(0.065)).unwrap();
    assert!((small - 6.50e-4).abs() / 6.50e-4 < 0.01);
    let near = da::binocular_disparity(m(1.0), m(0.99), m(0.065)).unwrap();
    assert!(near < 0.0);
    let threshold = da::depth_threshold(m(1.0), m(0.065), 10.0 / da::ARCSEC_PER_RAD).unwrap();
    assert!((threshold.value() - 0.75e-3).abs() < 1e-5);
    assert!(da::binocular_disparity(m(0.0), m(1.0), m(0.065)).is_err());
    assert!(da::convergence_angle(m(1.0), m(-0.065)).is_err());
}

#[test]
fn motion_parallax_card_example_and_fixation_zero() {
    let theta = da::motion_parallax_exact(m(0.01), m(2.0), m(1.0)).unwrap();
    assert!((theta.abs() - 0.2865_f64.to_radians()).abs() < 1e-5);
    let small = da::motion_parallax_small(m(0.01), m(2.0), m(1.0)).unwrap();
    assert!((small - theta).abs() / theta.abs() < 1e-3);
    assert!(
        da::motion_parallax_exact(m(0.01), m(1.0), m(1.0))
            .unwrap()
            .abs()
            < 1e-15
    );
    assert!(da::motion_parallax_depth(theta, m(0.01), m(1.0), 0.0).is_err());
    let est = da::motion_parallax_depth(theta, m(0.01), m(1.0), 1.0).unwrap();
    assert!((est.value() - 2.0).abs() < 1e-2);
}

#[test]
fn cue_integration_matches_card_and_reliability_rules() {
    let (mean, sigma) = da::integrate_cues(&[
        da::Cue {
            value: 1.0,
            sigma: 0.01,
        },
        da::Cue {
            value: 2.0,
            sigma: 0.02,
        },
    ])
    .unwrap();
    assert!((mean - 1.2).abs() < 1e-12);
    assert!((sigma - (8e-5_f64).sqrt()).abs() < 1e-12);
    assert!(sigma < 0.01);
    let disabled = da::stereo_cue(0.0, 0.01, 0.0).unwrap();
    assert!(disabled.sigma.is_infinite());
    let (mono, _) = da::integrate_cues(&[
        disabled,
        da::Cue {
            value: 2.0,
            sigma: 0.02,
        },
    ])
    .unwrap();
    assert!((mono - 2.0).abs() < 1e-12);
    assert!(da::integrate_cues(&[]).is_err());
    assert!(
        da::integrate_cues(&[da::Cue {
            value: 1.0,
            sigma: 0.0
        }])
        .is_err()
    );
}

#[test]
fn saliency_is_normalised_and_uniform_maps_vanish() {
    let flat = vec![0.5; 16 * 16];
    let cs = da::center_surround(&flat, 16, 16, 1.0, 3.0).unwrap();
    assert!(cs.iter().all(|v| v.abs() < 1e-12));
    let mut spike = vec![0.1; 32 * 32];
    spike[16 * 32 + 16] = 1.0;
    let cs = da::center_surround(&spike, 32, 32, 1.2, 4.5).unwrap();
    let peak = cs.iter().copied().fold(0.0_f64, f64::max);
    assert!(peak > 0.0);
    let s = da::saliency_sum(&[cs.clone(), cs], &[0.5, 0.5]).unwrap();
    let smax = s.iter().copied().fold(0.0_f64, f64::max);
    assert!((smax - 1.0).abs() < 1e-12);
    assert!(da::center_surround(&spike, 32, 32, 5.0, 2.0).is_err());
    let gain = da::attention_gain(&s, 0.5).unwrap();
    assert!((gain[16 * 32 + 16] - 1.5).abs() < 1e-12);
    assert!(da::attention_gain(&s, -1.0).is_err());
}

#[test]
fn change_and_inattentional_detection_boundaries() {
    assert_eq!(da::change_detection_probability(4, 4.0, 0.0).unwrap(), 1.0);
    assert_eq!(da::change_detection_probability(4, 8.0, 0.0).unwrap(), 1.0);
    assert_eq!(da::change_detection_probability(8, 0.0, 1.0).unwrap(), 0.0);
    assert!(da::change_detection_probability(0, 1.0, 0.5).is_err());
    let a = da::inattentional_detection_probability(true, 5.0, 0.95, 0.5, 0.2).unwrap();
    assert!((a - 0.95).abs() < 1e-15);
    let u0 = da::inattentional_detection_probability(false, 0.0, 0.95, 0.5, 0.2).unwrap();
    let u5 = da::inattentional_detection_probability(false, 5.0, 0.95, 0.5, 0.2).unwrap();
    assert!((u0 - 0.5).abs() < 1e-15 && u5 < u0);
    assert!(da::inattentional_detection_probability(false, -1.0, 0.95, 0.5, 0.2).is_err());
}

#[test]
fn mcgurk_and_predictive_coding_rules() {
    let audio = [0.7, 0.28, 0.02];
    let video = [0.05, 0.35, 0.6];
    let p0 = da::mcgurk_posterior(&audio, &video, 0.0).unwrap();
    assert!((p0[0] - 0.7).abs() < 1e-12 && (p0[1] - 0.28).abs() < 1e-12);
    let p1 = da::mcgurk_posterior(&audio, &video, 1.0).unwrap();
    assert!(p1[1] > p0[1]);
    let one_hot = [1.0, 0.0, 0.0];
    assert_eq!(
        da::mcgurk_posterior(&one_hot, &one_hot, 2.0).unwrap(),
        one_hot.to_vec()
    );
    assert!(da::mcgurk_posterior(&audio, &[0.0, 0.0, 0.0], 1.0).is_err());

    let post = da::posterior_gaussian(0.0, 1.0, 1.0, 0.5).unwrap();
    assert!((post.mean - 0.8).abs() < 1e-12);
    assert!((post.variance - 0.2).abs() < 1e-12);
    assert!((post.std_dev() - 0.2_f64.sqrt()).abs() < 1e-12);
    assert!(da::posterior_gaussian(0.0, 0.0, 1.0, 0.5).is_err());
}

#[test]
fn synesthesia_palette_is_deterministic_and_distinct() {
    let a = da::grapheme_palette(7);
    let b = da::grapheme_palette(7);
    assert_eq!(a, b);
    for i in 0..26 {
        for j in 0..i {
            let d: f64 = (0..3).map(|c| (a[i][c] - a[j][c]).abs()).sum();
            assert!(d > 1e-9, "letters {i} and {j} collide");
        }
        for value in a[i] {
            assert!((0.0..=1.0).contains(&value));
        }
    }
    let other = da::grapheme_palette(8);
    assert_ne!(a, other);
}
