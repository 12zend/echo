//! Model tests for `echo_perception::eye_optics` (T-0387).
//!
//! These tests exercise the public model API directly, including the card's
//! numerical examples and invalid-input errors.

use echo_core::units::{InverseLength, Length, Time};
use echo_perception::eye_optics as eye;

#[test]
fn photon_energy_matches_card_examples() {
    let e498 = eye::photon_energy(Length::new(498e-9)).unwrap().value();
    let e555 = eye::photon_energy(Length::new(555e-9)).unwrap().value();
    assert!((e498 - 3.989e-19).abs() / 3.989e-19 < 1e-4);
    assert!((e555 - 3.579e-19).abs() / 3.579e-19 < 1e-4);
    assert!(eye::photon_energy(Length::new(0.0)).is_err());
}

#[test]
fn beer_lambert_absorbance_and_transmittance_sum_to_one() {
    for od in [0.0, 0.1, std::f64::consts::LOG10_2, 1.0, 2.5] {
        let a = eye::absorbance_from_optical_density(od).unwrap();
        let t = eye::optical_transmittance(od).unwrap();
        assert!((a + t - 1.0).abs() < 1e-12);
        assert!((t - 10.0_f64.powf(-od)).abs() < 1e-12);
    }
    assert!(eye::absorbance_from_optical_density(-0.1).is_err());
}

#[test]
fn rod_absorption_is_linear_in_efficiency_and_peaks_at_498() {
    let flux = |_nm: f64| 1.0e12;
    let r1 = eye::rod_absorption_rate(flux, 0.5).unwrap();
    let r2 = eye::rod_absorption_rate(flux, 1.0).unwrap();
    assert!((r2 / r1 - 2.0).abs() < 1e-12);
    let od_peak = eye::rod_optical_density(Length::new(498e-9)).unwrap();
    let od_blue = eye::rod_optical_density(Length::new(450e-9)).unwrap();
    let od_red = eye::rod_optical_density(Length::new(560e-9)).unwrap();
    assert!(od_peak > od_blue && od_peak > od_red);
    assert!(eye::rod_absorption_rate(flux, 1.2).is_err());
}

#[test]
fn bleaching_is_a_first_order_decay() {
    let f = eye::unbleached_fraction(0.5, Time::new(2.0)).unwrap();
    assert!((f - (-1.0_f64).exp()).abs() < 1e-12);
    assert!(eye::unbleached_fraction(-1.0, Time::new(1.0)).is_err());
}

#[test]
fn cornea_thick_lens_matches_card_example() {
    let r1 = Length::new(7.7e-3);
    let r2 = Length::new(6.8e-3);
    let d = Length::new(0.5e-3);
    let p = eye::cornea_power_thick(1.0, 1.376, 1.336, r1, r2, d).unwrap();
    assert!((p.value() - 43.05).abs() < 0.05, "P = {}", p.value());
    let p1 = eye::surface_power(1.0, 1.376, r1).unwrap().value();
    assert!((p1 - 48.83).abs() < 0.02, "P1 = {p1}");
    let p2 = eye::surface_power(1.376, 1.336, r2).unwrap().value();
    assert!((p2 + 5.88).abs() < 0.02, "P2 = {p2}");
    // Water immersion removes most of the anterior power.
    let water = eye::surface_power(1.333, 1.376, r1).unwrap().value();
    assert!((water - 5.58).abs() < 0.02, "water = {water}");
    assert!(eye::surface_power(1.0, 1.33, Length::new(0.0)).is_err());
}

#[test]
fn accommodation_amplitude_and_near_point_match_card() {
    let a20 = eye::accommodation_amplitude(20.0, 1.0).unwrap().value();
    let a50 = eye::accommodation_amplitude(50.0, 1.0).unwrap().value();
    assert!((a20 - 12.5).abs() < 1e-12);
    assert!((a50 - 3.5).abs() < 1e-12);
    let n20 = eye::near_point(20.0, 1.0).unwrap().value();
    let n50 = eye::near_point(50.0, 1.0).unwrap().value();
    assert!((n20 - 0.080).abs() < 1e-12);
    assert!((n50 - 1.0 / 3.5).abs() < 1e-12);
    assert!(eye::near_point(80.0, 1.0).is_err());
}

#[test]
fn accommodation_step_matches_card_numbers() {
    let a_max = eye::accommodation_amplitude(20.0, 1.0).unwrap();
    let at = |t: f64| {
        eye::accommodation_response(
            InverseLength::new(4.0),
            InverseLength::new(2.0),
            Time::new(t),
            Time::new(0.3),
            a_max,
        )
        .unwrap()
        .value()
    };
    assert!((at(0.3) - 3.264).abs() < 0.001);
    assert!((at(1.0) - 3.929).abs() < 0.001);
    // At age 50 the maximum is 3.5 D, so a 4 D demand leaves 0.5 D of lag.
    let a50 = eye::accommodation_amplitude(50.0, 1.0).unwrap();
    let settled = eye::accommodation_response(
        InverseLength::new(4.0),
        InverseLength::new(2.0),
        Time::new(20.0),
        Time::new(0.3),
        a50,
    )
    .unwrap()
    .value();
    assert!((settled - 3.5).abs() < 1e-9);
    let blur = eye::blur_angle(Length::new(3e-3), InverseLength::new(4.0 - settled)).unwrap();
    assert!((blur - 0.0015).abs() < 1e-12);
}

#[test]
fn pupil_geometry_and_step_response() {
    let a2 = eye::pupil_area(Length::new(2e-3)).unwrap().value();
    let a8 = eye::pupil_area(Length::new(8e-3)).unwrap().value();
    assert!((a8 / a2 - 16.0).abs() < 1e-12);
    assert!((a2 * 1e6 - std::f64::consts::PI).abs() < 1e-12);
    let td = eye::retinal_illuminance(100.0, Length::new(2e-3)).unwrap();
    assert!((td - 100.0 * std::f64::consts::PI).abs() < 1e-10);
    let latent = eye::pupil_step_response(
        Length::new(6e-3),
        Length::new(2.5e-3),
        Time::new(0.2),
        Time::new(0.3),
        Time::new(0.25),
    )
    .unwrap();
    assert_eq!(latent.value(), 6e-3);
    let later = eye::pupil_step_response(
        Length::new(6e-3),
        Length::new(2.5e-3),
        Time::new(0.55),
        Time::new(0.3),
        Time::new(0.25),
    )
    .unwrap();
    let expected = 2.5e-3 - (2.5e-3 - 6.0e-3) * (-1.0_f64).exp();
    assert!((later.value() - expected).abs() < 1e-12);
}

#[test]
fn convergence_matches_card_examples() {
    let ipd = Length::new(0.063);
    let cases = [(0.25, 14.36), (0.5, 7.21), (1.0, 3.61), (6.0, 0.60)];
    for (d, deg) in cases {
        let theta = eye::convergence_angle(ipd, Length::new(d))
            .unwrap()
            .to_degrees();
        assert!((theta - deg).abs() < 0.01, "d={d}: {theta} deg");
    }
    let far = eye::convergence_angle(ipd, Length::new(f64::INFINITY)).unwrap();
    assert_eq!(far, 0.0);
    assert!(eye::convergence_angle(ipd, Length::new(0.0)).is_err());
}

#[test]
fn retinal_image_height_and_psf() {
    let h = eye::retinal_image_height(0.1, Length::new(0.017))
        .unwrap()
        .value();
    assert!((h - 0.017 * 0.1_f64.tan()).abs() < 1e-15);
    let lambda = Length::new(555e-9);
    let pupil = Length::new(3e-3);
    let on_axis = eye::psf_intensity(0.0, lambda, pupil, InverseLength::new(0.0)).unwrap();
    assert!((on_axis - 1.0).abs() < 1e-12);
    let first_zero = 1.22 * 555e-9 / 3e-3;
    let near_zero = eye::psf_intensity(first_zero, lambda, pupil, InverseLength::new(0.0)).unwrap();
    assert!(near_zero < 1e-3, "Airy zero intensity {near_zero}");
    let defocused = eye::psf_intensity(0.0, lambda, pupil, InverseLength::new(1.0)).unwrap();
    assert!(defocused < 0.8 && defocused > 0.0);
    assert!(eye::psf_intensity(f64::NAN, lambda, pupil, InverseLength::new(0.0)).is_err());
}

#[test]
fn chromatic_dispersion_matches_card() {
    let p_ref = InverseLength::new(60.0);
    let blue = eye::chromatic_power(Length::new(486.1e-9), p_ref, 1.336, 1.0)
        .unwrap()
        .value();
    let red = eye::chromatic_power(Length::new(656.3e-9), p_ref, 1.336, 1.0)
        .unwrap()
        .value();
    assert!((blue - red - 1.09).abs() < 0.01, "delta P = {}", blue - red);
    assert!(blue > red);
    let achromatic = eye::chromatic_power(Length::new(486.1e-9), p_ref, 1.336, 0.0)
        .unwrap()
        .value();
    assert!((achromatic - 60.0).abs() < 1e-12);
}

#[test]
fn scatter_kernel_and_veiling_glare() {
    let k = 0.1;
    let kernel = eye::straylight_psf_2d(k, 1.0, 2.5, 16).unwrap();
    let sum: f64 = kernel.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6, "kernel sum = {sum}");
    let image = vec![1.0_f64; 9];
    let convolved = eye::convolve_2d(&image, 3, 3, &kernel, 16).unwrap();
    // Only kernel entries whose offsets stay inside the 3x3 image contribute.
    assert_eq!(convolved.len(), 9);
    let c = eye::veiled_contrast(1.0, 0.1).unwrap();
    assert!((c - 1.0 / 1.1).abs() < 1e-12);
    assert!(eye::straylight_psf_2d(1.5, 1.0, 2.5, 4).is_err());
}

#[test]
fn floater_geometry_matches_card_example() {
    let l = Length::new(0.017);
    let d = Length::new(0.1e-3);
    let z = Length::new(3.0e-3);
    let theta = eye::floater_apparent_angle(d, z, l).unwrap().to_degrees();
    assert!((theta - 0.4093).abs() < 0.001, "theta = {theta} deg");
    let s = eye::floater_shadow_diameter(d, z, l).unwrap().value();
    assert!((s - 0.1214e-3).abs() < 1e-7, "shadow = {s}");
    let same = eye::floater_shadow_diameter(d, Length::new(0.0), l).unwrap();
    assert_eq!(same.value(), d.value());
    assert!(eye::floater_apparent_angle(d, Length::new(0.017), l).is_err());
    let blur = eye::floater_blur_diameter(Length::new(3e-3), z, l).unwrap();
    assert!((blur.value() - 3e-3 * 3.0 / 14.0).abs() < 1e-12); // similar triangles, z = 3 mm
}
