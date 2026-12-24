//! Model tests for `echo_perception::temporal_vision` (T-0390).

use echo_core::rng::Rng;
use echo_core::units::Time;
use echo_perception::temporal_vision as tv;

#[test]
fn saccade_main_sequence_and_integral() {
    let d5 = tv::saccade_duration(5.0, 21.0, 2.2).unwrap().value() * 1e3;
    let d10 = tv::saccade_duration(10.0, 21.0, 2.2).unwrap().value() * 1e3;
    let d30 = tv::saccade_duration(30.0, 21.0, 2.2).unwrap().value() * 1e3;
    assert!((d5 - 32.0).abs() < 1e-9);
    assert!((d10 - 43.0).abs() < 1e-9);
    assert!((d30 - 87.0).abs() < 1e-9);
    // Numerical integral of the velocity profile equals the amplitude.
    let duration = tv::saccade_duration(10.0, 21.0, 2.2).unwrap().value();
    let n = 2000;
    let dt = duration / n as f64;
    let mut integral = 0.0;
    for i in 0..n {
        integral += tv::saccade_velocity(10.0, duration, (i as f64 + 0.5) * dt).unwrap() * dt;
    }
    assert!((integral - 10.0).abs() < 1e-4);
    assert!((tv::saccade_position(10.0, duration, duration).unwrap() - 10.0).abs() < 1e-12);
    assert!((tv::saccade_position(10.0, duration, 0.0).unwrap()).abs() < 1e-12);
    let peak = tv::saccade_velocity(10.0, duration, 0.5 * duration).unwrap();
    assert!((peak - 1.875 * 10.0 / duration).abs() < 1e-9);
    assert!(tv::saccade_duration(-1.0, 21.0, 2.2).is_err());
}

#[test]
fn pursuit_card_example_and_slip() {
    // Card example: 20 deg/s, gain 0.95 -> eye 19, slip 1, 10 ms smear 0.010 deg.
    let slip = tv::retinal_slip(20.0, 19.0);
    assert!((slip - 1.0).abs() < 1e-12);
    assert!((slip * 0.010 - 0.010).abs() < 1e-12);
    let g = tv::pursuit_gain(20.0, 1.0, 50.0).unwrap();
    assert!((g - 1.0 / (1.0 + 0.16)).abs() < 1e-12);
    assert!(tv::pursuit_gain(20.0, 1.0, 0.0).is_err());
    assert!((tv::pursuit_eye_speed(0.0, 1.0, 50.0).unwrap()).abs() < 1e-12);
}

#[test]
fn afterimage_flicker_and_integration_match_card() {
    let tau = 0.1;
    let r1 = tv::afterimage_response(1.0, tau, tau).unwrap();
    let r2 = tv::afterimage_response(1.0, 2.0 * tau, tau).unwrap();
    assert!((r1 - (-1.0_f64).exp()).abs() < 1e-12);
    assert!((r2 - (-2.0_f64).exp()).abs() < 1e-12);
    assert!(tv::afterimage_response(1.0, -1.0, tau).is_err());
    // CFF: 10x luminance adds a Hz.
    let c1 = tv::cff_ferry_porter(1.0, 10.0, 30.0).unwrap();
    let c10 = tv::cff_ferry_porter(10.0, 10.0, 30.0).unwrap();
    assert!((c10 - c1 - 10.0).abs() < 1e-12);
    assert!((c1 - 30.0).abs() < 1e-12);
    assert!(tv::cff_ferry_porter(0.0, 10.0, 30.0).is_err());
    // Leaky integrator card numbers with tau = 50 ms.
    let r10 = tv::leaky_integrator_step(1.0, 0.010, 0.05).unwrap();
    let r40 = tv::leaky_integrator_step(1.0, 0.040, 0.05).unwrap();
    assert!((r10 - 0.1813).abs() < 1e-4);
    assert!((r40 - 0.5507).abs() < 1e-4);
    assert!((r40 / r10 - 3.04).abs() < 0.01);
    let after = tv::leaky_integrator_pulse(1.0, 0.05, 0.10, 0.05).unwrap();
    let expected = (-1.0_f64).exp() - (-2.0_f64).exp();
    assert!((after - expected).abs() < 1e-12);
    let f = tv::flicker_amplitude(1.0, 1.0, 10.0, 0.05).unwrap();
    assert!((f - 1.0 / (1.0 + (std::f64::consts::TAU * 10.0 * 0.05).powi(2)).sqrt()).abs() < 1e-12);
    assert!(tv::flicker_amplitude(1.0, 1.5, 10.0, 0.05).is_err());
}

#[test]
fn vection_motion_and_strobe_match_card() {
    let omega = tv::vection_angular_velocity(1.5, 5.0, std::f64::consts::FRAC_PI_2).unwrap();
    assert!((omega - 0.3).abs() < 1e-12);
    assert!((tv::vection_strength(1.0, 0.5, omega).unwrap() - 0.15).abs() < 1e-12);
    assert!(tv::vection_strength(1.0, 1.5, omega).is_err());
    assert!((tv::apparent_speed(2.0, 0.1).unwrap() - 20.0).abs() < 1e-12);
    assert!(tv::apparent_speed(2.0, 0.0).is_err());
    let peak = tv::motion_energy(2.0, 0.1, 20.0, 0.5).unwrap();
    assert!((peak - 1.0).abs() < 1e-12);
    assert!(tv::motion_energy(2.0, 0.1, 10.0, 0.5).unwrap() < 0.5);
    let still = tv::stroboscopic(8.0, 3.0, 24.0, 0.0).unwrap();
    assert!(still.apparent_rev_hz.abs() < 1e-12);
    assert!((still.attenuation - 1.0).abs() < 1e-12);
    let alias = tv::stroboscopic(8.0, 3.1, 24.0, 0.0).unwrap();
    assert!((alias.apparent_rev_hz - 0.1).abs() < 1e-12);
    let atten = tv::stroboscopic(8.0, 3.0, 24.0, 1.0 / 24.0)
        .unwrap()
        .attenuation;
    assert!(atten.abs() < 1e-12);
    let atten2 = tv::stroboscopic(8.0, 3.0, 24.0, 1.0 / 48.0)
        .unwrap()
        .attenuation;
    assert!((atten2 - 2.0 / std::f64::consts::PI).abs() < 1e-12);
    assert!(tv::stroboscopic(0.0, 3.0, 24.0, 0.0).is_err());
}

#[test]
fn saccadic_suppression_and_time_perception() {
    assert!((tv::saccadic_suppression(0.0, 300.0, 0.5).unwrap() - 1.0).abs() < 1e-12);
    assert!((tv::saccadic_suppression(300.0, 300.0, 0.5).unwrap() - 0.5).abs() < 1e-12);
    assert!((tv::saccadic_suppression(600.0, 300.0, 0.5).unwrap() - 0.5).abs() < 1e-12);
    assert!(tv::saccadic_suppression(100.0, 300.0, 1.5).is_err());
    assert!((tv::suppression_pulse(0.02, 0.0, 0.04, 0.5).unwrap() - 0.5).abs() < 1e-12);
    assert!((tv::suppression_pulse(0.05, 0.0, 0.04, 0.5).unwrap() - 1.0).abs() < 1e-12);
    // Scalar timing: sample SD scales with duration, CV stays near c.
    let rng = Rng::new(42, 1);
    for t in [0.5_f64, 1.0, 2.0] {
        let mut sum = 0.0;
        let mut sq = 0.0;
        let n = 4000;
        for i in 0..n {
            let v = tv::perceived_duration(Time::new(t), 0.1, rng, i)
                .unwrap()
                .value();
            sum += v;
            sq += v * v;
        }
        let mean = sum / n as f64;
        let sd = (sq / n as f64 - mean * mean).max(0.0).sqrt();
        assert!((mean - t).abs() / t < 0.02, "mean {mean} for {t}");
        assert!((sd / t - 0.1).abs() < 0.02, "cv {} for {t}", sd / t);
    }
    assert!(tv::perceived_duration(Time::new(0.0), 0.1, rng, 0).is_err());
}
