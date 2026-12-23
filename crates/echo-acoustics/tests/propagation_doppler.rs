//! Tests for the Doppler effect and moving-source wavefronts (PH-17-017).

use echo_acoustics::propagation::doppler::{
    DopplerError, MovingSource, doppler_collinear, doppler_stationary_observer_at_angle,
    received_frequency_stationary_observer, retarded_emission_time, wavefront_radius,
};
use echo_core::units::{Dimensionless, Frequency, Length, Time, Velocity};

#[test]
fn collinear_doppler_matches_card_examples() {
    let f = Frequency::new(700.0);
    let c = Velocity::new(343.2);
    // Card: approaching at 30 m/s gives 767.0 Hz.
    let approaching = doppler_collinear(f, c, Velocity::new(30.0), Velocity::new(0.0)).unwrap();
    assert!(
        (approaching.value() - 767.0).abs() < 0.1,
        "f' = {}",
        approaching.value()
    );
    // Card: receding at 30 m/s gives 643.7 Hz.
    let receding = doppler_collinear(f, c, Velocity::new(-30.0), Velocity::new(0.0)).unwrap();
    assert!(
        (receding.value() - 643.7).abs() < 0.1,
        "f' = {}",
        receding.value()
    );
    // Sign check: approaching source is higher, receding lower.
    assert!(approaching.value() > f.value());
    assert!(receding.value() < f.value());

    // Small-speed expansion f(1 + v/c) = 761.2 Hz at 30 m/s, error ~0.76 %.
    let linear = f.value() * (1.0 + 30.0 / c.value());
    assert!((linear - 761.2).abs() < 0.05, "linear {linear}");
    let rel_err = (approaching.value() - linear).abs() / approaching.value();
    assert!(
        (rel_err - 0.00764).abs() < 0.0005,
        "relative error {rel_err}"
    );

    // Observer moving toward the source raises the frequency too.
    let both = doppler_collinear(f, c, Velocity::new(20.0), Velocity::new(10.0)).unwrap();
    // Independent arithmetic: 700 * (343.2 + 10) / (343.2 - 20).
    assert!((both.value() - 700.0 * 353.2 / 323.2).abs() < 1.0e-9);

    // Source at or above sound speed is outside the T0 formula.
    assert_eq!(
        doppler_collinear(f, c, Velocity::new(343.2), Velocity::new(0.0)),
        Err(DopplerError::SourceAtOrAboveSoundSpeed)
    );
}

#[test]
fn angle_formula_recovers_collinear_and_transverse_limits() {
    let f = Frequency::new(1000.0);
    let c = Velocity::new(340.0);
    let vs = Velocity::new(34.0); // M = 0.1
    let head_on = doppler_stationary_observer_at_angle(f, c, vs, Dimensionless::new(1.0)).unwrap();
    let collinear = doppler_collinear(f, c, vs, Velocity::new(0.0)).unwrap();
    assert!((head_on.value() - collinear.value()).abs() < 1.0e-9);
    assert!((head_on.value() - 1000.0 / 0.9).abs() < 1.0e-9);
    // Transverse to the line of sight: no first-order shift.
    let transverse =
        doppler_stationary_observer_at_angle(f, c, vs, Dimensionless::new(0.0)).unwrap();
    assert!((transverse.value() - 1000.0).abs() < 1.0e-9);
}

#[test]
fn retarded_time_satisfies_the_wavefront_equation_and_gives_exact_frequency() {
    let c = Velocity::new(343.2);
    let source = MovingSource {
        initial_position: Length::new(0.0),
        velocity: Velocity::new(30.0),
    };
    let observer = Length::new(1000.0);
    for t_r in [0.5_f64, 1.0, 2.0] {
        let te = retarded_emission_time(Time::new(t_r), observer, &source, c).unwrap();
        let distance = (observer.value() - source.position_at(te).value()).abs();
        let residual = (t_r - te.value()) - distance / c.value();
        assert!(residual.abs() < 1.0e-12, "retarded residual {residual}");
        let radius = wavefront_radius(Time::new(t_r), te, c).unwrap();
        assert!((radius.value() - distance).abs() < 1.0e-9);
        // Exact received frequency from the retarded-time derivative is the
        // constant Doppler value 700 * c / (c - 30).
        let f_recv = received_frequency_stationary_observer(
            Frequency::new(700.0),
            Time::new(t_r),
            observer,
            &source,
            c,
        )
        .unwrap();
        assert!(
            (f_recv.value() - 767.0498).abs() < 1.0e-3,
            "f_recv = {}",
            f_recv.value()
        );
    }
    // Observer behind the receding source: lower frequency 643.73 Hz.
    let behind = Length::new(-500.0);
    let f_low = received_frequency_stationary_observer(
        Frequency::new(700.0),
        Time::new(1.0),
        behind,
        &source,
        c,
    )
    .unwrap();
    assert!(
        (f_low.value() - 643.7299).abs() < 1.0e-3,
        "f_low = {}",
        f_low.value()
    );
}

#[test]
fn sampled_waveform_frequency_matches_closed_form() {
    // T1 check: sample sin(2π f t_e(t_r)) at the receiver and measure the
    // frequency from rising zero crossings, independent of the closed-form T0.
    let c = Velocity::new(343.2);
    let source = MovingSource {
        initial_position: Length::new(0.0),
        velocity: Velocity::new(30.0),
    };
    let observer = Length::new(1000.0);
    let f_emit = 700.0_f64;
    let dt = 1.0 / 24_000.0;
    let n = 24_000; // 1 s of reception
    let mut prev = 0.0_f64;
    let mut first_cross = None;
    let mut last_cross = 0.0_f64;
    let mut cycles = 0usize;
    for i in 0..=n {
        let t_r = i as f64 * dt;
        let te = retarded_emission_time(Time::new(t_r), observer, &source, c).unwrap();
        let phase = 2.0 * std::f64::consts::PI * f_emit * te.value();
        let val = phase.sin();
        if i > 0 && prev <= 0.0 && val > 0.0 {
            let frac = -prev / (val - prev);
            let t_cross = (i as f64 - 1.0 + frac) * dt;
            if first_cross.is_none() {
                first_cross = Some(t_cross);
            } else {
                cycles += 1;
            }
            last_cross = t_cross;
        }
        prev = val;
    }
    let measured = cycles as f64 / (last_cross - first_cross.unwrap());
    let expected = 700.0 * c.value() / (c.value() - 30.0);
    assert!(
        (measured - expected).abs() / expected < 1.0e-3,
        "measured {measured} Hz vs expected {expected} Hz"
    );

    // Supersonic source is rejected by the subsonic retarded-time solver.
    let supersonic = MovingSource {
        initial_position: Length::new(0.0),
        velocity: Velocity::new(400.0),
    };
    assert_eq!(
        retarded_emission_time(Time::new(1.0), observer, &supersonic, c),
        Err(DopplerError::InvalidState)
    );
}

#[test]
fn moving_source_wavefront_circles_satisfy_the_retarded_relation() {
    // Exact moving-source solution: each emission at t_e creates a circle
    // centred at x_s(t_e) with radius c (t_r - t_e). Pick arbitrary rays on the
    // circle and verify the retarded solver returns the emission time.
    let c = Velocity::new(343.2);
    let source = MovingSource {
        initial_position: Length::new(-200.0),
        velocity: Velocity::new(100.0),
    };
    for te in [0.0_f64, 0.25, 0.7] {
        let center = source.position_at(Time::new(te));
        for n in [-1.0_f64, 1.0] {
            let radius = 500.0_f64;
            let t_r = te + radius / c.value();
            let x_obs = Length::new(center.value() + n * radius);
            let te_solved = retarded_emission_time(Time::new(t_r), x_obs, &source, c).unwrap();
            assert!(
                (te_solved.value() - te).abs() < 1.0e-10,
                "t_e {te}: solved {}",
                te_solved.value()
            );
        }
    }
}
