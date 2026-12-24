//! Thermoacoustic amplification and the Rayleigh criterion (PH-06-059).

use echo_core::units::{Frequency, Pressure, Time};
use echo_thermo::equilibrium::thermoacoustic::ThermoacousticMode;

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn oscillator_matches_analytic_waveform_and_growth_rate() {
    let frequency = 200.0;
    let damping = 50.0;
    let coupling = 120.0;
    let p0 = 1.0;
    let model = ThermoacousticMode::new(
        Frequency::new(frequency),
        damping,
        coupling,
        1.0,
        Pressure::new(p0),
    )
    .expect("model");
    let omega = 2.0 * std::f64::consts::PI * frequency;
    let lambda = model.growth_rate();
    assert!(rel(lambda, (coupling - 2.0 * damping) / 2.0) < 1e-12);
    let omega_d = (omega * omega - lambda * lambda).sqrt();
    let dt = 1.0 / (frequency * 200.0);
    let steps = 1600;
    let run = model.simulate(Time::new(dt), steps).expect("run");
    let t_end = steps as f64 * dt;
    let p_expected = p0
        * (lambda * t_end).exp()
        * ((omega_d * t_end).cos() - (lambda / omega_d) * (omega_d * t_end).sin());
    let last = run.samples.last().expect("sample");
    assert!(rel(last.pressure.value(), p_expected) < 1e-4);
    // Rayleigh integral over the model trajectory is positive and matches g int p^2 dt.
    let mut rayleigh = 0.0;
    for pair in run.samples.windows(2) {
        rayleigh += 0.5
            * (pair[0].pressure.value() * pair[0].heat_release
                + pair[1].pressure.value() * pair[1].heat_release)
            * dt;
    }
    let g = coupling;
    let mut p2_int = 0.0;
    for pair in run.samples.windows(2) {
        let p1 = pair[0].pressure.value();
        let p2 = pair[1].pressure.value();
        p2_int += 0.5 * (p1 * p1 + p2 * p2) * dt;
    }
    assert!(rayleigh > 0.0);
    assert!(rel(rayleigh, g * p2_int) < 1e-3);
    // Energy grows when g > 2 beta.
    let e0 = 0.5 * omega * omega * p0 * p0;
    let e_end = 0.5
        * (last.pressure_rate * last.pressure_rate + omega * omega * last.pressure.value().powi(2));
    assert!(e_end > e0);
    // A weak drive decays (drive_scale = 0.2 -> g = 24 < 2 beta = 100).
    let weak = ThermoacousticMode::new(
        Frequency::new(frequency),
        damping,
        coupling,
        0.2,
        Pressure::new(p0),
    )
    .expect("weak");
    assert!(weak.growth_rate() < 0.0);
    let weak_run = weak.simulate(Time::new(dt), steps).expect("run");
    let weak_last = weak_run.samples.last().expect("sample");
    let weak_lambda = weak.growth_rate();
    let weak_od = (omega * omega - weak_lambda * weak_lambda).sqrt();
    let weak_expected = p0
        * (weak_lambda * t_end).exp()
        * ((weak_od * t_end).cos() - (weak_lambda / weak_od) * (weak_od * t_end).sin());
    assert!(rel(weak_last.pressure.value(), weak_expected) < 1e-4);
    assert!(weak_last.pressure.value().abs() < p0);
}

#[test]
fn invalid_thermoacoustic_inputs_are_rejected() {
    assert!(
        ThermoacousticMode::new(Frequency::new(0.0), 50.0, 120.0, 1.0, Pressure::new(1.0),)
            .is_err()
    );
    assert!(
        ThermoacousticMode::new(Frequency::new(200.0), 50.0, 120.0, -1.0, Pressure::new(1.0),)
            .is_err()
    );
    let model =
        ThermoacousticMode::new(Frequency::new(200.0), 50.0, 120.0, 1.0, Pressure::new(1.0))
            .expect("model");
    assert!(model.simulate(Time::new(0.0), 10).is_err());
    assert!(model.simulate(Time::new(1e-5), 0).is_err());
}
