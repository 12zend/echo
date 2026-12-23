//! Tests for the return-stroke current waveform and transmission-line fields.
//!
//! Terms: PH-09-025

use echo_atmos::thunderstorm::return_stroke::{
    ConstantCurrentPulse, CurrentWaveform, DoubleExponentialWaveform, ReturnStrokeModel,
};
use echo_atmos::thunderstorm::{Permittivity, ThunderstormError};
use echo_core::units::{ElectricCurrent, Length, Time, Velocity};

const EPS0: f64 = 8.854_187_818_8e-12;
const C: f64 = 299_792_458.0;

fn permittivity() -> Permittivity {
    Permittivity::new(EPS0)
}

#[test]
fn constant_current_charge_is_exact() {
    let pulse =
        ConstantCurrentPulse::new(ElectricCurrent::new(30_000.0), Time::new(100e-6)).unwrap();
    assert!((pulse.charge().value() - 3.0).abs() < 1e-12);
    let model = ReturnStrokeModel::new(
        Length::new(1_000.0),
        Velocity::new(C / 3.0),
        permittivity(),
        Velocity::new(C),
        20,
    )
    .unwrap();
    let q = model
        .charge_transferred(&pulse, Time::new(100e-6), 1000)
        .unwrap();
    assert!((q.value() - 3.0).abs() / 3.0 < 1e-9);
}

#[test]
fn double_exponential_integral_converges_to_analytic_charge() {
    let waveform = DoubleExponentialWaveform::new(
        ElectricCurrent::new(1.0e4),
        Time::new(1.0e-3),
        Time::new(1.0e-2),
    )
    .unwrap();
    let analytic = waveform.charge_to_infinity().value();
    let model = ReturnStrokeModel::new(
        Length::new(1000.0),
        Velocity::new(C / 3.0),
        permittivity(),
        Velocity::new(C),
        20,
    )
    .unwrap();
    let duration = Time::new(0.3);
    let q1 = model
        .charge_transferred(&waveform, duration, 10_000)
        .unwrap();
    let q2 = model
        .charge_transferred(&waveform, duration, 100_000)
        .unwrap();
    let e1 = (q1.value() - analytic).abs() / analytic;
    let e2 = (q2.value() - analytic).abs() / analytic;
    assert!(e2 < e1, "midpoint errors should shrink: {e1:e} -> {e2:e}");
    assert!(e2 < 1e-5, "relative charge error = {e2:e}");
    // Peak of the waveform is at t_peak = ln(tau_d/tau_r)/(1/tau_r - 1/tau_d).
    let tp = (10.0_f64).ln() / (1.0e3 - 1.0e2);
    let peak = waveform.current(Time::new(tp)).value();
    assert!(peak > 0.65e4);
    // Time derivative must match a central finite difference away from the kink.
    let t = 2.0e-3;
    let dt = 1e-9;
    let fd = (waveform.current(Time::new(t + dt)).value()
        - waveform.current(Time::new(t - dt)).value())
        / (2.0 * dt);
    let rate = waveform.current_rate(Time::new(t)).value();
    assert!((fd - rate).abs() / rate.abs() < 1e-5);
}

#[test]
fn traveling_wave_arrival_time_is_z_over_v() {
    let v = C / 3.0;
    let model = ReturnStrokeModel::new(
        Length::new(5000.0),
        Velocity::new(v),
        permittivity(),
        Velocity::new(C),
        100,
    )
    .unwrap();
    let pulse =
        ConstantCurrentPulse::new(ElectricCurrent::new(10_000.0), Time::new(10e-6)).unwrap();
    let z = Length::new(1000.0);
    let delay = z.value() / v;
    let before = model
        .current_at(&pulse, z, Time::new(delay * 0.99))
        .unwrap();
    let after = model
        .current_at(&pulse, z, Time::new(delay + 1e-6))
        .unwrap();
    assert_eq!(before.value(), 0.0);
    assert_eq!(after.value(), 10_000.0);
    assert!(matches!(
        model.current_at(&pulse, Length::new(6000.0), Time::new(0.0)),
        Err(ThunderstormError::OutOfRange { .. })
    ));
}

#[test]
fn far_radiation_field_matches_transmission_line_coefficient() {
    // Channel much longer than the current pulse travel distance, observer far
    // from the top so all channel points have nearly the same retarded time.
    let v = C / 3.0;
    let h = 20_000.0_f64;
    let d = 2_000_000.0_f64;
    let waveform = DoubleExponentialWaveform::new(
        ElectricCurrent::new(1.0e4),
        Time::new(1.0e-5),
        Time::new(2.0e-4),
    )
    .unwrap();
    let model = ReturnStrokeModel::new(
        Length::new(h),
        Velocity::new(v),
        permittivity(),
        Velocity::new(C),
        16_000,
    )
    .unwrap();
    let t_source = 1.0e-4;
    let time = Time::new(d / C + t_source);
    let f = model
        .fields_on_ground(&waveform, Length::new(d), time)
        .unwrap();
    let current = waveform.current(Time::new(t_source)).value();
    let expected = v * current / (2.0 * std::f64::consts::PI * EPS0 * C * C * d);
    let rel = (f.radiation.value().abs() - expected).abs() / expected;
    println!(
        "far radiation: got {:e} V/m, expected {expected:e} V/m, rel {rel:e}",
        f.radiation.value()
    );
    assert!(
        rel < 0.01,
        "radiation = {} V/m, expected {expected} V/m, rel = {rel:e}",
        f.radiation.value()
    );
    // Sign: positive upward current carries positive charge upward; the
    // radiation field on the ground points downward (negative z).
    assert!(f.radiation.value() < 0.0);
    // Magnetic radiation field magnitude is E/c.
    assert!(
        (f.magnetic_y.value().abs() - expected / C).abs() / (expected / C) < 0.02,
        "B_y = {}, expected {}",
        f.magnetic_y.value(),
        expected / C
    );
    // At this far distance the radiation term should dominate the total field.
    assert!(f.radiation.value().abs() > 100.0 * f.electrostatic.value().abs());
    assert!(f.radiation.value().abs() > 10.0 * f.induction.value().abs());
    assert!(
        (f.electric_z.value()
            - (f.electrostatic.value() + f.induction.value() + f.radiation.value()))
        .abs()
            < 1e-15
    );
}

#[test]
fn near_field_is_dominated_by_electrostatic_term() {
    // Slow waveform (pulse is short compared with travel along channel? here
    // v*tau_rise >> H, so current is nearly uniform along the short channel
    // near the base) close to the channel: Coulomb term dominates.
    let v = C / 3.0;
    let model = ReturnStrokeModel::new(
        Length::new(1_000.0),
        Velocity::new(v),
        permittivity(),
        Velocity::new(C),
        400,
    )
    .unwrap();
    let waveform = DoubleExponentialWaveform::new(
        ElectricCurrent::new(1.0e4),
        Time::new(1.0e-3),
        Time::new(1.0e-1),
    )
    .unwrap();
    let f = model
        .fields_on_ground(&waveform, Length::new(10.0), Time::new(5.0e-3))
        .unwrap();
    println!(
        "near field: E_electrostatic = {:e} V/m, E_radiation = {:e} V/m, ratio {:.1}",
        f.electrostatic.value(),
        f.radiation.value(),
        f.electrostatic.value().abs() / f.radiation.value().abs()
    );
    assert!(f.electrostatic.value().abs() > 10.0 * f.radiation.value().abs());
    assert!(f.electrostatic.value().abs() > 10.0 * f.induction.value().abs());
    assert!(f.electrostatic.value() < 0.0);
}

#[test]
fn fields_converge_with_quadrature_segments() {
    let v = C / 3.0;
    let waveform = DoubleExponentialWaveform::new(
        ElectricCurrent::new(1.0e4),
        Time::new(1.0e-5),
        Time::new(2.0e-4),
    )
    .unwrap();
    let d = Length::new(2000.0);
    let t = Time::new(d.value() / C + 8.0e-5);
    let make = |segments| {
        let model = ReturnStrokeModel::new(
            Length::new(3000.0),
            Velocity::new(v),
            permittivity(),
            Velocity::new(C),
            segments,
        )
        .unwrap();
        model.fields_on_ground(&waveform, d, t).unwrap()
    };
    let f1 = make(50);
    let f2 = make(200);
    let f3 = make(800);
    let d12 = (f1.electric_z.value() - f2.electric_z.value()).abs();
    let d23 = (f2.electric_z.value() - f3.electric_z.value()).abs();
    assert!(d23 < d12, "segment convergence failed: {d12:e} -> {d23:e}");
    assert!(d23 / f3.electric_z.value().abs() < 1e-3);
}

#[test]
fn return_stroke_rejects_invalid_parameters() {
    let ok_speed = Velocity::new(C / 3.0);
    assert!(matches!(
        ReturnStrokeModel::new(
            Length::new(1000.0),
            Velocity::new(C),
            permittivity(),
            Velocity::new(C),
            10
        ),
        Err(ThunderstormError::InvalidInput(_))
    ));
    assert!(matches!(
        ReturnStrokeModel::new(
            Length::new(1000.0),
            ok_speed,
            permittivity(),
            Velocity::new(C),
            0
        ),
        Err(ThunderstormError::InvalidInput(_))
    ));
    assert!(matches!(
        DoubleExponentialWaveform::new(
            ElectricCurrent::new(1.0),
            Time::new(1.0e-3),
            Time::new(1.0e-4)
        ),
        Err(ThunderstormError::InvalidInput(_))
    ));
    let model = ReturnStrokeModel::new(
        Length::new(1000.0),
        ok_speed,
        permittivity(),
        Velocity::new(C),
        10,
    )
    .unwrap();
    let w = ConstantCurrentPulse::new(ElectricCurrent::new(1.0), Time::new(1e-5)).unwrap();
    assert!(matches!(
        model.fields_on_ground(&w, Length::new(0.0), Time::new(0.0)),
        Err(ThunderstormError::InvalidInput(_))
    ));
}
