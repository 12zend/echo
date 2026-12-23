//! Tests for the linear damped, forced and resonant oscillators:
//!
//! - Closed-form solutions in the underdamped, critical and overdamped regimes
//!   are compared with RK4 integration.
//! - Energy loss equals the integral of `c v^2` (Simpson quadrature).
//! - Forced steady-state amplitude and phase from RK4 are compared with the
//!   analytic response below, at and above resonance, and with the resonance
//!   peak expression. Average input power balances viscous dissipation.
//! - High damping removes the interior resonance peak.
//!
//! Terms: PH-03-017, PH-03-018, PH-03-019

use std::f64::consts::{PI, TAU};

use echo_core::units::{Force, Length, Mass, Time, Velocity};
use echo_mech::oscillation::linear::{DampingRegime, ForcedOscillator, LinearOscillator};
use echo_mech::oscillation::{AngularFrequency, DampingCoefficient};
use echo_mech::oscillator::SpringConstant;

fn oscillator(mass: f64, stiffness: f64, zeta: f64) -> LinearOscillator {
    let c = 2.0 * zeta * (stiffness * mass).sqrt();
    LinearOscillator::new(
        Mass::new(mass),
        SpringConstant::new(stiffness),
        DampingCoefficient::new(c),
    )
    .unwrap()
}

fn wrap_angle(angle: f64) -> f64 {
    let mut value = angle;
    while value > PI {
        value -= TAU;
    }
    while value <= -PI {
        value += TAU;
    }
    value
}

#[test]
fn analytic_solutions_match_numerical_integration_in_all_regimes() {
    let (m, k) = (1.2_f64, 8.0_f64);
    let omega = (k / m).sqrt();
    let (x0, v0) = (0.3_f64, -0.7_f64);
    let x_scale = x0.abs() + v0.abs() / omega;
    let v_scale = v0.abs() + omega * x0.abs();

    for zeta in [0.15_f64, 1.0, 2.0] {
        let osc = oscillator(m, k, zeta);
        match zeta {
            0.15 => assert_eq!(osc.regime(), DampingRegime::Underdamped),
            1.0 => assert_eq!(osc.regime(), DampingRegime::CriticallyDamped),
            _ => assert_eq!(osc.regime(), DampingRegime::Overdamped),
        }
        let expected_damping = zeta;
        assert!((osc.damping_ratio().value() - expected_damping).abs() < 1e-12);
        assert!((osc.omega().value() - omega).abs() < 1e-12);
        if zeta < 1.0 {
            let wd = osc.damped_frequency().unwrap().value();
            assert!((wd - omega * (1.0 - zeta * zeta).sqrt()).abs() < 1e-12);
        } else {
            assert!(osc.damped_frequency().is_none());
        }

        let t_end = 4.0_f64;
        let dt = 2.0e-4;
        let step_count = (t_end / dt).round() as usize;
        let mut x = Length::new(x0);
        let mut v = Velocity::new(v0);
        let mut t = 0.0;
        let sample_step = step_count / 4;
        for step in 0..=step_count {
            if step % sample_step == 0 {
                let (xa, va) = osc
                    .analytic_state(Length::new(x0), Velocity::new(v0), Time::new(t))
                    .unwrap();
                if step == 0 {
                    assert!((xa.value() - x0).abs() < 1e-15);
                    assert!((va.value() - v0).abs() < 1e-15);
                } else {
                    let ex = (x.value() - xa.value()).abs() / x_scale;
                    let ev = (v.value() - va.value()).abs() / v_scale;
                    assert!(
                        ex < 1e-6 && ev < 1e-6,
                        "zeta {zeta}, t {t}: ex {ex}, ev {ev}"
                    );
                }
            }
            let (x1, v1) = osc.step(x, v, Time::new(dt)).unwrap();
            x = x1;
            v = v1;
            t += dt;
            if step == step_count {
                break;
            }
        }
    }
}

#[test]
fn damped_energy_loss_equals_integral_of_c_v_squared() {
    let osc = oscillator(1.0, 4.0, 0.1);
    let (x0, v0) = (1.0_f64, 0.0_f64);
    let dt = 1.0e-3;
    let steps = 5000usize;
    let mut x = Length::new(x0);
    let mut v = Velocity::new(v0);
    let e0 = osc.energy(x, v).value();
    let mut v_samples = Vec::with_capacity(steps + 1);
    v_samples.push(v.value());
    for _ in 0..steps {
        let (x1, v1) = osc.step(x, v, Time::new(dt)).unwrap();
        x = x1;
        v = v1;
        v_samples.push(v.value());
    }
    // Composite Simpson quadrature of c ∫ v^2 dt.
    let c = osc.damping.value();
    let n = steps;
    let mut integral = v_samples[0] * v_samples[0] + v_samples[n] * v_samples[n];
    for (i, value) in v_samples.iter().enumerate().take(n).skip(1) {
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        integral += weight * value * value;
    }
    let dissipated = c * integral * dt / 3.0;
    let e_end = osc.energy(x, v).value();
    let residual = (e_end - e0 + dissipated).abs();
    assert!(dissipated > 0.0);
    assert!(
        residual / e0 < 1e-8,
        "energy residual {residual} J, E0 {e0} J"
    );
}

/// Result of measuring the steady state over one drive period after transients.
struct MeasuredResponse {
    amplitude: f64,
    phase: f64,
    average_input_power: f64,
    average_dissipated_power: f64,
}

fn measure_steady_state(forced: &ForcedOscillator, drive_frequency: f64) -> MeasuredResponse {
    let omega0 = forced.omega().value();
    let zeta = forced.damping_ratio().value();
    let period = TAU / drive_frequency;
    let steps_per_period: u32 = 512;
    let dt = period / f64::from(steps_per_period);
    let wait_seconds = 25.0 / (zeta * omega0);
    let wait_periods = (wait_seconds / period).ceil() as u32;
    let drive_freq = AngularFrequency::new(drive_frequency);
    let step_time = Time::new(dt);

    let mut x = Length::new(0.0);
    let mut v = Velocity::new(0.0);
    let mut t = 0.0;
    for _ in 0..(wait_periods * steps_per_period) {
        let (x1, v1) = forced
            .step(x, v, Time::new(t), step_time, drive_freq)
            .unwrap();
        x = x1;
        v = v1;
        t += dt;
    }
    let n = steps_per_period;
    let mut cos_coeff = 0.0;
    let mut sin_coeff = 0.0;
    let mut input_power = 0.0;
    let mut dissipated_power = 0.0;
    let f0 = forced.drive_amplitude.value();
    let c = forced.oscillator.damping.value();
    let mut x_cur = x;
    let mut v_cur = v;
    let mut t_cur = t;
    for _ in 0..n {
        let phase = drive_frequency * t_cur;
        cos_coeff += x_cur.value() * phase.cos();
        sin_coeff += x_cur.value() * phase.sin();
        input_power += f0 * phase.cos() * v_cur.value();
        dissipated_power += c * v_cur.value() * v_cur.value();
        let (x1, v1) = forced
            .step(x_cur, v_cur, Time::new(t_cur), step_time, drive_freq)
            .unwrap();
        x_cur = x1;
        v_cur = v1;
        t_cur += dt;
    }
    let scale = 2.0 / f64::from(n);
    let a = cos_coeff * scale;
    let b = sin_coeff * scale;
    MeasuredResponse {
        amplitude: (a * a + b * b).sqrt(),
        phase: b.atan2(a),
        average_input_power: input_power / f64::from(n),
        average_dissipated_power: dissipated_power / f64::from(n),
    }
}

#[test]
fn forced_amplitude_and_phase_match_analytic_on_both_sides_of_resonance() {
    let osc = oscillator(1.0, 1.0, 0.12);
    let f0 = 0.5_f64;
    let forced = ForcedOscillator::new(osc, Force::new(f0)).unwrap();
    let resonance = forced.resonance_frequency().unwrap().unwrap().value();
    assert!((resonance - (1.0_f64 - 2.0 * 0.12_f64.powi(2)).sqrt()).abs() < 1e-12);
    let peak = forced.resonance_amplitude().unwrap().unwrap().value();
    let expected_peak = (f0 / 1.0) / (2.0 * 0.12 * 1.0 * (1.0 - 0.12_f64.powi(2)).sqrt());
    assert!((peak - expected_peak).abs() / expected_peak < 1e-12);

    for drive in [0.7, resonance, 1.0, 1.35] {
        let analytic = forced.steady_state(AngularFrequency::new(drive)).unwrap();
        let measured = measure_steady_state(&forced, drive);
        let rel_amp =
            (measured.amplitude - analytic.amplitude.value()).abs() / analytic.amplitude.value();
        let phase_error = wrap_angle(measured.phase - analytic.phase.value()).abs();
        assert!(
            rel_amp < 1e-4,
            "drive {drive}: amplitude {} vs {}, rel {rel_amp}",
            measured.amplitude,
            analytic.amplitude.value()
        );
        assert!(
            phase_error < 1e-4,
            "drive {drive}: phase {} vs {}, error {phase_error}",
            measured.phase,
            analytic.phase.value()
        );
        let power_balance = (measured.average_input_power - measured.average_dissipated_power)
            .abs()
            / measured.average_input_power.abs().max(1e-12);
        assert!(
            power_balance < 1e-4,
            "drive {drive}: input {} dissipated {}, rel {power_balance}",
            measured.average_input_power,
            measured.average_dissipated_power
        );
        assert!(measured.average_input_power > 0.0);
    }

    // At the resonance frequency the measured amplitude must equal X_max.
    let measured_peak = measure_steady_state(&forced, resonance).amplitude;
    assert!(
        (measured_peak - peak).abs() / peak < 1e-4,
        "peak measured {measured_peak}, formula {peak}"
    );

    // Phase is smaller than pi/2 below resonance and larger above it.
    let below = forced
        .steady_state(AngularFrequency::new(0.8))
        .unwrap()
        .phase
        .value();
    let above = forced
        .steady_state(AngularFrequency::new(1.2))
        .unwrap()
        .phase
        .value();
    assert!(below > 0.0 && below < PI / 2.0);
    assert!(above > PI / 2.0 && above < PI);
}

#[test]
fn high_damping_has_no_interior_resonance_peak() {
    let osc = oscillator(1.0, 1.0, 0.8);
    let forced = ForcedOscillator::new(osc, Force::new(1.0)).unwrap();
    assert!(forced.resonance_frequency().unwrap().is_none());
    assert!(forced.resonance_amplitude().unwrap().is_none());
    let mut previous = f64::INFINITY;
    for step in 0..=60 {
        let drive = 0.05 * f64::from(step);
        let amplitude = forced
            .steady_state(AngularFrequency::new(drive))
            .unwrap()
            .amplitude
            .value();
        assert!(
            amplitude < previous,
            "relaxation amplitude increased at drive {drive}: {amplitude} >= {previous}"
        );
        previous = amplitude;
    }
}

#[test]
fn invalid_linear_parameters_are_rejected() {
    assert!(
        LinearOscillator::new(
            Mass::new(0.0),
            SpringConstant::new(1.0),
            DampingCoefficient::new(0.1)
        )
        .is_err()
    );
    assert!(
        LinearOscillator::new(
            Mass::new(1.0),
            SpringConstant::new(-1.0),
            DampingCoefficient::new(0.1)
        )
        .is_err()
    );
    assert!(
        LinearOscillator::new(
            Mass::new(1.0),
            SpringConstant::new(1.0),
            DampingCoefficient::new(-0.1)
        )
        .is_err()
    );
    let undamped = oscillator(1.0, 1.0, 0.0);
    let forced = ForcedOscillator::new(undamped, Force::new(1.0)).unwrap();
    assert!(forced.steady_state(AngularFrequency::new(1.0)).is_err());
    assert!(forced.resonance_amplitude().is_err());
    assert!(forced.steady_state(AngularFrequency::new(-1.0)).is_err());
}
