//! Tests for pipes (standing waves), end corrections and the Helmholtz resonator
//! (PH-17-011, PH-17-012, PH-17-033).
//! The reference values are closed forms, a finite-volume eigenproblem with second-order
//! convergence, and a time integration (RK4) of the lumped neck–cavity oscillator built from
//! ρ, c, S, V, L directly.

use echo_acoustics::instruments::InstrumentError;
use echo_acoustics::instruments::tube::{
    EndKind, PipeEnds, closed_open_frequency, end_correction, fd_pipe_frequencies,
    helmholtz_effective_neck_length, helmholtz_frequency, open_open_frequency,
};
use echo_core::units::{Area, Length, Velocity, Volume};

const C_AIR: f64 = 343.2;

#[test]
fn open_open_pipe_harmonics() {
    // L = 0.5 m: f1 = c / (2L) = 343.2 Hz, f2 = 686.4 Hz.
    let c = Velocity::new(C_AIR);
    let l = Length::new(0.5);
    let f1 = open_open_frequency(c, l, 1).expect("valid").value();
    let f2 = open_open_frequency(c, l, 2).expect("valid").value();
    assert!((f1 - 343.2).abs() < 1e-9, "f1 = {f1}");
    assert!((f2 - 686.4).abs() < 1e-9, "f2 = {f2}");
    assert_eq!(open_open_frequency(c, l, 0), Err(InstrumentError::ModeZero));
}

#[test]
fn closed_open_pipe_has_only_odd_harmonics() {
    // L = 0.5 m: f1 = c / (4L) = 171.6 Hz, and the next mode is 3 f1 = 514.8 Hz.
    let c = Velocity::new(C_AIR);
    let l = Length::new(0.5);
    let f1 = closed_open_frequency(c, l, 1).expect("valid").value();
    let f2 = closed_open_frequency(c, l, 2).expect("valid").value();
    assert!((f1 - 171.6).abs() < 1e-9, "f1 = {f1}");
    assert!((f2 / f1 - 3.0).abs() < 1e-12, "ratio {}", f2 / f1);
}

#[test]
fn finite_volume_pipe_converges_second_order() {
    // Closed-closed: f_n = n c / (2L). Closed-open: f_n = (2n − 1) c / (4L).
    let c = Velocity::new(C_AIR);
    let l = Length::new(0.5);
    for (ends, exact_of) in [
        (
            PipeEnds::ClosedClosed,
            (|n: usize| n as f64 * C_AIR / (2.0 * 0.5)) as fn(usize) -> f64,
        ),
        (
            PipeEnds::ClosedOpen,
            (|n: usize| (2.0 * n as f64 - 1.0) * C_AIR / (4.0 * 0.5)) as fn(usize) -> f64,
        ),
    ] {
        // Mode numbers for the output list: closed-closed index 0 is the zero mode (skipped),
        // so output k is mode k + 1 there and mode k + 1 for closed-open as well.
        let mut errs = Vec::new();
        for cells in [50_usize, 100, 200] {
            let f = fd_pipe_frequencies(l, c, cells, ends, 3).expect("valid");
            let e = (f[2].value() - exact_of(3)).abs() / exact_of(3);
            errs.push(e);
        }
        assert!(errs[2] < 1e-3, "{ends:?}: fine error {}", errs[2]);
        let r1 = errs[0] / errs[1];
        let r2 = errs[1] / errs[2];
        assert!((3.5..4.5).contains(&r1), "{ends:?}: ratio {r1}");
        assert!((3.5..4.5).contains(&r2), "{ends:?}: ratio {r2}");
    }
}

#[test]
fn closed_closed_fd_first_modes_match_closed_form() {
    let c = Velocity::new(C_AIR);
    let l = Length::new(0.5);
    let f = fd_pipe_frequencies(l, c, 400, PipeEnds::ClosedClosed, 3).expect("valid");
    for (k, &got) in f.iter().enumerate() {
        let n = (k + 1) as f64;
        let exact = n * C_AIR / (2.0 * 0.5);
        assert!(
            (got.value() - exact).abs() / exact < 1e-4,
            "mode {n}: {} vs {exact}",
            got.value()
        );
    }
}

#[test]
fn end_corrections_have_the_right_order_and_scale() {
    // Flanged end is larger than the unflanged end; both are linear in the radius.
    let a = Length::new(0.01);
    let flanged = end_correction(EndKind::Flanged, a).value();
    let unflanged = end_correction(EndKind::Unflanged, a).value();
    assert!(flanged > unflanged);
    assert!((flanged - 0.8488e-2).abs() < 1e-5, "flanged {flanged}");
    assert!(
        (unflanged - 0.6133e-2).abs() < 1e-9,
        "unflanged {unflanged}"
    );
    let b = end_correction(EndKind::Unflanged, Length::new(0.02)).value();
    assert!((b / unflanged - 2.0).abs() < 1e-12);
}

#[test]
fn helmholtz_card_example_matches_hand_value() {
    // V = 1.00e-3 m³, neck a = 1.00 cm, L = 3.00 cm, inner end flanged, outer unflanged.
    // L_eff = 0.03 + 0.8488·0.01 + 0.6133·0.01 = 0.04461 m, f = 145 Hz (card value).
    let a = 0.01_f64;
    let s = Area::new(std::f64::consts::PI * a * a);
    let l_eff = helmholtz_effective_neck_length(
        Length::new(0.03),
        Length::new(a),
        EndKind::Flanged,
        EndKind::Unflanged,
    );
    let f = helmholtz_frequency(Velocity::new(C_AIR), Volume::new(1.0e-3), s, l_eff).value();
    assert!((f - 145.0).abs() < 0.5, "f = {f}");
}

#[test]
fn helmholtz_frequency_matches_time_integration_of_the_lumped_oscillator() {
    // Built from ρ, c, S, V, L: mass m = ρ S L_eff, stiffness k = ρ c² S² / V. The period from RK4
    // of m x'' + k x = 0 must equal the closed-form period 2π / sqrt(k/m).
    let rho = 1.204_f64; // kg/m³, air at 20 °C and 1 atm (ideal gas value; unverified source note)
    let c = C_AIR;
    let v = 1.0e-3_f64;
    let a = 0.01_f64;
    let s = std::f64::consts::PI * a * a;
    let l_eff = 0.03 + (8.0 / (3.0 * std::f64::consts::PI) + 0.6133) * a;
    let m = rho * s * l_eff;
    let k = rho * c * c * s * s / v;
    let omega_closed = (k / m).sqrt();
    // RK4 on x'' = −(k/m) x from x(0) = 1, v(0) = 0. Zero crossings give the period.
    let dt = 1.0e-6;
    let (mut x, mut vel, mut t) = (1.0_f64, 0.0_f64, 0.0_f64);
    let acc = |x: f64| -(k / m) * x;
    let mut crossings = Vec::new();
    let mut prev_x = x;
    while crossings.len() < 6 {
        let k1v = acc(x);
        let k1x = vel;
        let k2v = acc(x + 0.5 * dt * k1x);
        let k2x = vel + 0.5 * dt * k1v;
        let k3v = acc(x + 0.5 * dt * k2x);
        let k3x = vel + 0.5 * dt * k2v;
        let k4v = acc(x + dt * k3x);
        let k4x = vel + dt * k3v;
        x += dt / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        vel += dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        // Downward crossing, with the time interpolated linearly between the two steps.
        if prev_x > 0.0 && x <= 0.0 {
            crossings.push(t + dt * prev_x / (prev_x - x));
        }
        t += dt;
        prev_x = x;
    }
    // Downward zero crossings are spaced by one period.
    let period = (crossings[5] - crossings[1]) / 4.0;
    let omega_numeric = 2.0 * std::f64::consts::PI / period;
    assert!(
        (omega_numeric - omega_closed).abs() / omega_closed < 1e-5,
        "RK4 ω {omega_numeric} vs closed {omega_closed}"
    );
    // The algebraic form ω = c sqrt(S / (V L_eff)) must equal sqrt(k/m).
    let omega_formula = c * (s / (v * l_eff)).sqrt();
    assert!((omega_formula - omega_closed).abs() / omega_closed < 1e-12);
}
