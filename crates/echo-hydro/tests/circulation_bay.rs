//! Bay seiche, tidal current, and rectangular-basin resonance tests (T-0286, PH-10-022,
//! PH-10-007).
//!
//! Independent references:
//! - Merian periods `T_n = 2 L / (n sqrt(g H))` (closed-form, hand values).
//! - Free-oscillation periods of a closed basin measured in time from a simulation whose
//!   initial state is a single cosine mode. The analytic mode periods come from
//!   `omega_{nm} = pi sqrt(g H) sqrt((n/L_x)^2 + (m/L_y)^2)`. The measurement uses zero
//!   crossings with linear interpolation, so the code under test is the time integration
//!   and not the period formula.
//! - Volume conservation of the closed basin, checked to round-off.
//!
//! Constants: g = 9.81 m s^-2 (the value quoted on the card for these tests; the planetary
//! value is `env.planet.surface_gravity`), H = 20 m, a bay of 10 km by 4 km (test values).

use std::f64::consts::PI;

use echo_core::units::{Acceleration, Length, Time};
use echo_hydro::circulation::bay::{
    ClosedBasin, RectangularBasin, merian_period, progressive_wave_current_amplitude,
};

const G: f64 = 9.81;
const H: f64 = 20.0;

/// Period from the zero crossings of a series `(t, v)`, with linear interpolation. It uses
/// the mean spacing of the crossings: `T = 2 (t_last - t_first) / (K)` for `K` half-periods.
fn period_from_record(record: &[(f64, f64)]) -> f64 {
    let mut crossings = Vec::new();
    for w in record.windows(2) {
        let (t0, v0) = w[0];
        let (t1, v1) = w[1];
        if v0 == 0.0 {
            continue;
        }
        if v0.signum() != v1.signum() && v1 != 0.0 {
            // Linear interpolation of the zero.
            let frac = v0 / (v0 - v1);
            crossings.push(t0 + frac * (t1 - t0));
        }
    }
    assert!(
        crossings.len() >= 4,
        "too few crossings: {}",
        crossings.len()
    );
    let k = (crossings.len() - 1) as f64;
    2.0 * (crossings[crossings.len() - 1] - crossings[0]) / k
}

/// Runs `basin` for `steps` steps and records `(t, eta(probe))`.
fn record_probe(solver: &mut ClosedBasin, probe: (usize, usize), steps: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(steps + 1);
    out.push((
        solver.time().value(),
        solver.elevation(probe.0, probe.1).value(),
    ));
    for _ in 0..steps {
        solver.step();
        out.push((
            solver.time().value(),
            solver.elevation(probe.0, probe.1).value(),
        ));
    }
    out
}

#[test]
fn merian_period_of_a_10_km_bay_matches_hand_value() {
    // T1 = 2 L / sqrt(g H) = 2e4 / sqrt(196.2) = 1427.8 s (card: 1.43e3 s).
    let t1 = merian_period(Length::new(1.0e4), Length::new(H), Acceleration::new(G), 1)
        .expect("valid")
        .value();
    let hand = 2.0e4 / (G * H).sqrt();
    assert!((t1 - hand).abs() / hand < 1e-12);
    assert!((t1 - 1427.8).abs() < 0.2, "T1 = {t1}");
    // Mode n has period T1 / n.
    let t2 = merian_period(Length::new(1.0e4), Length::new(H), Acceleration::new(G), 2)
        .expect("valid")
        .value();
    assert!((t2 * 2.0 - t1).abs() / t1 < 1e-14);
}

#[test]
fn tidal_current_amplitude_is_c_a_over_h() {
    // U = sqrt(g / H) a = c a / H. For a = 2 m, H = 50 m, g = 9.81: U = 0.8859 m s^-1.
    let u = progressive_wave_current_amplitude(
        Length::new(2.0),
        Length::new(50.0),
        Acceleration::new(G),
    )
    .expect("valid")
    .value();
    let c = (G * 50.0).sqrt();
    assert!((u - c * 2.0 / 50.0).abs() < 1e-12);
    assert!((u - 0.8859).abs() < 2e-4, "U = {u}");
}

#[test]
fn closed_channel_free_period_matches_merian_mode_1_and_2() {
    // 1D channel: L = 10 km, 200 cells, the probe at the wall-end cell. Initial state is the
    // mode cos(n pi x / L) at rest.
    let lx = 1.0e4;
    let basin = RectangularBasin::new(
        Length::new(lx),
        Length::new(2.0e3),
        Length::new(H),
        Acceleration::new(G),
    )
    .expect("valid");
    for n in [1_u32, 2] {
        let mut solver = ClosedBasin::new(basin, 200, 2, 0.5, |x, _y| {
            Length::new(0.1 * (f64::from(n) * PI * x.value() / lx).cos())
        })
        .expect("valid grid");
        let t_n = merian_period(Length::new(lx), Length::new(H), Acceleration::new(G), n)
            .expect("valid")
            .value();
        // Run about 4 periods of mode n.
        let dt = solver.time_step().value();
        let steps = (4.0 * t_n / dt).ceil() as usize;
        let record = record_probe(&mut solver, (0, 0), steps);
        let measured = period_from_record(&record);
        let rel = (measured - t_n).abs() / t_n;
        assert!(
            rel < 1e-3,
            "mode {n}: measured {measured} s vs Merian {t_n} s, rel {rel}"
        );
    }
}

#[test]
fn rectangular_basin_free_periods_match_the_analytic_modes() {
    // Bay 10 km x 4 km, 40 x 16 cells (250 m square). Each mode starts as the cosine shape.
    let (lx, ly) = (1.0e4, 4.0e3);
    let basin = RectangularBasin::new(
        Length::new(lx),
        Length::new(ly),
        Length::new(H),
        Acceleration::new(G),
    )
    .expect("valid");
    for &(n, m) in &[(1_u32, 0_u32), (0, 1), (1, 1), (2, 1)] {
        let shape = move |x: Length<f64>, y: Length<f64>| {
            let fx = (f64::from(n) * PI * x.value() / lx).cos();
            let fy = (f64::from(m) * PI * y.value() / ly).cos();
            Length::new(0.1 * fx * fy)
        };
        let mut solver = ClosedBasin::new(basin, 40, 16, 0.5, shape).expect("valid grid");
        let t_ana = basin.mode_period(n, m).expect("valid").value();
        let dt = solver.time_step().value();
        let steps = (6.0 * t_ana / dt).ceil() as usize;
        // Probe at the corner cell, where every mode with n, m >= 0 is non-zero.
        let record = record_probe(&mut solver, (0, 0), steps);
        let measured = period_from_record(&record);
        let rel = (measured - t_ana).abs() / t_ana;
        assert!(
            rel < 2e-3,
            "mode ({n},{m}): measured {measured} s vs analytic {t_ana} s, rel {rel}"
        );
    }
}

#[test]
fn rectangular_mode_period_error_converges_at_second_order() {
    // Halving the grid spacing (and the time step, which scales with it) must reduce the
    // period error of mode (1, 1) by about 4.
    let (lx, ly) = (1.0e4, 4.0e3);
    let basin = RectangularBasin::new(
        Length::new(lx),
        Length::new(ly),
        Length::new(H),
        Acceleration::new(G),
    )
    .expect("valid");
    let t_ana = basin.mode_period(1, 1).expect("valid").value();
    let error_at = |nx: usize, ny: usize| {
        let shape = move |x: Length<f64>, y: Length<f64>| {
            Length::new(0.1 * (PI * x.value() / lx).cos() * (PI * y.value() / ly).cos())
        };
        let mut solver = ClosedBasin::new(basin, nx, ny, 0.5, shape).expect("valid grid");
        let dt = solver.time_step().value();
        let steps = (6.0 * t_ana / dt).ceil() as usize;
        let record = record_probe(&mut solver, (0, 0), steps);
        (period_from_record(&record) - t_ana).abs()
    };
    let e_coarse = error_at(20, 8);
    let e_fine = error_at(40, 16);
    let ratio = e_coarse / e_fine;
    assert!(
        ratio > 3.0 && ratio < 5.0,
        "error ratio {ratio} (coarse {e_coarse}, fine {e_fine})"
    );
}

#[test]
fn closed_basin_conserves_volume_to_round_off() {
    // A uniform 0.2 m offset plus a mode: the total volume is 0.2 * A and must not change.
    let (lx, ly) = (1.0e4, 4.0e3);
    let basin = RectangularBasin::new(
        Length::new(lx),
        Length::new(ly),
        Length::new(H),
        Acceleration::new(G),
    )
    .expect("valid");
    let area = basin.area();
    let mut solver = ClosedBasin::new(basin, 40, 16, 0.5, move |x, y| {
        Length::new(0.2 + 0.1 * (PI * x.value() / lx).cos() * (2.0 * PI * y.value() / ly).cos())
    })
    .expect("valid grid");
    let v0 = solver.volume().value();
    assert!(
        (v0 - 0.2 * area).abs() / (0.2 * area) < 1e-12,
        "initial volume {v0}"
    );
    for _ in 0..2000 {
        solver.step();
    }
    let v1 = solver.volume().value();
    assert!(
        (v1 - v0).abs() / (0.2 * area) < 1e-12,
        "volume drift {} relative",
        (v1 - v0) / (0.2 * area)
    );
    assert!(solver.time() > Time::new(0.0));
}

#[test]
fn analytic_mode_frequency_is_consistent_with_its_period() {
    let (lx, ly) = (1.0e4, 4.0e3);
    let basin = RectangularBasin::new(
        Length::new(lx),
        Length::new(ly),
        Length::new(H),
        Acceleration::new(G),
    )
    .expect("valid");
    let w11 = basin.mode_frequency(1, 1).value();
    let expected = PI * (G * H).sqrt() * (1.0 / (lx * lx) + 1.0 / (ly * ly)).sqrt();
    assert!((w11 - expected).abs() / expected < 1e-14);
    let t = basin.mode_period(1, 1).expect("valid").value();
    assert!((t - 2.0 * PI / w11).abs() < 1e-9);
}
