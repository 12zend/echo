//! Steady river profile of the stream-power erosion (T-0281, PH-13-013).
//!
//! Setting: a one-row strip of length `L` with the outlet at `x = 0` and the divide at `x = L`.
//! Uniform uplift `U` and stream-power erosion `E = K A^m S^n` with `n = 1`, `m = 1/2`.
//! The drainage area of a node at distance `x` from the outlet is `A = (L − x) w`, where `w` is
//! the cell size (the strip is one cell wide). In the steady state `U = K A^m S^n`, so the
//! profile is `z(x) = (U/K)^{1/n} w^{−m/n} [L^p − (L−x)^p] / p` with `p = 1 − m/n`, obtained by
//! integrating `S = (U/K)^{1/n} A^{−m/n}` from the outlet. No code of the model is used.
//!
//! Convergence: `A → 0` at the divide, so the slope is singular there and the discrete sum
//! converges only like `√dx` near the divide. Away from the divide (`x ≤ L/2`) the error is
//! first order. Both are checked.
//!
//! Terms: PH-13-013

use echo_core::units::{Length, Time, Velocity};
use echo_geo::landscape::{Dem, Diffusivity, Landscape, LandscapeParams};

const SECONDS_PER_YEAR: f64 = 365.25 * 86_400.0;
const STRIP_LENGTH: f64 = 10_000.0;
const M_EXP: f64 = 0.5;
const N_EXP: f64 = 1.0;
/// Uplift 1 mm per year.
const UPLIFT: f64 = 1.0e-3 / SECONDS_PER_YEAR;
/// Erodibility chosen so that the relief is tens of metres (unit s⁻¹ for m = 1/2).
const ERODIBILITY: f64 = 1.0e-11;
/// Step length: 1000 years. The implicit scheme is stable for any step.
const STEP_YEARS: f64 = 1000.0;
/// Hard limit on the number of steps; the run must reach steady state well before this.
const MAX_STEPS: usize = 20_000;

fn steady_profile(x: f64, cell: f64, uplift: f64, k: f64, m: f64, n: f64) -> f64 {
    let p = 1.0 - m / n;
    let l = STRIP_LENGTH;
    (uplift / k).powf(1.0 / n) * cell.powf(-m / n) * (l.powf(p) - (l - x).powf(p)) / p
}

/// Result of one run: errors relative to the relief `z(L)` over the whole strip and over the
/// lower half `x ≤ L/2`, the steps taken, and the largest change of one step (m).
#[derive(Clone, Copy, Debug)]
struct SteadyRun {
    full: f64,
    lower_half: f64,
    steps: usize,
    last_change: f64,
}

/// Runs the strip with `nx` nodes to steady state and compares with the analytic profile that
/// uses the area exponent `m_analytic` (the model uses `M_EXP`).
fn steady_run(nx: usize, m_analytic: f64) -> SteadyRun {
    let cell = STRIP_LENGTH / nx as f64;
    let mut dem = Dem::from_fn(nx, 1, Length::new(cell), |_, _| Length::new(0.0)).unwrap();
    dem.set_outlet(0, 0);
    let params = LandscapeParams {
        uplift: Velocity::new(UPLIFT),
        erodibility: ERODIBILITY,
        area_exponent_m: M_EXP,
        slope_exponent_n: N_EXP,
        hillslope_diffusivity: Diffusivity::new(0.0),
        transport_length: Length::new(f64::INFINITY),
    };
    let mut landscape = Landscape::new(dem, params).unwrap();
    let dt = Time::new(STEP_YEARS * SECONDS_PER_YEAR);
    let mut previous = landscape.dem().heights().to_vec();
    let mut steps = 0;
    let mut last_change = f64::INFINITY;
    while steps < MAX_STEPS {
        landscape.step(dt).unwrap();
        steps += 1;
        let now = landscape.dem().heights().to_vec();
        last_change = now
            .iter()
            .zip(&previous)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        previous = now;
        // Steady when one step changes the profile by less than 1e-9 of the uplift per step.
        if last_change < 1e-9 * UPLIFT * dt.value() {
            break;
        }
    }
    let relief = steady_profile(STRIP_LENGTH, cell, UPLIFT, ERODIBILITY, m_analytic, N_EXP);
    let (mut full, mut lower) = (0.0_f64, 0.0_f64);
    for i in 0..nx {
        let x = i as f64 * cell;
        let an = steady_profile(x, cell, UPLIFT, ERODIBILITY, m_analytic, N_EXP);
        let err = (landscape.dem().elevation(i, 0).value() - an).abs();
        full = full.max(err);
        if x <= 0.5 * STRIP_LENGTH {
            lower = lower.max(err);
        }
    }
    SteadyRun {
        full: full / relief,
        lower_half: lower / relief,
        steps,
        last_change,
    }
}

/// The steady profile matches the analytic one. Away from the divide the error is first order;
/// the full-strip error falls more slowly (order about 1/2), as the singular slope at the divide
/// predicts.
///
/// Terms: PH-13-013
#[test]
fn steady_river_profile_matches_analytic_and_converges() {
    let runs: Vec<SteadyRun> = [50, 100, 200]
        .iter()
        .map(|&nx| steady_run(nx, M_EXP))
        .collect();
    for (nx, r) in [50, 100, 200].iter().zip(&runs) {
        eprintln!(
            "nx = {nx}: full {:.4e}, lower half {:.4e}, steps {}, last change {:.3e} m",
            r.full, r.lower_half, r.steps, r.last_change
        );
    }
    for r in &runs {
        assert!(r.steps < MAX_STEPS, "not steady after {} steps", r.steps);
    }
    // Lower half: first order, and small.
    let order_lower = (runs[1].lower_half / runs[2].lower_half).log2();
    assert!(
        (0.8..1.25).contains(&order_lower),
        "lower-half order {order_lower}"
    );
    assert!(
        runs[2].lower_half < 2e-3,
        "lower-half error {}",
        runs[2].lower_half
    );
    // Whole strip: decreasing, with the divide-limited order.
    assert!(runs[2].full < runs[1].full && runs[1].full < runs[0].full);
    let order_full = (runs[1].full / runs[2].full).log2();
    assert!(
        (0.3..0.7).contains(&order_full),
        "full-strip order {order_full}"
    );
    assert!(runs[2].full < 0.03, "full-strip error {}", runs[2].full);
}

/// A wrong area exponent is detected: comparing the same run with `m = 0.4` in the analytic
/// profile gives an error far above the discretization error (the test is sensitive to `m`).
///
/// Terms: PH-13-013
#[test]
fn wrong_area_exponent_is_detected() {
    let good = steady_run(100, M_EXP);
    let wrong = steady_run(100, 0.4);
    assert!(
        wrong.lower_half > 10.0 * good.lower_half,
        "wrong m gives {}, right m gives {}",
        wrong.lower_half,
        good.lower_half
    );
}

/// The state is a function of the inputs only: two runs give bit-identical results.
///
/// Terms: PH-13-013
#[test]
fn steady_river_run_is_deterministic() {
    let a = steady_run(40, M_EXP);
    let b = steady_run(40, M_EXP);
    assert_eq!(a.full.to_bits(), b.full.to_bits());
    assert_eq!(a.lower_half.to_bits(), b.lower_half.to_bits());
}
