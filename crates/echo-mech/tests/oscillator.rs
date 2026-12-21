//! Tests for `echo_mech::oscillator`: agreement with the analytic solution, energy
//! boundedness over 10⁶ periods, area preservation of the step map, the numerical
//! period, and two oscillators with different stable steps on the scheduler.
//!
//! Notation: ω = sqrt(k/m), h = step, θ = ω h, Θ = arccos(1 − θ²/2). The exact discrete
//! solution from rest at x_0 = A is x_n = A cos(nΘ), v_n = −Aω (sin Θ / θ) sin(nΘ)
//! (derivation in `echo_mech::oscillator`).
//!
//! Terms: PH-03-016, PH-01-033, PH-30-023

use std::f64::consts::TAU;

use echo_core::process::Tier;
use echo_core::scheduler::Scheduler;
use echo_core::state::{FieldId, StateStore};
use echo_core::units::{Dim, Length, Mass, Time, Velocity};
use echo_mech::oscillator::{HarmonicOscillator, SpringConstant, energy, verlet_step};
use typenum::consts::{N1, P1, Z0};

type LengthDim = Dim<P1, Z0, Z0, Z0, Z0, Z0, Z0>;
type VelocityDim = Dim<P1, Z0, N1, Z0, Z0, Z0, Z0>;

/// Θ = arccos(1 − θ²/2) for θ = ω h.
fn big_theta(theta: f64) -> f64 {
    (1.0 - theta * theta / 2.0).acos()
}

/// Unit oscillator: m = 1 kg, k = 1 N/m, so ω = 1 rad/s and the period is 2π.
#[test]
fn matches_analytic_solution_after_one_and_ten_periods() {
    let (m, k) = (Mass::new(1.0), SpringConstant::new(1.0));
    let amp = 1.0;
    let steps_per_period = 64;
    let h = TAU / f64::from(steps_per_period); // ω = 1, so θ = h
    let theta = h;
    let theta_big = big_theta(theta);

    let mut x = Length::new(amp);
    let mut v = Velocity::new(0.0);
    for n in 1..=640u32 {
        (x, v) = verlet_step(x, v, Time::new(h), m, k);
        if n == 64 || n == 640 {
            let nf = f64::from(n);
            // Exact discrete solution: an independent check of the step function.
            let nb = nf * theta_big;
            assert!((x.value() - amp * nb.cos()).abs() < 1e-12, "n = {n}");
            let v_discrete = -amp * (theta_big.sin() / theta) * nb.sin();
            assert!((v.value() - v_discrete).abs() < 1e-12, "n = {n}");

            // Continuous solution x = A cos(t), v = -A sin(t), with t = n h.
            // Position: |cos a − cos b| <= |a − b|, and |a − b| = n (Θ − θ) since both
            // phases are nΘ and nθ. Θ − θ ≈ θ³/24, so the bound is ω t θ²/24 · A.
            let t = nf * theta;
            let phase = nf * (theta_big - theta);
            assert!((x.value() - amp * t.cos()).abs() <= amp * phase + 1e-12);
            // Velocity: |s sin a − sin b| <= (1 − s) + |a − b| with s = sin Θ / θ ≈ 1 − θ²/8.
            let v_bound = amp * ((1.0 - theta_big.sin() / theta) + phase);
            assert!(
                (v.value() + amp * t.sin()).abs() <= v_bound + 1e-12,
                "n = {n}"
            );
        }
    }
}

/// The energy error of velocity Verlet is bounded, with no drift.
///
/// From the exact discrete solution, `E_n / E_0 = 1 − sin²(nΘ) (1 − (sin Θ / θ)²)`. The
/// relative error therefore oscillates between 0 and `1 − (sin Θ / θ)² ≈ θ²/4`, and that
/// amplitude is reached again in every period. For 64 steps per period, θ²/4 ≈ 2.4e-3.
#[test]
fn energy_error_stays_bounded_over_a_million_periods() {
    let (m, k) = (Mass::new(1.0), SpringConstant::new(1.0));
    let steps_per_period = 64u32;
    let periods = 1_000_000u32;
    let h = Time::new(TAU / f64::from(steps_per_period));
    let theta = h.value();
    let amp_bound = 1.0 - (big_theta(theta).sin() / theta).powi(2);

    let e0 = 0.5; // ½ k A² with A = 1 m
    let mut x = Length::new(1.0);
    let mut v = Velocity::new(0.0);
    let (mut max_first, mut max_second) = (0.0f64, 0.0f64);
    for p in 0..periods {
        for _ in 0..steps_per_period {
            (x, v) = verlet_step(x, v, h, m, k);
            let rel = (energy(x, v, m, k).value() / e0 - 1.0).abs();
            if p < periods / 2 {
                max_first = max_first.max(rel);
            } else {
                max_second = max_second.max(rel);
            }
        }
    }
    // Tolerance 1e-6: about 6e7 steps of round-off (state error ~1e-8), against an amplitude of 2.4e-3.
    assert!(max_first <= amp_bound + 1e-6, "first half {max_first}");
    assert!(max_second <= amp_bound + 1e-6, "second half {max_second}");
    assert!(
        (max_first - amp_bound).abs() < 1e-6,
        "amplitude {max_first} vs {amp_bound}"
    );
    assert!(
        (max_first - max_second).abs() < 1e-6,
        "drift: {max_first} vs {max_second}"
    );
}

/// The one-step map is linear, so its Jacobian is exact from the columns
/// `f(e1) − f(0)` and `f(e2) − f(0)`. Its determinant is 1 (phase-space area preserved,
/// Liouville, PH-01-033), and its entries match the closed form.
#[test]
fn one_step_map_preserves_phase_space_area() {
    let (m, k) = (Mass::new(2.0), SpringConstant::new(4.5)); // ω² = k/m = 2.25
    let omega_sq = k.value() / m.value();
    for h in [0.1, 0.3, 1.0] {
        let map = |x: f64, v: f64| {
            let (x1, v1) = verlet_step(Length::new(x), Velocity::new(v), Time::new(h), m, k);
            (x1.value(), v1.value())
        };
        let (x0, v0) = map(0.0, 0.0);
        let (xe1, ve1) = map(1.0, 0.0);
        let (xe2, ve2) = map(0.0, 1.0);
        let j = [[xe1 - x0, xe2 - x0], [ve1 - v0, ve2 - v0]];
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        assert!((det - 1.0).abs() < 1e-12, "h = {h}: det = {det}");

        let th2 = omega_sq * h * h;
        let diag = 1.0 - th2 / 2.0;
        assert!((j[0][0] - diag).abs() < 1e-12, "h = {h}");
        assert!((j[1][1] - diag).abs() < 1e-12, "h = {h}");
        assert!((j[0][1] - h).abs() < 1e-12, "h = {h}");
        assert!(
            (j[1][0] + omega_sq * h * (1.0 - th2 / 4.0)).abs() < 1e-12,
            "h = {h}"
        );
    }
}

/// The numerical period, from linear interpolation of downward zero crossings over
/// 10 periods, agrees with 2π/ω within 1e-3. The exact discrete value gives
/// T_num/T − 1 = θ/Θ − 1 ≈ −θ²/24 ≈ −4e-4 for 64 steps per period.
#[test]
fn numerical_period_from_zero_crossings_matches_2pi_over_omega() {
    let (m, k) = (Mass::new(1.0), SpringConstant::new(1.0));
    let h = Time::new(TAU / 64.0);
    let mut x = Length::new(1.0);
    let mut v = Velocity::new(0.0);
    let mut crossings = Vec::new();
    for n in 0..640u32 {
        let (x1, v1) = verlet_step(x, v, h, m, k);
        if x.value() > 0.0 && x1.value() <= 0.0 {
            let frac = x.value() / (x.value() - x1.value());
            crossings.push((f64::from(n) + frac) * h.value());
        }
        (x, v) = (x1, v1);
    }
    assert_eq!(crossings.len(), 10);
    let span = crossings[crossings.len() - 1] - crossings[0];
    let period_num = span / (crossings.len() - 1) as f64;
    let period_exact = TAU;
    let rel = (period_num / period_exact - 1.0).abs();
    assert!(rel < 1e-3, "relative period error {rel}");
}

/// Builds an oscillator (m = 1 kg) whose stable step is `stable_s`, with 64 steps per period.
fn oscillator_with_stable_dt(name: &str, stable_s: f64) -> HarmonicOscillator {
    let period = 64.0 * stable_s;
    let omega = TAU / period;
    HarmonicOscillator::new(name, Mass::new(1.0), SpringConstant::new(omega * omega), 64)
}

/// Final `(x, v)` of an oscillator read from a store.
fn final_state(store: &StateStore, x: FieldId, v: FieldId) -> (f64, f64) {
    let xv = store.get::<LengthDim>(x).unwrap()[0].value();
    let vv = store.get::<VelocityDim>(v).unwrap()[0].value();
    (xv, vv)
}

/// Two oscillators with different stable steps (1 ms and 0.3 ms) on one store,
/// synchronised by the scheduler at Δ = 10 ms for 100 sync points.
///
/// - Substeps are `ceil(Δ / stable_dt)`: 10 for the 1 ms oscillator and 34 for the 0.3 ms one.
/// - Sync times are exactly `k Δ`.
/// - Each oscillator's trajectory is bit-identical to running it alone through the
///   scheduler, and to a direct loop of `verlet_step` with the same `dt = Δ / n`.
#[test]
fn two_oscillators_with_different_stable_steps_sync_on_the_scheduler() {
    let fast_stable = 1.0e-3;
    let slow_stable = 0.3e-3;
    let delta = 0.01;
    let n_sync = 100u32;

    let fast = oscillator_with_stable_dt("fast", fast_stable);
    let slow = oscillator_with_stable_dt("slow", slow_stable);
    assert!((fast.period().value() / 64.0 / fast_stable - 1.0).abs() < 1e-12);
    assert!((slow.period().value() / 64.0 / slow_stable - 1.0).abs() < 1e-12);
    let (fast_x, fast_v) = (fast.position_field(), fast.velocity_field());
    let (slow_x, slow_v) = (slow.position_field(), slow.velocity_field());
    // Same expression as `oscillator_with_stable_dt`, so the bits agree.
    let k_fast = {
        let w = TAU / (64.0 * fast_stable);
        SpringConstant::new(w * w)
    };
    let k_slow = {
        let w = TAU / (64.0 * slow_stable);
        SpringConstant::new(w * w)
    };

    let mut store = StateStore::new();
    fast.register(&mut store, Length::new(1.0), Velocity::new(0.0))
        .unwrap();
    slow.register(&mut store, Length::new(0.5), Velocity::new(0.2))
        .unwrap();
    let mut sched = Scheduler::new(store);
    sched.add(Box::new(fast), Tier::T1).unwrap();
    sched.add(Box::new(slow), Tier::T1).unwrap();

    let reports = sched.advance(Time::new(delta), n_sync).unwrap();
    assert_eq!(reports.len(), 100);
    for (k, r) in reports.iter().enumerate() {
        assert_eq!(r.time.value(), (k as f64 + 1.0) * delta, "sync {k}");
        assert_eq!(r.processes[0].substeps, 10, "fast, sync {k}");
        assert_eq!(r.processes[1].substeps, 34, "slow, sync {k}");
        assert_eq!(r.processes[0].budgets.len(), 1);
    }
    assert_eq!(sched.store().time().value(), 100.0 * delta);

    let (cx_fast, cv_fast) = final_state(sched.store(), fast_x, fast_v);
    let (cx_slow, cv_slow) = final_state(sched.store(), slow_x, slow_v);

    // Each oscillator alone through the scheduler: must match bit for bit.
    let alone_slow = {
        let s = oscillator_with_stable_dt("slow", slow_stable);
        let mut store = StateStore::new();
        s.register(&mut store, Length::new(0.5), Velocity::new(0.2))
            .unwrap();
        let mut sched = Scheduler::new(store);
        sched.add(Box::new(s), Tier::T1).unwrap();
        sched.advance(Time::new(delta), n_sync).unwrap();
        final_state(sched.store(), slow_x, slow_v)
    };
    assert_eq!(cx_slow.to_bits(), alone_slow.0.to_bits());
    assert_eq!(cv_slow.to_bits(), alone_slow.1.to_bits());

    // Direct loop with the same dt = Δ / n for each oscillator.
    let (m, mut x, mut v, dt) = (
        Mass::new(1.0),
        Length::new(1.0),
        Velocity::new(0.0),
        Time::new(delta / 10.0),
    );
    for _ in 0..1000 {
        (x, v) = verlet_step(x, v, dt, m, k_fast);
    }
    assert_eq!(cx_fast.to_bits(), x.value().to_bits());
    assert_eq!(cv_fast.to_bits(), v.value().to_bits());

    let (mut x, mut v, dt) = (
        Length::new(0.5),
        Velocity::new(0.2),
        Time::new(delta / 34.0),
    );
    for _ in 0..3400 {
        (x, v) = verlet_step(x, v, dt, m, k_slow);
    }
    assert_eq!(cx_slow.to_bits(), x.value().to_bits());
    assert_eq!(cv_slow.to_bits(), v.value().to_bits());
}
