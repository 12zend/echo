//! Tests for LWR traffic flow and the Intelligent Driver Model (PH-19-011).
//!
//! Independent references:
//! - Rankine–Hugoniot shock speed w = ΔQ/Δρ. For v_f = 30 m/s, ρ_max = 0.15 m⁻¹,
//!   ρ_L = 0.02 and ρ_R = 0.15:
//!   w = (0 − 0.02·30·(1 − 0.02/0.15)) / (0.15 − 0.02) = −4.0 m/s.
//! - IDM uniform equilibrium: a = 0 implies
//!   s = (s_0 + v_e T) / √(1 − (v_e/v_0)^δ), solved here by bisection.

use std::f64::consts::PI;

use echo_complex::collective::traffic::{
    IdmParams, IdmRing, LwrGrid, TrafficError, godunov_flux, greenshields_speed, lwr_flux,
};
use echo_core::units::{
    Acceleration, Dimensionless, Frequency, InverseLength, Length, Time, Velocity,
};

fn lwr_density(road: &LwrGrid) -> Vec<f64> {
    road.densities().into_iter().map(|d| d.value()).collect()
}

/// Position of the rising edge (free -> jam) where density crosses the midpoint.
fn shock_position(road: &LwrGrid, mid: f64) -> f64 {
    let rho = lwr_density(road);
    let m = rho.len();
    let dx = road.cell_length().value();
    for i in 0..m {
        let j = (i + 1) % m;
        let a = rho[i];
        let b = rho[j];
        if a < mid && mid <= b {
            let f = (mid - a) / (b - a);
            return (i as f64 + 0.5) * dx + f * dx;
        }
    }
    panic!("shock edge not found");
}

#[test]
fn flux_and_godunov_values_match_hand_calculation() {
    let vf = Velocity::new(30.0);
    let jam = InverseLength::new(0.15);
    assert_eq!(
        lwr_flux(InverseLength::new(0.0), vf, jam).unwrap().value(),
        0.0
    );
    assert!(
        lwr_flux(InverseLength::new(0.15), vf, jam)
            .unwrap()
            .value()
            .abs()
            < 1e-15
    );
    // Capacity at rho_max / 2.
    let cap = lwr_flux(InverseLength::new(0.075), vf, jam).unwrap();
    assert!((cap.value() - 30.0 * 0.15 / 4.0).abs() < 1e-12);
    assert_eq!(
        greenshields_speed(InverseLength::new(0.075), vf, jam)
            .unwrap()
            .value(),
        15.0
    );
    // Upstream free (0.02) to downstream jam (0.15): the shock moves left, so
    // the interface sees the jam state and the Godunov flux is zero.
    let f1 = godunov_flux(InverseLength::new(0.02), InverseLength::new(0.15), vf, jam).unwrap();
    assert!(f1.value().abs() < 1e-15);
    // Reverse jump (jam on the left, free on the right): rarefaction reaches
    // the capacity state at the interface.
    let f2 = godunov_flux(InverseLength::new(0.15), InverseLength::new(0.02), vf, jam).unwrap();
    assert!((f2.value() - 1.125).abs() < 1e-12, "got {}", f2.value());
    // Out of range densities are rejected.
    assert_eq!(
        godunov_flux(InverseLength::new(-0.01), InverseLength::new(0.1), vf, jam),
        Err(TrafficError::DensityOutOfRange)
    );
}

#[test]
fn lwr_shock_moves_at_rankine_hugoniot_speed_and_conserves_vehicles() {
    let dx = 10.0_f64;
    let m = 200usize;
    let length = dx * m as f64;
    let vf = Velocity::new(30.0);
    let jam = InverseLength::new(0.15);
    let rho_left = 0.02_f64;
    let rho_right = 0.15_f64;
    let mid = 0.5 * (rho_left + rho_right);
    let density: Vec<InverseLength> = (0..m)
        .map(|i| {
            let x = (i as f64 + 0.5) * dx;
            if x < 0.5 * length {
                InverseLength::new(rho_left)
            } else {
                InverseLength::new(rho_right)
            }
        })
        .collect();
    let mut road = LwrGrid::new(Length::new(dx), vf, jam, density).expect("grid");
    let vehicles0 = road.total_vehicles().value();
    let p0 = shock_position(&road, mid);
    // T = 20 s with dt = 0.25 s (CFL = 30 * 0.25 / 10 = 0.75).
    let dt = Time::new(0.25);
    let steps = 80usize;
    for _ in 0..steps {
        road.step(dt).expect("step");
    }
    let p1 = shock_position(&road, mid);
    let t = dt.value() * steps as f64;
    let w = (p1 - p0) / t;
    let expected = -4.0_f64;
    let rel = (w - expected).abs() / expected.abs();
    assert!(
        rel < 0.01,
        "measured shock speed {w} m/s vs analytic {expected} m/s (rel {rel})"
    );
    assert!(p1 < p0, "shock must move backward");

    // Exact conservation of the vehicle count on a periodic ring.
    let vehicles1 = road.total_vehicles().value();
    let conservation = (vehicles1 - vehicles0).abs() / vehicles0;
    assert!(
        conservation < 1e-12,
        "vehicles {vehicles0} -> {vehicles1} (rel {conservation})"
    );
}

#[test]
fn lwr_grid_and_cfl_errors_are_reported() {
    let vf = Velocity::new(30.0);
    let jam = InverseLength::new(0.15);
    let mut road = LwrGrid::new(
        Length::new(10.0),
        vf,
        jam,
        vec![InverseLength::new(0.05); 10],
    )
    .expect("grid");
    // CFL = 30 * 0.5 / 10 = 1.5 > 1.
    let err = road.step(Time::new(0.5)).unwrap_err();
    assert!(matches!(err, TrafficError::CflExceeded { cfl } if (cfl - 1.5).abs() < 1e-12));
    // Exactly at CFL = 1 is accepted.
    assert!(road.step(Time::new(1.0 / 3.0)).is_ok());
    assert_eq!(
        LwrGrid::new(Length::new(10.0), vf, jam, vec![InverseLength::new(0.2); 4]).unwrap_err(),
        TrafficError::DensityOutOfRange
    );
    assert_eq!(
        LwrGrid::new(Length::new(10.0), vf, jam, Vec::new()).unwrap_err(),
        TrafficError::EmptyGrid
    );
}

fn idm_params() -> IdmParams {
    // Card values: v0 = 33.3 m/s (120 km/h), T = 1.5 s, s0 = 2 m,
    // a = 1 m/s², b = 1.5 m/s², l = 4.5 m, delta = 4.
    IdmParams {
        desired_speed: Velocity::new(33.3),
        time_headway: Time::new(1.5),
        min_gap: Length::new(2.0),
        max_acceleration: Acceleration::new(1.0),
        comfortable_deceleration: Acceleration::new(1.5),
        vehicle_length: Length::new(4.5),
        exponent: Dimensionless::new(4.0),
    }
}

#[test]
fn idm_acceleration_matches_closed_form() {
    let p = idm_params();
    let speed = 10.0_f64;
    let gap = 25.0_f64;
    let dv = 3.0_f64;
    let s_star = 2.0 + speed * 1.5 + speed * dv / (2.0 * (1.0 * 1.5_f64).sqrt());
    let expected = 1.0 * (1.0 - (speed / 33.3_f64).powi(4) - (s_star / gap).powi(2));
    let acc = p
        .acceleration(Velocity::new(speed), Length::new(gap), Velocity::new(dv))
        .expect("acceleration");
    assert!(
        (acc.value() - expected).abs() < 1e-12,
        "{} vs {expected}",
        acc.value()
    );

    // On an empty road (gap → ∞) at the free speed the acceleration tends to zero.
    let acc_free = p
        .acceleration(Velocity::new(33.3), Length::new(1e12), Velocity::new(0.0))
        .expect("acceleration");
    assert!(acc_free.value().abs() < 1e-12);
    // Non-positive gap and negative speed are rejected.
    assert_eq!(
        p.acceleration(Velocity::new(10.0), Length::new(0.0), Velocity::new(0.0)),
        Err(TrafficError::NonPositiveGap)
    );
    assert_eq!(
        p.acceleration(Velocity::new(-1.0), Length::new(10.0), Velocity::new(0.0)),
        Err(TrafficError::NegativeSpeed)
    );
}

/// Equilibrium speed for a given spacing, solved independently by bisection on
/// `g(v) = (s0 + v T)/sqrt(1 − (v/v0)^delta) − spacing`.
fn equilibrium_speed(p: &IdmParams, spacing: f64) -> f64 {
    let v0 = p.desired_speed.value();
    let s0 = p.min_gap.value();
    let t = p.time_headway.value();
    let delta = p.exponent.value();
    let residual = |v: f64| (s0 + v * t) / (1.0 - (v / v0).powf(delta)).sqrt() - spacing;
    // The residual is increasing on (0, v0); bracket [0, v0 * (1 - 1e-9)].
    let mut lo = 0.0_f64;
    let mut hi = v0 * (1.0 - 1e-9);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if residual(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn idm_ring_relaxes_to_equilibrium_gap_and_speed() {
    let p = idm_params();
    let n = 12usize;
    let spacing = 20.0_f64;
    let pitch = spacing + p.vehicle_length.value();
    let length = pitch * n as f64;
    let v_eq = equilibrium_speed(&p, spacing);

    // Non-uniform initial state: sinusoidal gap and speed perturbations, with
    // the input order shuffled (the ring sorts by position).
    let mut positions = Vec::with_capacity(n);
    let mut speeds = Vec::with_capacity(n);
    for i in 0..n {
        let phase = 2.0 * PI * i as f64 / n as f64;
        let x = (i as f64 * pitch + 2.5 * phase.sin()).rem_euclid(length);
        let v = v_eq + 1.5 * phase.cos();
        positions.push(Length::new(x));
        speeds.push(Velocity::new(v));
    }
    positions.reverse();
    speeds.reverse();
    let mut ring = IdmRing::new(p, Length::new(length), positions, speeds).expect("ring");
    assert_eq!(ring.vehicles(), n);

    let dt = Time::new(0.05);
    let mut min_gap_seen = f64::INFINITY;
    // Relax for 400 s.
    for _ in 0..8000 {
        ring.step(dt).expect("step (no collision)");
        min_gap_seen = min_gap_seen.min(ring.min_gap().value());
        assert_eq!(ring.vehicles(), n);
    }
    assert!(min_gap_seen > 0.0);

    let gaps = ring.gaps();
    let speeds_out = ring.speeds();
    // Vehicle count and road geometry are conserved.
    assert_eq!(gaps.len(), n);
    let total: f64 =
        gaps.iter().map(|g| g.value()).sum::<f64>() + n as f64 * p.vehicle_length.value();
    assert!((total - length).abs() < 1e-9);

    // Equilibrium gap prediction: every gap equals the ring spacing.
    let max_gap_err = gaps
        .iter()
        .map(|g| (g.value() - spacing).abs() / spacing)
        .fold(0.0_f64, f64::max);
    assert!(
        max_gap_err < 0.01,
        "gap error {max_gap_err} (gaps: {:?})",
        gaps.iter().map(|g| g.value()).collect::<Vec<_>>()
    );
    // Equilibrium speed prediction from the independent algebraic root.
    let mean_speed = speeds_out.iter().map(|v| v.value()).sum::<f64>() / n as f64;
    let speed_err = (mean_speed - v_eq).abs() / v_eq;
    assert!(
        speed_err < 0.01,
        "mean speed {mean_speed} vs equilibrium {v_eq} (rel {speed_err})"
    );
    // All vehicles are on the road.
    for x in ring.positions() {
        assert!(x.value() >= 0.0 && x.value() < length);
    }
}

#[test]
fn idm_ring_reports_invalid_initial_state() {
    let p = idm_params();
    // One vehicle has no leader.
    assert_eq!(
        IdmRing::new(
            p,
            Length::new(100.0),
            vec![Length::new(10.0)],
            vec![Velocity::new(5.0)]
        )
        .unwrap_err(),
        TrafficError::TooFewVehicles
    );
    // Overlapping vehicles (gap <= 0).
    assert_eq!(
        IdmRing::new(
            p,
            Length::new(100.0),
            vec![Length::new(10.0), Length::new(13.0)],
            vec![Velocity::new(5.0), Velocity::new(5.0)]
        )
        .unwrap_err(),
        TrafficError::NonPositiveGap
    );
    // Frequency type is exercised at the LWR interface.
    let f = Frequency::new(
        lwr_flux(
            InverseLength::new(0.05),
            Velocity::new(30.0),
            InverseLength::new(0.15),
        )
        .unwrap()
        .value(),
    );
    assert!(f.value() > 0.0);
}
