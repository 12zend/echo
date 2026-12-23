//! Tests for the Mach cone, normal shocks and weak-shock N-wave decay (PH-17-026).

use echo_acoustics::propagation::sonic_boom::{
    BoomError, VelocityLength, burgers_godunov_step, mach_angle, mach_cone_radius,
    n_wave_self_similar_amplitude, n_wave_self_similar_width, normal_shock_relations,
};
use echo_core::units::{Dimensionless, Length, Time, Velocity};

#[test]
fn mach_angle_matches_card_examples_and_rejects_subsonic() {
    let mu2 = mach_angle(Dimensionless::new(2.0)).unwrap();
    assert!((mu2.value().to_degrees() - 30.0).abs() < 1.0e-9);
    let mu12 = mach_angle(Dimensionless::new(1.2)).unwrap();
    // Card: M = 1.2 gives 56.44°.
    assert!(
        (mu12.value().to_degrees() - 56.4427).abs() < 0.01,
        "mu = {}",
        mu12.value().to_degrees()
    );
    assert_eq!(
        mach_angle(Dimensionless::new(1.0)),
        Err(BoomError::MachNotSupersonic)
    );
    assert_eq!(
        mach_angle(Dimensionless::new(0.8)),
        Err(BoomError::MachNotSupersonic)
    );
    // Cone radius r = d tan μ.
    let r = mach_cone_radius(Length::new(1000.0), Dimensionless::new(2.0)).unwrap();
    assert!((r.value() - 1000.0 / 3.0_f64.sqrt()).abs() < 1.0e-9);
}

#[test]
fn huygens_envelope_construction_reproduces_mach_angle() {
    // Independent geometric construction: circles emitted at times t_i from
    // x_i = V t_i expand with radius c (T - t_i). Evaluate the upper envelope
    // and compare its slope to tan μ.
    let c = 1.0_f64;
    let mach = 1.7_f64;
    let v = c * mach;
    let t_now = 10.0_f64;
    let n = 40_000usize;
    let envelope = |x: f64| -> f64 {
        let mut y_max = 0.0_f64;
        for i in 1..=n {
            // Emission times up to t_now; leave out the apex itself.
            let te = t_now * (i as f64 / n as f64);
            let dt = t_now - te;
            if dt <= 0.0 {
                continue;
            }
            let r = c * dt;
            let xi = v * te;
            let dx = x - xi;
            let y2 = r * r - dx * dx;
            if y2 > 0.0 {
                y_max = y_max.max(y2.sqrt());
            }
        }
        y_max
    };
    let mut max_err = 0.0_f64;
    let mu = (1.0 / mach).asin();
    for d in [2.0_f64, 3.0, 4.0] {
        let x = v * t_now - d;
        let y = envelope(x);
        let slope = y / d;
        max_err = max_err.max((slope - mu.tan()).abs());
    }
    assert!(
        max_err < 0.02,
        "envelope slope error {max_err} vs tan μ {}",
        mu.tan()
    );
}

#[test]
fn normal_shock_relations_match_known_m2_gamma14_values_and_conservation() {
    let shock = normal_shock_relations(Dimensionless::new(2.0), Dimensionless::new(1.4)).unwrap();
    // Standard gamma = 1.4, M = 2 table values.
    assert!((shock.pressure_ratio - 4.5).abs() < 1.0e-12);
    assert!((shock.density_ratio - 8.0 / 3.0).abs() < 1.0e-12);
    assert!((shock.temperature_ratio - 1.6875).abs() < 1.0e-12);
    assert!((shock.downstream_mach - 0.57735).abs() < 1.0e-4);

    // Independent check of mass, momentum and energy conservation across the shock.
    for mach in [1.2_f64, 2.0, 4.0] {
        let s = normal_shock_relations(Dimensionless::new(mach), Dimensionless::new(1.4)).unwrap();
        let gamma = 1.4_f64;
        let p1 = 1.0_f64;
        let rho1 = 1.0_f64;
        let c1 = (gamma * p1 / rho1).sqrt();
        let u1 = mach * c1;
        let p2 = s.pressure_ratio * p1;
        let rho2 = s.density_ratio * rho1;
        let u2 = u1 / s.density_ratio;
        // Momentum flux p + ρu².
        let mom1 = p1 + rho1 * u1 * u1;
        let mom2 = p2 + rho2 * u2 * u2;
        assert!(
            (mom1 - mom2).abs() / mom1 < 1.0e-12,
            "momentum {mom1} vs {mom2}"
        );
        // Total enthalpy ½u² + γ/(γ−1) p/ρ.
        let h1 = 0.5 * u1 * u1 + gamma / (gamma - 1.0) * p1 / rho1;
        let h2 = 0.5 * u2 * u2 + gamma / (gamma - 1.0) * p2 / rho2;
        assert!((h1 - h2).abs() / h1 < 1.0e-12, "energy {h1} vs {h2}");
        // Mass: ρ1 u1 = ρ2 u2.
        assert!((rho1 * u1 - rho2 * u2).abs() < 1.0e-12);
        // Downstream Mach from the energy relation.
        let c2 = (gamma * p2 / rho2).sqrt();
        assert!((u2 / c2 - s.downstream_mach).abs() < 1.0e-12);
        assert!(s.downstream_mach < 1.0);
        // Second law: entropy increases across a shock.
        let entropy_change =
            (gamma / (gamma - 1.0)) * (p2 / p1).ln() - (gamma / (gamma - 1.0)) * (rho2 / rho1).ln();
        assert!(entropy_change > 0.0);
    }
    assert_eq!(
        normal_shock_relations(Dimensionless::new(1.0), Dimensionless::new(1.4)),
        Err(BoomError::MachNotSupersonic)
    );
    assert_eq!(
        normal_shock_relations(Dimensionless::new(2.0), Dimensionless::new(1.0)),
        Err(BoomError::InvalidGamma)
    );
}

struct NwaveStats {
    peak: f64,
    positive_area: f64,
    width: f64,
}

fn run_n_wave(dx: f64, times: &[f64]) -> Vec<NwaveStats> {
    let half = 40.0_f64;
    let n = (2.0 * half / dx).round() as usize;
    let mut u = vec![0.0_f64; n];
    for (i, val) in u.iter_mut().enumerate() {
        let x = -half + (i as f64 + 0.5) * dx;
        if x.abs() < 1.0 {
            *val = x; // U0 = 1 m/s, L0 = 1 m
        }
    }
    let dt = 0.4 * dx; // max |u| = 1 m/s initially, decreases later
    let mut t = 0.0_f64;
    let mut out = Vec::new();
    for &target in times {
        while t < target {
            burgers_godunov_step(&mut u, Length::new(dx), Time::new(dt)).unwrap();
            t += dt;
        }
        let peak = u.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let positive_area: f64 = u.iter().filter(|v| **v > 0.0).map(|v| v * dx).sum();
        // Width from the self-similar triangular positive lobe: A = ½ width · peak.
        let width = 2.0 * positive_area / peak;
        out.push(NwaveStats {
            peak,
            positive_area,
            width,
        });
    }
    out
}

#[test]
fn burgers_n_wave_follows_self_similar_sqrt_growth_and_inverse_sqrt_decay() {
    let times = [10.0, 25.0, 50.0, 100.0];
    let coarse = run_n_wave(0.05, &times);
    let fine = run_n_wave(0.025, &times);

    // Initial positive area A0 = ½ U0 L0 = 0.5 m²/s.
    let area = VelocityLength::new(0.5);
    let mut prev_width_err = f64::INFINITY;
    let mut prev_peak_err = f64::INFINITY;
    for (idx, &t) in times.iter().enumerate() {
        let s = &fine[idx];
        // Positive-lobe area is conserved by the weak-shock solution.
        assert!(
            (s.positive_area - 0.5).abs() / 0.5 < 0.02,
            "t={t}: positive area {}",
            s.positive_area
        );
        let expected_width = n_wave_self_similar_width(area, Time::new(t))
            .unwrap()
            .value();
        let expected_peak = n_wave_self_similar_amplitude(area, Time::new(t))
            .unwrap()
            .value();
        // Width grows as sqrt(t); peak decays as 1/sqrt(t). The finite
        // initial ramp leaves an O(1/t) offset that shrinks as t grows.
        let width_err = (s.width - expected_width).abs() / expected_width;
        let peak_err = (s.peak - expected_peak).abs() / expected_peak;
        assert!(
            width_err < 0.10,
            "t={t}: width {} vs {expected_width}",
            s.width
        );
        assert!(peak_err < 0.10, "t={t}: peak {} vs {expected_peak}", s.peak);
        assert!(
            width_err < prev_width_err,
            "t={t}: width error {width_err} (prev {prev_width_err})"
        );
        assert!(
            peak_err < prev_peak_err,
            "t={t}: peak error {peak_err} (prev {prev_peak_err})"
        );
        prev_width_err = width_err;
        prev_peak_err = peak_err;
        // At t = 100 the asymptotic solution is within 2 %.
        if t >= 100.0 {
            assert!(width_err < 0.02, "t={t}: width error {width_err}");
            assert!(peak_err < 0.02, "t={t}: peak error {peak_err}");
        }
        // Grid refinement reduces the error.
        let sc = &coarse[idx];
        let coarse_width_err = (sc.width - expected_width).abs() / expected_width;
        assert!(
            width_err <= coarse_width_err + 0.005,
            "t={t}: coarse width error {coarse_width_err}, fine {width_err}"
        );
    }
    // Between t=50 and t=100 the width grows by sqrt(2) and the peak decays
    // by 1/sqrt(2).
    let sqrt2 = 2.0_f64.sqrt();
    assert!((fine[3].width / fine[2].width - sqrt2).abs() < 0.03);
    assert!((fine[3].peak / fine[2].peak - 1.0 / sqrt2).abs() < 0.02);
}

#[test]
fn burgers_step_validates_grid() {
    let mut u = vec![0.0_f64; 4];
    assert_eq!(
        burgers_godunov_step(&mut u, Length::new(0.0), Time::new(0.1)),
        Err(BoomError::InvalidGrid)
    );
    assert_eq!(
        burgers_godunov_step(&mut u, Length::new(0.1), Time::new(-0.1)),
        Err(BoomError::InvalidGrid)
    );
    let _ = Velocity::new(0.0);
}
