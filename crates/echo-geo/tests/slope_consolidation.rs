//! Tests of the Terzaghi consolidation series (T-0285).
//!
//! Reference values are independent of the series of the model:
//! - the short-time limit `U(T) ≈ 2 √(T/π)` (the exact correction is of order `exp(−1/(4T))`, so it
//!   is negligible at `T = 0.01`);
//! - the late-time limit `1 − U(T) ≈ (8/π²) exp(−π² T / 4)` from the leading term;
//! - an explicit finite-difference solution of the diffusion equation with the same boundary
//!   conditions (free-draining top, impermeable base), averaged over the layer. Its error must
//!   fall as the grid is refined;
//! - the settlement tends to `m_v Δσ H` at infinite time, a value written here from the inputs.
//!
//! Terms: PH-13-028

use echo_core::units::{Length, Pressure, Time};
use echo_geo::slope::consolidation::{Consolidation, average_degree};
use echo_geo::slope::{AreaPerTime, Compressibility};

/// Explicit finite-difference average degree at time factor `t_factor`, with `cells` cells.
///
/// The top node is drained (`u = 0`) and the base is impermeable (zero gradient, a mirror node).
/// The initial excess pore pressure is `1`. The average is the trapezoid rule over the layer.
fn fd_average_degree(t_factor: f64, cells: usize) -> f64 {
    let dz = 1.0 / cells as f64;
    let dt = 0.4 * dz * dz; // stable for the explicit scheme with c_v = 1 (dt ≤ dz²/2)
    let steps = (t_factor / dt).round() as usize;
    let dt = t_factor / steps as f64;
    let r = dt / (dz * dz);
    let mut u = vec![1.0_f64; cells + 1];
    u[0] = 0.0;
    let mut next = u.clone();
    for _ in 0..steps {
        for i in 1..cells {
            next[i] = u[i] + r * (u[i + 1] - 2.0 * u[i] + u[i - 1]);
        }
        next[0] = 0.0;
        // Impermeable base at z = 1: the mirror node u[cells + 1] = u[cells − 1].
        next[cells] = u[cells] + r * (2.0 * u[cells - 1] - 2.0 * u[cells]);
        std::mem::swap(&mut u, &mut next);
    }
    let mut integral = 0.0;
    for (i, value) in u.iter().enumerate() {
        let weight = if i == 0 || i == cells { 0.5 } else { 1.0 };
        integral += weight * value * dz;
    }
    1.0 - integral
}

#[test]
fn short_time_degree_follows_two_root_t_over_pi() {
    for &t in &[0.005_f64, 0.01] {
        let u = average_degree(t).unwrap().value();
        let asymptote = 2.0 * (t / std::f64::consts::PI).sqrt();
        assert!(
            (u - asymptote).abs() <= 1e-6 * asymptote,
            "T {t}: U {u} vs 2√(T/π) {asymptote}"
        );
    }
}

#[test]
fn late_time_degree_approaches_one_with_the_leading_exponential() {
    for &t in &[1.0_f64, 2.0] {
        let u = average_degree(t).unwrap().value();
        let leading =
            8.0 / std::f64::consts::PI.powi(2) * (-std::f64::consts::PI.powi(2) * t / 4.0).exp();
        // The next term is exp(−9π²T/4) times 8/(9π²), far below the leading term at T ≥ 1.
        assert!(
            ((1.0 - u) - leading).abs() <= 1e-6 * leading,
            "T {t}: 1−U {} vs {leading}",
            1.0 - u
        );
    }
    assert!((average_degree(10.0).unwrap().value() - 1.0).abs() < 1e-10);
}

#[test]
fn series_matches_an_explicit_finite_difference_solution_and_converges() {
    for &t in &[0.1_f64, 0.3, 1.0] {
        let series = average_degree(t).unwrap().value();
        let coarse = (fd_average_degree(t, 100) - series).abs();
        let fine = (fd_average_degree(t, 200) - series).abs();
        eprintln!("MEASURED consolidation T {t}: FD error N=100 {coarse:e}, N=200 {fine:e}");
        assert!(
            fine < coarse,
            "refining the grid must reduce the error at T {t}"
        );
        assert!(fine < 1e-4, "T {t}: FD error {fine} at 200 cells");
    }
}

#[test]
fn settlement_tends_to_m_v_delta_sigma_h_and_scales_with_the_drainage_length() {
    let c_v = AreaPerTime::new(1.0e-7);
    let h_dr = Length::new(2.0);
    let layer = Consolidation::new(c_v, h_dr).unwrap();
    let mv = Compressibility::new(5.0e-7);
    let thickness = Length::new(4.0);
    let stress = Pressure::new(5.0e4);
    let final_settlement: f64 = mv.value() * stress.value() * thickness.value();
    assert!(
        (final_settlement - 0.1).abs() < 1e-12,
        "final {final_settlement}"
    );
    // A very long time gives the final settlement, within the series error.
    let long = layer
        .settlement(thickness, stress, mv, Time::new(1.0e12))
        .unwrap()
        .value();
    assert!((long - final_settlement).abs() < 1e-12 * final_settlement);
    // The time factor is c_v t / H_dr²: one time unit of 1 s gives T = 1e-7/4.
    let t = Time::new(1.0);
    assert!((layer.time_factor(t).value() - 1.0e-7 / 4.0).abs() < 1e-18);
    // Doubling the drainage length cuts the time factor by four at the same time.
    let slower = Consolidation::new(c_v, Length::new(4.0)).unwrap();
    assert!((layer.time_factor(t).value() / slower.time_factor(t).value() - 4.0).abs() < 1e-12);
}

#[test]
fn invalid_input_is_rejected() {
    assert!(average_degree(-0.1).is_err());
    assert!(Consolidation::new(AreaPerTime::new(0.0), Length::new(1.0)).is_err());
    let layer = Consolidation::new(AreaPerTime::new(1e-7), Length::new(1.0)).unwrap();
    assert!(layer.degree_at(Time::new(-1.0)).is_err());
}
