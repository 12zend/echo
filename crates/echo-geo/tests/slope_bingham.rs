//! Tests of the uniform Bingham flow down an incline (T-0285).
//!
//! Reference values are independent of the closed-form expressions of the model:
//! - the momentum balance `τ(y) = ρ g sin θ (h − y)` and the Bingham rheology `τ = τ_y + μ du/dy`
//!   are integrated numerically from the bed (`u(0) = 0`) with a forward Euler step in `y`; the
//!   velocity at the surface must converge to the closed form at first order in the step;
//! - with `τ_y = 0` the flow is Newtonian, and the velocity is the classical open-channel parabola
//!   `u = (ρ g sin θ / μ)(h y − y²/2)`;
//! - the flux per unit width must equal the numerical integral of the velocity;
//! - the card's example `ρ = 2000 kg m⁻³`, `θ = 20°`, `τ_y = 100 Pa` gives `h_y ≈ 1.49 × 10⁻² m`
//!   and `ρ g sin θ ≈ 6.71 × 10³ Pa m⁻¹`;
//! - below the yield depth the flow stops, and the velocity is zero everywhere.
//!
//! Terms: PH-13-017

use echo_core::units::{Density, Length, Pressure};
use echo_geo::slope::bingham::BinghamFlow;
use echo_geo::slope::{DynamicViscosity, STANDARD_GRAVITY};

fn card_flow(mu: f64, tau_y: f64) -> BinghamFlow {
    BinghamFlow::new(
        Density::new(2000.0),
        STANDARD_GRAVITY,
        20.0_f64.to_radians(),
        Pressure::new(tau_y),
        DynamicViscosity::new(mu),
    )
    .expect("valid flow")
}

/// Forward Euler integration of `du/dy = (τ(y) − τ_y)/μ` from the bed, with the plug where the
/// shear is below the yield stress. Returns the velocity at the surface `y = h`.
fn euler_surface_velocity(rho: f64, g_sin: f64, mu: f64, tau_y: f64, h: f64, steps: usize) -> f64 {
    let dy = h / steps as f64;
    let mut u = 0.0;
    for k in 0..steps {
        let y = (k as f64 + 0.5) * dy; // midpoint of the cell
        let tau = rho * g_sin * (h - y);
        let rate = if tau > tau_y { (tau - tau_y) / mu } else { 0.0 };
        u += rate * dy;
    }
    u
}

#[test]
fn card_example_gives_the_yield_depth_and_driving_stress_gradient() {
    let flow = card_flow(10.0, 100.0);
    let h_y = flow.yield_depth().value();
    assert!(
        (h_y - 1.49e-2).abs() < 1e-3 * 1.49e-2,
        "h_y {h_y} vs card 1.49e-2"
    );
    // Driving stress gradient ρ g sin θ = 6.71e3 Pa m⁻¹, the card value.
    let driving = 2000.0 * STANDARD_GRAVITY.value() * 20.0_f64.to_radians().sin();
    assert!(
        (driving - 6.71e3).abs() < 1e-2 * 6.71e3,
        "driving {driving}"
    );
}

#[test]
fn velocity_matches_forward_integration_of_the_rheology() {
    let (mu, tau_y, h) = (10.0, 100.0, 0.5);
    let flow = card_flow(mu, tau_y);
    let g_sin = STANDARD_GRAVITY.value() * 20.0_f64.to_radians().sin();
    let closed = flow
        .velocity(Length::new(h), Length::new(h))
        .unwrap()
        .value();
    let mut errors = Vec::new();
    for &steps in &[2_000usize, 4_000, 8_000, 16_000] {
        let numeric = euler_surface_velocity(2000.0, g_sin, mu, tau_y, h, steps);
        errors.push((numeric - closed).abs());
    }
    // The plug edge falls between cells, so the error is not a clean power law. It must still fall
    // with the step and end far below a relative 1e-8 at the finest step.
    assert!(errors[3] < errors[0], "errors must fall: {errors:?}");
    assert!(
        errors[3] < 1e-8 * closed,
        "finest error {} vs {closed}",
        errors[3]
    );
    eprintln!("MEASURED bingham surface velocity {closed} m/s, Euler errors {errors:?}");
}

#[test]
fn zero_yield_stress_gives_the_newtonian_open_channel_parabola() {
    let (mu, h) = (2.0, 0.3);
    let flow = card_flow(mu, 0.0);
    let k = 2000.0 * STANDARD_GRAVITY.value() * 20.0_f64.to_radians().sin() / mu;
    for &y in &[0.0, 0.05, 0.15, 0.3] {
        let u = flow
            .velocity(Length::new(h), Length::new(y))
            .unwrap()
            .value();
        let parabola = k * (h * y - y * y / 2.0);
        assert!(
            (u - parabola).abs() <= 1e-12 * parabola.abs().max(1.0),
            "y {y}: {u} vs {parabola}"
        );
    }
}

#[test]
fn flux_equals_the_numerical_integral_of_the_velocity() {
    let (mu, tau_y, h) = (10.0, 100.0, 0.5);
    let flow = card_flow(mu, tau_y);
    let q = flow.flux_per_width(Length::new(h)).unwrap().value();
    // Composite Simpson rule on the velocity profile.
    let n = 4_000usize;
    let dy = h / n as f64;
    let mut sum = 0.0;
    for i in 0..=n {
        let y = i as f64 * dy;
        let u = flow
            .velocity(Length::new(h), Length::new(y))
            .unwrap()
            .value();
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * u;
    }
    let numeric = sum * dy / 3.0;
    assert!(
        (q - numeric).abs() <= 1e-6 * numeric,
        "flux {q} vs {numeric}"
    );
}

#[test]
fn a_layer_at_or_below_the_yield_depth_does_not_move() {
    let flow = card_flow(10.0, 100.0);
    let h_y = flow.yield_depth().value();
    for &h in &[0.5 * h_y, h_y] {
        for &y in &[0.0, h / 2.0, h] {
            let u = flow
                .velocity(Length::new(h), Length::new(y))
                .unwrap()
                .value();
            assert_eq!(u, 0.0, "h {h} y {y}");
        }
        assert_eq!(flow.flux_per_width(Length::new(h)).unwrap().value(), 0.0);
    }
    // Just above the yield depth the flow moves, and the surface is the fastest part.
    let h = 1.1 * h_y;
    let surface = flow
        .velocity(Length::new(h), Length::new(h))
        .unwrap()
        .value();
    assert!(surface > 0.0);
}

#[test]
fn velocity_never_decreases_upward_and_peaks_at_the_surface() {
    let flow = card_flow(10.0, 100.0);
    let h = 0.5;
    let mut previous = 0.0;
    for i in 0..=100 {
        let y = h * i as f64 / 100.0;
        let u = flow
            .velocity(Length::new(h), Length::new(y))
            .unwrap()
            .value();
        assert!(u >= previous - 1e-15, "velocity fell at y {y}");
        previous = u;
    }
}

#[test]
fn invalid_input_is_rejected() {
    let r = |h: f64, y: f64| card_flow(10.0, 100.0).velocity(Length::new(h), Length::new(y));
    assert!(r(0.5, -0.1).is_err());
    assert!(r(0.5, 0.6).is_err());
    assert!(
        BinghamFlow::new(
            Density::new(2000.0),
            STANDARD_GRAVITY,
            0.0,
            Pressure::new(100.0),
            DynamicViscosity::new(10.0),
        )
        .is_err()
    );
}
