//! Thin-film flow of a lava layer: Jeffreys (Newtonian) and Bingham (yield stress).
//!
//! The reference values are independent of the closed forms in `film.rs`: the flux and the mean
//! velocity are obtained by midpoint quadrature of the velocity profile, which is itself
//! evaluated pointwise. The Bingham flux is also compared with the Johnson-type form
//! `(G h³ / 3μ)(1 − 3ξ/2 + ξ³/2)` written out here.
//!
//! Terms: PH-13-011

use echo_core::units::{Acceleration, Density, Length, Pressure};
use echo_geo::volcanic::DynamicViscosity;
use echo_geo::volcanic::film::{
    bingham_flux_per_width, bingham_stop_thickness, bingham_velocity, jeffreys_mean_velocity,
    jeffreys_velocity,
};

const RHO: f64 = 2700.0; // kg m⁻³, test value (basalt order of magnitude)
const G: f64 = 9.81; // m s⁻², test value

/// Midpoint quadrature of a profile `u(z)` over `[0, h]` with `n` cells.
fn quad_mean(h: f64, n: usize, u: impl Fn(f64) -> f64) -> f64 {
    let dz = h / n as f64;
    (0..n).map(|i| u((i as f64 + 0.5) * dz)).sum::<f64>() * dz / h
}

fn jeffreys_u(h: f64, theta: f64, mu: f64) -> impl Fn(f64) -> f64 {
    move |z| {
        jeffreys_velocity(
            Density::new(RHO),
            Acceleration::new(G),
            Length::new(h),
            theta,
            DynamicViscosity::new(mu),
            Length::new(z),
        )
        .unwrap()
        .value()
    }
}

#[test]
fn jeffreys_mean_matches_profile_quadrature() {
    let (h, theta, mu) = (2.0, 0.1, 1.0e3);
    let closed = jeffreys_mean_velocity(
        Density::new(RHO),
        Acceleration::new(G),
        Length::new(h),
        theta,
        DynamicViscosity::new(mu),
    )
    .unwrap()
    .value();
    let quad = quad_mean(h, 20_000, jeffreys_u(h, theta, mu));
    // Midpoint quadrature of a quadratic profile is exact up to rounding; allow 1e-9.
    assert!(
        (quad - closed).abs() / closed < 1e-9,
        "quad {quad} closed {closed}"
    );
}

#[test]
fn jeffreys_mean_scales_with_h_squared_and_inverse_viscosity() {
    let mean = |h: f64, mu: f64| {
        jeffreys_mean_velocity(
            Density::new(RHO),
            Acceleration::new(G),
            Length::new(h),
            0.2,
            DynamicViscosity::new(mu),
        )
        .unwrap()
        .value()
    };
    assert!((mean(2.0, 1e3) / mean(1.0, 1e3) - 4.0).abs() < 1e-12);
    assert!((mean(1.0, 1e3) / mean(1.0, 2e3) - 2.0).abs() < 1e-12);
}

#[test]
fn jeffreys_surface_is_one_and_a_half_times_the_mean() {
    let (h, theta, mu) = (1.5, 0.3, 5.0e2);
    let surface = jeffreys_u(h, theta, mu)(h);
    let mean = quad_mean(h, 20_000, jeffreys_u(h, theta, mu));
    assert!(
        (surface / mean - 1.5).abs() < 1e-8,
        "ratio {}",
        surface / mean
    );
}

#[test]
fn jeffreys_flat_bed_does_not_move_and_slope_limit_goes_to_zero() {
    let flat = jeffreys_mean_velocity(
        Density::new(RHO),
        Acceleration::new(G),
        Length::new(1.0),
        0.0,
        DynamicViscosity::new(1e3),
    )
    .unwrap()
    .value();
    assert_eq!(flat, 0.0);
    let shallow = jeffreys_mean_velocity(
        Density::new(RHO),
        Acceleration::new(G),
        Length::new(1.0),
        1e-6,
        DynamicViscosity::new(1e3),
    )
    .unwrap()
    .value();
    // For small θ, sinθ ≈ θ: ū ≈ ρ g θ h² / (3μ) = 2700 × 9.81 × 1e-6 / 3000 ≈ 8.83e-6 m/s.
    let small_angle = RHO * G * 1e-6 / (3.0 * 1e3);
    assert!(
        (shallow - small_angle).abs() / small_angle < 1e-6,
        "shallow {shallow} vs {small_angle}"
    );
}

#[test]
fn bingham_stop_thickness_is_yield_over_driving_stress() {
    let tau_y = 2.0e3; // Pa
    let theta = 0.2;
    let hc = bingham_stop_thickness(
        Density::new(RHO),
        Acceleration::new(G),
        theta,
        Pressure::new(tau_y),
    )
    .unwrap()
    .value();
    let expected = tau_y / (RHO * G * theta.sin());
    assert!((hc - expected).abs() / expected < 1e-14);
}

#[test]
fn bingham_flux_matches_profile_quadrature_and_johnson_form() {
    let (theta, mu, tau_y): (f64, f64, f64) = (0.25, 2.0e3, 1.5e3);
    let rho = Density::new(RHO);
    let g = Acceleration::new(G);
    let tau = Pressure::new(tau_y);
    let hc = tau_y / (RHO * G * theta.sin());
    for &h in &[1.5 * hc, 2.0 * hc, 5.0 * hc] {
        let flux = bingham_flux_per_width(
            rho,
            g,
            Length::new(h),
            theta,
            DynamicViscosity::new(mu),
            tau,
        )
        .unwrap()
        .value();
        // Quadrature of the profile over the layer: q = h * mean(u).
        let u = |z: f64| {
            bingham_velocity(
                rho,
                g,
                Length::new(h),
                theta,
                DynamicViscosity::new(mu),
                tau,
                Length::new(z),
            )
            .unwrap()
            .value()
        };
        let quad_flux = quad_mean(h, 40_000, u) * h;
        // Johnson-type closed form written independently.
        let xi = hc / h;
        let big_g = RHO * G * theta.sin();
        let johnson = big_g * h.powi(3) / (3.0 * mu) * (1.0 - 1.5 * xi + 0.5 * xi.powi(3));
        assert!(
            (quad_flux - flux).abs() / flux < 1e-7,
            "h {h}: quad {quad_flux} vs {flux}"
        );
        assert!(
            (johnson - flux).abs() / flux < 1e-12,
            "h {h}: johnson {johnson} vs {flux}"
        );
    }
}

#[test]
fn bingham_flux_vanishes_at_threshold_and_grows_quadratically_just_above() {
    let (theta, mu, tau_y): (f64, f64, f64) = (0.25, 2.0e3, 1.5e3);
    let rho = Density::new(RHO);
    let g = Acceleration::new(G);
    let tau = Pressure::new(tau_y);
    let hc = tau_y / (RHO * G * theta.sin());
    let flux = |h: f64| {
        bingham_flux_per_width(
            rho,
            g,
            Length::new(h),
            theta,
            DynamicViscosity::new(mu),
            tau,
        )
        .unwrap()
        .value()
    };
    assert_eq!(flux(hc), 0.0);
    assert_eq!(flux(0.5 * hc), 0.0);
    // Near the threshold the flux goes as (h − h_c)², so doubling the excess gives ×4.
    let eps = 1e-4 * hc;
    let ratio = flux(hc + 2.0 * eps) / flux(hc + eps);
    assert!((ratio - 4.0).abs() / 4.0 < 1e-3, "ratio {ratio}");
}

#[test]
fn bingham_tends_to_jeffreys_as_yield_stress_vanishes() {
    let (theta, mu, h) = (0.25, 2.0e3, 1.2);
    let bingham = bingham_flux_per_width(
        Density::new(RHO),
        Acceleration::new(G),
        Length::new(h),
        theta,
        DynamicViscosity::new(mu),
        Pressure::new(1e-12),
    )
    .unwrap()
    .value();
    let jeffreys = jeffreys_mean_velocity(
        Density::new(RHO),
        Acceleration::new(G),
        Length::new(h),
        theta,
        DynamicViscosity::new(mu),
    )
    .unwrap()
    .value()
        * h;
    assert!((bingham - jeffreys).abs() / jeffreys < 1e-9);
}

#[test]
fn invalid_inputs_are_rejected() {
    let neg_slope = jeffreys_mean_velocity(
        Density::new(RHO),
        Acceleration::new(G),
        Length::new(1.0),
        -0.1,
        DynamicViscosity::new(1e3),
    );
    assert!(neg_slope.is_err());
    let flat_bingham = bingham_stop_thickness(
        Density::new(RHO),
        Acceleration::new(G),
        0.0,
        Pressure::new(1e3),
    );
    assert!(flat_bingham.is_err());
}
