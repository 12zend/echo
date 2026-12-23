//! Tests for the free rotation of rigid bodies (`echo_mech::rigid::body`): the torque-free
//! symmetric top (nutation), the intermediate-axis (Jacobi) motion, the order of the integrator,
//! and conservation of energy and angular momentum.
//!
//! Analytic references, independent of the integrator:
//! - Symmetric top, `I₁ = I₂ = I_t`, `I₃`: `ω₃` is constant and the transverse components
//!   rotate with `Ω = (I₃ − I_t) ω₃ / I_t` in the body frame:
//!   `ω₁(t) = a cos Ωt − b sin Ωt`, `ω₂(t) = b cos Ωt + a sin Ωt` for `(a, b) = (ω₁(0), ω₂(0))`.
//! - Intermediate axis, `I₁ < I₂ < I₃`: `ω₁` oscillates between `±ω_m`. Eliminating `ω₂, ω₃`
//!   with `E` and `M² = |L|²` gives `ω₁'² = G(ω₁)`, `G = (ω_m² − ω₁²) β (γ + δ ω₁²)/(I₁² I₂ I₃)`
//!   with `β = I₁(I₃ − I₁)`, `δ = I₁(I₂ − I₁)`, `γ = M² − 2E I₂`, `ω_m² = (2E I₃ − M²)/β`.
//!   Substituting `ω₁ = ω_m sin φ` gives the full period
//!   `T = 4 I₁ √(I₂ I₃) / √β · ∫₀^{π/2} dφ / √(γ + δ ω_m² sin² φ)`, evaluated here by Simpson.
//!
//! Terms: PH-03-002, PH-03-009, PH-03-010, PH-03-049, PH-03-050

use echo_core::units::{Length, Mass};
use echo_mech::rigid::body::{Material, RigidBody, Shape};
use echo_mech::rigid::quat::Quat;
use echo_mech::rigid::{AngularVelocity, MomentOfInertia};

fn material() -> Material {
    Material {
        restitution: 0.0,
        mu_static: 0.0,
        mu_kinetic: 0.0,
    }
}

/// A free body with principal moments `inertia` (kg m²), spinning with `omega_body` (rad/s).
fn top(inertia: [f64; 3], omega_body: [f64; 3]) -> RigidBody {
    let shape = Shape::Sphere {
        radius: Length::new(1.0),
    };
    let mut body = RigidBody::with_inertia(
        shape,
        Mass::new(1.0),
        inertia.map(MomentOfInertia::new),
        material(),
    );
    // Identity orientation, so the world and body frames coincide at t = 0.
    body.set_state(
        [Length::new(0.0); 3],
        [echo_core::units::Velocity::new(0.0); 3],
        Quat::IDENTITY,
        omega_body.map(AngularVelocity::new),
    );
    body
}

fn omega_body(body: &RigidBody) -> [f64; 3] {
    body.angular_velocity_body().map(|w| w.value())
}

/// Integrates to `t_end` with step `h`, returning the body.
fn integrate(mut body: RigidBody, t_end: f64, h: f64) -> RigidBody {
    let steps = (t_end / h).round() as usize;
    for _ in 0..steps {
        body.advance_rotation(h);
    }
    body
}

#[test]
fn symmetric_top_body_rates_follow_the_analytic_nutation() {
    // I₁ = I₂ = 2, I₃ = 3, ω₃ = 6: Ω = (3 − 2)·6/2 = 3 rad/s, period 2π/3.
    let (i_t, i_3) = (2.0, 3.0);
    let (a, b, w3) = (0.3, 0.4, 6.0);
    let omega_sp: f64 = (i_3 - i_t) * w3 / i_t;
    assert!((omega_sp - 3.0).abs() < 1e-15);

    let h = 1e-3;
    let body0 = top([i_t, i_t, i_3], [a, b, w3]);
    let mut body = body0.clone();
    let mut t = 0.0;
    for _ in 0..3000 {
        body.advance_rotation(h);
        t += h;
        let c = (omega_sp * t).cos();
        let s = (omega_sp * t).sin();
        let w = omega_body(&body);
        assert!(
            (w[0] - (a * c - b * s)).abs() < 1e-8,
            "ω₁ at t = {t}: {}",
            w[0]
        );
        assert!(
            (w[1] - (b * c + a * s)).abs() < 1e-8,
            "ω₂ at t = {t}: {}",
            w[1]
        );
        assert!((w[2] - w3).abs() < 1e-8, "ω₃ at t = {t}: {}", w[2]);
    }
}

#[test]
fn symmetric_top_returns_after_the_nutation_period() {
    let (i_t, i_3) = (2.0, 3.0);
    let w = [0.3, 0.4, 6.0];
    let period = 2.0 * std::f64::consts::PI / 3.0; // 2π / Ω with Ω = 3 rad/s
    let h = 1e-3;
    let steps = (period / h).round() as usize;
    let h_exact = period / steps as f64;
    let body = integrate(top([i_t, i_t, i_3], w), period, h_exact);
    let after = omega_body(&body);
    for k in 0..2 {
        assert!(
            (after[k] - w[k]).abs() < 1e-6,
            "component {k}: {}",
            after[k]
        );
    }
}

#[test]
fn free_rotation_conserves_energy_and_angular_momentum() {
    // Intermediate-axis body over 20 s: E and |L| should be conserved to the integrator error.
    let body0 = top([1.0, 2.0, 3.0], [0.05, 1.0, 0.1]);
    let e0 = body0.kinetic_energy().value();
    let l0 = body0.angular_momentum().map(|x| x.value());
    let lmag0 = (l0[0] * l0[0] + l0[1] * l0[1] + l0[2] * l0[2]).sqrt();
    let body = integrate(body0, 20.0, 1e-3);
    let e1 = body.kinetic_energy().value();
    let l1 = body.angular_momentum().map(|x| x.value());
    let lmag1 = (l1[0] * l1[0] + l1[1] * l1[1] + l1[2] * l1[2]).sqrt();
    assert!(
        ((e1 - e0) / e0).abs() < 1e-9,
        "relative energy drift {}",
        (e1 - e0) / e0
    );
    assert!(
        ((lmag1 - lmag0) / lmag0).abs() < 1e-9,
        "relative |L| drift {}",
        (lmag1 - lmag0) / lmag0
    );
    // The world-frame vector is also conserved (free body, no torque).
    for k in 0..3 {
        assert!(
            (l1[k] - l0[k]).abs() < 1e-8 * lmag0,
            "L[{k}]: {} vs {}",
            l1[k],
            l0[k]
        );
    }
}

#[test]
fn integrator_is_fourth_order_in_the_step() {
    // Error at t = 1 against the symmetric-top analytic solution; halving h should divide
    // the error by about 2⁴ = 16.
    let (i_t, i_3) = (2.0, 3.0);
    let (a, b, w3) = (0.3, 0.4, 6.0);
    let om: f64 = 3.0;
    let err = |h: f64| -> f64 {
        let body = integrate(top([i_t, i_t, i_3], [a, b, w3]), 1.0, h);
        let c = (om).cos();
        let s = (om).sin();
        let w = omega_body(&body);
        ((w[0] - (a * c - b * s)).powi(2) + (w[1] - (b * c + a * s)).powi(2)).sqrt()
    };
    let e1 = err(0.02);
    let e2 = err(0.01);
    let ratio = e1 / e2;
    assert!(e2 > 0.0, "error must be nonzero to measure the order");
    assert!(
        ratio > 13.0 && ratio < 19.0,
        "order ratio {ratio} (expected about 16)"
    );
}

/// Full period of the intermediate-axis motion from the quadrature above.
fn jacobi_period(i: [f64; 3], e: f64, big_m2: f64) -> f64 {
    let (i1, i2, i3) = (i[0], i[1], i[2]);
    let beta = i1 * (i3 - i1);
    let delta = i1 * (i2 - i1);
    let gamma = big_m2 - 2.0 * e * i2;
    let omega_m2 = (2.0 * e * i3 - big_m2) / beta;
    // Simpson's rule on [0, π/2] for ∫ dφ / √(γ + δ ω_m² sin²φ).
    let n = 4000;
    let h = std::f64::consts::FRAC_PI_2 / n as f64;
    let f = |phi: f64| 1.0 / (gamma + delta * omega_m2 * phi.sin().powi(2)).sqrt();
    let mut sum = f(0.0) + f(std::f64::consts::FRAC_PI_2);
    for k in 1..n {
        let phi = k as f64 * h;
        sum += if k % 2 == 1 {
            4.0 * f(phi)
        } else {
            2.0 * f(phi)
        };
    }
    let integral = sum * h / 3.0;
    4.0 * i1 * (i2 * i3).sqrt() / beta.sqrt() * integral
}

#[test]
fn intermediate_axis_period_matches_the_jacobi_quadrature() {
    let i = [1.0, 2.0, 3.0];
    let w0 = [0.05, 1.0, 0.1];
    let e = 0.5 * (i[0] * w0[0] * w0[0] + i[1] * w0[1] * w0[1] + i[2] * w0[2] * w0[2]);
    let big_m2: f64 = (0..3).map(|k| (i[k] * w0[k]) * (i[k] * w0[k])).sum();
    let t_expected = jacobi_period(i, e, big_m2);

    // Time of each upward zero crossing of ω₁ (linear interpolation within a step).
    let h = 1e-3;
    let mut body = top(i, w0);
    let mut t = 0.0;
    let mut prev = omega_body(&body)[0];
    let mut crossings = Vec::new();
    while crossings.len() < 3 && t < 200.0 {
        body.advance_rotation(h);
        t += h;
        let now = omega_body(&body)[0];
        if prev < 0.0 && now >= 0.0 {
            let frac = -prev / (now - prev);
            crossings.push(t - h + frac * h);
        }
        prev = now;
    }
    assert!(
        crossings.len() == 3,
        "need three upward crossings, got {}",
        crossings.len()
    );
    let period_1 = crossings[1] - crossings[0];
    let period_2 = crossings[2] - crossings[1];
    let rel1 = (period_1 - t_expected).abs() / t_expected;
    let rel2 = (period_2 - t_expected).abs() / t_expected;
    assert!(
        rel1 < 1e-4,
        "period {period_1} vs quadrature {t_expected} (rel {rel1})"
    );
    assert!(
        rel2 < 1e-4,
        "period {period_2} vs quadrature {t_expected} (rel {rel2})"
    );
}
