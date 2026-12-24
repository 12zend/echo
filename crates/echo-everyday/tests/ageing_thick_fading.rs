//! Tests of the thick-layer fading closed form (PH-27-018).
//!
//! The model: `∂c/∂t = −κ (I/I₀) c`, `∂I/∂z = −α₀ (c/c₀) I`, `c(z,0) = c₀`, `I(0,t) = I₀`.
//! The closed form under test is `c/c₀ = 1/(1 + e^{−α₀z}(e^{κt} − 1))`,
//! `I/I₀ = 1/(1 + e^{−κt}(e^{α₀z} − 1))`. The independent reference below integrates the
//! same equations on a depth grid (exact exponential attenuation per cell, RK4 in time)
//! without using the closed form.

use echo_core::units::{Frequency, InverseLength, Length, Time};
use echo_everyday::ageing::fading::{
    front_position, front_speed, thick_layer_concentration, thick_layer_intensity,
};

/// Independent numerical solution on `n + 1` depth nodes over `[0, depth]`, for
/// `t_end` seconds with `steps` RK4 steps. Returns the concentration c/c₀ at the nodes.
fn numerical_profile(
    kappa: f64,
    alpha0: f64,
    depth: f64,
    n: usize,
    t_end: f64,
    steps: usize,
) -> Vec<f64> {
    let dz = depth / n as f64;
    // Intensity from the surface: I_j = I_{j−1} exp(−α₀ Δz (c_{j−1} + c_j) / 2).
    let rhs = |c: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; c.len()];
        let mut intensity = 1.0;
        out[0] = -kappa * intensity * c[0];
        for j in 1..c.len() {
            intensity *= (-alpha0 * dz * 0.5 * (c[j - 1] + c[j])).exp();
            out[j] = -kappa * intensity * c[j];
        }
        out
    };
    let dt = t_end / steps as f64;
    let mut c = vec![1.0; n + 1];
    for _ in 0..steps {
        let k1 = rhs(&c);
        let c2: Vec<f64> = c.iter().zip(&k1).map(|(a, k)| a + 0.5 * dt * k).collect();
        let k2 = rhs(&c2);
        let c3: Vec<f64> = c.iter().zip(&k2).map(|(a, k)| a + 0.5 * dt * k).collect();
        let k3 = rhs(&c3);
        let c4: Vec<f64> = c.iter().zip(&k3).map(|(a, k)| a + dt * k).collect();
        let k4 = rhs(&c4);
        for j in 0..c.len() {
            c[j] += dt / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
        }
    }
    c
}

fn kappa() -> Frequency {
    Frequency::new(1.0)
}

fn alpha0() -> InverseLength {
    InverseLength::new(2.0)
}

/// At the surface the closed form gives e^{−κt} (the thin-layer first-order law),
/// and the numerical reference gives the same value at node 0 exactly.
#[test]
fn surface_value_is_first_order_in_time() {
    let t = 1.7;
    let c0 = thick_layer_concentration(kappa(), alpha0(), Length::new(0.0), Time::new(t))
        .unwrap()
        .value();
    assert!(((c0 - (-t).exp()) / (-t).exp()).abs() < 1e-14);
    let num = numerical_profile(1.0, 2.0, 4.0, 400, t, 300);
    // RK4 with 300 steps: truncation error about 1e-11 at this time.
    assert!(((num[0] - c0) / c0).abs() < 1e-9, "{} vs {c0}", num[0]);
}

/// Thin-layer limit `α₀ z → 0`: the dye everywhere follows e^{−κt}.
#[test]
fn thin_layer_limit_gives_exponential_fading() {
    let t = 2.5;
    let z = Length::new(1.0e-9);
    let c = thick_layer_concentration(kappa(), InverseLength::new(2.0), z, Time::new(t))
        .unwrap()
        .value();
    assert!(((c - (-t).exp()) / (-t).exp()).abs() < 1e-8, "{c}");
    let i = thick_layer_intensity(kappa(), InverseLength::new(2.0), z, Time::new(t))
        .unwrap()
        .value();
    assert!((i - 1.0).abs() < 1e-8);
}

/// Substitution check: the closed forms satisfy both PDEs, with the partial derivatives
/// taken by central differences at an interior point.
#[test]
fn closed_forms_satisfy_both_equations() {
    let k = 1.1;
    let a = 2.3;
    let z0 = 0.7;
    let t0 = 1.3;
    let h = 1.0e-5;
    let c = |z: f64, t: f64| {
        thick_layer_concentration(
            Frequency::new(k),
            InverseLength::new(a),
            Length::new(z),
            Time::new(t),
        )
        .unwrap()
        .value()
    };
    let v = |z: f64, t: f64| {
        thick_layer_intensity(
            Frequency::new(k),
            InverseLength::new(a),
            Length::new(z),
            Time::new(t),
        )
        .unwrap()
        .value()
    };
    let dc_dt = (c(z0, t0 + h) - c(z0, t0 - h)) / (2.0 * h);
    let dv_dz = (v(z0 + h, t0) - v(z0 - h, t0)) / (2.0 * h);
    let u = c(z0, t0);
    let w = v(z0, t0);
    // ∂c/∂t = −κ (I/I₀) c and ∂I/∂z = −α₀ (c/c₀) I
    assert!(
        ((dc_dt + k * w * u) / (k * w * u)).abs() < 1e-7,
        "dc/dt residual"
    );
    assert!(
        ((dv_dz + a * u * w) / (a * u * w)).abs() < 1e-7,
        "dI/dz residual"
    );
}

/// The closed form agrees with the independent depth-resolved numerical solution
/// everywhere on the grid, and the error falls at second order in the depth step.
#[test]
fn closed_form_matches_numerical_depth_solution_at_second_order() {
    let depth = 4.0;
    let t_end = 3.0;
    let steps = 300;
    let err = |n: usize| -> f64 {
        let num = numerical_profile(1.0, 2.0, depth, n, t_end, steps);
        let dz = depth / n as f64;
        num.iter()
            .enumerate()
            .map(|(j, &cn)| {
                let exact = thick_layer_concentration(
                    kappa(),
                    alpha0(),
                    Length::new(j as f64 * dz),
                    Time::new(t_end),
                )
                .unwrap()
                .value();
                (cn - exact).abs()
            })
            .fold(0.0, f64::max)
    };
    let e200 = err(200);
    let e400 = err(400);
    let ratio = e200 / e400;
    assert!(
        ratio > 3.0 && ratio < 5.0,
        "order ratio {ratio} (e200 {e200}, e400 {e400})"
    );
    assert!(e400 < 1e-4, "error at 400 nodes {e400}");
}

/// The 50 % point of the numerical profile agrees with `front_position`.
#[test]
fn numerical_half_point_matches_front_position() {
    let depth = 4.0;
    let t_end = 3.0;
    let num = numerical_profile(1.0, 2.0, depth, 400, t_end, 300);
    let dz = depth / 400.0;
    // The dye is bleached near the surface and intact deeper, so c/c₀ rises with depth.
    let idx = num.iter().position(|&c| c >= 0.5).expect("crossing");
    // Linear interpolation between nodes idx−1 (below 1/2) and idx (at or above 1/2).
    let (c_a, c_b) = (num[idx - 1], num[idx]);
    let frac = (0.5 - c_a) / (c_b - c_a);
    let z_num = ((idx - 1) as f64 + frac) * dz;
    let z_closed = front_position(kappa(), alpha0(), Time::new(t_end))
        .unwrap()
        .value();
    assert!(
        (z_num - z_closed).abs() < 1e-3,
        "numerical {z_num} closed {z_closed}"
    );
}

/// Front limit: the half point moves at the constant speed κ/α₀ once κt is large.
/// The slope is measured between t = 30 and 31 s, where e^{−κt} is about 1e-13.
#[test]
fn front_moves_at_kappa_over_alpha0_in_the_thick_limit() {
    let k = Frequency::new(0.8);
    let a = InverseLength::new(3.0);
    let z1 = front_position(k, a, Time::new(30.0)).unwrap().value();
    let z2 = front_position(k, a, Time::new(31.0)).unwrap().value();
    let slope = (z2 - z1) / 1.0;
    let v = front_speed(k, a).unwrap().value();
    assert!(((slope - v) / v).abs() < 1e-9, "slope {slope} vs κ/α₀ {v}");
}

/// Sharp front: shallower than the front the dye is gone, deeper than it the dye is intact
/// (a logistic step of width 1/α₀ about the front position). The bleaching starts at the
/// surface and moves into the layer.
#[test]
fn profile_is_a_step_of_width_one_over_alpha0_at_large_kappa_t() {
    let k = kappa();
    let a = alpha0();
    let t = Time::new(30.0);
    let zf = front_position(k, a, t).unwrap().value();
    let shallow = thick_layer_concentration(k, a, Length::new(zf - 6.0 / a.value()), t)
        .unwrap()
        .value();
    let deep = thick_layer_concentration(k, a, Length::new(zf + 6.0 / a.value()), t)
        .unwrap()
        .value();
    assert!(shallow < 0.01, "shallow {shallow}");
    assert!(deep > 0.99, "deep {deep}");
}

/// Invalid inputs are rejected.
#[test]
fn invalid_inputs_return_errors() {
    assert!(
        thick_layer_concentration(kappa(), alpha0(), Length::new(-1.0), Time::new(1.0)).is_err()
    );
    assert!(front_position(Frequency::new(0.0), alpha0(), Time::new(1.0)).is_err());
    assert!(front_speed(kappa(), InverseLength::new(0.0)).is_err());
}
