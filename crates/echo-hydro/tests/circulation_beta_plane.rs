//! Linear shallow-water wave tests on an f-plane and a beta-plane (T-0286, PH-10-001,
//! PH-10-002).
//!
//! Independent checks used here:
//! - The inertia-gravity dispersion `omega^2 = f^2 + c^2 (k^2 + l^2)` is checked by the
//!   vanishing of the determinant of the 3 x 3 system written directly from the PDE for a
//!   plane wave `exp(i (k x + l y - omega t))`.
//! - The Kelvin wave `omega = c k` and its decay `exp(-f y / c)` are checked by the residuals
//!   of the three linearised equations, with 4th-order finite differences in `x`, `y`, `t`.
//! - The Rossby wave is checked by the residual of the quasi-geostrophic potential-vorticity
//!   equation, with the same finite differences.
//!
//! Constants: H = 4000 m, g = 9.798 m s^-2 (`env.planet.surface_gravity`), f0 = 1e-4 s^-1
//! (a mid-latitude value), beta = 2e-11 m^-1 s^-1 (the value at 30 degrees, see
//! `beta_parameter`). These are test values, not defaults.

use std::f64::consts::PI;
use std::ops::{Add, Mul, Sub};

use echo_core::units::{Acceleration, Frequency, InverseLength, Velocity};
use echo_hydro::circulation::beta_plane::{
    gravity_wave_speed, inertia_gravity_frequency, kelvin_decay_length, kelvin_wave_frequency,
    period_of, rossby_wave_frequency,
};
use echo_hydro::circulation::{Beta, CirculationError};

const G: f64 = 9.798;
const H: f64 = 4000.0;
const F0: f64 = 1.0e-4;
const BETA: f64 = 2.0e-11;

/// Minimal complex number for the determinant check.
#[derive(Clone, Copy, Debug, PartialEq)]
struct C {
    re: f64,
    im: f64,
}

impl C {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }
}

impl Add for C {
    type Output = C;
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
}
impl Sub for C {
    type Output = C;
    fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
}
impl Mul for C {
    type Output = C;
    fn mul(self, o: C) -> C {
        C::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

/// Determinant of a 3 x 3 complex matrix.
fn det3(m: [[C; 3]; 3]) -> C {
    let a = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]);
    let b = m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c = m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    a - b + c
}

/// Matrix of the linearised equations for `(u, v, eta)` with wave numbers `(k, l)`:
/// `-i w u - f v + i k g eta = 0`, `-i w v + f u + i l g eta = 0`,
/// `-i w eta + i H (k u + l v) = 0`.
fn wave_matrix(omega: f64, k: f64, l: f64, f: f64, g: f64, h: f64) -> [[C; 3]; 3] {
    let minus_i_w = C::new(0.0, -omega);
    let i = |x: f64| C::new(0.0, x);
    [
        [minus_i_w, C::new(-f, 0.0), i(k * g)],
        [C::new(f, 0.0), minus_i_w, i(l * g)],
        [i(k * h), i(l * h), minus_i_w],
    ]
}

/// Fourth-order central first derivative with step `h`.
fn d1(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2.0 * h)) / (12.0 * h)
}

/// Fourth-order central second derivative with step `h`.
fn d2(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 16.0 * f(x + h) - 30.0 * f(x) + 16.0 * f(x - h) - f(x - 2.0 * h))
        / (12.0 * h * h)
}

#[test]
fn inertia_gravity_frequency_is_a_root_of_the_wave_determinant() {
    let c = (G * H).sqrt();
    let f = Frequency::new(F0);
    let k = 2.0 * PI / 1.0e6;
    let l = 0.7 * k;
    let omega = inertia_gravity_frequency(
        f,
        Velocity::new(c),
        InverseLength::new(k),
        InverseLength::new(l),
    )
    .value();
    let at_root = det3(wave_matrix(omega, k, l, F0, G, H)).norm();
    let off_root = det3(wave_matrix(1.05 * omega, k, l, F0, G, H)).norm();
    // Scale of the determinant: each product term is about (omega) * (c k)^2 * ...
    let scale = omega.powi(3);
    assert!(
        at_root / scale < 1e-12,
        "det at root / scale = {}",
        at_root / scale
    );
    assert!(
        off_root / scale > 1e-3,
        "det off root / scale = {}",
        off_root / scale
    );
}

#[test]
fn inertia_gravity_limits_match_f_and_sound_like_gravity_waves() {
    let c = (G * H).sqrt();
    // k = l = 0 gives omega = f (inertial oscillation).
    let w0 = inertia_gravity_frequency(
        Frequency::new(F0),
        Velocity::new(c),
        InverseLength::new(0.0),
        InverseLength::new(0.0),
    )
    .value();
    assert!((w0 - F0).abs() < 1e-18);
    // f = 0 gives omega = c k (non-rotating gravity waves).
    let k = 2.0 * PI / 1.0e5;
    let wg = inertia_gravity_frequency(
        Frequency::new(0.0),
        Velocity::new(c),
        InverseLength::new(k),
        InverseLength::new(0.0),
    )
    .value();
    assert!((wg - c * k).abs() / (c * k) < 1e-14);
}

#[test]
fn kelvin_wave_satisfies_the_linear_equations_with_speed_c_and_decay_c_over_f() {
    // eta = exp(-f y / c) cos(k x - w t), u = (g / c) eta, v = 0, with w = c k.
    let c = (G * H).sqrt();
    let k = 2.0 * PI / 1.0e6;
    let w = kelvin_wave_frequency(Velocity::new(c), InverseLength::new(k)).value();
    assert!((w - c * k).abs() / (c * k) < 1e-14);
    let eta = |x: f64, y: f64, t: f64| (-F0 * y / c).exp() * (k * x - w * t).cos();
    let mut worst = 0.0_f64;
    for &(x, y, t) in &[
        (1.0e5, 3.0e3, 0.0),
        (4.0e5, 1.0e4, 1.0e3),
        (7.0e5, 2.0e3, 5.0e3),
    ] {
        let hx = 1.0e2;
        let ht = 1.0e-1;
        let hy = 1.0e1;
        let eta_t = d1(|s| eta(x, y, s), t, ht);
        let eta_x = d1(|s| eta(s, y, t), x, hx);
        let eta_y = d1(|s| eta(x, s, t), y, hy);
        // u = (g/c) eta, v = 0.
        let u_t = G / c * eta_t;
        let v_t = 0.0;
        let u = G / c * eta(x, y, t);
        let r1 = u_t + G * eta_x; // u_t - f v + g eta_x
        let r2 = v_t + F0 * u + G * eta_y; // v_t + f u + g eta_y
        let r3 = eta_t + H * (G / c * eta_x); // eta_t + H u_x (v = 0)
        let scale = G * eta_x.abs().max(G * eta_y.abs()).max(eta_t.abs());
        worst = worst
            .max(r1.abs() / scale)
            .max(r2.abs() / scale)
            .max(r3.abs() / scale);
    }
    assert!(
        worst < 1e-6,
        "Kelvin residual relative to the largest term: {worst}"
    );
}

#[test]
fn kelvin_decay_scale_is_c_over_f() {
    let c = (G * H).sqrt();
    let len = kelvin_decay_length(Velocity::new(c), Frequency::new(F0))
        .expect("valid")
        .value();
    let expected = c / F0; // 197.97 / 1e-4 = 1.9797e6 m, the Rossby radius of deformation
    assert!((len - expected).abs() / expected < 1e-14);
    assert!(
        (len - 1.9797e6).abs() / 1.9797e6 < 1e-3,
        "decay length = {len}"
    );
    // Measured e-folding of the exact profile: the ratio over one decay length is e.
    let profile = |y: f64| (-F0 * y / c).exp();
    let measured = (profile(0.0) / profile(len)).ln();
    assert!((measured - 1.0).abs() < 1e-12);
    assert!(
        kelvin_decay_length(Velocity::new(c), Frequency::new(0.0)).is_err(),
        "f = 0 must be rejected"
    );
}

#[test]
fn rossby_wave_satisfies_the_quasi_geostrophic_pv_equation() {
    // d/dt (nabla^2 psi - psi / Ld^2) + beta psi_x = 0, psi = cos(k x + l y - w t).
    let c = (G * H).sqrt();
    let k = 2.0 * PI / 1.0e6;
    let l = 0.5 * k;
    let w = rossby_wave_frequency(
        Beta::new(BETA),
        Velocity::new(c),
        Frequency::new(F0),
        InverseLength::new(k),
        InverseLength::new(l),
    )
    .expect("valid")
    .value();
    let inv_ld2 = (F0 / c) * (F0 / c);
    let psi = |x: f64, y: f64, t: f64| (k * x + l * y - w * t).cos();
    let mut worst = 0.0_f64;
    let scale = BETA * k;
    for &(x, y, t) in &[
        (2.0e5, 1.0e5, 0.0),
        (6.0e5, 3.0e5, 4.0e4),
        (1.0e5, 8.0e5, 1.0e5),
    ] {
        let hx = 2.0e3;
        let hy = 2.0e3;
        let ht = 1.0e1;
        // Laplacian: psi_xx + psi_yy via 4th-order stencils.
        let lap = |xx: f64, yy: f64, tt: f64| {
            d2(|s| psi(s, yy, tt), xx, hx) + d2(|s| psi(xx, s, tt), yy, hy)
        };
        let pv = |xx: f64, yy: f64, tt: f64| lap(xx, yy, tt) - inv_ld2 * psi(xx, yy, tt);
        let pv_t = d1(|s| pv(x, y, s), t, ht);
        let psi_x = d1(|s| psi(s, y, t), x, hx);
        let residual = pv_t + BETA * psi_x;
        worst = worst.max(residual.abs() / scale);
    }
    assert!(worst < 1e-6, "PV residual relative to beta k: {worst}");
}

#[test]
fn rossby_frequency_is_westward_and_tends_to_minus_beta_over_k_for_short_waves() {
    let c = (G * H).sqrt();
    let f = Frequency::new(F0);
    // Westward for k > 0 (phase speed negative), and eastward for k < 0.
    let k = 2.0 * PI / 1.0e6;
    let w_pos = rossby_wave_frequency(
        Beta::new(BETA),
        Velocity::new(c),
        f,
        InverseLength::new(k),
        InverseLength::new(0.0),
    )
    .expect("valid")
    .value();
    let w_neg = rossby_wave_frequency(
        Beta::new(BETA),
        Velocity::new(c),
        f,
        InverseLength::new(-k),
        InverseLength::new(0.0),
    )
    .expect("valid")
    .value();
    assert!(w_pos < 0.0 && w_neg > 0.0);
    assert!((w_pos + w_neg).abs() < 1e-18, "odd symmetry in k");
    // Short waves: k >> 1 / Ld, so omega -> -beta / k. With Ld k = 1000 the relative correction
    // is 1e-6.
    let ld = c / F0;
    let k_short = 1000.0 / ld;
    let w_short = rossby_wave_frequency(
        Beta::new(BETA),
        Velocity::new(c),
        f,
        InverseLength::new(k_short),
        InverseLength::new(0.0),
    )
    .expect("valid")
    .value();
    let limit = -BETA / k_short;
    assert!(
        (w_short / limit - 1.0).abs() < 2e-6,
        "ratio {}",
        w_short / limit
    );
    assert_eq!(
        rossby_wave_frequency(
            Beta::new(BETA),
            Velocity::new(c),
            Frequency::new(0.0),
            InverseLength::new(k),
            InverseLength::new(0.0),
        )
        .err(),
        Some(CirculationError::OutOfRange)
    );
}

#[test]
fn inertial_period_at_30_degrees_is_23_9_hours() {
    // T = 2 pi / f with f = Omega at 30 degrees (the inertial period of the card PH-10-001).
    let t = period_of(Frequency::new(7.2921e-5)).expect("valid").value();
    assert!(
        (t / 3600.0 - 23.9).abs() < 0.1,
        "inertial period {} h",
        t / 3600.0
    );
    // c = sqrt(g H) = sqrt(9.798 * 4000) = 197.97 m s^-1.
    let c = gravity_wave_speed(Acceleration::new(G), echo_core::units::Length::new(H))
        .expect("valid")
        .value();
    assert!((c - 197.97).abs() < 0.01, "c = {c}");
}
