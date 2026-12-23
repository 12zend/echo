//! Collisionless planar sheath at a flat wall (Child-Langmuir and Bohm).
//!
//! Model: electrons are Boltzmann, `n_e = n_0 exp(-Psi)` with `Psi = -e phi / k_B T_e`;
//! cold ions enter at `u_0` with density `n_0` and gain energy in the potential,
//! `n_i = n_0 (1 + 2 Psi / a^2)^{-1/2}` with `a = u_0 / u_B` and the Bohm speed
//! `u_B = sqrt(k_B T_e / M)`. Poisson gives `Psi'' = (1/lambda_D^2) [n_i/n_0 - n_e/n_0]`.
//!
//! The first integral is `Psi'^2 = (2 / lambda_D^2) F(Psi)`, with
//! `F(Psi) = a^2 [sqrt(1 + 2 Psi / a^2) - 1] + exp(-Psi) - 1`. Near the sheath edge
//! `F ~ (Psi^2 / 2)(1 - 1/a^2)`, so `a >= 1` (the Bohm criterion) is required for a real field.
//!
//! Child-Langmuir (Child 1911, Langmuir 1913; unverified version): for cold ions from rest,
//! `J = (4 eps0 / 9) sqrt(2 e / M) V^{3/2} / s^2`.
//!
//! References for the Bohm criterion: Bohm (1949), in *The Characteristics of Electrical
//! Discharges in Magnetic Fields*, ed. Guthrie & Wakerling (book version unverified);
//! Lieberman & Lichtenberg (2005, unverified chapter).
//!
//! Terms: PH-21-013

use echo_core::units::{Length, Temperature, Velocity};

use super::NumberDensity;
use super::constants::{ELEMENTARY_CHARGE, EPSILON_0};
use echo_core::units::{Dim, Quantity};
use typenum::consts::{N2, P1, Z0};

/// Electric current density, `L^-2 I^1` (A m^-2).
///
/// Terms: PH-21-013
pub type CurrentDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Bohm speed `u_B = sqrt(k_B T_e / M)`.
///
/// Terms: PH-21-013
pub fn bohm_speed(electron_temperature: Temperature, ion_mass_kg: f64) -> Velocity {
    let kt = super::constants::BOLTZMANN * electron_temperature.value();
    Velocity::new((kt / ion_mass_kg).sqrt())
}

/// First-integral function `F(Psi)` for the sheath with `a = u_0 / u_B`, evaluated in closed form.
///
/// Terms: PH-21-013
pub fn sheath_first_integral(psi: f64, a: f64) -> f64 {
    // a^2 (sqrt(1 + 2 psi / a^2) - 1) = 2 psi / (sqrt(1 + 2 psi / a^2) + 1) and
    // exp(-psi) - 1 = expm1(-psi); both forms avoid cancellation at small psi.
    let a2 = a * a;
    2.0 * psi / ((1.0 + 2.0 * psi / a2).sqrt() + 1.0) + (-psi).exp_m1()
}

/// Bohm criterion: the ion speed at the sheath edge must be at least `u_B`, i.e. `a >= 1`.
///
/// Terms: PH-21-013
pub fn bohm_criterion_satisfied(ion_entry_speed: Velocity, bohm: Velocity) -> bool {
    ion_entry_speed.value() >= bohm.value() * (1.0 - 1e-12)
}

/// Child-Langmuir current density `J = (4 eps0 / 9) sqrt(2e / M) V^{3/2} / s^2`.
///
/// Terms: PH-21-013
pub fn child_langmuir_current(
    voltage_v: f64,
    thickness: Length,
    ion_mass_kg: f64,
) -> CurrentDensity {
    let s = thickness.value();
    CurrentDensity::new(
        4.0 * EPSILON_0 / 9.0
            * (2.0 * ELEMENTARY_CHARGE / ion_mass_kg).sqrt()
            * voltage_v.powf(1.5)
            / (s * s),
    )
}

/// Child-Langmuir sheath thickness for a given voltage and current density.
///
/// Terms: PH-21-013
pub fn child_langmuir_thickness(
    voltage_v: f64,
    current: CurrentDensity,
    ion_mass_kg: f64,
) -> Length {
    let j = current.value();
    let pref = 4.0 * EPSILON_0 / 9.0
        * (2.0 * ELEMENTARY_CHARGE / ion_mass_kg).sqrt()
        * voltage_v.powf(1.5);
    Length::new((pref / j).sqrt())
}

/// Sheath thickness in units of the Debye length from the Bohm-consistent current
/// `J = e n_e u_B`: `s = (sqrt(2) / 3) lambda_D (2 V / T_e)^{3/4}` (with `V / T_e` in volts over eV).
///
/// Terms: PH-21-013
pub fn bohm_child_thickness(debye: Length, voltage_v: f64, electron_temperature_ev: f64) -> Length {
    Length::new(
        (2.0f64.sqrt() / 3.0)
            * debye.value()
            * (2.0 * voltage_v / electron_temperature_ev).powf(0.75),
    )
}

/// Ion current density of the sheath edge, `J = e n_e u_B`.
///
/// Terms: PH-21-013
pub fn bohm_current(density: NumberDensity, bohm: Velocity) -> CurrentDensity {
    CurrentDensity::new(ELEMENTARY_CHARGE * density.value() * bohm.value())
}

/// Solves the collisionless Poisson problem of a Child sheath on `[0, s]` with `n` cells:
/// `phi(0) = 0` at the edge, `phi(s) = -V` at the wall, and ions with the current `J`
/// (cold, starting from rest at the edge): `phi'' = -J / (eps0 v)`, `v = sqrt(2 e |phi| / M)`.
///
/// Newton's method on the central-difference equations, each step solved with the Thomas
/// algorithm. Returns `(x_i, phi_i)` for `i = 0..=n`.
///
/// Terms: PH-21-013
pub fn solve_child_sheath(
    voltage_v: f64,
    thickness: Length,
    ion_mass_kg: f64,
    current: CurrentDensity,
    n: usize,
    initial_guess: &dyn Fn(f64) -> f64,
) -> Vec<(Length, f64)> {
    let s = thickness.value();
    let h = s / n as f64;
    let j = current.value();
    let m = n - 1; // interior unknowns
    let x: Vec<f64> = (0..=n).map(|i| i as f64 * h).collect();
    let mut phi: Vec<f64> = x.iter().map(|&xi| initial_guess(xi)).collect();
    phi[0] = 0.0;
    phi[n] = -voltage_v;
    let coef = ELEMENTARY_CHARGE / (ion_mass_kg);
    for _iter in 0..200 {
        // Residual F_i = (phi_{i-1} - 2 phi_i + phi_{i+1})/h^2 + J/(eps0 v_i), v_i = sqrt(2 e (-phi_i)/M).
        let mut resid = vec![0.0f64; m];
        let mut diag = vec![0.0f64; m];
        for i in 1..n {
            let p = phi[i].min(-1e-300);
            let v = (2.0 * coef * (-p)).sqrt();
            resid[i - 1] = (phi[i - 1] - 2.0 * phi[i] + phi[i + 1]) / (h * h) + j / (EPSILON_0 * v);
            // dF/dphi_i = -2/h^2 + J e / (eps0 M v^3)
            diag[i - 1] =
                -2.0 / (h * h) + j * ELEMENTARY_CHARGE / (EPSILON_0 * ion_mass_kg * v * v * v);
        }
        let norm = resid.iter().fold(0.0f64, |a, r| a.max(r.abs()));
        // Scale: the Poisson term |phi''| ~ V / s^2.
        let scale = voltage_v.abs() / (s * s);
        if norm < 1e-11 * scale {
            break;
        }
        // Newton step: J_F delta = -F, tridiagonal with off-diagonals 1/h^2.
        let off = 1.0 / (h * h);
        let rhs: Vec<f64> = resid.iter().map(|r| -r).collect();
        let delta = thomas(&diag, off, &rhs);
        for i in 1..n {
            phi[i] += delta[i - 1];
        }
        // Keep the potential negative inside the sheath.
        for p in phi.iter_mut().take(n).skip(1) {
            if *p > 0.0 {
                *p = -1e-12;
            }
        }
    }
    x.into_iter()
        .zip(phi)
        .map(|(xi, pi)| (Length::new(xi), pi))
        .collect()
}

/// Tridiagonal solve with constant off-diagonals `off` (both sides) and diagonal `diag`.
fn thomas(diag: &[f64], off: f64, rhs: &[f64]) -> Vec<f64> {
    let m = diag.len();
    let mut cp = vec![0.0f64; m];
    let mut dp = vec![0.0f64; m];
    cp[0] = off / diag[0];
    dp[0] = rhs[0] / diag[0];
    for i in 1..m {
        let denom = diag[i] - off * cp[i - 1];
        cp[i] = off / denom;
        dp[i] = (rhs[i] - off * dp[i - 1]) / denom;
    }
    let mut x = vec![0.0f64; m];
    x[m - 1] = dp[m - 1];
    for i in (0..m - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    x
}

/// Floating potential of a collisionless Bohm sheath (in units of `k_B T_e / e`), from the
/// flux balance of Boltzmann electrons and Bohm-entry ions: the electron flux
/// `n_0 e^{-Psi} sqrt(k_B T_e / (2 pi m_e))` equals the ion flux `n_0 u_B`, so
/// `Psi_f = ln( sqrt(k_B T_e / (2 pi m_e)) / u_B ) = (1/2) ln(M / (2 pi m_e))`.
///
/// Terms: PH-21-013
pub fn floating_psi(ion_mass_kg: f64) -> f64 {
    0.5 * (ion_mass_kg / (2.0 * std::f64::consts::PI * super::constants::ELECTRON_MASS)).ln()
}

/// Right-hand side of the dimensionless Bohm sheath Poisson equation `Psi'' = (1+2Psi)^{-1/2} - exp(-Psi)`
/// (lengths in units of the Debye length `lambda_D`).
fn bohm_rhs(psi: f64) -> f64 {
    (1.0 + 2.0 * psi).powf(-0.5) - (-psi).exp()
}

/// Distance from the sheath edge to the wall in Debye lengths, from the closed first integral
/// `xi = int dPsi / sqrt(2 F(Psi))`, `F` from [`sheath_first_integral`] with `a = 1`.
/// The integral is taken from `psi_edge` to `psi_wall` on a logarithmic grid in `Psi`,
/// where the integrand is smooth.
///
/// Terms: PH-21-013
pub fn bohm_sheath_thickness_quadrature(psi_edge: f64, psi_wall: f64, n: usize) -> f64 {
    let (y0, y1) = (psi_edge.ln(), psi_wall.ln());
    let h = (y1 - y0) / n as f64;
    let mut sum = 0.0;
    for i in 0..n {
        let y = y0 + (i as f64 + 0.5) * h;
        let psi = y.exp();
        // dPsi = Psi dy
        sum += psi / (2.0 * sheath_first_integral(psi, 1.0)).sqrt() * h;
    }
    sum
}

/// One classical RK4 step of the sheath system `(Psi, Psi')` with step `h`.
fn rk4_sheath_step(y: [f64; 2], h: f64) -> [f64; 2] {
    let f = |y: [f64; 2]| [y[1], bohm_rhs(y[0])];
    let k1 = f(y);
    let k2 = f([y[0] + 0.5 * h * k1[0], y[1] + 0.5 * h * k1[1]]);
    let k3 = f([y[0] + 0.5 * h * k2[0], y[1] + 0.5 * h * k2[1]]);
    let k4 = f([y[0] + h * k3[0], y[1] + h * k3[1]]);
    [
        y[0] + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        y[1] + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
    ]
}

/// Integrates the sheath Poisson equation with classical RK4 from the edge `Psi = psi_edge`,
/// `Psi' = sqrt(2 F(psi_edge))` (the first integral fixes the edge slope), until `Psi` reaches
/// `psi_wall`. The last step is sized by a secant iteration so that `Psi` lands on `psi_wall`.
/// Returns the wall position in Debye lengths.
///
/// Terms: PH-21-013
pub fn bohm_sheath_wall_distance(psi_edge: f64, psi_wall: f64, dxi: f64) -> f64 {
    let mut xi = 0.0;
    let mut y = [
        psi_edge,
        (2.0 * sheath_first_integral(psi_edge, 1.0)).sqrt(),
    ];
    loop {
        let next = rk4_sheath_step(y, dxi);
        if next[0] >= psi_wall {
            // Secant on the step size h: Psi(y, h) - psi_wall = 0, starting from 0 and dxi.
            let g = |h: f64| rk4_sheath_step(y, h)[0] - psi_wall;
            let (mut h0, mut h1) = (0.0f64, dxi);
            let (mut g0, mut g1) = (g(h0), g(h1));
            for _ in 0..50 {
                if g1 == g0 {
                    break;
                }
                let h2 = h1 - g1 * (h1 - h0) / (g1 - g0);
                h0 = h1;
                g0 = g1;
                h1 = h2;
                g1 = g(h1);
                if g1.abs() < 1e-15 {
                    break;
                }
            }
            return xi + h1;
        }
        y = next;
        xi += dxi;
        if xi > 1e6 {
            return f64::INFINITY;
        }
    }
}
