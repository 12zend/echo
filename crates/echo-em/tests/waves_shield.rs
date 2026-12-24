//! Shielding effectiveness of a conducting plate at normal incidence: the FDTD transmission
//! against the exact transfer-matrix (multiple-reflection) solution, and the split
//! `SE = A + R + B` (Schelkunoff, Bell Syst. Tech. J. 1938; Ott, *Electromagnetic
//! Compatibility Engineering*, Wiley, 2009, chapter 11; editions to be confirmed).
//!
//! Exact solution. The plate has intrinsic impedance `Z_c = omega mu / k` and propagation
//! constant `k = sqrt(omega^2 mu (eps0 + i sigma / omega))` (decaying root, `Im k >= 0`).
//! With the vacuum impedance `Z_0` and `r = (Z_c - Z_0) / (Z_c + Z_0)`, the transmitted
//! amplitude is `T = (1 - r^2) e^{i k t} / (1 - r^2 e^{2 i k t})` (transfer matrix of the
//! slab; `t12 t21 = 1 - r^2`). The shielding effectiveness is `SE = -20 log10 |T|` and splits
//! into absorption `A = 20 log10 |e^{i k t}|^{-1}`, reflection `R = -20 log10 |1 - r^2|`,
//! and multiple-reflection `B = 20 log10 |1 - r^2 e^{2 i k t}|`.
//!
//! The FDTD run is the steady-state difference method of `waves_fdtd_slab.rs`: the plate is
//! a conducting region of `sigma` in the TM grid (the conduction term of the update).
//!
//! Terms: PH-07-027, PH-07-033

use echo_core::units::Length;
use echo_em::plasma::constants::{EPSILON_0, MU_0, SPEED_OF_LIGHT};
use echo_em::waves::fdtd::{CellMaterial, Edge, Grid, GridConfig, Polarization};

const DX: f64 = 1.0e-3;
const COURANT: f64 = 0.5;

type C = (f64, f64);

fn cmul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn cdiv(a: C, b: C) -> C {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

fn cexp(a: C) -> C {
    let m = a.0.exp();
    (m * a.1.cos(), m * a.1.sin())
}

fn cabs(a: C) -> f64 {
    (a.0 * a.0 + a.1 * a.1).sqrt()
}

fn csqrt(z: C) -> C {
    let r = cabs(z).sqrt();
    let arg = z.1.atan2(z.0) / 2.0;
    (r * arg.cos(), r * arg.sin())
}

/// Exact `(k, Z_c)` for a conductor of conductivity `sigma` at angular frequency `omega`.
fn conductor(omega: f64, sigma: f64) -> (C, C) {
    let mu = MU_0;
    let eps_c = (EPSILON_0, sigma / omega); // eps0 + i sigma / omega
    // k^2 = omega^2 mu eps_c, decaying root Im k >= 0
    let mut k = csqrt((omega * omega * mu * eps_c.0, omega * omega * mu * eps_c.1));
    if k.1 < 0.0 {
        k = (-k.0, -k.1);
    }
    // Z_c = omega mu / k
    let z = cdiv((omega * mu, 0.0), k);
    (k, z)
}

/// Exact shielding effectiveness terms `(SE, A, R, B)` in dB for a plate of thickness `t`.
fn exact_shielding(omega: f64, sigma: f64, t: f64) -> (f64, f64, f64, f64) {
    let (k, zc) = conductor(omega, sigma);
    let z0 = (MU_0 / EPSILON_0).sqrt();
    let r = cdiv((zc.0 - z0, zc.1), (zc.0 + z0, zc.1));
    let r2 = cmul(r, r);
    let e2 = cexp((-2.0 * k.1 * t, 2.0 * k.0 * t)); // e^{2 i k t}
    let kt = (k.0 * t, k.1 * t);
    let ekt = cexp((-kt.1, kt.0)); // e^{i k t}
    let num = cmul((1.0 - r2.0, -r2.1), ekt);
    let den = (1.0 - cmul(r2, e2).0, -cmul(r2, e2).1);
    let tr = cdiv(num, den);
    let se = -20.0 * cabs(tr).log10();
    // Decomposition, each term from its own factor of the exact expression.
    let a = 20.0 * (-kt.1).abs() * std::f64::consts::LOG10_E; // 8.686 Im(k) t
    let rr = -20.0 * cabs((1.0 - r2.0, -r2.1)).log10();
    let one_minus = (1.0 - cmul(r2, e2).0, -cmul(r2, e2).1);
    let b = 20.0 * cabs(one_minus).log10();
    (se, a, rr, b)
}

#[test]
fn fdtd_transmission_through_a_conducting_plate_matches_the_transfer_matrix() {
    let period = 80usize;
    let omega = 2.0 * std::f64::consts::PI * SPEED_OF_LIGHT / (40.0 * DX);
    let omega_dt = 2.0 * std::f64::consts::PI / period as f64;
    // sigma / (omega eps0) = 1 at this frequency.
    let sigma = omega * EPSILON_0;
    let plate = 200..210; // 10 cells
    let t = 10.0 * DX;
    let total = 1600;
    let ramp = 3 * period;
    let window = 4 * period;
    let back = 260;
    let cfg = GridConfig {
        nx: 400,
        ny: 4,
        dx: Length::new(DX),
        courant: COURANT,
        polarization: Polarization::Tm,
        x_edge: Edge::Pml(30),
        y_edge: Edge::Periodic,
        pml_reflection: 1e-8,
    };
    let run = |with_plate: bool| -> Vec<f64> {
        let mut g = Grid::new(cfg).expect("valid grid");
        if with_plate {
            g.set_columns(
                plate.clone(),
                CellMaterial {
                    eps_r: 1.0,
                    mu_r: 1.0,
                    sigma,
                },
            );
        }
        let mut rec = Vec::with_capacity(total);
        for n in 1..=total {
            g.step();
            let envelope = if n < ramp {
                (std::f64::consts::PI * n as f64 / (2.0 * ramp as f64))
                    .sin()
                    .powi(2)
            } else {
                1.0
            };
            let s = (omega_dt * n as f64).sin() * envelope;
            for j in 0..g.ny() {
                g.inject(60, j, s);
            }
            rec.push(g.primary(back, 0));
        }
        rec
    };
    let with = run(true);
    let without = run(false);
    let amp = |rec: &[f64]| {
        let (mut re, mut im) = (0.0, 0.0);
        for (idx, v) in rec.iter().enumerate().skip(total - window) {
            let ph = omega_dt * (idx + 1) as f64;
            re += v * ph.cos();
            im -= v * ph.sin();
        }
        (re * re + im * im).sqrt()
    };
    let transmission = amp(&with) / amp(&without);
    let se_fdtd = -20.0 * transmission.log10();
    let (se, a, r, b) = exact_shielding(omega, sigma, t);
    eprintln!(
        "SE: FDTD {se_fdtd:.3} dB, exact {se:.3} dB; A = {a:.3}, R = {r:.3}, B = {b:.3}, sum {:.3}",
        a + r + b
    );
    assert!(
        (a + r + b - se).abs() < 1e-9,
        "decomposition A+R+B must equal SE exactly"
    );
    assert!(
        (se_fdtd - se).abs() < 0.5,
        "FDTD {se_fdtd} dB vs exact {se} dB"
    );
}

#[test]
fn exact_shielding_grows_with_thickness_as_the_absorption_term() {
    // A is linear in t, so doubling the thickness doubles A; R is unchanged (same interface).
    let omega = 2.0 * std::f64::consts::PI * SPEED_OF_LIGHT / (40.0 * DX);
    let sigma = omega * EPSILON_0;
    let (_, a1, r1, _) = exact_shielding(omega, sigma, 5.0 * DX);
    let (_, a2, r2, _) = exact_shielding(omega, sigma, 10.0 * DX);
    assert!(
        (a2 / a1 - 2.0).abs() < 1e-12,
        "A not linear in t: {a1} -> {a2}"
    );
    assert!((r1 - r2).abs() < 1e-12, "R changed with thickness");
}
