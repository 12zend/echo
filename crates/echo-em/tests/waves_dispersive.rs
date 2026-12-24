//! Dispersive half-space reflection in FDTD (Drude and Debye) against the Fresnel
//! coefficient at normal incidence, `r = (1 - n) / (1 + n)` with `n = sqrt(eps(omega))`.
//!
//! The dielectric functions (time factor `exp(-i omega t)`):
//! - Drude: `eps(w) = 1 - wp^2 / (w (w + i gamma))`;
//! - Debye: `eps(w) = eps_inf + delta_eps / (1 + i w tau)`.
//!
//! The Fresnel relation is standard (Born and Wolf, *Principles of Optics*, 7th ed., 1999,
//! section 1.5; edition to be confirmed). The branch of `n` is the principal root
//! (`Re n >= 0`), the one with `|r| <= 1` for a passive medium.
//!
//! Each frequency is run as the difference of two FDTD runs (with and without the medium) in
//! steady state, as in `waves_fdtd_slab.rs`. Only `|r|` is compared, which does not depend
//! on the time-phase convention.
//!
//! Terms: PH-07-065, PH-07-032, PH-07-023

use echo_core::units::{Frequency, Length, Time};
use echo_em::plasma::constants::SPEED_OF_LIGHT;
use echo_em::waves::fdtd::{Edge, Grid, GridConfig, Polarization};

const DX: f64 = 1.0e-3;
const COURANT: f64 = 0.5;
/// Steps per period at the reference frequency (lambda0 = 40 cells).
const P0: usize = 80;

fn omega_of_period(period: usize) -> f64 {
    // omega dt = 2 pi / P, dt = S dx / c.
    2.0 * std::f64::consts::PI / (period as f64 * COURANT * DX / SPEED_OF_LIGHT)
}

#[derive(Clone, Copy)]
enum Medium {
    Drude { wp: f64, gamma: f64 },
    Debye { de: f64, tau: f64 },
}

/// Complex number as `(re, im)`.
type C = (f64, f64);

fn cdiv(a: C, b: C) -> C {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

fn cabs(a: C) -> f64 {
    (a.0 * a.0 + a.1 * a.1).sqrt()
}

/// Principal square root (`Re n >= 0`). For a passive medium this is the branch with
/// `|r| <= 1`; the other sign of `Im n` would give `|r| > 1` for the Debye case.
fn principal_sqrt(z: C) -> C {
    let r = cabs(z).sqrt();
    let arg = z.1.atan2(z.0) / 2.0;
    (r * arg.cos(), r * arg.sin())
}

fn epsilon(m: Medium, omega: f64) -> C {
    match m {
        Medium::Drude { wp, gamma } => {
            // 1 - wp^2 / (w^2 + i gamma w)
            let den = (omega * omega, gamma * omega);
            let q = cdiv((wp * wp, 0.0), den);
            (1.0 - q.0, -q.1)
        }
        Medium::Debye { de, tau } => {
            // 1 + de / (1 + i w tau)
            let q = cdiv((de, 0.0), (1.0, omega * tau));
            (1.0 + q.0, q.1)
        }
    }
}

/// Fresnel |r| at normal incidence from the front of the medium into vacuum.
fn fresnel_abs(m: Medium, omega: f64) -> f64 {
    let n = principal_sqrt(epsilon(m, omega));
    let num = (1.0 - n.0, -n.1);
    let den = (1.0 + n.0, n.1);
    cabs(cdiv(num, den))
}

/// Measured |r| at the given frequency, from the difference of two steady-state runs.
fn measured_reflection(m: Medium, period: usize) -> f64 {
    let omega_dt = 2.0 * std::f64::consts::PI / period as f64;
    let total = 3500;
    let ramp = 3 * period;
    let window = 4 * period;
    let (front, src, mat_start, mat_end) = (150, 60, 200, 480);
    let run = |with_medium: bool| -> (Vec<f64>, Vec<f64>) {
        let mut g = Grid::new(GridConfig {
            nx: 540,
            ny: 4,
            dx: Length::new(DX),
            courant: COURANT,
            polarization: Polarization::Tm,
            x_edge: Edge::Pml(30),
            y_edge: Edge::Periodic,
            pml_reflection: 1e-8,
        })
        .expect("valid grid");
        if with_medium {
            match m {
                Medium::Drude { wp, gamma } => g
                    .set_drude(
                        mat_start..mat_end,
                        Frequency::new(wp),
                        Frequency::new(gamma),
                    )
                    .expect("drude"),
                Medium::Debye { de, tau } => g
                    .set_debye(mat_start..mat_end, de, Time::new(tau))
                    .expect("debye"),
            }
        }
        let mut rf = Vec::with_capacity(total);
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
                g.inject(src, j, s);
            }
            rf.push(g.primary(front, 0));
        }
        let inc_dummy = Vec::new();
        (rf, inc_dummy)
    };
    let (slab, _) = run(true);
    let (reference, _) = run(false);
    let amp = |rec: &[f64]| -> f64 {
        let (mut re, mut im) = (0.0, 0.0);
        for (idx, v) in rec.iter().enumerate().skip(rec.len() - window) {
            let ph = omega_dt * (idx + 1) as f64;
            re += v * ph.cos();
            im -= v * ph.sin();
        }
        (re * re + im * im).sqrt()
    };
    let diff: Vec<f64> = slab.iter().zip(&reference).map(|(a, b)| a - b).collect();
    amp(&diff) / amp(&reference)
}

#[test]
fn debye_half_space_reflection_follows_fresnel() {
    let w0 = omega_of_period(P0);
    let m = Medium::Debye {
        de: 3.0,
        tau: 1.0 / w0,
    };
    for period in [120usize, 80, 50] {
        let omega = omega_of_period(period);
        let expected = fresnel_abs(m, omega);
        let got = measured_reflection(m, period);
        eprintln!("Debye P={period}: |r| measured {got:.4}, Fresnel {expected:.4}");
        assert!(
            (got - expected).abs() / expected < 0.05,
            "Debye P={period}: |r| {got} vs Fresnel {expected}"
        );
    }
}

#[test]
fn drude_reflection_follows_fresnel_below_and_above_the_plasma_frequency() {
    let w0 = omega_of_period(P0);
    // wp = w0: the reference frequency P = 80 lies at the plasma frequency; P = 120 is below
    // (evanescent, reflecting), P = 40 and 50 are above (propagating).
    let m = Medium::Drude {
        wp: w0,
        gamma: 0.2 * w0,
    };
    for period in [120usize, 80, 50] {
        let omega = omega_of_period(period);
        let expected = fresnel_abs(m, omega);
        let got = measured_reflection(m, period);
        eprintln!(
            "Drude P={period} (w/wp = {:.2}): |r| measured {got:.4}, Fresnel {expected:.4}",
            omega / w0
        );
        assert!(
            (got - expected).abs() / expected < 0.05,
            "Drude P={period}: |r| {got} vs Fresnel {expected}"
        );
    }
}

#[test]
fn lossless_drude_below_the_plasma_frequency_is_a_mirror() {
    // With gamma = 0 and w < wp, eps is real and negative, n is purely imaginary, and |r| = 1
    // exactly. This checks the Fresnel reference itself.
    let w0 = omega_of_period(P0);
    let m = Medium::Drude { wp: w0, gamma: 0.0 };
    let r = fresnel_abs(m, 0.3 * w0);
    assert!((r - 1.0).abs() < 1e-12, "lossless |r| below wp = {r}");
}
