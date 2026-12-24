//! FDTD in vacuum: the propagation constant of a continuous wave against the Yee-scheme
//! dispersion relation, its second-order convergence, polarization duality, energy
//! conservation in a closed box, and the energy balance of a conducting region.
//!
//! The reference for the dispersion is the 1D Yee relation
//! `sin(omega dt / 2) / S = sin(k dx / 2)` (Taflove & Hagness, *Computational Electrodynamics*,
//! 3rd ed., Artech House, 2005, section 3.6; edition to be confirmed), and the continuum limit
//! `k = omega / c`. Neither of these is taken from the implementation.
//!
//! Terms: PH-07-023, PH-07-032

use echo_core::units::Length;
use echo_em::plasma::constants::SPEED_OF_LIGHT;
use echo_em::waves::fdtd::{CellMaterial, Edge, Grid, GridConfig, Polarization};

const DX: f64 = 1.0e-3;
const COURANT: f64 = 0.5;

fn open_config(nx: usize, ny: usize, pol: Polarization) -> GridConfig {
    GridConfig {
        nx,
        ny,
        dx: Length::new(DX),
        courant: COURANT,
        polarization: pol,
        x_edge: Edge::Pml(30),
        y_edge: Edge::Periodic,
        pml_reflection: 1e-8,
    }
}

/// Runs a continuous wave with `n_per_lambda` cells per wavelength and returns
/// `(k_measured, omega / c, k_yee)`, where `k_yee` solves the Yee dispersion relation.
fn continuous_wave(n_per_lambda: usize, pol: Polarization) -> (f64, f64, f64) {
    // Steps per period P = lambda / (S dx) = 2 N for S = 1/2.
    let period_steps = 2 * n_per_lambda;
    let omega_dt = 2.0 * std::f64::consts::PI / period_steps as f64;
    let omega = omega_dt / (COURANT * DX / SPEED_OF_LIGHT);
    let mut g = Grid::new(open_config(300, 4, pol)).expect("valid grid");
    let d = n_per_lambda / 5;
    let src = 40;
    let (p1, p2) = (100, 100 + d);
    let total = 1200;
    let ramp_steps = 3 * period_steps;
    let mut rec1 = Vec::with_capacity(total);
    let mut rec2 = Vec::with_capacity(total);
    for n in 1..=total {
        g.step();
        let ramp = if n < ramp_steps {
            (std::f64::consts::PI * n as f64 / (2.0 * ramp_steps as f64))
                .sin()
                .powi(2)
        } else {
            1.0
        };
        let s = (omega_dt * n as f64).sin() * ramp;
        for j in 0..g.ny() {
            g.inject(src, j, s);
        }
        rec1.push(g.primary(p1, 0));
        rec2.push(g.primary(p2, 0));
    }
    // Steady-state window: the last four periods. Phasor sum over the window.
    let start = total - 4 * period_steps;
    let phasor = |rec: &[f64]| {
        let (mut re, mut im) = (0.0, 0.0);
        for (idx, v) in rec.iter().enumerate().skip(start) {
            let phase = omega_dt * (idx + 1) as f64;
            re += v * phase.cos();
            im -= v * phase.sin();
        }
        (re, im)
    };
    let (a1r, a1i) = phasor(&rec1);
    let (a2r, a2i) = phasor(&rec2);
    // A2 conj(A1) = |A1||A2| e^{i (arg A2 - arg A1)}, and A ~ exp(-i k x) for a wave in +x.
    let cross_re = a2r * a1r + a2i * a1i;
    let cross_im = a2i * a1r - a2r * a1i;
    let k_meas = -cross_im.atan2(cross_re) / (d as f64 * DX);
    let k_yee = (2.0 / DX) * ((omega_dt / 2.0).sin() / COURANT).asin();
    (k_meas, omega / SPEED_OF_LIGHT, k_yee)
}

#[test]
fn tm_wave_follows_the_yee_dispersion_relation() {
    for n in [10, 20, 40] {
        let (k_meas, _k_cont, k_yee) = continuous_wave(n, Polarization::Tm);
        let rel = (k_meas - k_yee).abs() / k_yee;
        assert!(
            rel < 1e-3,
            "N = {n}: k_meas {k_meas}, k_yee {k_yee}, rel {rel}"
        );
    }
}

#[test]
fn numerical_phase_error_converges_at_second_order() {
    // |k_yee - omega/c| / (omega/c) ~ (k dx)^2 (1 - S^2) / 24: halving dx divides it by 4.
    let err = |n: usize| {
        let (_, k_cont, k_yee) = continuous_wave(n, Polarization::Tm);
        (k_yee - k_cont).abs() / k_cont
    };
    let e10 = err(10);
    let e20 = err(20);
    let e40 = err(40);
    let r1 = e10 / e20;
    let r2 = e20 / e40;
    assert!((3.8..4.2).contains(&r1), "ratio 10 to 20 is {r1}");
    assert!((3.8..4.2).contains(&r2), "ratio 20 to 40 is {r2}");
    // The measured error also has to agree with the leading term of the Yee relation.
    let leading = (2.0 * std::f64::consts::PI / 40.0).powi(2) * (1.0 - COURANT * COURANT) / 24.0;
    assert!(
        (e40 / leading - 1.0).abs() < 0.05,
        "e40 {e40} vs leading {leading}"
    );
}

#[test]
fn te_polarization_has_the_same_dispersion() {
    // TE_z is the dual of TM_z: the same Yee relation holds for H_z.
    for n in [10, 40] {
        let (k_te, _, k_yee) = continuous_wave(n, Polarization::Te);
        let rel = (k_te - k_yee).abs() / k_yee;
        assert!(rel < 1e-3, "TE N = {n}: rel {rel}");
    }
}

/// Energy of a pulse in a closed PEC box must stay within the staggered-leapfrog ripple.
#[test]
fn energy_is_conserved_in_a_closed_box() {
    let cfg = GridConfig {
        nx: 40,
        ny: 40,
        dx: Length::new(DX),
        courant: COURANT,
        polarization: Polarization::Tm,
        x_edge: Edge::Pec,
        y_edge: Edge::Pec,
        pml_reflection: 1e-8,
    };
    let mut g = Grid::new(cfg).expect("valid grid");
    for j in 0..40 {
        for i in 0..40 {
            let r2 = ((i as f64 - 20.0).powi(2) + (j as f64 - 20.0).powi(2)) / 8.0;
            g.inject(i, j, (-r2).exp());
        }
    }
    // The conserved form is defined from the first completed step.
    g.step();
    let w0 = g.energy().value();
    let mut worst: f64 = 0.0;
    for _ in 0..600 {
        g.step();
        worst = worst.max(((g.energy().value() - w0) / w0).abs());
    }
    assert!(worst < 1e-6, "relative energy drift {worst} exceeds 1e-6");
}

/// In a conducting region the energy lost equals the Joule heating `sum sigma E^2 dt`.
#[test]
fn energy_balance_with_conduction() {
    let cfg = GridConfig {
        nx: 40,
        ny: 40,
        dx: Length::new(DX),
        courant: COURANT,
        polarization: Polarization::Tm,
        x_edge: Edge::Pec,
        y_edge: Edge::Pec,
        pml_reflection: 1e-8,
    };
    let mut g = Grid::new(cfg).expect("valid grid");
    g.set_columns(
        0..40,
        CellMaterial {
            eps_r: 1.0,
            mu_r: 1.0,
            sigma: 0.03,
        },
    );
    for j in 0..40 {
        for i in 0..40 {
            let r2 = ((i as f64 - 20.0).powi(2) + (j as f64 - 20.0).powi(2)) / 8.0;
            g.inject(i, j, (-r2).exp());
        }
    }
    g.step();
    let w0 = g.energy().value();
    let dt = g.time_step().value();
    let mut joule = 0.0;
    let mut loss_prev = g.loss_power();
    for _ in 0..600 {
        g.step();
        let loss_now = g.loss_power();
        joule += 0.5 * (loss_prev + loss_now) * dt;
        loss_prev = loss_now;
    }
    let dw = w0 - g.energy().value();
    let rel = (dw - joule).abs() / joule;
    assert!(
        rel < 0.05,
        "energy drop {dw}, Joule heat {joule}, rel {rel}"
    );
}
