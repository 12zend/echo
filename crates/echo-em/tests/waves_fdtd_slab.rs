//! FDTD reflection and transmission: the absorbing layer against a long reference domain,
//! and a dielectric slab against the Airy formula for a lossless slab at normal incidence.
//!
//! Expected values come from the analytic multiple-reflection (Airy) formula of Born and Wolf,
//! *Principles of Optics*, 7th ed., Cambridge UP, 1999, section 1.6 (edition to be confirmed),
//! and from the difference between two runs of the same grid, one with and one without the
//! object. Neither depends on the update code.
//!
//! Terms: PH-07-032, PH-07-033

use echo_core::units::Length;
use echo_em::waves::fdtd::{CellMaterial, Edge, Grid, GridConfig, Polarization};

const DX: f64 = 1.0e-3;
const COURANT: f64 = 0.5;

fn cfg(nx: usize, x_edge: Edge) -> GridConfig {
    GridConfig {
        nx,
        ny: 4,
        dx: Length::new(DX),
        courant: COURANT,
        polarization: Polarization::Tm,
        x_edge,
        y_edge: Edge::Periodic,
        pml_reflection: 1e-8,
    }
}

/// Records the primary field at `probe` for `total` steps while a pulse is launched from
/// column `src`. The pulse is `gaussian` in step index, peak 1 V/m.
fn record_pulse(g: &mut Grid, src: usize, probe: usize, total: usize) -> Vec<f64> {
    let mut rec = Vec::with_capacity(total);
    for n in 1..=total {
        g.step();
        let s = (-(((n as f64) - 60.0) / 15.0).powi(2) / 2.0).exp();
        for j in 0..g.ny() {
            g.inject(src, j, s);
        }
        rec.push(g.primary(probe, 0));
    }
    rec
}

#[test]
fn absorbing_layer_reflects_less_than_minus_fifty_db() {
    // Reference: the same source and probe in a domain so long that the far absorber's
    // reflection cannot reach the probe within the run. Test: the short domain.
    let total = 800;
    let mut short = Grid::new(cfg(300, Edge::Pml(30))).expect("valid grid");
    let mut long = Grid::new(cfg(900, Edge::Pml(30))).expect("valid grid");
    let a = record_pulse(&mut short, 60, 150, total);
    let b = record_pulse(&mut long, 60, 150, total);
    let peak_inc = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let peak_diff = a
        .iter()
        .zip(&b)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    let db = 20.0 * (peak_diff / peak_inc).log10();
    eprintln!("absorber reflection {db:.1} dB");
    assert!(
        db < -50.0,
        "absorber reflection {db} dB, expected below -50 dB"
    );
}

/// Airy formula: reflection and transmission magnitudes of a lossless slab of relative
/// permittivity `eps_r` and thickness `d` at a wavelength `lambda0`, normal incidence.
fn airy_magnitudes(eps_r: f64, d_over_lambda: f64) -> (f64, f64) {
    let n = eps_r.sqrt();
    let r12 = (1.0 - n) / (1.0 + n);
    let theta = 2.0 * std::f64::consts::PI * n * d_over_lambda;
    // |1 - r^2 e^{2 i theta}|^2 = 1 - 2 r^2 cos(2 theta) + r^4
    let r2 = r12 * r12;
    let den = (1.0 - 2.0 * r2 * (2.0 * theta).cos() + r2 * r2).sqrt();
    let num_r = r12.abs() * (2.0 - 2.0 * (2.0 * theta).cos()).sqrt();
    (num_r / den, (1.0 - r2) / den)
}

/// Complex steady-state amplitude of a recording over the last `window` samples.
fn phasor(rec: &[f64], omega_dt: f64, window: usize) -> f64 {
    let start = rec.len() - window;
    let (mut re, mut im) = (0.0, 0.0);
    for (idx, v) in rec.iter().enumerate().skip(start) {
        let ph = omega_dt * (idx + 1) as f64;
        re += v * ph.cos();
        im -= v * ph.sin();
    }
    (re * re + im * im).sqrt()
}

#[test]
fn dielectric_slab_matches_airy_reflection_and_transmission() {
    // lambda0 = 40 cells, so the period is P = 80 steps (S = 1/2).
    let period = 80usize;
    let omega_dt = 2.0 * std::f64::consts::PI / period as f64;
    let total = 1600;
    let ramp = 3 * period;
    let window = 4 * period;
    let src = 60;
    let (front, back) = (150, 250);
    let cw = |g: &mut Grid| -> (Vec<f64>, Vec<f64>) {
        let mut rf = Vec::with_capacity(total);
        let mut rb = Vec::with_capacity(total);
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
            rb.push(g.primary(back, 0));
        }
        (rf, rb)
    };
    let mut reference = Grid::new(cfg(400, Edge::Pml(30))).expect("valid grid");
    let (ref_front, ref_back) = cw(&mut reference);
    let mut slab = Grid::new(cfg(400, Edge::Pml(30))).expect("valid grid");
    slab.set_columns(
        200..207,
        CellMaterial {
            eps_r: 4.0,
            mu_r: 1.0,
            sigma: 0.0,
        },
    );
    let (slab_front, slab_back) = cw(&mut slab);

    // Reflected wave at the front probe is the difference of the two runs.
    let diff: Vec<f64> = slab_front
        .iter()
        .zip(&ref_front)
        .map(|(s, r)| s - r)
        .collect();
    let refl = phasor(&diff, omega_dt, window) / phasor(&ref_front, omega_dt, window);
    let trans = phasor(&slab_back, omega_dt, window) / phasor(&ref_back, omega_dt, window);
    let (r_airy, t_airy) = airy_magnitudes(4.0, 7.0 / 40.0);
    eprintln!("slab |r| {refl:.5} airy {r_airy:.5}, |t| {trans:.5} airy {t_airy:.5}");
    assert!(
        (refl - r_airy).abs() / r_airy < 0.03,
        "|r| {refl} vs Airy {r_airy}"
    );
    assert!(
        (trans - t_airy).abs() / t_airy < 0.03,
        "|t| {trans} vs Airy {t_airy}"
    );
    // Lossless slab: no energy is lost, so R + T = 1 (Airy magnitudes satisfy this exactly).
    let balance = refl * refl + trans * trans;
    assert!((balance - 1.0).abs() < 0.05, "R + T = {balance}");
}
