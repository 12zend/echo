//! Parallel-plate TM_1 mode in FDTD: propagation above cutoff, evanescent decay below
//! cutoff, against the continuum dispersion relation of the plates (Pozar, *Microwave
//! Engineering*, 4th ed., section 3.3; edition to be confirmed).
//!
//! Terms: PH-07-067, PH-07-023

use echo_core::units::{Frequency, Length};
use echo_em::plasma::constants::SPEED_OF_LIGHT;
use echo_em::waves::fdtd::{Edge, Grid, GridConfig, Polarization};
use echo_em::waves::waveguide::{PlateMode, cutoff_frequency, plate_mode};

const DX: f64 = 1.0e-3;

/// Steady-state phasor of the primary field at `(i, j)`, over the last four periods.
fn steady_phasor(rec: &[f64], omega_dt: f64, period: usize) -> (f64, f64) {
    let start = rec.len() - 4 * period;
    let (mut re, mut im) = (0.0, 0.0);
    for (idx, v) in rec.iter().enumerate().skip(start) {
        let ph = omega_dt * (idx + 1) as f64;
        re += v * ph.cos();
        im -= v * ph.sin();
    }
    (re, im)
}

/// Runs a TM_1 wave between plates `ny - 1` cells apart at a frequency giving `lambda = 40`
/// cells in vacuum. Returns the two steady-state phasors at the probes `p1` and `p2` on
/// the plate midline.
fn plate_run(ny: usize, p1: usize, p2: usize) -> ((f64, f64), (f64, f64)) {
    let period = 80usize; // steps per period, lambda = P S dx = 40 dx
    let omega_dt = 2.0 * std::f64::consts::PI / period as f64;
    let mut g = Grid::new(GridConfig {
        nx: 300,
        ny,
        dx: Length::new(DX),
        courant: 0.5,
        polarization: Polarization::Tm,
        x_edge: Edge::Pml(30),
        y_edge: Edge::Pec,
        pml_reflection: 1e-8,
    })
    .expect("valid grid");
    let b_cells = ny - 1;
    let mid = b_cells / 2;
    let total = 1200;
    let ramp = 3 * period;
    let src = 40;
    let mut r1 = Vec::with_capacity(total);
    let mut r2 = Vec::with_capacity(total);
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
        for j in 0..ny {
            // TM_1 profile sin(pi y / b), exact for the discrete PEC walls.
            let prof = (std::f64::consts::PI * j as f64 / b_cells as f64).sin();
            g.inject(src, j, s * prof);
        }
        r1.push(g.primary(p1, mid));
        r2.push(g.primary(p2, mid));
    }
    (
        steady_phasor(&r1, omega_dt, period),
        steady_phasor(&r2, omega_dt, period),
    )
}

#[test]
fn cutoff_of_tm1_is_c_over_two_b() {
    let b = Length::new(26.0 * DX);
    let fc = cutoff_frequency(1, b).expect("valid").value();
    let exact = SPEED_OF_LIGHT / (2.0 * 26.0 * DX);
    assert!((fc - exact).abs() / exact < 1e-12);
}

#[test]
fn above_cutoff_the_phase_constant_matches_the_plate_dispersion() {
    // ny = 27: b = 26 cells, f / f_c = 2 b / lambda = 1.3.
    let ((re1, im1), (re2, im2)) = plate_run(27, 100, 130);
    // A ~ exp(-i beta x) for a wave in +x; the phase difference over 30 cells is -beta * 30 dx.
    let cross_re = re2 * re1 + im2 * im1;
    let cross_im = im2 * re1 - re2 * im1;
    let beta_meas = -cross_im.atan2(cross_re) / (30.0 * DX);
    let f = SPEED_OF_LIGHT / (40.0 * DX);
    let mode = plate_mode(1, Length::new(26.0 * DX), Frequency::new(f)).expect("valid");
    let PlateMode::Propagating { beta } = mode else {
        panic!("expected a propagating mode at 1.3 f_c");
    };
    let beta_exact = beta.value();
    let rel = (beta_meas - beta_exact).abs() / beta_exact;
    eprintln!("above cutoff: beta measured {beta_meas:.5}, analytic {beta_exact:.5}");
    assert!(rel < 0.02, "beta relative error {rel}");
}

#[test]
fn below_cutoff_the_mode_decays_at_the_evanescent_rate() {
    // ny = 11: b = 10 cells, f / f_c = 0.5.
    let ((re1, im1), (re2, im2)) = plate_run(11, 55, 65);
    let a1 = (re1 * re1 + im1 * im1).sqrt();
    let a2 = (re2 * re2 + im2 * im2).sqrt();
    let measured = (a2 / a1).ln() / (-10.0 * DX);
    let f = SPEED_OF_LIGHT / (40.0 * DX);
    let mode = plate_mode(1, Length::new(10.0 * DX), Frequency::new(f)).expect("valid");
    let PlateMode::Evanescent { alpha } = mode else {
        panic!("expected an evanescent mode at 0.5 f_c");
    };
    let alpha_exact = alpha.value();
    let rel = (measured - alpha_exact).abs() / alpha_exact;
    eprintln!("below cutoff: alpha measured {measured:.5}, analytic {alpha_exact:.5}");
    assert!(rel < 0.05, "alpha relative error {rel}");
}
