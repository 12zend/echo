//! Skin depth and the propagation constant of a conductor, checked against a literature
//! value (copper at 1 MHz) and against an FDTD run through a conducting region.
//!
//! Literature: copper conductivity 5.8e7 S m^-1 (IACS, Matula 1979, J. Phys. Chem. Ref. Data
//! 8, 1147; edition to be confirmed). Skin depth of copper at 1 MHz is about 66 um
//! (Ramo, Whinnery and Van Duzer, 3rd ed.; to be confirmed).
//!
//! Terms: PH-07-038, PH-07-023

use echo_core::units::{Frequency, Length};
use echo_em::plasma::constants::SPEED_OF_LIGHT;
use echo_em::waves::fdtd::{CellMaterial, Edge, Grid, GridConfig, Polarization};
use echo_em::waves::skin::{Conductivity, propagation_constant, skin_depth, wire_ac_dc_ratio};

#[test]
fn copper_skin_depth_at_one_megahertz() {
    let sigma = Conductivity::new(5.8e7);
    let delta = skin_depth(Frequency::new(1.0e6), sigma, 1.0)
        .expect("valid")
        .value();
    // Literature value 66 um.
    assert!(
        (delta - 66.1e-6).abs() / 66.1e-6 < 0.01,
        "delta = {delta} m"
    );
}

#[test]
fn good_conductor_has_alpha_equal_beta_equal_inverse_skin_depth() {
    let f = Frequency::new(1.0e6);
    let sigma = Conductivity::new(5.8e7);
    let delta = skin_depth(f, sigma, 1.0).expect("valid").value();
    let (alpha, beta) = propagation_constant(f, sigma, 1.0, 1.0).expect("valid");
    // Exact lossy-medium constants: alpha = beta = 1/delta up to (sigma/omega eps)^-1 corrections.
    assert!((alpha.value() * delta - 1.0).abs() < 1e-6);
    assert!((beta.value() * delta - 1.0).abs() < 1e-6);
}

#[test]
fn wire_resistance_ratio_is_outside_its_domain_for_thin_skin() {
    let r = wire_ac_dc_ratio(Length::new(1e-3), Length::new(2e-4));
    assert!(r.is_err(), "a = 5 delta must be rejected");
    let ok = wire_ac_dc_ratio(Length::new(1e-3), Length::new(1e-4)).expect("a = 10 delta");
    assert!((ok - (5.0 + 0.25)).abs() < 1e-12);
}

#[test]
fn fdtd_wave_in_a_conductor_decays_and_shifts_in_phase_as_the_lossy_medium_predicts() {
    let dx = 1.0e-3;
    // lambda0 = 40 cells; sigma/(omega eps0) = 1 at this frequency.
    let f = SPEED_OF_LIGHT / (40.0 * dx);
    let omega = 2.0 * std::f64::consts::PI * f;
    let sigma = omega * echo_em::plasma::constants::EPSILON_0;
    let (alpha, beta) =
        propagation_constant(Frequency::new(f), Conductivity::new(sigma), 1.0, 1.0).expect("valid");
    let mut g = Grid::new(GridConfig {
        nx: 400,
        ny: 4,
        dx: Length::new(dx),
        courant: 0.5,
        polarization: Polarization::Tm,
        x_edge: Edge::Pml(30),
        y_edge: Edge::Periodic,
        pml_reflection: 1e-8,
    })
    .expect("valid grid");
    g.set_columns(
        100..340,
        CellMaterial {
            eps_r: 1.0,
            mu_r: 1.0,
            sigma,
        },
    );
    let period = 80usize;
    let omega_dt = 2.0 * std::f64::consts::PI / period as f64;
    let total = 3000;
    let ramp = 3 * period;
    let (p1, p2) = (120, 130);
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
        for j in 0..g.ny() {
            g.inject(60, j, s);
        }
        r1.push(g.primary(p1, 0));
        r2.push(g.primary(p2, 0));
    }
    let window = 4 * period;
    let phasor = |rec: &[f64]| {
        let (mut re, mut im) = (0.0, 0.0);
        for (idx, v) in rec.iter().enumerate().skip(total - window) {
            let ph = omega_dt * (idx + 1) as f64;
            re += v * ph.cos();
            im -= v * ph.sin();
        }
        (re, im)
    };
    let (a1r, a1i) = phasor(&r1);
    let (a2r, a2i) = phasor(&r2);
    let amp_ratio = ((a2r * a2r + a2i * a2i) / (a1r * a1r + a1i * a1i)).sqrt();
    let cross_re = a2r * a1r + a2i * a1i;
    let cross_im = a2i * a1r - a2r * a1i;
    let phase = -cross_im.atan2(cross_re);
    let d = 10.0 * dx;
    let amp_exact = (-alpha.value() * d).exp();
    let phase_exact = (beta.value() * d) % (2.0 * std::f64::consts::PI);
    eprintln!(
        "conductor: amp ratio {amp_ratio:.5} vs {amp_exact:.5}; phase {phase:.4} vs {phase_exact:.4}"
    );
    assert!(
        (amp_ratio - amp_exact).abs() / amp_exact < 0.03,
        "amplitude"
    );
    // measured phase is beta d (mod 2 pi) by construction, same convention as phase_exact
    let dphi = (phase - phase_exact).rem_euclid(2.0 * std::f64::consts::PI);
    let dphi = dphi.min(2.0 * std::f64::consts::PI - dphi);
    assert!(dphi < 0.05, "phase difference {dphi} rad");
}
