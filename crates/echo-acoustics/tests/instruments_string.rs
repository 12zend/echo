//! Tests for the vibrating string (PH-17-035).
//! Expected values are independent of the implementation: the closed-form mode
//! frequencies, the exact hinged-end stiff-string law, and a zero-crossing measurement
//! of the time-domain solver.

use echo_acoustics::instruments::string::{
    LeapfrogString, bending_rate, ideal_frequency, inharmonicity, stiff_frequency,
};
use echo_acoustics::instruments::{InstrumentError, LinearDensity};
use echo_core::units::{Force, Length, Pressure, Velocity};

const LENGTH: f64 = 0.650;
const TENSION: f64 = 70.0;
const MU: f64 = 5.00e-4;

fn mu() -> LinearDensity {
    LinearDensity::new(MU)
}

/// Period of a signal from the mean spacing of its downward zero crossings (time in s).
fn measured_frequency(samples: &[(f64, f64)]) -> f64 {
    let mut crossings = Vec::new();
    for w in samples.windows(2) {
        let (t0, y0) = w[0];
        let (t1, y1) = w[1];
        if y0 > 0.0 && y1 <= 0.0 {
            crossings.push(t0 + (t1 - t0) * y0 / (y0 - y1));
        }
    }
    assert!(crossings.len() >= 4, "too few periods recorded");
    let span = crossings[crossings.len() - 1] - crossings[0];
    (crossings.len() - 1) as f64 / span
}

#[test]
fn ideal_fundamental_matches_hand_value() {
    // v = sqrt(70 / 5e-4) = 374.166 m/s, f1 = v / (2 L) = 287.82 Hz.
    let f1 = ideal_frequency(Length::new(LENGTH), Force::new(TENSION), mu(), 1)
        .expect("mode 1 is valid")
        .value();
    assert!((f1 - 287.82).abs() < 0.01, "f1 = {f1}");
    let f3 = ideal_frequency(Length::new(LENGTH), Force::new(TENSION), mu(), 3)
        .expect("mode 3 is valid")
        .value();
    assert!((f3 / f1 - 3.0).abs() < 1e-12, "harmonic ratio {}", f3 / f1);
}

#[test]
fn zero_mode_is_rejected() {
    let r = ideal_frequency(Length::new(LENGTH), Force::new(TENSION), mu(), 0);
    assert_eq!(r, Err(InstrumentError::ModeZero));
}

#[test]
fn ideal_string_solver_converges_second_order() {
    // Time-domain solution at Courant number 0.5, mode 1 and mode 2, cells 50, 100, 200.
    // The exact value is the closed form from the test above. Halving the cell size must
    // reduce the relative error by about 4.
    let speed = Velocity::new((TENSION / MU).sqrt());
    let zero_bending = bending_rate(Pressure::new(0.0), Length::new(1e-3), mu());
    for mode in [1_u32, 2] {
        let exact = f64::from(mode) * (TENSION / MU).sqrt() / (2.0 * LENGTH);
        let mut errors = Vec::new();
        for cells in [50_usize, 100, 200] {
            let mut s =
                LeapfrogString::new(cells, Length::new(LENGTH), speed, zero_bending, 0.5, mode)
                    .expect("valid solver");
            let dt = s.time_step().value();
            let probe = cells / (4 * mode as usize);
            let steps = (40.0 / exact / dt) as u64;
            let mut samples = Vec::with_capacity(steps as usize);
            for _ in 0..steps {
                s.step();
                samples.push((s.time().value(), s.displacement(probe).value()));
            }
            let f = measured_frequency(&samples);
            errors.push((f - exact).abs() / exact);
        }
        assert!(errors[0] < 5e-4, "mode {mode}: coarse error {}", errors[0]);
        let ratio1 = errors[0] / errors[1];
        let ratio2 = errors[1] / errors[2];
        assert!((3.2..4.8).contains(&ratio1), "mode {mode}: ratio {ratio1}");
        assert!((3.2..4.8).contains(&ratio2), "mode {mode}: ratio {ratio2}");
    }
}

#[test]
fn inharmonicity_and_stiff_law_match_hinged_closed_form() {
    // Steel string, d = 1.58 mm, E = 200 GPa (typical steel; the value is an input here).
    let e = Pressure::new(200.0e9);
    let d = Length::new(1.58e-3);
    let t = Force::new(TENSION);
    let l = Length::new(LENGTH);
    let b = inharmonicity(e, d, t, l);
    // Closed form for hinged ends: f_n = n/(2L) sqrt(T/μ) sqrt(1 + (EI/T)(nπ/L)²).
    let i = std::f64::consts::PI * 1.58e-3_f64.powi(4) / 64.0;
    for n in 1_u32..=6 {
        let nf = f64::from(n);
        let k = nf * std::f64::consts::PI / LENGTH;
        let omega_sq = (TENSION / MU) * k * k + (200.0e9 * i / MU) * k.powi(4);
        let exact = omega_sq.sqrt() / (2.0 * std::f64::consts::PI);
        let f1 = ideal_frequency(l, t, mu(), 1).expect("valid").value();
        let got = stiff_frequency(echo_core::units::Frequency::new(f1), b, n)
            .expect("valid")
            .value();
        assert!(
            (got - exact).abs() / exact < 1e-10,
            "n = {n}: stiff law {got} vs closed form {exact}"
        );
    }
    // B itself: (EI/T)(π/L)² must agree with the formula used by inharmonicity().
    let b_direct = (200.0e9 * i / TENSION) * (std::f64::consts::PI / LENGTH).powi(2);
    assert!((b - b_direct).abs() / b_direct < 1e-12);
}

#[test]
fn stiff_string_solver_matches_stiff_law() {
    // Bending term in the time-domain solver against the closed-form stiff law.
    let e = Pressure::new(200.0e9);
    let d = Length::new(1.58e-3);
    let t = Force::new(TENSION);
    let l = Length::new(LENGTH);
    let kappa = bending_rate(e, d, mu());
    let b = inharmonicity(e, d, t, l);
    let f1 = ideal_frequency(l, t, mu(), 1).expect("valid").value();
    let cells = 80_usize;
    let speed = Velocity::new((TENSION / MU).sqrt());
    for mode in [1_u32, 2] {
        let mut s = LeapfrogString::new(cells, l, speed, kappa, 0.1, mode).expect("stable");
        let dt = s.time_step().value();
        let exact = stiff_frequency(echo_core::units::Frequency::new(f1), b, mode)
            .expect("valid")
            .value();
        let probe = cells / (4 * mode as usize);
        let steps = (40.0 / exact / dt) as u64;
        let mut samples = Vec::with_capacity(steps as usize);
        for _ in 0..steps {
            s.step();
            samples.push((s.time().value(), s.displacement(probe).value()));
        }
        let f = measured_frequency(&samples);
        let rel = (f - exact).abs() / exact;
        assert!(
            rel < 3e-3,
            "mode {mode}: measured {f}, stiff law {exact}, rel {rel}"
        );
        // The ideal law must be clearly off for mode 2, so the test sees the bending term.
        if mode == 2 {
            let ideal = 2.0 * f1;
            assert!(
                (ideal - exact).abs() / exact > 0.02,
                "B too small to test bending"
            );
        }
    }
}

#[test]
fn unstable_bending_step_is_rejected() {
    // A coarse grid with stiff bending cannot use the explicit step at Courant 1.
    let e = Pressure::new(200.0e9);
    let kappa = bending_rate(e, Length::new(1.58e-3), mu());
    let r = LeapfrogString::new(
        80,
        Length::new(LENGTH),
        Velocity::new((TENSION / MU).sqrt()),
        kappa,
        1.0,
        1,
    );
    assert!(matches!(r, Err(InstrumentError::OutOfRange(_))));
}
