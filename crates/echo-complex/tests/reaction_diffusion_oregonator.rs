//! Oregonator (BZ oscillator): the limit-cycle period from the module's RK4 integrator is checked
//! against an independent adaptive Bogacki–Shampine 3(2) integration written inside this test.
//!
//! The constants below are not checked against the source of Field & Noyes (1974): they are
//! marked as unverified in the report and are used only to test the numerics.
//!
//! Terms: PH-11-032

use echo_complex::reaction_diffusion::Oregonator;

/// Unverified test constants (see module comment).
/// Terms: PH-11-032
const OREG: Oregonator = Oregonator {
    eps: 0.0099,
    eps2: 2.0e-5,
    q: 8.0e-4,
    f: 1.0,
};

/// Right-hand side written in this test, from the equations in card PH-11-032 (independent of
/// the module's `rhs`, so an error there is caught).
/// Terms: PH-11-032
fn rhs_by_hand(p: [f64; 4], s: [f64; 3]) -> [f64; 3] {
    let (eps, eps2, q, f) = (p[0], p[1], p[2], p[3]);
    let (x, y, z) = (s[0], s[1], s[2]);
    [
        (q * y - x * y + x - x * x) / eps,
        (-q * y - x * y + f * z) / eps2,
        x - z,
    ]
}

/// Upward crossings of `x` through `level`, with linear interpolation of the crossing time.
/// Terms: PH-11-032
fn record_crossing(prev: (f64, f64), next: (f64, f64), level: f64, out: &mut Vec<f64>) {
    let (t0, x0) = prev;
    let (t1, x1) = next;
    if x0 < level && x1 >= level {
        out.push(t0 + (level - x0) / (x1 - x0) * (t1 - t0));
    }
}

/// Period from crossing times after a transient: mean spacing of the later crossings.
/// Terms: PH-11-032
fn period_from(crossings: &[f64]) -> Option<f64> {
    let skip = 3;
    if crossings.len() < skip + 3 {
        return None;
    }
    let c = &crossings[skip..];
    Some((c[c.len() - 1] - c[0]) / (c.len() - 1) as f64)
}

/// Fixed-step RK4 of the module, recording crossings of x during `[0, t_end]`.
/// Terms: PH-11-032
fn crossings_rk4(o: &Oregonator, s0: [f64; 3], dt: f64, t_end: f64, level: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let mut s = s0;
    let mut t = 0.0;
    while t < t_end {
        let next = o.rk4_step(s, dt);
        record_crossing((t, s[0]), (t + dt, next[0]), level, &mut out);
        s = next;
        t += dt;
    }
    out
}

/// Adaptive Bogacki–Shampine 3(2) integration written here as the independent reference.
/// Tableau: c = (0, 1/2, 3/4, 1); b3 = (2/9, 1/3, 4/9, 0); b2 = (7/24, 1/4, 1/3, 1/8).
/// Terms: PH-11-032
fn crossings_reference(p: [f64; 4], s0: [f64; 3], t_end: f64, level: f64) -> Vec<f64> {
    let (rtol, atol) = (1e-9, 1e-12);
    let mut out = Vec::new();
    let mut s = s0;
    let mut t = 0.0;
    let mut h: f64 = 1e-6;
    while t < t_end {
        h = h.min(t_end - t);
        let k1 = rhs_by_hand(p, s);
        let s2: [f64; 3] = std::array::from_fn(|c| s[c] + 0.5 * h * k1[c]);
        let k2 = rhs_by_hand(p, s2);
        let s3: [f64; 3] = std::array::from_fn(|c| s[c] + 0.75 * h * k2[c]);
        let k3 = rhs_by_hand(p, s3);
        let y3: [f64; 3] = std::array::from_fn(|c| {
            s[c] + h * (2.0 / 9.0 * k1[c] + 1.0 / 3.0 * k2[c] + 4.0 / 9.0 * k3[c])
        });
        let k4 = rhs_by_hand(p, y3);
        let y2: [f64; 3] = std::array::from_fn(|c| {
            s[c] + h * (7.0 / 24.0 * k1[c] + 0.25 * k2[c] + 1.0 / 3.0 * k3[c] + 0.125 * k4[c])
        });
        let mut err: f64 = 0.0;
        for c in 0..3 {
            let scale = atol + rtol * s[c].abs().max(y3[c].abs());
            err = err.max(((y3[c] - y2[c]) / scale).abs());
        }
        if err <= 1.0 {
            record_crossing((t, s[0]), (t + h, y3[0]), level, &mut out);
            t += h;
            s = y3;
        }
        let factor = if err == 0.0 {
            4.0
        } else {
            (0.9 * err.powf(-1.0 / 3.0)).clamp(0.2, 4.0)
        };
        h *= factor;
    }
    out
}

/// The module's rhs agrees with the hand-written rhs at a generic point.
/// Terms: PH-11-032
#[test]
fn module_rhs_matches_the_equations() {
    let s = [0.3, 0.2, 0.7];
    let a = OREG.rhs(s);
    let b = rhs_by_hand([OREG.eps, OREG.eps2, OREG.q, OREG.f], s);
    for c in 0..3 {
        assert!(
            (a[c] - b[c]).abs() <= 1e-9 * b[c].abs().max(1.0),
            "component {c}: {} vs {}",
            a[c],
            b[c]
        );
    }
}

/// The chosen constants give a limit cycle (sustained oscillation), not a steady state.
/// Terms: PH-11-032
#[test]
fn oregonator_oscillates() {
    let s0 = [0.5, 0.5, 0.5];
    let cross = crossings_rk4(&OREG, s0, 5e-6, 40.0, 0.05);
    assert!(cross.len() >= 6, "only {} crossings", cross.len());
}

/// The RK4 period agrees with the independent adaptive reference to 1e-4 relative.
/// Terms: PH-11-032
#[test]
fn period_matches_independent_adaptive_integration() {
    let s0 = [0.5, 0.5, 0.5];
    let level = 0.05;
    let t_end = 40.0; // period is about 5.1 in these units; need 8 crossings
    let p = [OREG.eps, OREG.eps2, OREG.q, OREG.f];
    let t_rk4 = period_from(&crossings_rk4(&OREG, s0, 5e-6, t_end, level)).expect("rk4 period");
    let t_ref = period_from(&crossings_reference(p, s0, t_end, level)).expect("reference period");
    let rel = (t_rk4 - t_ref).abs() / t_ref;
    eprintln!("period rk4 {t_rk4:.8} reference {t_ref:.8} relative {rel:.3e}");
    assert!(
        rel < 1e-4,
        "rk4 {t_rk4} vs reference {t_ref} (relative {rel})"
    );
}

/// Halving the step reduces the RK4 period error, so the agreement is not an accident of step size.
/// Terms: PH-11-032
#[test]
fn rk4_period_converges_with_step() {
    let s0 = [0.5, 0.5, 0.5];
    let level = 0.05;
    let t_end = 40.0; // period is about 5.1 in these units; need 8 crossings
    let p = [OREG.eps, OREG.eps2, OREG.q, OREG.f];
    let t_ref = period_from(&crossings_reference(p, s0, t_end, level)).expect("reference period");
    let e1 = (period_from(&crossings_rk4(&OREG, s0, 1e-5, t_end, level)).unwrap() - t_ref).abs();
    let e2 = (period_from(&crossings_rk4(&OREG, s0, 5e-6, t_end, level)).unwrap() - t_ref).abs();
    // Crossing times are linearly interpolated, so the period error is second order in dt:
    // halving dt should reduce it by about 4 (observed ratio is recorded in the report).
    eprintln!(
        "period error dt=1e-5: {e1:.3e}, dt=5e-6: {e2:.3e}, ratio {:.2}",
        e1 / e2
    );
    assert!(
        e1 / e2 > 3.0,
        "error did not shrink at second-order rate: {e1} -> {e2}"
    );
}
