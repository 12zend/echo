//! Convergence order of the real oscillator integrator (`echo_mech::oscillator::verlet_step`),
//! estimated with `echo_validate::estimate_order` from four step sizes.
//!
//! Error at t = 10 for ω = 1 (unit mass and spring constant): |x_n − cos 10|. The exact
//! discrete phase error is ≈ 10 · θ²/24, which is O(h²), so the order should be 2.
//!
//! Terms: PH-30-014, PH-30-023

use echo_core::units::{Length, Mass, Time, Velocity};
use echo_mech::oscillator::{SpringConstant, verlet_step};
use echo_validate::estimate_order;

const T_END: f64 = 10.0;
const STEPS: [f64; 4] = [0.1, 0.05, 0.025, 0.0125];

/// Position error at `T_END` for step `h`, starting from rest at x = 1 with ω = 1.
fn position_error(h: f64) -> f64 {
    let (m, k) = (Mass::new(1.0), SpringConstant::new(1.0));
    let n = (T_END / h).round() as usize;
    let mut x = Length::new(1.0);
    let mut v = Velocity::new(0.0);
    for _ in 0..n {
        (x, v) = verlet_step(x, v, Time::new(h), m, k);
    }
    (x.value() - T_END.cos()).abs()
}

#[test]
fn verlet_position_error_is_second_order() {
    let err: Vec<f64> = STEPS.iter().map(|&h| position_error(h)).collect();
    let est = estimate_order(&STEPS, &err);
    assert!(
        est.within(2.0, 0.1),
        "Verlet order {} (r2 {}), local {:?}, errors {:?}",
        est.order,
        est.r_squared,
        est.local_orders,
        err
    );
    assert!(est.r_squared > 0.999);
}
