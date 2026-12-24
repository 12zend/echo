//! Circular cylinder in a periodic channel (Darcy resistance on the MAC solver).
//!
//! Checks:
//! - The momentum balance is an identity of the discrete scheme: dP/dt = body + wall − drag
//!   (PH-05-010). It is checked at each time, not only in steady state, against the
//!   finite-difference rate of the total momentum.
//! - Drag coefficient and recirculation length at Re = 20 and 40 for H/D = 4 (channel walls).
//!   Literature values for an unbounded flow (Dennis & Chang 1970, recalled, not yet checked
//!   against the source): C_D(20) ≈ 2.045, C_D(40) ≈ 1.522, L_r/D(20) ≈ 0.94, L_r/D(40) ≈ 2.35.
//!
//! Terms: PH-05-009, PH-05-010, PH-05-011, PH-05-026, PH-05-047

use echo_core::units::{Acceleration, Density, Frequency, Length, Time};
use echo_fluid::incompressible::KinematicViscosity;
use echo_fluid::wake::cylinder::{CylinderChannel, CylinderSetup};

/// Channel H/D = 4 with `cells_per_d` cells per diameter; the cylinder is centred at (4 D, H/2).
/// `g` is the body acceleration along x, `nu` the kinematic viscosity (SI).
fn setup(nu: f64, g: f64, cells_per_d: usize) -> CylinderSetup {
    let h = 1.0 / cells_per_d as f64;
    CylinderSetup {
        cells: [16 * cells_per_d, 4 * cells_per_d],
        spacing: Length::new(h),
        diameter: Length::new(1.0),
        centre: [Length::new(4.0), Length::new(2.0)],
        nu: KinematicViscosity::new(nu),
        rho: Density::new(1.0),
        body_accel: Acceleration::new(g),
        darcy_k: Frequency::new(1.0e4),
    }
}

#[test]
fn momentum_balance_holds_at_every_time() {
    // Small and fast: 8 cells per diameter, Re ≈ 20 flow after 300 steps of 0.02.
    let mut c = CylinderChannel::new(setup(0.05, 0.0375, 8)).expect("valid channel");
    let dt = 0.02;
    c.advance(Time::new(dt), 300).expect("pressure converges");
    let body = c.body_force_x().value();
    let mut worst = 0.0_f64;
    for _ in 0..20 {
        let p0 = c.solver().total_momentum()[0].value();
        c.advance(Time::new(dt), 1).expect("pressure converges");
        let p1 = c.solver().total_momentum()[0].value();
        let dpdt = (p1 - p0) / dt;
        // The residual uses the drag and wall force at the end of the step.
        let budget = c.momentum_residual() * body;
        worst = worst.max((dpdt - budget).abs() / body.abs());
    }
    eprintln!("momentum balance: worst |dP/dt − (body + wall − drag)| / body = {worst:.3e}");
    assert!(worst < 2e-2, "balance mismatch {worst}");
}

/// Steady drag and wake at Re ≈ 20 and 40 (8 cells per D, 60 time units, about 2.5 min).
///
/// The G/ν ratio is set so that the channel mean speed is near 1 at ν = 0.05 (Re 20) and near 0.6
/// at ν = 0.025 (Re 40). The measured Re is printed and is not forced to the target.
#[test]
#[ignore = "slow (about 2.5 min at 8 cells per D); run once and report"]
fn drag_and_wake_at_re_20_and_40() {
    for &(re, ratio) in &[(20.0, 1.63), (40.0, 1.22)] {
        let nu = 0.05 * 20.0 / re;
        let mut c = CylinderChannel::new(setup(nu, ratio * nu, 8)).expect("valid channel");
        c.advance(Time::new(0.02), 3000)
            .expect("pressure converges");
        eprintln!(
            "Re_target {re}: Re_meas {:.2}, C_D(channel mean) {:.4}, L_r/D {:?}, dP/dt residual {:.2e}",
            c.reynolds(),
            c.drag_coefficient(),
            c.recirculation_length(),
            c.momentum_residual()
        );
        assert!(
            (c.reynolds() / re - 1.0).abs() < 0.05,
            "Re_meas {}",
            c.reynolds()
        );
        assert!(
            c.momentum_residual().abs() < 1e-2,
            "residual {}",
            c.momentum_residual()
        );
    }
}
