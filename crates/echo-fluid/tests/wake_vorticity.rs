//! Vorticity of a Lamb–Oseen vortex sampled on the MAC grid.
//!
//! Reference (analytic, independent of the discrete curl): the Lamb–Oseen vortex
//! with circulation Γ and core radius r_c, centred in a box of side 1 (Lamb 1932; Oseen 1912):
//! ω(r) = Γ/(π r_c²) exp(−r²/r_c²), u_θ(r) = Γ/(2πr) (1 − exp(−r²/r_c²)).
//! The face velocities are set from u_θ exactly, and the discrete vorticity is compared
//! against ω at the interior cell centres. The discretisation is second order, so the
//! error must fall by about 4 when h is halved.
//!
//! Terms: PH-05-005, PH-05-006

use echo_core::units::{Density, Length, Velocity};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Solver};
use echo_fluid::wake::vorticity::{
    Circulation, lamb_oseen_azimuthal_velocity, lamb_oseen_vorticity, vorticity_z,
};

const GAMMA: f64 = 1.0;
const CORE: f64 = 0.2;
const C: f64 = 0.5;

fn gamma() -> Circulation {
    Circulation::new(GAMMA)
}

fn core() -> Length {
    Length::new(CORE)
}

/// Max error of the discrete vorticity over the interior cells, relative to the peak ω₀.
fn vorticity_error(n: usize) -> f64 {
    let h = 1.0 / n as f64;
    let grid = Grid::new(
        [n, n, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [false, false, true],
    )
    .expect("valid grid");
    let mut s = Solver::new(grid, Density::new(1.0), KinematicViscosity::new(0.0));
    // Azimuthal velocity (−(y − C), x − C) Γ-profile; the vortex centre is at (C, C).
    let uth = |x: f64, y: f64| {
        let (dx, dy) = (x - C, y - C);
        let r = (dx * dx + dy * dy).sqrt();
        if r == 0.0 {
            return (0.0, 0.0);
        }
        let v = lamb_oseen_azimuthal_velocity(Length::new(r), gamma(), core()).value();
        (-v * dy / r, v * dx / r)
    };
    s.set_face_velocity(0, |p| Velocity::new(uth(p[0].value(), p[1].value()).0));
    s.set_face_velocity(1, |p| Velocity::new(uth(p[0].value(), p[1].value()).1));
    let w = vorticity_z(&s);
    let peak = GAMMA / (std::f64::consts::PI * CORE * CORE);
    let mut worst = 0.0_f64;
    for j in 2..n - 2 {
        for i in 2..n - 2 {
            let x = (i as f64 + 0.5) * h;
            let y = (j as f64 + 0.5) * h;
            let r = ((x - C).powi(2) + (y - C).powi(2)).sqrt();
            let exact = lamb_oseen_vorticity(Length::new(r), gamma(), core()).value();
            worst = worst.max((w[i + n * j].value() - exact).abs());
        }
    }
    worst / peak
}

#[test]
fn discrete_vorticity_converges_to_lamb_oseen_at_second_order() {
    let e32 = vorticity_error(32);
    let e64 = vorticity_error(64);
    let order = (e32 / e64).log2();
    eprintln!(
        "Lamb–Oseen vorticity error (relative to peak): n=32 {e32:.3e}, n=64 {e64:.3e}, order {order:.3}"
    );
    assert!(order > 1.9 && order < 2.1, "order {order}");
    assert!(e64 < 5e-3, "error at n=64 is {e64}");
}

#[test]
fn far_field_vorticity_vanishes_and_the_core_is_positive() {
    // At r = 1 (five core radii) exp(−25) ≈ 1.4e-11 is negligible; the core sign is positive for Γ > 0.
    let w = lamb_oseen_vorticity(Length::new(1.0), gamma(), core()).value();
    assert!(w.abs() < 1e-6 * GAMMA / (std::f64::consts::PI * CORE * CORE));
    assert!(lamb_oseen_vorticity(Length::new(0.0), gamma(), core()).value() > 0.0);
}
