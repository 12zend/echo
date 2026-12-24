//! z-vorticity of a two-dimensional incompressible velocity field on the MAC solver's cells.
//!
//! ω = ∂v/∂x − ∂u/∂y, with central differences of the cell-centred velocity. The cell-centred
//! velocity is the average of the two faces (second order), so the vorticity is second order
//! at interior cells. Boundary cells of a non-periodic axis are reported as NaN.
//!
//! Analytic reference (independent of the solver): Lamb–Oseen vortex with circulation Γ and
//! core radius r_c, ω(r) = Γ / (π r_c²) · exp(−r² / r_c²), u_θ(r) = Γ / (2π r) (1 − exp(−r²/r_c²)).
//! Its circulation ∫ ω 2π r dr equals Γ (Lamb 1932, §337; Oseen 1912). Here r_c² = r_0² + 4νt.
//!
//! Terms: PH-05-005, PH-05-006

use std::f64::consts::PI;

use echo_core::units::{Frequency, Length, Quantity, Velocity};
use typenum::consts::{N1, P2, Z0};

use crate::incompressible::Solver;

/// Circulation Γ = ∮ u · dl, L² T⁻¹ (m²/s).
///
/// Terms: PH-05-005
pub type Circulation<T = f64> = Quantity<echo_core::units::Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// z-vorticity of a solver in a 2-D layout (`n[2] = 1`), indexed `i + nx * j`.
/// Non-interior cells of a non-periodic axis hold NaN.
///
/// Terms: PH-05-006
///
/// # Panics
/// Panics if the grid has more than one cell in the z direction.
#[must_use]
pub fn vorticity_z(solver: &Solver) -> Vec<Frequency> {
    let grid = solver.grid();
    let [nx, ny, nz] = grid.cells_per_axis();
    assert_eq!(nz, 1, "vorticity_z expects a 2-D grid");
    let hx = grid.spacing(0).value();
    let hy = grid.spacing(1).value();
    let px = grid.is_periodic(0);
    let py = grid.is_periodic(1);
    let vel = |i: usize, j: usize| solver.cell_velocity([i, j, 0]);
    let mut out = vec![Frequency::new(f64::NAN); nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let dvdx = if px {
                let ip = (i + 1) % nx;
                let im = (i + nx - 1) % nx;
                (vel(ip, j)[1].value() - vel(im, j)[1].value()) / (2.0 * hx)
            } else if i > 0 && i + 1 < nx {
                (vel(i + 1, j)[1].value() - vel(i - 1, j)[1].value()) / (2.0 * hx)
            } else {
                continue;
            };
            let dudy = if py {
                let jp = (j + 1) % ny;
                let jm = (j + ny - 1) % ny;
                (vel(i, jp)[0].value() - vel(i, jm)[0].value()) / (2.0 * hy)
            } else if j > 0 && j + 1 < ny {
                (vel(i, j + 1)[0].value() - vel(i, j - 1)[0].value()) / (2.0 * hy)
            } else {
                continue;
            };
            out[i + nx * j] = Frequency::new(dvdx - dudy);
        }
    }
    out
}

/// Lamb–Oseen vorticity at radius `r` for circulation `gamma` and core radius `core`.
///
/// Terms: PH-05-005
#[must_use]
pub fn lamb_oseen_vorticity(r: Length, gamma: Circulation, core: Length) -> Frequency {
    let (r, g, c) = (r.value(), gamma.value(), core.value());
    Frequency::new(g / (PI * c * c) * (-(r * r) / (c * c)).exp())
}

/// Lamb–Oseen azimuthal velocity at radius `r` for circulation `gamma` and core radius `core`.
///
/// Terms: PH-05-005
#[must_use]
pub fn lamb_oseen_azimuthal_velocity(r: Length, gamma: Circulation, core: Length) -> Velocity {
    let (r, g, c) = (r.value(), gamma.value(), core.value());
    Velocity::new(g / (2.0 * PI * r) * (1.0 - (-(r * r) / (c * c)).exp()))
}
