//! Implicit diffusion on a periodic grid: Peaceman–Rachford ADI.
//!
//! With `s = D dt / (2 h^2)`, one step solves
//! `(I - s Lx) u* = (I + s Ly) u^n` and then `(I - s Ly) u^{n+1} = (I + s Lx) u*`,
//! where `Lx`, `Ly` are the unscaled second differences. The scheme is unconditionally
//! stable and second order in time. A Fourier mode with discrete eigenvalue `mu` is
//! multiplied by `(1 - s lx)(1 - s ly) / ((1 + s lx)(1 + s ly))` per step, with
//! `lx = (4 / h^2) sin^2(pi m / nx)` and the same for y; this is the test reference.
//!
//! Terms: PH-19-006, PH-11-030

use echo_core::units::Time;

use super::cyclic::solve_periodic;
use super::{Diffusivity, Field};

/// Advances the field by one implicit diffusion step of duration `dt`.
///
/// Terms: PH-19-006, PH-11-030
pub fn diffuse(field: &mut Field, d: Diffusivity, dt: Time) {
    let grid = field.grid();
    let (nx, ny) = (grid.nx(), grid.ny());
    let h = grid.spacing().value();
    let s = d.value() * dt.value() / (2.0 * h * h);
    if s == 0.0 {
        return;
    }
    let diag = 1.0 + 2.0 * s;
    let off = -s;

    // Sweep 1: implicit in x, explicit in y.
    let mut mid = vec![0.0; nx * ny];
    let mut row = vec![0.0; nx];
    {
        let u = field.raw();
        for j in 0..ny {
            let jm = (j + ny - 1) % ny;
            let jp = (j + 1) % ny;
            for i in 0..nx {
                let c = u[i + nx * j];
                row[i] = c + s * (u[i + nx * jp] + u[i + nx * jm] - 2.0 * c);
            }
            solve_periodic(off, diag, off, &mut row);
            mid[nx * j..nx * (j + 1)].copy_from_slice(&row);
        }
    }

    // Sweep 2: implicit in y, explicit in x.
    let mut col = vec![0.0; ny];
    let out = field.raw_mut();
    for i in 0..nx {
        let im = (i + nx - 1) % nx;
        let ip = (i + 1) % nx;
        for j in 0..ny {
            let c = mid[i + nx * j];
            col[j] = c + s * (mid[ip + nx * j] + mid[im + nx * j] - 2.0 * c);
        }
        solve_periodic(off, diag, off, &mut col);
        for j in 0..ny {
            out[i + nx * j] = col[j];
        }
    }
}
