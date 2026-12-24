//! Topological insulators: SSH chain, parity invariant, edge states and the
//! surface Dirac cone (PH-22-014).
//!
//! Terms: PH-22-014

use core::f64::consts::{PI, TAU};

use super::{ElectronResult, require_positive, symmetric_eigenvalues};

/// SSH Bloch vector `(d_x, d_y) = (t_1 + t_2 cos k, t_2 sin k)`.
///
/// Terms: PH-22-014
pub fn ssh_bloch(k: f64, t1: f64, t2: f64) -> ElectronResult<(f64, f64)> {
    let kv = super::require_finite(k, "wavenumber")?;
    let a = require_positive(t1, "intra-cell hopping t1")?;
    let b = require_positive(t2, "inter-cell hopping t2")?;
    Ok((a + b * kv.cos(), b * kv.sin()))
}

/// Winding number of the SSH vector around the origin, evaluated numerically from
/// the phase increment around the Brillouin zone.
///
/// Terms: PH-22-014
pub fn ssh_winding_numeric(t1: f64, t2: f64) -> ElectronResult<i32> {
    let a = require_positive(t1, "t1")?;
    let b = require_positive(t2, "t2")?;
    let n = 4000usize;
    let mut phase = 0.0_f64;
    let mut prev = ssh_bloch(0.0, a, b)?;
    let mut prev_angle = prev.1.atan2(prev.0);
    for i in 1..=n {
        let k = TAU * i as f64 / n as f64;
        prev = ssh_bloch(k, a, b)?;
        let angle = prev.1.atan2(prev.0);
        let mut d = angle - prev_angle;
        while d > PI {
            d -= TAU;
        }
        while d < -PI {
            d += TAU;
        }
        phase += d;
        prev_angle = angle;
    }
    Ok((phase / TAU).round() as i32)
}

/// Z2 invariant from the parity eigenvalues at the two time-reversal invariant
/// momenta `k = 0` and `k = π` (product of signs of `d_x`).
///
/// Terms: PH-22-014
pub fn ssh_z2_parity(t1: f64, t2: f64) -> ElectronResult<i32> {
    let a = require_positive(t1, "t1")?;
    let b = require_positive(t2, "t2")?;
    let product = (a + b) * (a - b);
    Ok(if product < 0.0 { 1 } else { 0 })
}

/// Energies of a finite open SSH chain of `sites` sites (even), with alternating
/// hopping `t1`, `t2`, obtained by numerical diagonalisation.
///
/// Terms: PH-22-014
pub fn ssh_finite_chain_energies(sites: usize, t1: f64, t2: f64) -> ElectronResult<Vec<f64>> {
    if sites < 2 {
        return Err(super::ElectronError("need at least two sites".into()));
    }
    let a = require_positive(t1, "t1")?;
    let b = require_positive(t2, "t2")?;
    let mut matrix = vec![vec![0.0; sites]; sites];
    for i in 0..(sites - 1) {
        let h = if i % 2 == 0 { a } else { b };
        matrix[i][i + 1] = -h;
        matrix[i + 1][i] = -h;
    }
    Ok(symmetric_eigenvalues(&mut matrix))
}

/// Surface Dirac energies `E_± = ± ħ v_F |k|` in J.
///
/// `hbar` in J s, `v_f` in m s⁻¹, `kx`, `ky` in m⁻¹.
///
/// Terms: PH-22-014
pub fn dirac_energies(kx: f64, ky: f64, hbar: f64, v_f: f64) -> ElectronResult<(f64, f64)> {
    let kxv = super::require_finite(kx, "k_x")?;
    let kyv = super::require_finite(ky, "k_y")?;
    let h = require_positive(hbar, "reduced Planck constant")?;
    let v = require_positive(v_f, "Fermi velocity")?;
    let e = h * v * (kxv * kxv + kyv * kyv).sqrt();
    Ok((e, -e))
}

/// Numerical Berry phase of the lower Dirac surface band around a circle of radius
/// `k_radius`, computed from discrete Wilson-loop overlaps of eigenstates.
///
/// Returns a value whose magnitude is π.
///
/// Terms: PH-22-014
pub fn dirac_berry_phase_numeric(k_radius: f64, segments: usize) -> ElectronResult<f64> {
    if k_radius <= 0.0 || segments < 4 {
        return Err(super::ElectronError(
            "Berry phase needs k > 0 and at least 4 segments".into(),
        ));
    }
    // Lower-band eigenstate at angle φ: u(φ) = (1, -e^{iφ})/√2.
    let mut product = (1.0_f64, 0.0_f64);
    for j in 0..segments {
        let phi1 = TAU * j as f64 / segments as f64;
        let phi2 = TAU * (j + 1) as f64 / segments as f64;
        let d = phi2 - phi1;
        // <u(phi1)|u(phi2)> = exp(i d/2) cos(d/2)
        let amp = 0.5 * d.cos();
        let phase = 0.5 * d;
        let (sr, si) = (amp * phase.cos(), amp * phase.sin());
        let (pr, pi) = product;
        product = (pr * sr - pi * si, pr * si + pi * sr);
    }
    Ok(-product.1.atan2(product.0))
}
