//! Polarons: Fröhlich coupling and the Holstein single-site model (PH-22-017).
//!
//! Terms: PH-22-017

use core::f64::consts::PI;

use super::{ElectronResult, require_positive, symmetric_eigenvalues};

/// Fröhlich coupling constant
/// `α = (e²/(4π ε_0 ħ)) sqrt(m_e/(2 ħ ω_LO)) (1/ε_∞ − 1/ε_s)`.
///
/// `omega_lo_ev` is the LO-phonon energy `ħ ω_LO` in eV.
///
/// Terms: PH-22-017
#[allow(clippy::too_many_arguments)]
pub fn frohlich_alpha(
    omega_lo_ev: f64,
    eps_inf: f64,
    eps_s: f64,
    elementary_charge: f64,
    eps0: f64,
    hbar: f64,
    electron_mass: f64,
) -> ElectronResult<f64> {
    let elo = require_positive(omega_lo_ev, "LO phonon energy")?;
    let ei = require_positive(eps_inf, "high-frequency permittivity")?;
    let es = require_positive(eps_s, "static permittivity")?;
    if es <= ei {
        return Err(super::ElectronError(
            "static permittivity must exceed high-frequency permittivity".into(),
        ));
    }
    let e = require_positive(elementary_charge, "elementary charge")?;
    let e0 = require_positive(eps0, "vacuum permittivity")?;
    let h = require_positive(hbar, "reduced Planck constant")?;
    let m = require_positive(electron_mass, "electron mass")?;
    let energy_j = elo * e;
    let prefactor = e * e / (4.0 * PI * e0 * h);
    let length = (m / (2.0 * energy_j)).sqrt();
    Ok(prefactor * length * (1.0 / ei - 1.0 / es))
}

/// Weak-coupling polaron effective mass `m*/m ≈ 1 + α/6`.
///
/// Terms: PH-22-017
pub fn polaron_mass_ratio(alpha: f64) -> ElectronResult<f64> {
    let a = require_positive(alpha, "Fröhlich alpha")?;
    Ok(1.0 + a / 6.0)
}

/// Ground-state energy of the single-site Holstein model with one electron by
/// numerical diagonalisation of the truncated phonon space.
///
/// Hamiltonian `H = ω b†b + g (b + b†)` in the phonon Fock basis; the exact
/// ground energy is `−g²/ω`.
///
/// Terms: PH-22-017
pub fn holstein_single_site_energy_numeric(
    omega: f64,
    g: f64,
    max_phonons: usize,
) -> ElectronResult<f64> {
    let w = require_positive(omega, "phonon frequency")?;
    let gv = require_positive(g, "coupling g")?;
    if max_phonons < 2 {
        return Err(super::ElectronError("max_phonons must be >= 2".into()));
    }
    let n = max_phonons;
    let mut matrix = vec![vec![0.0; n]; n];
    for i in 0..n {
        matrix[i][i] = w * i as f64;
        if i + 1 < n {
            let off = gv * ((i + 1) as f64).sqrt();
            matrix[i][i + 1] = off;
            matrix[i + 1][i] = off;
        }
    }
    let vals = symmetric_eigenvalues(&mut matrix);
    Ok(vals[0])
}

/// Small-polaron absorption peak energy `≈ 2 E_p = 2 g²/ω` in eV.
///
/// Terms: PH-22-017
pub fn small_polaron_peak_ev(omega: f64, g: f64) -> ElectronResult<f64> {
    let w = require_positive(omega, "phonon frequency")?;
    let gv = require_positive(g, "coupling g")?;
    Ok(2.0 * gv * gv / w)
}
