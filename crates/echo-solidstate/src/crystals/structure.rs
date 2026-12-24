//! Crystal structures, structure factors and diffraction intensities (PH-22-001).
//!
//! Terms: PH-22-001

use echo_core::units::Length;

use super::{CrystalResult, require_positive};

/// Fractional coordinates of the face-centred cubic basis (4 atoms).
///
/// Terms: PH-22-001
pub fn fcc_basis() -> [[f64; 3]; 4] {
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ]
}

/// Fractional coordinates of the diamond basis (8 atoms: fcc plus a copy shifted by 1/4).
///
/// Terms: PH-22-001
pub fn diamond_basis() -> [[f64; 3]; 8] {
    let fcc = fcc_basis();
    let mut out = [[0.0; 3]; 8];
    for (i, p) in fcc.iter().enumerate() {
        out[i] = *p;
        out[i + 4] = [p[0] + 0.25, p[1] + 0.25, p[2] + 0.25];
    }
    out
}

/// Fractional coordinates of the rock-salt basis (8 atoms: two fcc sublattices).
///
/// Terms: PH-22-001
pub fn rock_salt_basis() -> [[f64; 3]; 8] {
    let fcc = fcc_basis();
    let mut out = [[0.0; 3]; 8];
    for (i, p) in fcc.iter().enumerate() {
        out[i] = *p;
        out[i + 4] = [p[0] + 0.5, p[1] + 0.5, p[2] + 0.5];
    }
    out
}

/// Complex structure factor `F(hkl) = Σ_j f_j exp[-2πi(h u_j + k v_j + l w_j)]`.
///
/// Returns `(Re F, Im F)` for a basis with a single form factor `f`.
///
/// Terms: PH-22-001
pub fn structure_factor(basis: &[[f64; 3]], h: i32, k: i32, l: i32, f: f64) -> (f64, f64) {
    let mut re = 0.0;
    let mut im = 0.0;
    for p in basis {
        let phase = -core::f64::consts::TAU
            * (f64::from(h) * p[0] + f64::from(k) * p[1] + f64::from(l) * p[2]);
        re += f * phase.cos();
        im += f * phase.sin();
    }
    (re, im)
}

/// Squared structure-factor magnitude `|F(hkl)|²` of the diamond structure with `f = 1`.
///
/// Terms: PH-22-001
pub fn diamond_intensity_sq(h: i32, k: i32, l: i32) -> f64 {
    let (re, im) = structure_factor(&diamond_basis(), h, k, l, 1.0);
    re * re + im * im
}

/// Number density of atoms in a diamond-structure cubic cell (`8 / a³`).
///
/// Terms: PH-22-001
pub fn diamond_number_density(lattice_constant: Length) -> CrystalResult<f64> {
    let a = require_positive(lattice_constant.value(), "lattice constant")?;
    Ok(8.0 / (a * a * a))
}

/// Mass density of a diamond-structure solid: `ρ = 8 M / (N_A a³)`.
///
/// `molar_mass` is in kg mol⁻¹ and `avogadro` in mol⁻¹.
///
/// Terms: PH-22-001
pub fn diamond_density(
    lattice_constant: Length,
    molar_mass: f64,
    avogadro: f64,
) -> CrystalResult<f64> {
    let n = diamond_number_density(lattice_constant)?;
    let m = require_positive(molar_mass, "molar mass")?;
    let na = require_positive(avogadro, "Avogadro constant")?;
    Ok(n * m / na)
}

/// Nearest-neighbour distance in the diamond structure: `a sqrt(3) / 4`.
///
/// Terms: PH-22-001
pub fn diamond_nearest_neighbor(lattice_constant: Length) -> CrystalResult<Length> {
    let a = require_positive(lattice_constant.value(), "lattice constant")?;
    Ok(Length::new(a * 3.0_f64.sqrt() / 4.0))
}
