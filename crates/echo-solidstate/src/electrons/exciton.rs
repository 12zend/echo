//! Excitons and quantum confinement (PH-22-008, PH-22-009).
//!
//! Terms: PH-22-008, PH-22-009

use core::f64::consts::PI;

use super::{ElectronResult, require_positive};

/// Wannier–Mott exciton binding energy in eV:
/// `E_b = (μ/m_0) / ε_r² × Ry`, with `ry_ev` the Rydberg energy in eV.
///
/// Terms: PH-22-008
pub fn exciton_binding_ev(
    eps_r: f64,
    reduced_mass_ratio: f64,
    ry_ev: f64,
    binding_scale: f64,
) -> ElectronResult<f64> {
    let eps = require_positive(eps_r, "relative permittivity")?;
    let mu = require_positive(reduced_mass_ratio, "reduced mass ratio")?;
    let ry = require_positive(ry_ev, "Rydberg energy")?;
    let scale = require_positive(binding_scale, "binding scale")?;
    Ok(scale * mu / (eps * eps) * ry)
}

/// Wannier–Mott exciton radius `a_B = (ε_r / (μ/m_0)) a_0` in metres.
///
/// Terms: PH-22-008
pub fn exciton_radius(
    eps_r: f64,
    reduced_mass_ratio: f64,
    bohr_radius: f64,
) -> ElectronResult<f64> {
    let eps = require_positive(eps_r, "relative permittivity")?;
    let mu = require_positive(reduced_mass_ratio, "reduced mass ratio")?;
    let a0 = require_positive(bohr_radius, "Bohr radius")?;
    Ok(eps / mu * a0)
}

/// Hydrogenic exciton transition `E_n = E_g − E_b / n²`.
///
/// Terms: PH-22-008
pub fn exciton_level(gap_ev: f64, binding_ev: f64, n: u32) -> ElectronResult<f64> {
    if n == 0 {
        return Err(super::ElectronError(
            "principal quantum number must be >= 1".into(),
        ));
    }
    let eg = super::require_finite(gap_ev, "band gap")?;
    let eb = require_positive(binding_ev, "binding energy")?;
    Ok(eg - eb / (n * n) as f64)
}

/// Ground-state energy (Hartree) of a hydrogenic s-state obtained by radial shooting
/// on `u'' = 2(−1/r − E) u` with `u(0) = 0` and `u(r_max) = 0`.
///
/// The exact value is `−0.5 Ha`.
///
/// Terms: PH-22-008
pub fn hydrogen_1s_energy_numeric(r_max: f64, steps: usize) -> ElectronResult<f64> {
    let rmax = require_positive(r_max, "r_max")?;
    if steps < 100 {
        return Err(super::ElectronError("too few radial steps".into()));
    }
    let dr = rmax / steps as f64;
    let endpoint = |energy: f64| -> f64 {
        let mut r = dr;
        let mut u = dr;
        let mut du = 1.0_f64;
        let acc = |r: f64, u: f64, du: f64, e: f64| -> (f64, f64) {
            let d2u = 2.0 * (-1.0 / r - e) * u;
            (du, d2u)
        };
        for _ in 1..steps {
            let (k1u, k1d) = acc(r, u, du, energy);
            let (k2u, k2d) = acc(
                r + 0.5 * dr,
                u + 0.5 * dr * k1u,
                du + 0.5 * dr * k1d,
                energy,
            );
            let (k3u, k3d) = acc(
                r + 0.5 * dr,
                u + 0.5 * dr * k2u,
                du + 0.5 * dr * k2d,
                energy,
            );
            let (k4u, k4d) = acc(r + dr, u + dr * k3u, du + dr * k3d, energy);
            u += dr / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
            du += dr / 6.0 * (k1d + 2.0 * k2d + 2.0 * k3d + k4d);
            r += dr;
        }
        u
    };
    let (mut lo, mut hi) = (-0.6_f64, -0.4_f64);
    let mut flo = endpoint(lo);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let fm = endpoint(mid);
        if (flo > 0.0) == (fm > 0.0) {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Infinite one-dimensional quantum well energy `E_n = n² π² ħ² / (2 m L²)` in J.
///
/// Terms: PH-22-009
pub fn infinite_well_energy_j(
    n: u32,
    width: f64,
    mass_ratio: f64,
    hbar: f64,
    electron_mass: f64,
) -> ElectronResult<f64> {
    if n == 0 {
        return Err(super::ElectronError("quantum number must be >= 1".into()));
    }
    let w = require_positive(width, "well width")?;
    let mr = require_positive(mass_ratio, "mass ratio")?;
    let h = require_positive(hbar, "reduced Planck constant")?;
    let m = require_positive(electron_mass, "electron mass")?;
    let nf = n as f64;
    Ok(nf * nf * PI * PI * h * h / (2.0 * mr * m * w * w))
}

/// Ground-state `k R` of a spherical infinite well (`j_0(kR) = 0`), found numerically.
///
/// Returns the root of `sin(x) = 0` in `(2, 4)`, i.e. ≈ π.
///
/// Terms: PH-22-009
pub fn spherical_well_ground_kr_numeric() -> f64 {
    let (mut lo, mut hi) = (2.0_f64, 4.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if mid.sin() > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Brus confinement shift of a spherical quantum dot (returned parts `(kinetic, coulomb)` in J).
///
/// `ΔE = ħ² π²/(2 R²) (1/m_e + 1/m_h) − 1.8 e²/(4π ε_0 ε_r R)`.
///
/// Terms: PH-22-009
#[allow(clippy::too_many_arguments)]
pub fn brus_terms_j(
    radius: f64,
    me_ratio: f64,
    mh_ratio: f64,
    eps_r: f64,
    hbar: f64,
    electron_mass: f64,
    elementary_charge: f64,
    eps0: f64,
) -> ElectronResult<(f64, f64)> {
    let r = require_positive(radius, "dot radius")?;
    let me = require_positive(me_ratio, "electron mass ratio")?;
    let mh = require_positive(mh_ratio, "hole mass ratio")?;
    let eps = require_positive(eps_r, "relative permittivity")?;
    let h = require_positive(hbar, "reduced Planck constant")?;
    let m = require_positive(electron_mass, "electron mass")?;
    let e = require_positive(elementary_charge, "elementary charge")?;
    let e0 = require_positive(eps0, "vacuum permittivity")?;
    let kinetic = h * h * PI * PI / (2.0 * r * r) * (1.0 / (me * m) + 1.0 / (mh * m));
    let coulomb = 1.8 * e * e / (4.0 * PI * e0 * eps * r);
    Ok((kinetic, coulomb))
}

/// Brus total transition energy `Eg + kinetic − coulomb` in eV.
///
/// Terms: PH-22-009
#[allow(clippy::too_many_arguments)]
pub fn brus_gap_ev(
    bulk_gap_ev: f64,
    radius: f64,
    me_ratio: f64,
    mh_ratio: f64,
    eps_r: f64,
    hbar: f64,
    electron_mass: f64,
    elementary_charge: f64,
    eps0: f64,
) -> ElectronResult<f64> {
    let eg = require_positive(bulk_gap_ev, "bulk gap")?;
    let (kinetic, coulomb) = brus_terms_j(
        radius,
        me_ratio,
        mh_ratio,
        eps_r,
        hbar,
        electron_mass,
        elementary_charge,
        eps0,
    )?;
    Ok(eg + (kinetic - coulomb) / elementary_charge)
}
