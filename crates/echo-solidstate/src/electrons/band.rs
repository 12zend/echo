//! Band structure, band gap and doping statistics (PH-22-003, PH-22-004, PH-22-005).
//!
//! Terms: PH-22-003, PH-22-004, PH-22-005

use super::{ElectronResult, require_non_negative, require_positive, symmetric_eigenvalues};

/// Tight-binding dispersion of a 1D monatomic chain:
/// `E(k) = ε_0 − 2 t cos(k a)`.
///
/// Terms: PH-22-003
pub fn tight_binding_1d(
    k: f64,
    spacing: f64,
    hopping_ev: f64,
    onsite_ev: f64,
) -> ElectronResult<f64> {
    let kv = super::require_finite(k, "wavenumber")?;
    let a = require_positive(spacing, "spacing")?;
    let t = require_positive(hopping_ev, "hopping")?;
    let e0 = super::require_finite(onsite_ev, "on-site energy")?;
    Ok(e0 - 2.0 * t * (kv * a).cos())
}

/// Eigenvalues of an open chain of `n` sites with hopping `t` (no on-site term),
/// obtained by numerical diagonalisation of the tridiagonal Hamiltonian.
///
/// Terms: PH-22-003
pub fn open_chain_eigenvalues(n: usize, hopping_ev: f64) -> ElectronResult<Vec<f64>> {
    if n == 0 {
        return Err(super::ElectronError("chain length must be positive".into()));
    }
    let t = require_positive(hopping_ev, "hopping")?;
    let mut matrix = vec![vec![0.0; n]; n];
    for i in 0..(n - 1) {
        matrix[i][i + 1] = -t;
        matrix[i + 1][i] = -t;
    }
    Ok(symmetric_eigenvalues(&mut matrix))
}

/// Effective mass at wavenumber `k`: `1/m* = (1/ħ²) d²E/dk²`.
///
/// Returns the mass ratio `m*/m_e` (negative near the top of the band).
///
/// Terms: PH-22-003
pub fn effective_mass_ratio(
    k: f64,
    spacing: f64,
    hopping_ev: f64,
    hbar: f64,
    electron_mass: f64,
    electron_volt: f64,
) -> ElectronResult<f64> {
    let kv = super::require_finite(k, "wavenumber")?;
    let a = require_positive(spacing, "spacing")?;
    let t = require_positive(hopping_ev, "hopping")?;
    let h = require_positive(hbar, "reduced Planck constant")?;
    let m = require_positive(electron_mass, "electron mass")?;
    let ev = require_positive(electron_volt, "electron volt")?;
    let d2e = 2.0 * t * ev * a * a * (kv * a).cos();
    Ok(h * h / (d2e * m))
}

/// Varshni band gap `Eg(T) = s [Eg(0) − α T²/(T + β)]` in eV.
///
/// Terms: PH-22-004
pub fn varshni_gap(
    temperature: f64,
    eg0_ev: f64,
    alpha_ev_per_k: f64,
    beta_k: f64,
    gap_scale: f64,
) -> ElectronResult<f64> {
    let t = require_positive(temperature, "temperature")?;
    let eg0 = require_positive(eg0_ev, "Eg(0)")?;
    let alpha = require_non_negative(alpha_ev_per_k, "Varshni alpha")?;
    let beta = require_positive(beta_k, "Varshni beta")?;
    let scale = require_positive(gap_scale, "gap scale")?;
    Ok(scale * (eg0 - alpha * t * t / (t + beta)))
}

/// Band-edge wavelength `λ_g = h c / Eg` in metres.
///
/// Terms: PH-22-004
pub fn gap_wavelength_m(gap_ev: f64, h: f64, c: f64, electron_volt: f64) -> ElectronResult<f64> {
    let eg = require_positive(gap_ev, "band gap")?;
    let hp = require_positive(h, "Planck constant")?;
    let cl = require_positive(c, "speed of light")?;
    let ev = require_positive(electron_volt, "electron volt")?;
    Ok(hp * cl / (eg * ev))
}

/// Effective density of states `N(T) = N_ref (T / T_ref)^{3/2}` (m⁻³).
///
/// Terms: PH-22-004, PH-22-005
pub fn effective_dos(n_ref: f64, temperature: f64, t_ref: f64) -> ElectronResult<f64> {
    let n0 = require_positive(n_ref, "reference density of states")?;
    let t = require_positive(temperature, "temperature")?;
    let tr = require_positive(t_ref, "reference temperature")?;
    Ok(n0 * (t / tr).powf(1.5))
}

/// Intrinsic carrier density `n_i = sqrt(N_c N_v) exp(-Eg / (2 k_B T))`.
///
/// `eg_ev` and `k_b_ev` are in eV and eV K⁻¹; the result is in m⁻³.
///
/// Terms: PH-22-004
pub fn intrinsic_density(
    nc: f64,
    nv: f64,
    eg_ev: f64,
    temperature: f64,
    k_b_ev: f64,
) -> ElectronResult<f64> {
    let c = require_positive(nc, "N_c")?;
    let v = require_positive(nv, "N_v")?;
    let eg = require_positive(eg_ev, "band gap")?;
    let t = require_positive(temperature, "temperature")?;
    let kb = require_positive(k_b_ev, "Boltzmann constant")?;
    Ok((c * v).sqrt() * (-eg / (2.0 * kb * t)).exp())
}

/// Equilibrium electron and hole densities with partial donor and acceptor ionisation
/// in a non-degenerate semiconductor.
///
/// Returns `(n, p, donor_ionised_fraction, acceptor_ionised_fraction)`, all in m⁻³
/// except the two fractions. Energies are in J; `nc`, `nv` in m⁻³.
///
/// Terms: PH-22-005
#[allow(clippy::too_many_arguments)]
pub fn equilibrium_carriers(
    nc: f64,
    nv: f64,
    eg_j: f64,
    donor_depth_j: f64,
    acceptor_depth_j: f64,
    donor_conc: f64,
    acceptor_conc: f64,
    temperature: f64,
    k_b: f64,
) -> ElectronResult<(f64, f64, f64, f64)> {
    let nc = require_positive(nc, "N_c")?;
    let nv = require_positive(nv, "N_v")?;
    let eg = require_positive(eg_j, "band gap")?;
    let ed = require_non_negative(donor_depth_j, "donor depth")?;
    let ea = require_non_negative(acceptor_depth_j, "acceptor depth")?;
    let nd = require_non_negative(donor_conc, "donor concentration")?;
    let na = require_non_negative(acceptor_conc, "acceptor concentration")?;
    let t = require_positive(temperature, "temperature")?;
    let kb = require_positive(k_b, "Boltzmann constant")?;
    let kt = kb * t;
    let g_d = 2.0_f64;
    let g_a = 4.0_f64;
    let neutrality = |ln_y: f64| -> f64 {
        let y = ln_y.exp();
        let n = nc * y;
        let p = nv * (-eg / kt).exp() / y;
        let nd_plus = if nd == 0.0 {
            0.0
        } else {
            nd / (1.0 + g_d * y * (ed / kt).exp())
        };
        let na_minus = if na == 0.0 {
            0.0
        } else {
            let ax = ((-eg + ea) / kt).exp() / y;
            na / (1.0 + g_a * ax)
        };
        n + na_minus - p - nd_plus
    };
    let (mut lo, mut hi) = (-80.0_f64, 80.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if neutrality(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let y = (0.5 * (lo + hi)).exp();
    let n = nc * y;
    let p = nv * (-eg / kt).exp() / y;
    let nd_plus = if nd == 0.0 {
        0.0
    } else {
        nd / (1.0 + g_d * y * (ed / kt).exp())
    };
    let na_minus = if na == 0.0 {
        0.0
    } else {
        let ax = ((-eg + ea) / kt).exp() / y;
        na / (1.0 + g_a * ax)
    };
    Ok((
        n,
        p,
        if nd == 0.0 { 0.0 } else { nd_plus / nd },
        if na == 0.0 { 0.0 } else { na_minus / na },
    ))
}

/// Drude conductivity `σ = q (n μ_n + p μ_p)` in S m⁻¹.
///
/// Terms: PH-22-005
pub fn conductivity(
    n: f64,
    p: f64,
    electron_mobility: f64,
    hole_mobility: f64,
    elementary_charge: f64,
) -> ElectronResult<f64> {
    let nn = require_non_negative(n, "electron density")?;
    let pp = require_non_negative(p, "hole density")?;
    let mun = require_positive(electron_mobility, "electron mobility")?;
    let mup = require_positive(hole_mobility, "hole mobility")?;
    let q = require_positive(elementary_charge, "elementary charge")?;
    Ok(q * (nn * mun + pp * mup))
}
