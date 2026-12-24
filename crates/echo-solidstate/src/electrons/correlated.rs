//! Correlated electrons: Mott transition, Kondo effect and charge-density waves
//! (PH-22-011, PH-22-012, PH-22-013).
//!
//! Terms: PH-22-011, PH-22-012, PH-22-013

use core::f64::consts::PI;

use super::{ElectronResult, require_non_negative, require_positive, symmetric_eigenvalues};

/// Effective Bohr radius of a carrier: `a_H* = 4π ε_0 ε_r ħ² / (m* e²)`.
///
/// Terms: PH-22-011
#[allow(clippy::too_many_arguments)]
pub fn effective_bohr_radius(
    eps_r: f64,
    mass_ratio: f64,
    hbar: f64,
    electron_mass: f64,
    elementary_charge: f64,
    eps0: f64,
) -> ElectronResult<f64> {
    let eps = require_positive(eps_r, "relative permittivity")?;
    let mr = require_positive(mass_ratio, "effective mass ratio")?;
    let h = require_positive(hbar, "reduced Planck constant")?;
    let m = require_positive(electron_mass, "electron mass")?;
    let e = require_positive(elementary_charge, "elementary charge")?;
    let e0 = require_positive(eps0, "vacuum permittivity")?;
    Ok(4.0 * PI * e0 * eps * h * h / (mr * m * e * e))
}

/// Mott critical carrier density `n_c = (c / a_H*)³` from `n_c^{1/3} a_H* = c`.
///
/// Terms: PH-22-011
pub fn mott_critical_density(a_h_star: f64, constant: f64) -> ElectronResult<f64> {
    let a = require_positive(a_h_star, "effective Bohr radius")?;
    let c = require_positive(constant, "Mott constant")?;
    Ok((c / a).powi(3))
}

/// Brinkman–Rice quasiparticle weight `Z = 1 − (U/U_c)²` for `U < U_c`, else 0.
///
/// Terms: PH-22-011
pub fn brinkman_rice_z(u_over_w: f64, uc_over_w: f64) -> ElectronResult<f64> {
    let u = require_non_negative(u_over_w, "U/W")?;
    let uc = require_positive(uc_over_w, "U_c/W")?;
    if u >= uc {
        return Ok(0.0);
    }
    let r = u / uc;
    Ok(1.0 - r * r)
}

/// Analytic ground-state energy of the half-filled two-site Hubbard singlet:
/// `E = U/2 − sqrt(U²/4 + 4 t²)`.
///
/// Terms: PH-22-011
pub fn two_site_hubbard_analytic(u: f64, t: f64) -> ElectronResult<f64> {
    let uv = require_non_negative(u, "Hubbard U")?;
    let tv = require_positive(t, "hopping t")?;
    Ok(0.5 * uv - (0.25 * uv * uv + 4.0 * tv * tv).sqrt())
}

/// Two-site Hubbard ground-state energy in the two-electron sector by exact
/// diagonalisation of the Fock-space Hamiltonian.
///
/// Terms: PH-22-011
pub fn two_site_hubbard_numeric(u: f64, t: f64) -> ElectronResult<f64> {
    let uv = require_non_negative(u, "Hubbard U")?;
    let tv = require_positive(t, "hopping t")?;
    // Orbitals: 0 = site0 up, 1 = site0 down, 2 = site1 up, 3 = site1 down.
    let states: Vec<u32> = (0u32..16).filter(|s| s.count_ones() == 2).collect();
    let n = states.len();
    let mut matrix = vec![vec![0.0; n]; n];
    for (a, &sa) in states.iter().enumerate() {
        let occ0 = ((sa & 1) != 0) as i32 + ((sa & 2) != 0) as i32;
        let occ1 = ((sa & 4) != 0) as i32 + ((sa & 8) != 0) as i32;
        matrix[a][a] = if occ0 == 2 { uv } else { 0.0 } + if occ1 == 2 { uv } else { 0.0 };
        for (b, &sb) in states.iter().enumerate() {
            if a == b {
                continue;
            }
            let diff = sa ^ sb;
            if diff.count_ones() != 2 {
                continue;
            }
            // Hopping for each spin separately between site0 and site1.
            let hop = |o0: u32, o1: u32| -> bool {
                (sa & (1 << o0)) != 0
                    && (sa & (1 << o1)) == 0
                    && (sb & (1 << o0)) == 0
                    && (sb & (1 << o1)) != 0
            };
            let rev = |o0: u32, o1: u32| -> bool {
                (sa & (1 << o0)) == 0
                    && (sa & (1 << o1)) != 0
                    && (sb & (1 << o0)) != 0
                    && (sb & (1 << o1)) == 0
            };
            let mut hops = 0;
            for &(o0, o1) in &[(0u32, 2u32), (1u32, 3u32)] {
                if hop(o0, o1) || hop(o1, o0) || rev(o0, o1) || rev(o1, o0) {
                    hops += 1;
                }
            }
            if hops == 1 {
                matrix[a][b] = -tv;
            }
        }
    }
    let vals = symmetric_eigenvalues(&mut matrix);
    Ok(vals[0])
}

/// Kondo temperature `T_K = (D / k_B) exp(-1/(J N(0)))` in K with `D` in eV and
/// `k_b_ev` in eV K⁻¹.
///
/// Terms: PH-22-012
pub fn kondo_temperature(bandwidth_ev: f64, j_n0: f64, k_b_ev: f64) -> ElectronResult<f64> {
    let d = require_positive(bandwidth_ev, "bandwidth")?;
    let jn = require_positive(j_n0, "J N(0)")?;
    let kb = require_positive(k_b_ev, "Boltzmann constant")?;
    Ok(d / kb * (-1.0 / jn).exp())
}

/// Second-order Kondo impurity resistivity `ρ = ρ_0 [1 + 2 J N(0) ln(D / (k_B T))]`.
///
/// Valid for `k_B T < D`; `bandwidth_ev` and `k_b_ev` are in eV and eV K⁻¹.
///
/// Terms: PH-22-012
pub fn kondo_resistivity(
    temperature: f64,
    rho0: f64,
    j_n0: f64,
    bandwidth_ev: f64,
    k_b_ev: f64,
) -> ElectronResult<f64> {
    let t = require_positive(temperature, "temperature")?;
    let r0 = require_positive(rho0, "residual resistivity")?;
    let jn = require_positive(j_n0, "J N(0)")?;
    let d = require_positive(bandwidth_ev, "bandwidth")?;
    let kb = require_positive(k_b_ev, "Boltzmann constant")?;
    let kt = kb * t;
    if kt >= d {
        return Err(super::ElectronError(
            "Kondo log approximation requires k_B T < D".into(),
        ));
    }
    Ok(r0 * (1.0 + 2.0 * jn * (d / kt).ln()))
}

/// Impurity resistivity with a `a T^5` phonon background: `ρ = ρ_Kondo(T) + a T^5`.
///
/// Terms: PH-22-012
pub fn kondo_with_phonon(
    temperature: f64,
    rho0: f64,
    j_n0: f64,
    bandwidth_ev: f64,
    k_b_ev: f64,
    phonon_coefficient: f64,
) -> ElectronResult<f64> {
    let t = require_positive(temperature, "temperature")?;
    let a = require_non_negative(phonon_coefficient, "phonon coefficient")?;
    Ok(kondo_resistivity(t, rho0, j_n0, bandwidth_ev, k_b_ev)? + a * t.powi(5))
}

/// BCS zero-temperature gap `Δ(0) = ω_D / sinh(1/λ)` in eV.
///
/// Terms: PH-22-013
pub fn bcs_gap_zero(omega_d_ev: f64, lambda: f64) -> ElectronResult<f64> {
    let wd = require_positive(omega_d_ev, "Debye cutoff")?;
    let l = require_positive(lambda, "coupling lambda")?;
    Ok(wd / (1.0 / l).sinh())
}

/// Numerical solution of the linearised BCS gap equation for `k_B T_c` in eV:
/// `1/λ = ∫_0^{ω_D/(2 T_c)} tanh(x)/x dx`.
///
/// Terms: PH-22-013
pub fn bcs_tc_kb_ev(omega_d_ev: f64, lambda: f64) -> ElectronResult<f64> {
    let wd = require_positive(omega_d_ev, "Debye cutoff")?;
    let l = require_positive(lambda, "coupling lambda")?;
    let target = 1.0 / l;
    // F(u) = ∫_0^u tanh(x)/x dx, monotonic in u.
    let integral = |u: f64| -> f64 {
        let n = 4000usize;
        let h = u / n as f64;
        let f = |x: f64| -> f64 { if x < 1.0e-12 { 1.0 } else { x.tanh() / x } };
        let mut sum = f(0.0) + f(u);
        for i in 1..n {
            sum += if i % 2 == 0 { 2.0 } else { 4.0 } * f(i as f64 * h);
        }
        sum * h / 3.0
    };
    let (mut lo, mut hi) = (1.0e-6_f64, 1.0e6_f64);
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if integral(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let u = 0.5 * (lo + hi);
    Ok(wd / (2.0 * u))
}

/// Landau amplitude `ψ(T) = sqrt(a (T_CDW − T)/(2 b))` for `T < T_CDW`, else 0.
///
/// Terms: PH-22-013
pub fn landau_amplitude(temperature: f64, t_cdw: f64, a: f64, b: f64) -> ElectronResult<f64> {
    let t = require_positive(temperature, "temperature")?;
    let tc = require_positive(t_cdw, "T_CDW")?;
    let av = require_positive(a, "Landau a")?;
    let bv = require_positive(b, "Landau b")?;
    if t >= tc {
        return Ok(0.0);
    }
    Ok((av * (tc - t) / (2.0 * bv)).sqrt())
}

/// Charge-density-wave profile `n(x) = n_0 [1 + A cos(Q x + φ)]`.
///
/// Terms: PH-22-013
pub fn cdw_density(x: f64, n0: f64, q: f64, amplitude: f64, phase: f64) -> ElectronResult<f64> {
    let xv = super::require_finite(x, "position")?;
    let n0v = require_positive(n0, "mean density")?;
    let qv = require_positive(q, "CDW wavevector")?;
    let a = require_non_negative(amplitude, "CDW amplitude")?;
    let ph = super::require_finite(phase, "CDW phase")?;
    Ok(n0v * (1.0 + a * (qv * xv + ph).cos()))
}

/// Depinning (sliding CDW) current `j = 0` for `E ≤ E_T`, else `σ (E − E_T)`.
///
/// Terms: PH-22-013
pub fn depinning_current(
    electric_field: f64,
    threshold_field: f64,
    conductivity: f64,
) -> ElectronResult<f64> {
    let e = super::require_finite(electric_field, "electric field")?;
    let et = require_positive(threshold_field, "threshold field")?;
    let sigma = require_non_negative(conductivity, "conductivity")?;
    if e <= et {
        return Ok(0.0);
    }
    Ok(sigma * (e - et))
}
