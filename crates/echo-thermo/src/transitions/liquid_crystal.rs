//! Maier–Saupe nematic mean-field model of the liquid-crystal transition.
//!
//! The orientation distribution is `p(x) proportional to exp(u S P_2(x))`
//! with `x = cos(theta)`, `P_2(x) = (3 x^2 - 1)/2`, and the self-consistency
//! condition `S = <P_2>`. The isotropic–nematic transition occurs at
//! `u_c ≈ 4.541` with an order-parameter jump `S_c ≈ 0.429` (Maier & Saupe
//! 1958/1959; numerical values bibliographically unverified).
//!
//! Terms: PH-06-053

use echo_core::units::Temperature;

use super::{TransitionsError, positive};

/// Coupling ratio at the isotropic–nematic transition `u_c = U/(k_B T_NI)`.
pub const U_CRITICAL: f64 = 4.541_459;

/// Order parameter at the isotropic–nematic transition.
pub const S_CRITICAL: f64 = 0.429_03;

/// `P_2(cos theta)` for `x = cos theta`.
fn p2(x: f64) -> f64 {
    0.5 * (3.0 * x * x - 1.0)
}

/// Averages `<P_2>` and `<P_2^2>` under `p(x) proportional to exp(m P_2(x))`
/// by composite Simpson on `x in [-1, 1]`.
fn orientation_moments(m: f64) -> (f64, f64, f64) {
    const N: usize = 400;
    let h = 2.0 / N as f64;
    let mut z = 0.0;
    let mut p2_mean = 0.0;
    let mut p4_mean = 0.0;
    for i in 0..=N {
        let x = -1.0 + i as f64 * h;
        let w = if i == 0 || i == N {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        let p = p2(x);
        let e = (m * p).exp();
        z += w * e;
        p2_mean += w * e * p;
        p4_mean += w * e * p * p;
    }
    (p2_mean / z, p4_mean / z, z * h / 3.0)
}

/// Mean-field free energy per particle divided by `k_B T`:
/// `f(S) = (1/2) u S^2 - ln(Z(u S)/2)`.
fn free_energy(u: f64, s: f64) -> f64 {
    let (_, _, z) = orientation_moments(u * s);
    0.5 * u * s * s - (z / 2.0).ln()
}

/// Self-consistent order parameter `S(u)` at coupling `u = U/(k_B T)`.
///
/// Chooses the global minimum of the Maier–Saupe free energy among the
/// isotropic `S = 0` solution and the nematic solutions.
///
/// Terms: PH-06-053
pub fn order_parameter_from_u(u: f64) -> Result<f64, TransitionsError> {
    if !u.is_finite() || u < 0.0 {
        return Err(TransitionsError::OutOfRange {
            quantity: "Maier-Saupe coupling",
            bound: "finite and >= 0",
        });
    }
    let f_iso = free_energy(u, 0.0);
    // Scan for roots of g(S) = S - <P_2>(u S), S in (0, 1).
    const GRID: usize = 200;
    let mut best_s = 0.0_f64;
    let mut best_f = f_iso;
    let mut prev_s = 0.0_f64;
    let mut prev_g = -orientation_moments(u * prev_s).0;
    for i in 1..=GRID {
        let s = i as f64 / GRID as f64;
        let g = s - orientation_moments(u * s).0;
        if prev_g == 0.0 || prev_g * g < 0.0 {
            let mut lo = prev_s;
            let mut hi = s;
            let glo = prev_g;
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                let gm = mid - orientation_moments(u * mid).0;
                if glo * gm <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let root = 0.5 * (lo + hi);
            let f_root = free_energy(u, root);
            if f_root < best_f - 1.0e-14 {
                best_f = f_root;
                best_s = root;
            }
        }
        prev_s = s;
        prev_g = g;
    }
    Ok(best_s)
}

/// Nematic order parameter at temperature `temperature` for a material whose
/// isotropic–nematic transition is at `transition_temperature`.
///
/// Uses `U/k_B = U_CRITICAL * T_NI`, so the transition sits at `T_NI`.
///
/// Terms: PH-06-053
pub fn maier_saupe_order(
    temperature: Temperature,
    transition_temperature: Temperature,
) -> Result<f64, TransitionsError> {
    let t = positive(temperature.value(), "temperature")?;
    let t_ni = positive(transition_temperature.value(), "transition temperature")?;
    let u = U_CRITICAL * t_ni / t;
    order_parameter_from_u(u)
}

/// Birefringence `Delta n = delta_n_max * S` linear in the order parameter.
///
/// Terms: PH-06-053
pub fn birefringence(delta_n_max: f64, order: f64) -> Result<f64, TransitionsError> {
    let dn = positive(delta_n_max, "maximum birefringence")?;
    let s = order;
    if !s.is_finite() || !(0.0..=1.0).contains(&s) {
        return Err(TransitionsError::OutOfRange {
            quantity: "order parameter",
            bound: "0 <= S <= 1",
        });
    }
    Ok(dn * s)
}
