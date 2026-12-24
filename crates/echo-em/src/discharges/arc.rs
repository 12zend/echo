//! Steady radial Elenbaas-Heller arc column with linearised radiation loss.
//!
//! Model: `(1/r) d/dr (r kappa dT/dr) + sigma E^2 - g (T - T_w) = 0`,
//! with `dT/dr(0) = 0` and `T(R) = T_w`. Constants kappa and sigma; the
//! radiation term is a linearised closure of `P_rad(T)`.
//!
//! Terms: PH-07-050

use echo_core::units::{Length, Temperature};

use super::{
    Conductivity, DischargeError, ElectricField, RadiationCoefficient, ThermalConductivity, err,
};

/// Radial temperature solution of the arc column.
///
/// Terms: PH-07-050
#[derive(Debug, Clone, PartialEq)]
pub struct ArcSolution {
    /// Radial positions `r` from the axis to the wall, m.
    pub radius: Vec<Length>,
    /// Temperature at each radius.
    pub temperature: Vec<Temperature>,
}

/// Solves the steady radial heat equation on `[0, R]` with `cells` uniform
/// intervals by a conservative finite-difference scheme and the Thomas
/// algorithm.
///
/// Terms: PH-07-050
pub fn solve_arc_column(
    sigma: Conductivity,
    e: ElectricField,
    kappa: ThermalConductivity,
    radiation: RadiationCoefficient,
    wall_temperature: Temperature,
    radius: Length,
    cells: usize,
) -> Result<ArcSolution, DischargeError> {
    let (sig, ev, kap, g) = (sigma.value(), e.value(), kappa.value(), radiation.value());
    let (tw, r) = (wall_temperature.value(), radius.value());
    if !(sig.is_finite() && sig > 0.0) {
        return Err(err("conductivity must be positive and finite"));
    }
    if !(ev.is_finite() && ev > 0.0) {
        return Err(err("electric field must be positive and finite"));
    }
    if !(kap.is_finite() && kap > 0.0) {
        return Err(err("thermal conductivity must be positive and finite"));
    }
    if !(g.is_finite() && g >= 0.0) {
        return Err(err("radiation coefficient must be non-negative and finite"));
    }
    if !(tw.is_finite() && tw > 0.0) {
        return Err(err("wall temperature must be positive and finite"));
    }
    if !(r.is_finite() && r > 0.0) {
        return Err(err("radius must be positive and finite"));
    }
    if cells < 4 {
        return Err(err("need at least 4 cells"));
    }
    let n = cells;
    let h = r / n as f64;
    let q = sig * ev * ev;
    // Unknowns T_0..T_{n-1}; T_n = Tw.
    let mut lower = vec![0.0_f64; n];
    let mut diag = vec![0.0_f64; n];
    let mut upper = vec![0.0_f64; n];
    let mut rhs = vec![0.0_f64; n];
    // r = 0: kappa * 4 (T1 - T0) / h^2 + q - g (T0 - Tw) = 0.
    diag[0] = 4.0 * kap / (h * h) + g;
    upper[0] = -4.0 * kap / (h * h);
    rhs[0] = q + g * tw;
    for i in 1..n {
        let ri = i as f64 * h;
        let c_minus = kap / (h * h) - kap / (2.0 * h * ri);
        let c_plus = kap / (h * h) + kap / (2.0 * h * ri);
        let c_center = -2.0 * kap / (h * h) - g;
        // Rearranged: c_minus T_{i-1} + c_center T_i + c_plus T_{i+1} = -q - g Tw.
        lower[i] = c_minus;
        diag[i] = c_center;
        rhs[i] = -q - g * tw;
        if i + 1 < n {
            upper[i] = c_plus;
        } else {
            rhs[i] -= c_plus * tw;
        }
    }
    // Thomas algorithm.
    for i in 1..n {
        let factor = lower[i] / diag[i - 1];
        diag[i] -= factor * upper[i - 1];
        rhs[i] -= factor * rhs[i - 1];
    }
    let mut temp = vec![0.0_f64; n + 1];
    temp[n] = tw;
    temp[n - 1] = rhs[n - 1] / diag[n - 1];
    for i in (0..n - 1).rev() {
        temp[i] = (rhs[i] - upper[i] * temp[i + 1]) / diag[i];
    }
    let radius_out = (0..=n).map(|i| Length::new(i as f64 * h)).collect();
    let temperature = temp.into_iter().map(Temperature::new).collect();
    Ok(ArcSolution {
        radius: radius_out,
        temperature,
    })
}
