//! Normal grain growth: Laplace pressure on a curved grain boundary, boundary
//! velocity and the Burke–Turnbull mean-field growth law.
//!
//! Terms: PH-04-035

use echo_core::units::{Length, Pressure, Time, Velocity};

use super::{MetallurgyError, Result, positive};

/// Grain-boundary driving pressure `P = 2 γ_gb / r` (Pa).
///
/// `gamma_gb` is the grain-boundary energy density in J m^-2 and `radius` the
/// grain radius (m).
///
/// Terms: PH-04-035
pub fn grain_boundary_pressure(gamma_gb: f64, radius: Length) -> Result<Pressure> {
    let r = radius.value();
    if !(positive(gamma_gb) && positive(r)) {
        return Err(MetallurgyError::InvalidInput(
            "grain-boundary energy and radius must be positive",
        ));
    }
    Ok(Pressure::new(2.0 * gamma_gb / r))
}

/// Mean-field grain-growth rate constant for n = 2, `k = 16 M_gb γ_gb` (m² s^-1).
///
/// The factor follows from `r = D/2`, `dr/dt = M_gb (2 γ_gb / r)` and
/// `D² − D_0² = k t`: `r² − r_0² = 4 M_gb γ_gb t` gives `D² − D_0² = 16 M_gb γ_gb t`.
///
/// `mobility` is in m^4 J^-1 s^-1 and `gamma_gb` in J m^-2.
///
/// Terms: PH-04-035
pub fn burke_turnbull_k(mobility: f64, gamma_gb: f64) -> Result<f64> {
    if !(positive(mobility) && positive(gamma_gb)) {
        return Err(MetallurgyError::InvalidInput(
            "grain-boundary mobility and energy must be positive",
        ));
    }
    Ok(16.0 * mobility * gamma_gb)
}

/// Mean-field grain diameter `D(t) = (D_0^n + k t)^(1/n)` (m).
///
/// Terms: PH-04-035
pub fn grain_growth_diameter(d0: Length, k: f64, n: f64, time: Time) -> Result<Length> {
    let d0 = d0.value();
    let t = time.value();
    if !(positive(d0) && positive(k) && positive(n)) || t < 0.0 {
        return Err(MetallurgyError::InvalidInput(
            "grain growth needs D_0 > 0, k > 0, n > 0 and t ≥ 0",
        ));
    }
    let d = (d0.powf(n) + k * t).powf(1.0 / n);
    Ok(Length::new(d))
}

/// Mean-field growth rate `dD/dt = (k/n) D^(1−n)` (m s^-1).
///
/// Terms: PH-04-035
pub fn grain_growth_rate(diameter: Length, k: f64, n: f64) -> Result<Velocity> {
    let d = diameter.value();
    if !(positive(d) && positive(k) && positive(n)) {
        return Err(MetallurgyError::InvalidInput(
            "grain-growth rate needs D > 0, k > 0 and n > 0",
        ));
    }
    Ok(Velocity::new((k / n) * d.powf(1.0 - n)))
}
