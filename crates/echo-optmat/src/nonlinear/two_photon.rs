//! Two-photon absorption: nonlinear attenuation `dI/dz = -beta I^2` and the
//! conversion from a two-photon cross section to the absorption coefficient.
//!
//! Two photons are absorbed per excitation event, so the energy removed per event is
//! `2 h nu` and the event rate per volume `(1/2) sigma_2 N (I / h nu)^2` gives
//! `-dI/dz = 2 h nu * rate = sigma_2 N I^2 / (h nu)`. Hence
//! `beta = sigma_2 N / (h nu)` (with `sigma_2` in m^4 s, e.g. 1 GM = 1e-58 m^4 s);
//! the symmetry factor 1/2 of the pair rate cancels the two photons.
//!
//! The intensity solution is `I(z) = I0 / (1 + beta I0 z)` (card PH-08-096).
//!
//! Terms: PH-08-096

use echo_core::units::Length;

use super::{NonlinearError, non_negative, positive};

/// Two-photon absorption coefficient `beta = sigma_2 N / (h nu)` in m/W from the
/// two-photon cross section `sigma_2` (m^4 s), number density `density` (m^-3) and
/// photon energy `photon_energy` (J).
///
/// Terms: PH-08-096
pub fn beta_from_sigma2(
    sigma2: f64,
    density: f64,
    photon_energy: f64,
) -> Result<f64, NonlinearError> {
    let s = non_negative(sigma2, "two-photon cross section")?;
    let n = non_negative(density, "number density")?;
    let e = positive(photon_energy, "photon energy")?;
    Ok(s * n / e)
}

/// Two-photon excitation rate per volume (m^-3 s^-1):
/// `(1/2) sigma_2 N (I / (h nu))^2`.
///
/// Terms: PH-08-096
pub fn excitation_rate(
    sigma2: f64,
    density: f64,
    intensity: f64,
    photon_energy: f64,
) -> Result<f64, NonlinearError> {
    let s = non_negative(sigma2, "two-photon cross section")?;
    let n = non_negative(density, "number density")?;
    let i = non_negative(intensity, "intensity")?;
    let e = positive(photon_energy, "photon energy")?;
    let flux = i / e;
    Ok(0.5 * s * n * flux * flux)
}

/// Local power absorbed per volume `beta I^2` (W/m^3) by two-photon absorption.
///
/// Terms: PH-08-096
pub fn absorbed_power_density(beta: f64, intensity: f64) -> Result<f64, NonlinearError> {
    let b = non_negative(beta, "two-photon absorption coefficient")?;
    let i = non_negative(intensity, "intensity")?;
    Ok(b * i * i)
}

/// Intensity after propagation through a two-photon absorber, obtained by RK4
/// integration of `dI/dz = -beta I^2`.
///
/// Terms: PH-08-096
pub fn transmitted_rk4(
    i0: f64,
    beta: f64,
    length: Length,
    steps: usize,
) -> Result<f64, NonlinearError> {
    let i_0 = non_negative(i0, "input intensity")?;
    let b = non_negative(beta, "two-photon absorption coefficient")?;
    let l = non_negative(length.value(), "length")?;
    if steps == 0 {
        return Err(super::invalid("steps must be positive"));
    }
    let dz = l / steps as f64;
    let f = |i: f64| -b * i * i;
    let mut i = i_0;
    for _ in 0..steps {
        let k1 = f(i);
        let k2 = f(i + 0.5 * dz * k1);
        let k3 = f(i + 0.5 * dz * k2);
        let k4 = f(i + dz * k3);
        i += dz / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    Ok(i)
}

/// Profile `(z, I)` of the two-photon absorber at `steps + 1` nodes.
///
/// Terms: PH-08-096
pub fn profile_rk4(
    i0: f64,
    beta: f64,
    length: Length,
    steps: usize,
) -> Result<Vec<(f64, f64)>, NonlinearError> {
    let i_0 = non_negative(i0, "input intensity")?;
    let b = non_negative(beta, "two-photon absorption coefficient")?;
    let l = non_negative(length.value(), "length")?;
    if steps == 0 {
        return Err(super::invalid("steps must be positive"));
    }
    let dz = l / steps as f64;
    let f = |i: f64| -b * i * i;
    let mut i = i_0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, i));
    for k in 1..=steps {
        let k1 = f(i);
        let k2 = f(i + 0.5 * dz * k1);
        let k3 = f(i + 0.5 * dz * k2);
        let k4 = f(i + dz * k3);
        i += dz / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((k as f64 * dz, i));
    }
    Ok(out)
}
