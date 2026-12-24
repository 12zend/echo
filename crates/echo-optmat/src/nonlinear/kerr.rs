//! Kerr nonlinearity: intensity-dependent refractive index, nonlinear phase
//! accumulation and the induced birefringence.
//!
//! `n(I) = n0 + n2 I`; phase shift `Delta phi = k0 n2 I L` for a uniform beam
//! (Boyd, *Nonlinear Optics*, 3rd ed., 2008; card PH-08-069, PH-08-072).
//!
//! Terms: PH-08-069, PH-08-072

use echo_core::units::Length;

use super::{NonlinearError, non_negative, positive};

/// Intensity-dependent refractive index `n = n0 + n2 I`.
///
/// `n2` is in m^2/W and `intensity` in W/m^2.
///
/// Terms: PH-08-069, PH-08-072
pub fn nonlinear_index(n0: f64, n2: f64, intensity: f64) -> Result<f64, NonlinearError> {
    let n_0 = positive(n0, "linear refractive index")?;
    let n_2 = non_negative(n2, "nonlinear refractive index")?;
    let i = non_negative(intensity, "intensity")?;
    Ok(n_0 + n_2 * i)
}

/// Nonlinear phase shift `Delta phi = 2 pi n2 I L / lambda` (radians) of a uniform
/// plane wave in length `length` at vacuum wavelength `wavelength`.
///
/// Terms: PH-08-069, PH-08-071
pub fn nonlinear_phase_shift(
    n2: f64,
    intensity: f64,
    length: Length,
    wavelength: Length,
) -> Result<f64, NonlinearError> {
    let n_2 = non_negative(n2, "nonlinear refractive index")?;
    let i = non_negative(intensity, "intensity")?;
    let l = positive(length.value(), "length")?;
    let lambda = positive(wavelength.value(), "wavelength")?;
    Ok(2.0 * std::f64::consts::PI * n_2 * i * l / lambda)
}

/// Phase accumulated along `z in [0, length]` for a uniform beam with index
/// `n0 + n2 I`, integrated by RK4 at `steps` steps. Returns `(z, phi)` where `phi` is
/// the total phase `k0 (n0 + n2 I) z`.
///
/// Terms: PH-08-069, PH-08-071
pub fn integrate_phase(
    n0: f64,
    n2: f64,
    intensity: f64,
    length: Length,
    wavelength: Length,
    steps: usize,
) -> Result<Vec<(f64, f64)>, NonlinearError> {
    let _ = positive(n0, "linear refractive index")?;
    let n_2 = non_negative(n2, "nonlinear refractive index")?;
    let i = non_negative(intensity, "intensity")?;
    let l = positive(length.value(), "length")?;
    let lambda = positive(wavelength.value(), "wavelength")?;
    if steps == 0 {
        return Err(super::invalid("steps must be positive"));
    }
    let k0 = 2.0 * std::f64::consts::PI / lambda;
    let slope = k0 * (n0 + n_2 * i);
    let dz = l / steps as f64;
    let mut phi = 0.0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, 0.0));
    for k in 1..=steps {
        // d(phi)/dz is constant for a uniform beam; RK4 still evaluates it in four stages.
        let k1 = slope;
        let k2 = slope;
        let k3 = slope;
        let k4 = slope;
        phi += dz / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((k as f64 * dz, phi));
    }
    Ok(out)
}

/// Induced birefringence `Delta n = lambda K I` (dimensionless); `wavelength` in metres,
/// `K` the polarization-dependent Kerr constant in m/W and `intensity` in W/m^2 (card
/// PH-08-072).
///
/// Terms: PH-08-072
pub fn kerr_birefringence(
    wavelength: Length,
    kerr_constant: f64,
    intensity: f64,
) -> Result<f64, NonlinearError> {
    let lambda = positive(wavelength.value(), "wavelength")?;
    let k = non_negative(kerr_constant, "Kerr constant")?;
    let i = non_negative(intensity, "intensity")?;
    Ok(lambda * k * i)
}

/// Phase retardance `delta = 2 pi L Delta n / lambda` (radians) between the two
/// polarizations.
///
/// Terms: PH-08-072
pub fn phase_retardance(
    delta_n: f64,
    length: Length,
    wavelength: Length,
) -> Result<f64, NonlinearError> {
    let dn = delta_n;
    if !dn.is_finite() {
        return Err(super::invalid("delta n must be finite"));
    }
    let l = positive(length.value(), "length")?;
    let lambda = positive(wavelength.value(), "wavelength")?;
    Ok(2.0 * std::f64::consts::PI * dn * l / lambda)
}

/// Retardance of the induced Kerr birefringence, combining [`kerr_birefringence`] and
/// [`phase_retardance`].
///
/// Terms: PH-08-072
pub fn kerr_retardance(
    wavelength: Length,
    kerr_constant: f64,
    intensity: f64,
    length: Length,
) -> Result<f64, NonlinearError> {
    let dn = kerr_birefringence(wavelength, kerr_constant, intensity)?;
    phase_retardance(dn, length, wavelength)
}
