//! Vertical ice temperature and the temperature dependence of Glen's flow coefficient.
//!
//! Steady heat conduction with constant downward advection `w` (the Robin, 1955
//! solution; the text is unverified here) is
//!
//! `kappa T'' - w T' = 0`, `0 <= z <= H`, `T(0) = T_s`, `T(H) = T_b`,
//!
//! with `z` measured downward from the surface. With the Peclet number
//! `Pe = w H / kappa`,
//!
//! `T(z) = T_s + (T_b - T_s) (exp(Pe z / H) - 1) / (exp(Pe) - 1)`,
//!
//! which tends to the linear profile as `Pe -> 0`. The finite-difference solver uses
//! second-order central differences and solves the tridiagonal boundary-value problem.
//!
//! The Arrhenius flow coefficient is `A(T) = A_0 exp(-Q / (R T))`. `A_0` and `Q` are
//! arguments, not defaults (the card leaves `Q` unverified).
//!
//! Terms: PH-10-015

use echo_core::units::{Dim, Length, Quantity, Temperature, Velocity};
use typenum::{N1, P2, Z0};

use super::{GlacierError, solve_tridiagonal};

/// Thermal diffusivity `kappa`, units m^2 s^-1.
///
/// Terms: PH-10-015
pub type ThermalDiffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

fn validate_column(
    thickness: Length<f64>,
    diffusivity: ThermalDiffusivity<f64>,
    surface_temperature: Temperature<f64>,
    base_temperature: Temperature<f64>,
) -> Result<(f64, f64), GlacierError> {
    let h = thickness.value();
    let kappa = diffusivity.value();
    if !h.is_finite()
        || h <= 0.0
        || !kappa.is_finite()
        || kappa <= 0.0
        || !surface_temperature.value().is_finite()
        || !base_temperature.value().is_finite()
    {
        return Err(GlacierError::InvalidParameter);
    }
    Ok((h, kappa))
}

fn pe_over_h(
    velocity: Velocity<f64>,
    diffusivity: ThermalDiffusivity<f64>,
) -> Result<f64, GlacierError> {
    let w = velocity.value();
    let kappa = diffusivity.value();
    if !w.is_finite() || !kappa.is_finite() || kappa <= 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(w / kappa)
}

/// Analytic Robin temperature at depth `z` below the surface.
///
/// `velocity` is the downward advection speed `w` (positive into the ice). Errors
/// if `z` is outside `[0, H]` or a parameter is invalid.
///
/// Terms: PH-10-015
pub fn robin_temperature(
    surface_temperature: Temperature<f64>,
    base_temperature: Temperature<f64>,
    thickness: Length<f64>,
    velocity: Velocity<f64>,
    diffusivity: ThermalDiffusivity<f64>,
    depth: Length<f64>,
) -> Result<Temperature<f64>, GlacierError> {
    let (h, _kappa) = validate_column(
        thickness,
        diffusivity,
        surface_temperature,
        base_temperature,
    )?;
    let ratio = pe_over_h(velocity, diffusivity)?;
    let z = depth.value();
    if !z.is_finite() || z < 0.0 || z > h {
        return Err(GlacierError::InvalidParameter);
    }
    let ts = surface_temperature.value();
    let tb = base_temperature.value();
    let pe = ratio * h;
    let frac = if pe.abs() < 1e-8 {
        z / h
    } else {
        (pe * z / h).exp_m1() / pe.exp_m1()
    };
    Ok(Temperature::new(ts + (tb - ts) * frac))
}

/// Finite-difference vertical temperature profile on `intervals + 1` nodes from
/// the surface (`z = 0`) to the bed (`z = H`).
///
/// Uses second-order central differences. Errors if `intervals < 2` or a parameter
/// is invalid.
///
/// Terms: PH-10-015
pub fn solve_vertical_temperature(
    surface_temperature: Temperature<f64>,
    base_temperature: Temperature<f64>,
    thickness: Length<f64>,
    velocity: Velocity<f64>,
    diffusivity: ThermalDiffusivity<f64>,
    intervals: usize,
) -> Result<Vec<Temperature<f64>>, GlacierError> {
    let (h, _kappa) = validate_column(
        thickness,
        diffusivity,
        surface_temperature,
        base_temperature,
    )?;
    if intervals < 2 {
        return Err(GlacierError::InvalidShape);
    }
    let ratio = pe_over_h(velocity, diffusivity)?;
    let dz = h / intervals as f64;
    let ts = surface_temperature.value();
    let tb = base_temperature.value();
    let mut profile = vec![Temperature::new(0.0); intervals + 1];
    profile[0] = surface_temperature;
    profile[intervals] = base_temperature;
    let m = intervals - 1;
    let mut lower = vec![0.0; m];
    let mut diag = vec![0.0; m];
    let mut upper = vec![0.0; m];
    let mut rhs = vec![0.0; m];
    for j in 0..m {
        // i = j + 1
        let i = j + 1;
        lower[j] = 1.0 / (dz * dz) + ratio / (2.0 * dz);
        diag[j] = -2.0 / (dz * dz);
        upper[j] = 1.0 / (dz * dz) - ratio / (2.0 * dz);
        if i == 1 {
            rhs[j] -= lower[j] * ts;
            lower[j] = 0.0;
        }
        if i == intervals - 1 {
            rhs[j] -= upper[j] * tb;
            upper[j] = 0.0;
        }
    }
    let solution =
        solve_tridiagonal(&lower, &diag, &upper, &rhs).ok_or(GlacierError::NonConvergent)?;
    for (j, val) in solution.into_iter().enumerate() {
        profile[j + 1] = Temperature::new(val);
    }
    Ok(profile)
}

/// Arrhenius flow coefficient `A(T) = A_0 exp(-Q / (R T))`.
///
/// `pre_exponential` has the same units as `A` (`Pa^-n s^-1`), `activation_energy`
/// is `Q` in J mol^-1, `gas_constant` is `R` in J mol^-1 K^-1, and `temperature`
/// is the absolute temperature in K.
///
/// Terms: PH-10-015
pub fn arrhenius_flow_coefficient(
    pre_exponential: f64,
    activation_energy: f64,
    temperature: Temperature<f64>,
    gas_constant: f64,
) -> Result<f64, GlacierError> {
    let t = temperature.value();
    if !pre_exponential.is_finite()
        || pre_exponential <= 0.0
        || !activation_energy.is_finite()
        || !t.is_finite()
        || t <= 0.0
        || !gas_constant.is_finite()
        || gas_constant <= 0.0
    {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(pre_exponential * (-activation_energy / (gas_constant * t)).exp())
}
