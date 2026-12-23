//! Density-fluctuation (Einstein-Smoluchowski) scattering of pure water at 90 degrees.
//!
//! Formula (Zhang & Hu 2009, Optics Express 17, 1671, Eq. (2), the form the lead specified):
//!
//! `β_d(90°) = (π² / (2 λ⁴)) (ρ ∂n²/∂ρ)²_T · k T β_T · f(δ)`
//!
//! - `λ`: vacuum wavelength; `n`: refractive index of water (IAPWS R9-97 in this crate).
//! - `ρ`: density (kg m^-3); `T`: absolute temperature (K); `β_T`: isothermal compressibility (Pa^-1).
//! - `f(δ) = (6 + 6δ)/(6 − 7δ)`: Cabannes factor, `δ = 0.039` (depolarisation ratio of water).
//! - `k`: Boltzmann constant, exact in the SI (2019): 1.380649e-23 J K^-1.
//! - Result: volume scattering function at 90° in m^-1 sr^-1.
//!
//! Sources of the parameters (all from Zhang & Hu 2009, Table 1, checked on the page image):
//! - ρ(T) at S = 0: Table 1, ref. [21] (Millero & Poisson / UNESCO polynomial, `b0..b5`).
//! - β_T at S = 0: Table 1, ref. [23] (Millero et al. 1980), `1/(b0 + b1 T + … + b4 T⁴)` in bar^-1.
//! - ρ ∂n²/∂ρ: numerical derivative of the R9-97 index (this crate), and the Lorentz-Lorenz form
//!   of Table 1, ref. [3] (Zhang & Hu 2008), used as an independent check in the tests.
//! - δ = 0.039: Table 1, ref. [4] (Farinato & Rowell). The Zhang & Hu (2009) text says the model
//!   agrees with Morel's measurements to about 1 % for δ = 0.039, and to 3.7 % for δ = 0.051.
//!
//! Not included: the concentration-fluctuation term (salts, `not_modelled`), and any validation
//! against tabulated measurements (not yet obtained; see `data/optics/ocean/README.md`).
//!
//! Terms: (none in coverage yet)

use core::f64::consts::PI;

use echo_core::units::{Density, Length, Temperature};

use crate::transparent::{WaterError, WaterIor};

/// Boltzmann constant, exact in the SI since 2019 (BIPM; CODATA 2018), J K^-1.
pub const BOLTZMANN: f64 = 1.380649e-23;

/// Depolarisation ratio of water used by Zhang & Hu (2009), Table 1, ref. [4].
pub const DEPOLARISATION_RATIO: f64 = 0.039;

/// Cabannes factor `f(δ) = (6 + 6δ)/(6 − 7δ)`.
pub fn cabannes_factor(delta: f64) -> f64 {
    (6.0 + 6.0 * delta) / (6.0 - 7.0 * delta)
}

/// Density of pure water (S = 0) in kg m^-3 at `t_c` (°C), Table 1 ref. [21], valid 0–30 °C.
pub fn pure_water_density(t_c: f64) -> f64 {
    const B: [f64; 6] = [
        999.842594,
        6.793952e-2,
        -9.09529e-3,
        1.001685e-4,
        -1.120083e-6,
        6.536332e-9,
    ];
    let mut sum = 0.0;
    let mut p = 1.0;
    for b in B {
        sum += b * p;
        p *= t_c;
    }
    sum
}

/// Isothermal compressibility of pure water (S = 0) in Pa^-1 at `t_c` (°C), Table 1 ref. [23]
/// (Millero et al. 1980). The polynomial gives bar^-1; it is converted with 1 bar = 1e5 Pa.
pub fn pure_water_compressibility(t_c: f64) -> f64 {
    const B: [f64; 5] = [19652.21, 148.4206, -2.327105, 1.360477e-2, -5.155288e-5];
    let mut sum = 0.0;
    let mut p = 1.0;
    for b in B {
        sum += b * p;
        p *= t_c;
    }
    1.0 / sum / 1.0e5
}

/// `ρ (∂n²/∂ρ)_T` from the numerical derivative of the R9-97 index at fixed temperature.
///
/// Central difference in density with a relative step of 1e-5. Returns `WaterError` outside
/// the endorsed range of the R9-97 formula.
pub fn rho_dn2_drho_numeric(
    ior: &WaterIor,
    lambda: Length<f64>,
    t_c: f64,
    rho: f64,
) -> Result<f64, WaterError> {
    let t = Temperature::new(t_c + 273.15);
    let h = 1.0e-5 * rho;
    let n2 = |r: f64| -> Result<f64, WaterError> {
        let n = ior.refractive_index(lambda, t, Density::new(r))?;
        Ok(n * n)
    };
    let dn2 = (n2(rho + h)? - n2(rho - h)?) / (2.0 * h);
    Ok(rho * dn2)
}

/// `ρ (∂n²/∂ρ)_T` from the Lorentz-Lorenz form of Table 1, ref. [3]:
/// `(n² − 1)[1 + (2/3)(n² + 2)((n² − 1)/(3n))²]`, with `n` from R9-97 at the same state.
pub fn lorentz_rho_dn2_drho(
    ior: &WaterIor,
    lambda: Length<f64>,
    t_c: f64,
    rho: f64,
) -> Result<f64, WaterError> {
    let t = Temperature::new(t_c + 273.15);
    let n = ior.refractive_index(lambda, t, Density::new(rho))?;
    let n2 = n * n;
    let q = (n2 - 1.0) / (3.0 * n);
    Ok((n2 - 1.0) * (1.0 + (2.0 / 3.0) * (n2 + 2.0) * q * q))
}

/// Density-fluctuation volume scattering function at 90° for pure water, in m^-1 sr^-1.
///
/// Uses the R9-97 index and its numerical density derivative, the density and compressibility
/// polynomials of Table 1 (S = 0), and `δ = DEPOLARISATION_RATIO`.
///
/// Terms: (none in coverage yet)
pub fn beta90_density(ior: &WaterIor, lambda: Length<f64>, t_c: f64) -> Result<f64, WaterError> {
    let rho = pure_water_density(t_c);
    let g = rho_dn2_drho_numeric(ior, lambda, t_c, rho)?;
    let t_k = t_c + 273.15;
    let kt = BOLTZMANN * t_k * pure_water_compressibility(t_c);
    let lam = lambda.value();
    Ok(PI * PI / (2.0 * lam.powi(4)) * g * g * kt * cabannes_factor(DEPOLARISATION_RATIO))
}
