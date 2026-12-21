//! Refractive index of moist air (Ciddor 1996).
//!
//! Source: P. E. Ciddor, "Refractive index of air: new equations for the
//! visible and near infrared", *Appl. Opt.* 35, 1566–1573 (1996).
//! Equations and constants were checked against the equation images on the
//! NIST Engineering Metrology Toolbox documentation page
//! (<https://emtoolbox.nist.gov/Wavelength/Documentation.asp>, Appendix A,
//! equations A1–A41). The Ciddor check-value table itself was not available
//! as text, so the constants are verified against the printed equations only.
//!
//! Validity range as stated on the NIST page: 300–1700 nm, −40 to 100 °C,
//! 80–120 kPa, 0–100 % relative humidity, CO₂ 0–2000 µmol/mol.
//!
//! Terms: PH-08-119, PH-08-008

use echo_core::units::{Length, Pressure, Temperature};

/// Reference temperature of the dry-air density, K (Ciddor A27: T_R1).
const T_R1: f64 = 288.15;
/// Reference pressure of the dry-air density, Pa (Ciddor A27: p_R1).
const P_R1: f64 = 101_325.0;
/// Compressibility of dry air at the reference state (Ciddor A28: Z_a).
const Z_A: f64 = 0.999_592_211_5;
/// Water-vapour reference density, kg m⁻³: the denominator of the vapour term
/// in Ciddor A41. The NIST image (A29) is read as ρ_vs; the symbol is not
/// fully legible there, so this reading is noted as an open point.
const RHO_VS: f64 = 0.009_859_38;
/// Universal gas constant, J mol⁻¹ K⁻¹ (Ciddor A30).
const R_GAS: f64 = 8.314_472;
/// Molar mass of water vapour, kg mol⁻¹ (Ciddor A30).
const M_V: f64 = 0.018_015;

/// Enhancement factor coefficients (Ciddor A16, A17).
const ALPHA: f64 = 1.000_62;
const BETA: f64 = 3.14e-8;
const GAMMA: f64 = 5.6e-7;

/// Water-vapour refractivity coefficients (Ciddor A21), `w_i`.
const W: [f64; 4] = [295.235, 2.6422, -0.032_38, 0.004_028];
/// Dry-air refractivity coefficients (Ciddor A22): `k0, k1, k2, k3`.
const K: [f64; 4] = [238.0185, 5_792_105.0, 57.362, 167_917.0];
/// Compressibility coefficients (Ciddor A23–A26).
const A_COEF: [f64; 3] = [1.58123e-6, -2.9331e-8, 1.1043e-10];
const B_COEF: [f64; 2] = [5.707e-6, -2.051e-8];
const C_COEF: [f64; 2] = [1.9898e-4, -2.376e-6];
const D_COEF: f64 = 1.83e-11;
const E_COEF: f64 = -0.765e-8;

/// Saturation vapour pressure coefficients (Ciddor A8, A9).
const SVP_A1: f64 = -13.928_169;
const SVP_A2: f64 = 34.707_823_8;

/// Refractive index of moist air at the given conditions.
///
/// - `wavelength`: vacuum wavelength (valid 300–1700 nm).
/// - `temperature`: air temperature (K, SI; valid −40 to 100 °C).
/// - `pressure`: total pressure (Pa; valid 80–120 kPa).
/// - `relative_humidity_percent`: relative humidity in percent (0–100).
/// - `co2_ppm`: CO₂ amount fraction in µmol/mol (use 450 for a typical
///   value; 400 is the reference of the molar-mass term).
///
/// Returns the dimensionless refractive index `n` (≈ 1.0003 at STP).
///
/// Terms: PH-08-119, PH-08-008
pub fn refractive_index(
    wavelength: Length,
    temperature: Temperature,
    pressure: Pressure,
    relative_humidity_percent: f64,
    co2_ppm: f64,
) -> f64 {
    let lambda_um = wavelength.value() * 1e6;
    let t_k = temperature.value();
    let p = pressure.value();
    let t = t_k - 273.15; // Celsius, used in the empirical polynomials.

    // Wavenumber squared in µm⁻² (Ciddor A31).
    let s = 1.0 / (lambda_um * lambda_um);

    // Refractivity of standard dry air and of pure water vapour at the
    // standard composition (Ciddor A32, A33).
    let r_as = 1e-8 * (K[1] / (K[0] - s) + K[3] / (K[2] - s));
    let r_vs = 1.022e-8 * (W[0] + W[1] * s + W[2] * s * s + W[3] * s * s * s);

    // CO₂ corrections (Ciddor A34, A35).
    let m_a = 0.028_963_5 + 1.2011e-8 * (co2_ppm - 400.0);
    let r_axs = r_as * (1.0 + 5.34e-7 * (co2_ppm - 450.0));

    // Saturation vapour pressure, Pa (Ciddor A10–A13).
    let theta = t_k / 273.16;
    let y = SVP_A1 * (1.0 - theta.powf(-1.5)) + SVP_A2 * (1.0 - theta.powf(-1.25));
    let p_vs = 611.657 * y.exp();
    // Partial pressure of water vapour (Ciddor A14, A15).
    let p_v = relative_humidity_percent / 100.0 * p_vs;

    // Enhancement factor and mole fraction of water vapour (Ciddor A16–A18).
    let f = ALPHA + BETA * p + GAMMA * t * t;
    let x_v = f * p_v / p;

    // Compressibility of moist air (Ciddor A37).
    let a = A_COEF[0] + A_COEF[1] * t + A_COEF[2] * t * t;
    let b = B_COEF[0] + B_COEF[1] * t;
    let c = C_COEF[0] + C_COEF[1] * t;
    let z_m = 1.0 - (p / t_k) * (a + b * x_v + c * x_v * x_v)
        + (p / t_k).powi(2) * (D_COEF + E_COEF * x_v * x_v);

    // Densities (Ciddor A38–A40).
    let rho_axs = P_R1 * m_a / (Z_A * R_GAS * T_R1);
    let rho_v = x_v * p * M_V / (z_m * R_GAS * t_k);
    let rho_a = (1.0 - x_v) * p * m_a / (z_m * R_GAS * t_k);

    // Refractive index (Ciddor A41).
    1.0 + (rho_a / rho_axs) * r_axs + (rho_v / RHO_VS) * r_vs
}
