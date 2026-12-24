//! Thermal radiation of a hot lava surface: Planck, Stefan–Boltzmann, Wien, colour, and cooling.
//!
//! Constants are the exact SI values (2018 redefinition, CODATA 2018 for the derived ones):
//! `h = 6.62607015×10⁻³⁴ J s`, `c = 299 792 458 m s⁻¹`, `k_B = 1.380649×10⁻²³ J K⁻¹`.
//! The Stefan–Boltzmann constant is computed from these, `σ = 2π⁵ k_B⁴ / (15 h³ c²)`, and is checked
//! against the CODATA 2018 value `5.670374419×10⁻⁸ W m⁻² K⁻⁴` in the tests.
//!
//! Spectral radiance of a black body: `L_λ = (2hc²/λ⁵) / (exp(hc/(λ k_B T)) − 1)`. The exitance
//! is `M = π L` for a Lambertian surface. The fraction of the exitance below `λ` has the closed
//! series (Planck, 1914; standard form)
//! `F(x) = (15/π⁴) Σ_{n≥1} e^{−n x}/n (x³ + 3x²/n + 6x/n² + 6/n³)` with `x = c₂/(λT)`,
//! `c₂ = hc/k_B`. It goes to 1 as `x → 0`.
//!
//! Emissivity `ε` is a material input (the caller supplies it; no default is set here).
//!
//! Colour: the spectrum is integrated with the CIE 1931 2° matching functions of `echo_core`
//! (`spectrum_to_xyz`), converted to linear sRGB with the IEC 61966-2-1 matrix (D65), and encoded
//! with the sRGB transfer function. Brightness is the caller's single exposure factor.
//!
//! Terms: PH-13-011

use echo_core::spectral::spectrum::Spectrum;
use echo_core::spectral::xyz::spectrum_to_xyz_normalized;
use echo_core::units::Quantity;
use echo_core::units::{Dimensionless, Length, SpectralRadiance, Temperature, Time};

use super::{AreaEnergy, ArealHeatCapacity, VolcanicError};
use crate::surface_climate::Irradiance;

/// Planck constant `h` (J s), exact.
pub const PLANCK_H: f64 = 6.626_070_15e-34;
/// Speed of light in vacuum `c` (m s⁻¹), exact.
pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;
/// Boltzmann constant `k_B` (J K⁻¹), exact.
pub const BOLTZMANN_K: f64 = 1.380_649e-23;

/// Second radiation constant `c₂ = h c / k_B` (m K).
pub fn second_radiation_constant() -> f64 {
    PLANCK_H * SPEED_OF_LIGHT / BOLTZMANN_K
}

/// Stefan–Boltzmann constant `σ = 2π⁵ k_B⁴ / (15 h³ c²)` (W m⁻² K⁻⁴), computed from the exact constants.
pub fn stefan_boltzmann() -> f64 {
    let pi = std::f64::consts::PI;
    2.0 * pi.powi(5) * BOLTZMANN_K.powi(4) / (15.0 * PLANCK_H.powi(3) * SPEED_OF_LIGHT.powi(2))
}

/// Lower edge of the visible band (m), the usual 380 nm.
pub const VISIBLE_MIN: f64 = 380e-9;
/// Upper edge of the visible band (m), the usual 780 nm.
pub const VISIBLE_MAX: f64 = 780e-9;

/// Spectral radiance `L_λ` of a black body at temperature `t` and wavelength `lambda`.
///
/// Terms: PH-13-011
pub fn planck_radiance(lambda: Length, t: Temperature) -> SpectralRadiance {
    let lam = lambda.value();
    let t = t.value();
    let x = second_radiation_constant() / (lam * t);
    let l = 2.0 * PLANCK_H * SPEED_OF_LIGHT.powi(2) / lam.powi(5) / x.exp_m1();
    Quantity::new(l)
}

/// Total exitance `σ T⁴` of a black body (W m⁻²).
///
/// Terms: PH-13-011
pub fn blackbody_exitance(t: Temperature) -> Irradiance {
    Quantity::new(stefan_boltzmann() * t.value().powi(4))
}

/// Exitance `π L_λ` between `lambda_min` and `lambda_max` by Simpson's rule on `n` intervals (W m⁻²).
///
/// `n` must be even and at least 2.
///
/// Terms: PH-13-011
pub fn band_exitance_quadrature(
    t: Temperature,
    lambda_min: Length,
    lambda_max: Length,
    n: usize,
) -> Result<Irradiance, VolcanicError> {
    if n < 2 || n % 2 != 0 {
        return Err(VolcanicError(
            "Simpson needs an even number of intervals >= 2".into(),
        ));
    }
    let (a, b) = (lambda_min.value(), lambda_max.value());
    if !(a > 0.0 && b > a) {
        return Err(VolcanicError(
            "band edges must satisfy 0 < min < max".into(),
        ));
    }
    let h = (b - a) / n as f64;
    let f = |lam: f64| std::f64::consts::PI * planck_radiance(Length::new(lam), t).value();
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(a + i as f64 * h);
    }
    Ok(Quantity::new(sum * h / 3.0))
}

/// Fraction of the black-body exitance below wavelength `lambda` (closed series, see the module doc).
///
/// Terms: PH-13-011
pub fn fraction_below(t: Temperature, lambda: Length) -> Dimensionless {
    let x = second_radiation_constant() / (lambda.value() * t.value());
    let mut sum = 0.0;
    for n in 1..=200 {
        let nf = n as f64;
        let term = (-nf * x).exp() / nf
            * (x.powi(3) + 3.0 * x * x / nf + 6.0 * x / (nf * nf) + 6.0 / nf.powi(3));
        sum += term;
        if term.abs() < 1e-18 {
            break;
        }
    }
    Quantity::new(15.0 / std::f64::consts::PI.powi(4) * sum)
}

/// Fraction of the black-body exitance in the visible band (380–780 nm), from the closed series.
///
/// Terms: PH-13-011
pub fn visible_fraction(t: Temperature) -> Dimensionless {
    let hi = fraction_below(t, Length::new(VISIBLE_MAX));
    let lo = fraction_below(t, Length::new(VISIBLE_MIN));
    Quantity::new(hi.value() - lo.value())
}

/// Wavelength of the peak of the spectral exitance, `b / T` (Wien), with `b = c₂ / 4.965 114 231 744 276`.
///
/// Terms: PH-13-011
pub fn wien_peak(t: Temperature) -> Length {
    let b = second_radiation_constant() / 4.965_114_231_744_276;
    Length::new(b / t.value())
}

/// CIE 1931 `(x, y)` chromaticity of a black body at temperature `t`.
///
/// # Errors
/// Returns an error if the spectrum cannot be built on the 360–830 nm grid.
///
/// Terms: PH-13-011
pub fn blackbody_chromaticity(t: Temperature) -> Result<(f64, f64), VolcanicError> {
    let points: Vec<(Length, f64)> = (360..=830)
        .map(|nm| {
            let lam = Length::new(nm as f64 * 1e-9);
            (lam, planck_radiance(lam, t).value())
        })
        .collect();
    let spectrum = Spectrum::new(&points).map_err(|e| VolcanicError(format!("spectrum: {e:?}")))?;
    let [x, y, z] = spectrum_to_xyz_normalized(&spectrum);
    let sum = x + y + z;
    if sum <= 0.0 {
        return Err(VolcanicError("the spectrum has no visible energy".into()));
    }
    Ok((x / sum, y / sum))
}

/// Linear sRGB (D65) from CIE 1931 XYZ, IEC 61966-2-1 matrix. No clipping.
///
/// Terms: PH-13-011
pub fn linear_srgb_from_xyz(xyz: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = xyz;
    [
        3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z,
        -0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z,
        0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z,
    ]
}

/// sRGB transfer function (IEC 61966-2-1), applied to a linear value clipped to `[0, 1]`.
///
/// Terms: PH-13-011
pub fn srgb_encode(linear: f64) -> f64 {
    let v = linear.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Exitance of a crack-and-crust surface (W m⁻²): the open fraction shows the hot interior,
/// the rest is the crust at `T_crust` with emissivity `ε`.
///
/// `M = σ [f T_i⁴ + (1 − f) ε T_c⁴]`. The open fraction `f` is an input; its geometry is not modelled.
///
/// # Errors
/// Returns an error if `f` is outside `[0, 1]` or `ε` is outside `[0, 1]`.
///
/// Terms: PH-13-011
pub fn crack_exitance(
    open_fraction: Dimensionless,
    interior: Temperature,
    crust: Temperature,
    crust_emissivity: f64,
) -> Result<Irradiance, VolcanicError> {
    let f = open_fraction.value();
    if !(0.0..=1.0).contains(&f) {
        return Err(VolcanicError(format!(
            "open fraction {f} is outside [0, 1]"
        )));
    }
    if !(0.0..=1.0).contains(&crust_emissivity) {
        return Err(VolcanicError(format!(
            "emissivity {crust_emissivity} is outside [0, 1]"
        )));
    }
    let s = stefan_boltzmann();
    let m =
        s * (f * interior.value().powi(4) + (1.0 - f) * crust_emissivity * crust.value().powi(4));
    Ok(Quantity::new(m))
}

/// Closed-form temperature of a radiatively cooling layer with no other heat exchange:
/// `1/T³ = 1/T₀³ + 3 ε σ t / C`, where `C = ρ c_p h` is the areal heat capacity.
///
/// The surroundings are taken as 0 K. The function is exact for this ODE.
///
/// # Errors
/// Returns an error if `ε` is outside `(0, 1]`, `C` is not positive, or `T₀` is not positive.
///
/// Terms: PH-13-011
pub fn radiative_cooling_closed(
    t0: Temperature,
    emissivity: f64,
    heat_capacity: ArealHeatCapacity,
    time: Time,
) -> Result<Temperature, VolcanicError> {
    let (t0, c, t) = (t0.value(), heat_capacity.value(), time.value());
    check_cooling(t0, emissivity, c)?;
    let inv3 = t0.powi(-3) + 3.0 * emissivity * stefan_boltzmann() * t / c;
    Ok(Quantity::new(inv3.powf(-1.0 / 3.0)))
}

/// Result of a numerical radiative cooling run.
///
/// Terms: PH-13-011
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoolingRun {
    /// Temperature at the end of the run.
    pub temperature: Temperature,
    /// Energy radiated per unit area over the run (J m⁻²), by Simpson's rule on the exitance.
    pub radiated_per_area: AreaEnergy,
}

/// Numerical radiative cooling by classical RK4 with `steps` equal steps, plus the radiated energy.
///
/// # Errors
/// Returns an error if the inputs are out of range or `steps` is zero.
///
/// Terms: PH-13-011
pub fn radiative_cooling_rk4(
    t0: Temperature,
    emissivity: f64,
    heat_capacity: ArealHeatCapacity,
    time: Time,
    steps: usize,
) -> Result<CoolingRun, VolcanicError> {
    let (t_start, c, t_end) = (t0.value(), heat_capacity.value(), time.value());
    check_cooling(t_start, emissivity, c)?;
    if steps == 0 || t_end.is_nan() || t_end < 0.0 {
        return Err(VolcanicError(
            "need steps > 0 and a non-negative duration".into(),
        ));
    }
    let sigma_eps = emissivity * stefan_boltzmann();
    let rate = |t: f64| -sigma_eps * t.powi(4) / c;
    let dt = t_end / steps as f64;
    let mut t = t_start;
    let mut radiated = 0.0;
    for _ in 0..steps {
        let k1 = rate(t);
        let k2 = rate(t + 0.5 * dt * k1);
        let k3 = rate(t + 0.5 * dt * k2);
        let k4 = rate(t + dt * k3);
        let t_next = t + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        // Simpson on the exitance over this step, using the midpoint from the RK4 stages.
        let t_mid = 0.5 * (t + t_next);
        let m0 = sigma_eps * t.powi(4);
        let mm = sigma_eps * t_mid.powi(4);
        let m1 = sigma_eps * t_next.powi(4);
        radiated += dt / 6.0 * (m0 + 4.0 * mm + m1);
        t = t_next;
    }
    Ok(CoolingRun {
        temperature: Quantity::new(t),
        radiated_per_area: Quantity::new(radiated),
    })
}

fn check_cooling(t0: f64, emissivity: f64, c: f64) -> Result<(), VolcanicError> {
    if !(t0.is_finite() && t0 > 0.0) {
        return Err(VolcanicError(format!(
            "initial temperature must be positive, got {t0}"
        )));
    }
    if !(emissivity > 0.0 && emissivity <= 1.0) {
        return Err(VolcanicError(format!(
            "emissivity {emissivity} is outside (0, 1]"
        )));
    }
    if !(c.is_finite() && c > 0.0) {
        return Err(VolcanicError(format!(
            "areal heat capacity must be positive, got {c}"
        )));
    }
    Ok(())
}
