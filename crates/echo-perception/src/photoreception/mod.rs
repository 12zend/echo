//! Photoreception: rod and cone responses, photopic/scotopic/mesopic vision,
//! dark and light adaptation, chromatic adaptation, metamerism and the Purkinje
//! shift.
//!
//! Spectral sensitivity curves for rods and cones are smooth Gaussian T0
//! surrogates of the CIE 1951 V'(λ) table and the CIE 2006 cone fundamentals
//! until those tables are entered from their sources; photopic luminosity uses
//! the CIE 1931 2° ȳ table (which by definition is V(λ)).
//!
//! Terms: PH-16-011, PH-16-012, PH-16-013, PH-16-014, PH-16-015, PH-16-016,
//! PH-16-017, PH-16-018, PH-16-019, PH-16-071, PH-16-072

use core::fmt;

use echo_core::spectral::cie1931_2deg;
use echo_core::units::Length;

/// Error of a photoreception model call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhotoreceptorError(pub String);

impl fmt::Display for PhotoreceptorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PhotoreceptorError {}

fn err(message: impl Into<String>) -> PhotoreceptorError {
    PhotoreceptorError(message.into())
}

fn positive(value: f64, name: &str) -> Result<f64, PhotoreceptorError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(err(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}

fn non_negative(value: f64, name: &str) -> Result<f64, PhotoreceptorError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(err(format!(
            "{name} must be finite and non-negative, got {value}"
        )))
    }
}

/// Maximum luminous efficacy for photopic vision, 683 lm W^-1 (SI definition).
///
/// Terms: PH-16-014
pub const K_M_PHOTOPIC: f64 = 683.0;

/// Maximum luminous efficacy for scotopic vision, 1700 lm W^-1 (CIE 1951).
///
/// Terms: PH-16-016
pub const K_M_SCOTOPIC: f64 = 1700.0;

/// Peak wavelength of the rod photopigment, 498 nm (PH-16-011 card, unverified).
///
/// Terms: PH-16-011
pub const ROD_PEAK_NM: f64 = 498.0;

/// Gaussian width of the rod photopigment band, 35 nm (T0 placeholder).
///
/// Terms: PH-16-011
pub const ROD_BAND_SIGMA_NM: f64 = 35.0;

/// Peak wavelength of CIE 1951 scotopic luminosity, 507 nm.
///
/// Terms: PH-16-016, PH-16-072
pub const SCOTOPIC_PEAK_NM: f64 = 507.0;

/// Gaussian width of the scotopic luminosity band, 45 nm (T0 placeholder).
///
/// Terms: PH-16-016, PH-16-072
pub const SCOTOPIC_BAND_SIGMA_NM: f64 = 45.0;

/// Peak wavelength of the S cone, 440 nm (Bowmaker & Dartnall 1980 range, unverified).
///
/// Terms: PH-16-012
pub const CONE_S_PEAK_NM: f64 = 440.0;

/// Peak wavelength of the M cone, 535 nm (Bowmaker & Dartnall 1980 range, unverified).
///
/// Terms: PH-16-012
pub const CONE_M_PEAK_NM: f64 = 535.0;

/// Peak wavelength of the L cone, 565 nm (Bowmaker & Dartnall 1980 range, unverified).
///
/// Terms: PH-16-012
pub const CONE_L_PEAK_NM: f64 = 565.0;

const CONE_S_SIGMA_NM: f64 = 25.0;
const CONE_M_SIGMA_NM: f64 = 35.0;
const CONE_L_SIGMA_NM: f64 = 45.0;

/// The three cone classes.
///
/// Terms: PH-16-012
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cone {
    /// Long-wavelength sensitive cone.
    L,
    /// Medium-wavelength sensitive cone.
    M,
    /// Short-wavelength sensitive cone.
    S,
}

impl Cone {
    /// Peak wavelength of the cone class.
    ///
    /// Terms: PH-16-012
    pub fn peak_nm(self) -> f64 {
        match self {
            Cone::L => CONE_L_PEAK_NM,
            Cone::M => CONE_M_PEAK_NM,
            Cone::S => CONE_S_PEAK_NM,
        }
    }

    /// Gaussian width of the T0 cone sensitivity (nm).
    ///
    /// Terms: PH-16-012
    pub fn sigma_nm(self) -> f64 {
        match self {
            Cone::L => CONE_L_SIGMA_NM,
            Cone::M => CONE_M_SIGMA_NM,
            Cone::S => CONE_S_SIGMA_NM,
        }
    }
}

/// Normalized Gaussian spectral band `exp(-0.5 ((lambda - peak)/sigma)^2)`.
///
/// Terms: PH-16-011, PH-16-012
pub fn gaussian_band(
    lambda: Length,
    peak: Length,
    sigma: Length,
) -> Result<f64, PhotoreceptorError> {
    let l = positive(lambda.value(), "wavelength")?;
    let p = positive(peak.value(), "peak wavelength")?;
    let s = positive(sigma.value(), "band width")?;
    let x = (l - p) / s;
    Ok((-0.5 * x * x).exp())
}

/// Naka-Rushton saturating response `R = I^n / (I^n + I_half^n)`.
///
/// `I` is the input rate (s^-1 for rods or a relative intensity for cones),
/// `I_half` the half-saturation input and `n` the slope exponent. `R(0) = 0`,
/// `R(I_half) = 1/2`, `R(inf) = 1`.
///
/// Terms: PH-16-011, PH-16-012, PH-16-018
pub fn naka_rushton(input: f64, half: f64, n: f64) -> Result<f64, PhotoreceptorError> {
    let i = non_negative(input, "input")?;
    let h = positive(half, "half saturation")?;
    let slope = positive(n, "slope")?;
    if i == 0.0 {
        return Ok(0.0);
    }
    let r = (i / h).powf(slope);
    Ok(r / (1.0 + r))
}

/// Rod photopigment spectral absorption with the default 498 nm peak.
///
/// Terms: PH-16-011
pub fn rod_pigment_absorption(lambda: Length) -> Result<f64, PhotoreceptorError> {
    gaussian_band(
        lambda,
        Length::new(ROD_PEAK_NM * 1e-9),
        Length::new(ROD_BAND_SIGMA_NM * 1e-9),
    )
}

/// Rod photopigment absorption with an explicit peak wavelength.
///
/// Terms: PH-16-011
pub fn rod_pigment_absorption_at(lambda: Length, peak: Length) -> Result<f64, PhotoreceptorError> {
    gaussian_band(lambda, peak, Length::new(ROD_BAND_SIGMA_NM * 1e-9))
}

/// Cone spectral sensitivity (normalized peak 1).
///
/// Terms: PH-16-012
pub fn cone_sensitivity(cone: Cone, lambda: Length) -> Result<f64, PhotoreceptorError> {
    gaussian_band(
        lambda,
        Length::new(cone.peak_nm() * 1e-9),
        Length::new(cone.sigma_nm() * 1e-9),
    )
}

/// Photopic luminosity function V(λ), from the CIE 1931 2° ȳ table.
///
/// Terms: PH-16-014
pub fn photopic_luminosity(lambda: Length) -> Result<f64, PhotoreceptorError> {
    let l = positive(lambda.value(), "wavelength")?;
    let nm = l * 1e9;
    if !(360.0..=830.0).contains(&nm) {
        return Ok(0.0);
    }
    Ok(cie1931_2deg().eval(lambda)[1])
}

/// Scotopic luminosity function V'(λ): Gaussian T0 surrogate peaking at `peak`.
///
/// Terms: PH-16-016, PH-16-072
pub fn scotopic_luminosity(lambda: Length, peak: Length) -> Result<f64, PhotoreceptorError> {
    gaussian_band(lambda, peak, Length::new(SCOTOPIC_BAND_SIGMA_NM * 1e-9))
}

/// Spectral response of a cone to a spectral density given in nm^-1.
///
/// Integrates over 390..=780 nm at 1 nm steps; linear in the spectrum (T0).
///
/// Terms: PH-16-012
pub fn cone_response(cone: Cone, spectral: impl Fn(f64) -> f64) -> Result<f64, PhotoreceptorError> {
    let mut acc = 0.0;
    for nm in 390..=780 {
        let s = cone_sensitivity(cone, Length::new(f64::from(nm) * 1e-9))?;
        acc += s * spectral(f64::from(nm));
    }
    Ok(acc)
}

/// Three cone responses (L, M, S) to a spectral density given in nm^-1.
///
/// Terms: PH-16-012, PH-16-013
pub fn cones_response(spectral: impl Fn(f64) -> f64) -> Result<Lms, PhotoreceptorError> {
    Ok(Lms {
        l: cone_response(Cone::L, &spectral)?,
        m: cone_response(Cone::M, &spectral)?,
        s: cone_response(Cone::S, &spectral)?,
    })
}

/// Photopic luminance L_p = K_m ∫ V(λ) L(λ) dλ in cd m^-2.
///
/// `spectral` is the spectral radiance in W sr^-1 m^-2 nm^-1 as a function of
/// wavelength in nm.
///
/// Terms: PH-16-014
pub fn photopic_luminance(spectral: impl Fn(f64) -> f64) -> Result<f64, PhotoreceptorError> {
    let mut acc = 0.0;
    for nm in 360..=830 {
        let v = photopic_luminosity(Length::new(f64::from(nm) * 1e-9))?;
        acc += v * spectral(f64::from(nm));
    }
    Ok(K_M_PHOTOPIC * acc)
}

/// Scotopic luminance L_s = K'_m ∫ V'(λ) L(λ) dλ in cd m^-2.
///
/// Terms: PH-16-016
pub fn scotopic_luminance(
    spectral: impl Fn(f64) -> f64,
    peak: Length,
) -> Result<f64, PhotoreceptorError> {
    let mut acc = 0.0;
    for nm in 390..=780 {
        let v = scotopic_luminosity(Length::new(f64::from(nm) * 1e-9), peak)?;
        acc += v * spectral(f64::from(nm));
    }
    Ok(K_M_SCOTOPIC * acc)
}

/// CIE 1931 XYZ of a spectral density given in nm^-1 (1 nm Riemann sum).
///
/// Terms: PH-16-013, PH-16-071
pub fn xyz_from_spectrum(spectral: impl Fn(f64) -> f64) -> Result<[f64; 3], PhotoreceptorError> {
    let mut xyz = [0.0; 3];
    for (nm, cmf) in cie1931_2deg().rows() {
        let s = spectral(nm);
        for (acc, c) in xyz.iter_mut().zip(cmf) {
            *acc += s * c;
        }
    }
    Ok(xyz)
}

/// Cone responses (L, M, S).
///
/// Terms: PH-16-012
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Lms {
    /// L-cone response.
    pub l: f64,
    /// M-cone response.
    pub m: f64,
    /// S-cone response.
    pub s: f64,
}

/// Opponent-colour coordinates derived from cone responses.
///
/// Terms: PH-16-013
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Opponent {
    /// Brightness `L + M`.
    pub luminance: f64,
    /// Red-green signal `L - M` (positive is reddish).
    pub red_green: f64,
    /// Blue-yellow signal `S - (L + M)/2` (positive is bluish).
    pub blue_yellow: f64,
    /// MacLeod-Boynton l chromaticity `L/(L+M)`.
    pub l_chroma: f64,
    /// MacLeod-Boynton s chromaticity `S/(L+M)`.
    pub s_chroma: f64,
}

/// Opponent-colour transform of a cone response triplet.
///
/// Errors when `L + M` is zero.
///
/// Terms: PH-16-013
pub fn opponent(lms: Lms) -> Result<Opponent, PhotoreceptorError> {
    let sum = lms.l + lms.m;
    if !(sum.is_finite() && sum > 0.0) {
        return Err(err("L + M must be positive for colour opponency"));
    }
    Ok(Opponent {
        luminance: sum,
        red_green: lms.l - lms.m,
        blue_yellow: lms.s - 0.5 * sum,
        l_chroma: lms.l / sum,
        s_chroma: lms.s / sum,
    })
}

/// Partial von Kries adaptation: `c' = (1 - D) c + D c / w`.
///
/// `w` is the white response triplet, `D` the degree of adaptation in 0..=1.
///
/// Terms: PH-16-019
pub fn von_kries(
    response: [f64; 3],
    white: [f64; 3],
    degree: f64,
) -> Result<[f64; 3], PhotoreceptorError> {
    if !(0.0..=1.0).contains(&degree) || !degree.is_finite() {
        return Err(err(format!("adaptation degree {degree} outside 0..=1")));
    }
    for i in 0..3 {
        positive(white[i], "white response")?;
        non_negative(response[i], "cone response")?;
    }
    let mut out = [0.0; 3];
    for i in 0..3 {
        out[i] = (1.0 - degree) * response[i] + degree * response[i] / white[i];
    }
    Ok(out)
}

/// Equilibrium bleached fraction `f_inf = k_r / (k_r + k_b I)`.
///
/// Terms: PH-16-017, PH-16-018
pub fn bleach_equilibrium(
    intensity: f64,
    recovery_rate: f64,
    bleach_rate: f64,
) -> Result<f64, PhotoreceptorError> {
    let i = non_negative(intensity, "light intensity")?;
    let kr = positive(recovery_rate, "recovery rate")?;
    let kb = positive(bleach_rate, "bleach rate")?;
    Ok(kr / (kr + kb * i))
}

/// Bleached fraction `f(t)` from the first-order balance
/// `df/dt = k_r (1 - f) - k_b I f`.
///
/// Terms: PH-16-017
pub fn bleach_evolve(
    f0: f64,
    intensity: f64,
    recovery_rate: f64,
    bleach_rate: f64,
    time_s: f64,
) -> Result<f64, PhotoreceptorError> {
    if !(0.0..=1.0).contains(&f0) || !f0.is_finite() {
        return Err(err(format!("initial bleached fraction {f0} outside 0..=1")));
    }
    let i = non_negative(intensity, "light intensity")?;
    let kr = positive(recovery_rate, "recovery rate")?;
    let kb = positive(bleach_rate, "bleach rate")?;
    let t = non_negative(time_s, "time")?;
    let f_inf = kr / (kr + kb * i);
    Ok(f_inf + (f0 - f_inf) * (-(kr + kb * i) * t).exp())
}

/// Sensitivity `S = 1 - f` for a bleached fraction `f`.
///
/// Terms: PH-16-017
pub fn sensitivity_from_bleach(bleached: f64) -> Result<f64, PhotoreceptorError> {
    if !(0.0..=1.0).contains(&bleached) || !bleached.is_finite() {
        return Err(err(format!("bleached fraction {bleached} outside 0..=1")));
    }
    Ok(1.0 - bleached)
}

/// Light-adapted Naka-Rushton response with the half-saturation moved by the
/// equilibrium bleached fraction of the background: `sigma = I_half / (1 - f_inf)`.
///
/// Terms: PH-16-018
pub fn adapted_response(
    input: f64,
    background: f64,
    half_dark: f64,
    recovery_rate: f64,
    bleach_rate: f64,
    n: f64,
) -> Result<f64, PhotoreceptorError> {
    let h = positive(half_dark, "dark half saturation")?;
    let f = bleach_equilibrium(background, recovery_rate, bleach_rate)?;
    let sigma = h / (1.0 - f).max(1e-9);
    naka_rushton(input, sigma, n)
}

/// Log-linear mesopic mixing coefficient `m(L)` in 0..=1 from `low` to `high`.
///
/// T0 surrogate for the CIE 191 S/P-based function (shape unverified).
///
/// Terms: PH-16-015
pub fn mesopic_mix(luminance: f64, low: f64, high: f64) -> Result<f64, PhotoreceptorError> {
    let l = non_negative(luminance, "luminance")?;
    let lo = positive(low, "mesopic lower luminance")?;
    let hi = positive(high, "mesopic upper luminance")?;
    if hi <= lo {
        return Err(err("mesopic upper luminance must exceed the lower one"));
    }
    if l <= lo {
        return Ok(0.0);
    }
    if l >= hi {
        return Ok(1.0);
    }
    Ok((l / lo).ln() / (hi / lo).ln())
}

/// Mesopic luminance `L_mes = m L_p + (1 - m) L_s`.
///
/// Terms: PH-16-015
pub fn mesopic_luminance(
    photopic: f64,
    scotopic: f64,
    mix: f64,
) -> Result<f64, PhotoreceptorError> {
    for (value, name) in [
        (photopic, "photopic luminance"),
        (scotopic, "scotopic luminance"),
    ] {
        non_negative(value, name)?;
    }
    if !(0.0..=1.0).contains(&mix) || !mix.is_finite() {
        return Err(err(format!("mesopic mix {mix} outside 0..=1")));
    }
    Ok(mix * photopic + (1.0 - mix) * scotopic)
}

/// Blackbody spectral radiance `B_lambda(T)` in W sr^-1 m^-3 (SI wavelength).
///
/// Terms: PH-16-071
pub fn blackbody_radiance(temperature_k: f64, lambda: Length) -> Result<f64, PhotoreceptorError> {
    let t = positive(temperature_k, "temperature")?;
    let l = positive(lambda.value(), "wavelength")?;
    const H: f64 = 6.626_070_15e-34;
    const C: f64 = 299_792_458.0;
    const K_B: f64 = 1.380_649e-23;
    let x = H * C / (l * K_B * t);
    if x > 700.0 {
        return Ok(0.0);
    }
    Ok(2.0 * H * C * C / (l.powi(5) * (x.exp() - 1.0)))
}

/// Electric energy of one photon at `lambda`, in joules.
///
/// Terms: PH-16-011
pub fn photon_energy(lambda: Length) -> Result<f64, PhotoreceptorError> {
    let l = positive(lambda.value(), "wavelength")?;
    Ok(6.626_070_15e-34 * 299_792_458.0 / l)
}

/// Colour temperature chromaticity of a blackbody in CIE XYZ, normalized to Y = 1.
///
/// Terms: PH-16-071
pub fn blackbody_xyz(temperature_k: f64) -> Result<[f64; 3], PhotoreceptorError> {
    let xyz = xyz_from_spectrum(|nm| {
        blackbody_radiance(temperature_k, Length::new(nm * 1e-9)).unwrap_or(0.0)
    })?;
    let y = xyz[1];
    if y <= 0.0 {
        return Err(err("blackbody has no luminance"));
    }
    Ok([xyz[0] / y, 1.0, xyz[2] / y])
}
