//! Spectral skin reflectance and camera patch rendering.
//!
//! Approximate absorption spectra, in m^-1 for unit reference amounts:
//! - Melanin: power law `(lambda / 500 nm)^-3.5` (Jacques 2013 review of
//!   melanin optics; coefficients are approximate and unverified in the
//!   original text: 未照合).
//! - Oxy- and deoxy-haemoglobin: Gaussian bands around the Soret (415-430 nm),
//!   Q bands (542/577 nm for oxy, 555 nm for deoxy), following the peak
//!   positions quoted by Prahl, "Optical Absorption of Hemoglobin", Oregon
//!   Medical Laser Center (edition/data page not opened: 未照合). Peak values
//!   are rounded approximations for appearance, not clinical data.
//! - Biliverdin (red band around 650 nm) and bilirubin (blue band around
//!   450 nm): bile-pigment approximations (card PH-15-034 lists the peaks;
//!   original spectra not opened: 未照合).
//!
//! The diffuse reflectance uses a Beer-Lambert attenuation over fixed
//! epidermal and dermal path lengths, which is the appearance-level T1
//! approximation of the cards, not a radiative-transfer Monte Carlo.
//!
//! Terms: PH-15-034, PH-15-038, PH-15-039

use echo_lab::{LabError, LabImage};

/// Reference white luminance for the camera patches (perfect diffuse white
/// on the 1 nm CIE 1931 sum has Y ~= 106.9).
///
/// Terms: PH-15-034, PH-15-038, PH-15-039
pub const SKIN_WHITE_Y: f64 = 105.0;

/// Effective path length through the pigmented epidermis, in metres.
///
/// Terms: PH-15-034, PH-15-038, PH-15-039
pub const EPIDERMIS_PATH_M: f64 = 1.2e-4;

/// Effective path length through the vascular dermis, in metres.
///
/// Terms: PH-15-034, PH-15-038, PH-15-039
pub const DERMIS_PATH_M: f64 = 1.0e-3;

/// Optical state of a skin patch.
///
/// Units: `melanin` is relative to the baseline epidermal amount (1.0);
/// `oxy_hemoglobin` and `deoxy_hemoglobin` are blood volume fractions
/// (dimensionless); `biliverdin` and `bilirubin` are relative pigment amounts;
/// `scatter` multiplies the diffuse scattering baseline (0..1.5, 1.0 is
/// resting skin).
///
/// Terms: PH-15-034, PH-15-038, PH-15-039
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkinState {
    /// Relative melanin amount (baseline 1.0).
    pub melanin: f64,
    /// Oxy-haemoglobin blood volume fraction (dimensionless).
    pub oxy_hemoglobin: f64,
    /// Deoxy-haemoglobin blood volume fraction (dimensionless).
    pub deoxy_hemoglobin: f64,
    /// Relative biliverdin amount.
    pub biliverdin: f64,
    /// Relative bilirubin amount.
    pub bilirubin: f64,
    /// Multiplier on baseline diffuse scattering (shading / texture).
    pub scatter: f64,
}

impl SkinState {
    /// Resting pale-tan skin: melanin 1, blood fraction 0.03 (70 % oxy),
    /// no bile pigments, neutral scattering.
    ///
    /// Terms: PH-15-039
    pub fn resting() -> Self {
        Self {
            melanin: 1.0,
            oxy_hemoglobin: 0.021,
            deoxy_hemoglobin: 0.009,
            biliverdin: 0.0,
            bilirubin: 0.0,
            scatter: 1.0,
        }
    }

    /// Diffuse spectral reflectance (dimensionless) at `wavelength_nm`.
    ///
    /// Terms: PH-15-034, PH-15-038, PH-15-039
    pub fn reflectance(&self, wavelength_nm: f64) -> f64 {
        let mu_mel = melanin_mu(wavelength_nm) * self.melanin;
        let mu_blood = oxy_mu(wavelength_nm) * self.oxy_hemoglobin
            + deoxy_mu(wavelength_nm) * self.deoxy_hemoglobin
            + biliverdin_mu(wavelength_nm) * self.biliverdin
            + bilirubin_mu(wavelength_nm) * self.bilirubin;
        let optical_depth = 2.0 * (mu_mel * EPIDERMIS_PATH_M + mu_blood * DERMIS_PATH_M);
        let base = 0.82 * self.scatter.max(0.05);
        (base * (-optical_depth).exp()).clamp(0.005, 0.98)
    }

    /// CIE XYZ tristimulus values of the diffuse reflectance.
    ///
    /// Terms: PH-15-034, PH-15-038, PH-15-039
    pub fn xyz(&self) -> [f64; 3] {
        echo_lab::color::xyz_of(|nm| self.reflectance(nm))
    }

    /// Linear sRGB of the reflectance under the lab's white reference.
    ///
    /// Terms: PH-15-034, PH-15-038, PH-15-039
    pub fn linear_srgb(&self) -> [f64; 3] {
        echo_lab::color::xyz_to_linear_srgb(self.xyz().map(|v| v / SKIN_WHITE_Y))
    }
}

/// Approximate melanin absorption coefficient per unit melanin amount (m^-1).
///
/// Terms: PH-15-034, PH-15-038
pub fn melanin_mu(wavelength_nm: f64) -> f64 {
    900.0 * (wavelength_nm / 500.0).powf(-3.5)
}

/// Approximate oxy-haemoglobin absorption coefficient at full blood volume
/// fraction (m^-1).
///
/// Terms: PH-15-034, PH-15-039
pub fn oxy_mu(wavelength_nm: f64) -> f64 {
    let band = |center: f64, width: f64| (-((wavelength_nm - center) / width).powi(2)).exp();
    12_000.0 * band(415.0, 35.0) + 8_000.0 * band(542.0, 18.0) + 7_500.0 * band(577.0, 16.0) + 140.0
}

/// Approximate deoxy-haemoglobin absorption coefficient at full blood volume
/// fraction (m^-1).
///
/// Terms: PH-15-034
pub fn deoxy_mu(wavelength_nm: f64) -> f64 {
    let band = |center: f64, width: f64| (-((wavelength_nm - center) / width).powi(2)).exp();
    let (last_nm, last) = DEOXY_RED[DEOXY_RED.len() - 1];
    if wavelength_nm >= last_nm {
        return last;
    }
    for w in DEOXY_RED.windows(2) {
        let ((a, va), (b, vb)) = (w[0], w[1]);
        if (a..b).contains(&wavelength_nm) {
            return va * (vb / va).powf((wavelength_nm - a) / (b - a));
        }
    }
    12_000.0 * band(430.0, 40.0) + 7_000.0 * band(555.0, 20.0) + 140.0
}

/// Red flank of deoxy-haemoglobin, `(nm, m^-1)`: the shape of the table of Prahl (Oregon Medical
/// Laser Center, values recalled, 未照合), scaled to the Q band of [`deoxy_mu`]. Its absorption
/// between 600 and 700 nm is several times that of oxy-haemoglobin, which is why venous blood
/// and fresh bruises look bluish.
const DEOXY_RED: [(f64, f64); 9] = [
    (560.0, 7_000.0),
    (570.0, 6_035.0),
    (580.0, 4_957.0),
    (590.0, 3_793.0),
    (600.0, 1_965.0),
    (620.0, 872.0),
    (640.0, 582.0),
    (660.0, 432.0),
    (700.0, 240.0),
];

/// Approximate biliverdin absorption coefficient per unit relative amount
/// (m^-1).
///
/// Terms: PH-15-034
pub fn biliverdin_mu(wavelength_nm: f64) -> f64 {
    let band = (-((wavelength_nm - 650.0) / 35.0).powi(2)).exp();
    2_500.0 * band + 45.0
}

/// Approximate bilirubin absorption coefficient per unit relative amount
/// (m^-1).
///
/// Terms: PH-15-034
pub fn bilirubin_mu(wavelength_nm: f64) -> f64 {
    let band = (-((wavelength_nm - 450.0) / 35.0).powi(2)).exp();
    3_500.0 * band + 20.0
}

/// Deterministic low-amplitude mottling of the melanin and blood fields so
/// that a patch is never a flat single-colour tile.
///
/// Terms: PH-15-033, PH-15-034, PH-15-035, PH-15-036, PH-15-038, PH-15-039,
/// PH-15-040, PH-15-041, PH-15-042, PH-15-051
pub fn mottled(base: SkinState, x: usize, y: usize) -> SkinState {
    let (u, v) = (x as f64, y as f64);
    let ripple = (u * 0.53).sin() * 0.5 + (v * 0.41 + 0.7).cos() * 0.5;
    let pores = ((u * 1.7 + v * 0.3).sin() * (v * 1.3 - u * 0.2).cos()).abs();
    SkinState {
        melanin: base.melanin * (1.0 + 0.035 * ripple + 0.015 * pores),
        oxy_hemoglobin: base.oxy_hemoglobin * (1.0 + 0.04 * ripple),
        deoxy_hemoglobin: base.deoxy_hemoglobin * (1.0 - 0.03 * ripple),
        biliverdin: base.biliverdin,
        bilirubin: base.bilirubin,
        scatter: base.scatter * (1.0 + 0.02 * pores),
    }
}

/// Renders a camera patch (spectra -> CIE 1931 XYZ -> linear sRGB) from a
/// per-pixel optical state.
///
/// Terms: PH-15-033, PH-15-034, PH-15-035, PH-15-036, PH-15-038, PH-15-039,
/// PH-15-040, PH-15-041, PH-15-042, PH-15-051
pub fn render_patch(
    name: impl Into<String>,
    caption: impl Into<String>,
    width: usize,
    height: usize,
    state_at: impl Fn(usize, usize) -> SkinState,
) -> Result<LabImage, LabError> {
    let mut xyz = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            xyz.push(state_at(x, y).xyz());
        }
    }
    LabImage::from_xyz(name, caption, width, height, &xyz, SKIN_WHITE_Y)
}
