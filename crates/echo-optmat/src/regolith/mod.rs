//! Hapke bidirectional reflectance of a particulate regolith (lunar terrain), and the
//! disk-integrated phase function built from it.
//!
//! 担当分野: §18 天体（月の表面の光学）、表面 BSDF の土台（`docs/02_light_transport_and_observer.md` §3.1）。
//!
//! # Conventions
//! - Angles are in radians, `i` = incidence, `e` = emission, `g` = phase angle.
//!   `mu0 = cos i`, `mu = cos e`. The BRDF `f_r` is in sr⁻¹ and is returned as `f64`
//!   (there is no sr⁻¹ unit type in `echo-core::units`).
//! - `f_r(i, e, g)` is defined so that the reflected radiance is `L = f_r E0 mu0`,
//!   where `E0` is the solar irradiance on a surface normal to the sun. Equivalently
//!   `f_r = (I/F) / (pi mu0)` (see [`brdf`]). The smooth single-scattering limit is the
//!   Lommel–Seeliger form `f_r = w P(g) / (4 pi (mu0 + mu))`.
//! - Disk-integrated reflectance: `Phi(g) = integral over the lit and visible
//!   hemisphere of f_r(i, e, g) mu0 mu dOmega`. For a Lambert sphere of albedo `A`
//!   (`f_r = A/pi`) this gives `Phi(0) = 2A/3`, the geometric albedo of a Lambert
//!   sphere. `Phi(0)` of a Hapke surface includes the opposition surge.
//!
//! # Model
//! Parameters follow Hapke (1981, JGR 86, 3039; 1984, Icarus 59, 41; 1986, Icarus 67,
//! 264), as used by Helfenstein & Veverka (1987, NASA NTRS 19870013999), Table 1:
//! `w` single-scattering albedo, `h` opposition width, `S(0)` first-surface
//! contribution at zero phase, `b`, `c` Legendre coefficients of the single-particle
//! phase function, `theta_bar` mean macroscopic slope.
//!
//! - single-particle phase function `P(g) = 1 + b cos g + c (1.5 cos^2 g - 0.5)`;
//! - opposition amplitude `B0 = S(0) / (w (1 + b + c))` (definition of Helfenstein &
//!   Veverka 1987); shadow-hiding term `B(g) = B0 / (1 + tan(g/2) / h)`;
//! - `H(x) = (1 + 2x) / (1 + 2 x gamma)`, `gamma = sqrt(1 - w)` (Hapke 1981 form);
//! - smooth surface: `f_r = w / (4 pi (mu0 + mu)) [ (1 + B) P - 1 + H(mu0) H(mu) ]`;
//! - rough surface (`theta_bar > 0`): the macroscopic-roughness correction of
//!   Hapke (1984) in the arrangement of the USGS ISIS `Hapke` photometric model
//!   (public domain, CC0-1.0, <https://github.com/DOI-USGS/ISIS3>). The formulas are
//!   written out again below from the named quantities, not copied from that code.
//!
//! # Which Moon parameters
//! - [`RoloHapkeTable`]: the default. echo's fit to the ROLO disk model (Kieffer &
//!   Stone 2005, Table 4, version 311g), per band in 350.0–872.6 nm. `h`, `B0` and
//!   `theta_bar = 20 deg` are shared, and `w`, `b`, `c` are fitted per band. The data and
//!   the script are in `data/optics/regolith/`.
//! - [`MoonParamsFile`]: the literature set of Helfenstein & Veverka (1987), Table 1
//!   (visual, disk-integrated; `B0 = 2.01`). It is kept for comparison.
//!
//! The `B0 > 1` values (the ROLO fit gives `B0 = 2.115`; H&V gives `2.01`) are results
//! of the fits, not bounds imposed here. Whether a physical bound applies to `B0` has not
//! been confirmed against the source text, so the values are not clamped.
//!
//! The phase angle range `g > 97 deg` is outside the ROLO fit (validity `1.55 < g < 97`
//! deg). Results there are extrapolations of the Hapke form, not of the ROLO model.
//!
//! Terms: PH-18-053, PH-08-008

use std::f64::consts::PI;
use std::path::PathBuf;

use echo_core::units::Length;
use serde::Deserialize;

/// Hapke parameters of one surface. Angles in radians, `theta_bar` is the mean slope.
///
/// Terms: PH-18-053
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HapkeParams {
    /// Single-scattering albedo `w` (dimensionless, `0 < w <= 1`).
    pub w: f64,
    /// Opposition width `h` (dimensionless, `> 0`).
    pub h: f64,
    /// First-surface contribution at zero phase `S(0)` (dimensionless, `>= 0`).
    pub s0: f64,
    /// Legendre coefficient `b` of the single-particle phase function.
    pub b: f64,
    /// Legendre coefficient `c` of the single-particle phase function.
    pub c: f64,
    /// Mean macroscopic slope `theta_bar` in radians (`0` gives a smooth surface).
    pub theta_bar: f64,
}

/// Errors from building or loading regolith parameters.
///
/// Terms: PH-18-053
#[derive(Debug)]
pub enum RegolithError {
    /// A parameter is outside its physical range.
    OutOfRange {
        /// Parameter name.
        name: &'static str,
        /// Offending value.
        value: f64,
        /// Allowed range.
        message: &'static str,
    },
    /// A data file could not be read.
    Io(std::io::Error),
    /// A data file could not be parsed.
    Parse(toml::de::Error),
    /// A wavelength outside the range covered by a fitted table was requested.
    WavelengthOutOfRange {
        /// Requested wavelength in nanometres.
        nm: f64,
        /// Lower end of the table in nanometres.
        min: f64,
        /// Upper end of the table in nanometres.
        max: f64,
    },
}

impl std::fmt::Display for RegolithError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfRange {
                name,
                value,
                message,
            } => {
                write!(f, "parameter `{name}` = {value} is out of range: {message}")
            }
            Self::Io(e) => write!(f, "cannot read regolith data: {e}"),
            Self::Parse(e) => write!(f, "cannot parse regolith data: {e}"),
            Self::WavelengthOutOfRange { nm, min, max } => {
                write!(
                    f,
                    "wavelength {nm} nm is outside the fitted range [{min}, {max}] nm"
                )
            }
        }
    }
}

impl std::error::Error for RegolithError {}

impl From<std::io::Error> for RegolithError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<toml::de::Error> for RegolithError {
    fn from(e: toml::de::Error) -> Self {
        Self::Parse(e)
    }
}

impl HapkeParams {
    /// Checks the physical ranges (`0 < w <= 1`, `h > 0`, `S(0) >= 0`, `theta_bar >= 0`).
    ///
    /// Terms: PH-18-053
    pub fn validated(self) -> Result<Self, RegolithError> {
        if self.w.is_nan() || self.w <= 0.0 || self.w > 1.0 {
            return Err(RegolithError::OutOfRange {
                name: "w",
                value: self.w,
                message: "0 < w <= 1",
            });
        }
        if self.h.is_nan() || self.h <= 0.0 {
            return Err(RegolithError::OutOfRange {
                name: "h",
                value: self.h,
                message: "h > 0",
            });
        }
        if self.s0.is_nan() || self.s0 < 0.0 {
            return Err(RegolithError::OutOfRange {
                name: "S(0)",
                value: self.s0,
                message: "S(0) >= 0",
            });
        }
        if self.theta_bar.is_nan() || self.theta_bar < 0.0 || self.theta_bar >= PI / 2.0 {
            return Err(RegolithError::OutOfRange {
                name: "theta_bar",
                value: self.theta_bar,
                message: "0 <= theta_bar < pi/2",
            });
        }
        Ok(self)
    }

    /// Opposition amplitude `B0 = S(0) / (w (1 + b + c))`.
    ///
    /// Terms: PH-18-053
    #[must_use]
    pub fn b0(&self) -> f64 {
        self.s0 / (self.w * (1.0 + self.b + self.c))
    }

    /// Returns a copy with the single-scattering albedo replaced. `B0` follows `w`
    /// because it is defined through `S(0) / w`.
    #[must_use]
    pub fn with_w(self, w: f64) -> Self {
        Self { w, ..self }
    }
}

/// Single-particle phase function `P(g) = 1 + b cos g + c (1.5 cos^2 g - 0.5)`.
///
/// Terms: PH-18-053
#[must_use]
pub fn particle_phase(b: f64, c: f64, g: f64) -> f64 {
    let cg = g.cos();
    1.0 + b * cg + c * (1.5 * cg * cg - 0.5)
}

/// Shadow-hiding opposition term `B(g) = B0 / (1 + tan(g/2) / h)`. It is zero at
/// `g = pi`, where `tan(g/2)` diverges.
///
/// Terms: PH-18-053
#[must_use]
pub fn opposition_term(b0: f64, h: f64, g: f64) -> f64 {
    let denom = 1.0 + g.cos();
    if denom <= 1.0e-15 {
        return 0.0;
    }
    let tan_half = g.sin() / denom;
    b0 / (1.0 + tan_half / h)
}

/// Hapke's `H(x) = (1 + 2x) / (1 + 2 x gamma)` with `gamma = sqrt(1 - w)`.
///
/// Terms: PH-18-053
#[must_use]
pub fn h_function(x: f64, gamma: f64) -> f64 {
    (1.0 + 2.0 * x) / (1.0 + 2.0 * x * gamma)
}

/// Bidirectional reflectance `f_r(i, e, g)` in sr⁻¹ for incidence `i`, emission `e` and
/// phase `g`, all in radians.
///
/// Normalization. Let `r` be the radiance factor `I/F`, with `E0 = pi F` the solar
/// irradiance on a normal surface. Then `f_r = L / (E0 mu0) = r / (pi mu0)`. The smooth
/// formula `r = (w/4) mu0/(mu0+mu) [...]` already contains `mu0` once, so the BRDF is
/// `f_r = w/(4 pi (mu0+mu)) [...]`. For `w -> 0`, `[...] -> P(g)`, which gives the
/// Lommel–Seeliger single-scattering law (tested in `tests/regolith.rs`).
///
/// Returns `0` when the sun is below the horizon (`cos i <= 0`) or the surface is not
/// seen (`cos e <= 0`).
///
/// Terms: PH-18-053, PH-08-008
#[must_use]
pub fn brdf(p: &HapkeParams, i: f64, e: f64, g: f64) -> f64 {
    let mu0 = i.cos();
    let mu = e.cos();
    if mu0 <= 0.0 || mu <= 0.0 {
        return 0.0;
    }
    let gamma = (1.0 - p.w).sqrt();
    let big_b = opposition_term(p.b0(), p.h, g);
    let pg = particle_phase(p.b, p.c, g);
    let bracket_smooth = (1.0 + big_b) * pg - 1.0;
    if p.theta_bar == 0.0 {
        // Smooth surface: f_r = w / (4 pi (mu0 + mu)) [ (1+B) P - 1 + H(mu0) H(mu) ].
        return p.w / (4.0 * PI * (mu0 + mu))
            * (bracket_smooth + h_function(mu0, gamma) * h_function(mu, gamma));
    }
    rough_brdf(p, i, e, g, gamma, bracket_smooth)
}

/// Rough-surface branch of [`brdf`] (Hapke 1984 macroscopic roughness, in the form
/// used by the ISIS `Hapke` model).
///
/// Named quantities:
/// - `Sr = sqrt(1 + pi tan^2 theta_bar)`, `cot t = 1 / tan theta_bar`;
/// - for an angle `x` with cosine `m`: `cot x = m / sin x`,
///   `E(x) = exp(-cot^2 t cot^2 x / pi)`, `E2(x) = exp(-2 cot t cot x / pi)`;
/// - `u0'` (incidence) and `u'` (emission) are the effective cosines. Their forms
///   switch at `i = e`, which is what keeps the result symmetric under `i <-> e`;
/// - `cos az = (cos g - mu mu0) / (sin e sin i)` is the azimuth cosine,
///   `faz = exp(-2 tan(az/2))` for `az < pi` and `0` otherwise, and `q` is the
///   ratio `u0 / u0'` (or `u / u'`) that appears in the shadowing factor.
///
/// Radiance factor `r = (w/4) u0'/(u0'+u') [ (1+B)P - 1 + H(u0') H(u') ]
///                    * u' mu0 / (u0p0 up0 Sr (1 - faz + faz q))`,
/// and `f_r = r / (pi mu0)`. At `theta_bar -> 0` the expression tends to the smooth
/// one (tested in `tests/regolith.rs`).
///
/// Terms: PH-18-053
fn rough_brdf(p: &HapkeParams, i: f64, e: f64, g: f64, gamma: f64, bracket_smooth: f64) -> f64 {
    let mu0 = i.cos();
    let mu = e.cos();
    let tan_t = p.theta_bar.tan();
    let cot_t = 1.0 / tan_t;
    let cot2_t = cot_t * cot_t;
    let sr = (1.0 + PI * tan_t * tan_t).sqrt();
    let osr = 1.0 / sr;

    let sin_i = i.sin().max(1.0e-10);
    let sin_e = e.sin().max(1.0e-10);
    let coti = mu0 / sin_i;
    let cot2i = coti * coti;
    let cote = mu / sin_e;
    let cot2e = cote * cote;
    let e_i = (-cot2_t * cot2i / PI).exp();
    let e2_i = (-2.0 * cot_t * coti / PI).exp();
    let e_e = (-cot2_t * cot2e / PI).exp();
    let e2_e = (-2.0 * cot_t * cote / PI).exp();

    let u0p0 = osr * (mu0 + sin_i * tan_t * e_i / (2.0 - e2_i));
    let up0 = osr * (mu + sin_e * tan_t * e_e / (2.0 - e2_e));

    let cosei = mu * mu0;
    let sinei = sin_e * sin_i;
    let (caz, az) = if sinei == 0.0 {
        (1.0, 0.0)
    } else {
        let caz = (g.cos() - cosei) / sinei;
        let az = if caz <= -1.0 {
            PI
        } else if caz > 1.0 {
            0.0
        } else {
            caz.acos()
        };
        (caz, az)
    };
    let az2 = az / 2.0;
    let faz = if az2 >= PI / 2.0 {
        0.0
    } else {
        (-2.0 * az2.tan()).exp()
    };
    let sin2a2 = az2.sin().powi(2);
    let api = az / PI;

    let q = if i <= e {
        u0p0.recip() * osr * mu0
    } else {
        mu * osr / up0
    };

    let (u0p, up) = if i <= e {
        let ecei = 2.0 - e2_e - api * e2_i;
        let s2ei = sin2a2 * e_i;
        (
            osr * (mu0 + sin_i * tan_t * (caz * e_e + s2ei) / ecei),
            osr * (mu + sin_e * tan_t * (e_e - s2ei) / ecei),
        )
    } else {
        let ecee = 2.0 - e2_i - api * e2_e;
        let s2ee = sin2a2 * e_e;
        (
            osr * (mu0 + sin_i * tan_t * (e_i - s2ee) / ecee),
            osr * (mu + sin_e * tan_t * (caz * e_i + s2ee) / ecee),
        )
    };

    // rr1 = w/4 * u0'/(u0'+u') * [ (1+B)P - 1 + H(u0') H(u') ]
    let rr1 = p.w / 4.0 * u0p / (u0p + up)
        * (bracket_smooth + h_function(u0p, gamma) * h_function(up, gamma));
    // rr2 = u' mu0 / (up0 u0p0 Sr (1 - faz + faz q)) ; radiance factor r = rr1 * rr2.
    let rr2 = up * mu0 / (up0 * u0p0 * sr * (1.0 - faz + faz * q));
    rr1 * rr2 / (PI * mu0)
}

/// Integral of `f(i, e, g) mu0 mu dOmega` over the lit and visible hemisphere of the
/// unit sphere, for a given phase angle `g`, by midpoint quadrature in `mu = cos e`
/// (`n_mu` cells on `(0, 1]`) and in azimuth (`n_phi` cells on `[0, 2 pi)`).
///
/// The integrand is taken as a closure of `(i, e, g)`, so the same quadrature checks
/// any reflectance law.
///
/// Terms: PH-18-053
pub fn disk_integral<F>(f: F, g: f64, n_mu: usize, n_phi: usize) -> f64
where
    F: Fn(f64, f64, f64) -> f64,
{
    let sg = g.sin();
    let cg = g.cos();
    let dmu = 1.0 / n_mu as f64;
    let dphi = 2.0 * PI / n_phi as f64;
    let mut sum = 0.0;
    for k in 0..n_mu {
        let mu = (k as f64 + 0.5) * dmu;
        let e = mu.acos();
        let s = (1.0 - mu * mu).sqrt();
        for j in 0..n_phi {
            let phi = (j as f64 + 0.5) * dphi;
            // Sun direction in the observer frame: (sin g, 0, cos g); surface normal
            // n = (s cos phi, s sin phi, mu) with the observer on +z.
            let mu0 = s * phi.cos() * sg + mu * cg;
            if mu0 <= 0.0 {
                continue;
            }
            let i = mu0.acos();
            sum += f(i, e, g) * mu0 * mu;
        }
    }
    sum * dmu * dphi
}

/// Disk-integrated reflectance `Phi(g)` of a regolith with the Hapke parameters `p`.
///
/// Terms: PH-18-053
pub fn phase_function(p: &HapkeParams, g: f64, n_mu: usize, n_phi: usize) -> f64 {
    disk_integral(|i, e, g| brdf(p, i, e, g), g, n_mu, n_phi)
}

/// Magnitude difference `-2.5 log10(Phi(g) / Phi(0))`.
///
/// Terms: PH-18-053
#[must_use]
pub fn magnitude_difference(phi_g: f64, phi_0: f64) -> f64 {
    -2.5 * (phi_g / phi_0).log10()
}

/// Solves `Phi(g) = target` for the single-scattering albedo `w` by bisection on
/// `(w_lo, w_hi)`. `Phi(g)` must be monotonic in `w` on that interval and `target`
/// bracketed. Returns `None` when the bracket does not hold. `B0` follows `w`.
///
/// Terms: PH-18-053
pub fn solve_w_for_phase<F>(template: HapkeParams, g: f64, target: f64, phi_of: F) -> Option<f64>
where
    F: Fn(&HapkeParams, f64) -> f64,
{
    let (mut lo, mut hi) = (1.0e-4_f64, 1.0_f64);
    let f_lo = phi_of(&template.with_w(lo), g) - target;
    let f_hi = phi_of(&template.with_w(hi), g) - target;
    if f_lo.signum() == f_hi.signum() {
        return None;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let f_mid = phi_of(&template.with_w(mid), g) - target;
        if f_mid.signum() == f_lo.signum() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

/// Parameter file of the Moon (`data/optics/regolith/hapke_moon_hv1987.toml`).
///
/// Terms: PH-18-053
#[derive(Debug, Deserialize)]
pub struct MoonParamsFile {
    /// Values of the disk-integrated fit in Helfenstein & Veverka (1987), Table 1.
    pub disk_integrated: DiskIntegratedFile,
}

/// Disk-integrated row of the Helfenstein & Veverka (1987) Table 1.
///
/// Terms: PH-18-053
#[derive(Debug, Deserialize)]
pub struct DiskIntegratedFile {
    /// Single-scattering albedo.
    pub w: f64,
    /// Opposition width.
    pub h: f64,
    /// First-surface contribution at zero phase.
    pub s0: f64,
    /// Legendre coefficient `b`.
    pub b: f64,
    /// Legendre coefficient `c`.
    pub c: f64,
    /// Mean macroscopic slope in degrees.
    pub theta_bar_deg: f64,
}

impl MoonParamsFile {
    /// Loads a parameter file from TOML text.
    ///
    /// Terms: PH-18-053
    pub fn from_toml_str(text: &str) -> Result<Self, RegolithError> {
        Ok(toml::from_str(text)?)
    }
}

impl DiskIntegratedFile {
    /// Converts the row to [`HapkeParams`] (degrees to radians).
    ///
    /// Terms: PH-18-053
    pub fn params(&self) -> Result<HapkeParams, RegolithError> {
        HapkeParams {
            w: self.w,
            h: self.h,
            s0: self.s0,
            b: self.b,
            c: self.c,
            theta_bar: self.theta_bar_deg.to_radians(),
        }
        .validated()
    }
}

/// Directory of the regolith data files, relative to this crate.
///
/// Terms: PH-18-053
#[must_use]
pub fn default_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/regolith")
}

#[derive(Deserialize)]
struct RoloFitFile {
    h: f64,
    b0: f64,
    theta_bar_deg: f64,
    wavelength_nm: Vec<f64>,
    w: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
}

/// Wavelength-dependent Hapke parameters of the Moon, fitted to the ROLO disk model
/// (echo's own fit: `data/optics/regolith/hapke_moon_rolo.toml`, written by
/// `fit_rolo_hapke.py`). `h` and `B0` are shared over the bands, and `w`, `b`, `c` are
/// linearly interpolated in wavelength. Outside the table range the lookup is an error.
///
/// Terms: PH-18-053
#[derive(Debug, Clone, PartialEq)]
pub struct RoloHapkeTable {
    wavelength_nm: Vec<f64>,
    w: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    h: f64,
    b0: f64,
    theta_bar: f64,
}

impl RoloHapkeTable {
    /// Parses the fit file.
    ///
    /// Terms: PH-18-053
    pub fn from_toml_str(text: &str) -> Result<Self, RegolithError> {
        let f: RoloFitFile = toml::from_str(text)?;
        let n = f.wavelength_nm.len();
        if n < 2 || f.w.len() != n || f.b.len() != n || f.c.len() != n {
            return Err(RegolithError::OutOfRange {
                name: "rolo table length",
                value: n as f64,
                message: "at least two bands with w, b, c of equal length",
            });
        }
        Ok(Self {
            wavelength_nm: f.wavelength_nm,
            w: f.w,
            b: f.b,
            c: f.c,
            h: f.h,
            b0: f.b0,
            theta_bar: f.theta_bar_deg.to_radians(),
        })
    }

    /// Loads `hapke_moon_rolo.toml` from [`default_data_dir`].
    ///
    /// Terms: PH-18-053
    pub fn load() -> Result<Self, RegolithError> {
        let text = std::fs::read_to_string(default_data_dir().join("hapke_moon_rolo.toml"))?;
        Self::from_toml_str(&text)
    }

    /// Covered wavelength range in nanometres, `(min, max)`.
    ///
    /// Terms: PH-18-053
    #[must_use]
    pub fn range_nm(&self) -> (f64, f64) {
        (
            self.wavelength_nm[0],
            self.wavelength_nm[self.wavelength_nm.len() - 1],
        )
    }

    /// Hapke parameters at wavelength `lambda` (linear interpolation of `w`, `b`, `c`).
    ///
    /// Terms: PH-18-053
    pub fn params_at(&self, lambda: Length<f64>) -> Result<HapkeParams, RegolithError> {
        let nm = lambda.value() * 1.0e9;
        let (lo, hi) = self.range_nm();
        // A tolerance of 1e-9 nm absorbs the rounding of the unit conversion at the end nodes.
        if !(lo - 1.0e-9..=hi + 1.0e-9).contains(&nm) {
            return Err(RegolithError::WavelengthOutOfRange {
                nm,
                min: lo,
                max: hi,
            });
        }
        let k = self
            .wavelength_nm
            .partition_point(|&x| x <= nm)
            .clamp(1, self.wavelength_nm.len() - 1);
        let (x0, x1) = (self.wavelength_nm[k - 1], self.wavelength_nm[k]);
        let t = (nm - x0) / (x1 - x0);
        let mix = |v: &[f64]| v[k - 1] + t * (v[k] - v[k - 1]);
        let (w, b, c) = (mix(&self.w), mix(&self.b), mix(&self.c));
        HapkeParams {
            w,
            h: self.h,
            s0: self.b0 * w * (1.0 + b + c),
            b,
            c,
            theta_bar: self.theta_bar,
        }
        .validated()
    }
}

#[derive(Deserialize)]
struct RoloCoefFile {
    p1: f64,
    p2: f64,
    p3: f64,
    p4: f64,
    wavelength_nm: Vec<f64>,
    a0: Vec<f64>,
    a1: Vec<f64>,
    a2: Vec<f64>,
    a3: Vec<f64>,
    d1: Vec<f64>,
    d2: Vec<f64>,
    d3: Vec<f64>,
}

/// ROLO lunar disk model, Kieffer & Stone (2005) Table 4 (version 311g) and Eq. (10), with
/// the sun-longitude and libration terms set to zero. Used as the reference for the fit.
///
/// The model is valid for `1.55 deg < g < 97 deg`. Evaluation outside that range is an
/// extrapolation and is not a result of the paper.
///
/// Terms: PH-18-053
#[derive(Debug, Clone, PartialEq)]
pub struct RoloLunarModel {
    wavelength_nm: Vec<f64>,
    coef: Vec<[f64; 7]>,
    p1: f64,
    p2: f64,
    p3: f64,
    p4: f64,
}

impl RoloLunarModel {
    /// Parses the coefficient file.
    ///
    /// Terms: PH-18-053
    pub fn from_toml_str(text: &str) -> Result<Self, RegolithError> {
        let f: RoloCoefFile = toml::from_str(text)?;
        let n = f.wavelength_nm.len();
        let cols = [&f.a0, &f.a1, &f.a2, &f.a3, &f.d1, &f.d2, &f.d3];
        if cols.iter().any(|c| c.len() != n) {
            return Err(RegolithError::OutOfRange {
                name: "rolo coefficient length",
                value: n as f64,
                message: "every coefficient array must match wavelength_nm",
            });
        }
        let coef = (0..n)
            .map(|k| {
                [
                    f.a0[k], f.a1[k], f.a2[k], f.a3[k], f.d1[k], f.d2[k], f.d3[k],
                ]
            })
            .collect();
        Ok(Self {
            wavelength_nm: f.wavelength_nm,
            coef,
            p1: f.p1,
            p2: f.p2,
            p3: f.p3,
            p4: f.p4,
        })
    }

    /// Loads `rolo_311g_table4.toml` from [`default_data_dir`].
    ///
    /// Terms: PH-18-053
    pub fn load() -> Result<Self, RegolithError> {
        let text = std::fs::read_to_string(default_data_dir().join("rolo_311g_table4.toml"))?;
        Self::from_toml_str(&text)
    }

    /// Wavelengths of the bands in nanometres.
    ///
    /// Terms: PH-18-053
    #[must_use]
    pub fn wavelengths_nm(&self) -> &[f64] {
        &self.wavelength_nm
    }

    /// Disk-equivalent albedo `A` of band `band` at phase `g_deg` (degrees).
    ///
    /// `ln A = a0 + a1 g + a2 g^2 + a3 g^3 + d1 exp(-g/p1) + d2 exp(-g/p2) + d3 cos((g - p3)/p4)`,
    /// with `g` in radians in the polynomial and in degrees in the exponentials and the cosine.
    ///
    /// Terms: PH-18-053
    #[must_use]
    pub fn albedo(&self, band: usize, g_deg: f64) -> f64 {
        let [a0, a1, a2, a3, d1, d2, d3] = self.coef[band];
        let g = g_deg.to_radians();
        let ln_a = a0
            + a1 * g
            + a2 * g * g
            + a3 * g * g * g
            + d1 * (-g_deg / self.p1).exp()
            + d2 * (-g_deg / self.p2).exp()
            + d3 * ((g_deg - self.p3) / self.p4).cos();
        ln_a.exp()
    }
}
