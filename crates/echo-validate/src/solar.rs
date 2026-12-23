//! Checks for a measured solar spectrum table (NOAA NNLSSI1 quiet-Sun reference, 1 nm bins).
//!
//! The functions here work on plain `(lo_nm, hi_nm, value)` bins. They do not depend on
//! `echo-optmat`, so the validation harness can check the data independently of the simulator.
//!
//! - [`parse_bins_csv`]: parses the table CSV (`lambda_min_nm,lambda_center_nm,lambda_max_nm,irradiance_W_m2_nm`).
//! - [`check_line`]: finds the bin that holds a Fraunhofer line and tests whether it is a local minimum.
//! - [`band_energy`]: energy (W m^-2) of a band, from the bins.
//! - [`xy_of_bins`]: CIE 1931 2° chromaticity of a spectrum, using the CMF table in `echo-core`.
//! - [`planck_radiance_nm`]: Planck's law, written out here for the check (exact SI 2019 constants).
//! - [`nearest_planckian_cct`]: CCT as the nearest point on the Planckian locus in xy.
//!
//! Terms: PH-08-094, PH-08-094

use echo_core::spectral::cie1931_2deg;
use echo_core::units::Length;

/// One spectral bin: `(lo_nm, hi_nm, value)`. The value is per unit wavelength (W m^-2 nm^-1
/// for the table; per m for the Planck functions).
pub type Bin = (f64, f64, f64);

/// Errors from parsing a table in this module.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum SolarCheckError {
    /// A CSV line could not be parsed.
    #[error("CSV line {line}: {reason}")]
    Csv {
        /// One-based line number.
        line: usize,
        /// Reason for the failure.
        reason: String,
    },
}

/// Parses the table CSV into bins. `#` comment lines and `lambda_*` header lines are skipped.
///
/// Terms: PH-08-094
pub fn parse_bins_csv(text: &str) -> Result<Vec<Bin>, SolarCheckError> {
    let mut bins = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("lambda_") {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() != 4 {
            return Err(SolarCheckError::Csv {
                line: idx + 1,
                reason: format!("expected 4 columns, found {}", cols.len()),
            });
        }
        let num = |s: &str| {
            s.parse::<f64>().map_err(|_| SolarCheckError::Csv {
                line: idx + 1,
                reason: format!("not a number: {s}"),
            })
        };
        bins.push((num(cols[0])?, num(cols[2])?, num(cols[3])?));
    }
    Ok(bins)
}

/// Result of a Fraunhofer-line position check.
///
/// Terms: PH-08-094
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineCheck {
    /// Line wavelength (nm).
    pub line_nm: f64,
    /// Centre of the bin that contains the line (nm).
    pub bin_centre_nm: f64,
    /// Centre of the bin with the smallest value in the window `line_nm ± 1.5 nm` (nm).
    pub argmin_centre_nm: f64,
    /// Fractional depth at the line bin: `1 - value / mean(neighbours at ±1 bin)`.
    pub depth: f64,
    /// Whether the line bin is lower than both ±1 bin neighbours.
    pub is_local_min: bool,
}

impl LineCheck {
    /// The check passes when the window minimum lies in the line's own bin (within 0.5 nm of the
    /// line) and the depth is at least `min_depth`.
    ///
    /// Terms: PH-08-094
    pub fn passes(&self, min_depth: f64) -> bool {
        (self.argmin_centre_nm - self.line_nm).abs() <= 0.5
            && self.is_local_min
            && self.depth >= min_depth
    }
}

/// Checks a Fraunhofer line against a 1 nm table.
///
/// The bin containing `line_nm` is found by its edges. Bins outside the table give `None`.
///
/// Terms: PH-08-094
pub fn check_line(bins: &[Bin], line_nm: f64) -> Option<LineCheck> {
    let i = bins
        .iter()
        .position(|&(lo, hi, _)| lo <= line_nm && line_nm < hi)?;
    if i == 0 || i + 1 >= bins.len() {
        return None;
    }
    let (_, _, v) = bins[i];
    let neighbour_mean = 0.5 * (bins[i - 1].2 + bins[i + 1].2);
    let mut argmin = i;
    for (j, &(lo, hi, value)) in bins.iter().enumerate() {
        let centre = 0.5 * (lo + hi);
        if (centre - line_nm).abs() <= 1.5 && value < bins[argmin].2 {
            argmin = j;
        }
    }
    Some(LineCheck {
        line_nm,
        bin_centre_nm: 0.5 * (bins[i].0 + bins[i].1),
        argmin_centre_nm: 0.5 * (bins[argmin].0 + bins[argmin].1),
        depth: 1.0 - v / neighbour_mean,
        is_local_min: v < bins[i - 1].2 && v < bins[i + 1].2,
    })
}

/// Energy (W m^-2) in `[lo_nm, hi_nm]` from bins in W m^-2 nm^-1, exact for piecewise-constant bins.
///
/// Terms: PH-08-094
pub fn band_energy(bins: &[Bin], lo_nm: f64, hi_nm: f64) -> f64 {
    bins.iter()
        .map(|&(lo, hi, v)| {
            let a = lo.max(lo_nm);
            let b = hi.min(hi_nm);
            if b > a { v * (b - a) } else { 0.0 }
        })
        .sum()
}

/// CIE 1931 2° chromaticity `(x, y)` of a spectrum with equal-width bins.
///
/// The bin values are weighted by the CMF at each bin centre. The bin width is the same for
/// all bins, so it cancels in the chromaticity. The CMF is the table in `echo-core`.
///
/// Terms: PH-16-013
pub fn xy_of_bins(bins: &[Bin]) -> (f64, f64) {
    let cmf = cie1931_2deg();
    let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
    for &(lo, hi, v) in bins {
        let [xb, yb, zb] = cmf.eval(Length::new(0.5 * (lo + hi) * 1e-9));
        x += xb * v;
        y += yb * v;
        z += zb * v;
    }
    let s = x + y + z;
    (x / s, y / s)
}

/// Planck's law, B_lambda (W sr^-1 m^-2 m^-1), with the exact SI 2019 constants.
///
/// Written out for the check: this does not use `echo-optmat`.
/// Constants: h = 6.62607015e-34 J s, c = 299792458 m s^-1, k_B = 1.380649e-23 J K^-1 (BIPM SI
/// Brochure, 9th edition, 2019).
///
/// Terms: PH-08-059
pub fn planck_radiance_nm(lambda_nm: f64, t_kelvin: f64) -> f64 {
    const H: f64 = 6.626_070_15e-34;
    const C: f64 = 299_792_458.0;
    const K_B: f64 = 1.380_649e-23;
    let lambda = lambda_nm * 1e-9;
    let x = H * C / (lambda * K_B * t_kelvin);
    2.0 * H * C * C / lambda.powi(5) / x.exp_m1()
}

/// Bins of Planck's law at `t_kelvin`, 1 nm wide, with bin-average values (W sr^-1 m^-2 m^-1),
/// computed with `panels` Simpson panels per bin.
///
/// Terms: PH-08-059
pub fn planck_bins(lo_nm: f64, n_bins: usize, t_kelvin: f64, panels: usize) -> Vec<Bin> {
    assert!(panels % 2 == 0);
    (0..n_bins)
        .map(|i| {
            let lo = lo_nm + i as f64;
            let hi = lo + 1.0;
            let h = 1.0 / panels as f64;
            let mut s = 0.0;
            for k in 0..=panels {
                let w = if k == 0 || k == panels {
                    1.0
                } else if k % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                s += w * planck_radiance_nm(lo + k as f64 * h, t_kelvin);
            }
            (lo, hi, s * h / 3.0)
        })
        .collect()
}

/// CCT as the temperature of the nearest point on the Planckian locus, in CIE 1931 xy.
///
/// Scans `t_min..=t_max` in `step` K steps, using the bins' chromaticity with the same CMF.
/// This is a nearest-point definition in xy. It is not the CIE 1960 uv method.
///
/// Terms: PH-16-013
pub fn nearest_planckian_cct(xy: (f64, f64), t_min: f64, t_max: f64, step: f64) -> f64 {
    let mut best = (f64::INFINITY, t_min);
    let mut t = t_min;
    while t <= t_max + 1e-9 {
        let locus = xy_of_bins(&planck_bins(360.0, 470, t, 4));
        let d = (locus.0 - xy.0).powi(2) + (locus.1 - xy.1).powi(2);
        if d < best.0 {
            best = (d, t);
        }
        t += step;
    }
    best.1
}

/// Difference of a total integral from a reference, in units of the reference's 1 sigma.
///
/// Terms: PH-08-094
pub fn sigma_difference(integral: f64, reference: f64, sigma: f64) -> f64 {
    (integral - reference) / sigma
}
