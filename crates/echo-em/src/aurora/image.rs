//! Ground-view rendering of an aurora curtain from the emission model.
//!
//! The light is the computed emission. For each sky direction (azimuth `alpha` from north, elevation
//! `eps`), the ray is followed through a thin sheet at horizontal distance `L0` (north) with half
//! width `w`. The sheet is where the emission is. At a height `h` the ray is at horizontal distance
//! `d = h / tan(eps)`, so its north coordinate is `d cos(alpha)`. The radiance is
//! `(1 / 4 pi) int eps_k(h) M(x) dl` over the heights where the ray is in the sheet, with `dl = dh / sin(eps)`.
//!
//! NOT physics: the sheet geometry (`L0`, `w`) and the flux modulation `M(x)` (east-west structure,
//! a sinusoid with amplitude and wavelength as inputs) are procedural. The emission per height and
//! colour of each line are from the model. The output is XYZ (energy radiance, arbitrary scale).
//!
//! Terms: PH-18-028, PH-21-015

use echo_core::units::Length;

use super::colour::cmf;

/// Geometry and modulation of the curtain (procedural inputs, see the module doc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Curtain {
    /// Distance of the curtain plane to the north of the observer, m.
    pub north_distance: f64,
    /// Half width of the sheet across the line of sight, m.
    pub half_width: f64,
    /// East-west wavelength of the flux modulation, m.
    pub wavelength: f64,
    /// Relative amplitude of the modulation (0 = uniform), in `[0, 1)`.
    pub amplitude: f64,
}

/// Sky grid: azimuth from north (east positive) and elevation, degrees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyGrid {
    /// Pixels across.
    pub width: usize,
    /// Pixels up.
    pub height: usize,
    /// Azimuth range, degrees (left, right).
    pub azimuth_deg: (f64, f64),
    /// Elevation range, degrees (bottom, top).
    pub elevation_deg: (f64, f64),
}

/// Emission per height: `(height m, photon emission rates of the lines, photons m^-3 s^-1)`.
pub type EmissionTable = Vec<(f64, Vec<f64>)>;

/// Renders XYZ per pixel (row-major, top row first). `lines_nm[k]` is the wavelength of line `k`.
///
/// Terms: PH-18-028
pub fn render_xyz(
    table: &EmissionTable,
    lines_nm: &[f64],
    curtain: &Curtain,
    sky: &SkyGrid,
) -> Vec<[f64; 3]> {
    let cmfs: Vec<[f64; 3]> = lines_nm.iter().map(|&l| cmf(l)).collect();
    let hcs: Vec<f64> = lines_nm
        .iter()
        .map(|&l| super::emission::HC / (l * 1.0e-9))
        .collect();
    let dh = table[1].0 - table[0].0;
    let mut out = vec![[0.0f64; 3]; sky.width * sky.height];
    for row in 0..sky.height {
        // Top row is the highest elevation.
        let t = row as f64 / (sky.height - 1).max(1) as f64;
        let eps =
            (sky.elevation_deg.1 - t * (sky.elevation_deg.1 - sky.elevation_deg.0)).to_radians();
        for col in 0..sky.width {
            let s = col as f64 / (sky.width - 1).max(1) as f64;
            let alpha =
                (sky.azimuth_deg.0 + s * (sky.azimuth_deg.1 - sky.azimuth_deg.0)).to_radians();
            let mut photons = vec![0.0f64; lines_nm.len()];
            let (tan_e, sin_e) = (eps.tan(), eps.sin());
            for (h, rates) in table {
                // Horizontal distance along the ray, and the north coordinate at this height.
                let d = h / tan_e;
                let north = d * alpha.cos();
                let offset = (north - curtain.north_distance).abs();
                if offset > curtain.half_width {
                    continue;
                }
                let east = d * alpha.sin();
                let m = 1.0
                    + curtain.amplitude
                        * (2.0 * std::f64::consts::PI * east / curtain.wavelength).sin();
                let dl = dh / sin_e;
                for (k, &r) in rates.iter().enumerate() {
                    photons[k] += r * m * dl;
                }
            }
            let mut xyz = [0.0f64; 3];
            for k in 0..lines_nm.len() {
                // Radiance (W m^-2 sr^-1) = photons (m^-2 s^-1 sr^-1) * h c / lambda; photons = photons / 4 pi.
                let energy = photons[k] / (4.0 * std::f64::consts::PI) * hcs[k];
                for c in 0..3 {
                    xyz[c] += energy * cmfs[k][c];
                }
            }
            out[row * sky.width + col] = xyz;
        }
    }
    out
}

/// Elevation of a sky row, degrees (helper for tests).
///
/// Terms: PH-18-028
pub fn elevation_of_row(sky: &SkyGrid, row: usize) -> f64 {
    let t = row as f64 / (sky.height - 1).max(1) as f64;
    sky.elevation_deg.1 - t * (sky.elevation_deg.1 - sky.elevation_deg.0)
}

/// Distance along the ray to the height `h` at elevation `eps` (degrees), m: `h / tan(eps)`.
///
/// Terms: PH-18-028
pub fn ground_distance(h: Length, eps_deg: f64) -> f64 {
    h.value() / eps_deg.to_radians().tan()
}
