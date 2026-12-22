//! Sky dome image (T-0078): the physical sky of a place and a time, drawn over the whole upper
//! hemisphere with an equidistant fisheye projection.
//!
//! Projection. The image centre is the zenith. The top of the image is north, and the right is
//! west (the view of the sky from below, as in an all-sky photograph). A pixel at radius `r`
//! (normalised so that the horizon is `r = 1`) has zenith angle `θ = r π/2`, and its azimuth is
//! the angle from north measured towards the right. Pixels outside the circle are black.
//!
//! Output (all in `dir`):
//! - `dome_preview.ppm`: sRGB preview. The linear sRGB (D65 matrix, no chromatic adaptation) of
//!   the luminance-weighted spectrum is divided by the scene's `white_luminance_cd_m2` and clipped,
//!   then encoded with the sRGB transfer function. The division is a display choice (not physics)
//!   and is recorded in the metadata.
//! - `dolp.pgm`: degree of linear polarization `√(Q² + U²) / I` of the luminance-weighted Stokes
//!   components, 0 to 1 mapped to 0–255. Physical.
//! - `q_over_i.pgm`: `Q / I` (in the meridian frame of each pixel), −1 to 1 mapped to 0–255.
//! - `metadata.json`: the place, the time, the sun and the sky's record (the `atmosphere` block of
//!   the render metadata).
//!
//! Terms: PH-08-024, PH-08-059, PH-08-106, PH-18-054

use std::fs;
use std::path::Path;

use echo_core::math::Vec3;
use echo_core::spectral::cie::cie1931_2deg;
use echo_core::units::Length;
use echo_cosmos::earth::EarthModel;
use echo_light::integrator::{SunDisk, angular_radius};
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;
use echo_params::ParamSet;
use serde::Deserialize;
use serde_json::json;

use crate::atmos::{self, LUMINOUS_EFFICACY_LM_PER_W};
use crate::config::{AtmosphereSection, Meta, PlaceTimeSection};
use crate::{CliError, err, output};

/// Wavelength step of the sky table (10 nm, in metres): the Riemann sum of the integrals.
const WAVELENGTH_STEP_M: f64 = 10.0e-9;

/// A sky dome scene file (`scenes/sky_dome.echo.toml`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DomeFile {
    /// Title and note.
    #[serde(default)]
    pub meta: Meta,
    /// Place and time.
    pub place_time: PlaceTimeSection,
    /// Physical atmosphere.
    pub atmosphere: AtmosphereSection,
    /// Image options.
    pub dome: DomeSection,
}

/// Image options of a sky dome.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DomeSection {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels. The fisheye circle has the diameter of the shorter side.
    pub height: usize,
    /// Luminance (cd m⁻²) that maps to white in the preview. A display choice.
    pub white_luminance_cd_m2: f64,
}

/// Summary of a written dome, for the caller's report.
#[derive(Debug, Clone, PartialEq)]
pub struct DomeReport {
    /// Sun altitude (degrees) of the render.
    pub sun_altitude_deg: f64,
    /// Luminance at the zenith (cd m⁻²).
    pub zenith_luminance_cd_m2: f64,
    /// Largest degree of linear polarization over the pixels inside the circle.
    pub max_dolp: f64,
    /// Median degree of linear polarization over the pixels inside the circle, where `I > 0`.
    pub median_dolp: f64,
    /// Zenith colour temperature (K) from the record.
    pub zenith_cct_k: Option<f64>,
}

/// Renders the sky dome of `file` into `dir`. `utc` overrides the time of `[place_time]`.
///
/// Terms: PH-08-024, PH-08-059, PH-18-054
pub fn render_dome(
    params: &ParamSet,
    file: &DomeFile,
    utc: Option<&str>,
    dir: &Path,
) -> Result<DomeReport, CliError> {
    let pt = &file.place_time;
    let utc_text = utc.unwrap_or(&pt.utc);
    let place = atmos::Place {
        latitude_deg: pt.latitude_deg,
        longitude_east_deg: pt.longitude_deg,
        height_m: pt.height_m,
        utc_seconds_j2000: atmos::parse_utc(utc_text)?,
        delta_t_s: pt.delta_t_s,
        north_azimuth_deg: pt.north_azimuth_deg,
    };
    let earth = EarthModel::from_params(params).map_err(err)?;
    let sun = atmos::sun_geometry(&place, &earth)?;
    let constants = PlanckConstants::from_params(params).map_err(err)?;
    let model = SunModel::from_params(params).map_err(err)?;
    let radius = params.get::<Length>("astro.sun.radius").map_err(err)?;
    let disk = SunDisk::new(
        model,
        constants,
        sun.direction,
        angular_radius(radius, sun.distance),
    );
    let physical = atmos::physical_sky(params, &place, &earth, &file.atmosphere, &disk)?;
    let map = &physical.map;

    let (w, h) = (file.dome.width, file.dome.height);
    if w == 0
        || h == 0
        || file.dome.white_luminance_cd_m2.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
    {
        return Err(CliError(
            "dome size and white luminance must be positive".into(),
        ));
    }
    let nm = atmos::sky_wavelengths_nm();
    let lambdas: Vec<Length> = nm.iter().map(|&x| Length::new(x * 1e-9)).collect();
    let cmf = cie1931_2deg();
    let cmf_w: Vec<[f64; 3]> = lambdas.iter().map(|&l| cmf.eval(l)).collect();
    let north = place.north_azimuth_deg.to_radians();
    let north_v = Vec3::new(north.cos(), 0.0, north.sin());
    let west_v = Vec3::new(north.sin(), 0.0, -north.cos());
    let up = Vec3::new(0.0, 1.0, 0.0);
    let s = w.min(h) as f64;

    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    let mut dolp_img = format!("P5\n{w} {h}\n255\n").into_bytes();
    let mut q_img = format!("P5\n{w} {h}\n255\n").into_bytes();
    let mut dolp_values: Vec<f64> = Vec::new();
    for py in 0..h {
        for px in 0..w {
            let x = (2.0 * (px as f64 + 0.5) - w as f64) / s;
            let y = (h as f64 - 2.0 * (py as f64 + 0.5)) / s;
            let r = x.hypot(y);
            if r > 1.0 {
                ppm.extend_from_slice(&[0, 0, 0]);
                dolp_img.push(0);
                q_img.push(128);
                continue;
            }
            let zen = r * std::f64::consts::FRAC_PI_2;
            let psi = x.atan2(y);
            let (sz, cz) = zen.sin_cos();
            let (sp, cp) = psi.sin_cos();
            let d = (west_v * sp + north_v * cp) * sz + up * cz;
            let mut xyz = [0.0_f64; 3];
            let (mut si, mut sq, mut su) = (0.0, 0.0, 0.0);
            for (k, &l) in lambdas.iter().enumerate() {
                let v = map.radiance_stokes(l, d);
                let (i, q, u) = (v[0].value(), v[1].value(), v[2].value());
                let c = cmf_w[k];
                for j in 0..3 {
                    xyz[j] += LUMINOUS_EFFICACY_LM_PER_W * c[j] * i * WAVELENGTH_STEP_M;
                }
                si += c[1] * i;
                sq += c[1] * q;
                su += c[1] * u;
            }
            let rgb = xyz_to_linear_srgb(xyz);
            let encoded: [u8; 3] = std::array::from_fn(|c| {
                let v = (rgb[c] / file.dome.white_luminance_cd_m2).clamp(0.0, 1.0);
                (srgb_encode(v) * 255.0).round() as u8
            });
            ppm.extend_from_slice(&encoded);
            let (dolp, q_over_i) = if si > 0.0 {
                ((sq * sq + su * su).sqrt() / si, sq / si)
            } else {
                (0.0, 0.0)
            };
            dolp_values.push(dolp);
            dolp_img.push((dolp.clamp(0.0, 1.0) * 255.0).round() as u8);
            q_img.push(((0.5 + 0.5 * q_over_i.clamp(-1.0, 1.0)) * 255.0).round() as u8);
        }
    }
    // Zenith luminance, evaluated at the direction itself (no pixel centre is exactly there).
    let zenith_y: f64 = lambdas
        .iter()
        .zip(&cmf_w)
        .map(|(&l, c)| c[1] * map.radiance_stokes(l, up)[0].value())
        .sum::<f64>()
        * LUMINOUS_EFFICACY_LM_PER_W
        * WAVELENGTH_STEP_M;
    fs::create_dir_all(dir)
        .map_err(|e| CliError(format!("cannot create {}: {e}", dir.display())))?;
    write(dir.join("dome_preview.ppm"), &ppm)?;
    write(dir.join("dolp.pgm"), &dolp_img)?;
    write(dir.join("q_over_i.pgm"), &q_img)?;
    dolp_values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let max_dolp = dolp_values.last().copied().unwrap_or(0.0);
    let median_dolp = dolp_values
        .get(dolp_values.len() / 2)
        .copied()
        .unwrap_or(0.0);
    let report = DomeReport {
        sun_altitude_deg: sun.altitude_rad.to_degrees(),
        zenith_luminance_cd_m2: zenith_y,
        max_dolp,
        median_dolp,
        zenith_cct_k: physical.record.summary.zenith_cct_k,
    };
    let meta = json!({
        "title": file.meta.title,
        "note": file.meta.note,
        "utc": utc_text,
        "projection": "equidistant fisheye, top = north, right = west (view from below)",
        "size": [w, h],
        "preview": {
            "white_luminance_cd_m2": file.dome.white_luminance_cd_m2,
            "note": "non-physical display mapping: linear sRGB (D65 matrix) / white, clipped, sRGB transfer",
        },
        "polarization": "dolp.pgm = sqrt(Q²+U²)/I of the luminance-weighted Stokes; q_over_i.pgm = 0.5 + Q/(2I) in the pixel's meridian frame",
        "sun_altitude_deg": report.sun_altitude_deg,
        "zenith_luminance_cd_m2": report.zenith_luminance_cd_m2,
        "max_dolp": report.max_dolp,
        "median_dolp": report.median_dolp,
        "atmosphere": output::atmosphere_metadata(&physical.record),
    });
    let text = serde_json::to_string_pretty(&meta).map_err(err)?;
    write(dir.join("metadata.json"), text.as_bytes())?;
    Ok(report)
}

fn write(path: std::path::PathBuf, bytes: &[u8]) -> Result<(), CliError> {
    fs::write(&path, bytes).map_err(|e| CliError(format!("cannot write {}: {e}", path.display())))
}

/// Linear sRGB from CIE XYZ (D65 matrix, IEC 61966-2-1). No chromatic adaptation.
fn xyz_to_linear_srgb(xyz: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = xyz;
    [
        3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z,
        -0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z,
        0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z,
    ]
}

/// sRGB transfer function (IEC 61966-2-1).
fn srgb_encode(v: f64) -> f64 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}
