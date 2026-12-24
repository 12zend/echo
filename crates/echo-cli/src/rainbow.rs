//! Rainbow over a physical sky (T-0227): the sky of a place and a time, seen through a thin curtain
//! of rain in front of the observer, with the primary and the secondary rainbow of the drops.
//!
//! # Model
//!
//! - Sky. The physical sky of [`crate::atmos::physical_sky`], sampled once on a grid of
//!   elevations (1°) and azimuths (2°) for the upper hemisphere and 48 wavelengths, and stored in
//!   a cache file. The cache key is a 64-bit FNV-1a digest of the scene text, the time and the
//!   parameter files, so the same input gives the same file and the same image. Between grid nodes
//!   the sky is interpolated bilinearly (in the same way for a cache hit and for a miss).
//! - Ground. Lambertian, with the reflectance of the natural-surface table (`grass_lawn_green`,
//!   [`echo_optmat::natural`]). Its irradiance is the sky's hemispherical irradiance (from the grid)
//!   plus the direct sunlight (the disk's radiance times the atmospheric transmittance, weighted by
//!   the sine of the Sun's altitude), with the direct part attenuated by the rain on the sun path
//!   to the ground point. Rays below the horizon hit the ground at distance `h / (−d_y)` for the
//!   observer height `h`; the rain is then counted only between the observer and the ground.
//! - Direct sunlight. The Sun's disk radiance of [`echo_light::integrator::SunDisk`], weighted by
//!   the atmospheric transmittance of the direct sun (`sun_transmittance` of the physical sky).
//! - Rain. Marshall–Palmer drop size distribution `N(D) = N0 exp(−Λ D)` with `N0 = 8000 m⁻³ mm⁻¹`
//!   and `Λ = 4.1 R^(−0.21) mm⁻¹` (`R` in mm h⁻¹). The coefficients are the widely cited form of
//!   Marshall & Palmer (1948), *J. Meteorol.* 5, 165–166. Not verified against the original text
//!   (the web sources checked here did not respond). Diameters are truncated at `D_max` (2 mm).
//! - Single scattering. A slab of rain between the distances `D` and `D + T` along the camera's
//!   horizontal axis, below the top height `H`. Along a view ray, the scattered radiance is
//!   `∫ L_sun(ω) P(Θ) exp(−τ_sun) dω dt`, with `P = Σ N_i dC_i/dΩ` (the Mie phase of the mixture,
//!   `Θ` the angle between the view and the Sun) and the optical depths along the view and sun
//!   paths. Multiple scattering is not included: the optical depth of the slab along any view ray
//!   must not exceed [`TAU_LIMIT`] (0.3), otherwise the render fails.
//! - Scattering phase. Mie (exact series), not Airy or geometric optics. The geometric rays of
//!   `p = 0` reach only `Θ ≤ 83°`, of `p = 1, 2` only `Θ ≥ 138°` and `Θ ≤ 129.5°`, so the Alexander
//!   band (129.5°–138°) has no geometric ray (see `droplet_optics::geometric`). The Airy tail there
//!   is about 3e-7 of the inside value, the Mie value is 0.15 (T-0208). The Mie series costs `O(x)`
//!   per angle, so `D_max` sets the largest drop.
//! - Sun disk. The phase is averaged over the disk's points (rings × azimuths, solid-angle
//!   weights), so the rainbow is blurred by the solar angular diameter. The attenuation along the
//!   sun path uses the disk centre.
//! - Not modelled: oblate raindrops, multiple scattering, refraction of the view rays through the
//!   curtain, shadows of the rain on the sky light reaching the ground.
//!
//! Output (all in `dir`): `rainbow.png` (sRGB, 8 bit) and `metadata.json`. The sky cache is a
//! separate directory (`cache_dir`), shared by the renders of the same time. The display mapping (`white_luminance_cd_m2`) is an exposure only.
//!
//! Terms: PH-08-053, PH-08-055, PH-08-112, PH-08-024, PH-08-087, PH-08-007

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use echo_core::math::Vec3;
use echo_core::spectral::cie::cie1931_2deg;
use echo_core::units::{Density, Length, Temperature};
use echo_cosmos::earth::EarthModel;
use echo_light::integrator::{SunDisk, angular_radius};
use echo_optmat::droplet_optics::geometric::rainbow;
use echo_optmat::droplet_optics::phase::{mixture_extinction, mixture_phase};
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;
use echo_optmat::fresnel::ComplexIor;
use echo_optmat::natural::SurfaceTable;
use echo_optmat::transparent::WaterIor;
use echo_params::ParamSet;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;

use crate::atmos::{self, LUMINOUS_EFFICACY_LM_PER_W};
use crate::config::{AtmosphereSection, Meta, PlaceTimeSection};
use crate::dome::DomeSection;
use crate::{CliError, err};

/// Marshall–Palmer `N0` (m⁻³ mm⁻¹).
pub const MP_N0_PER_M3_PER_MM: f64 = 8000.0;
/// Marshall–Palmer `Λ = 4.1 R^(−0.21)` (mm⁻¹), coefficient.
pub const MP_LAMBDA_COEFF_PER_MM: f64 = 4.1;
/// Marshall–Palmer exponent of the rain rate.
pub const MP_LAMBDA_EXPONENT: f64 = 0.21;
/// Largest total optical depth of the slab along a view ray, above which the render fails.
pub const TAU_LIMIT: f64 = 0.3;
/// Surface whose reflectance is the ground (natural-surface table id).
pub const GROUND_SURFACE_ID: &str = "grass_lawn_green";
/// Wavelength step of the spectral integrals (m), as in the dome.
const WAVELENGTH_STEP_M: f64 = 10.0e-9;
/// Water temperature and density of the drops (IAPWS R9-97 inputs).
const WATER_T_K: f64 = 293.15;
const WATER_RHO_KG_M3: f64 = 998.2;
/// Elevation and azimuth steps of the sky grid (deg).
const SKY_EL_STEP_DEG: f64 = 1.0;
const SKY_AZ_STEP_DEG: f64 = 2.0;
/// Version of the sky cache format and of its inputs; part of the cache key.
const SKY_CACHE_VERSION: &str = "sky-grid-v1";

/// A scene file of the rainbow: the same sections as the sky dome.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RainbowFile {
    /// Title and note.
    #[serde(default)]
    pub meta: Meta,
    /// Place and time.
    pub place_time: PlaceTimeSection,
    /// Physical atmosphere.
    pub atmosphere: AtmosphereSection,
    /// Image size and display white.
    pub dome: DomeSection,
}

/// The rain curtain in front of the observer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Curtain {
    /// Rain rate (mm h⁻¹). Zero gives no curtain.
    pub rate_mm_h: f64,
    /// Distance of the near face of the curtain along the camera's horizontal axis (m).
    pub distance_m: f64,
    /// Thickness of the curtain (m).
    pub thickness_m: f64,
    /// Top of the rain (m above the ground).
    pub top_m: f64,
}

/// The camera: a rectilinear view with the horizontal field `hfov_deg`, centred on the
/// antisolar point's azimuth and tilted up by `pitch_deg`, from height `observer_height_m`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// Image width (pixels).
    pub width: usize,
    /// Image height (pixels).
    pub height: usize,
    /// Horizontal field of view (deg).
    pub hfov_deg: f64,
    /// Elevation of the viewing centre (deg).
    pub pitch_deg: f64,
    /// Height of the observer above the ground (m).
    pub observer_height_m: f64,
}

/// Numerical settings of the render.
#[derive(Debug, Clone, PartialEq)]
pub struct Numerics {
    /// Largest drop diameter of the size distribution (mm).
    pub d_max_mm: f64,
    /// Number of diameter bins (midpoint rule).
    pub bins: usize,
    /// Wavelengths of the Mie phase table (nm), increasing; interpolated linearly.
    pub nodes_nm: Vec<f64>,
    /// First scattering angle of the table (deg).
    pub theta_start_deg: f64,
    /// Step of the scattering angle of the table (deg).
    pub theta_step_deg: f64,
    /// Number of scattering angles of the table.
    pub theta_count: usize,
    /// Rings of the solar-disk quadrature.
    pub sun_rings: usize,
    /// Azimuths of the solar-disk quadrature.
    pub sun_azimuths: usize,
    /// Samples along the curtain path of each view ray.
    pub path_samples: usize,
}

impl Default for Numerics {
    fn default() -> Self {
        Numerics {
            d_max_mm: 2.0,
            bins: 16,
            nodes_nm: (0..13).map(|k| 400.0 + 25.0 * k as f64).collect(),
            theta_start_deg: 100.0,
            theta_step_deg: 0.05,
            theta_count: 1601,
            sun_rings: 6,
            sun_azimuths: 8,
            path_samples: 24,
        }
    }
}

/// Marshall–Palmer drop size distribution for rain rate `rate_mm_h`: the number of drops per m³
/// in each diameter bin, `N(D) ΔD`. Returns `(radius, number per m³)` for each bin.
///
/// Terms: PH-08-053
pub fn drop_samples(
    rate_mm_h: f64,
    d_max_mm: f64,
    bins: usize,
) -> Result<Vec<(Length<f64>, f64)>, CliError> {
    if !(rate_mm_h.is_finite() && rate_mm_h > 0.0) {
        return Err(CliError("rain rate must be positive".into()));
    }
    if !(d_max_mm.is_finite() && d_max_mm > 0.0) || bins == 0 {
        return Err(CliError(
            "drop distribution needs d_max > 0 and bins > 0".into(),
        ));
    }
    let lambda = MP_LAMBDA_COEFF_PER_MM * rate_mm_h.powf(-MP_LAMBDA_EXPONENT);
    let dd = d_max_mm / bins as f64;
    Ok((0..bins)
        .map(|i| {
            let d = (i as f64 + 0.5) * dd;
            let n = MP_N0_PER_M3_PER_MM * (-lambda * d).exp() * dd;
            (Length::new(0.5 * d * 1e-3), n)
        })
        .collect())
}

/// Mie phase and extinction of a drop mixture on a grid of wavelengths and scattering angles.
///
/// `phase[node][angle]` is `sum_i N_i dC_i/dOmega` (m⁻¹ sr⁻¹), `extinction[node]` is
/// `sum_i N_i C_ext,i` (m⁻¹).
///
/// Terms: PH-08-053, PH-08-112
#[derive(Debug, Clone, PartialEq)]
pub struct PhaseTable {
    /// Wavelengths of the nodes (nm), increasing.
    pub nodes_nm: Vec<f64>,
    /// First scattering angle (deg).
    pub theta_start_deg: f64,
    /// Step (deg).
    pub theta_step_deg: f64,
    /// Phase values, `[node][angle]`.
    pub phase: Vec<Vec<f64>>,
    /// Extinction coefficient at each node (m⁻¹).
    pub extinction: Vec<f64>,
}

impl PhaseTable {
    /// Builds the table for the drop `samples` (number per m³), at the nodes of `numerics`.
    ///
    /// Terms: PH-08-053
    pub fn build(samples: &[(Length<f64>, f64)], numerics: &Numerics) -> Result<Self, CliError> {
        let water = WaterIor::load().map_err(err)?;
        let thetas: Vec<f64> = (0..numerics.theta_count)
            .map(|k| (numerics.theta_start_deg + numerics.theta_step_deg * k as f64).to_radians())
            .collect();
        let mut phase = Vec::with_capacity(numerics.nodes_nm.len());
        let mut extinction = Vec::with_capacity(numerics.nodes_nm.len());
        for &nm in &numerics.nodes_nm {
            let n = water
                .refractive_index(
                    Length::new(nm * 1e-9),
                    Temperature::new(WATER_T_K),
                    Density::new(WATER_RHO_KG_M3),
                )
                .map_err(err)?;
            let lambda = Length::new(nm * 1e-9);
            let particle = ComplexIor::new(n, 0.0);
            let mix = mixture_phase(samples, lambda, particle, 1.0, &thetas)
                .map_err(|e| CliError(format!("Mie phase: {e:?}")))?;
            phase.push(mix.differential.iter().map(|d| d.value()).collect());
            extinction.push(
                mixture_extinction(samples, lambda, particle, 1.0)
                    .map_err(|e| CliError(format!("Mie extinction: {e:?}")))?,
            );
        }
        Ok(PhaseTable {
            nodes_nm: numerics.nodes_nm.clone(),
            theta_start_deg: numerics.theta_start_deg,
            theta_step_deg: numerics.theta_step_deg,
            phase,
            extinction,
        })
    }

    /// Node index and fraction for wavelength `nm` (clamped to the table).
    fn node(&self, nm: f64) -> (usize, f64) {
        node_weights(&self.nodes_nm, nm)
    }

    /// Phase at the node `(i, g)` and the scattering angle position `t` (in table steps),
    /// both linearly interpolated.
    fn phase_at(&self, node: (usize, f64), t: (usize, f64)) -> f64 {
        let (i, g) = node;
        let (j, f) = t;
        let last = self.phase[0].len() - 1;
        let row = |n: usize| (1.0 - f) * self.phase[n][j] + f * self.phase[n][(j + 1).min(last)];
        let next = (i + 1).min(self.nodes_nm.len() - 1);
        (1.0 - g) * row(i) + g * row(next)
    }

    /// Phase `P(nm, theta_deg)` (m⁻¹ sr⁻¹), linearly interpolated in wavelength and angle.
    /// Angles outside the table are clamped to its ends.
    ///
    /// Terms: PH-08-053
    pub fn phase(&self, nm: f64, theta_deg: f64) -> f64 {
        let t = self.angle_position(theta_deg);
        self.phase_at(self.node(nm), t)
    }

    /// Extinction coefficient (m⁻¹) at `nm`.
    pub fn extinction_at(&self, nm: f64) -> f64 {
        let (i, g) = self.node(nm);
        let next = (i + 1).min(self.extinction.len() - 1);
        (1.0 - g) * self.extinction[i] + g * self.extinction[next]
    }

    /// Position of `theta_deg` in table steps, as `(index, fraction)`.
    fn angle_position(&self, theta_deg: f64) -> (usize, f64) {
        let last = self.phase[0].len() - 1;
        let p = ((theta_deg - self.theta_start_deg) / self.theta_step_deg).clamp(0.0, last as f64);
        let j = (p.floor() as usize).min(last.saturating_sub(1));
        (j, p - j as f64)
    }
}

/// Index and fraction of `x` in the increasing grid `nodes`, clamped to its ends.
fn node_weights(nodes: &[f64], x: f64) -> (usize, f64) {
    let last = nodes.len() - 1;
    if x <= nodes[0] {
        return (0, 0.0);
    }
    if x >= nodes[last] {
        return (last, 0.0);
    }
    let i = nodes.partition_point(|&n| n <= x) - 1;
    (i, (x - nodes[i]) / (nodes[i + 1] - nodes[i]))
}

/// Solar-disk directions and their solid-angle weights (`sin θ dθ dφ`, midpoints).
pub fn sun_points(
    sun_dir: Vec3<f64>,
    half_angle: f64,
    rings: usize,
    azimuths: usize,
) -> Vec<(Vec3<f64>, f64)> {
    let s = sun_dir;
    let helper = if s.x.abs() < 0.9 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let t = s.cross(helper).normalized();
    let b = s.cross(t);
    let dtheta = half_angle / rings as f64;
    let dphi = std::f64::consts::TAU / azimuths as f64;
    let mut out = Vec::with_capacity(rings * azimuths);
    for i in 0..rings {
        let theta = (i as f64 + 0.5) * dtheta;
        let (st, ct) = theta.sin_cos();
        for j in 0..azimuths {
            let phi = std::f64::consts::TAU * (j as f64 + 0.5) / azimuths as f64;
            let (sp, cp) = phi.sin_cos();
            let dir = (s * ct + (t * cp + b * sp) * st).normalized();
            out.push((dir, st * dtheta * dphi));
        }
    }
    out
}

/// Camera frame: forward, right and up unit vectors.
#[derive(Debug, Clone, Copy)]
struct Frame {
    forward: Vec3<f64>,
    right: Vec3<f64>,
    up: Vec3<f64>,
}

impl Frame {
    /// Frame looking at the horizontal azimuth of `antisolar` and tilted by `pitch` (rad).
    fn toward(antisolar: Vec3<f64>, pitch: f64) -> Self {
        let h = Vec3::new(antisolar.x, 0.0, antisolar.z).normalized();
        let y = Vec3::new(0.0, 1.0, 0.0);
        let forward = (h * pitch.cos() + y * pitch.sin()).normalized();
        let right = forward.cross(y).normalized();
        let up = right.cross(forward).normalized();
        Frame { forward, right, up }
    }

    /// Unit view direction of pixel `(px, py)` (y down) of the camera.
    fn direction(&self, camera: &Camera, px: usize, py: usize) -> Vec3<f64> {
        let tx = (0.5 * camera.hfov_deg.to_radians()).tan();
        let ty = tx * camera.height as f64 / camera.width as f64;
        let x = (2.0 * (px as f64 + 0.5) / camera.width as f64 - 1.0) * tx;
        let y = (1.0 - 2.0 * (py as f64 + 0.5) / camera.height as f64) * ty;
        (self.forward + self.right * x + self.up * y).normalized()
    }
}

/// The sky sampled on a grid: radiance `I` (W m⁻² sr⁻¹ m⁻¹) for the upper hemisphere, per output
/// wavelength, and the transmittance of the direct sun per wavelength.
///
/// Terms: PH-08-024
#[derive(Debug, Clone, PartialEq)]
pub struct SkyGrid {
    /// Wavelengths (nm).
    pub nm: Vec<f64>,
    /// Number of elevation nodes (0° to 90°).
    pub el_count: usize,
    /// Number of azimuth nodes (0° to 360°, periodic).
    pub az_count: usize,
    /// Radiance, `[wavelength][elevation][azimuth]`, flattened.
    pub values: Vec<f64>,
    /// Transmittance of the direct sun at each wavelength.
    pub sun_transmittance: Vec<f64>,
}

impl SkyGrid {
    /// Number of nodes of the grid in elevation and azimuth.
    fn dims() -> (usize, usize) {
        (
            (90.0 / SKY_EL_STEP_DEG).round() as usize + 1,
            (360.0 / SKY_AZ_STEP_DEG).round() as usize,
        )
    }

    /// Samples the physical sky on the grid for the wavelengths `nm`.
    ///
    /// Terms: PH-08-024
    pub fn sample(physical: &atmos::PhysicalSky, nm: &[f64]) -> Self {
        let (el_count, az_count) = Self::dims();
        let mut values = Vec::with_capacity(nm.len() * el_count * az_count);
        for &l in nm {
            let lambda = Length::new(l * 1e-9);
            for ie in 0..el_count {
                let el = (ie as f64 * SKY_EL_STEP_DEG).to_radians();
                for ia in 0..az_count {
                    let az = (ia as f64 * SKY_AZ_STEP_DEG).to_radians();
                    let d = Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin());
                    values.push(physical.map.radiance_stokes(lambda, d)[0].value());
                }
            }
        }
        let sun_transmittance = nm
            .iter()
            .map(|&l| physical.sun_transmittance.eval(Length::new(l * 1e-9)))
            .collect();
        SkyGrid {
            nm: nm.to_vec(),
            el_count,
            az_count,
            values,
            sun_transmittance,
        }
    }

    /// Radiance of wavelength index `k` in direction `d` (bilinear in elevation and azimuth).
    /// Below the horizon the elevation is clamped to 0.
    pub fn radiance(&self, k: usize, d: Vec3<f64>) -> f64 {
        let el = d.y.clamp(-1.0, 1.0).asin().to_degrees().max(0.0);
        let az = d.z.atan2(d.x).to_degrees().rem_euclid(360.0);
        let pe = (el / SKY_EL_STEP_DEG).min((self.el_count - 1) as f64);
        let ie = (pe.floor() as usize).min(self.el_count - 2);
        let fe = pe - ie as f64;
        let pa = az / SKY_AZ_STEP_DEG;
        let ia = (pa.floor() as usize) % self.az_count;
        let fa = pa - pa.floor();
        let ia1 = (ia + 1) % self.az_count;
        let at = |ie: usize, ia: usize| self.values[(k * self.el_count + ie) * self.az_count + ia];
        (1.0 - fe) * ((1.0 - fa) * at(ie, ia) + fa * at(ie, ia1))
            + fe * ((1.0 - fa) * at(ie + 1, ia) + fa * at(ie + 1, ia1))
    }

    /// Hemispherical irradiance of the sky (W m⁻² m⁻¹) at each wavelength, by the midpoint-free
    /// trapezoid over the grid: `∫ L sin(el) cos(el) d(el) d(az)`.
    pub fn hemispherical_irradiance(&self) -> Vec<f64> {
        let de = SKY_EL_STEP_DEG.to_radians();
        let da = SKY_AZ_STEP_DEG.to_radians();
        (0..self.nm.len())
            .map(|k| {
                let mut sum = 0.0;
                for ie in 0..self.el_count {
                    let el = (ie as f64 * SKY_EL_STEP_DEG).to_radians();
                    let wel = if ie == 0 || ie + 1 == self.el_count {
                        0.5
                    } else {
                        1.0
                    };
                    for ia in 0..self.az_count {
                        let v = self.values[(k * self.el_count + ie) * self.az_count + ia];
                        sum += wel * v * el.sin() * el.cos();
                    }
                }
                sum * de * da
            })
            .collect()
    }

    /// Binary form: magic, the counts, the wavelengths, the transmittances, the values (LE).
    fn to_bytes(&self) -> Vec<u8> {
        let mut out = b"ECHOSKY1".to_vec();
        out.extend_from_slice(&(self.nm.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.el_count as u64).to_le_bytes());
        out.extend_from_slice(&(self.az_count as u64).to_le_bytes());
        for v in self
            .nm
            .iter()
            .chain(&self.sun_transmittance)
            .chain(&self.values)
        {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Parses [`SkyGrid::to_bytes`]; `None` if the bytes do not match the expected size.
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 32 || &bytes[..8] != b"ECHOSKY1" {
            return None;
        }
        let u = |i: usize| {
            u64::from_le_bytes(bytes[8 + 8 * i..16 + 8 * i].try_into().unwrap()) as usize
        };
        let (nk, el_count, az_count) = (u(0), u(1), u(2));
        let count = nk * 2 + nk * el_count * az_count;
        if bytes.len() != 32 + 8 * count {
            return None;
        }
        let f = |i: usize| f64::from_le_bytes(bytes[32 + 8 * i..40 + 8 * i].try_into().unwrap());
        let nm = (0..nk).map(f).collect();
        let sun_transmittance = (0..nk).map(|i| f(nk + i)).collect();
        let values = (0..nk * el_count * az_count)
            .map(|i| f(2 * nk + i))
            .collect();
        Some(SkyGrid {
            nm,
            el_count,
            az_count,
            values,
            sun_transmittance,
        })
    }
}

/// 64-bit FNV-1a digest of byte chunks (each followed by a separator).
fn fnv1a(chunks: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in chunks {
        for &b in chunk.iter().chain(&[0u8]) {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Collects the `*.toml` files under `dir`, sorted by path.
fn toml_files(dir: &Path) -> Result<Vec<PathBuf>, CliError> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let entries =
            fs::read_dir(&d).map_err(|e| CliError(format!("cannot read {}: {e}", d.display())))?;
        for entry in entries {
            let p = entry.map_err(err)?.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "toml") {
                out.push(p);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Cache key of the sky: the version, the scene text, the time and the parameter files.
///
/// Terms: PH-08-024
pub fn sky_cache_key(scene_text: &str, utc: &str, params_dir: &Path) -> Result<u64, CliError> {
    let mut chunks: Vec<Vec<u8>> = vec![
        SKY_CACHE_VERSION.as_bytes().to_vec(),
        scene_text.as_bytes().to_vec(),
        utc.as_bytes().to_vec(),
    ];
    for p in toml_files(params_dir)? {
        chunks.push(p.to_string_lossy().as_bytes().to_vec());
        chunks
            .push(fs::read(&p).map_err(|e| CliError(format!("cannot read {}: {e}", p.display())))?);
    }
    let refs: Vec<&[u8]> = chunks.iter().map(Vec::as_slice).collect();
    Ok(fnv1a(&refs))
}

/// Timing of the parts of a scene build, in seconds (and whether the sky came from the cache).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuildTiming {
    /// Physical sky (table of `trace_sky` runs) and its grid; 0 when read from the cache.
    pub sky_seconds: f64,
    /// Whether the sky grid was read from the cache file.
    pub sky_cached: bool,
    /// Mie phase table of the rain; 0 without rain.
    pub table_seconds: f64,
}

/// Per-wavelength ground reflectance of [`GROUND_SURFACE_ID`] on `nm`.
fn ground_albedo(nm: &[f64]) -> Result<Vec<f64>, CliError> {
    let table = SurfaceTable::load().map_err(|e| CliError(format!("natural surfaces: {e:?}")))?;
    nm.iter()
        .map(|&l| {
            table
                .reflectance(GROUND_SURFACE_ID, Length::new(l * 1e-9))
                .map_err(|e| CliError(format!("ground albedo at {l} nm: {e:?}")))
        })
        .collect()
}

/// Transmittance of the background and the scattered rain, per output wavelength.
pub type RainTerms = (Vec<f64>, Vec<f64>);

/// Everything the per-pixel radiance needs.
pub struct RainScene {
    /// The sky on the grid (background and direct-sun transmittance).
    pub sky: SkyGrid,
    /// Output wavelengths (nm): the sky grid's wavelengths.
    pub out_nm: Vec<f64>,
    /// Mie phase table of the rain (`None` without rain).
    pub table: Option<PhaseTable>,
    /// Solar-disk directions with weights `sun_weight[k][j] = L_sun(λ_k, s_j) ω_j T_atm(λ_k)`.
    sun_dirs: Vec<Vec3<f64>>,
    sun_weight: Vec<Vec<f64>>,
    /// Direct irradiance on a horizontal ground, without rain: `E_dir(λ_k) = Σ_j L_sun ω_j (s_j·y) T`.
    e_dir: Vec<f64>,
    /// Hemispherical sky irradiance on the ground (grid), per wavelength.
    e_sky: Vec<f64>,
    /// Ground reflectance per wavelength.
    pub albedo: Vec<f64>,
    /// Direction of the Sun's centre.
    pub sun_dir: Vec3<f64>,
    /// Sun altitude (deg).
    pub sun_altitude_deg: f64,
    /// Camera.
    pub camera: Camera,
    frame: Frame,
    /// Horizontal forward axis of the camera (the curtain's normal).
    f_h: Vec3<f64>,
    /// The curtain.
    pub curtain: Curtain,
    /// Numerical settings.
    pub numerics: Numerics,
    /// Display white (cd m⁻²).
    pub white_luminance_cd_m2: f64,
}

/// Slab interval `[t0, t1]` of the view ray from the observer at height `h` in direction `d`,
/// cut at the object distance `t_obj` (the ground for rays below the horizon). `None` when the
/// ray misses the curtain.
fn slab_path(
    curtain: &Curtain,
    f_h: Vec3<f64>,
    d: Vec3<f64>,
    h: f64,
    t_obj: f64,
) -> Option<(f64, f64)> {
    let xd = d.dot(f_h);
    if xd <= 1e-9 || curtain.thickness_m <= 0.0 {
        return None;
    }
    let mut t0 = curtain.distance_m / xd;
    let mut t1 = (curtain.distance_m + curtain.thickness_m) / xd;
    // Height limits: 0 <= y <= top along the ray.
    if d.y > 1e-12 {
        t1 = t1.min((curtain.top_m - h) / d.y);
    } else if d.y < -1e-12 {
        t1 = t1.min(h / -d.y);
        t0 = t0.max((h - curtain.top_m) / -d.y);
    } else {
        return None;
    }
    t1 = t1.min(t_obj);
    (t1 > t0).then_some((t0, t1))
}

/// Length of the sun ray from `p` (towards the Sun, direction `s`) inside the curtain.
fn sun_path_length(curtain: &Curtain, f_h: Vec3<f64>, p: Vec3<f64>, s: Vec3<f64>) -> f64 {
    let xp = p.dot(f_h);
    let sx = s.dot(f_h);
    let mut best = f64::INFINITY;
    if sx > 1e-12 {
        best = best.min((curtain.distance_m + curtain.thickness_m - xp) / sx);
    }
    if sx < -1e-12 {
        best = best.min((xp - curtain.distance_m) / -sx);
    }
    if s.y > 1e-12 {
        best = best.min((curtain.top_m - p.y) / s.y);
    }
    if s.y < -1e-12 {
        best = best.min(p.y / -s.y);
    }
    if best.is_finite() { best.max(0.0) } else { 0.0 }
}

impl RainScene {
    /// Single-scattered rain term (W m⁻² sr⁻¹ m⁻¹) and the transmittance of the object seen
    /// behind the curtain, per output wavelength, in direction `d`. `None` when the ray misses the
    /// curtain or there is no rain.
    ///
    /// Terms: PH-08-053
    pub fn rain_terms(&self, d: Vec3<f64>) -> Result<Option<RainTerms>, CliError> {
        let t_obj = if d.y < 0.0 {
            self.camera.observer_height_m / -d.y
        } else {
            f64::INFINITY
        };
        let (Some(table), Some((t0, t1))) = (
            self.table.as_ref(),
            slab_path(
                &self.curtain,
                self.f_h,
                d,
                self.camera.observer_height_m,
                t_obj,
            ),
        ) else {
            return Ok(None);
        };
        let beta: Vec<f64> = self
            .out_nm
            .iter()
            .map(|&nm| table.extinction_at(nm))
            .collect();
        let tau_max = beta.iter().fold(0.0_f64, |a, &b| a.max(b)) * (t1 - t0);
        if tau_max > TAU_LIMIT {
            return Err(CliError(format!(
                "rain curtain optical depth {tau_max:.3} along a view ray exceeds the limit {TAU_LIMIT}"
            )));
        }
        // Scattering angle of each disk point: cos Θ = d · s.
        let theta_pos: Vec<(usize, f64)> = self
            .sun_dirs
            .iter()
            .map(|s| {
                let cos = d.dot(*s).clamp(-1.0, 1.0);
                table.angle_position(cos.acos().to_degrees())
            })
            .collect();
        let samples = self.numerics.path_samples;
        let dt = (t1 - t0) / samples as f64;
        let mut scattered = Vec::with_capacity(self.out_nm.len());
        let mut transmission = Vec::with_capacity(self.out_nm.len());
        let origin = Vec3::new(0.0, self.camera.observer_height_m, 0.0);
        for (k, &nm) in self.out_nm.iter().enumerate() {
            let node = table.node(nm);
            let mut f = 0.0;
            for (j, &tp) in theta_pos.iter().enumerate() {
                f += self.sun_weight[k][j] * table.phase_at(node, tp);
            }
            let mut g = 0.0;
            for m in 0..samples {
                let t = t0 + (m as f64 + 0.5) * dt;
                let p = origin + d * t;
                let to_sun = sun_path_length(&self.curtain, self.f_h, p, self.sun_dir);
                g += dt * (-beta[k] * (t - t0) - beta[k] * to_sun).exp();
            }
            scattered.push(f * g);
            transmission.push((-beta[k] * (t1 - t0)).exp());
        }
        Ok(Some((transmission, scattered)))
    }

    /// Radiance of the object seen in direction `d` before the rain: the sky (above the horizon)
    /// or the ground (below it), per output wavelength.
    fn object_radiance(&self, d: Vec3<f64>) -> Vec<f64> {
        if d.y >= 0.0 {
            return (0..self.out_nm.len())
                .map(|k| self.sky.radiance(k, d))
                .collect();
        }
        // Ground point: the observer's height over the ray's depression.
        let t_g = self.camera.observer_height_m / -d.y;
        let p = Vec3::new(0.0, self.camera.observer_height_m, 0.0) + d * t_g;
        let to_sun = sun_path_length(&self.curtain, self.f_h, p, self.sun_dir);
        let beta: Vec<f64> = match self.table.as_ref() {
            Some(table) => self
                .out_nm
                .iter()
                .map(|&nm| table.extinction_at(nm))
                .collect(),
            None => vec![0.0; self.out_nm.len()],
        };
        (0..self.out_nm.len())
            .map(|k| {
                let direct = self.e_dir[k] * (-beta[k] * to_sun).exp();
                self.albedo[k] / std::f64::consts::PI * (self.e_sky[k] + direct)
            })
            .collect()
    }

    /// Radiance (W m⁻² sr⁻¹ m⁻¹) at each output wavelength, seen in direction `d`: the object
    /// behind the curtain (sky or ground) times the curtain's transmittance, plus the scattered
    /// rain. Without rain this is the object itself, bit for bit.
    ///
    /// Terms: PH-08-053, PH-08-024, PH-08-007
    pub fn radiance(&self, d: Vec3<f64>) -> Result<Vec<f64>, CliError> {
        let object = self.object_radiance(d);
        match self.rain_terms(d)? {
            None => Ok(object),
            Some((transmission, scattered)) => Ok(object
                .iter()
                .zip(transmission.iter().zip(&scattered))
                .map(|(b, (t, s))| b * t + s)
                .collect()),
        }
    }
}

/// Builds the scene: the sky (from the cache file when its key matches, otherwise sampled and
/// written), the solar disk and its transmittance, the ground, the camera, the curtain and the
/// Mie table. A rain rate of zero builds no table.
///
/// `cache` is the cache directory and the key of the sky ([`sky_cache_key`]); `None` samples the
/// sky without a file.
///
/// Terms: PH-08-024, PH-08-087, PH-08-053, PH-08-007
pub fn build_scene(
    params: &ParamSet,
    file: &RainbowFile,
    utc: Option<&str>,
    curtain: Curtain,
    camera: Camera,
    numerics: Numerics,
    cache: Option<(&Path, u64)>,
) -> Result<(RainScene, BuildTiming), CliError> {
    let pt = &file.place_time;
    let refraction = file.atmosphere.refraction;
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
    if sun.altitude_rad <= 0.0 || sun.altitude_rad > 85f64.to_radians() {
        return Err(CliError(format!(
            "the rainbow needs a sun between 0 and 85 degrees of altitude, got {:.2}",
            sun.altitude_rad.to_degrees()
        )));
    }
    if camera.width == 0
        || camera.height == 0
        || !(camera.hfov_deg > 0.0 && camera.hfov_deg < 180.0)
        || camera.observer_height_m <= 0.0
    {
        return Err(CliError(
            "camera needs a size, a field in (0, 180) degrees and a positive height".into(),
        ));
    }
    let constants = PlanckConstants::from_params(params).map_err(err)?;
    let model = SunModel::from_params(params).map_err(err)?;
    let radius = params.get::<Length>("astro.sun.radius").map_err(err)?;
    let half_angle = angular_radius(radius, sun.distance);
    let atm_model = atmos::atmosphere_model(params)?;
    let disk_direction = atmos::sun_disk_direction(&atm_model, &sun, refraction)?;
    let disk = SunDisk::new(model, constants, disk_direction, half_angle);
    let out_nm = atmos::sky_wavelengths_nm();

    // Sky: from the cache, or sampled from the physical sky and written.
    let t_sky = Instant::now();
    let cached = cache.and_then(|(dir, key)| {
        let path = dir.join(format!("sky_{key:016x}.bin"));
        fs::read(&path).ok().and_then(|b| SkyGrid::from_bytes(&b))
    });
    let (sky, sky_cached) = match cached {
        Some(grid) if grid.nm == out_nm => (grid, true),
        _ => {
            let physical =
                atmos::physical_sky(params, &place, &earth, &file.atmosphere, &disk, refraction)?;
            let grid = SkyGrid::sample(&physical, &out_nm);
            if let Some((dir, key)) = cache {
                fs::create_dir_all(dir)
                    .map_err(|e| CliError(format!("cannot create {}: {e}", dir.display())))?;
                let path = dir.join(format!("sky_{key:016x}.bin"));
                fs::write(&path, grid.to_bytes())
                    .map_err(|e| CliError(format!("cannot write {}: {e}", path.display())))?;
            }
            (grid, false)
        }
    };
    let sky_seconds = if sky_cached {
        0.0
    } else {
        t_sky.elapsed().as_secs_f64()
    };

    // Direct sun: radiance of the disk points, times the direct transmittance.
    let points = sun_points(
        disk_direction,
        half_angle,
        numerics.sun_rings,
        numerics.sun_azimuths,
    );
    let sun_dirs: Vec<Vec3<f64>> = points.iter().map(|p| p.0).collect();
    let mut sun_weight = Vec::with_capacity(out_nm.len());
    let mut e_dir = Vec::with_capacity(out_nm.len());
    for (k, &nm) in out_nm.iter().enumerate() {
        let lambda = Length::new(nm * 1e-9);
        let t_atm = sky.sun_transmittance[k];
        let row: Vec<f64> = points
            .iter()
            .map(|(dir, w)| disk.radiance(lambda, *dir).value() * w * t_atm)
            .collect();
        let irradiance: f64 = points
            .iter()
            .zip(&row)
            .map(|((dir, _), r)| r * dir.y.max(0.0))
            .sum();
        e_dir.push(irradiance);
        sun_weight.push(row);
    }
    let e_sky = sky.hemispherical_irradiance();
    let albedo = ground_albedo(&out_nm)?;

    let t_table = Instant::now();
    let table = if curtain.rate_mm_h > 0.0 && curtain.thickness_m > 0.0 {
        let samples = drop_samples(curtain.rate_mm_h, numerics.d_max_mm, numerics.bins)?;
        Some(PhaseTable::build(&samples, &numerics)?)
    } else {
        None
    };
    let table_seconds = if table.is_some() {
        t_table.elapsed().as_secs_f64()
    } else {
        0.0
    };

    let antisolar = -disk_direction;
    let frame = Frame::toward(antisolar, camera.pitch_deg.to_radians());
    let f_h = Vec3::new(frame.forward.x, 0.0, frame.forward.z).normalized();
    let scene = RainScene {
        sky,
        out_nm,
        table,
        sun_dirs,
        sun_weight,
        e_dir,
        e_sky,
        albedo,
        sun_dir: disk_direction,
        sun_altitude_deg: sun.altitude_rad.to_degrees(),
        camera,
        frame,
        f_h,
        curtain,
        numerics,
        white_luminance_cd_m2: file.dome.white_luminance_cd_m2,
    };
    Ok((
        scene,
        BuildTiming {
            sky_seconds,
            sky_cached,
            table_seconds,
        },
    ))
}

/// Linear sRGB from CIE XYZ (D65 matrix, IEC 61966-2-1), as in the dome.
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

/// CIE XYZ (unnormalized, the dome's convention) of a spectral radiance at the sky grid.
pub fn xyz_of(nm: &[f64], radiance: &[f64]) -> [f64; 3] {
    let cmf = cie1931_2deg();
    let mut xyz = [0.0; 3];
    for (&l, &v) in nm.iter().zip(radiance) {
        let c = cmf.eval(Length::new(l * 1e-9));
        for j in 0..3 {
            xyz[j] += LUMINOUS_EFFICACY_LM_PER_W * c[j] * v * WAVELENGTH_STEP_M;
        }
    }
    xyz
}

/// Display colour of a radiance spectrum: sRGB, divided by the display white.
pub fn display_rgb(nm: &[f64], radiance: &[f64], white_cd_m2: f64) -> [u8; 3] {
    let rgb = xyz_to_linear_srgb(xyz_of(nm, radiance));
    std::array::from_fn(|c| {
        let v = (rgb[c] / white_cd_m2).clamp(0.0, 1.0);
        (srgb_encode(v) * 255.0).round() as u8
    })
}

/// The rendered image (8-bit sRGB, row-major, top row first).
pub struct RainbowImage {
    /// Width (pixels).
    pub width: usize,
    /// Height (pixels).
    pub height: usize,
    /// RGB bytes.
    pub rgb: Vec<u8>,
}

/// Renders the scene.
///
/// Terms: PH-08-053, PH-08-024
pub fn render(scene: &RainScene) -> Result<RainbowImage, CliError> {
    let (w, h) = (scene.camera.width, scene.camera.height);
    let rows: Result<Vec<Vec<[u8; 3]>>, CliError> = (0..h)
        .into_par_iter()
        .map(|py| {
            (0..w)
                .map(|px| {
                    let d = scene.frame.direction(&scene.camera, px, py);
                    let l = scene.radiance(d)?;
                    Ok(display_rgb(&scene.out_nm, &l, scene.white_luminance_cd_m2))
                })
                .collect()
        })
        .collect();
    let rgb: Vec<u8> = rows?.into_iter().flatten().flatten().collect();
    Ok(RainbowImage {
        width: w,
        height: h,
        rgb,
    })
}

/// Geometric and tabulated rainbow angles of one channel (antisolar angles, deg).
#[derive(Debug, Clone, PartialEq)]
pub struct Channel {
    /// Wavelength (nm).
    pub nm: f64,
    /// Refractive index of the water at this wavelength.
    pub n: f64,
    /// Antisolar angle of the primary, from the geometric minimum deviation.
    pub primary_geometric_deg: f64,
    /// Antisolar angle of the secondary, from the geometric maximum.
    pub secondary_geometric_deg: f64,
    /// Antisolar angle of the peak of the drop mixture's phase, primary (from the table).
    pub primary_table_deg: Option<f64>,
    /// Same for the secondary.
    pub secondary_table_deg: Option<f64>,
}

/// Rainbow angles of the channels `nms`. The table peaks are searched in the windows of the
/// primary (antisolar 38–46°) and the secondary (50–56°).
pub fn channels(scene: &RainScene, nms: &[f64]) -> Result<Vec<Channel>, CliError> {
    let water = WaterIor::load().map_err(err)?;
    nms.iter()
        .map(|&nm| {
            let n = water
                .refractive_index(
                    Length::new(nm * 1e-9),
                    Temperature::new(WATER_T_K),
                    Density::new(WATER_RHO_KG_M3),
                )
                .map_err(err)?;
            let p = rainbow(n, 1).map_err(|e| CliError(format!("{e:?}")))?;
            let s = rainbow(n, 2).map_err(|e| CliError(format!("{e:?}")))?;
            let peak = |lo: f64, hi: f64| -> Option<f64> {
                let table = scene.table.as_ref()?;
                let mut best = (f64::NAN, f64::NEG_INFINITY);
                let steps = ((hi - lo) / table.theta_step_deg) as usize;
                for k in 0..=steps {
                    let antisolar = lo + table.theta_step_deg * k as f64;
                    let v = table.phase(nm, 180.0 - antisolar);
                    if v > best.1 {
                        best = (antisolar, v);
                    }
                }
                Some(best.0)
            };
            Ok(Channel {
                nm,
                n,
                primary_geometric_deg: 180.0 - p.scattering_angle.to_degrees(),
                secondary_geometric_deg: 180.0 - s.scattering_angle.to_degrees(),
                primary_table_deg: peak(38.0, 46.0),
                secondary_table_deg: peak(50.0, 56.0),
            })
        })
        .collect()
}

/// Colours on the top of the primary arc, at the primary's antisolar angle of each channel:
/// the chromaticity `(x, y)` and the saturation (distance from the equal-energy white) of the
/// scattered rain alone, of the background plus the rain, and of the background alone.
#[derive(Debug, Clone, PartialEq)]
pub struct ArcColour {
    /// Wavelength of the channel (nm).
    pub nm: f64,
    /// Antisolar angle of the arc at this channel (deg).
    pub antisolar_deg: f64,
    /// Rain alone (scattered light, through no background): `(x, y)`.
    pub rain_xy: (f64, f64),
    /// Background plus rain: `(x, y)`.
    pub total_xy: (f64, f64),
    /// Background alone: `(x, y)`.
    pub background_xy: (f64, f64),
    /// Saturation of the rain alone, `sqrt((x - 1/3)² + (y - 1/3)²)`.
    pub rain_saturation: f64,
    /// Saturation of the background plus rain.
    pub total_saturation: f64,
}

/// Chromaticity `(x, y)` of a spectral radiance on the sky grid (XYZ normalised by their sum).
fn xy_of(nm: &[f64], radiance: &[f64]) -> (f64, f64) {
    let [x, y, z] = xyz_of(nm, radiance);
    let sum = x + y + z;
    if sum > 0.0 {
        (x / sum, y / sum)
    } else {
        (1.0 / 3.0, 1.0 / 3.0)
    }
}

fn saturation(xy: (f64, f64)) -> f64 {
    ((xy.0 - 1.0 / 3.0).powi(2) + (xy.1 - 1.0 / 3.0).powi(2)).sqrt()
}

/// Colours of the primary arc at the channels `nms`, in the vertical plane through the antisolar
/// point (the arc's top, at the table's primary antisolar angle of each channel).
///
/// Terms: PH-08-053
pub fn arc_colours(scene: &RainScene, nms: &[f64]) -> Result<Vec<ArcColour>, CliError> {
    let chans = channels(scene, nms)?;
    let antisolar = -scene.sun_dir;
    let up = Vec3::new(0.0, 1.0, 0.0);
    // Unit vector in the vertical plane through the antisolar point, pointing up.
    let perp = (up - antisolar * up.dot(antisolar)).normalized();
    let mut out = Vec::new();
    for c in chans {
        let a_deg = c.primary_table_deg.unwrap_or(c.primary_geometric_deg);
        let a = a_deg.to_radians();
        let d = (antisolar * a.cos() + perp * a.sin()).normalized();
        let total = scene.radiance(d)?;
        let background = scene.object_radiance(d);
        let rain = match scene.rain_terms(d)? {
            Some((_, scattered)) => scattered,
            None => vec![0.0; scene.out_nm.len()],
        };
        let rain_xy = xy_of(&scene.out_nm, &rain);
        let total_xy = xy_of(&scene.out_nm, &total);
        out.push(ArcColour {
            nm: c.nm,
            antisolar_deg: a_deg,
            rain_xy,
            total_xy,
            background_xy: xy_of(&scene.out_nm, &background),
            rain_saturation: saturation(rain_xy),
            total_saturation: saturation(total_xy),
        });
    }
    Ok(out)
}

/// Writes an 8-bit RGB PNG (uncompressed deflate blocks, no filtering).
fn write_png(path: &Path, width: usize, height: usize, rgb: &[u8]) -> Result<(), CliError> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
    }
    let mut raw = Vec::with_capacity(height * (width * 3 + 1));
    for row in rgb.chunks(width * 3) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (i, b) in blocks.iter().enumerate() {
        z.push(u8::from(i + 1 == blocks.len()));
        let len = b.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(b);
    }
    let (mut a, mut bsum) = (1u32, 0u32);
    for &x in &raw {
        a = (a + u32::from(x)) % 65521;
        bsum = (bsum + a) % 65521;
    }
    z.extend_from_slice(&((bsum << 16) | a).to_be_bytes());
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &ihdr);
    chunk(&mut png, b"IDAT", &z);
    chunk(&mut png, b"IEND", &[]);
    fs::write(path, png).map_err(|e| CliError(format!("cannot write {}: {e}", path.display())))
}

/// Summary of a written rainbow image.
#[derive(Debug, Clone, PartialEq)]
pub struct RainbowReport {
    /// Sun altitude (deg).
    pub sun_altitude_deg: f64,
    /// Channel angles (R, G, B).
    pub channels: Vec<Channel>,
    /// Colours on the arc top (R, G, B).
    pub arc: Vec<ArcColour>,
    /// Timing of the build.
    pub timing: BuildTiming,
    /// Seconds to render the image.
    pub render_seconds: f64,
    /// Largest total optical depth of the curtain on the image's view rays.
    pub tau_max_on_image: f64,
    /// Key of the sky cache.
    pub sky_key: u64,
}

/// Renders the rainbow image of `file` into `dir` (`rainbow.png`, `metadata.json`, and the sky
/// cache in `dir/cache`).
///
/// Terms: PH-08-053, PH-08-024, PH-08-007
// The eight inputs are the scene, its text and key, the camera and curtain, and the output: a
// struct would only repeat them.
#[allow(clippy::too_many_arguments)]
pub fn render_rainbow(
    params: &ParamSet,
    file: &RainbowFile,
    scene_text: &str,
    utc: Option<&str>,
    curtain: Curtain,
    camera: Camera,
    params_dir: &Path,
    cache_dir: &Path,
    dir: &Path,
) -> Result<RainbowReport, CliError> {
    fs::create_dir_all(dir)
        .map_err(|e| CliError(format!("cannot create {}: {e}", dir.display())))?;
    let utc_text = utc.unwrap_or(&file.place_time.utc);
    let mut key = sky_cache_key(scene_text, utc_text, params_dir)?;
    for n in params.non_default() {
        // A changed world has its own sky.
        key = fnv1a(&[
            &key.to_le_bytes(),
            n.id.as_bytes(),
            &n.value.to_bits().to_le_bytes(),
        ]);
    }
    let numerics = Numerics::default();
    let (scene, timing) = build_scene(
        params,
        file,
        utc,
        curtain,
        camera,
        numerics,
        Some((cache_dir, key)),
    )?;
    let started = Instant::now();
    let image = render(&scene)?;
    let render_seconds = started.elapsed().as_secs_f64();
    let chans = channels(&scene, &[650.0, 550.0, 450.0])?;
    let arc = arc_colours(&scene, &[650.0, 550.0, 450.0])?;
    write_png(
        &dir.join("rainbow.png"),
        image.width,
        image.height,
        &image.rgb,
    )?;
    let report = RainbowReport {
        sun_altitude_deg: scene.sun_altitude_deg,
        channels: chans,
        arc,
        timing,
        render_seconds,
        tau_max_on_image: tau_on_image(&scene),
        sky_key: key,
    };
    let meta = json!({
        "title": file.meta.title,
        "note": file.meta.note,
        "utc": utc_text,
        "sun_altitude_deg": report.sun_altitude_deg,
        "camera": {"width": camera.width, "height": camera.height, "hfov_deg": camera.hfov_deg,
                   "pitch_deg": camera.pitch_deg, "observer_height_m": camera.observer_height_m,
                   "centre": "antisolar azimuth, tilted up by pitch"},
        "curtain": {"rate_mm_h": curtain.rate_mm_h, "distance_m": curtain.distance_m,
                    "thickness_m": curtain.thickness_m, "top_m": curtain.top_m,
                    "tau_max_on_image": report.tau_max_on_image, "tau_limit": TAU_LIMIT},
        "ground": {"surface": GROUND_SURFACE_ID, "source": "echo_optmat::natural (splib07a, 10 nm)",
                   "lambertian": true},
        "sky": {"key": format!("{key:016x}"), "cache_hit": timing.sky_cached,
                "cache_file": cache_dir.join(format!("sky_{key:016x}.bin")).display().to_string(),
                "grid": {"elevation_step_deg": SKY_EL_STEP_DEG, "azimuth_step_deg": SKY_AZ_STEP_DEG}},
        "drops": {"distribution": "Marshall-Palmer N0 = 8000 m^-3 mm^-1, Lambda = 4.1 R^-0.21 mm^-1 (not verified against the original text)",
                  "d_max_mm": scene.numerics.d_max_mm, "bins": scene.numerics.bins, "phase": "Mie series, exact"},
        "numerics": {"nodes_nm": scene.numerics.nodes_nm, "theta_start_deg": scene.numerics.theta_start_deg,
                     "theta_step_deg": scene.numerics.theta_step_deg, "sun_rings": scene.numerics.sun_rings,
                     "sun_azimuths": scene.numerics.sun_azimuths, "path_samples": scene.numerics.path_samples},
        "display": {"white_luminance_cd_m2": scene.white_luminance_cd_m2, "note": "exposure only"},
        "channels": report.channels.iter().map(|c| json!({
            "nm": c.nm, "n": c.n,
            "primary_geometric_antisolar_deg": c.primary_geometric_deg,
            "secondary_geometric_antisolar_deg": c.secondary_geometric_deg,
            "primary_table_antisolar_deg": c.primary_table_deg,
            "secondary_table_antisolar_deg": c.secondary_table_deg,
        })).collect::<Vec<_>>(),
        "arc_top": report.arc.iter().map(|a| json!({
            "nm": a.nm, "antisolar_deg": a.antisolar_deg,
            "rain_xy": [a.rain_xy.0, a.rain_xy.1], "rain_saturation": a.rain_saturation,
            "total_xy": [a.total_xy.0, a.total_xy.1], "total_saturation": a.total_saturation,
            "background_xy": [a.background_xy.0, a.background_xy.1],
        })).collect::<Vec<_>>(),
        "not_modelled": [
            "oblate raindrops (flattening); the drops are spheres",
            "multiple scattering (the optical depth is limited)",
            "refraction of the view rays through the curtain",
            "rain shadow on the sky light reaching the ground (only the direct sun is shadowed)",
            "the sun path attenuation uses the disk centre",
        ],
        "time_s": {"sky": timing.sky_seconds, "mie_table": timing.table_seconds,
                   "render": report.render_seconds},
    });
    let text = serde_json::to_string_pretty(&meta).map_err(err)?;
    fs::write(dir.join("metadata.json"), text.as_bytes())
        .map_err(|e| CliError(format!("cannot write metadata: {e}")))?;
    Ok(report)
}

/// Largest optical depth of the curtain over the image's view rays (the rays of the four
/// corners and the centre; the path grows with the distance from the centre).
fn tau_on_image(scene: &RainScene) -> f64 {
    let Some(table) = scene.table.as_ref() else {
        return 0.0;
    };
    let beta = table.extinction.iter().fold(0.0_f64, |a, &b| a.max(b));
    let (w, h) = (scene.camera.width, scene.camera.height);
    let mut best = 0.0_f64;
    for &(px, py) in &[
        (0, 0),
        (w - 1, 0),
        (0, h - 1),
        (w - 1, h - 1),
        (w / 2, h / 2),
    ] {
        let d = scene.frame.direction(&scene.camera, px, py);
        let t_obj = if d.y < 0.0 {
            scene.camera.observer_height_m / -d.y
        } else {
            f64::INFINITY
        };
        if let Some((t0, t1)) = slab_path(
            &scene.curtain,
            scene.f_h,
            d,
            scene.camera.observer_height_m,
            t_obj,
        ) {
            best = best.max(beta * (t1 - t0));
        }
    }
    best
}

/// Reads a scene file of the rainbow (the sky dome's file works as is).
pub fn parse_scene(text: &str) -> Result<RainbowFile, CliError> {
    toml::from_str(text).map_err(err)
}
