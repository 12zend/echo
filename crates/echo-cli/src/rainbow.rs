//! Rainbow over a physical sky (T-0227): the sky of a place and a time, seen through a thin curtain
//! of rain in front of the observer, with the primary and the secondary rainbow of the drops.
//!
//! # Model
//!
//! - Background. The physical sky of [`crate::atmos::physical_sky`] (the same table as the sky
//!   dome). No assumed spectrum.
//! - Direct sunlight. The Sun's disk radiance of [`echo_light::integrator::SunDisk`], weighted by
//!   the atmospheric transmittance of the direct sun (`sun_transmittance` of the physical sky).
//! - Rain. Marshall–Palmer drop size distribution `N(D) = N0 exp(−Λ D)` with
//!   `N0 = 8000 m⁻³ mm⁻¹` and `Λ = 4.1 R^(−0.21) mm⁻¹` (`R` in mm h⁻¹). The coefficients are
//!   those of Marshall & Palmer (1948), *J. Meteorol.* 5, 165–166. Status: taken from the widely
//!   cited form, the original text was not checked here (unverified). Diameters are truncated at
//!   `D_max` (default 2 mm).
//! - Single scattering. A slab of rain of thickness `T` at distance `D` from the observer, of top
//!   height `H`, in the direction of the camera's horizontal axis. Along a view ray, the scattered
//!   radiance of each point is `∫ L_sun(ω) P(Θ) exp(−τ_sun) dω`, with `P = Σ N_i dC_i/dΩ` (the
//!   Mie phase of the mixture, `Θ` = angle between the view and the Sun) and the optical depths
//!   along the view and sun paths. Multiple scattering is not included: the total optical depth of
//!   the slab along any view ray must not exceed [`TAU_LIMIT`] (0.3), otherwise the render fails.
//! - Scattering phase. Mie (exact series, [`echo_optmat::droplet_optics::phase`]), not Airy or
//!   geometric optics: the geometric rays of `p = 0` reach only Θ ≤ 83° and of `p = 1, 2` only
//!   Θ ≥ 138° and Θ ≤ 129.5° (see `droplet_optics::geometric`), so the Alexander band
//!   (129.5°–138°) has no geometric ray at all; the Airy tail there is about 3e-7 of the inside
//!   value, while the Mie value is 0.15 (T-0208). The Mie series costs `O(x)` per angle, so the
//!   largest drop radius is set by `D_max` (x ≈ 15 000 at 400 nm for 2 mm).
//! - Sun disk. The phase is averaged over the disk's points (rings × azimuths, solid-angle
//!   weights), so the rainbow is blurred by the solar angular diameter. The attenuation along
//!   the sun path uses the disk centre (its variation over 0.27° is negligible).
//! - Not modelled: oblate raindrops (the flattening changes the brightness at the foot and the top
//!   of the bow), multiple scattering, the ground below the horizon (not drawn), and the
//!   refraction of the rays through the rain.
//!
//! Output (all in `dir`): `rainbow.png` (sRGB, 8 bit) and `metadata.json`. The display mapping
//! (`white_luminance_cd_m2`) is an exposure only; no other adjustment is made.
//!
//! Terms: PH-08-053, PH-08-055, PH-08-112, PH-08-024, PH-08-087

use std::fs;
use std::path::Path;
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
/// Wavelength step of the spectral integrals (m), as in the dome.
const WAVELENGTH_STEP_M: f64 = 10.0e-9;
/// Water temperature and density of the drops (IAPWS R9-97 inputs).
const WATER_T_K: f64 = 293.15;
const WATER_RHO_KG_M3: f64 = 998.2;

/// A scene file of the rainbow: the same sections as the sky dome (`[dome]` gives the size and the
/// display white).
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
/// antisolar point's azimuth and tilted up by `pitch_deg`.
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

/// Solar-disk directions and their solid-angle weights (`sin θ dθ dφ`, midpoints), in the same
/// quadrature as the sky's direct irradiance.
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

/// Everything the per-pixel radiance needs.
pub struct RainScene {
    /// Physical sky (background, direct sun transmittance).
    pub physical: atmos::PhysicalSky,
    /// Wavelengths of the output (nm): the sky table's grid.
    pub out_nm: Vec<f64>,
    /// Mie phase table of the rain (`None` without rain).
    pub table: Option<PhaseTable>,
    /// Solar-disk directions with weights `sun_weight[k][j] = L_sun(λ_k, s_j) ω_j T_atm(λ_k)`.
    sun_dirs: Vec<Vec3<f64>>,
    sun_weight: Vec<Vec<f64>>,
    /// Direction of the Sun's centre.
    pub sun_dir: Vec3<f64>,
    /// Sun altitude (deg).
    pub sun_altitude_deg: f64,
    /// Camera and its frame.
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

/// Transmittance of the background and the scattered rain, per output wavelength.
pub type RainTerms = (Vec<f64>, Vec<f64>);

/// Slab interval `[t0, t1]` of the view ray `d` through the curtain (along the ray from the
/// observer), or `None` when the ray misses it.
fn slab_path(curtain: &Curtain, f_h: Vec3<f64>, d: Vec3<f64>) -> Option<(f64, f64)> {
    let xd = d.dot(f_h);
    if xd <= 1e-9 || d.y <= 1e-9 || curtain.thickness_m <= 0.0 {
        return None;
    }
    let t0 = curtain.distance_m / xd;
    let t1 = ((curtain.distance_m + curtain.thickness_m) / xd).min(curtain.top_m / d.y);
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
    /// Single-scattered rain term (W m⁻² sr⁻¹ m⁻¹) at each output wavelength in direction `d`,
    /// with the background transmittance of the curtain. `None` when the ray misses the curtain
    /// or there is no rain.
    ///
    /// Terms: PH-08-053
    pub fn rain_terms(&self, d: Vec3<f64>) -> Result<Option<RainTerms>, CliError> {
        let (Some(table), Some((t0, t1))) =
            (self.table.as_ref(), slab_path(&self.curtain, self.f_h, d))
        else {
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
        for (k, &nm) in self.out_nm.iter().enumerate() {
            let node = table.node(nm);
            let mut f = 0.0;
            for (j, &tp) in theta_pos.iter().enumerate() {
                f += self.sun_weight[k][j] * table.phase_at(node, tp);
            }
            let mut g = 0.0;
            for m in 0..samples {
                let t = t0 + (m as f64 + 0.5) * dt;
                let p = d * t;
                let to_sun = sun_path_length(&self.curtain, self.f_h, p, self.sun_dir);
                g += dt * (-beta[k] * (t - t0) - beta[k] * to_sun).exp();
            }
            scattered.push(f * g);
            transmission.push((-beta[k] * (t1 - t0)).exp());
        }
        Ok(Some((transmission, scattered)))
    }

    /// Radiance (W m⁻² sr⁻¹ m⁻¹) at each output wavelength, seen in direction `d`: the sky
    /// background behind the curtain plus the single-scattered rain. Without rain this is the
    /// sky background itself, bit for bit.
    ///
    /// Terms: PH-08-053, PH-08-024
    pub fn radiance(&self, d: Vec3<f64>) -> Result<Vec<f64>, CliError> {
        let map = &self.physical.map;
        let background: Vec<f64> = self
            .out_nm
            .iter()
            .map(|&nm| map.radiance_stokes(Length::new(nm * 1e-9), d)[0].value())
            .collect();
        match self.rain_terms(d)? {
            None => Ok(background),
            Some((transmission, scattered)) => Ok(background
                .iter()
                .zip(transmission.iter().zip(&scattered))
                .map(|(b, (t, s))| b * t + s)
                .collect()),
        }
    }
}

/// Builds the scene: the physical sky, the solar disk and its transmittance, the camera, the
/// curtain and the Mie table. A rain rate of zero builds no table.
///
/// Terms: PH-08-024, PH-08-087, PH-08-053
pub fn build_scene(
    params: &ParamSet,
    file: &RainbowFile,
    utc: Option<&str>,
    curtain: Curtain,
    camera: Camera,
    numerics: Numerics,
) -> Result<RainScene, CliError> {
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
    {
        return Err(CliError(
            "camera needs a size and a field in (0, 180) degrees".into(),
        ));
    }
    let constants = PlanckConstants::from_params(params).map_err(err)?;
    let model = SunModel::from_params(params).map_err(err)?;
    let radius = params.get::<Length>("astro.sun.radius").map_err(err)?;
    let half_angle = angular_radius(radius, sun.distance);
    let atm_model = atmos::atmosphere_model(params)?;
    let disk_direction = atmos::sun_disk_direction(&atm_model, &sun, refraction)?;
    let disk = SunDisk::new(model, constants, disk_direction, half_angle);
    let physical =
        atmos::physical_sky(params, &place, &earth, &file.atmosphere, &disk, refraction)?;

    let out_nm = atmos::sky_wavelengths_nm();
    let points = sun_points(
        disk_direction,
        half_angle,
        numerics.sun_rings,
        numerics.sun_azimuths,
    );
    let sun_dirs: Vec<Vec3<f64>> = points.iter().map(|p| p.0).collect();
    let sun_weight: Vec<Vec<f64>> = out_nm
        .iter()
        .map(|&nm| {
            let lambda = Length::new(nm * 1e-9);
            let t_atm = physical.sun_transmittance.eval(lambda);
            points
                .iter()
                .map(|(dir, w)| disk.radiance(lambda, *dir).value() * w * t_atm)
                .collect()
        })
        .collect();

    let table = if curtain.rate_mm_h > 0.0 && curtain.thickness_m > 0.0 {
        let samples = drop_samples(curtain.rate_mm_h, numerics.d_max_mm, numerics.bins)?;
        Some(PhaseTable::build(&samples, &numerics)?)
    } else {
        None
    };
    let antisolar = -disk_direction;
    let frame = Frame::toward(antisolar, camera.pitch_deg.to_radians());
    let f_h = Vec3::new(frame.forward.x, 0.0, frame.forward.z).normalized();
    Ok(RainScene {
        physical,
        out_nm,
        table,
        sun_dirs,
        sun_weight,
        sun_dir: disk_direction,
        sun_altitude_deg: sun.altitude_rad.to_degrees(),
        camera,
        frame,
        f_h,
        curtain,
        numerics,
        white_luminance_cd_m2: file.dome.white_luminance_cd_m2,
    })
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

/// The rendered image (8-bit sRGB, row-major, top row first) and its summary numbers.
pub struct RainbowImage {
    /// Width (pixels).
    pub width: usize,
    /// Height (pixels).
    pub height: usize,
    /// RGB bytes.
    pub rgb: Vec<u8>,
}

/// Renders the scene. Pixels below the horizon are black.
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
                    if d.y <= 0.0 {
                        return Ok([0, 0, 0]);
                    }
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

/// Rainbow angles of the channels `nms` (for the report and tests). The table peaks are searched
/// in the windows of the primary (antisolar 38–46°) and the secondary (50–56°).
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

/// Renders the rainbow image of `file` into `dir` (`rainbow.png`, `metadata.json`).
///
/// Terms: PH-08-053, PH-08-024
pub fn render_rainbow(
    params: &ParamSet,
    file: &RainbowFile,
    utc: Option<&str>,
    curtain: Curtain,
    camera: Camera,
    dir: &Path,
) -> Result<RainbowReport, CliError> {
    let started = Instant::now();
    let numerics = Numerics::default();
    let scene = build_scene(params, file, utc, curtain, camera, numerics)?;
    let built = started.elapsed().as_secs_f64();
    let image = render(&scene)?;
    let rendered = started.elapsed().as_secs_f64() - built;
    let chans = channels(&scene, &[650.0, 550.0, 450.0])?;
    fs::create_dir_all(dir)
        .map_err(|e| CliError(format!("cannot create {}: {e}", dir.display())))?;
    write_png(
        &dir.join("rainbow.png"),
        image.width,
        image.height,
        &image.rgb,
    )?;
    let report = RainbowReport {
        sun_altitude_deg: scene.sun_altitude_deg,
        channels: chans,
        build_seconds: built,
        render_seconds: rendered,
    };
    let meta = json!({
        "title": file.meta.title,
        "note": file.meta.note,
        "utc": utc.unwrap_or(&file.place_time.utc),
        "sun_altitude_deg": report.sun_altitude_deg,
        "camera": {"width": camera.width, "height": camera.height, "hfov_deg": camera.hfov_deg, "pitch_deg": camera.pitch_deg,
                    "centre": "antisolar azimuth, tilted up by pitch"},
        "curtain": {"rate_mm_h": curtain.rate_mm_h, "distance_m": curtain.distance_m, "thickness_m": curtain.thickness_m, "top_m": curtain.top_m},
        "drops": {"distribution": "Marshall-Palmer N0 = 8000 m^-3 mm^-1, Lambda = 4.1 R^-0.21 mm^-1 (unverified source)",
                  "d_max_mm": scene.numerics.d_max_mm, "bins": scene.numerics.bins, "phase": "Mie series, exact"},
        "numerics": {"nodes_nm": scene.numerics.nodes_nm, "theta_start_deg": scene.numerics.theta_start_deg,
                     "theta_step_deg": scene.numerics.theta_step_deg, "sun_rings": scene.numerics.sun_rings,
                     "sun_azimuths": scene.numerics.sun_azimuths, "path_samples": scene.numerics.path_samples},
        "tau_limit": TAU_LIMIT,
        "display": {"white_luminance_cd_m2": scene.white_luminance_cd_m2, "note": "exposure only"},
        "channels": report.channels.iter().map(|c| json!({
            "nm": c.nm, "n": c.n,
            "primary_geometric_antisolar_deg": c.primary_geometric_deg,
            "secondary_geometric_antisolar_deg": c.secondary_geometric_deg,
            "primary_table_antisolar_deg": c.primary_table_deg,
            "secondary_table_antisolar_deg": c.secondary_table_deg,
        })).collect::<Vec<_>>(),
        "not_modelled": [
            "oblate raindrops (flattening); the drops are spheres",
            "multiple scattering (the optical depth is limited)",
            "refraction of the view rays through the curtain",
            "ground below the horizon (black)",
            "the sun path attenuation uses the disk centre",
        ],
        "time_s": {"build": report.build_seconds, "render": report.render_seconds},
    });
    let text = serde_json::to_string_pretty(&meta).map_err(err)?;
    fs::write(dir.join("metadata.json"), text.as_bytes())
        .map_err(|e| CliError(format!("cannot write metadata: {e}")))?;
    Ok(report)
}

/// Summary of a written rainbow image.
#[derive(Debug, Clone, PartialEq)]
pub struct RainbowReport {
    /// Sun altitude (deg).
    pub sun_altitude_deg: f64,
    /// Channel angles (R, G, B).
    pub channels: Vec<Channel>,
    /// Seconds to build the scene (sky, phase table).
    pub build_seconds: f64,
    /// Seconds to render the image.
    pub render_seconds: f64,
}

/// Reads a scene file of the rainbow (the sky dome's file works as is).
pub fn parse_scene(text: &str) -> Result<RainbowFile, CliError> {
    toml::from_str(text).map_err(err)
}
