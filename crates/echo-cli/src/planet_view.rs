//! The planet seen from space (T-0100): a procedural planet, the sea's glint and body, the land,
//! and the atmosphere outside it, drawn from a geostationary-like altitude.
//!
//! # Geometry (planet-fixed frame, metres, sphere of radius `R` from `env.planet.mean_radius`)
//! - The observer is at `(R + h) · n₀`, where `n₀` is the unit vector of the sub-observer point
//!   (`latitude`, `longitude`). The planet is a sphere for the rays; the terrain only decides sea
//!   or land, so the sub-point is also the nadir (a difference of up to 0.2 ° in latitude between
//!   geodetic and geocentric is not modelled).
//! - The Sun's direction is the local direction from [`EarthModel::sun_horizontal`] at the
//!   sub-point, converted to the planet-fixed frame with the local east, north and up vectors.
//! - Each pixel is a pinhole ray; the view path, the atmosphere and the ground reflection are
//!   those of [`echo_light::atmosphere::space::space_radiance`], which adds the air between the
//!   observer and the ground (or the top) to every ray, including the dark side and the limb.
//!
//! # Ground
//! - Sea where the terrain elevation is `≤ 0` ([`SeaMask`], a latitude-longitude grid of the
//!   terrain sampled at cell centres; the mismatch with the terrain itself is reported).
//! - Sea reflection is the sum of two parts, with no double count: the specular glint
//!   ([`echo_optmat::ocean::SeaSurface`], Fresnel reflection with the complex index, which takes
//!   the reflected part of the light) and the body term
//!   ([`echo_optmat::ocean::WaterBody::single_scatter_brdf`], which already holds the transmitted
//!   parts `(1 − R_in)(1 − R_out)` of the flat surface, so the glint's Fresnel reflection and the
//!   body's transmission are complementary).
//! - The glint is sampled from the Cox & Munk slope density with the local upwind frame
//!   (`x` upwind, `y` crosswind, `z` up), mixed with the cosine density. The estimator divides
//!   by the mixture density (one-sample multiple importance sampling).
//! - Land is Lambertian with a constant albedo (`[ground] land_albedo`, no source: a provisional
//!   value recorded as such in the metadata).
//!
//! # Output (all in `dir`)
//! - `planet_preview.ppm`: sRGB preview. Linear sRGB (D65 matrix) of the luminance-weighted
//!   spectrum, divided by the scene's `white_luminance_cd_m2` (a display choice).
//! - `metadata.json`: geometry, the standard errors, the sea fraction, the coastline mismatch,
//!   the parameters in effect and the list of what is not modelled.
//!
//! Terms: PH-08-024, PH-18-054

use std::f64::consts::{PI, TAU};
use std::fs;
use std::path::Path;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::cie::cie1931_2deg;
use echo_core::units::{Length, Power, Pressure, Radiance, Velocity};
use echo_cosmos::earth::EarthModel;
use echo_geo::surface_climate::Irradiance;
use echo_geo::surface_climate::classes::{
    ClassParams, LAPSE_RATE_K_PER_M, PlaceClimate, SECONDS_PER_YEAR, classify, dryness_index,
    potential_evaporation_mm_per_yr,
};
use echo_geo::surface_climate::ebm::{Ebm, EbmParams, ZonalClimate, annual_climatology};
use echo_geo::surface_climate::moisture::{
    MassFlux, MoistureInput, MoistureParams, SolveControl, mass_flux_from_mm_per_yr,
    mm_per_yr_from_mass_flux, provisional_meridional_wind, provisional_zonal_wind,
    solve_steady_budget_2d,
};
use echo_geo::surface_climate::orbit::Orbit;
use echo_geo::field::LongitudeTrig;
use echo_geo::terrain::{TerrainModel, TerrainParams};
use echo_light::atmosphere::space::{ViewPath, space_radiance, view_path};
use echo_light::atmosphere::trace::{GroundReflectance, Lambertian, SkySettings, SunBeam};
use echo_light::integrator::{SunDisk, angular_radius};
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;
use echo_optmat::natural::SurfaceTable;
use echo_optmat::ocean::water_body::WaterBody;
use echo_optmat::ocean::{CoxMunkFit, SeaSurface, ShadowingMode};
use echo_params::ParamSet;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;

use crate::atmos::{self, Place, SpectralAtmosphere};
use crate::config::Meta;
use crate::{CliError, err};

/// A vector in the planet-fixed frame (m or a unit vector).
pub type Vec3f = [f64; 3];

/// Luminous efficacy `K_m` = 683 lm W⁻¹ (CIE 1931 photopic definition).
pub const LUMINOUS_EFFICACY_LM_PER_W: f64 = 683.0;
/// Probability of continuing a path after a sea vertex. A fixed value: the estimator divides by
/// it, so any value in `(0, 1]` is unbiased.
pub const SEA_CONTINUATION_PROBABILITY: f64 = 0.5;
/// Probability of the glint branch in the sampler, and the weight of the glint in the mixture
/// density. Both are `0.5` in the render; the test sets them apart to show the weights matter.
pub const GLINT_BRANCH_PROBABILITY: f64 = 0.5;
/// Water temperature (°C) of the sea body. Pure water (no salinity), at the Segelstein table's
/// temperature; see the report of T-0100.
pub const SEA_TEMPERATURE_C: f64 = 25.0;
/// Factor of the vacuum test: the Rayleigh and ozone cross sections are multiplied by it, which
/// is the surface pressure times this factor for the linear optical depths (see the tests).
pub const VACUUM_PRESSURE_FACTOR: f64 = 1.0e-6;

/// Planet image options (`[view]` of the scene file).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewSection {
    /// Time of the render (UTC, `YYYY-MM-DDTHH:MM:SSZ`).
    pub utc: String,
    /// `TT − UT1` (s). A value for the date from the IERS table is an input (`要確認`).
    pub delta_t_s: f64,
    /// Latitude of the sub-observer point (degrees, north positive).
    pub subpoint_latitude_deg: f64,
    /// Longitude of the sub-observer point (degrees, east positive).
    pub subpoint_longitude_deg: f64,
    /// Altitude of the observer above the sphere (m). Default: the geostationary altitude.
    #[serde(default = "default_altitude_m")]
    pub altitude_m: f64,
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Half-width of the field, as a multiple of the planet's angular radius (`> 1` frames the
    /// whole disk and some of the limb's air).
    pub field_factor: f64,
    /// Spacing of the wavelength nodes (nm). Default 20 nm.
    #[serde(default = "default_wavelength_step_nm")]
    pub wavelength_step_nm: f64,
    /// Luminance (cd m⁻²) that maps to white in the preview. A display choice.
    pub white_luminance_cd_m2: f64,
}

fn default_altitude_m() -> f64 {
    35_786_000.0
}

fn default_wavelength_step_nm() -> f64 {
    20.0
}

/// Atmosphere and the Monte Carlo (`[atmosphere]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanetAtmosphereSection {
    /// Model name. Only `us1976`.
    pub model: String,
    /// Paths per pixel and wavelength.
    pub paths: u64,
    /// Seed of the counter-based generator. Every (pixel, wavelength) gets its own seed.
    pub seed: u64,
}

/// The procedural terrain (`[terrain]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerrainSection {
    /// Seed of the terrain realization.
    pub seed: u64,
    /// Maximum spherical-harmonic degree (160 in the scene).
    pub lmax: usize,
    /// Latitude cells of the sea/land mask.
    pub mask_nlat: usize,
    /// Longitude cells of the sea/land mask.
    pub mask_nlon: usize,
}

/// Surface properties (`[ground]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanetGroundSection {
    /// Wind speed at 12.5 m (m s⁻¹). The explanatory value is 7 m s⁻¹.
    pub wind_speed_m_s: f64,
    /// Azimuth of the wind's upwind direction, from north towards east (degrees).
    pub wind_upwind_azimuth_deg: f64,
    /// Land albedo `A ∈ (0, 1]` (Lambert). A provisional value without a source. Used when
    /// `surface = "uniform"`; ignored by `surface = "climate"`.
    pub land_albedo: f64,
    /// How the land is painted: `uniform` (the single albedo, the default) or `climate` (the
    /// surface classes from the zonal energy balance model and the terrain, T-0237).
    #[serde(default)]
    pub surface: SurfaceKind,
}

/// The land surface model (`[ground] surface`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SurfaceKind {
    /// One Lambert albedo for all land (the T-0100 behaviour, bit-identical).
    #[default]
    Uniform,
    /// Surface classes from the climate and the terrain, with spectral mixing (T-0237).
    Climate,
}

/// A planet scene file (`scenes/planet_from_space.echo.toml`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanetFile {
    /// Title and note.
    #[serde(default)]
    pub meta: Meta,
    /// Observer, time and image.
    pub view: ViewSection,
    /// Atmosphere and sampling.
    pub atmosphere: PlanetAtmosphereSection,
    /// Terrain.
    pub terrain: TerrainSection,
    /// Surface.
    pub ground: PlanetGroundSection,
}

/// Local frame of a sea or land point: `x` upwind, `y` crosswind, `z` the local vertical `n`.
///
/// Terms: PH-08-024
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalFrame {
    /// Local vertical (unit, outward).
    pub n: Vec3f,
    /// Upwind direction on the surface (unit).
    pub u: Vec3f,
    /// Crosswind direction on the surface (unit), `c = n × u`.
    pub c: Vec3f,
}

impl LocalFrame {
    /// Frame at the surface point `point` (any length). The upwind azimuth is measured from the
    /// local north towards the local east. At the poles the north is taken from the `x` axis.
    ///
    /// Terms: PH-08-024
    pub fn at(point: Vec3f, upwind_azimuth_rad: f64) -> Self {
        let n = unit(point);
        let z = [0.0, 0.0, 1.0];
        let mut north = sub(z, scale(n, n[2]));
        if norm(north) < 1e-9 {
            north = sub([1.0, 0.0, 0.0], scale(n, n[0]));
        }
        let north = unit(north);
        let east = cross(north, n);
        let (sa, ca) = upwind_azimuth_rad.sin_cos();
        let u = add(scale(north, ca), scale(east, sa));
        let c = cross(n, u);
        Self { n, u, c }
    }

    /// Components of a world vector in the local frame `(x, y, z) = (u, c, n)`.
    pub fn to_local(&self, v: Vec3f) -> Vec3<f64> {
        Vec3::new(dot(v, self.u), dot(v, self.c), dot(v, self.n))
    }

    /// World vector from local components.
    pub fn to_world(&self, v: Vec3<f64>) -> Vec3f {
        add(
            add(scale(self.u, v.x), scale(self.c, v.y)),
            scale(self.n, v.z),
        )
    }
}

/// The sea at one wavelength: the glint surface, the water body, and the upwind direction.
///
/// Terms: PH-08-024
#[derive(Debug, Clone, Copy)]
pub struct SeaSpec {
    /// Glint: Cox & Munk slopes, Fresnel with the water index, Smith shadowing.
    pub surface: SeaSurface,
    /// Water body at the same wavelength (pure water, [`SEA_TEMPERATURE_C`]).
    pub body: WaterBody,
    /// Upwind azimuth from north toward east (rad).
    pub upwind_azimuth_rad: f64,
}

impl SeaSpec {
    /// Sea at the vacuum wavelength `lambda_m`, wind `wind_m_s` and upwind azimuth.
    ///
    /// Terms: PH-08-024
    pub fn new(lambda_m: f64, wind_m_s: f64, upwind_azimuth_rad: f64) -> Result<Self, CliError> {
        let fit = CoxMunkFit::load().map_err(|e| CliError(format!("cox-munk fit: {e:?}")))?;
        let variance = fit.variance(Velocity::new(wind_m_s));
        let body = WaterBody::pure_water(Length::new(lambda_m), SEA_TEMPERATURE_C)
            .map_err(|e| CliError(format!("water body at {lambda_m} m: {e:?}")))?;
        let surface = SeaSurface::new(variance, body.index(), ShadowingMode::Smith);
        Ok(Self {
            surface,
            body,
            upwind_azimuth_rad,
        })
    }

    /// Sea BRDF `f` (sr⁻¹) for the local directions `wi` (towards the source) and `wo` (towards
    /// the observer): glint plus body. Zero unless both are above the horizon.
    ///
    /// Terms: PH-08-024
    pub fn brdf_local(&self, wi: Vec3<f64>, wo: Vec3<f64>) -> f64 {
        if wi.z <= 0.0 || wo.z <= 0.0 {
            return 0.0;
        }
        let glint = self.surface.brdf(wi, wo).unwrap_or(0.0);
        glint + body_brdf(&self.body, wi, wo)
    }

    /// Mixture density of the sampler for the direction `wi`: `g p_glint + (1 − g) cosθ/π`,
    /// with `g = glint_weight`.
    ///
    /// Terms: PH-08-024
    pub fn pdf_local(&self, wi: Vec3<f64>, wo: Vec3<f64>, glint_weight: f64) -> f64 {
        glint_weight * self.glint_pdf(wi, wo) + (1.0 - glint_weight) * wi.z.max(0.0) / PI
    }

    /// Density of the glint branch for `wi`: `D(h) h_z / (4 wo·h)`, `h = normalize(wi + wo)`.
    ///
    /// Terms: PH-08-024
    pub fn glint_pdf(&self, wi: Vec3<f64>, wo: Vec3<f64>) -> f64 {
        if wi.z <= 0.0 || wo.z <= 0.0 {
            return 0.0;
        }
        let hv = wi + wo;
        if hv.norm() < 1e-12 {
            return 0.0;
        }
        let h = hv.normalized();
        let cos_d = wo.dot(h);
        if h.z <= 0.0 || cos_d <= 0.0 {
            return 0.0;
        }
        self.surface.normal_distribution(h) * h.z / (4.0 * cos_d)
    }

    /// Samples the direction `wi` from `u1`, `u2` in `[0, 1)` with the branch probability
    /// `branch` for the glint, and returns it with the throughput `f cosθ / p_mix(wi)`, where
    /// `p_mix` uses `glint_weight`. Unbiased when `branch == glint_weight`.
    ///
    /// Terms: PH-08-024
    pub fn sample_local(
        &self,
        wo: Vec3<f64>,
        u1: f64,
        u2: f64,
        branch: f64,
        glint_weight: f64,
    ) -> (Vec3<f64>, f64) {
        let var = self.surface.slopes().variances();
        let wi = if u1 < branch {
            // Box–Muller: a standard 2-D normal (X, Y), slopes (σ_u X, σ_c Y).
            let a = (u1 / branch).max(1e-300);
            let r = (-2.0 * a.ln()).sqrt();
            let (sb, cb) = (TAU * u2).sin_cos();
            let zx = var.upwind.sqrt() * r * cb;
            let zy = var.crosswind.sqrt() * r * sb;
            let h = Vec3::new(-zx, -zy, 1.0).normalized();
            let cos_d = wo.dot(h);
            if cos_d <= 0.0 {
                // The facet reflects the light below the horizon: no contribution. The direction
                // is still a unit vector (the local vertical), as the path tracer normalizes it.
                return (Vec3::new(0.0, 0.0, 1.0), 0.0);
            }
            h * (2.0 * cos_d) - wo
        } else {
            // Cosine-weighted direction.
            let a = ((u1 - branch) / (1.0 - branch)).clamp(0.0, 1.0 - f64::EPSILON);
            let r = a.sqrt();
            let (sp, cp) = (TAU * u2).sin_cos();
            Vec3::new(r * cp, r * sp, (1.0 - a).sqrt())
        };
        if wi.z <= 0.0 {
            return (wi, 0.0);
        }
        let p = self.pdf_local(wi, wo, glint_weight);
        if p <= 0.0 {
            return (wi, 0.0);
        }
        (wi, self.brdf_local(wi, wo) * wi.z / p)
    }
}

/// Body BRDF of the water in the local frame. The body's single-scattering BRDF is written with
/// the sun in the `x z` plane (azimuth 0), so the view is turned by `−φ_i` first.
///
/// Terms: PH-08-024
pub fn body_brdf(body: &WaterBody, wi: Vec3<f64>, wo: Vec3<f64>) -> f64 {
    if wi.z <= 0.0 || wo.z <= 0.0 {
        return 0.0;
    }
    let theta = wi.z.clamp(-1.0, 1.0).acos();
    let phi = wi.y.atan2(wi.x);
    let (s, c) = phi.sin_cos();
    let view = Vec3::new(wo.x * c + wo.y * s, -wo.x * s + wo.y * c, wo.z);
    body.single_scatter_brdf(theta, view).unwrap_or(0.0)
}

/// Sea or land, and the sea mask that decides which.
///
/// Terms: PH-08-024
#[derive(Debug, Clone, Copy)]
pub enum Coverage<'a> {
    /// The terrain mask.
    Map(&'a SeaMask),
    /// Every point is sea (`true`) or land (`false`). Used by the tests.
    Uniform(bool),
}

impl Coverage<'_> {
    /// `true` if the unit vector `dir` is sea.
    pub fn is_sea(&self, dir: Vec3f) -> bool {
        match self {
            Coverage::Map(mask) => mask.lookup(dir),
            Coverage::Uniform(sea) => *sea,
        }
    }
}

/// A planet surface at one wavelength: sea (glint and body) or Lambertian land.
///
/// Terms: PH-08-024
#[derive(Debug, Clone, Copy)]
pub struct PlanetGround<'a> {
    /// Where the sea is.
    pub coverage: Coverage<'a>,
    /// The sea at this wavelength.
    pub sea: SeaSpec,
    /// Land albedo.
    pub land_albedo: f64,
}

impl GroundReflectance for PlanetGround<'_> {
    fn brdf(&self, point: Vec3f, to_source: Vec3f, to_observer: Vec3f) -> f64 {
        if !self.coverage.is_sea(unit(point)) {
            return self.land_albedo / PI;
        }
        let frame = LocalFrame::at(point, self.sea.upwind_azimuth_rad);
        self.sea
            .brdf_local(frame.to_local(to_source), frame.to_local(to_observer))
    }

    fn continuation_probability(&self, point: Vec3f, _to_observer: Vec3f) -> f64 {
        if self.coverage.is_sea(unit(point)) {
            SEA_CONTINUATION_PROBABILITY
        } else {
            self.land_albedo
        }
    }

    fn sample(&self, point: Vec3f, to_observer: Vec3f, u1: f64, u2: f64) -> (Vec3f, f64) {
        if !self.coverage.is_sea(unit(point)) {
            return Lambertian {
                albedo: self.land_albedo,
            }
            .sample(point, to_observer, u1, u2);
        }
        let frame = LocalFrame::at(point, self.sea.upwind_azimuth_rad);
        let wo = frame.to_local(to_observer);
        let (wi, throughput) = self.sea.sample_local(
            wo,
            u1,
            u2,
            GLINT_BRANCH_PROBABILITY,
            GLINT_BRANCH_PROBABILITY,
        );
        (frame.to_world(wi), throughput)
    }
}

/// A planet surface at one wavelength: the sea of [`PlanetGround`], and on land either its
/// uniform albedo (`land` is `None`) or the spectral albedo map of the climate surface (T-0237).
///
/// Terms: PH-08-007, PH-09-035
#[derive(Clone, Copy)]
pub struct SurfaceGround<'a> {
    /// Sea and the uniform land.
    pub ground: PlanetGround<'a>,
    /// The climate land map and the wavelength index into it.
    pub land: Option<(&'a LandAlbedoMap, usize)>,
}

impl SurfaceGround<'_> {
    /// Land albedo at `dir` if the climate map is in use and the point is land.
    fn climate_land_albedo(&self, point: Vec3f) -> Option<f64> {
        let (map, k) = self.land?;
        let dir = unit(point);
        if self.ground.coverage.is_sea(dir) {
            return None;
        }
        Some(map.albedo(dir, k))
    }
}

impl GroundReflectance for SurfaceGround<'_> {
    fn brdf(&self, point: Vec3f, to_source: Vec3f, to_observer: Vec3f) -> f64 {
        match self.climate_land_albedo(point) {
            Some(a) => a / PI,
            None => self.ground.brdf(point, to_source, to_observer),
        }
    }

    fn continuation_probability(&self, point: Vec3f, to_observer: Vec3f) -> f64 {
        match self.climate_land_albedo(point) {
            Some(a) => a.max(1e-6),
            None => self.ground.continuation_probability(point, to_observer),
        }
    }

    fn sample(&self, point: Vec3f, to_observer: Vec3f, u1: f64, u2: f64) -> (Vec3f, f64) {
        match self.climate_land_albedo(point) {
            Some(a) => Lambertian { albedo: a }.sample(point, to_observer, u1, u2),
            None => self.ground.sample(point, to_observer, u1, u2),
        }
    }
}

/// Sea/land mask of the terrain: `true` where the elevation is `≤ 0`, on a latitude–longitude
/// grid whose cells are looked up at the point.
///
/// Terms: PH-18-054
#[derive(Debug, Clone, PartialEq)]
pub struct SeaMask {
    nlat: usize,
    nlon: usize,
    sea: Vec<bool>,
}

impl SeaMask {
    /// Builds the mask by evaluating the terrain at the cell centres (in parallel).
    ///
    /// Terms: PH-18-054
    pub fn from_terrain(terrain: &TerrainModel, nlat: usize, nlon: usize) -> Self {
        let lons: Vec<f64> = (0..nlon)
            .map(|j| -PI + (j as f64 + 0.5) * TAU / nlon as f64)
            .collect();
        let trig = LongitudeTrig::new(terrain.field().lmax(), &lons);
        let rows: Vec<Vec<bool>> = (0..nlat)
            .into_par_iter()
            .map(|i| {
                let lat = -0.5 * PI + (i as f64 + 0.5) * PI / nlat as f64;
                let (sin_lat, cos_lat) = lat.sin_cos();
                let mut p_scratch = Vec::new();
                let mut field_scratch = vec![0.0; nlon];
                let mut elev = vec![0.0; nlon];
                terrain.elevations_ring_with_trig(
                    sin_lat,
                    cos_lat,
                    &trig,
                    &mut p_scratch,
                    &mut field_scratch,
                    &mut elev,
                );
                let mut row = Vec::with_capacity(nlon);
                for (j, &h) in elev.iter().enumerate() {
                    if h.abs() < 1e-6 {
                        row.push(terrain.elevation(from_lat_lon(lat, lons[j])).value() <= 0.0);
                    } else {
                        row.push(h <= 0.0);
                    }
                }
                row
            })
            .collect();
        let mut sea = Vec::with_capacity(nlat * nlon);
        for row in rows {
            sea.extend_from_slice(&row);
        }
        Self { nlat, nlon, sea }
    }

    /// Sea (`true`) or land at the unit vector `dir`, the value of the cell that contains it.
    pub fn lookup(&self, dir: Vec3f) -> bool {
        let (lat, lon) = to_lat_lon(dir);
        let i = ((lat + 0.5 * PI) / PI * self.nlat as f64).floor();
        let j = ((lon + PI) / TAU * self.nlon as f64).floor();
        let i = (i.max(0.0) as usize).min(self.nlat - 1);
        let j = (j.max(0.0) as usize).min(self.nlon - 1);
        self.sea[i * self.nlon + j]
    }

    /// Sea fraction of the sphere, with the cell areas `cos(lat)` as weights.
    pub fn sea_area_fraction(&self) -> f64 {
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..self.nlat {
            let lat = -0.5 * PI + (i as f64 + 0.5) * PI / self.nlat as f64;
            let w = lat.cos();
            for j in 0..self.nlon {
                den += w;
                if self.sea[i * self.nlon + j] {
                    num += w;
                }
            }
        }
        num / den
    }

    /// Fraction of `samples` random directions (from `seed`) where the mask and the terrain
    /// disagree. This is the coastline error of the grid, reported in the metadata.
    pub fn mismatch_fraction(&self, terrain: &TerrainModel, samples: u32, seed: u64) -> f64 {
        let rng = Rng::new(seed, 0);
        let mismatches: usize = (0..samples)
            .into_par_iter()
            .map(|p| {
                let u = rng.uniform_f64(p, 0, 0);
                let v = rng.uniform_f64(p, 1, 0);
                let z = 2.0 * u - 1.0;
                let phi = TAU * v;
                let r = (1.0 - z * z).max(0.0).sqrt();
                let dir = [r * phi.cos(), r * phi.sin(), z];
                let direct = terrain.elevation(dir).value() <= 0.0;
                usize::from(direct != self.lookup(dir))
            })
            .sum();
        mismatches as f64 / f64::from(samples)
    }
}

/// Pinhole camera on the sub-observer side, north up, east to the right when seen from outside.
///
/// Terms: PH-18-054
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// Observer position (m, planet-fixed).
    pub observer: Vec3f,
    /// Unit view direction (towards the planet's centre).
    pub forward: Vec3f,
    /// Image right (unit).
    pub right: Vec3f,
    /// Image up (unit).
    pub up: Vec3f,
    /// Tangent of the half-field on the shorter side.
    pub tan_half: f64,
    /// Width and height in pixels.
    pub width: usize,
    /// See [`Camera::width`].
    pub height: usize,
}

impl Camera {
    /// Camera above the sub-observer unit vector `nadir`, at radius `radius + altitude`, with the
    /// half-field `field_factor` times the planet's angular radius.
    ///
    /// Terms: PH-18-054
    pub fn new(
        nadir: Vec3f,
        radius: f64,
        altitude: f64,
        field_factor: f64,
        width: usize,
        height: usize,
    ) -> Self {
        let nadir = unit(nadir);
        let observer = scale(nadir, radius + altitude);
        let forward = scale(nadir, -1.0);
        let right = unit(cross(forward, [0.0, 0.0, 1.0]));
        let up = cross(right, forward);
        let alpha = (radius / (radius + altitude)).asin();
        Self {
            observer,
            forward,
            right,
            up,
            tan_half: (field_factor * alpha).tan(),
            width,
            height,
        }
    }

    /// Half of the shorter side (pixels): the scale of the field.
    fn half_px(&self) -> f64 {
        self.width.min(self.height) as f64 * 0.5
    }

    /// Unit direction from the observer through the centre of pixel `(px, py)`.
    pub fn ray_direction(&self, px: usize, py: usize) -> Vec3f {
        let half = self.half_px();
        let x = (px as f64 + 0.5 - self.width as f64 * 0.5) / half;
        let y = (self.height as f64 * 0.5 - (py as f64 + 0.5)) / half;
        unit(add(
            self.forward,
            scale(add(scale(self.right, x), scale(self.up, y)), self.tan_half),
        ))
    }

    /// Continuous pixel coordinates `(x, y)` of a point: the pixel that contains it is
    /// `(floor(x), floor(y))`. `None` if the point is behind the camera.
    pub fn project(&self, point: Vec3f) -> Option<(f64, f64)> {
        let d = unit(sub(point, self.observer));
        let along = dot(d, self.forward);
        if along <= 0.0 {
            return None;
        }
        let x = dot(d, self.right) / along / self.tan_half;
        let y = dot(d, self.up) / along / self.tan_half;
        let half = self.half_px();
        Some((
            self.width as f64 * 0.5 + x * half,
            self.height as f64 * 0.5 - y * half,
        ))
    }
}

/// Wavelength nodes of the render (nm): from 400 to 700 with the given step.
pub fn wavelength_nodes_nm(step_nm: f64) -> Vec<f64> {
    let n = (300.0 / step_nm).round() as usize;
    (0..=n).map(|k| 400.0 + k as f64 * step_nm).collect()
}

/// Unit vector of the sub-observer point `(lat, lon)` (rad) in the planet-fixed frame.
pub fn from_lat_lon(lat: f64, lon: f64) -> Vec3f {
    let (sl, cl) = lat.sin_cos();
    let (so, co) = lon.sin_cos();
    [cl * co, cl * so, sl]
}

/// `(lat, lon)` (rad) of a unit vector.
pub fn to_lat_lon(dir: Vec3f) -> (f64, f64) {
    let u = unit(dir);
    (u[2].clamp(-1.0, 1.0).asin(), u[1].atan2(u[0]))
}

/// Planet-fixed unit vector of an observer's altitude `alt` and compass azimuth `az` (rad, from
/// north towards east) at the sub-point `(lat, lon)`, with the local up, east and north.
///
/// Terms: PH-18-054
pub fn enu_to_fixed(lat: f64, lon: f64, alt: f64, az: f64) -> Vec3f {
    let up = from_lat_lon(lat, lon);
    let (sl, cl) = lat.sin_cos();
    let (so, co) = lon.sin_cos();
    let east = [-so, co, 0.0];
    let north = [-sl * co, -sl * so, cl];
    let (sa, ca) = alt.sin_cos();
    let (sz, cz) = az.sin_cos();
    let horizontal = add(scale(north, cz), scale(east, sz));
    add(scale(horizontal, ca), scale(up, sa))
}

/// Splits a seed into an independent one for index `index` (a 64-bit mix).
fn mix_seed(seed: u64, index: u64) -> u64 {
    let mut z = seed.wrapping_add(index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Result of a planet render.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanetReport {
    /// Sun direction in the planet-fixed frame.
    pub sun_fixed: Vec3f,
    /// Phase angle at the planet's centre (sun, planet, observer) (rad).
    pub phase_angle_rad: f64,
    /// Angular radius of the planet seen from the observer (rad).
    pub planet_angular_radius_rad: f64,
    /// Pixels whose ray meets the ground.
    pub ground_pixels: usize,
    /// Pixels whose ray leaves through the top of the atmosphere.
    pub escape_pixels: usize,
    /// Pixels whose ray misses the atmosphere (zero radiance).
    pub missing_pixels: usize,
    /// Median relative standard error of the luminance over the non-zero pixels.
    pub median_relative_error: f64,
    /// Largest relative standard error over the non-zero pixels.
    pub max_relative_error: f64,
    /// Fraction of the sphere (area-weighted) that is sea in the mask.
    pub sea_fraction: f64,
    /// Fraction of random directions where the mask disagrees with the terrain.
    pub coastline_mismatch: f64,
    /// Wavelength nodes (nm).
    pub wavelengths_nm: Vec<f64>,
    /// The 8-bit sRGB preview, in raster order (row by row from the top).
    pub pixels: Vec<[u8; 3]>,
}

/// Everything a pixel needs, shared by the threads.
struct Context<'a> {
    camera: Camera,
    observer_len: [Length; 3],
    atmospheres: Vec<SpectralAtmosphere>,
    grounds: Vec<SurfaceGround<'a>>,
    sun_beam: Vec<SunBeam>,
    solar_irradiance: Vec<f64>,
    cmf: Vec<[f64; 3]>,
    weight_nm: f64,
    paths: u64,
    seed: u64,
}

/// Luminance-weighted XYZ and its standard error of one pixel, with the classification of its ray.
fn pixel(ctx: &Context<'_>, px: usize, py: usize) -> ([f64; 3], f64, u8) {
    let dir = ctx.camera.ray_direction(px, py);
    let propagation = scale(dir, -1.0);
    let class = match view_path(
        &ctx.atmospheres[0].atmosphere,
        ctx.observer_len,
        propagation,
    ) {
        ViewPath::MissesAtmosphere => 2,
        ViewPath::Ground { .. } => 0,
        ViewPath::Escape { .. } => 1,
    };
    if class == 2 {
        return ([0.0; 3], 0.0, class);
    }
    let pixel_index = (py * ctx.camera.width + px) as u64;
    let nl = ctx.atmospheres.len() as u64;
    let mut xyz = [0.0f64; 3];
    let mut var_y = 0.0;
    for k in 0..ctx.atmospheres.len() {
        let settings = SkySettings {
            ground_albedo: 0.0,
            king: ctx.atmospheres[k].king,
            polarized: true,
            paths: ctx.paths,
            seed: mix_seed(ctx.seed, pixel_index * nl + k as u64),
            max_scatterings: None,
        };
        let est = space_radiance(
            &ctx.atmospheres[k].atmosphere,
            &ctx.sun_beam[k],
            ctx.observer_len,
            propagation,
            &settings,
            &ctx.grounds[k],
        );
        let radiance = ctx.solar_irradiance[k] * est.stokes[0];
        let sigma = ctx.solar_irradiance[k] * est.std_error[0];
        for (x, c) in xyz.iter_mut().zip(ctx.cmf[k]) {
            *x += LUMINOUS_EFFICACY_LM_PER_W * c * radiance * ctx.weight_nm;
        }
        var_y += (LUMINOUS_EFFICACY_LM_PER_W * ctx.cmf[k][1] * sigma * ctx.weight_nm).powi(2);
    }
    (xyz, var_y.sqrt(), class)
}

/// Linear sRGB from CIE XYZ (D65 matrix, IEC 61966-2-1). No chromatic adaptation.
pub fn xyz_to_linear_srgb(xyz: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = xyz;
    [
        3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z,
        -0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z,
        0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z,
    ]
}

/// sRGB transfer function (IEC 61966-2-1).
pub fn srgb_encode(v: f64) -> f64 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Renders the planet from the scene and writes the preview and the metadata to `dir`.
///
/// `utc`, when given, replaces the scene's time.
///
/// Terms: PH-08-024, PH-18-054
pub fn render_planet_view(
    params: &ParamSet,
    file: &PlanetFile,
    utc: Option<&str>,
    dir: &Path,
) -> Result<PlanetReport, CliError> {
    let v = &file.view;
    let utc_text = utc.unwrap_or(&v.utc);
    let (w, h) = (v.width, v.height);
    if w == 0 || h == 0 || v.white_luminance_cd_m2 <= 0.0 || v.field_factor <= 1.0 {
        return Err(CliError(
            "planet size, white luminance must be positive and the field factor above 1".into(),
        ));
    }
    if file.atmosphere.model != "us1976" {
        return Err(CliError(format!(
            "unknown atmosphere model: {} (only us1976)",
            file.atmosphere.model
        )));
    }
    if !(file.ground.land_albedo > 0.0 && file.ground.land_albedo <= 1.0) {
        return Err(CliError("land albedo must be in (0, 1]".into()));
    }
    let place = Place {
        latitude_deg: v.subpoint_latitude_deg,
        longitude_east_deg: v.subpoint_longitude_deg,
        height_m: 0.0,
        utc_seconds_j2000: atmos::parse_utc(utc_text)?,
        delta_t_s: v.delta_t_s,
        north_azimuth_deg: 0.0,
    };
    let (lat, lon) = (
        v.subpoint_latitude_deg.to_radians(),
        v.subpoint_longitude_deg.to_radians(),
    );
    let earth = EarthModel::from_params(params).map_err(err)?;
    let sun = atmos::sun_geometry(&place, &earth)?;
    let sun_fixed = enu_to_fixed(lat, lon, sun.altitude_rad, sun.compass_azimuth_rad);

    let model = atmos::atmosphere_model(params)?;
    let radius = model.radius_m;
    let nm = wavelength_nodes_nm(v.wavelength_step_nm);
    let atmospheres: Vec<SpectralAtmosphere> = nm
        .iter()
        .map(|&x| atmos::spectral_atmosphere(&model, x * 1e-9))
        .collect::<Result<_, _>>()?;
    let r_sun = params.get::<Length>("astro.sun.radius").map_err(err)?;
    let disk = SunDisk::new(
        SunModel::from_params(params).map_err(err)?,
        PlanckConstants::from_params(params).map_err(err)?,
        Vec3::new(sun_fixed[0], sun_fixed[1], sun_fixed[2]),
        angular_radius(r_sun, sun.distance),
    );
    let solar_irradiance = atmos::solar_normal_irradiance(&disk, &nm);

    let terrain = TerrainModel::new(
        file.terrain.seed,
        file.terrain.lmax,
        &TerrainParams::earth(),
    );
    let mask = SeaMask::from_terrain(&terrain, file.terrain.mask_nlat, file.terrain.mask_nlon);
    let upwind = file.ground.wind_upwind_azimuth_deg.to_radians();
    let climate_land = match file.ground.surface {
        SurfaceKind::Uniform => None,
        SurfaceKind::Climate => Some(build_climate_land(
            params,
            &mask,
            &terrain,
            &nm,
            file.terrain.seed,
            year_fraction_from_perihelion(place.utc_seconds_j2000),
        )?),
    };
    let grounds: Vec<SurfaceGround<'_>> = atmospheres
        .iter()
        .enumerate()
        .map(|(k, s)| {
            Ok(SurfaceGround {
                ground: PlanetGround {
                    coverage: Coverage::Map(&mask),
                    sea: SeaSpec::new(s.lambda_m, file.ground.wind_speed_m_s, upwind)?,
                    land_albedo: file.ground.land_albedo,
                },
                land: climate_land.as_ref().map(|c| (&c.map, k)),
            })
        })
        .collect::<Result<_, CliError>>()?;
    let sun_beam: Vec<SunBeam> = atmospheres
        .iter()
        .map(|_| SunBeam {
            propagation: scale(sun_fixed, -1.0),
            flux: Radiance::new(1.0),
        })
        .collect();

    let cmf = cie1931_2deg();
    let cmf_w: Vec<[f64; 3]> = nm
        .iter()
        .map(|&x| cmf.eval(Length::new(x * 1e-9)))
        .collect();
    let camera = Camera::new(
        from_lat_lon(lat, lon),
        radius,
        v.altitude_m,
        v.field_factor,
        w,
        h,
    );
    let ctx = Context {
        camera,
        observer_len: to_len(camera.observer),
        atmospheres,
        grounds,
        sun_beam,
        solar_irradiance,
        cmf: cmf_w,
        weight_nm: v.wavelength_step_nm * 1e-9,
        paths: file.atmosphere.paths,
        seed: file.atmosphere.seed,
    };
    let results: Vec<([f64; 3], f64, u8)> = (0..w * h)
        .into_par_iter()
        .map(|k| pixel(&ctx, k % w, k / w))
        .collect();

    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    let mut rel: Vec<f64> = Vec::new();
    let (mut ground_px, mut escape_px, mut missing_px) = (0usize, 0usize, 0usize);
    let mut bytes: Vec<[u8; 3]> = Vec::with_capacity(w * h);
    for (xyz, sigma_y, class) in &results {
        match class {
            0 => ground_px += 1,
            1 => escape_px += 1,
            _ => missing_px += 1,
        }
        let rgb = xyz_to_linear_srgb(*xyz);
        let encoded: [u8; 3] = std::array::from_fn(|c| {
            let val = (rgb[c] / v.white_luminance_cd_m2).clamp(0.0, 1.0);
            (srgb_encode(val) * 255.0).round() as u8
        });
        ppm.extend_from_slice(&encoded);
        bytes.push(encoded);
        if xyz[1] > 0.0 {
            rel.push(sigma_y / xyz[1]);
        }
    }
    rel.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = rel.get(rel.len() / 2).copied().unwrap_or(0.0);
    let max = rel.last().copied().unwrap_or(0.0);

    let sea_fraction = mask.sea_area_fraction();
    let coastline = mask.mismatch_fraction(&terrain, 20_000, file.terrain.seed);
    let phase = dot(unit(sun_fixed), unit(camera.observer))
        .clamp(-1.0, 1.0)
        .acos();
    let report = PlanetReport {
        sun_fixed,
        phase_angle_rad: phase,
        planet_angular_radius_rad: (radius / (radius + v.altitude_m)).asin(),
        ground_pixels: ground_px,
        escape_pixels: escape_px,
        missing_pixels: missing_px,
        median_relative_error: median,
        max_relative_error: max,
        sea_fraction,
        coastline_mismatch: coastline,
        wavelengths_nm: nm.clone(),
        pixels: bytes,
    };

    fs::create_dir_all(dir)
        .map_err(|e| CliError(format!("cannot create {}: {e}", dir.display())))?;
    write(dir.join("planet_preview.ppm"), &ppm)?;
    let meta = json!({
        "title": file.meta.title,
        "note": file.meta.note,
        "utc": utc_text,
        "size": [w, h],
        "field_factor": v.field_factor,
        "preview": {
            "white_luminance_cd_m2": v.white_luminance_cd_m2,
            "note": "non-physical display mapping: linear sRGB (D65 matrix) / white, clipped, sRGB transfer",
        },
        "geometry": {
            "subpoint_latitude_deg": v.subpoint_latitude_deg,
            "subpoint_longitude_deg": v.subpoint_longitude_deg,
            "altitude_m": v.altitude_m,
            "sun_fixed_unit": report.sun_fixed,
            "phase_angle_deg": report.phase_angle_rad.to_degrees(),
            "planet_angular_radius_deg": report.planet_angular_radius_rad.to_degrees(),
            "sun_distance_au": sun.distance.value() / AU_M,
            "delta_t_s": v.delta_t_s,
        },
        "pixels": {
            "ground": ground_px,
            "escape_top": escape_px,
            "missing_atmosphere": missing_px,
        },
        "monte_carlo": {
            "paths_per_pixel_and_wavelength": file.atmosphere.paths,
            "seed": file.atmosphere.seed,
            "median_relative_standard_error_luminance": median,
            "max_relative_standard_error_luminance": max,
        },
        "wavelengths_nm": nm,
        "ground": {
            "wind_speed_m_s": file.ground.wind_speed_m_s,
            "wind_upwind_azimuth_deg": file.ground.wind_upwind_azimuth_deg,
            "sea_temperature_c": SEA_TEMPERATURE_C,
            "sea_body": "pure water (salinity 0): Segelstein absorption table and β(90°) of the density fluctuation (T-0097)",
            "glint_branch_probability": GLINT_BRANCH_PROBABILITY,
            "sea_continuation_probability": SEA_CONTINUATION_PROBABILITY,
            "surface": match file.ground.surface {
                SurfaceKind::Uniform => "uniform",
                SurfaceKind::Climate => "climate",
            },
            "land_albedo": file.ground.land_albedo,
            "land_albedo_source": match file.ground.surface {
                SurfaceKind::Uniform => "provisional, no source (recorded as an assumption)",
                SurfaceKind::Climate => "not used: the land albedo comes from the climate surface map",
            },
            "climate": climate_land.as_ref().map(|c| c.summary.clone()),
            "sea_area_fraction_mask": sea_fraction,
            "mask_grid": [file.terrain.mask_nlat, file.terrain.mask_nlon],
            "coastline_mismatch_fraction_20000_random": coastline,
        },
        "terrain": {
            "seed": file.terrain.seed,
            "lmax": file.terrain.lmax,
        },
        "atmosphere": {
            "model": file.atmosphere.model,
            "surface_pressure_pa": params.get::<Pressure>("env.atmos.surface_pressure").map_err(err)?.value(),
        },
        "not_modelled": [
            "the terrain height is not drawn: the ground is the sphere of radius R (the terrain only sets sea or land)",
            "sea ice, foam, the wave's shadowing by other waves, and whitecaps",
            "salinity and chlorophyll: the sea body is pure water",
            "vegetation, desert and ice albedos: the land is one Lambert albedo (surface = uniform); with surface = climate they are spectral mixes of the zonal classes (see climate)",
            "clouds, aerosols, aurora and night lights",
            "the moon and stars are absent (the sky is the space black)",
        ],
    });
    let text = serde_json::to_string_pretty(&meta).map_err(err)?;
    write(dir.join("metadata.json"), text.as_bytes())?;
    Ok(report)
}

// ---- Climate surface (`[ground] surface = "climate"`, T-0237) ----

/// Latitude cells of the zonal energy balance model.
pub const CLIMATE_EBM_CELLS: usize = 90;
/// Spin-up of the zonal model (years) before the recorded year.
pub const CLIMATE_SPIN_UP_YEARS: u32 = 40;
/// Time steps per year of the zonal model (the stiffest cell needs about 6000 per year).
pub const CLIMATE_STEPS_PER_YEAR: usize = 8000;
/// Latitude rows of the moisture grid (0.25° cells).
pub const MOISTURE_NLAT: usize = 720;
/// Longitude columns of the moisture grid (0.25° cells).
pub const MOISTURE_NLON: usize = 1440;

/// Latitude (rad) of the centre of row `i` of the fine moisture grid.
fn fine_row_lat(i: usize) -> f64 {
    -0.5 * PI + (i as f64 + 0.5) * PI / MOISTURE_NLAT as f64
}

/// Row of the fine moisture grid that contains the latitude `lat` (rad).
fn fine_row_of(lat: f64) -> usize {
    let i = ((lat + 0.5 * PI) / PI * MOISTURE_NLAT as f64).floor();
    (i.max(0.0) as usize).min(MOISTURE_NLAT - 1)
}

/// Column of the fine moisture grid that contains the longitude `lon` (rad).
fn fine_col_of(lon: f64) -> usize {
    let j = ((lon + PI) / TAU * MOISTURE_NLON as f64).floor();
    (j.max(0.0) as usize).min(MOISTURE_NLON - 1)
}

/// Sea flags (`elevation ≤ 0`) and elevations (m, clipped at 0 over the sea) of the terrain on a
/// fine latitude–longitude grid, one pass over the cell centres.
fn fine_terrain(terrain: &TerrainModel, nlat: usize, nlon: usize) -> (Vec<bool>, Vec<f64>) {
    let lons: Vec<f64> = (0..nlon)
        .map(|j| -PI + (j as f64 + 0.5) * TAU / nlon as f64)
        .collect();
    let trig = LongitudeTrig::new(terrain.field().lmax(), &lons);
    let rows: Vec<(Vec<bool>, Vec<f64>)> = (0..nlat)
        .into_par_iter()
        .map(|i| {
            let lat = -0.5 * PI + (i as f64 + 0.5) * PI / nlat as f64;
            let (sin_lat, cos_lat) = lat.sin_cos();
            let mut p_scratch = Vec::new();
            let mut field_scratch = vec![0.0; nlon];
            let mut elev = vec![0.0; nlon];
            terrain.elevations_ring_with_trig(
                sin_lat,
                cos_lat,
                &trig,
                &mut p_scratch,
                &mut field_scratch,
                &mut elev,
            );
            let mut sea_row = Vec::with_capacity(nlon);
            let mut h_row = Vec::with_capacity(nlon);
            for (j, &h0) in elev.iter().enumerate() {
                let h = if h0.abs() < 1e-6 {
                    terrain.elevation(from_lat_lon(lat, lons[j])).value()
                } else {
                    h0
                };
                let sea = h <= 0.0;
                sea_row.push(sea);
                h_row.push(if sea { 0.0 } else { h });
            }
            (sea_row, h_row)
        })
        .collect();
    let mut sea = Vec::with_capacity(nlat * nlon);
    let mut heights = Vec::with_capacity(nlat * nlon);
    for (s, h) in rows {
        sea.extend_from_slice(&s);
        heights.extend_from_slice(&h);
    }
    (sea, heights)
}
/// Desert class mixes this fraction of soil with dry sand (`砂漠は乾いた砂と土`, assumed 1:1).
pub const DESERT_SOIL_FRACTION: f64 = 0.5;
/// Tundra mixes this fraction of soil with grass (assumed 1:1).
pub const TUNDRA_SOIL_FRACTION: f64 = 0.5;

/// Samples of `echo-optmat::natural` used by the classes.
const SAMPLE_FOREST: &str = "canopy_spruce_forest";
const SAMPLE_GRASS: &str = "grass_lawn_green";
const SAMPLE_SOIL: &str = "soil_playa_mud_2001";
const SAMPLE_SAND: &str = "sand_del2_dry";
const SAMPLE_SNOW: &str = "snow_melting_mSnw01a";

/// Reflectance of each surface component at the wavelength nodes (dimensionless).
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceSpectra {
    /// Forest (the canopy of the spruce forest, not a single leaf).
    pub forest: Vec<f64>,
    /// Grassland (lawn grass).
    pub grass: Vec<f64>,
    /// Tundra: `TUNDRA_SOIL_FRACTION` soil and the rest grass.
    pub tundra: Vec<f64>,
    /// Desert: `DESERT_SOIL_FRACTION` soil and the rest dry sand.
    pub desert: Vec<f64>,
    /// Ice: the snow spectrum (the sea ice and the ice sheet are snow-covered, assumed).
    pub ice: Vec<f64>,
    /// Snow cover on the ground.
    pub snow: Vec<f64>,
}

/// Mixes the `echo-optmat::natural` tables into the class spectra at the wavelength nodes.
///
/// # Errors
/// If a sample is missing or has no value at a node.
///
/// Terms: PH-08-007
pub fn surface_spectra(nodes_nm: &[f64]) -> Result<SurfaceSpectra, CliError> {
    let table = SurfaceTable::load().map_err(err)?;
    let spectrum = |id: &str| -> Result<Vec<f64>, CliError> {
        nodes_nm
            .iter()
            .map(|&nm| table.reflectance(id, Length::new(nm * 1e-9)).map_err(err))
            .collect()
    };
    let forest = spectrum(SAMPLE_FOREST)?;
    let grass = spectrum(SAMPLE_GRASS)?;
    let soil = spectrum(SAMPLE_SOIL)?;
    let sand = spectrum(SAMPLE_SAND)?;
    let snow = spectrum(SAMPLE_SNOW)?;
    let mix = |a: &[f64], b: &[f64], fb: f64| -> Vec<f64> {
        a.iter()
            .zip(b)
            .map(|(x, y)| (1.0 - fb) * x + fb * y)
            .collect()
    };
    Ok(SurfaceSpectra {
        tundra: mix(&grass, &soil, TUNDRA_SOIL_FRACTION),
        desert: mix(&sand, &soil, DESERT_SOIL_FRACTION),
        ice: snow.clone(),
        forest,
        grass,
        snow,
    })
}

/// Area fractions of the land by class, and the mean snow cover, over the land cells.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ClassAreas {
    /// Ice.
    pub ice: f64,
    /// Tundra.
    pub tundra: f64,
    /// Forest.
    pub forest: f64,
    /// Grassland.
    pub grassland: f64,
    /// Desert.
    pub desert: f64,
    /// Area-weighted mean snow cover (overlay).
    pub snow_cover: f64,
}

/// Spectral albedo of the land at each cell and wavelength node.
#[derive(Debug, Clone, PartialEq)]
pub struct LandAlbedoMap {
    nlat: usize,
    nlon: usize,
    nodes: usize,
    /// `albedo[cell * nodes + k]`; zero on sea cells.
    albedo: Vec<f64>,
}

impl LandAlbedoMap {
    /// Albedo at the unit direction `dir` for wavelength node `k`, from the cell that contains it.
    ///
    /// Terms: PH-08-007
    pub fn albedo(&self, dir: Vec3f, k: usize) -> f64 {
        let cell = cell_index(self.nlat, self.nlon, dir);
        self.albedo[cell * self.nodes + k]
    }
}

/// The climate land: the spectral map and the summary written to the metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct ClimateLand {
    /// Spectral albedo of the land cells.
    pub map: LandAlbedoMap,
    /// Area fractions of the classes.
    pub areas: ClassAreas,
    /// Zonal model output and the parameters in use (for the metadata).
    pub summary: serde_json::Value,
}

/// Cell of a latitude–longitude grid that contains `dir`.
fn cell_index(nlat: usize, nlon: usize, dir: Vec3f) -> usize {
    let (lat, lon) = to_lat_lon(dir);
    let i = ((lat + 0.5 * PI) / PI * nlat as f64).floor();
    let j = ((lon + PI) / TAU * nlon as f64).floor();
    let i = (i.max(0.0) as usize).min(nlat - 1);
    let j = (j.max(0.0) as usize).min(nlon - 1);
    i * nlon + j
}

impl SeaMask {
    /// Fraction of land cells in the latitude row that contains `lat` (rad).
    ///
    /// Terms: PH-09-035
    pub fn land_fraction_at_lat(&self, lat: f64) -> f64 {
        let i = ((lat + 0.5 * PI) / PI * self.nlat as f64).floor();
        let i = (i.max(0.0) as usize).min(self.nlat - 1);
        let row = &self.sea[i * self.nlon..(i + 1) * self.nlon];
        row.iter().filter(|&&s| !s).count() as f64 / self.nlon as f64
    }
}

/// Fraction of the year since perihelion at a UTC time (s from J2000): the mean anomaly of the sun
/// `357.529° + 0.98560028° d` of the low-precision formulae of the Astronomical Almanac.
/// [status: coefficients from memory]
///
/// Terms: PH-09-035
pub fn year_fraction_from_perihelion(utc_seconds_j2000: f64) -> f64 {
    ((357.529 + 0.985_600_28 * utc_seconds_j2000 / 86_400.0) / 360.0).rem_euclid(1.0)
}

/// Builds the climate land (T-0237): the zonal energy balance model from the planet's orbit and
/// the land fraction of the mask, the classes at each land cell from the zonal warmest and coldest
/// month, the dryness index and the terrain elevation, and the spectral albedo by mixing.
///
/// # Errors
/// If the parameters are missing or invalid, or the model fails.
///
/// Terms: PH-09-035, PH-08-007
fn build_climate_land(
    params: &ParamSet,
    mask: &SeaMask,
    terrain: &TerrainModel,
    nodes_nm: &[f64],
    terrain_seed: u64,
    year_fraction: f64,
) -> Result<ClimateLand, CliError> {
    let clim = |e: echo_geo::surface_climate::ClimateError| CliError(format!("climate: {e}"));
    // Orbit: the solar constant from the luminosity and the AU, the others from the parameters.
    let luminosity = params
        .get::<Power>("astro.sun.luminosity")
        .map_err(err)?
        .value();
    let au = params.get::<Length>("astro.au").map_err(err)?.value();
    let s0 = luminosity / (4.0 * PI * au * au);
    let e = params.get_f64("astro.earth.eccentricity").map_err(err)?;
    let varpi = params
        .get_f64("astro.earth.perihelion_longitude")
        .map_err(err)?;
    let obliquity = params.get_f64("env.planet.axial_tilt").map_err(err)?;
    let orbit = Orbit::new(Irradiance::new(s0), e, obliquity, varpi).map_err(clim)?;

    // Zonal model on the land fraction of the mask, in x = sin φ cells.
    let ebm_land: Vec<f64> = (0..CLIMATE_EBM_CELLS)
        .map(|i| {
            let x = -1.0 + (i as f64 + 0.5) * 2.0 / CLIMATE_EBM_CELLS as f64;
            mask.land_fraction_at_lat(x.asin())
        })
        .collect();
    let ebm = Ebm::new(EbmParams::north_1975(), &ebm_land).map_err(clim)?;
    let zonal: ZonalClimate = annual_climatology(
        &ebm,
        &orbit,
        SECONDS_PER_YEAR,
        CLIMATE_SPIN_UP_YEARS,
        CLIMATE_STEPS_PER_YEAR,
        &vec![280.0; CLIMATE_EBM_CELLS],
    )
    .map_err(clim)?;
    let class_params = ClassParams::provisional();
    let zonal_index = |lat: f64| -> usize {
        let x = lat.sin();
        let i = ((x + 1.0) * 0.5 * CLIMATE_EBM_CELLS as f64).floor();
        (i.max(0.0) as usize).min(CLIMATE_EBM_CELLS - 1)
    };

    // Moisture budget (T-0297) on a 0.25° grid of the sphere: the sea and the terrain are sampled
    // at the fine cell centres, the potential evaporation comes from the zonal temperatures with
    // the lapse rate, and the zonal wind sets the transport of the vapour.
    let radius = params
        .get::<Length>("env.planet.mean_radius")
        .map_err(err)?;
    let (fine_sea, fine_elevation) = fine_terrain(terrain, MOISTURE_NLAT, MOISTURE_NLON);
    let fine_pet: Vec<f64> = (0..MOISTURE_NLAT * MOISTURE_NLON)
        .into_par_iter()
        .map(|k| {
            let lat = fine_row_lat(k / MOISTURE_NLON);
            let z = zonal_index(lat);
            let lapse = if fine_sea[k] {
                0.0
            } else {
                class_params.lapse_k_per_m * fine_elevation[k]
            };
            potential_evaporation_mm_per_yr(zonal.monthly_mean_c.iter().map(|m| m[z] - lapse))
        })
        .collect();
    let moisture_input = MoistureInput {
        nlat: MOISTURE_NLAT,
        nlon: MOISTURE_NLON,
        sea: fine_sea,
        elevation: fine_elevation.iter().map(|&h| Length::new(h)).collect(),
        potential_evaporation: fine_pet
            .iter()
            .map(|&p| mass_flux_from_mm_per_yr(p))
            .collect(),
        wind: (0..MOISTURE_NLAT)
            .map(|i| provisional_zonal_wind(fine_row_lat(i)))
            .collect(),
    };
    // Lower-layer winds: zonal from the provisional pattern, meridional at the cell edges.
    let moisture_v: Vec<echo_core::units::Velocity> = (0..=MOISTURE_NLAT)
        .map(|k| provisional_meridional_wind(-0.5 * PI + k as f64 * PI / MOISTURE_NLAT as f64))
        .collect();
    let moisture = solve_steady_budget_2d(
        &moisture_input,
        &moisture_v,
        &MoistureParams::provisional(),
        radius,
        SolveControl {
            max_sweeps: 20_000,
            tolerance: 1e-10,
        },
    )
    .map_err(clim)?;
    let moisture_budget_error =
        (moisture.precipitation_total.value() / moisture.evaporation_total.value() - 1.0).abs();

    // Spectra and the cells: parallel over the mask grid.
    let spectra = surface_spectra(nodes_nm)?;
    let nodes = nodes_nm.len();
    let (nlat, nlon) = (mask.nlat, mask.nlon);
    // `None` on sea cells; on land, the spectral albedo and the class fractions of the cell.
    type CellResult = Option<(Vec<f64>, [f64; 6])>;
    let per_cell: Vec<(CellResult, f64)> = (0..nlat * nlon)
        .into_par_iter()
        .map(|c| -> Result<(CellResult, f64), CliError> {
            let (i, j) = (c / nlon, c % nlon);
            let lat = -0.5 * PI + (i as f64 + 0.5) * PI / nlat as f64;
            let lon = -PI + (j as f64 + 0.5) * TAU / nlon as f64;
            let weight = lat.cos();
            if mask.sea[c] {
                return Ok((None, weight));
            }
            let elevation = terrain.elevation(from_lat_lon(lat, lon)).value().max(0.0);
            let z = zonal_index(lat);
            let fi = fine_row_of(lat);
            let fj = fine_col_of(lon);
            let precipitation_mm =
                mm_per_yr_from_mass_flux(moisture.precipitation[fi * MOISTURE_NLON + fj]);
            let place = PlaceClimate {
                warmest_month_c: zonal.warmest_month_c[z],
                current_c: zonal.temperature_at(z, year_fraction),
                dryness: {
                    let lapse = class_params.lapse_k_per_m * elevation;
                    let pet = potential_evaporation_mm_per_yr(
                        zonal.monthly_mean_c.iter().map(|m| m[z] - lapse),
                    );
                    dryness_index(pet, precipitation_mm)
                },
                elevation_m: elevation,
            };
            let f = classify(&place, &class_params).map_err(clim)?;
            let albedo: Vec<f64> = (0..nodes)
                .map(|k| {
                    let base = f.ice * spectra.ice[k]
                        + f.tundra * spectra.tundra[k]
                        + f.forest * spectra.forest[k]
                        + f.grassland * spectra.grass[k]
                        + f.desert * spectra.desert[k];
                    (1.0 - f.snow_cover) * base + f.snow_cover * spectra.snow[k]
                })
                .collect();
            let fractions = [
                f.ice,
                f.tundra,
                f.forest,
                f.grassland,
                f.desert,
                f.snow_cover,
            ];
            Ok((Some((albedo, fractions)), weight))
        })
        .collect::<Result<_, CliError>>()?;

    let mut albedo = Vec::with_capacity(nlat * nlon * nodes);
    let mut areas = [0.0f64; 6];
    let mut land_weight = 0.0;
    for (cell, weight) in &per_cell {
        match cell {
            Some((cell_albedo, fractions)) => {
                albedo.extend_from_slice(cell_albedo);
                land_weight += weight;
                for (a, f) in areas.iter_mut().zip(fractions) {
                    *a += weight * f;
                }
            }
            None => albedo.extend(std::iter::repeat_n(0.0, nodes)),
        }
    }
    let mean = |v: f64| {
        if land_weight > 0.0 {
            v / land_weight
        } else {
            0.0
        }
    };
    let class_areas = ClassAreas {
        ice: mean(areas[0]),
        tundra: mean(areas[1]),
        forest: mean(areas[2]),
        grassland: mean(areas[3]),
        desert: mean(areas[4]),
        snow_cover: mean(areas[5]),
    };
    let global_mean_c = zonal.global_mean(&zonal.annual_mean_c);
    let summary = json!({
        "model": "north 1975 zonal energy balance, seasonal, latitude cells in x = sin φ",
        "ebm_cells": CLIMATE_EBM_CELLS,
        "spin_up_years": CLIMATE_SPIN_UP_YEARS,
        "steps_per_year": CLIMATE_STEPS_PER_YEAR,
        "solar_constant_1au_w_m2": s0,
        "solar_constant_source": "astro.sun.luminosity / (4 π astro.au²), computed",
        "eccentricity": e,
        "obliquity_rad": obliquity,
        "perihelion_longitude_rad": varpi,
        "ebm_params": {
            "A_w_m2": EbmParams::north_1975().outgoing_a_w_m2,
            "B_w_m2_k": EbmParams::north_1975().outgoing_b_w_m2_k,
            "D_w_m2_k": EbmParams::north_1975().diffusion_w_m2_k,
            "albedo_ice": EbmParams::north_1975().albedo_ice,
            "albedo_ice_free": EbmParams::north_1975().albedo_ice_free,
            "ice_temperature_c": EbmParams::north_1975().ice_temperature_c,
            "ice_ramp_width_k": EbmParams::north_1975().ice_ramp_width_k,
            "heat_capacity_land_j_m2_k": EbmParams::north_1975().heat_capacity_land_j_m2_k,
            "heat_capacity_ocean_j_m2_k": EbmParams::north_1975().heat_capacity_ocean_j_m2_k,
            "source": "North (1975) as quoted in the literature: unverified (text not opened); ice albedo ramp and heat capacities are assumptions",
        },
        "global_mean_annual_c": global_mean_c,
        "zonal_warmest_month_c": zonal.warmest_month_c,
        "zonal_coldest_month_c": zonal.coldest_month_c,
        "zonal_latitude_deg": zonal.latitude_rad.iter().map(|l| l.to_degrees()).collect::<Vec<_>>(),
        "land_fraction_by_ebm_cell": ebm_land,
        "lapse_rate_k_per_m": LAPSE_RATE_K_PER_M,
        "lapse_rate_source": "ICAO standard atmosphere, unverified text",
        "precipitation": {
            "model": "two-dimensional steady moisture budget on the sphere (T-0297): ∇·(W V) = S − W/τ − upslope lift, upwind finite volumes, sea and land sources, residence time; the latitude-band precipitation is the convergence of the lower-layer flow",
            "solver": {"sweeps": moisture.sweeps, "last_relative_change": moisture.relative_change, "tolerance": 1e-10},
            "grid": [MOISTURE_NLAT, MOISTURE_NLON],
            "grid_cell_deg": 180.0 / MOISTURE_NLAT as f64,
            "residence_time_days": MoistureParams::provisional().residence_time.value() / 86_400.0,
            "vapour_scale_height_m": MoistureParams::provisional().vapour_scale_height.value(),
            "land_reevaporation": MoistureParams::provisional().land_reevaporation,
            "wind": "zonal −7 m s⁻¹ · sin 6φ; meridional −1 m s⁻¹ · sin 6φ (provisional, unverified; the Hadley and Ferrel cells as seen at the surface)",
            "mean_evaporation_mm_yr": mm_per_yr_from_mass_flux(MassFlux::new(
                moisture.evaporation_total.value() / (4.0 * PI * radius.value().powi(2)),
            )),
            "mean_precipitation_mm_yr": mm_per_yr_from_mass_flux(MassFlux::new(
                moisture.precipitation_total.value() / (4.0 * PI * radius.value().powi(2)),
            )),
            "budget_relative_error": moisture_budget_error,
            "coefficients": "all unverified: residence time, scale height and re-evaporation are provisional values, the wind is a provisional shape",
        },
        "class_rules": {
            "ice": "warmest month below 0 °C (Köppen EF)",
            "tundra": "warmest month 0 to 10 °C (Köppen ET)",
            "forest": "dryness E0/P below 1 (Budyko humid boundary, source text unverified)",
            "desert": "dryness above 4 (Holdridge arid province, unverified)",
            "evaporation": "Holdridge: 58.93 mm per °C of biotemperature (unverified)",
            "transitions": "logistic, widths 1 K and 0.1 in dryness; a partition of unity",
            "snow": "overlay: logistic of the temperature at the time of the view below 0 °C, width 1 K; the delay of the melting is not modelled",
            "elevation": "temperature lowered by the lapse rate times the elevation (sea level if below)",
        },
        "spectra": {
            "table": "data/optics/surfaces/splib07a_natural_10nm.csv (USGS splib07a, DS 1035)",
            "forest": SAMPLE_FOREST,
            "grass": SAMPLE_GRASS,
            "tundra": format!("{:.2} grass + {:.2} soil", 1.0 - TUNDRA_SOIL_FRACTION, TUNDRA_SOIL_FRACTION),
            "desert": format!("{:.2} dry sand + {:.2} soil", 1.0 - DESERT_SOIL_FRACTION, DESERT_SOIL_FRACTION),
            "ice_and_snow": SAMPLE_SNOW,
            "soil": SAMPLE_SOIL,
            "assumption": "class mixes are assumed, not fitted",
        },
        "year_fraction_from_perihelion": year_fraction,
        "terrain_seed": terrain_seed,
        "class_area_fractions_of_land": {
            "ice": class_areas.ice,
            "tundra": class_areas.tundra,
            "forest": class_areas.forest,
            "grassland": class_areas.grassland,
            "desert": class_areas.desert,
            "snow_cover_mean": class_areas.snow_cover,
        },
        "not_modelled_climate": [
            "precipitation seasonality and monsoons",
            "altitude of the snow line beyond the lapse rate",
            "rock and bare soil classes other than the listed mixes; basalt and limestone are not used",
            "the one-dimensional latitude model: zonal climate only, the terrain changes the classes through the elevation",
        ],
    });
    Ok(ClimateLand {
        map: LandAlbedoMap {
            nlat,
            nlon,
            nodes,
            albedo,
        },
        areas: class_areas,
        summary,
    })
}

/// Astronomical unit (m), IAU 2012.
const AU_M: f64 = 149_597_870_700.0;

fn to_len(v: Vec3f) -> [Length; 3] {
    [Length::new(v[0]), Length::new(v[1]), Length::new(v[2])]
}

fn write(path: std::path::PathBuf, bytes: &[u8]) -> Result<(), CliError> {
    fs::write(&path, bytes).map_err(|e| CliError(format!("cannot write {}: {e}", path.display())))
}

fn add(a: Vec3f, b: Vec3f) -> Vec3f {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: Vec3f, b: Vec3f) -> Vec3f {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: Vec3f, k: f64) -> Vec3f {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn dot(a: Vec3f, b: Vec3f) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3f, b: Vec3f) -> Vec3f {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: Vec3f) -> f64 {
    dot(a, a).sqrt()
}

/// Unit vector (the input must not be zero).
pub fn unit(a: Vec3f) -> Vec3f {
    scale(a, 1.0 / norm(a))
}
