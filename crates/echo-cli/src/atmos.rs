//! Physical sky of a place and a time (T-0078): the spherical atmosphere of `echo-atmos` and
//! `echo-light`, the molecular optics of `echo-optmat`, the Sun of `echo-cosmos`, and `trace_sky`
//! evaluated on a grid of directions and wavelengths.
//!
//! # Frames
//!
//! - World (and planet-centred) frame. The origin is the planet centre. `y` is the local vertical
//!   of the site, so the site's ground point is `(0, R, 0)` with `R = env.planet.mean_radius`.
//!   `x` and `z` are horizontal. The same axes are used by `trace_sky` and by the scene.
//! - Azimuth in the scene is measured from `+x` towards `+z` (as `SunSection`). A compass azimuth
//!   `A` (from north, towards east) is the world angle `n + A`, where `n = north_azimuth_deg`.
//!   With `n = 0`, `+x` is north and `+z` is east. With `n = 180`, `+x` is south.
//! - Sun direction (unit vector towards the Sun, world): `(cos h cos φ, sin h, cos h sin φ)` with
//!   altitude `h` and world azimuth `φ = n + A`.
//! - `EnvironmentMap`: zenith `+y`, azimuth reference `N = (cos n, 0, sin n)` (north). Its azimuth
//!   grows from `N` towards `y_axis = up × N`, which is west for `n = 0` (counterclockwise seen
//!   from above). Elevation is measured from the horizon.
//! - Stokes components of the sky at direction `d` are in the frame with propagation `−d` and
//!   `S1` on the meridian (ADR-0005). `trace_sky` returns components in its observer frame, which
//!   is the same frame with the reference `in_plane_reference(up, p)`. The rotation to the map's
//!   meridian is applied in [`sky_table`]. It is the identity except at the zenith and nadir.
//!
//! # Symmetry
//!
//! The atmosphere is spherical and the Sun is unpolarized, so the sky is mirror symmetric about
//! the plane through the zenith and the Sun. For a node at azimuth `ψ` from the Sun and its mirror
//! at `−ψ`, `I` and `Q` are equal and `U` changes sign. Only `ψ ∈ [0, π]` is traced. The zenith and
//! nadir rows are traced once, since every azimuth node there is the same direction.
//!
//! # Irradiance
//!
//! `trace_sky` is run with a unit beam (`F0 = 1`), so its output is per unit solar irradiance.
//! The spectral radiance is that output times the solar normal irradiance `E_n(λ)` of the disk
//! (before any transmittance). The disk is treated as a point in the sky (the aureole of the
//! sun's disk, about 10⁻³ of the sky's radiance near the Sun, is not resolved).
//!
//! Terms: PH-08-024, PH-08-106, PH-08-093, PH-08-087, PH-18-054

use echo_atmos::profile::DEFAULT_TOLERANCE;
use echo_atmos::{AtmosphereProfile, OzoneProfile, ProfileSettings, UsStandardAtmosphere};
use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::spectral::cie::cie1931_2deg;
use echo_core::units::{Length, Pressure, Radiance, SpectralRadiance, Temperature, Time};
use echo_cosmos::earth::EarthModel;
use echo_cosmos::planet::Site;
use echo_light::atmosphere::frame::{frame_rotation, in_plane_reference, mat_vec};
use echo_light::atmosphere::refraction::{
    AirRefractivity, RefractionError, RefractionNode, RefractiveProfile, RefractivityLaw,
    TraceSettings, apparent_altitude, ray_optical_depth, trace,
};
use echo_light::atmosphere::{
    AtmosphereNode, Observer, SkySettings, SphericalAtmosphere, SunBeam, sun_transmittance,
    trace_sky,
};
use echo_light::integrator::{EnvironmentMap, SunDisk};
use echo_optmat::air::refractive_index;
use echo_optmat::molecular::depolarization::king_factor_air;
use echo_optmat::molecular::ozone::absorption_cross_section;
use echo_optmat::molecular::rayleigh::cross_section;
use echo_optmat::molecular::{NumberDensity, number_density};
use echo_params::ParamSet;
use rayon::prelude::*;

use crate::{CliError, err, sky};

/// Reference conditions of the molecular optics: the sea-level values of the U.S. Standard
/// Atmosphere 1976 (Table 2, `T0 = 288.15 K`, `P0 = 101 325 Pa`), dry air.
///
/// Terms: PH-08-024
pub const REFERENCE_TEMPERATURE_K: f64 = 288.15;
/// Reference pressure of the molecular optics (Pa), see [`REFERENCE_TEMPERATURE_K`].
pub const REFERENCE_PRESSURE_PA: f64 = 101_325.0;
/// Luminous efficacy of monochromatic radiation at 540 THz (lm W⁻¹). Exact by definition
/// (CGPM 1979, Resolution 3).
///
/// Terms: PH-08-059
pub const LUMINOUS_EFFICACY_LM_PER_W: f64 = 683.0;

/// Wavelength grid of the sky table: 360 nm to 830 nm every 10 nm (48 points).
pub const SKY_NM_MIN: f64 = 360.0;
/// Step of the sky table's wavelength grid (nm).
pub const SKY_NM_STEP: f64 = 10.0;
/// Number of wavelengths of the sky table.
pub const SKY_NM_COUNT: usize = 48;

/// Elevation nodes of the sky table (degrees, nondecreasing). The horizon appears twice: the first
/// node applies below the horizon and the second above it (see `environment.rs`). The grid is fine
/// near the horizon, where the sky changes most.
pub const SKY_ELEVATIONS_DEG: [f64; 26] = [
    -90.0, -45.0, -15.0, -5.0, -1.0, 0.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 6.5, 9.0, 12.0, 16.0, 21.0,
    27.0, 34.0, 42.0, 50.0, 58.0, 66.0, 74.0, 82.0, 90.0,
];

/// Wavelengths of the sky table (nm).
pub fn sky_wavelengths_nm() -> Vec<f64> {
    (0..SKY_NM_COUNT)
        .map(|i| SKY_NM_MIN + SKY_NM_STEP * i as f64)
        .collect()
}

/// Place and time of a scene (`[place_time]`), with the ground height and the reference of the
/// world azimuth.
///
/// Terms: PH-18-054
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place {
    /// Geodetic latitude (degrees, north positive).
    pub latitude_deg: f64,
    /// Longitude (degrees, east positive).
    pub longitude_east_deg: f64,
    /// Height above the ellipsoid (m).
    pub height_m: f64,
    /// Time of the render, in seconds from J2000.0 in UTC (the scale of the input time).
    pub utc_seconds_j2000: f64,
    /// `TT − UT1` (s). The input is the value the scene file gives.
    pub delta_t_s: f64,
    /// World angle (degrees, from `+x` towards `+z`) of geographic north.
    pub north_azimuth_deg: f64,
}

/// Sun of a place and a time.
///
/// Terms: PH-18-054
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunGeometry {
    /// Altitude above the horizon (rad). Negative below the horizon.
    pub altitude_rad: f64,
    /// Compass azimuth from north, towards east (rad, `[0, 2π)`).
    pub compass_azimuth_rad: f64,
    /// Unit vector from the ground point towards the Sun, in the world frame.
    pub direction: Vec3<f64>,
    /// `TT` of the render, in seconds from J2000.0 (`utc + ΔT`).
    pub tt_seconds_j2000: f64,
    /// Distance from the site to the Sun at the render time (with parallax). Its apparent size
    /// is `R / distance`, so the disk of the render follows the orbit (T-0082).
    pub distance: Length,
}

/// Seconds from J2000.0 (2000-01-01 12:00:00) of a calendar date and time, on the same scale as
/// the inputs. Meeus, *Astronomical Algorithms*, ch. 7 (Julian day, Gregorian calendar).
///
/// Terms: PH-18-054
pub fn j2000_seconds(year: i32, month: u32, day: u32, hour: u32, minute: u32, second: f64) -> f64 {
    let (mut y, mut m) = (f64::from(year), f64::from(month));
    if m <= 2.0 {
        y -= 1.0;
        m += 12.0;
    }
    let a = (y / 100.0).floor();
    let b = 2.0 - a + (a / 4.0).floor();
    let jd = (365.25 * (y + 4716.0)).floor() + (30.6001 * (m + 1.0)).floor() + f64::from(day) + b
        - 1524.5
        + (f64::from(hour) + f64::from(minute) / 60.0 + second / 3600.0) / 24.0;
    (jd - 2_451_545.0) * 86_400.0
}

/// Parses `YYYY-MM-DDTHH:MM:SSZ` (UTC) into seconds from J2000.0.
///
/// Terms: PH-18-054
pub fn parse_utc(text: &str) -> Result<f64, CliError> {
    let bad = || {
        CliError(format!(
            "time must be YYYY-MM-DDTHH:MM:SSZ (UTC), got {text:?}"
        ))
    };
    let body = text.strip_suffix('Z').ok_or_else(bad)?;
    let (date, time) = body.split_once('T').ok_or_else(bad)?;
    let d: Vec<&str> = date.split('-').collect();
    let t: Vec<&str> = time.split(':').collect();
    if d.len() != 3 || t.len() != 3 {
        return Err(bad());
    }
    let year: i32 = d[0].parse().map_err(|_| bad())?;
    let month: u32 = d[1].parse().map_err(|_| bad())?;
    let day: u32 = d[2].parse().map_err(|_| bad())?;
    let hour: u32 = t[0].parse().map_err(|_| bad())?;
    let minute: u32 = t[1].parse().map_err(|_| bad())?;
    let second: f64 = t[2].parse().map_err(|_| bad())?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || minute > 59 {
        return Err(bad());
    }
    Ok(j2000_seconds(year, month, day, hour, minute, second))
}

/// Sun of `place` from the astronomical model (`echo-cosmos`, T-0073): altitude, compass azimuth
/// and the world direction.
///
/// Terms: PH-18-054
pub fn sun_geometry(place: &Place, earth: &EarthModel) -> Result<SunGeometry, CliError> {
    let t_tt = place.utc_seconds_j2000 + place.delta_t_s;
    let site = Site {
        longitude_east_rad: place.longitude_east_deg.to_radians(),
        geodetic_latitude_rad: place.latitude_deg.to_radians(),
        height: Length::new(place.height_m),
    };
    let h = earth
        .sun_horizontal(&site, Time::new(t_tt), Time::new(place.delta_t_s))
        .map_err(err)?;
    let altitude = h.altitude_rad;
    let compass = h.azimuth_rad.rem_euclid(std::f64::consts::TAU);
    let phi = place.north_azimuth_deg.to_radians() + compass;
    let (sp, cp) = phi.sin_cos();
    let (sh, ch) = altitude.sin_cos();
    Ok(SunGeometry {
        altitude_rad: altitude,
        compass_azimuth_rad: compass,
        direction: Vec3::new(ch * cp, sh, ch * sp),
        tt_seconds_j2000: t_tt,
        distance: h.distance,
    })
}

/// Molecular and atmospheric inputs that do not depend on the wavelength.
///
/// Terms: PH-08-024, PH-09-001
#[derive(Debug, Clone)]
pub struct AtmosphereModel {
    /// Node table from the ground to 86 km (standard atmosphere, ozone, and the counterfactual
    /// settings of `env.atmos.*`).
    pub profile: AtmosphereProfile,
    /// Planet radius `R` (m), `env.planet.mean_radius`.
    pub radius_m: f64,
    /// CO₂ volume fraction used in the refractive index, the King factor and the molar mass.
    pub co2_fraction: f64,
    /// `phenom.rayleigh_scattering.strength`: factor of the molecular scattering (1 in reality).
    pub rayleigh_strength: f64,
    /// `law.rayleigh.wavelength_exponent`: 4 in reality. The cross section is multiplied by
    /// `(λ / 550 nm)^(4 - x)`, so it is unchanged at 550 nm.
    pub rayleigh_exponent: f64,
}

/// Builds the atmosphere model from the parameters in effect.
///
/// Terms: PH-08-024, PH-09-001, PH-18-002
pub fn atmosphere_model(params: &ParamSet) -> Result<AtmosphereModel, CliError> {
    let us = UsStandardAtmosphere::us1976().map_err(err)?;
    let ozone = OzoneProfile::mid_latitude_table18().map_err(err)?;
    let p_surface = params
        .get::<Pressure>("env.atmos.surface_pressure")
        .map_err(err)?
        .value();
    let settings = ProfileSettings {
        ozone_column_scale: params
            .get_f64("env.atmos.ozone.column.scale")
            .map_err(err)?,
        surface_pressure_scale: p_surface / REFERENCE_PRESSURE_PA,
        temperature_offset: Temperature::new(
            params
                .get::<Temperature>("env.atmos.temperature_offset")
                .map_err(err)?
                .value(),
        ),
    };
    let profile =
        AtmosphereProfile::build(&us, &ozone, settings, DEFAULT_TOLERANCE).map_err(err)?;
    let radius_m = params
        .get::<Length>("env.planet.mean_radius")
        .map_err(err)?
        .value();
    let co2_fraction = params.get_f64("env.atmos.co2_mole_fraction").map_err(err)?;
    Ok(AtmosphereModel {
        profile,
        radius_m,
        co2_fraction,
        rayleigh_strength: params
            .get_f64("phenom.rayleigh_scattering.strength")
            .map_err(err)?,
        rayleigh_exponent: params
            .get_f64("law.rayleigh.wavelength_exponent")
            .map_err(err)?,
    })
}

/// The spherical atmosphere at one wavelength, with its King factor.
///
/// Terms: PH-08-024, PH-08-093
#[derive(Debug, Clone)]
pub struct SpectralAtmosphere {
    /// Vacuum wavelength (m).
    pub lambda_m: f64,
    /// Shell atmosphere with the Rayleigh and ozone cross sections at this wavelength.
    pub atmosphere: SphericalAtmosphere,
    /// King factor of the air at this wavelength.
    pub king: f64,
}

/// Builds the atmosphere at wavelength `lambda_m`.
///
/// The Rayleigh cross section uses the refractive index (Ciddor, Ciddor 1996 via
/// `echo_optmat::air`) and the King factor (Bodhaine et al. 1999, Eq. 23) at the reference
/// conditions, so it does not change with the surface pressure. The number density of the air
/// at each node comes from the profile. The ozone cross section is evaluated at the node
/// temperature. Outside 380–780 nm the ozone table has no cross section, and the absorption is
/// taken as zero there (see the report of T-0078).
///
/// Terms: PH-08-024, PH-08-093
pub fn spectral_atmosphere(
    model: &AtmosphereModel,
    lambda_m: f64,
) -> Result<SpectralAtmosphere, CliError> {
    let lambda = Length::new(lambda_m);
    let t_ref = Temperature::new(REFERENCE_TEMPERATURE_K);
    let p_ref = Pressure::new(REFERENCE_PRESSURE_PA);
    let n_ref = refractive_index(lambda, t_ref, p_ref, 0.0, model.co2_fraction * 1.0e6);
    let king = king_factor_air(lambda, model.co2_fraction);
    let mut sigma_r = cross_section(lambda, n_ref, number_density(p_ref, t_ref), king);
    if (model.rayleigh_strength, model.rayleigh_exponent) != (1.0, 4.0) {
        let law = (lambda_m / 550.0e-9).powf(4.0 - model.rayleigh_exponent);
        sigma_r = echo_core::units::Area::new(sigma_r.value() * model.rayleigh_strength * law);
    }
    let nodes: Vec<AtmosphereNode> = model
        .profile
        .nodes()
        .iter()
        .map(|n| AtmosphereNode {
            altitude: n.altitude.length(),
            air_number_density: n.air_number_density,
            ozone_number_density: n.ozone_number_density,
            temperature: n.temperature,
        })
        .collect();
    let sigma_o3: Vec<echo_core::units::Area> = nodes
        .iter()
        .map(|n| {
            absorption_cross_section(lambda, n.temperature)
                .unwrap_or(echo_core::units::Area::new(0.0))
        })
        .collect();
    let atmosphere =
        SphericalAtmosphere::new(Length::new(model.radius_m), &nodes, sigma_r, &sigma_o3)
            .map_err(|e| CliError(format!("atmosphere at {lambda_m} m: {e:?}")))?;
    Ok(SpectralAtmosphere {
        lambda_m,
        atmosphere,
        king,
    })
}

/// Atmospheres of the sky-table wavelengths.
pub fn spectral_atmospheres(model: &AtmosphereModel) -> Result<Vec<SpectralAtmosphere>, CliError> {
    sky_wavelengths_nm()
        .into_iter()
        .map(|nm| spectral_atmosphere(model, nm * 1e-9))
        .collect()
}

/// Unit vector and point of the ground observer at the site: `(0, R, 0)` in the planet frame.
fn ground_point(radius_m: f64) -> [Length; 3] {
    [Length::new(0.0), Length::new(radius_m), Length::new(0.0)]
}

/// Transmittance of the direct sunlight to the ground at the site, per wavelength. Zero when the
/// planet blocks the Sun, so it is zero below the horizon.
///
/// Terms: PH-08-093, PH-08-024
pub fn ground_transmittance(
    spectral: &[SpectralAtmosphere],
    radius_m: f64,
    sun: Vec3<f64>,
) -> Vec<f64> {
    spectral
        .iter()
        .map(|s| sun_transmittance(&s.atmosphere, ground_point(radius_m), [sun.x, sun.y, sun.z]))
        .collect()
}

/// Wavelength (nm) whose apparent Sun position is used for the whole sky and for the disk (T-0089).
/// The disk and the sky table take one direction, so the colour difference of the refraction is
/// not applied to them; it is recorded in the dome metadata instead.
pub const REFRACTION_REFERENCE_NM: f64 = 550.0;

/// Altitude (m) of the vacuum top of the refraction profile. The standard atmosphere is cut at
/// 86 km; the density between that and this top is set to zero, which changes the index by less
/// than 10⁻⁹ (the density there is about 10⁻⁶ of the ground value).
const REFRACTION_TOP_M: f64 = 100_000.0;

/// Refractive profile of the atmosphere at wavelength `lambda_m` (T-0089): the node table of the
/// model's air density, and a vacuum node at 100 km. The index is the Lorentz–Lorenz law of the
/// Ciddor (1996) dry-air index at the reference state of [`spectral_atmosphere`] (288.15 K, 101 325
/// Pa, the model's CO₂), so the index at every node follows from the same density scale.
///
/// The model's nodes carry no layer-boundary flags, so the interpolant takes smooth slopes across
/// the tropopause and the other kinks of the standard atmosphere (the effect is a second-order
/// error of the refraction; the test of the tracer measures the node-spacing convergence).
///
/// Terms: PH-08-107, PH-08-119, PH-08-024
pub fn refraction_profile(
    model: &AtmosphereModel,
    lambda_m: f64,
) -> Result<RefractiveProfile, CliError> {
    let t_ref = Temperature::new(REFERENCE_TEMPERATURE_K);
    let p_ref = Pressure::new(REFERENCE_PRESSURE_PA);
    let n_ref = refractive_index(
        Length::new(lambda_m),
        t_ref,
        p_ref,
        0.0,
        model.co2_fraction * 1.0e6,
    );
    let air = AirRefractivity::from_reference(
        RefractivityLaw::LorentzLorenz,
        n_ref,
        number_density(p_ref, t_ref),
    );
    let mut nodes: Vec<RefractionNode> = model
        .profile
        .nodes()
        .iter()
        .map(|n| RefractionNode {
            altitude: n.altitude.length(),
            number_density: n.air_number_density,
            layer_boundary: false,
        })
        .collect();
    let top = nodes.last().map_or(0.0, |n| n.altitude.value());
    nodes.push(RefractionNode {
        altitude: Length::new(REFRACTION_TOP_M.max(top + 1.0)),
        number_density: NumberDensity::new(0.0),
        layer_boundary: false,
    });
    RefractiveProfile::new(Length::new(model.radius_m), &nodes, air)
        .map_err(|e| CliError(format!("refraction profile at {lambda_m} m: {e:?}")))
}

/// Apparent altitude (rad) of the Sun at `lambda_m`, from its true altitude (T-0089). `None` when
/// no ray from the ground reaches the observer (the Sun is below the lowest escaping ray, about
/// −0.6° at standard conditions).
///
/// Terms: PH-08-107, PH-08-110
pub fn apparent_sun_altitude(
    model: &AtmosphereModel,
    sun: &SunGeometry,
    lambda_m: f64,
) -> Result<Option<f64>, CliError> {
    let profile = refraction_profile(model, lambda_m)?;
    match apparent_altitude(&profile, sun.altitude_rad, &TraceSettings::default()) {
        Ok(a) => Ok(Some(a)),
        Err(RefractionError::NoEscapingRay) => Ok(None),
        Err(e) => Err(CliError(format!("apparent sun altitude: {e:?}"))),
    }
}

/// Unit vector at altitude `altitude` (rad) in the azimuth of the Sun (T-0089).
pub fn direction_at_altitude(sun: &SunGeometry, altitude: f64) -> Vec3<f64> {
    let phi = sun.direction.z.atan2(sun.direction.x);
    let (sa, ca) = altitude.sin_cos();
    let (sp, cp) = phi.sin_cos();
    Vec3::new(ca * cp, sa, ca * sp)
}

/// Direction of the Sun's disk centre used by the sky and the disk (T-0089). With `refraction`
/// it is the apparent position at [`REFRACTION_REFERENCE_NM`]. Without it, or when no ray escapes
/// (the Sun is far below the horizon and gives no direct light), it is the true direction, so the
/// result is then the same as without refraction. The caller builds its `SunDisk` with this
/// direction and passes the same flag to [`physical_sky`].
///
/// Terms: PH-08-110, PH-08-107
pub fn sun_disk_direction(
    model: &AtmosphereModel,
    sun: &SunGeometry,
    refraction: bool,
) -> Result<Vec3<f64>, CliError> {
    if !refraction {
        return Ok(sun.direction);
    }
    match apparent_sun_altitude(model, sun, REFRACTION_REFERENCE_NM * 1e-9)? {
        Some(a) => Ok(direction_at_altitude(sun, a)),
        None => Ok(sun.direction),
    }
}

/// Transmittance of the direct sunlight to the ground along the refracted ray, per wavelength
/// (T-0089). Each wavelength has its own apparent altitude, and the optical depth is integrated
/// along the traced ray (the ray from the ground to the top). Zero where no ray escapes.
///
/// Terms: PH-08-093, PH-08-107
pub fn ground_transmittance_refracted(
    model: &AtmosphereModel,
    spectral: &[SpectralAtmosphere],
    sun: &SunGeometry,
) -> Result<Vec<f64>, CliError> {
    let settings = TraceSettings::default();
    spectral
        .iter()
        .map(|s| {
            let profile = refraction_profile(model, s.lambda_m)?;
            let a = match apparent_altitude(&profile, sun.altitude_rad, &settings) {
                Ok(a) => a,
                Err(RefractionError::NoEscapingRay) => return Ok(0.0),
                Err(e) => return Err(CliError(format!("apparent sun altitude: {e:?}"))),
            };
            let path = trace(
                &profile,
                [0.0, model.radius_m],
                [a.cos(), a.sin()],
                &settings,
            )
            .map_err(|e| CliError(format!("refracted sun ray: {e:?}")))?;
            let tau = ray_optical_depth(&path, model.radius_m, |h| s.atmosphere.extinction(h));
            Ok((-tau).exp())
        })
        .collect()
}

/// Solar normal irradiance `E_n(λ)` of the disk (W m⁻² m⁻¹) at each wavelength of `nm`, before any
/// transmittance. The disk's own radiance model is integrated over its solid angle.
///
/// Terms: PH-08-087
pub fn solar_normal_irradiance(disk: &SunDisk, nm: &[f64]) -> Vec<f64> {
    let s = disk.direction();
    sky::direct_horizontal_irradiance(disk, s, nm)
}

/// Settings of the sky table.
///
/// Terms: PH-08-106
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyGrid {
    /// Lambertian albedo of the ground seen by the sky (`[atmosphere].ground_albedo`).
    pub ground_albedo: f64,
    /// Number of paths of each `trace_sky` run.
    pub paths: u64,
    /// Seed. Each (wavelength, direction) run uses its own seed derived from this one.
    pub seed: u64,
    /// Number of azimuth nodes around the horizon. Must be even, at least 4.
    pub azimuth_nodes: usize,
}

/// The sky as an environment map, and the error estimate of its values.
///
/// Terms: PH-08-024, PH-08-106
#[derive(Debug, Clone)]
pub struct SkyTable {
    /// Environment map (`I, Q, U` in W m⁻² sr⁻¹ m⁻¹) over the grid of the module.
    pub map: EnvironmentMap,
    /// Largest standard error of the mean of `I`, relative to the local `I`, over the grid.
    pub max_relative_std_error: f64,
    /// Median over the grid of the standard error of `I`, relative to the local `I`.
    pub median_relative_std_error: f64,
    /// Number of `trace_sky` runs (directions × wavelengths).
    pub runs: usize,
    /// Standard error of `I` at each node (same order as the map's values, W m⁻² sr⁻¹ m⁻¹).
    pub node_std_error: Vec<[f64; 3]>,
    /// Wavelength nodes (m), elevation nodes (rad) and azimuth nodes (rad), as in the map.
    pub nodes: SkyNodes,
}

/// Node lists of a sky table (the map's grid), for the interpolation error estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct SkyNodes {
    /// Wavelength nodes (m).
    pub wavelengths_m: Vec<f64>,
    /// Elevation nodes (rad, nondecreasing, repeats allowed).
    pub elevations_rad: Vec<f64>,
    /// Azimuth nodes (rad, nondecreasing, periodic in `[0, 2π)`).
    pub azimuths_rad: Vec<f64>,
    /// North (the azimuth reference of the map), unit vector.
    pub north: Vec3<f64>,
}

/// Mapping of the grid nodes to the traced directions.
struct Layout {
    /// Traced azimuth index `m` (ψ = m · Δ, `m ∈ 0..=M/2`) per elevation row, for each map node.
    /// `(m, sign)`: `sign = −1` for the mirror nodes (U changes sign).
    node: Vec<Vec<(usize, f64)>>,
    /// Pole rows (elevation ±90°) are traced once.
    pole: Vec<bool>,
}

fn layout(elevations_deg: &[f64], azimuth_nodes: usize) -> Layout {
    let half = azimuth_nodes / 2;
    let mut node = Vec::new();
    let mut pole = Vec::new();
    for &e in elevations_deg {
        let is_pole = (e.abs() - 90.0).abs() < 1e-12;
        pole.push(is_pole);
        let row: Vec<(usize, f64)> = (0..azimuth_nodes)
            .map(|k| {
                if k <= half {
                    (k, 1.0)
                } else {
                    (azimuth_nodes - k, -1.0)
                }
            })
            .collect();
        node.push(row);
    }
    Layout { node, pole }
}

/// Deterministic seed of the run for wavelength `li` and direction `di` (SplitMix-type mixing).
fn run_seed(seed: u64, li: usize, di: usize) -> u64 {
    let key = ((li as u64) << 32) | di as u64;
    seed ^ key.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17)
}

/// Computes the sky table. Each `trace_sky` run is independent, and the runs are collected in
/// index order, so the table does not depend on the number of threads.
///
/// `sun` is the unit vector towards the Sun (world). `north_rad` is the world angle of north
/// (`n` of [`Place::north_azimuth_deg`]). `sun_irradiance` is `E_n(λ)` at the grid wavelengths,
/// `direct_horizontal` the direct horizontal irradiance at the ground `E_n T(λ) sin h` (used for
/// the ground below the horizon).
///
/// Rows at negative elevation, and the first of the two horizon rows (the one below the horizon),
/// are the ground. `trace_sky` does not take an observer that looks into the ground, so their
/// radiance is the Lambertian ground's `(A/π) E_h(λ)`, where `E_h` is the horizontal irradiance
/// from the table's upper hemisphere plus the direct sun. The ground is flat and uniform at the
/// site, so this value does not depend on the direction (`Q = U = 0`).
///
/// Terms: PH-08-024, PH-08-106, PH-08-093
pub fn sky_table(
    spectral: &[SpectralAtmosphere],
    radius_m: f64,
    sun: Vec3<f64>,
    north_rad: f64,
    sun_irradiance: &[f64],
    direct_horizontal: &[f64],
    grid: &SkyGrid,
) -> Result<SkyTable, CliError> {
    assert!(
        grid.azimuth_nodes >= 4 && grid.azimuth_nodes % 2 == 0,
        "azimuth nodes: even, >= 4"
    );
    assert!(
        (0.0..=1.0).contains(&grid.ground_albedo),
        "ground albedo must be in [0, 1]"
    );
    assert_eq!(spectral.len(), sun_irradiance.len());
    assert_eq!(spectral.len(), direct_horizontal.len());
    let up = Vec3::new(0.0, 1.0, 0.0);
    let north = Vec3::new(north_rad.cos(), 0.0, north_rad.sin());
    let y_axis = up.cross(north);
    let sun_h = sun - up * sun.dot(up);
    let a_sun = sun_h
        .dot(y_axis)
        .atan2(sun_h.dot(north))
        .rem_euclid(std::f64::consts::TAU);
    let elevations = &SKY_ELEVATIONS_DEG;
    let n_e = elevations.len();
    let m_max = grid.azimuth_nodes / 2;
    let delta = std::f64::consts::TAU / grid.azimuth_nodes as f64;
    let lay = layout(elevations, grid.azimuth_nodes);
    // Ground rows: below the horizon, and the first of two equal horizon nodes.
    let ground: Vec<bool> = (0..n_e)
        .map(|j| {
            elevations[j] < 0.0 || (elevations[j] == 0.0 && j + 1 < n_e && elevations[j + 1] == 0.0)
        })
        .collect();

    // Traced directions: sky rows only. Pole rows use m = 0 only.
    let mut dirs: Vec<Vec3<f64>> = Vec::new();
    let mut dir_index = vec![vec![usize::MAX; m_max + 1]; n_e];
    for (j, &e_deg) in elevations.iter().enumerate() {
        if ground[j] {
            continue;
        }
        let e = e_deg.to_radians();
        let ms: Vec<usize> = if lay.pole[j] {
            vec![0]
        } else {
            (0..=m_max).collect()
        };
        for m in ms {
            let a = a_sun + delta * m as f64;
            let horiz = north * a.cos() + y_axis * a.sin();
            let d = horiz * e.cos() + up * e.sin();
            dir_index[j][m] = dirs.len();
            dirs.push(d);
        }
    }

    // Each run: `trace_sky` on a unit beam from the Sun, observed from the ground along −d.
    let n_lambda = spectral.len();
    let tasks: Vec<(usize, usize)> = (0..n_lambda)
        .flat_map(|li| (0..dirs.len()).map(move |di| (li, di)))
        .collect();
    let one = |i: usize| {
        let (li, di) = tasks[i];
        trace_direction(
            &spectral[li],
            radius_m,
            sun,
            north,
            dirs[di],
            grid.ground_albedo,
            grid.paths,
            run_seed(grid.seed, li, di),
        )
    };
    let key: Vec<f64> = {
        // Debug output of floating-point numbers holds every bit of them.
        let mut air = std::hash::DefaultHasher::new();
        std::hash::Hash::hash(&format!("{spectral:?}"), &mut air);
        let whole = [std::hash::Hasher::finish(&air), grid.paths, grid.seed].map(f64::from_bits);
        [
            radius_m,
            sun.x,
            sun.y,
            sun.z,
            north.x,
            north.z,
            grid.ground_albedo,
        ]
        .into_iter()
        .chain(whole)
        .chain(dirs.iter().flat_map(|d| [d.x, d.y, d.z]))
        .collect()
    };
    let results = crate::sky_cache::traced(&key, tasks.len(), one, || {
        (0..tasks.len()).into_par_iter().map(one).collect()
    });

    let az_nodes: Vec<(f64, usize)> = {
        let mut v: Vec<(f64, usize)> = (0..grid.azimuth_nodes)
            .map(|k| {
                (
                    (a_sun + delta * k as f64).rem_euclid(std::f64::consts::TAU),
                    k,
                )
            })
            .collect();
        v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        v
    };
    let az_sorted: Vec<f64> = az_nodes
        .iter()
        .map(|x| {
            if x.0 >= std::f64::consts::TAU {
                0.0
            } else {
                x.0
            }
        })
        .collect();
    let elev_rad: Vec<f64> = elevations.iter().map(|e| e.to_radians()).collect();
    let wavelengths: Vec<Length> = spectral.iter().map(|s| Length::new(s.lambda_m)).collect();
    let n_a = az_sorted.len();

    // Sky values: (I, Q, U) and standard error of I, per node, in the map's order.
    let mut sky_vals = vec![[0.0_f64; 3]; n_lambda * n_e * n_a];
    let mut sky_se = vec![[0.0_f64; 3]; n_lambda * n_e * n_a];
    let mut rels: Vec<f64> = Vec::new();
    let mut max_rel = 0.0_f64;
    for li in 0..n_lambda {
        let e_n = sun_irradiance[li];
        for j in 0..n_e {
            if ground[j] {
                continue;
            }
            for &(_, k) in &az_nodes {
                let (m, sign) = lay.node[j][k];
                let di = if lay.pole[j] {
                    dir_index[j][0]
                } else {
                    dir_index[j][m]
                };
                let (st, se) = results[li * dirs.len() + di];
                let sg = if lay.pole[j] { 1.0 } else { sign };
                let idx =
                    (li * n_e + j) * n_a + az_nodes.iter().position(|x| x.1 == k).unwrap_or(0);
                sky_vals[idx] = [e_n * st[0], e_n * st[1], e_n * sg * st[2]];
                sky_se[idx] = [e_n * se[0], e_n * se[1], e_n * se[2]];
                if st[0] > 0.0 {
                    max_rel = max_rel.max(se[0] / st[0]);
                    rels.push(se[0] / st[0]);
                }
            }
        }
    }

    // Ground: E_h from the sky rows (quadrature over the upper hemisphere) and the direct sun.
    let sky_only = to_map(up, north, &wavelengths, &elev_rad, &az_sorted, &sky_vals);
    let (n_q_e, n_q_a) = (48usize, 96usize);
    let mut ground_radiance = vec![0.0; n_lambda];
    for (li, g) in ground_radiance.iter_mut().enumerate() {
        let lam = wavelengths[li];
        let mut e_dif = 0.0;
        let de = std::f64::consts::FRAC_PI_2 / n_q_e as f64;
        let da = std::f64::consts::TAU / n_q_a as f64;
        for i in 0..n_q_e {
            let el = (i as f64 + 0.5) * de;
            for jj in 0..n_q_a {
                let az = (jj as f64 + 0.5) * da;
                let d = (north * az.cos() + y_axis * az.sin()) * el.cos() + up * el.sin();
                let lum = sky_only.radiance_stokes(lam, d)[0].value();
                e_dif += lum * el.sin() * el.cos() * de * da;
            }
        }
        *g = grid.ground_albedo / std::f64::consts::PI * (e_dif + direct_horizontal[li]);
    }
    let mut vals = sky_vals;
    for (row_index, row) in vals.chunks_mut(n_a).enumerate() {
        let (li, j) = (row_index / n_e, row_index % n_e);
        if ground[j] {
            for v in row.iter_mut() {
                *v = [ground_radiance[li], 0.0, 0.0];
            }
        }
    }

    rels.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = if rels.is_empty() {
        0.0
    } else {
        rels[rels.len() / 2]
    };
    let map = to_map(up, north, &wavelengths, &elev_rad, &az_sorted, &vals);
    let nodes = SkyNodes {
        wavelengths_m: wavelengths.iter().map(|w| w.value()).collect(),
        elevations_rad: elev_rad,
        azimuths_rad: az_sorted,
        north,
    };
    Ok(SkyTable {
        map,
        max_relative_std_error: max_rel,
        median_relative_std_error: median,
        runs: tasks.len(),
        node_std_error: sky_se,
        nodes,
    })
}

/// Builds the environment map from node values `[I, Q, U]` in the order (λ, elevation, azimuth).
fn to_map(
    up: Vec3<f64>,
    north: Vec3<f64>,
    wavelengths: &[Length],
    elevations: &[f64],
    azimuths: &[f64],
    vals: &[[f64; 3]],
) -> EnvironmentMap {
    let values: Vec<[SpectralRadiance; 3]> = vals
        .iter()
        .map(|v| {
            [
                SpectralRadiance::new(v[0]),
                SpectralRadiance::new(v[1]),
                SpectralRadiance::new(v[2]),
            ]
        })
        .collect();
    EnvironmentMap::new(up, north, wavelengths, elevations, azimuths, &values)
}

/// One `trace_sky` run in the map's frame: the Stokes `[I, Q, U, 0]` of the sky at direction `d`
/// per unit solar irradiance (sr⁻¹), and the standard errors of the same components. The sky is
/// observed from the ground point of the site, along `−d`.
///
/// This is the single place where the observer frame of `trace_sky` is turned into the map's
/// meridian frame, so the table and the direct checks use the same convention.
///
/// Terms: PH-08-106, PH-08-024
#[allow(clippy::too_many_arguments)]
pub fn trace_direction(
    s: &SpectralAtmosphere,
    radius_m: f64,
    sun: Vec3<f64>,
    north: Vec3<f64>,
    d: Vec3<f64>,
    ground_albedo: f64,
    paths: u64,
    seed: u64,
) -> ([f64; 4], [f64; 4]) {
    let up = Vec3::new(0.0, 1.0, 0.0);
    let p = [-d.x, -d.y, -d.z];
    let observer = Observer {
        position: ground_point(radius_m),
        propagation: p,
    };
    let beam = SunBeam {
        propagation: [-sun.x, -sun.y, -sun.z],
        flux: Radiance::new(1.0),
    };
    let settings = SkySettings {
        ground_albedo,
        king: s.king,
        polarized: true,
        paths,
        seed,
        max_scatterings: None,
    };
    let est = trace_sky(&s.atmosphere, &beam, &observer, &settings);
    // Observer frame (its reference) → the map's meridian at this direction.
    let obs_ref = in_plane_reference([0.0, 1.0, 0.0], p);
    let meridian = meridian_of(up, d, north);
    let rot = frame_rotation(p, obs_ref, meridian);
    let stokes = mat_vec(&rot, est.stokes);
    (stokes, est.std_error)
}

/// Stokes `[I, Q, U]` of the sky at direction `d` from a direct `trace_sky` run, in the map's
/// frame and scaled by the solar normal irradiance `e_n` (W m⁻² m⁻¹). For checks of the table.
///
/// Terms: PH-08-024, PH-08-106
#[allow(clippy::too_many_arguments)]
pub fn direct_radiance(
    s: &SpectralAtmosphere,
    radius_m: f64,
    sun: Vec3<f64>,
    north_rad: f64,
    e_n: f64,
    d: Vec3<f64>,
    grid: &SkyGrid,
    seed: u64,
) -> ([f64; 3], [f64; 3]) {
    let north = Vec3::new(north_rad.cos(), 0.0, north_rad.sin());
    let (st, se) = trace_direction(
        s,
        radius_m,
        sun,
        north,
        d,
        grid.ground_albedo,
        grid.paths,
        seed,
    );
    (
        [e_n * st[0], e_n * st[1], e_n * st[2]],
        [e_n * se[0], e_n * se[1], e_n * se[2]],
    )
}

/// Map elevation and azimuth nodes of a sky table, for the checks.
pub fn elevations_deg() -> &'static [f64] {
    &SKY_ELEVATIONS_DEG
}

/// Meridian at `d` (unit) as the map defines it: the zenith projected off `d`, and at the zenith
/// the azimuth reference `north`. Returned as a plain array for the frame helpers.
fn meridian_of(up: Vec3<f64>, d: Vec3<f64>, north: Vec3<f64>) -> [f64; 3] {
    let m = up - d * up.dot(d);
    let v = if m.norm() < 1e-9 {
        north
    } else {
        m.normalized()
    };
    [v.x, v.y, v.z]
}

impl SkyTable {
    /// Standard error of the interpolated `I` at `(lambda_m, dir)`, from the node standard errors
    /// and the weights of the map's interpolation (bilinear in direction, linear in wavelength).
    /// This is the statistical part of the error of the table at that point. The interpolation
    /// bias is not included.
    ///
    /// Terms: PH-08-024
    pub fn interpolated_std_error(&self, lambda_m: f64, dir: Vec3<f64>, component: usize) -> f64 {
        let n = &self.nodes;
        let d = dir.normalized();
        let (elev, azim) = self.elevation_azimuth(d);
        let (e0, e1, te) = bracket_plain(&n.elevations_rad, elev);
        let (a0, a1, ta) = bracket_periodic_plain(&n.azimuths_rad, azim);
        let (l0, l1, tl) = bracket_plain(&n.wavelengths_m, lambda_m);
        let ne = n.elevations_rad.len();
        let na = n.azimuths_rad.len();
        let mut var = 0.0;
        for (le, wl) in [(l0, 1.0 - tl), (l1, tl)] {
            for (ie, we) in [(e0, 1.0 - te), (e1, te)] {
                for (ia, wa) in [(a0, 1.0 - ta), (a1, ta)] {
                    let w = wl * we * wa;
                    let se = self.node_std_error[(le * ne + ie) * na + ia][component];
                    var += w * w * se * se;
                }
            }
        }
        var.sqrt()
    }

    fn elevation_azimuth(&self, d: Vec3<f64>) -> (f64, f64) {
        // The map's zenith is +y and its azimuth reference is `nodes.north`; the azimuth is
        // `atan2(d·y_axis, d·north)` with `y_axis = up × north`, as in `EnvironmentMap`.
        let up = Vec3::new(0.0, 1.0, 0.0);
        let elev = d.dot(up).clamp(-1.0, 1.0).asin();
        let north = self.nodes.north;
        let y_axis = up.cross(north);
        let azim = d
            .dot(y_axis)
            .atan2(d.dot(north))
            .rem_euclid(std::f64::consts::TAU);
        (
            elev,
            if azim >= std::f64::consts::TAU {
                0.0
            } else {
                azim
            },
        )
    }
}

/// Cell of a non-periodic node list containing `x`, as in `EnvironmentMap` (a repeated node
/// selects the later segment). Returns `(i, j, t)` with weight `1 − t` on `i` and `t` on `j`.
fn bracket_plain(nodes: &[f64], x: f64) -> (usize, usize, f64) {
    let n = nodes.len();
    if n == 1 {
        return (0, 0, 0.0);
    }
    match nodes.iter().rposition(|&v| v <= x) {
        None => (0, 0, 0.0),
        Some(i) if i == n - 1 => (n - 2, n - 1, 1.0),
        Some(i) => (i, i + 1, (x - nodes[i]) / (nodes[i + 1] - nodes[i])),
    }
}

/// Cell of a periodic node list in `[0, 2π)` containing `x` (the `j` index may wrap to `0`).
fn bracket_periodic_plain(nodes: &[f64], x: f64) -> (usize, usize, f64) {
    let n = nodes.len();
    if n == 1 {
        return (0, 0, 0.0);
    }
    let tau = std::f64::consts::TAU;
    let span = |last: f64| nodes[0] + tau - last;
    match nodes.iter().rposition(|&v| v <= x) {
        None => {
            let last = nodes[n - 1];
            (n - 1, 0, (x + tau - last) / span(last))
        }
        Some(i) if i == n - 1 => (n - 1, 0, (x - nodes[n - 1]) / span(nodes[n - 1])),
        Some(i) => (i, i + 1, (x - nodes[i]) / (nodes[i + 1] - nodes[i])),
    }
}

/// Photometric and colour summary of the sky at the site (metadata of the render).
///
/// Terms: PH-08-059, PH-08-024
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkySummary {
    /// Direct horizontal irradiance at the ground (W m⁻²).
    pub direct_horizontal_w_m2: f64,
    /// Scattered (sky) horizontal irradiance from the upper hemisphere (W m⁻²).
    pub scattered_horizontal_w_m2: f64,
    /// Direct horizontal illuminance (lx), `683 ∫ ȳ E dλ`.
    pub direct_horizontal_lx: f64,
    /// Scattered horizontal illuminance (lx).
    pub scattered_horizontal_lx: f64,
    /// Correlated colour temperature of the zenith radiance (K): the Planckian temperature whose
    /// CIE 1960 (u, v) is nearest to the zenith's, over 1000–40000 K.
    /// `None` when the colour has no correlated temperature (see [`closest_planckian_cct`]).
    pub zenith_cct_k: Option<f64>,
    /// Chromaticity (x, y) of the zenith radiance, CIE 1931.
    pub zenith_xy: [f64; 2],
}

/// Summary of the sky: horizontal irradiances, illuminances and the zenith colour temperature.
///
/// `ground_t` is the ground transmittance of the direct sun per wavelength ([`ground_transmittance`]).
///
/// Terms: PH-08-059, PH-08-024
pub fn summarize(
    table: &SkyTable,
    north_rad: f64,
    sun: Vec3<f64>,
    sun_irradiance: &[f64],
    ground_t: &[f64],
    nm: &[f64],
) -> SkySummary {
    let wl: Vec<Length> = nm.iter().map(|&x| Length::new(x * 1e-9)).collect();
    let up = Vec3::new(0.0, 1.0, 0.0);
    // Upper hemisphere quadrature: midpoints in elevation, uniform in azimuth.
    let (n_e, n_a) = (48usize, 96usize);
    let mut e_sky = vec![0.0; nm.len()];
    let north = Vec3::new(north_rad.cos(), 0.0, north_rad.sin());
    let y_axis = up.cross(north);
    for i in 0..n_e {
        let el = (i as f64 + 0.5) * std::f64::consts::FRAC_PI_2 / n_e as f64;
        let del = std::f64::consts::FRAC_PI_2 / n_e as f64;
        for jj in 0..n_a {
            let az = (jj as f64 + 0.5) * std::f64::consts::TAU / n_a as f64;
            let daz = std::f64::consts::TAU / n_a as f64;
            let d = (north * az.cos() + y_axis * az.sin()) * el.cos() + up * el.sin();
            let w = el.cos() * del * daz * el.sin();
            for (k, &lam) in wl.iter().enumerate() {
                e_sky[k] += w * table.map.radiance(lam, d).value();
            }
        }
    }
    let zenith: Vec<f64> = wl
        .iter()
        .map(|&lam| table.map.radiance(lam, up).value())
        .collect();
    let direct: Vec<f64> = (0..nm.len())
        .map(|k| sun_irradiance[k] * ground_t[k] * sun.y.max(0.0))
        .collect();
    let cmf = cie1931_2deg();
    let ybar: Vec<f64> = wl.iter().map(|&l| cmf.eval(l)[1]).collect();
    let lux = |v: &[f64]| {
        let weighted: Vec<f64> = v.iter().zip(&ybar).map(|(a, b)| a * b).collect();
        LUMINOUS_EFFICACY_LM_PER_W * trapezoid(nm, &weighted)
    };
    let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
    for (k, &l) in wl.iter().enumerate() {
        let c = cmf.eval(l);
        x += c[0] * zenith[k];
        y += c[1] * zenith[k];
        z += c[2] * zenith[k];
    }
    let s = x + y + z;
    let zenith_xy = [x / s, y / s];
    let cct = closest_planckian_cct([x, y, z], &wl, cmf);
    SkySummary {
        direct_horizontal_w_m2: trapezoid(nm, &direct),
        scattered_horizontal_w_m2: trapezoid(nm, &e_sky),
        direct_horizontal_lx: lux(&direct),
        scattered_horizontal_lx: lux(&e_sky),
        zenith_cct_k: cct,
        zenith_xy,
    }
}

/// Second radiation constant `c₂ = hc/k` (m K), CODATA 2018 (exact in the 2019 SI).
const C2_M_K: f64 = 1.438_776_877e-2;

/// Correlated colour temperature as the nearest point of the Planckian locus in the CIE 1960
/// (u, v) diagram, from the sky's XYZ (unnormalised sums over the wavelength grid `wl`).
///
/// This is the minimum-distance definition. McCamy's cubic fit is accurate only near the locus,
/// and a clear sky lies far from it, so the fit is not used.
///
/// Terms: PH-08-059
fn closest_planckian_cct(
    xyz: [f64; 3],
    wl: &[Length],
    cmf: &echo_core::spectral::cie::Cmf,
) -> Option<f64> {
    let uv = |v: [f64; 3]| {
        let d = v[0] + 15.0 * v[1] + 3.0 * v[2];
        (4.0 * v[0] / d, 6.0 * v[1] / d)
    };
    let (u0, v0) = uv(xyz);
    let mut best = (f64::INFINITY, 0.0);
    let mut t = 1000.0_f64;
    while t <= 40_000.0 {
        let mut xyz_bb = [0.0_f64; 3];
        for &l in wl {
            let lam = l.value();
            let b = lam.powi(-5) / ((C2_M_K / (lam * t)).exp() - 1.0);
            let c = cmf.eval(l);
            for j in 0..3 {
                xyz_bb[j] += c[j] * b;
            }
        }
        let (u, v) = uv(xyz_bb);
        let dist = (u - u0).hypot(v - v0);
        if dist < best.0 {
            best = (dist, t);
        }
        t *= 1.002;
    }
    // The nearest point is the end of the search range, or it is farther than the limit within
    // which a correlated temperature is defined (CIE 15: Δuv ≤ 0.05).
    (best.0 <= 0.05 && best.1 * 1.002 <= 40_000.0).then_some(best.1)
}

/// Trapezoid integral over `nm` of `values` per nm (`values` per metre times 1e-9 m per nm).
fn trapezoid(nm: &[f64], values: &[f64]) -> f64 {
    nm.windows(2)
        .zip(values.windows(2))
        .map(|(a, v)| 0.5 * (v[0] + v[1]) * (a[1] - a[0]) * 1e-9)
        .sum()
}

/// Spectrum of the solar transmittance at the ground on the sky grid, for
/// [`SunDisk::with_transmittance`].
///
/// Terms: PH-08-087, PH-08-093
pub fn transmittance_spectrum(ground_t: &[f64]) -> Result<Spectrum, CliError> {
    let points: Vec<(Length, f64)> = sky_wavelengths_nm()
        .iter()
        .zip(ground_t)
        .map(|(&nm, &t)| (Length::new(nm * 1e-9), t))
        .collect();
    Spectrum::new(&points).map_err(err)
}

/// The physical sky of a scene: the environment map, the solar transmittance of the disk, and the
/// record for the metadata.
///
/// Terms: PH-08-024, PH-08-087, PH-08-106
pub struct PhysicalSky {
    /// Environment map of the sky (and of the ground below the horizon).
    pub map: EnvironmentMap,
    /// Transmittance of the direct sunlight to the ground, on the sky grid, for the solar disk.
    pub sun_transmittance: Spectrum,
    /// Record for the metadata.
    pub record: AtmosRecord,
}

/// What the render's metadata records about the physical sky (T-0078).
///
/// Terms: PH-18-054, PH-08-024
#[derive(Debug, Clone, PartialEq)]
pub struct AtmosRecord {
    /// Place and time of the render.
    pub place: Place,
    /// Sun of the render.
    pub sun: SunGeometry,
    /// Model name, as written in the scene.
    pub model: String,
    /// Settings of the sky table.
    pub grid: SkyGrid,
    /// Number of `trace_sky` runs.
    pub runs: usize,
    /// Largest and median relative standard errors of `I` over the table's sky nodes.
    pub max_relative_std_error: f64,
    /// Median relative standard error of `I` over the sky nodes.
    pub median_relative_std_error: f64,
    /// Photometric and colour summary.
    pub summary: SkySummary,
    /// Ground transmittance of the direct sun at 550 nm.
    pub transmittance_550nm: f64,
    /// Ratio `T(360 nm) / T(830 nm)` of the ground transmittance of the direct sun. The disk's
    /// transmittance is spectral only: the variation over the disk's altitude (below 5°) is not
    /// modelled, and this ratio records the spectral range that is used.
    pub transmittance_ratio_360_830: f64,
    /// Parameters in effect for the atmosphere (`env.atmos.*`, `env.planet.mean_radius`).
    pub surface_pressure_pa: f64,
    /// Ozone column scale in effect.
    pub ozone_column_scale: f64,
    /// Temperature offset in effect (K).
    pub temperature_offset_k: f64,
    /// CO₂ volume fraction in effect.
    pub co2_fraction: f64,
    /// Number of nodes of the atmosphere profile.
    pub profile_nodes: usize,
    /// Whether the direct sunlight and the Sun's position follow the refracted ray (T-0089).
    pub refraction: bool,
}

/// Builds the physical sky of a scene: the atmosphere, the solar irradiance and transmittance, the
/// sky table, and the record. `sun_disk` is the disk without transmittance.
///
/// With `refraction` (T-0089) the direct sunlight is attenuated along the refracted ray, and the
/// sky table and the direct term use the apparent direction. The caller must build `sun_disk` with
/// [`sun_disk_direction`] and the same flag, so that the disk and the sky share the direction.
/// With `refraction = false` the result is the straight-line one, bit for bit as before T-0089.
///
/// Terms: PH-08-024, PH-08-087, PH-08-106, PH-18-054, PH-08-107
pub fn physical_sky(
    params: &ParamSet,
    place: &Place,
    earth: &EarthModel,
    section: &crate::config::AtmosphereSection,
    sun_disk: &SunDisk,
    refraction: bool,
) -> Result<PhysicalSky, CliError> {
    if section.model != "us1976" {
        return Err(CliError(format!(
            "unknown atmosphere model: {} (only us1976)",
            section.model
        )));
    }
    let sun = sun_geometry(place, earth)?;
    let model = atmosphere_model(params)?;
    let spectral = spectral_atmospheres(&model)?;
    let nm = sky_wavelengths_nm();
    let e_n = solar_normal_irradiance(sun_disk, &nm);
    let dir = sun_disk_direction(&model, &sun, refraction)?;
    let ground_t = if refraction {
        ground_transmittance_refracted(&model, &spectral, &sun)?
    } else {
        ground_transmittance(&spectral, model.radius_m, sun.direction)
    };
    let direct_h: Vec<f64> = e_n
        .iter()
        .zip(&ground_t)
        .map(|(e, t)| e * t * dir.y)
        .collect();
    let north_rad = place.north_azimuth_deg.to_radians();
    let grid = SkyGrid {
        ground_albedo: section.ground_albedo,
        paths: section.paths,
        seed: section.seed,
        azimuth_nodes: section.azimuth_nodes,
    };
    let table = sky_table(
        &spectral,
        model.radius_m,
        dir,
        north_rad,
        &e_n,
        &direct_h,
        &grid,
    )?;
    let summary = summarize(&table, north_rad, dir, &e_n, &ground_t, &nm);
    let sun_transmittance = transmittance_spectrum(&ground_t)?;
    let i550 = nm
        .iter()
        .position(|&x| (x - 550.0).abs() < 1e-9)
        .unwrap_or(0);
    let record = AtmosRecord {
        place: *place,
        sun,
        model: section.model.clone(),
        refraction,
        grid,
        runs: table.runs,
        max_relative_std_error: table.max_relative_std_error,
        median_relative_std_error: table.median_relative_std_error,
        summary,
        transmittance_550nm: ground_t[i550],
        transmittance_ratio_360_830: ground_t[0]
            / ground_t[ground_t.len() - 1].max(f64::MIN_POSITIVE),
        surface_pressure_pa: params
            .get::<Pressure>("env.atmos.surface_pressure")
            .map_err(err)?
            .value(),
        ozone_column_scale: params
            .get_f64("env.atmos.ozone.column.scale")
            .map_err(err)?,
        temperature_offset_k: params
            .get::<Temperature>("env.atmos.temperature_offset")
            .map_err(err)?
            .value(),
        co2_fraction: model.co2_fraction,
        profile_nodes: model.profile.nodes().len(),
    };
    Ok(PhysicalSky {
        map: table.map,
        sun_transmittance,
        record,
    })
}

/// Radiance of the table at a direction, for tests and the dome image (I, Q, U).
pub fn radiance_at(table: &SkyTable, lambda_m: f64, dir: Vec3<f64>) -> [f64; 3] {
    let v = table.map.radiance_stokes(Length::new(lambda_m), dir);
    [v[0].value(), v[1].value(), v[2].value()]
}
