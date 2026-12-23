//! Moon image of a place and a time (T-0098): the phase, the earthshine, the sky behind it and the
//! atmosphere between it and the observer, drawn through a narrow field (default 1°).
//!
//! # Geometry (ICRS, geocentric unless noted)
//! - Observer `o` from [`observer_position_icrs`], zenith from [`zenith_icrs`], Moon `m` and Sun `s`
//!   from [`Ephemeris::light_time_geocentric_si`] (light time included).
//! - Phase angle `g`: angle at the Moon between the Sun and the observer. Illuminated fraction
//!   `k = (1 + cos g)/2` with the exact positions ([`illuminated_fraction`]).
//! - Bright-limb position angle: the position angle (from the true-of-date north pole, east of
//!   north) of the Sun seen from the Moon, projected on the sky. Same convention as Horizons'
//!   sub-solar position angle (quantity 16).
//! - Altitude and compass azimuth of the Moon: from the horizontal frame of the site, with the
//!   ICRS pole (the same convention as `echo_cosmos::eclipse`).
//!
//! # Surface (reference, Hapke)
//! The Moon is a uniform sphere: no maria, no highlands, no libration. Each point of the disk
//! has normal `n`. The reflected radiance from the Sun is `f_r(i, e, g) E_moon μ0` with the Hapke
//! BRDF of the ROLO-fitted regolith ([`echo_optmat::regolith::RoloHapkeTable`], default). The
//! solar irradiance at the Moon is `E_1au (1 au / d_MS)²`.
//!
//! # Earthshine
//! The Earth is a Lambert sphere with albedo [`EARTH_BOND_ALBEDO`]. Its irradiance on a point of
//! the Moon, `E_E(n) = (A/π) E_sun(Earth) G(n)`, is a quadrature over the Earth's hemisphere facing
//! the Moon. The reflected radiance uses the same Hapke BRDF with the Earth direction as the source
//! (`f_r(i_E, e, g_E) E_E`, the point-source approximation at the Earth's centre).
//!
//! # Atmosphere and sky
//! The sky is the physical sky of [`crate::atmos::physical_sky`] (the same as the sky dome). The
//! light of the Moon is multiplied by the transmittance along the ray (refracted when the scene
//! says so). The Moon's apparent position is shifted by the refraction at 550 nm, and the
//! image is placed there (the shading uses the same apparent line of sight, a second-order effect).
//!
//! # Output (all in `dir`)
//! - `moon_preview.ppm`: sRGB preview. Linear sRGB (D65 matrix) of the luminance-weighted spectrum,
//!   divided by the scene's `white_luminance_cd_m2` (a display choice, recorded in the metadata).
//! - `metadata.json`: geometry, magnitude outside the atmosphere, the luminance of the lit and
//!   unlit parts of the disk, and the list of what is not modelled.
//!
//! Terms: PH-18-053, PH-08-024, PH-08-087, PH-18-054

use std::f64::consts::{PI, TAU};
use std::fs;
use std::path::Path;

use echo_core::math::Vec3;
use echo_core::spectral::cie::cie1931_2deg;
use echo_core::units::{Length, Time};
use echo_cosmos::earth::EarthModel;
use echo_cosmos::eclipse::{Geodetic, illuminated_fraction, observer_position_icrs, zenith_icrs};
use echo_cosmos::ephemeris::{Body, Ephemeris};
use echo_cosmos::precession::{mat_vec, precession_matrix, transpose};
use echo_light::integrator::{SunDisk, angular_radius};
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;
use echo_optmat::regolith::{HapkeParams, RoloHapkeTable, brdf, phase_function};
use echo_params::ParamSet;
use serde::Deserialize;
use serde_json::json;

use crate::atmos::{self, LUMINOUS_EFFICACY_LM_PER_W, Place, SunGeometry};
use crate::config::{AtmosphereSection, Meta, PlaceTimeSection};
use crate::{CliError, err};

/// Visual magnitude of the Sun at 1 au, `V(1,0)`. NASA NSSDC Sun fact sheet
/// (https://nssdc.gsfc.nasa.gov/planetary/factsheet/sunfact.html), "Visual magnitude V(1,0) −26.74".
/// Used as the zero point of the magnitudes (the Sun's spectrum weighted by ȳ(λ)).
pub const SUN_VISUAL_MAGNITUDE_1AU: f64 = -26.74;

/// Bond albedo of the Earth, 0.294, NASA NSSDC Earth fact sheet
/// (https://nssdc.gsfc.nasa.gov/planetary/factsheet/earthfact.html). Used as the albedo of a
/// Lambert sphere for the earthshine (an assumption: the Earth is not Lambertian). Not registered
/// in `params/` (the lead decides).
pub const EARTH_BOND_ALBEDO: f64 = 0.294;

/// Quadrature of the Earth's hemisphere: steps in `cos α` and in the azimuth.
const EARTH_QUAD_MU: usize = 16;
/// See [`EARTH_QUAD_MU`].
const EARTH_QUAD_PHI: usize = 32;
/// Sub-samples per pixel side for the disk coverage.
const SUBSAMPLES: usize = 4;
/// Steps of the phase function quadrature (the defaults of `regolith::phase_function`).
const PHASE_N_MU: usize = 100;
/// See [`PHASE_N_MU`].
const PHASE_N_PHI: usize = 100;
/// Wavelength step of the sky table (10 nm, in metres): the Riemann sum of the integrals.
const WAVELENGTH_STEP_M: f64 = 10.0e-9;
/// Refraction reference wavelength (nm) for the apparent Moon.
const REFRACTION_REFERENCE_NM: f64 = 550.0;

/// Moon image options (`[moon]` of the scene file).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoonSection {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels. The field of view is the shorter side.
    pub height: usize,
    /// Field of view of the shorter side (degrees).
    pub field_deg: f64,
    /// Luminance (cd m⁻²) that maps to white in the preview. A display choice.
    pub white_luminance_cd_m2: f64,
}

/// A Moon scene file (`scenes/moon.echo.toml`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoonFile {
    /// Title and note.
    #[serde(default)]
    pub meta: Meta,
    /// Place and time.
    pub place_time: PlaceTimeSection,
    /// Physical atmosphere (the same as the sky dome).
    pub atmosphere: AtmosphereSection,
    /// Image options.
    pub moon: MoonSection,
}

/// Position of the Moon, the Sun and the observer at one time (ICRS, m, observer-based angles).
///
/// Terms: PH-18-053
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoonGeometry {
    /// `TT` of the render (s from J2000.0).
    pub tt_seconds_j2000: f64,
    /// True (geometric, topocentric) altitude of the Moon (rad).
    pub altitude_rad: f64,
    /// Compass azimuth of the Moon from north towards east (rad, `[0, 2π)`).
    pub compass_azimuth_rad: f64,
    /// Illuminated fraction `k = (1 + cos g)/2` of the Moon's disk, as seen by the observer.
    pub illuminated_fraction: f64,
    /// Phase angle `g` (Sun–Moon–observer), rad.
    pub phase_angle_rad: f64,
    /// Position angle of the bright limb (the Sun seen from the Moon), rad, east of north.
    pub bright_limb_pa_rad: f64,
    /// Observer–Moon distance (m).
    pub moon_distance_m: f64,
    /// Moon–Sun distance (m).
    pub sun_moon_distance_m: f64,
    /// Observer–Sun distance (m).
    pub sun_distance_m: f64,
}

/// Local north, east and zenith of the site in ICRS (the Earth's axis is the ICRS z axis).
fn local_frame(site: Geodetic, t_tt: f64, delta_t: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let zen = zenith_icrs(site, Time::new(t_tt), Time::new(delta_t));
    let north = normalize(sub([0.0, 0.0, 1.0], scale(zen, zen[2])));
    let east = cross(north, zen);
    (zen, north, east)
}

/// Geometry of the Moon as seen from `site` at `t_tt` (s from J2000.0 TT), with `delta_t` (TT−UT1).
///
/// Terms: PH-18-053, PH-18-054
pub fn moon_geometry(
    ephem: &Ephemeris,
    site: Geodetic,
    height_m: f64,
    t_tt: f64,
    delta_t: f64,
) -> Result<MoonGeometry, CliError> {
    let t = Time::new(t_tt);
    let o = to_si(observer_position_icrs(
        site,
        height_m,
        t,
        Time::new(delta_t),
    ));
    let m = ephem.light_time_geocentric_si(Body::Moon, t).map_err(err)?;
    let s = ephem.light_time_geocentric_si(Body::Sun, t).map_err(err)?;
    let (zen, north, east) = local_frame(site, t_tt, delta_t);
    let mo = sub(m, o);
    let c = normalize(mo);
    let altitude = dot(c, zen).clamp(-1.0, 1.0).asin();
    let compass = dot(c, east).atan2(dot(c, north)).rem_euclid(TAU);
    let k = illuminated_fraction(to_len(s), to_len(m), to_len(o));
    let sun_from_moon = sub(s, m);
    let obs_from_moon = sub(o, m);
    let g = angle(sun_from_moon, obs_from_moon);
    // Position angle with the true-of-date north pole (Horizons' reference for quantity 16).
    let pole = mat_vec(&transpose(&precession_matrix(t)), [0.0, 0.0, 1.0]);
    let north_sky = normalize(sub(pole, scale(c, dot(pole, c))));
    let east_sky = cross(north_sky, c);
    let sv = normalize(sun_from_moon);
    let pa = dot(sv, east_sky).atan2(dot(sv, north_sky)).rem_euclid(TAU);
    Ok(MoonGeometry {
        tt_seconds_j2000: t_tt,
        altitude_rad: altitude,
        compass_azimuth_rad: compass,
        illuminated_fraction: k,
        phase_angle_rad: g,
        bright_limb_pa_rad: pa,
        moon_distance_m: norm(mo),
        sun_moon_distance_m: norm(sun_from_moon),
        sun_distance_m: norm(sub(s, o)),
    })
}

/// Visual magnitude of the Moon outside the atmosphere (`V`), from the Hapke disk-integrated
/// reflectance `Φ(λ, g)` weighted by the Sun's spectrum `E_1au(λ)` and the photopic ȳ(λ):
/// `m = −26.74 − 2.5 log10[(1 au / d_MS)² (R / Δ)² Φ_V(g)]`.
///
/// `nm` are the wavelengths (nm) of `e1au` (W m⁻² m⁻¹ at 1 au). The Sun's V magnitude is the
/// anchor; the photopic ȳ(λ) stands in for the Johnson V band (a difference of this kind is not
/// modelled and is listed in the metadata).
///
/// Terms: PH-18-053
pub fn visual_magnitude(
    table: &RoloHapkeTable,
    nm: &[f64],
    e1au: &[f64],
    phase_rad: f64,
    moon_distance_m: f64,
    sun_moon_distance_m: f64,
    moon_radius_m: f64,
) -> Result<f64, CliError> {
    let cmf = cie1931_2deg();
    let mut num = 0.0;
    let mut den = 0.0;
    for (k, &nm_k) in nm.iter().enumerate() {
        let p = table.params_at(Length::new(nm_k * 1e-9)).map_err(err)?;
        let y = cmf.eval(Length::new(nm_k * 1e-9))[1];
        let w = e1au[k] * y;
        num += w * phase_function(&p, phase_rad, PHASE_N_MU, PHASE_N_PHI);
        den += w;
    }
    let phi_v = num / den;
    let ratio =
        (AU_M / sun_moon_distance_m).powi(2) * (moon_radius_m / moon_distance_m).powi(2) * phi_v;
    Ok(SUN_VISUAL_MAGNITUDE_1AU - 2.5 * ratio.log10())
}

/// Astronomical unit (m), IAU 2012 (the value of `astro.au`).
const AU_M: f64 = 149_597_870_700.0;

/// Earth-light factor `G(n)` at the Moon point with unit normal `n` (dimensionless): the
/// irradiance from the Earth, `E_E = (A/π) E_sun(Earth) G`.
///
/// `G = R_E² ∫ max(u·ŝ, 0) max(n·ω, 0) max(−u·ω, 0) / |Q−P|² dΩ_u`, with the Earth point `Q = R_E u`
/// (the Earth at the origin), the Moon point `P = m + R_M n`, `ω = (Q−P)/|Q−P|`, and the Sun
/// direction `ŝ` from the Earth. The integral runs over the Earth's hemisphere facing the Moon.
///
/// Terms: PH-18-053
pub fn earth_light_factor(
    n: [f64; 3],
    moon: [f64; 3],
    sun_hat: [f64; 3],
    r_moon: f64,
    r_earth: f64,
) -> f64 {
    let e_hat = normalize(moon);
    let a = if e_hat[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let e1 = normalize(cross(e_hat, a));
    let e2 = cross(e_hat, e1);
    let p = add(moon, scale(n, r_moon));
    let mut sum = 0.0;
    for k in 0..EARTH_QUAD_MU {
        let mu = (k as f64 + 0.5) / EARTH_QUAD_MU as f64;
        let sin_a = (1.0 - mu * mu).sqrt();
        for j in 0..EARTH_QUAD_PHI {
            let phi = (j as f64 + 0.5) * TAU / EARTH_QUAD_PHI as f64;
            let (sp, cp) = phi.sin_cos();
            let u = add(
                scale(e_hat, mu),
                scale(add(scale(e1, cp), scale(e2, sp)), sin_a),
            );
            let lit = dot(u, sun_hat).max(0.0);
            if lit == 0.0 {
                continue;
            }
            let q = scale(u, r_earth);
            let v = sub(q, p);
            let d2 = dot(v, v);
            let omega = scale(v, 1.0 / d2.sqrt());
            let sees_earth = dot(n, omega).max(0.0);
            let faces_moon = (-dot(u, omega)).max(0.0);
            sum += lit * sees_earth * faces_moon / d2;
        }
    }
    let d_omega = (1.0 / EARTH_QUAD_MU as f64) * (TAU / EARTH_QUAD_PHI as f64);
    r_earth * r_earth * sum * d_omega
}

/// Summary of a written Moon image, for the caller's report.
#[derive(Debug, Clone, PartialEq)]
pub struct MoonReport {
    /// Geometry at the render time.
    pub geometry: MoonGeometry,
    /// Visual magnitude outside the atmosphere.
    pub magnitude_outside: f64,
    /// Mean luminance (cd m⁻²) of the Moon's lit part in the image.
    pub lit_luminance_cd_m2: f64,
    /// Mean luminance (cd m⁻²) of the Moon's unlit part (earthshine) in the image.
    pub unlit_luminance_cd_m2: f64,
}

/// Renders the Moon image of `file` into `dir`. `utc` overrides the time of `[place_time]`.
///
/// Terms: PH-18-053, PH-08-024, PH-08-087, PH-18-054
pub fn render_moon(
    params: &ParamSet,
    file: &MoonFile,
    utc: Option<&str>,
    dir: &Path,
) -> Result<MoonReport, CliError> {
    let pt = &file.place_time;
    let refraction = file.atmosphere.refraction;
    let utc_text = utc.unwrap_or(&pt.utc);
    let place = Place {
        latitude_deg: pt.latitude_deg,
        longitude_east_deg: pt.longitude_deg,
        height_m: pt.height_m,
        utc_seconds_j2000: atmos::parse_utc(utc_text)?,
        delta_t_s: pt.delta_t_s,
        north_azimuth_deg: pt.north_azimuth_deg,
    };
    let (w, h) = (file.moon.width, file.moon.height);
    let positive = |x: f64| x.partial_cmp(&0.0) == Some(std::cmp::Ordering::Greater);
    if w == 0
        || h == 0
        || !positive(file.moon.white_luminance_cd_m2)
        || !positive(file.moon.field_deg)
    {
        return Err(CliError(
            "moon size, field and white luminance must be positive".into(),
        ));
    }
    let r_moon = params
        .get::<Length>("astro.moon.mean_radius")
        .map_err(err)?
        .value();
    let r_earth = params
        .get::<Length>("astro.earth.mean_radius")
        .map_err(err)?
        .value();
    let r_sun = params.get::<Length>("astro.sun.radius").map_err(err)?;
    let delta_t = pt.delta_t_s;

    // Ephemeris over the same span as the eclipse tests (1971–2026 and beyond).
    let states = echo_cosmos::ephemeris::j2000_initial_states().map_err(err)?;
    let ephem = echo_cosmos::ephemeris::Ephemeris::integrate(
        &states,
        Time::new(-365.25 * 86_400.0),
        Time::new(28.0 * 365.25 * 86_400.0),
    )
    .map_err(err)?;
    let site = Geodetic {
        latitude_rad: pt.latitude_deg.to_radians(),
        longitude_rad: pt.longitude_deg.to_radians(),
    };
    let geo = moon_geometry(
        &ephem,
        site,
        pt.height_m,
        place.utc_seconds_j2000 + delta_t,
        delta_t,
    )?;

    // Sun of the sky (the same call as the dome), and the Moon's geometry in the scene's world frame.
    let earth = EarthModel::from_params(params).map_err(err)?;
    let sun = atmos::sun_geometry(&place, &earth)?;
    let constants = PlanckConstants::from_params(params).map_err(err)?;
    let model = SunModel::from_params(params).map_err(err)?;
    let half_angle = angular_radius(r_sun, sun.distance);
    let atm_model = atmos::atmosphere_model(params)?;
    let disk_direction = atmos::sun_disk_direction(&atm_model, &sun, refraction)?;
    let disk = SunDisk::new(model, constants, disk_direction, half_angle);
    let physical =
        atmos::physical_sky(params, &place, &earth, &file.atmosphere, &disk, refraction)?;
    let map = &physical.map;

    let moon_sg = SunGeometry {
        altitude_rad: geo.altitude_rad,
        compass_azimuth_rad: geo.compass_azimuth_rad,
        direction: world_direction(
            geo.altitude_rad,
            geo.compass_azimuth_rad,
            place.north_azimuth_deg,
        ),
        tt_seconds_j2000: geo.tt_seconds_j2000,
        distance: Length::new(geo.moon_distance_m),
    };
    let spectral = atmos::spectral_atmospheres(&atm_model)?;
    let transmittance = if refraction {
        atmos::ground_transmittance_refracted(&atm_model, &spectral, &moon_sg)?
    } else {
        atmos::ground_transmittance(&spectral, atm_model.radius_m, moon_sg.direction)
    };

    // Solar spectrum at 1 au (sky wavelengths), then scaled by the distances.
    let nm = atmos::sky_wavelengths_nm();
    let au = AU_M;
    let disk_1au = SunDisk::new(
        SunModel::from_params(params).map_err(err)?,
        PlanckConstants::from_params(params).map_err(err)?,
        Vec3::new(0.0, 1.0, 0.0),
        angular_radius(r_sun, Length::new(au)),
    );
    let e1au = atmos::solar_normal_irradiance(&disk_1au, &nm);
    let e_moon: Vec<f64> = e1au
        .iter()
        .map(|e| e * (au / geo.sun_moon_distance_m).powi(2))
        .collect();
    let e_earth: Vec<f64> = e1au
        .iter()
        .map(|e| e * (au / geo.sun_distance_m).powi(2))
        .collect();

    let table = RoloHapkeTable::load().map_err(err)?;
    let hapke: Vec<HapkeParams> = nm
        .iter()
        .map(|&x| table.params_at(Length::new(x * 1e-9)).map_err(err))
        .collect::<Result<_, _>>()?;
    let magnitude_outside = visual_magnitude(
        &table,
        &nm,
        &e1au,
        geo.phase_angle_rad,
        geo.moon_distance_m,
        geo.sun_moon_distance_m,
        r_moon,
    )?;

    // Frame of the image (ICRS vectors), centred on the apparent Moon.
    let (zen, north, east) = local_frame(site, geo.tt_seconds_j2000, delta_t);
    let c_true = normalize(sub(
        ephem
            .light_time_geocentric_si(Body::Moon, Time::new(geo.tt_seconds_j2000))
            .map_err(err)?,
        to_si(observer_position_icrs(
            site,
            pt.height_m,
            Time::new(geo.tt_seconds_j2000),
            Time::new(delta_t),
        )),
    ));
    let c_app = if refraction {
        match atmos::apparent_sun_altitude(&atm_model, &moon_sg, REFRACTION_REFERENCE_NM * 1e-9)? {
            Some(a) => {
                let t_dir = normalize(sub(zen, scale(c_true, dot(zen, c_true))));
                let dh = a - geo.altitude_rad;
                normalize(add(scale(c_true, dh.cos()), scale(t_dir, dh.sin())))
            }
            None => c_true,
        }
    } else {
        c_true
    };
    let up = normalize(sub(zen, scale(c_app, dot(zen, c_app))));
    let right = cross(c_app, up);
    let sun_hat = normalize(sub(
        ephem
            .light_time_geocentric_si(Body::Sun, Time::new(geo.tt_seconds_j2000))
            .map_err(err)?,
        ephem
            .light_time_geocentric_si(Body::Moon, Time::new(geo.tt_seconds_j2000))
            .map_err(err)?,
    ));
    let earth_hat = normalize(scale(
        ephem
            .light_time_geocentric_si(Body::Moon, Time::new(geo.tt_seconds_j2000))
            .map_err(err)?,
        -1.0,
    ));
    let moon_pos = ephem
        .light_time_geocentric_si(Body::Moon, Time::new(geo.tt_seconds_j2000))
        .map_err(err)?;
    let sun_pos = ephem
        .light_time_geocentric_si(Body::Sun, Time::new(geo.tt_seconds_j2000))
        .map_err(err)?;
    let sun_on_earth = normalize(sun_pos);
    let albedo_over_pi = EARTH_BOND_ALBEDO / PI;
    let ang_r = angular_radius(Length::new(r_moon), Length::new(geo.moon_distance_m));
    let half_field = file.moon.field_deg.to_radians() * 0.5;
    let s_px = w.min(h) as f64;

    let cmf = cie1931_2deg();
    let cmf_w: Vec<[f64; 3]> = nm
        .iter()
        .map(|&x| cmf.eval(Length::new(x * 1e-9)))
        .collect();
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    let mut lit_y = (0.0, 0usize);
    let mut unlit_y = (0.0, 0usize);
    let s_frac = 1.0 / (SUBSAMPLES * SUBSAMPLES) as f64;
    for py in 0..h {
        for px in 0..w {
            let centre_x = (2.0 * (px as f64 + 0.5) - w as f64) / s_px * half_field;
            let centre_y = (h as f64 - 2.0 * (py as f64 + 0.5)) / s_px * half_field;
            let dir_centre = to_world(
                normalize(add(c_app, add(scale(right, centre_x), scale(up, centre_y)))),
                zen,
                north,
                east,
                place.north_azimuth_deg,
            );
            let sky: Vec<f64> = nm
                .iter()
                .map(|&x| map.radiance_stokes(Length::new(x * 1e-9), dir_centre)[0].value())
                .collect();
            let mut moon_sum = vec![0.0; nm.len()];
            let mut moon_hits = 0usize;
            for sy in 0..SUBSAMPLES {
                for sx in 0..SUBSAMPLES {
                    let ox = (sx as f64 + 0.5) / SUBSAMPLES as f64;
                    let oy = (sy as f64 + 0.5) / SUBSAMPLES as f64;
                    let x = (2.0 * (px as f64 + ox) - w as f64) / s_px * half_field;
                    let y = (h as f64 - 2.0 * (py as f64 + oy)) / s_px * half_field;
                    let xh = x / ang_r;
                    let yh = y / ang_r;
                    let rho2 = xh * xh + yh * yh;
                    if rho2 > 1.0 {
                        continue;
                    }
                    moon_hits += 1;
                    let zh = (1.0 - rho2).sqrt();
                    let n = sub(add(scale(right, xh), scale(up, yh)), scale(c_app, zh));
                    let mu0 = dot(n, sun_hat);
                    let mu = (-dot(n, c_app)).max(0.0);
                    let g_e = dot(earth_hat, scale(c_app, -1.0)).clamp(-1.0, 1.0).acos();
                    let g_sun = geo.phase_angle_rad;
                    let mu_e = dot(n, earth_hat);
                    let gfac = if mu_e > 0.0 {
                        earth_light_factor(n, moon_pos, sun_on_earth, r_moon, r_earth)
                    } else {
                        0.0
                    };
                    let i_s = mu0.clamp(-1.0, 1.0).acos();
                    let i_e = mu_e.clamp(-1.0, 1.0).acos();
                    let e_ang = mu.clamp(-1.0, 1.0).acos();
                    let mut surface = vec![0.0; nm.len()];
                    for k in 0..nm.len() {
                        let mut l = 0.0;
                        if mu0 > 0.0 && mu > 0.0 {
                            l += e_moon[k] * brdf(&hapke[k], i_s, e_ang, g_sun) * mu0;
                        }
                        if gfac > 0.0 && mu > 0.0 {
                            l += e_earth[k]
                                * albedo_over_pi
                                * gfac
                                * brdf(&hapke[k], i_e, e_ang, g_e);
                        }
                        surface[k] = l * transmittance[k];
                    }
                    let y_sub: f64 = surface
                        .iter()
                        .zip(&cmf_w)
                        .map(|(l, c)| c[1] * l)
                        .sum::<f64>()
                        * LUMINOUS_EFFICACY_LM_PER_W
                        * WAVELENGTH_STEP_M;
                    if mu0 > 0.0 {
                        lit_y.0 += y_sub;
                        lit_y.1 += 1;
                    } else {
                        unlit_y.0 += y_sub;
                        unlit_y.1 += 1;
                    }
                    for k in 0..nm.len() {
                        moon_sum[k] += surface[k];
                    }
                }
            }
            let cover = moon_hits as f64 * s_frac;
            let mut xyz = [0.0_f64; 3];
            for k in 0..nm.len() {
                // The scattering air is between the observer and the Moon, so its light adds to the
                // whole field, the disk included: by day the unlit part has the colour of the sky.
                let l = composite(moon_sum[k], moon_hits, cover, sky[k]);
                let c = cmf_w[k];
                for j in 0..3 {
                    xyz[j] += LUMINOUS_EFFICACY_LM_PER_W * c[j] * l * WAVELENGTH_STEP_M;
                }
            }
            let rgb = xyz_to_linear_srgb(xyz);
            let encoded: [u8; 3] = std::array::from_fn(|c| {
                let v = (rgb[c] / file.moon.white_luminance_cd_m2).clamp(0.0, 1.0);
                (srgb_encode(v) * 255.0).round() as u8
            });
            ppm.extend_from_slice(&encoded);
        }
    }
    let mean = |s: (f64, usize)| if s.1 > 0 { s.0 / s.1 as f64 } else { 0.0 };
    let report = MoonReport {
        geometry: geo,
        magnitude_outside,
        lit_luminance_cd_m2: mean(lit_y),
        unlit_luminance_cd_m2: mean(unlit_y),
    };
    fs::create_dir_all(dir)
        .map_err(|e| CliError(format!("cannot create {}: {e}", dir.display())))?;
    write(dir.join("moon_preview.ppm"), &ppm)?;
    let meta = json!({
        "title": file.meta.title,
        "note": file.meta.note,
        "utc": utc_text,
        "field_deg": file.moon.field_deg,
        "size": [w, h],
        "preview": {
            "white_luminance_cd_m2": file.moon.white_luminance_cd_m2,
            "note": "non-physical display mapping: linear sRGB (D65 matrix) / white, clipped, sRGB transfer",
        },
        "geometry": {
            "tt_seconds_j2000": geo.tt_seconds_j2000,
            "altitude_deg": geo.altitude_rad.to_degrees(),
            "compass_azimuth_deg": geo.compass_azimuth_rad.to_degrees(),
            "illuminated_fraction": geo.illuminated_fraction,
            "phase_angle_deg": geo.phase_angle_rad.to_degrees(),
            "bright_limb_pa_deg": geo.bright_limb_pa_rad.to_degrees(),
            "moon_distance_km": geo.moon_distance_m / 1000.0,
            "sun_moon_distance_au": geo.sun_moon_distance_m / AU_M,
            "sun_distance_au": geo.sun_distance_m / AU_M,
        },
        "magnitude_outside_atmosphere_v": magnitude_outside,
        "luminance_cd_m2": {
            "lit_part_mean": report.lit_luminance_cd_m2,
            "unlit_part_mean_earthshine": report.unlit_luminance_cd_m2,
        },
        "earth_albedo_lambert_assumed": EARTH_BOND_ALBEDO,
        "sun_visual_magnitude_1au": SUN_VISUAL_MAGNITUDE_1AU,
        "atmosphere": output_atmosphere(&physical.record),
        "not_modelled": [
            "the Moon is a uniform Hapke sphere: no maria, highlands, craters or libration",
            "the Earth is a Lambert sphere with the Bond albedo; its phase and clouds are not modelled",
            "the Earth's light is a point source at its centre in the BRDF (the irradiance is integrated)",
            "the magnitude uses the photopic ȳ(λ) as the V band, not the Johnson V filter",
            "the disk is drawn at the apparent centre; limb-to-limb differential refraction is not drawn",
            "moonlight scattered by the atmosphere (the sky is lit by the Sun only, so the night sky around the Moon is black)",
            "stellar aberration and the topocentric light-time of the Moon are not applied",
            "no clouds, aerosols, aurora or night light",
        ],
    });
    let text = serde_json::to_string_pretty(&meta).map_err(err)?;
    write(dir.join("metadata.json"), text.as_bytes())?;
    Ok(report)
}

/// Radiance of a pixel: the mean of the `hits` attenuated Moon samples weighted by the covered
/// fraction, plus the sky radiance over the whole pixel (the sky is in front of the Moon).
///
/// Terms: PH-18-053, PH-08-024
pub fn composite(moon_sum: f64, hits: usize, cover: f64, sky: f64) -> f64 {
    let moon = if hits > 0 {
        moon_sum / hits as f64
    } else {
        0.0
    };
    cover * moon + sky
}

/// Atmosphere block of the metadata (the same as the dome).
fn output_atmosphere(record: &atmos::AtmosRecord) -> serde_json::Value {
    crate::output::atmosphere_metadata(record)
}

/// World direction (scene frame) of a point at altitude `alt` and compass azimuth `az`.
fn world_direction(alt: f64, az: f64, north_azimuth_deg: f64) -> Vec3<f64> {
    let phi = north_azimuth_deg.to_radians() + az;
    let (sh, ch) = alt.sin_cos();
    let (sp, cp) = phi.sin_cos();
    Vec3::new(ch * cp, sh, ch * sp)
}

/// World direction of an ICRS unit vector `d` at the site.
fn to_world(
    d: [f64; 3],
    zen: [f64; 3],
    north: [f64; 3],
    east: [f64; 3],
    north_azimuth_deg: f64,
) -> Vec3<f64> {
    let alt = dot(d, zen).clamp(-1.0, 1.0).asin();
    let az = dot(d, east).atan2(dot(d, north)).rem_euclid(TAU);
    world_direction(alt, az, north_azimuth_deg)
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

fn to_si(v: [Length; 3]) -> [f64; 3] {
    v.map(|x| x.value())
}

fn to_len(v: [f64; 3]) -> [Length; 3] {
    v.map(Length::new)
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f64; 3], k: f64) -> [f64; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn normalize(a: [f64; 3]) -> [f64; 3] {
    scale(a, 1.0 / norm(a))
}

fn angle(a: [f64; 3], b: [f64; 3]) -> f64 {
    dot(normalize(a), normalize(b)).clamp(-1.0, 1.0).acos()
}
