//! Labs of T-0358: wave optics, subsurface scattering, retroreflection, ambient occlusion,
//! crepuscular rays and earthshine.
//!
//! Terms: PH-08-003, PH-08-081, PH-08-082, PH-08-088, PH-08-111, PH-08-116

use std::f64::consts::{PI, TAU};

use echo_core::math::Vec3;
use echo_core::units::{Length, Temperature};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use echo_optmat::regolith::{self, HapkeParams, MoonParamsFile};
use echo_optmat::thinfilm::{Polarization, response};
use echo_optmat::wave_optics::aperture::multi_slit_intensity;
use echo_params::ParamSet;

use crate::appearance::ao::ambient_occlusion;
use crate::appearance::bssrdf::{DiffusionMedium, MonteCarloOptions, transport_monte_carlo};
use crate::appearance::crepuscular::{MiePhase, SlabMedium, single_scatter_radiance};
use crate::appearance::earthshine::{
    earth_irradiance_at_moon, lambert_sphere_disk_reflectance, moon_element_radiance,
};
use crate::appearance::retro::{
    ball_lens_focal_distance, ball_lens_focus_x, bead_retro_return_fraction, retro_lobe,
    trace_corner_cube,
};
use crate::appearance::wave::{
    WATER_FILM_INDEX, blazed_order_efficiency, free_film_reflectance, free_film_stack,
};
use crate::geometry::{Plane, Ray, Shape, Sphere};

// Parameter ids of `params/light/appearance.toml` and the physical constants they use.
const FILM_THICKNESS: &str = "light.appearance.film_thickness";
const GRATING_PITCH: &str = "light.appearance.grating_pitch";
const SKIN_SCATTER: &str = "light.appearance.skin_scatter";
const SKIN_ABSORPTION: &str = "light.appearance.skin_absorption";
const SKIN_INDEX: &str = "light.appearance.skin_index";
const RETRO_LOBE_WIDTH: &str = "light.appearance.retro_lobe_width";
const BEAD_INDEX: &str = "light.appearance.bead_index";
const AO_RADIUS: &str = "light.appearance.ao_occluder_radius";
const AO_GAP: &str = "light.appearance.ao_occluder_gap";
const HAZE_SCATTERING: &str = "light.appearance.haze_scattering";
const AEROSOL_RADIUS: &str = "light.appearance.aerosol_radius";
const AEROSOL_INDEX: &str = "light.appearance.aerosol_index";
const EARTH_ALBEDO: &str = "light.appearance.earth_albedo";
const MOON_ALBEDO_SCALE: &str = "light.appearance.moon_albedo_scale";
const MOON_ROUGHNESS_SCALE: &str = "light.appearance.moon_roughness_scale";
const CONST_H: &str = "const.h";
const CONST_C: &str = "const.c";
const CONST_K_B: &str = "const.k_B";
const EARTH_RADIUS: &str = "astro.earth.mean_radius";
const MOON_DISTANCE: &str = "astro.moon.semi_major_axis";

const TERM_WAVE: &[&str] = &["PH-08-003"];
const TERM_SSS: &[&str] = &["PH-08-081"];
const TERM_RETRO: &[&str] = &["PH-08-082"];
const TERM_AO: &[&str] = &["PH-08-088"];
const TERM_CREP: &[&str] = &["PH-08-111"];
const TERM_EARTH: &[&str] = &["PH-08-116"];

fn nm(x: f64) -> Length {
    Length::new(x * 1e-9)
}

fn lambda_nm(x: f64) -> f64 {
    x * 1e-9
}

/// XYZ of a blackbody spectrum at `temperature`, normalized so that Y = 1. The chromaticity
/// is the blackbody colour and the scale factor is the Y integral of the spectrum.
fn normalized_blackbody_xyz(
    constants: &PlanckConstants,
    temperature: f64,
) -> Result<[f64; 3], LabError> {
    let t = Temperature::new(temperature);
    let raw = xyz_of(|nm_value| spectral_radiance(constants, nm(nm_value), t).to_w_per_sr_m2_nm());
    if !(raw[1].is_finite() && raw[1] > 0.0) {
        return Err(LabError("blackbody XYZ has no luminance".into()));
    }
    Ok([raw[0] / raw[1], 1.0, raw[2] / raw[1]])
}

fn normalized_equal_energy_xyz() -> [f64; 3] {
    let raw = xyz_of(|_| 1.0);
    [raw[0] / raw[1], 1.0, raw[2] / raw[1]]
}

/// T-0358 wave-optics lab: thin-film interference colours as thickness varies and the
/// white-light diffraction pattern of a multi-slit grating.
fn wave_optics(p: &ParamSet) -> Result<LabOutput, LabError> {
    let thickness = p.si_value(FILM_THICKNESS)?;
    let pitch = p.si_value(GRATING_PITCH)?;
    if !(thickness.is_finite() && thickness > 0.0) {
        return Err(LabError(format!("bad film thickness {thickness}")));
    }
    if !(pitch.is_finite() && pitch > 0.0) {
        return Err(LabError(format!("bad grating pitch {pitch}")));
    }

    // Soap film wedge: thickness varies from 0.5 to 1.5 times the parameter across the frame.
    let (w_film, h_film) = (280usize, 140usize);
    let mut xyz_film = vec![[0.0; 3]; w_film * h_film];
    for y in 0..h_film {
        for x in 0..w_film {
            let frac = x as f64 / (w_film - 1) as f64;
            let d = thickness * (0.5 + frac);
            let stack = free_film_stack(d, WATER_FILM_INDEX).map_err(echo_lab::lab_err)?;
            let mut xyz = [0.0; 3];
            for (nm_value, cmf) in echo_core::spectral::cie1931_2deg().rows() {
                let wavelength = Length::new(lambda_nm(nm_value));
                let rs = response(&stack, 0.0, wavelength, Polarization::S)
                    .map_err(|e| LabError(format!("film s response: {e:?}")))?;
                let rp = response(&stack, 0.0, wavelength, Polarization::P)
                    .map_err(|e| LabError(format!("film p response: {e:?}")))?;
                let r = 0.5 * (rs.reflectance + rp.reflectance);
                for k in 0..3 {
                    xyz[k] += r * cmf[k];
                }
            }
            xyz_film[y * w_film + x] = xyz;
        }
    }
    let white_film = xyz_film
        .iter()
        .map(|v| v[1])
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let film_image = LabImage::from_xyz_lit(
        "soap_film_colours",
        "thin-film reflectance under equal-energy white light; white = peak luminance of the frame",
        w_film,
        h_film,
        &xyz_film,
        white_film,
        echo_lab::color::equal_energy(),
    )?;

    // White-light diffraction pattern of a 6-slit grating with slit width pitch / 4.
    let (w_grat, h_grat) = (1056usize, 132usize);
    let theta_max = 0.55_f64;
    let xyz_white = normalized_equal_energy_xyz();
    let mut xyz_grat = vec![[0.0; 3]; w_grat * h_grat];
    let mut columns = vec![[0.0; 3]; w_grat];
    for (x, column) in columns.iter_mut().enumerate() {
        let theta = -theta_max + 2.0 * theta_max * x as f64 / (w_grat - 1) as f64;
        let mut lum = [0.0; 3];
        for (nm_value, cmf) in echo_core::spectral::cie1931_2deg().rows() {
            let wavelength = Length::new(lambda_nm(nm_value));
            let a = Length::new(pitch);
            let w = Length::new(0.25 * pitch);
            let intensity = multi_slit_intensity(6, a, w, wavelength, theta)
                .map_err(|e| LabError(format!("grating intensity: {e:?}")))?;
            for k in 0..3 {
                lum[k] += intensity * cmf[k];
            }
        }
        *column = lum;
    }
    let white_grat = columns
        .iter()
        .map(|v| v[1])
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    for y in 0..h_grat {
        for x in 0..w_grat {
            xyz_grat[y * w_grat + x] = columns[x].map(|v| v / white_grat);
        }
    }
    let grating_image = LabImage::from_xyz(
        "grating_white_light",
        "white-light Fraunhofer pattern of a 6-slit grating (angle -0.55..0.55 rad horizontally); white = peak luminance",
        w_grat,
        h_grat,
        &xyz_grat,
        1.0,
    )?;

    // Checks: Airy closed form (independent of the transfer matrix), and R + T = 1.
    let lambda0 = 550e-9;
    let r_model =
        free_film_reflectance(thickness, WATER_FILM_INDEX, lambda0).map_err(echo_lab::lab_err)?;
    let r01 = (1.0 - WATER_FILM_INDEX) / (1.0 + WATER_FILM_INDEX);
    let r12 = (WATER_FILM_INDEX - 1.0) / (WATER_FILM_INDEX + 1.0);
    let phase = 2.0 * TAU * WATER_FILM_INDEX * thickness / lambda0;
    let cos_d = phase.cos();
    let numer = r01 * r01 + r12 * r12 + 2.0 * r01 * r12 * cos_d;
    let denom = 1.0 + r01 * r01 * r12 * r12 + 2.0 * r01 * r12 * cos_d;
    let r_airy = numer / denom;
    let stack0 = free_film_stack(thickness, WATER_FILM_INDEX).map_err(echo_lab::lab_err)?;
    let s0 = response(&stack0, 0.0, Length::new(lambda0), Polarization::S)
        .map_err(|e| LabError(format!("film response: {e:?}")))?;
    let energy = s0.reflectance + s0.transmittance;
    let phase_cycles = 1.3;
    let order_sum: f64 = (-1000..=1000)
        .map(|m| blazed_order_efficiency(phase_cycles, m))
        .sum();

    let mut output = LabOutput::default();
    output.images.push(film_image);
    output.images.push(grating_image);
    output.series.push(Series::new(
        "grating_first_order_angle",
        "wavelength (nm)",
        "diffraction angle (rad)",
        (380..=780)
            .step_by(20)
            .map(|nm_value| {
                let theta = (nm_value as f64 * 1e-9 / pitch).clamp(-1.0, 1.0).asin();
                (nm_value as f64, theta)
            })
            .collect(),
    ));
    output.checks.push(Check::relative(
        "thin-film reflectance vs Airy closed form",
        TERM_WAVE,
        (
            Evidence::Analytic,
            "Airy reflectance (r01^2+r12^2+2 r01 r12 cos 2δ)/(1+r01^2 r12^2+2 r01 r12 cos 2δ), independent of the transfer matrix",
        ),
        r_model,
        r_airy,
        1e-10,
    ));
    output.checks.push(Check::absolute(
        "lossless film energy R + T",
        TERM_WAVE,
        (
            Evidence::Invariant,
            "a lossless film conserves power: R + T = 1",
        ),
        energy,
        1.0,
        1e-9,
    ));
    output.checks.push(Check::absolute(
        "blazed grating order energy sum",
        TERM_WAVE,
        (
            Evidence::Invariant,
            "Parseval: sum over all orders of sinc^2(Φ − m) = 1",
        ),
        order_sum,
        1.0,
        5e-4,
    ));
    let _ = xyz_white; // white-light spectrum is equal-energy; only the equal-energy XYZ is used
    Ok(output)
}

/// T-0358 subsurface-scattering lab: dipole diffusion versus a Monte Carlo random walk, and
/// a camera image of the diffuse halo around a narrow beam.
fn subsurface(p: &ParamSet) -> Result<LabOutput, LabError> {
    let mu_a = p.si_value(SKIN_ABSORPTION)?;
    let mu_s = p.si_value(SKIN_SCATTER)?;
    let index = p.si_value(SKIN_INDEX)?;
    let medium = DiffusionMedium::new(mu_a, mu_s, index).map_err(echo_lab::lab_err)?;

    let edges: Vec<f64> = vec![
        0.0, 0.5e-3, 1.0e-3, 2.0e-3, 4.0e-3, 8.0e-3, 16.0e-3, 32.0e-3,
    ];
    let mc = transport_monte_carlo(
        &medium,
        &edges,
        &MonteCarloOptions {
            photons: 4000,
            seed: 0x0035_8081,
            max_steps: 4000,
        },
    )
    .map_err(echo_lab::lab_err)?;

    // Camera image of the halo: a plane seen from above around the incident spot.
    let (w_img, h_img) = (144usize, 144usize);
    let half_extent = 0.008_f64;
    let white = normalized_equal_energy_xyz();
    let mut xyz = vec![[0.0; 3]; w_img * h_img];
    let mut max_y = 0.0_f64;
    for y in 0..h_img {
        for x in 0..w_img {
            let px = ((x as f64 + 0.5) / w_img as f64 * 2.0 - 1.0) * half_extent;
            let py = ((y as f64 + 0.5) / h_img as f64 * 2.0 - 1.0) * half_extent;
            let r = (px * px + py * py).sqrt();
            let radiance = medium.dipole_profile(r) / PI;
            let pixel = [radiance * white[0], radiance, radiance * white[2]];
            max_y = max_y.max(pixel[1]);
            xyz[y * w_img + x] = pixel;
        }
    }
    let white_y = max_y.max(1e-30);
    let image = LabImage::from_xyz_lit(
        "subsurface_halo",
        "dipole diffuse halo on a grey semi-infinite medium under a unit point beam; white = peak luminance (frame half-width 8 mm)",
        w_img,
        h_img,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;

    // Radial series: dipole profile and MC annulus fractions.
    let dipole_series: Vec<(f64, f64)> = {
        let n = 80usize;
        let rmax = 0.020_f64;
        (0..n)
            .map(|i| {
                let r = rmax * i as f64 / (n - 1) as f64;
                (r * 1e3, medium.dipole_profile(r))
            })
            .collect()
    };
    let mc_series: Vec<(f64, f64)> = mc
        .bin_fractions
        .iter()
        .enumerate()
        .map(|(k, &frac)| {
            let centre = 0.5 * (edges[k] + edges[k + 1]);
            (centre * 1e3, frac)
        })
        .collect();

    // Check 1: numerical radial integral of the dipole equals its closed-form total.
    let zr = medium.source_depth();
    let t_max = 20.0_f64;
    let n_int = 4000usize;
    let dt = t_max / n_int as f64;
    let mut integral = 0.0;
    for i in 0..n_int {
        let t = (i as f64 + 0.5) * dt;
        let r = zr * t.sinh();
        integral += TAU * r * medium.dipole_profile(r) * zr * t.cosh() * dt;
    }
    let analytic_total = medium.analytic_total_reflectance();
    let total_and_bins = (integral, mc.bin_fractions.len());
    let _ = total_and_bins;

    // Check 2: dipole prediction for annulus [2 mm, 8 mm] against MC fraction.
    let (r_lo, r_hi) = (2.0e-3, 8.0e-3);
    let mut annulus_dipole = 0.0;
    for i in 0..256 {
        let r = r_lo + (r_hi - r_lo) * (i as f64 + 0.5) / 256.0;
        annulus_dipole += TAU * r * medium.dipole_profile(r) * (r_hi - r_lo) / 256.0;
    }
    let annulus_mc: f64 = mc
        .edges
        .windows(2)
        .zip(&mc.bin_fractions)
        .filter(|(w, _)| w[0] >= r_lo - 1e-12 && w[1] <= r_hi + 1e-12)
        .map(|(_, &f)| f)
        .sum();

    let mut output = LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "dipole_profile",
                "radius (mm)",
                "reflectance density (m^-2)",
                dipole_series,
            ),
            Series::new(
                "monte_carlo_annuli",
                "annulus centre (mm)",
                "fraction of incident flux (1)",
                mc_series,
            ),
        ],
        ..LabOutput::default()
    };
    output.checks.push(Check::relative(
        "dipole radial integral vs closed form",
        TERM_SSS,
        (
            Evidence::Analytic,
            "∫ 2π r Rd(r) dr = (1 − R0)(e^{−k zr} + e^{−k zv})/2 by integrating the dipole kernel",
        ),
        integral,
        analytic_total,
        1e-5,
    ));
    output.checks.push(Check::relative(
        "dipole vs Monte Carlo total reflectance",
        TERM_SSS,
        (
            Evidence::Convergence,
            "direct Monte Carlo random walk (4000 photons, different transport method) vs diffusion dipole total reflectance",
        ),
        mc.total_reflectance,
        analytic_total,
        0.05,
    ));
    output.checks.push(Check::relative(
        "dipole vs Monte Carlo in annulus 2-8 mm",
        TERM_SSS,
        (
            Evidence::Convergence,
            "Monte Carlo exit histogram vs quadrature of the dipole profile over the same annulus",
        ),
        annulus_mc,
        annulus_dipole,
        0.20,
    ));
    if mc.unfinished > 0 {
        output.warnings.push(format!(
            "{} of {} Monte Carlo photons reached max_steps",
            mc.unfinished, 4000
        ));
    }
    output.warnings.push(
        "gray medium (constant μ_a, μ_s' over wavelength); skin chromophores are not spectrally modeled"
            .into(),
    );
    Ok(output)
}

/// T-0358 retroreflection lab: corner-cube reversal, ball-lens focus, glass-bead return
/// fraction, an angular lobe plot and a night scene with retroreflective and diffuse panels.
fn retroreflection(p: &ParamSet) -> Result<LabOutput, LabError> {
    let lobe_width = p.si_value(RETRO_LOBE_WIDTH)?;
    let bead_index = p.si_value(BEAD_INDEX)?;
    if !(lobe_width.is_finite() && lobe_width > 0.0) {
        return Err(LabError(format!("bad lobe width {lobe_width}")));
    }
    if !(bead_index.is_finite() && bead_index > 1.0) {
        return Err(LabError(format!("bad bead index {bead_index}")));
    }
    let constants = PlanckConstants::from_params(p)?;
    let xyz_lamp = normalized_blackbody_xyz(&constants, 2856.0)?; // CIE illuminant A filament

    // Return fraction of a glass bead with a rear-hemisphere mirror.
    let radius = 1.0_f64;
    let return_fraction =
        bead_retro_return_fraction(bead_index, radius, 0.05, 0.9, 48, 5.0_f64.to_radians())
            .map_err(echo_lab::lab_err)?;

    // Night scene seen by a camera at the origin: plane z=5, two panels, lamp 3 cm to the side.
    let (w_img, h_img) = (192usize, 144usize);
    let eye = Vec3::new(0.0, 0.0, 5.0);
    let lamp = Vec3::new(0.03, 0.0, 4.9);
    let vfov = 2.0 * (0.5_f64 / 5.0).atan();
    let camera = crate::integrator::Camera::look_at(
        eye,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        vfov,
    );
    let mut xyz = vec![[0.0; 3]; w_img * h_img];
    for y in 0..h_img {
        for x in 0..w_img {
            let ray = camera.primary_ray(x as f64 + 0.5, y as f64 + 0.5, w_img, h_img);
            if ray.dir.z >= 0.0 {
                continue;
            }
            let t = -ray.origin.z / ray.dir.z;
            let point = ray.origin + ray.dir * t;
            // Panels are 0.55 wide on each side of the frame, 0.6 high.
            let in_y = point.y.abs() <= 0.30;
            let in_retro = in_y && point.x >= -0.55 && point.x <= -0.05;
            let in_diffuse = in_y && point.x >= 0.05 && point.x <= 0.55;
            if !(in_retro || in_diffuse) {
                continue;
            }
            let normal = Vec3::new(0.0, 0.0, 1.0);
            let to_eye = (eye - point).normalized();
            let to_lamp = (lamp - point).normalized();
            let cos_i = to_lamp.dot(normal).max(0.0);
            let distance_sq = (lamp - point).norm_sq();
            let irradiance_factor = cos_i / distance_sq;
            let radiance = if in_diffuse {
                // Lambertian paint, albedo 0.6.
                0.6 / PI * irradiance_factor
            } else {
                let alpha = to_eye.dot(to_lamp).clamp(-1.0, 1.0).acos();
                let lobe = retro_lobe(alpha, lobe_width).map_err(echo_lab::lab_err)?;
                // Directional reflectance 0.1 scaled by the geometric return fraction.
                0.1 * return_fraction * lobe * irradiance_factor
            };
            xyz[y * w_img + x] = [radiance * xyz_lamp[0], radiance, radiance * xyz_lamp[2]];
        }
    }
    let image = LabImage::from_xyz(
        "retro_panels",
        "night scene: retroreflective panel (left) and Lambertian paint (right) under a lamp 3 cm from the eye; white = 0.2 radiance unit",
        w_img,
        h_img,
        &xyz,
        0.2,
    )?;

    // Angular lobe series and bead efficiency series.
    let lobe_series: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let angle = 0.25 * i as f64 / 40.0;
            let value = retro_lobe(angle, lobe_width).unwrap_or(0.0);
            (angle, value)
        })
        .collect();
    let bead_series: Vec<(f64, f64)> = (0..=20)
        .map(|i| {
            let n = 1.1 + 0.9 * i as f64 / 20.0;
            let frac = bead_retro_return_fraction(n, 1.0, 0.05, 0.9, 24, 5.0_f64.to_radians())
                .unwrap_or(0.0);
            (n, frac)
        })
        .collect();

    // Check 1: corner cube reverses all full three-bounce rays.
    let size = 1.0_f64;
    let start = Vec3::new(size / 3.0, size / 3.0, size / 3.0);
    let mut max_error = 0.0_f64;
    let mut full_rays = 0usize;
    for dir in [
        Vec3::new(-0.4, -0.5, -0.7),
        Vec3::new(-1.0, -0.2, -0.3),
        Vec3::new(-0.2, -1.0, -0.4),
        Vec3::new(-0.6, -0.5, -0.6),
        Vec3::new(-0.9, -0.9, -0.2),
    ] {
        let d = dir.normalized();
        let exit = trace_corner_cube(start, d, size).map_err(echo_lab::lab_err)?;
        if exit.bounces == 3 {
            full_rays += 1;
            max_error = max_error.max((exit.direction + d).norm());
        }
    }
    if full_rays == 0 {
        return Err(LabError("no full three-bounce corner-cube ray".into()));
    }

    // Check 2: paraxial focus of the ball lens equals nR / (2(n-1)).
    let focus_x =
        ball_lens_focus_x(bead_index, radius, 1e-4 * radius).map_err(echo_lab::lab_err)?;
    let focus_expected = ball_lens_focal_distance(bead_index, radius).map_err(echo_lab::lab_err)?;

    let mut output = LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "retro_lobe",
                "angle from return (rad)",
                "radiance factor density (sr^-1)",
                lobe_series,
            ),
            Series::new(
                "bead_return_fraction",
                "bead refractive index (1)",
                "fraction of rays returned within 5 deg (1)",
                bead_series,
            ),
        ],
        ..LabOutput::default()
    };
    output.checks.push(Check::absolute(
        "corner-cube reversal error",
        TERM_RETRO,
        (
            Evidence::Analytic,
            "three orthogonal mirror reflections flip all three direction components, d -> -d",
        ),
        max_error,
        0.0,
        1e-12,
    ));
    output.checks.push(Check::relative(
        "ball-lens focus vs nR/(2(n-1))",
        TERM_RETRO,
        (
            Evidence::Analytic,
            "ball-lens effective focal distance from the centre f = n R / (2 (n − 1))",
        ),
        focus_x,
        focus_expected,
        1e-3,
    ));
    Ok(output)
}

/// T-0358 ambient-occlusion lab: diagnostic AO image of a sphere on a floor plane, and
/// analytic AO values for open, closed and right-angle scenes.
fn ambient_occlusion_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let radius = p.si_value(AO_RADIUS)?;
    let gap = p.si_value(AO_GAP)?;
    if !(radius.is_finite() && radius > 0.0) {
        return Err(LabError(format!("bad occluder radius {radius}")));
    }
    if !(gap.is_finite() && gap >= 0.0) {
        return Err(LabError(format!("bad occluder gap {gap}")));
    }
    let center = Vec3::new(0.0, 0.0, radius + gap);
    let sphere = Shape::Sphere(Sphere::new(center, radius));
    let occluded =
        |point: Vec3<f64>, dir: Vec3<f64>| sphere.intersect(&Ray::new(point, dir)).is_some();

    let (w_img, h_img) = (144usize, 144usize);
    let span = 1.6_f64;
    let mut field = vec![0.0; w_img * h_img];
    for y in 0..h_img {
        for x in 0..w_img {
            let px = ((x as f64 + 0.5) / w_img as f64 * 2.0 - 1.0) * span;
            let py = ((y as f64 + 0.5) / h_img as f64 * 2.0 - 1.0) * span;
            let point = Vec3::new(px, py, 0.0);
            let ao = ambient_occlusion(point, Vec3::new(0.0, 0.0, 1.0), 10, 64, occluded)
                .map_err(echo_lab::lab_err)?;
            field[y * w_img + x] = ao;
        }
    }
    let image = LabImage::false_color(
        "ambient_occlusion",
        "ambient occlusion AO (dimensionless, 0 = closed to 1 = open) on floor z=0 around a sphere of radius R touching/above the floor; linear 2.4 m square",
        w_img,
        h_img,
        &field,
        (0.0, 1.0),
    )?;

    let floor_p = Vec3::new(0.0, 0.0, 0.0);
    let up = Vec3::new(0.0, 0.0, 1.0);
    let open_ao = ambient_occlusion(floor_p, up, 8, 64, |_, _| false).map_err(echo_lab::lab_err)?;
    let closed_sphere = Shape::Sphere(Sphere::new(floor_p, 1.0));
    let closed_ao = ambient_occlusion(floor_p, up, 8, 64, |p, d| {
        closed_sphere.intersect(&Ray::new(p, d)).is_some()
    })
    .map_err(echo_lab::lab_err)?;
    let wall = Shape::Plane(Plane::new(
        Vec3::new(-0.5, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
    ));
    let corner_ao = ambient_occlusion(floor_p, up, 4, 2048, |p, d| {
        wall.intersect(&Ray::new(p, d)).is_some()
    })
    .map_err(echo_lab::lab_err)?;

    let mut output = LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "ao_profile_center_line",
            "x (m)",
            "ambient occlusion (1)",
            (0..=40)
                .map(|i| {
                    let px = -span + 2.0 * span * i as f64 / 40.0;
                    let ao = ambient_occlusion(Vec3::new(px, 0.0, 0.0), up, 10, 64, occluded)
                        .unwrap_or(0.0);
                    (px, ao)
                })
                .collect(),
        )],
        checks: vec![
            Check::absolute(
                "open plane AO",
                TERM_AO,
                (
                    Evidence::Analytic,
                    "AO = (1/π) ∫ V cosθ dω = 1 when no direction is blocked",
                ),
                open_ao,
                1.0,
                1e-12,
            ),
            Check::absolute(
                "closed sphere centre AO",
                TERM_AO,
                (
                    Evidence::Analytic,
                    "AO = 0 when every hemisphere direction is blocked",
                ),
                closed_ao,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "right-angle corner AO",
                TERM_AO,
                (
                    Evidence::Analytic,
                    "a perpendicular infinite wall blocks exactly half of the cosine-weighted hemisphere (φ ∈ (π/2, 3π/2))",
                ),
                corner_ao,
                0.5,
                1e-3,
            ),
        ],
        ..LabOutput::default()
    };
    output.warnings.push(
        "ambient occlusion is a diagnostic visibility integral, not an appearance model; it is not added to the camera image"
            .into(),
    );
    Ok(output)
}

/// T-0358 crepuscular-ray lab: single scattering of sunlight in a hazy slab with cloud-gap
/// shadows, a camera image of the shafts, and two independent checks.
fn crepuscular_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let sigma_s = p.si_value(HAZE_SCATTERING)?;
    let aerosol_radius = p.si_value(AEROSOL_RADIUS)?;
    let aerosol_index = p.si_value(AEROSOL_INDEX)?;
    let constants = PlanckConstants::from_params(p)?;
    let medium = SlabMedium::new(60.0, 420.0, sigma_s, 0.0).map_err(echo_lab::lab_err)?;
    let sun_dir = Vec3::new(0.22, 0.08, 1.0).normalized();
    let cloud_z = 480.0_f64;
    let phase =
        MiePhase::new(aerosol_radius, 550e-9, aerosol_index, 512).map_err(echo_lab::lab_err)?;
    let shadow = |x: Vec3<f64>, s: Vec3<f64>| -> f64 {
        let t = (cloud_z - x.z) / s.z;
        if t <= 0.0 {
            return 1.0;
        }
        let hit = x + s * t;
        // Three opaque cloud strips in x, leaving two bright gaps for shafts.
        let blocked = (hit.x >= -200.0 && hit.x <= -80.0)
            || (hit.x >= -30.0 && hit.x <= 10.0)
            || (hit.x >= 60.0 && hit.x <= 120.0)
            || (hit.x >= 180.0 && hit.x <= 260.0);
        if blocked { 0.0 } else { 1.0 }
    };

    let (w_img, h_img) = (192usize, 128usize);
    let eye = Vec3::new(0.0, 0.0, 0.0);
    let target = Vec3::new(0.0, 0.0, 1.0);
    let camera = crate::integrator::Camera::look_at(eye, target, Vec3::new(0.0, 1.0, 0.0), 0.75);
    let xyz_sun = normalized_blackbody_xyz(&constants, 5778.0)?;
    let mut xyz = vec![[0.0; 3]; w_img * h_img];
    let steps = 24usize;
    for y in 0..h_img {
        for x in 0..w_img {
            let ray = camera.primary_ray(x as f64 + 0.5, y as f64 + 0.5, w_img, h_img);
            let value = single_scatter_radiance(
                ray.origin,
                ray.dir,
                &medium,
                sun_dir,
                steps,
                |mu| phase.value(mu),
                shadow,
            )
            .map_err(echo_lab::lab_err)?;
            // Exposure: 0.15 radiance unit maps to white.
            let scaled = value / 0.15;
            xyz[y * w_img + x] = [scaled * xyz_sun[0], scaled, scaled * xyz_sun[2]];
        }
    }
    let image = LabImage::from_xyz_lit(
        "crepuscular_rays",
        "single-scattered sunlight in a 360 m haze slab with cloud-gap shadows; camera at 0 looking +z, white = 0.15 radiance unit (exposure fixed)",
        w_img,
        h_img,
        &xyz,
        1.0,
        echo_lab::color::sunlight(),
    )?;

    // Check 1: vertical ray through a slab matches the analytic single-scattering integral.
    let check_medium = SlabMedium::new(10.0, 20.0, 0.1, 0.02).map_err(echo_lab::lab_err)?;
    let vertical = Vec3::new(0.0, 0.0, 1.0);
    let model_value = single_scatter_radiance(
        Vec3::new(0.0, 0.0, 0.0),
        vertical,
        &check_medium,
        vertical,
        512,
        |_| 1.0 / (4.0 * PI),
        |_, _| 1.0,
    )
    .map_err(echo_lab::lab_err)?;
    let h = check_medium.z1 - check_medium.z0;
    let expected =
        check_medium.sigma_s * (1.0 / (4.0 * PI)) * h * (-check_medium.extinction() * h).exp();
    let phase_integral = phase.integral_over_sphere(4096);

    let mut output = LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "haze_vertical_profile",
            "height z (m)",
            "extinction optical depth τ (1)",
            (0..=40)
                .map(|i| {
                    let z = check_medium.z0 + (check_medium.z1 - check_medium.z0) * i as f64 / 40.0;
                    (z, (z - check_medium.z0) * check_medium.extinction())
                })
                .collect(),
        )],
        ..LabOutput::default()
    };
    output.checks.push(Check::relative(
        "single-scattering slab vs analytic Beer–Lambert integral",
        TERM_CREP,
        (
            Evidence::Analytic,
            "vertical ray with sun along +z: ∫ σ_s p(1) E exp(−σ_t(z−z0)) exp(−σ_t(z1−z)) dz = σ_s p(1) E H e^{−σ_t H}",
        ),
        model_value,
        expected,
        1e-5,
    ));
    output.checks.push(Check::absolute(
        "Mie phase function normalization",
        TERM_CREP,
        (
            Evidence::Invariant,
            "a phase function integrates to 1 over the sphere: 2π ∫ p(μ) dμ = 1",
        ),
        phase_integral,
        1.0,
        5e-4,
    ));
    output
        .warnings
        .push("single-scattering T1 only; multiple scattering is neglected".into());
    output
        .warnings
        .push("Mie phase evaluated at 550 nm for all spectral colours".into());
    Ok(output)
}

fn moon_params() -> Result<HapkeParams, LabError> {
    let text = include_str!("../../../../data/optics/regolith/hapke_moon_hv1987.toml");
    let file = MoonParamsFile::from_toml_str(text).map_err(echo_lab::lab_err)?;
    file.disk_integrated.params().map_err(echo_lab::lab_err)
}

/// T-0358 earthshine lab: two exposures of a crescent Moon (sunlit crescent and long
/// exposure for the earthlit night side), a lunar disk phase curve, and independent checks.
fn earthshine_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let earth_albedo = p.si_value(EARTH_ALBEDO)?;
    let albedo_scale = p.si_value(MOON_ALBEDO_SCALE)?;
    let roughness_scale = p.si_value(MOON_ROUGHNESS_SCALE)?;
    let earth_radius = p.si_value(EARTH_RADIUS)?;
    let earth_distance = p.si_value(MOON_DISTANCE)?;
    let constants = PlanckConstants::from_params(p)?;
    if !(earth_albedo.is_finite() && (0.0..=1.0).contains(&earth_albedo)) {
        return Err(LabError(format!("bad Earth albedo {earth_albedo}")));
    }
    if !(albedo_scale.is_finite() && albedo_scale > 0.0) {
        return Err(LabError(format!("bad Moon albedo scale {albedo_scale}")));
    }
    if !(roughness_scale.is_finite() && roughness_scale > 0.0) {
        return Err(LabError(format!(
            "bad Moon roughness scale {roughness_scale}"
        )));
    }
    let base = moon_params()?;
    let w = base.w * albedo_scale;
    let theta_bar = base.theta_bar * roughness_scale;
    let params = HapkeParams {
        w: w.min(1.0),
        theta_bar: theta_bar.min(0.5 * PI - 1e-6),
        ..base
    }
    .validated()
    .map_err(echo_lab::lab_err)?;

    const PHASE_DEG: f64 = 120.0;
    let g = PHASE_DEG.to_radians();
    let solar = 1.0_f64;
    let earth_irr = earth_irradiance_at_moon(solar, earth_radius, earth_distance, earth_albedo, g)
        .map_err(echo_lab::lab_err)?;
    let sun_dir = Vec3::new(g.sin(), 0.0, g.cos());
    let observer_dir = Vec3::new(0.0, 0.0, 1.0);
    let xyz_sun = normalized_blackbody_xyz(&constants, 5778.0)?;

    let (w_img, h_img) = (168usize, 168usize);
    let disk_radius = 0.85_f64;
    let mut xyz_bright = vec![[0.0; 3]; w_img * h_img];
    let mut xyz_dim = vec![[0.0; 3]; w_img * h_img];
    for y in 0..h_img {
        for x in 0..w_img {
            let ux = ((x as f64 + 0.5) / w_img as f64 * 2.0 - 1.0) / disk_radius;
            let uy = ((y as f64 + 0.5) / h_img as f64 * 2.0 - 1.0) / disk_radius;
            let r2 = ux * ux + uy * uy;
            if r2 > 1.0 {
                continue;
            }
            let nz = (1.0 - r2).sqrt();
            let normal = Vec3::new(ux, uy, nz);
            let rad =
                moon_element_radiance(&params, normal, sun_dir, observer_dir, solar, earth_irr)
                    .map_err(echo_lab::lab_err)?;
            let total = rad.direct + rad.earthshine;
            let bright = [total * xyz_sun[0], total, total * xyz_sun[2]];
            let dim = [
                rad.earthshine * xyz_sun[0],
                rad.earthshine,
                rad.earthshine * xyz_sun[2],
            ];
            xyz_bright[y * w_img + x] = bright;
            xyz_dim[y * w_img + x] = dim;
        }
    }
    // Fixed physical exposures: the bright frame uses 0.02 radiance unit as white, the long
    // exposure 3e-6 (about 6700x longer) so the earthlit side is visible.
    let white_bright = 0.02_f64;
    let white_dim = 3e-6_f64;
    let bright_image = LabImage::from_xyz_lit(
        "moon_crescent",
        "Moon at phase angle 120 deg, direct sunlight + earthshine; white = 0.02 radiance unit (bright exposure)",
        w_img,
        h_img,
        &xyz_bright,
        white_bright,
        echo_lab::color::sunlight(),
    )?;
    let dim_image = LabImage::from_xyz_lit(
        "moon_earthshine",
        "same scene, long exposure showing the earthlit night side; white = 3e-6 radiance unit (about 6700x the bright exposure)",
        w_img,
        h_img,
        &xyz_dim,
        white_dim,
        echo_lab::color::sunlight(),
    )?;

    let phase_curve: Vec<(f64, f64)> = (0..=11)
        .map(|i| {
            let g_deg = 15.0 * i as f64;
            let phi = regolith::phase_function(&params, g_deg.to_radians(), 24, 24);
            (g_deg, phi)
        })
        .collect();

    // Check 1: Lambert disk reflectance against an independent 2D disk quadrature.
    let alpha = 1.0_f64;
    let model_lambert = lambert_sphere_disk_reflectance(1.0, alpha).map_err(echo_lab::lab_err)?;
    let quadrature = regolith::disk_integral(|_, _, _| 1.0 / PI, alpha, 128, 128);
    // Check 2: smooth Hapke single-scattering limit as w -> 0 with fixed B0.
    let small_w = 1e-8;
    let b0 = base.b0();
    let s0 = b0 * small_w * (1.0 + base.b + base.c);
    let small = HapkeParams {
        w: small_w,
        h: base.h,
        s0,
        b: base.b,
        c: base.c,
        theta_bar: 0.0,
    }
    .validated()
    .map_err(echo_lab::lab_err)?;
    let (i_ang, e_ang, g_ang) = (0.7_f64, 1.1_f64, 0.9_f64);
    let hapke_limit = regolith::brdf(&small, i_ang, e_ang, g_ang);
    let mu0 = i_ang.cos();
    let mu = e_ang.cos();
    let big_b = b0 / (1.0 + (0.5 * g_ang).tan() / small.h);
    let p_g = 1.0 + small.b * g_ang.cos() + small.c * (1.5 * g_ang.cos().powi(2) - 0.5);
    let analytic_limit = small_w / (4.0 * PI * (mu0 + mu)) * (1.0 + big_b) * p_g;

    let mut output = LabOutput {
        images: vec![bright_image, dim_image],
        series: vec![Series::new(
            "moon_disk_phase",
            "phase angle (deg)",
            "disk-integrated reflectance Φ (1)",
            phase_curve,
        )],
        ..LabOutput::default()
    };
    output.checks.push(Check::relative(
        "Lambert disk reflectance vs independent quadrature",
        TERM_EARTH,
        (
            Evidence::Analytic,
            "for f_r = 1/π, ∫ μ0 μ dΩ = (2/3)[sin α + (π−α) cos α]/π, checked against the 128×128 disk sum in echo_optmat::regolith",
        ),
        model_lambert,
        quadrature,
        5e-4,
    ));
    output.checks.push(Check::relative(
        "Hapke smooth single-scattering limit",
        TERM_EARTH,
        (
            Evidence::Analytic,
            "as w -> 0 with B0 fixed, H -> 1 and f_r -> w (1+B(g)) P(g) / (4π (μ0 + μ))",
        ),
        hapke_limit,
        analytic_limit,
        1e-6,
    ));
    output.warnings.push(
        "Earth is a Lambert point source (T1); its finite angular size and atmosphere are not modeled"
            .into(),
    );
    output
        .warnings
        .push("Moon Hapke parameters are the wavelength-integrated Helfenstein & Veverka (1987) set; spectral albedo is grey".into());
    Ok(output)
}

/// Labs of this module.
///
/// Terms: PH-08-003, PH-08-081, PH-08-082, PH-08-088, PH-08-111, PH-08-116, PH-30-015
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "light.appearance.wave_optics",
            title: "薄膜と回折格子の波動光学",
            terms: TERM_WAVE,
            params: &[FILM_THICKNESS, GRATING_PITCH],
            run: wave_optics,
        },
        Lab {
            id: "light.appearance.subsurface",
            title: "表面下散乱（双極子とモンテカルロ）",
            terms: TERM_SSS,
            params: &[SKIN_SCATTER, SKIN_ABSORPTION, SKIN_INDEX],
            run: subsurface,
        },
        Lab {
            id: "light.appearance.retroreflection",
            title: "角錐・ガラスビーズの再帰反射",
            terms: TERM_RETRO,
            params: &[RETRO_LOBE_WIDTH, BEAD_INDEX, CONST_H, CONST_C, CONST_K_B],
            run: retroreflection,
        },
        Lab {
            id: "light.appearance.ambient_occlusion",
            title: "球と床の環境遮蔽",
            terms: TERM_AO,
            params: &[AO_RADIUS, AO_GAP],
            run: ambient_occlusion_lab,
        },
        Lab {
            id: "light.appearance.crepuscular",
            title: "雲の切れ間の薄明光線",
            terms: TERM_CREP,
            params: &[
                HAZE_SCATTERING,
                AEROSOL_RADIUS,
                AEROSOL_INDEX,
                CONST_H,
                CONST_C,
                CONST_K_B,
            ],
            run: crepuscular_lab,
        },
        Lab {
            id: "light.appearance.earthshine",
            title: "三日月の地球照",
            terms: TERM_EARTH,
            params: &[
                EARTH_ALBEDO,
                MOON_ALBEDO_SCALE,
                MOON_ROUGHNESS_SCALE,
                EARTH_RADIUS,
                MOON_DISTANCE,
                CONST_H,
                CONST_C,
                CONST_K_B,
            ],
            run: earthshine_lab,
        },
    ]
}
