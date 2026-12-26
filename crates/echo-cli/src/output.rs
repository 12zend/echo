//! Output files of `echo-cli render`: RAW (16-bit PGM), sRGB preview (PPM) and the reproduction metadata (JSON).
//!
//! Terms: PH-28-004, PH-16-013, PH-01-039

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use echo_core::units::SpectralRadiance;
use echo_observer::output::exr::{
    SpectralImage, SpectralMetadata, parameter_hash, write_spectral_exr,
};
use echo_observer::output::write_ppm;
use serde_json::{Value, json};

use crate::render::Frame;
use crate::setup::RenderSetup;
use crate::{CliError, atmos, err};

/// File name of the RAW image.
pub const RAW_FILE: &str = "raw.pgm";
/// File name of the preview.
pub const PREVIEW_FILE: &str = "preview.ppm";
/// File name of the reproduction metadata.
pub const METADATA_FILE: &str = "metadata.json";
/// File name of the spectral EXR (written only with `output.spectral_exr`).
pub const SPECTRAL_FILE: &str = "spectral.exr";

/// Writes the outputs into `dir` (created if needed): RAW, preview, metadata, and the spectral
/// EXR when it is on.
///
/// Terms: PH-28-004
pub fn write_outputs(dir: &Path, setup: &RenderSetup, frame: &Frame) -> Result<(), CliError> {
    fs::create_dir_all(dir).map_err(err)?;
    write_raw(&dir.join(RAW_FILE), frame, setup.sensor.adc_max())?;
    let file = File::create(dir.join(PREVIEW_FILE)).map_err(err)?;
    let mut out = BufWriter::new(file);
    write_ppm(&frame.preview, frame.develop, &mut out).map_err(err)?;
    out.flush().map_err(err)?;
    if let (Some(bins), Some(values)) = (&setup.spectral, &frame.spectral) {
        let values: Vec<SpectralRadiance<f32>> = values
            .iter()
            .map(|&v| SpectralRadiance::new(v as f32))
            .collect();
        let metadata = SpectralMetadata {
            scene_name: setup.title.clone(),
            seed: setup.seed,
            parameter_hash: parameter_hash(&setup.defaults_hash),
        };
        let image = SpectralImage::new(
            frame.width,
            frame.height,
            bins.bins.clone(),
            values,
            metadata,
        )
        .map_err(err)?;
        write_spectral_exr(dir.join(SPECTRAL_FILE), &image).map_err(err)?;
    }
    let text = serde_json::to_string_pretty(&metadata(setup, frame)).map_err(err)?;
    fs::write(dir.join(METADATA_FILE), text + "\n").map_err(err)?;
    Ok(())
}

/// Metadata of the T-0065 options: spectral EXR, CFA and polarizer (`"off"` when absent).
fn option_metadata(setup: &RenderSetup, frame: &Frame) -> (Value, Value, Value) {
    let spectral = match &setup.spectral {
        Some(bins) => json!({
            "file": SPECTRAL_FILE,
            "bin_width_nm": bins.width_nm,
            "bins": bins.bins.len(),
            "range_nm": [360.0, 830.0],
            "values": "spectral irradiance per bin, W m^-2 nm^-1 in the file (SI per metre in the API)",
            "develop": "none (physical stage)",
        }),
        None => json!("off"),
    };
    let cfa = match &setup.cfa {
        Some(cfa) => json!({
            "pattern": format!("{:?}", cfa.pattern).to_lowercase(),
            "qe_test_values": {
                "r": cfa.qe_values[0],
                "g": cfa.qe_values[1],
                "b": cfa.qe_values[2],
            },
            "qe_note": "flat over wavelength, test values (not a sensor profile)",
            "raw": "expected photoelectrons of the recorded channel at each photosite",
            "preview": "bilinear demosaic of channel values divided by their QE, sensor-space RGB, no colour matrix (non-physical)",
            "preview_white_balance": "not applied",
            "develop_exposure": frame.develop.exposure,
        }),
        None => json!("off"),
    };
    let polarizer = match setup.polarizer {
        Some(angle) => json!({
            "angle_deg": angle.to_degrees(),
            "reference": "sensor x axis (camera frame axes[0]); second axis = propagation x reference",
            "law": "ideal linear polarizer, I = (S0 + S1 cos 2θ + S2 sin 2θ) / 2",
            "estimator": "polarized path tracer (ADR-0005); Lambert and media depolarize, the Sun and the environment are unpolarized",
            "raw_and_preview": "the RAW and the preview are the intensity through the polarizer",
        }),
        None => json!("off"),
    };
    (spectral, cfa, polarizer)
}

/// Writes the RAW frame as a binary PGM (P5). Samples above 255 are two bytes, big-endian, as the format requires.
fn write_raw(path: &Path, frame: &Frame, maxval: u16) -> Result<(), CliError> {
    let file = File::create(path).map_err(err)?;
    let mut out = BufWriter::new(file);
    write!(out, "P5\n{} {}\n{}\n", frame.width, frame.height, maxval).map_err(err)?;
    for &dn in &frame.raw {
        if maxval > 255 {
            out.write_all(&dn.to_be_bytes()).map_err(err)?;
        } else {
            out.write_all(&[dn as u8]).map_err(err)?;
        }
    }
    out.flush().map_err(err)
}

/// Reproduction metadata: seed, samples, non-default parameters, model and tier, and the
/// non-physical inputs. Everything needed to rebuild the image is listed here.
pub fn metadata(setup: &RenderSetup, frame: &Frame) -> Value {
    let non_default: Vec<Value> = setup
        .non_default
        .iter()
        .map(|d| {
            json!({
                "id": d.id,
                "unit": d.unit,
                "default": d.default,
                "value": d.value,
                "propagation": d.propagation.to_string(),
                "derived_from": d.derived_from,
            })
        })
        .collect();
    let s = &setup.sensor;
    let caustics = match &setup.caustic_light {
        Some(c) => json!({
            "estimator": "light tracer (thin lens, uniform pupil eye); path tracer discards E D S+ L (ADR-0004)",
            "light_paths": u64::from(setup.spp) * (setup.width * setup.height) as u64,
            "bounding_sphere": {
                "center_m": [c.center.x, c.center.y, c.center.z],
                "radius_m": c.radius,
            },
        }),
        None => json!("off"),
    };
    let caustic_map = match &setup.caustic_map {
        Some(map) => json!({
            "estimator": "caustic irradiance map (T-0101, ADR-0004 decision 3): the path tracer reads it at E S+ D and discards E S+ D S+ L",
            "biased": true,
            "bias": "box smoothing over the cell side (on the target face) and over the wavelength bin; the sun-side media are outside the class",
            "cell_m": map.cell_m(),
            "bin_nm": map.bin_nm(),
            "bins": map.bins(),
            "cells": map.cell_count(),
            "light_paths": map.paths(),
            "deposited_paths": map.arrivals(),
            "max_specular": map.max_specular(),
            "discard_max_specular": map.drop_max(),
        }),
        None => json!("off"),
    };
    let white_balance = match &frame.white_balance {
        Some(r) => json!({
            "method": r.method,
            "source_white_xyz": r.source_white_xyz,
            "destination": r.destination,
            "matrix_source": r.matrix_source,
        }),
        None => json!(null),
    };
    let (spectral_exr, cfa, polarizer_block) = option_metadata(setup, frame);
    let transport = if setup.polarizer.is_some() {
        "unidirectional polarized path tracer (Stokes, Mueller), 4 hero wavelengths, NEE + BSDF with power-heuristic MIS, RR from depth 3"
    } else {
        "unidirectional path tracer, 4 hero wavelengths, NEE + BSDF with power-heuristic MIS, RR from depth 3"
    };
    json!({
        "title": setup.title,
        "seed": setup.seed,
        "spp": setup.spp,
        "width": setup.width,
        "height": setup.height,
        "model": {
            "sun": "T0 (uniform-temperature blackbody disk, grey-atmosphere Eddington limb law u = 3/5)",
            "transport": transport,
            "camera": match &setup.lens {
                Some(_) => "sequential spherical lens (T-0035 lens camera; one wavelength per sample)",
                None => "thin lens (paraxial camera equation, uniform-radiance form)",
            },
            "caustics": caustics,
            "caustic_map": caustic_map,
            "tier": "T0 reference (CPU, f64)",
        },
        "params": {
            "defaults_hash": setup.defaults_hash,
            "non_default": non_default,
        },
        "non_physical_inputs": {
            "present": true,
            "items": non_physical_items(setup),
        },
        "materials": setup.materials,
        "camera": camera_metadata(setup),
        "sun": match setup.scene.sun() {
            Some(_) => json!({
                "direction": [setup.sun_direction.x, setup.sun_direction.y, setup.sun_direction.z],
                "half_angle_rad": setup.sun_half_angle,
                "t_eff_k": setup.sun_model.t_eff.value(),
            }),
            None => json!("absent (sky-only render; the direction is a placeholder)"),
        },
        "sky": match (&setup.sky, &setup.atmos) {
            (_, Some(_)) => json!("physical (see atmosphere)"),
            (Some(s), None) => json!({
                "shape": "blackbody at temperature_k times lambda^-4 (provisional, not measured)",
                "temperature_k": s.temperature_k,
                "horizontal_ratio_to_direct_sun": s.horizontal_ratio,
                "scale": s.scale,
                "note": "stand-in for the P2 atmosphere; no attenuation of the direct sun is applied",
            }),
            (None, None) => json!("black"),
        },
        "atmosphere": match &setup.atmos {
            Some(a) => atmosphere_metadata(a),
            None => json!("absent"),
        },
        "exposure": {
            "rule": match setup.exposure_rule.as_str() {
                "manual" => "manual",
                "auto" => "auto (from a small picture of the scene)",
                _ => "sunny16 (t = (N/16)^2 / ISO)",
            },
            "working_f_number": match &setup.lens {
                Some(_) => "effective f_eff / D_en (paraxial f_eff at 587.56 nm; D_en = 2 × stop semi-aperture)",
                None => "thin lens N",
            },
            "iso": setup.iso,
            "time_s": s.exposure.value(),
        },
        "sensor": {
            "pixel_area_m2": s.pixel_area.value(),
            "qe": "flat test value (see scene file)",
            "gain_e_per_dn": s.gain_e_per_dn,
            "full_well_e": s.full_well_e,
            "read_noise_e_rms": s.read_noise_e_rms,
            "dark_rate_e_per_s": s.dark_rate.value(),
            "black_level_dn": s.black_level_dn,
            "adc_bits": s.adc_bits,
        },
        "preview": {
            "develop_exposure": frame.develop.exposure,
            "white_balance": white_balance,
            "note": "non-physical display mapping (linear sRGB, then sRGB encoding, clipped)",
        },
        "spectral_exr": spectral_exr,
        "cfa": cfa,
        "polarizer": polarizer_block,
    })
}

/// Camera block of the metadata. A lens camera adds its prescription, the paraxial focal
/// length, the entrance pupil and how the working f-number was derived.
fn camera_metadata(setup: &RenderSetup) -> Value {
    let cam = &setup.camera;
    let mut value = json!({
        "eye_m": [setup.eye.x, setup.eye.y, setup.eye.z],
        "focus_distance_m": cam.focus_distance().value(),
        "sensor_m": [cam.sensor_size().0.value(), cam.sensor_size().1.value()],
    });
    let Some(lens) = &setup.lens else {
        value["focal_length_m"] = json!(cam.focal_length().value());
        value["f_number"] = json!(cam.f_number());
        return value;
    };
    value["lens"] = json!({
        "prescription": lens.lens_name,
        "reference_wavelength_m": crate::setup::LAMBDA_REF_M,
        "paraxial_effective_focal_length_m": lens.focal_length_m,
        "entrance_pupil_diameter_m": lens.entrance_pupil_diameter_m,
        "entrance_pupil_method": "2 × semi-aperture of the first surface, which is the aperture stop",
        "f_number_effective": lens.f_number,
        "sensor_distance_from_last_vertex_m": lens.camera.sensor_distance().value(),
        "equivalent_thin_lens": "f = f_eff, N = f_eff / D_en, focused at focus_distance_m (exposure and metadata only)",
    });
    value
}

/// Atmosphere block of the metadata (T-0078): the place and time, the sun, the sky table settings,
/// its errors, the photometric summary, and the parameters in effect.
///
/// Terms: PH-18-054, PH-08-024, PH-08-059
pub fn atmosphere_metadata(a: &atmos::AtmosRecord) -> Value {
    let s = &a.summary;
    let sun = &a.sun;
    json!({
        "model": a.model,
        "refraction_of_direct_sunlight": a.refraction,
        "place": {
            "latitude_deg": a.place.latitude_deg,
            "longitude_east_deg": a.place.longitude_east_deg,
            "height_m": a.place.height_m,
            "utc_seconds_j2000": a.place.utc_seconds_j2000,
            "delta_t_s": a.place.delta_t_s,
            "north_azimuth_deg": a.place.north_azimuth_deg,
            "source_delta_t": "input of the scene (TT − UT1)",
        },
        "sun": {
            "tt_seconds_j2000": sun.tt_seconds_j2000,
            "altitude_deg": sun.altitude_rad.to_degrees(),
            "zenith_deg": 90.0 - sun.altitude_rad.to_degrees(),
            "compass_azimuth_deg": sun.compass_azimuth_rad.to_degrees(),
            "world_azimuth_deg": (a.place.north_azimuth_deg + sun.compass_azimuth_rad.to_degrees()).rem_euclid(360.0),
            "world_direction": [sun.direction.x, sun.direction.y, sun.direction.z],
            "transmittance_550nm": a.transmittance_550nm,
            "transmittance_ratio_360_830nm": a.transmittance_ratio_360_830,
            "disk_transmittance_note": "spectral only (the variation over the disk is not modelled; the disk is below 5° altitude only when the sun is low)",
        },
        "sky_table": {
            "wavelengths_nm": "360 to 830 every 10 (48), linear in wavelength",
            "elevation_nodes_deg": atmos::SKY_ELEVATIONS_DEG.to_vec(),
            "azimuth_nodes": a.grid.azimuth_nodes,
            "ground_albedo": a.grid.ground_albedo,
            "paths_per_run": a.grid.paths,
            "seed": a.grid.seed,
            "runs": a.runs,
            "max_relative_std_error_I": a.max_relative_std_error,
            "median_relative_std_error_I": a.median_relative_std_error,
            "below_horizon": "Lambertian ground, (A/pi) E_h, from the table's upper hemisphere and the direct sun (trace_sky does not take observers looking into the ground)",
            "polarization_convention": "ADR-0005; meridian frame of the map",
        },
        "photometry": {
            "direct_horizontal_w_m2": s.direct_horizontal_w_m2,
            "scattered_horizontal_w_m2": s.scattered_horizontal_w_m2,
            "direct_horizontal_lx": s.direct_horizontal_lx,
            "scattered_horizontal_lx": s.scattered_horizontal_lx,
            "zenith_cct_k": s.zenith_cct_k,
            "zenith_xy_cie1931": s.zenith_xy,
            "cct_method": "nearest Planckian point in CIE 1960 (u, v), 1000–40000 K in steps of 0.2 %; null when the nearest point is the end of the range or farther than 0.05 in (u, v)",
            "luminous_efficacy_lm_per_w": atmos::LUMINOUS_EFFICACY_LM_PER_W,
        },
        "parameters_in_effect": {
            "env.atmos.surface_pressure_pa": a.surface_pressure_pa,
            "env.atmos.ozone.column.scale": a.ozone_column_scale,
            "env.atmos.temperature_offset_k": a.temperature_offset_k,
            "env.atmos.co2_mole_fraction": a.co2_fraction,
            "profile_nodes": a.profile_nodes,
        },
        "not_modelled": [
            "aerosols and clouds",
            "refraction of the scattered light (the direct sunlight and the Sun's position follow refraction_of_direct_sunlight)",
            "the flattening of the low sun by refraction (the disk stays circular, so its irradiance is too large by the inverse of the flattening: 15 % at 0.5° altitude, below 0.1 % above 30°)",
            "the ozone absorption outside 380–780 nm (the table has no cross section there; taken as zero)",
            "the sun's altitude variation over the disk (a point source in the sky)",
            "the axial tilt of the Earth as a counterfactual (the solar position uses the fixed IAU 2006 obliquity)",
        ],
    })
}

/// Non-physical inputs of the render, as listed in the metadata.
fn non_physical_items(setup: &RenderSetup) -> Vec<String> {
    let mut items = vec![
        format!(
            "ground albedo {} is a flat test surface, not a material",
            setup.ground_albedo
        ),
        match (&setup.sky, &setup.atmos) {
            (_, Some(_)) => "sky is the physical sky of the place and time (T-0078): no aerosols \
                             or clouds; the solar disk is a point for the sky; the \
                             ground below the horizon is Lambertian with the sky's irradiance"
                .to_owned(),
            (None, None) => "sky is black (environment radiance 0)".to_owned(),
            (Some(_), None) => "sky is a provisional spectral stand-in (blackbody times lambda^-4, \
                                scaled to a horizontal-irradiance ratio of the sun); no direct-sun \
                                attenuation"
                .to_owned(),
        },
        "sensor QE is a flat test value, and gain, full well, read noise, black level and ADC are test values".to_owned(),
        "preview develop factor maps an 18 % grey card lit like the unoccluded ground to 18 %".to_owned(),
    ];
    if setup.cfa.is_some() {
        items.push(
            "CFA channel QE values are test values (flat over wavelength), and the CFA preview is sensor-space RGB without a colour matrix".to_owned(),
        );
    }
    if setup.materials.iter().any(|m| m.contains("interior")) {
        items.push(
            "sphere interior medium coefficients are test inputs, not material data".to_owned(),
        );
    }
    if setup.materials.iter().any(|m| m.contains("copper")) {
        items.push(
            "copper GGX alpha is a test roughness value (n, k are sourced, see materials)"
                .to_owned(),
        );
    }
    items
}
