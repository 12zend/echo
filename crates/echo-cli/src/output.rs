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
use crate::{CliError, err};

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
        "sky": match &setup.sky {
            Some(s) => json!({
                "shape": "blackbody at temperature_k times lambda^-4 (provisional, not measured)",
                "temperature_k": s.temperature_k,
                "horizontal_ratio_to_direct_sun": s.horizontal_ratio,
                "scale": s.scale,
                "note": "stand-in for the P2 atmosphere; no attenuation of the direct sun is applied",
            }),
            None => json!("black"),
        },
        "exposure": {
            "rule": "sunny16 (t = (N/16)^2 / ISO)",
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

/// Non-physical inputs of the render, as listed in the metadata.
fn non_physical_items(setup: &RenderSetup) -> Vec<String> {
    let mut items = vec![
        format!(
            "ground albedo {} is a flat test surface, not a material",
            setup.ground_albedo
        ),
        match setup.sky {
            None => "sky is black (environment radiance 0); the sky comes in P2".to_owned(),
            Some(_) => "sky is a provisional spectral stand-in (blackbody times lambda^-4, scaled \
                        to a horizontal-irradiance ratio of the sun); no direct-sun attenuation (P2)"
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
