//! Output files of `echo-cli render`: RAW (16-bit PGM), sRGB preview (PPM) and the reproduction metadata (JSON).
//!
//! Terms: PH-28-004, PH-16-013, PH-01-039

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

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

/// Writes the three outputs into `dir` (created if needed).
pub fn write_outputs(dir: &Path, setup: &RenderSetup, frame: &Frame) -> Result<(), CliError> {
    fs::create_dir_all(dir).map_err(err)?;
    write_raw(&dir.join(RAW_FILE), frame, setup.sensor.adc_max())?;
    let file = File::create(dir.join(PREVIEW_FILE)).map_err(err)?;
    let mut out = BufWriter::new(file);
    write_ppm(&frame.preview, frame.develop, &mut out).map_err(err)?;
    out.flush().map_err(err)?;
    let text = serde_json::to_string_pretty(&metadata(setup, frame)).map_err(err)?;
    fs::write(dir.join(METADATA_FILE), text + "\n").map_err(err)?;
    Ok(())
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
    json!({
        "title": setup.title,
        "seed": setup.seed,
        "spp": setup.spp,
        "width": setup.width,
        "height": setup.height,
        "model": {
            "sun": "T0 (uniform-temperature blackbody disk, grey-atmosphere Eddington limb law u = 3/5)",
            "transport": "unidirectional path tracer, 4 hero wavelengths, NEE + BSDF with power-heuristic MIS, RR from depth 3",
            "camera": "thin lens (paraxial camera equation, uniform-radiance form)",
            "tier": "T0 reference (CPU, f64)",
        },
        "params": {
            "defaults_hash": setup.defaults_hash,
            "non_default": non_default,
        },
        "non_physical_inputs": {
            "present": true,
            "items": [
                "ground albedo 0.18 is a flat test surface, not a material",
                "sky is black (environment radiance 0); the sky comes in P2",
                "copper sphere omitted (no sourced n, k)",
                "sensor QE is a flat test value, and gain, full well, read noise, black level and ADC are test values",
                "preview develop factor maps the on-axis unoccluded ground luminance to 18 % grey",
            ],
        },
        "materials": setup.materials,
        "camera": {
            "eye_m": [setup.eye.x, setup.eye.y, setup.eye.z],
            "focal_length_m": setup.camera.focal_length().value(),
            "f_number": setup.camera.f_number(),
            "focus_distance_m": setup.camera.focus_distance().value(),
            "sensor_m": [setup.camera.sensor_size().0.value(), setup.camera.sensor_size().1.value()],
        },
        "sun": {
            "direction": [setup.sun_direction.x, setup.sun_direction.y, setup.sun_direction.z],
            "half_angle_rad": setup.sun_half_angle,
            "t_eff_k": setup.sun_model.t_eff.value(),
        },
        "exposure": {
            "rule": "sunny16 (t = (N/16)^2 / ISO)",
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
            "note": "non-physical display mapping (linear sRGB, then sRGB encoding, clipped)",
        },
    })
}
