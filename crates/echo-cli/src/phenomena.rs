//! Phenomena and finishes of `echo-phenomena` in scene files, and the list of them.
//!
//! Terms: PH-08-001

use std::collections::BTreeMap;
use std::fmt::Write;

use echo_core::math::{Mat3, Vec3};
use echo_light::integrator::{Material, Scene};
use echo_params::ParamSet;
use echo_phenomena::surfaces::{self, Body};
use echo_phenomena::{Group, Input, Placement};

use crate::CliError;
use crate::config::{FinishSection, PhenomenonSection, SceneFile};

/// Whether the scene has anything of the catalogue.
pub(crate) fn used(file: &SceneFile) -> bool {
    !file.phenomena.is_empty()
        || file.spheres.iter().any(|s| s.finish.is_some())
        || file.boxes.iter().any(|b| b.finish.is_some())
        || file.quads.iter().any(|q| q.finish.is_some())
}

fn pairs(inputs: &BTreeMap<String, f64>) -> Vec<(String, f64)> {
    inputs.iter().map(|(k, &v)| (k.clone(), v)).collect()
}

/// Inputs in effect, for the metadata.
fn record(inputs: &[Input], given: &[(String, f64)]) -> String {
    inputs
        .iter()
        .map(|i| {
            let v = given
                .iter()
                .find(|g| g.0 == i.key)
                .map_or(i.default, |g| g.1.clamp(i.min, i.max));
            format!("{} = {v} {}", i.key, i.unit)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Material of a finish on a body with the corners `lo` and `hi`.
pub(crate) fn finish(
    section: &FinishSection,
    params: &ParamSet,
    (lo, hi): (Vec3<f64>, Vec3<f64>),
    materials: &mut Vec<String>,
) -> Result<Material, CliError> {
    let f = surfaces::find(&section.id)
        .ok_or_else(|| CliError(format!("unknown finish: {}", section.id)))?;
    let given = pairs(&section.inputs);
    materials.push(format!("finish: {} ({})", f.id, record(f.inputs, &given)));
    f.build(params, &given, 0.0, &Body { lo, hi })
        .map_err(CliError)
}

/// Computes a phenomenon and puts it into the scene.
pub(crate) fn add(
    section: &PhenomenonSection,
    params: &ParamSet,
    scene: &mut Scene,
    materials: &mut Vec<String>,
) -> Result<(), CliError> {
    let entry = echo_phenomena::find(&section.kind)
        .ok_or_else(|| CliError(format!("unknown phenomenon: {}", section.kind)))?;
    let given = pairs(&section.inputs);
    let [x, y, z] = section.position;
    let at = Placement {
        position: Vec3::new(x, y, z),
        rotation: rotation(section.rotation_deg),
        scale: section.scale,
    };
    entry
        .build(params, &given, section.time_s)
        .and_then(|parts| parts.placed(&at))
        .map_err(CliError)?
        .add_to(scene);
    materials.push(format!(
        "phenomenon: {} at {} s ({}), scale {} [{}]",
        entry.id,
        section.time_s,
        record(entry.inputs, &given),
        section.scale,
        entry.terms.join(" ")
    ));
    Ok(())
}

/// Rotation about x, then y, then z.
fn rotation(deg: [f64; 3]) -> Mat3<f64> {
    let [(sx, cx), (sy, cy), (sz, cz)] = deg.map(|d| d.to_radians().sin_cos());
    let x = Mat3::from_rows([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]);
    let y = Mat3::from_rows([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]);
    let z = Mat3::from_rows([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]);
    z * y * x
}

/// The catalogue as text; with an id, the inputs of that entry.
///
/// # Errors
/// Fails for an unknown id.
pub fn list(id: Option<&str>) -> Result<String, CliError> {
    let mut out = String::new();
    let inputs = |out: &mut String, list: &[Input]| {
        for i in list {
            let _ = writeln!(
                out,
                "  {} = {}  # {} [{}] {}..{}",
                i.key, i.default, i.label, i.unit, i.min, i.max
            );
        }
    };
    if let Some(id) = id {
        if let Some(p) = echo_phenomena::find(id) {
            let _ = writeln!(
                out,
                "{} {}\n{}\n{}",
                p.id,
                p.label,
                p.about,
                p.terms.join(" ")
            );
            if let Some(d) = p.duration {
                let _ = writeln!(out, "  time_s = 0..{d}");
            }
            inputs(&mut out, p.inputs);
        } else if let Some(f) = surfaces::find(id) {
            let _ = writeln!(
                out,
                "{} {}\n{}\n{}",
                f.id,
                f.label,
                f.about,
                f.terms.join(" ")
            );
            inputs(&mut out, f.inputs);
        } else {
            return Err(CliError(format!("no phenomenon or finish `{id}`")));
        }
        return Ok(out);
    }
    for g in Group::ALL {
        let mut head = true;
        for p in echo_phenomena::entries().filter(|p| p.group == g) {
            if std::mem::take(&mut head) {
                let _ = writeln!(out, "[{}]", g.label());
            }
            let _ = writeln!(out, "  {:<20} {}", p.id, p.label);
        }
    }
    let _ = writeln!(out, "[仕上げ (finish)]");
    for f in surfaces::FINISHES {
        let _ = writeln!(out, "  {:<20} {}", f.id, f.label);
    }
    Ok(out)
}

/// Scene file that shows an entry in its suggested view.
///
/// # Errors
/// Fails for an unknown id.
pub fn example(id: &str) -> Result<String, CliError> {
    use echo_phenomena::gallery::Light;
    let p = echo_phenomena::find(id).ok_or_else(|| CliError(format!("no phenomenon `{id}`")))?;
    let v = p.view;
    let (sun, sky, ground, rule) = match v.light {
        Light::Day(e, a) => (Some((e, a)), 0.15, Some(0.25), "sunny16"),
        Light::Sky(e, a) => (Some((e, a)), 0.15, None, "sunny16"),
        Light::Space(e, a) => (Some((e, a)), 0.0, None, "auto"),
        Light::Overcast | Light::Studio => (None, 0.15, Some(0.25), "auto"),
        Light::Dark => (None, 0.0, Some(0.05), "auto"),
        Light::Void => (None, 0.0, None, "auto"),
    };
    let (e, a) = sun.unwrap_or((45.0, 0.0));
    let distance = (0..3)
        .map(|k| (v.eye[k] - v.target[k]).powi(2))
        .sum::<f64>()
        .sqrt();
    let focal = 0.012 / (0.5 * v.fov.to_radians()).tan();
    let mut s = String::new();
    let _ = write!(
        s,
        r#"[meta]
title = "{}"

[render]
width = 480
height = 320
spp = 64
seed = 1

[camera]
eye = {:?}
target = {:?}
up = [0.0, {:.1}, {:.1}]
model = "thin_lens"
focal_length_m = {focal:.6}
f_number = {}
focus_distance_m = {:?}
sensor_width_m = 0.036
sensor_height_m = 0.024

[sun]
zenith_deg = {:?}
azimuth_deg = {a:?}
enabled = {}

[ground]
albedo = {:?}
enabled = {}
"#,
        p.label,
        v.eye,
        v.target,
        if (v.eye[0] - v.target[0]).hypot(v.eye[2] - v.target[2]) < 1e-3 * distance {
            0.0
        } else {
            1.0
        },
        if (v.eye[0] - v.target[0]).hypot(v.eye[2] - v.target[2]) < 1e-3 * distance {
            -1.0
        } else {
            0.0
        },
        // Close things need a small opening to be sharp.
        if distance < 1.0 { 22.0 } else { 8.0 },
        distance.max(1.1 * focal),
        (90.0 - e).clamp(0.5, 89.5),
        sun.is_some(),
        ground.unwrap_or(0.25),
        ground.is_some(),
    );
    if sky > 0.0 {
        let _ = write!(
            s,
            "\n[sky]\ntemperature_k = 5772.0\nhorizontal_ratio = {sky}\n"
        );
    }
    let _ = write!(s, "\n[[phenomenon]]\nkind = \"{}\"\n", p.id);
    if let Some(d) = p.duration {
        let _ = writeln!(s, "time_s = {:?}", 0.5 * d);
    }
    if !p.inputs.is_empty() {
        s.push_str("[phenomenon.inputs]\n");
        for i in p.inputs {
            let _ = writeln!(s, "{} = {:?} # {} [{}]", i.key, i.default, i.label, i.unit);
        }
    }
    let _ = write!(
        s,
        r#"
[sensor]
qe = 0.5
gain_e_per_dn = 2.0
full_well_e = 30000.0
read_noise_e_rms = 3.0
dark_rate_e_per_s = 0.1
black_level_dn = 512
adc_bits = 14

[exposure]
rule = "{rule}"
iso = 100.0
"#
    );
    Ok(s)
}
