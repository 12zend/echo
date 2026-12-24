//! `echo-cli lab`: lists, runs and verifies the phenomenon labs of all crates (ADR-0008).
//!
//! Terms: PH-30-015, PH-30-016, PH-30-037, PH-31-017

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use echo_lab::{ImageKind, Lab, LabOutput, png};
use echo_params::{Overrides, Registry};

use crate::{CliError, err};

/// Every lab of every domain crate.
pub fn all_labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(echo_acoustics::labs::labs());
    all.extend(echo_atmos::labs::labs());
    all.extend(echo_bio::labs::labs());
    all.extend(echo_body::labs::labs());
    all.extend(echo_chem::labs::labs());
    all.extend(echo_complex::labs::labs());
    all.extend(echo_continuum::labs::labs());
    all.extend(echo_cosmos::labs::labs());
    all.extend(echo_em::labs::labs());
    all.extend(echo_everyday::labs::labs());
    all.extend(echo_fluid::labs::labs());
    all.extend(echo_geo::labs::labs());
    all.extend(echo_hydro::labs::labs());
    all.extend(echo_hypotheses::labs::labs());
    all.extend(echo_light::labs::labs());
    all.extend(echo_mech::labs::labs());
    all.extend(echo_micro::labs::labs());
    all.extend(echo_observer::labs::labs());
    all.extend(echo_optmat::labs::labs());
    all.extend(echo_perception::labs::labs());
    all.extend(echo_soft::labs::labs());
    all.extend(echo_solidstate::labs::labs());
    all.extend(echo_thermo::labs::labs());
    all.extend(echo_validate::labs::labs());
    all
}

/// Runs one lab with `overrides` and writes images (PNG), curves (CSV), sounds (WAV) and
/// `lab.json` with the checks and every departure from reality.
pub fn run_lab(
    id: &str,
    overrides: &Overrides,
    registry: &Registry,
    out: &Path,
) -> Result<LabOutput, CliError> {
    let lab = all_labs()
        .into_iter()
        .find(|l| l.id == id)
        .ok_or_else(|| CliError(format!("no lab `{id}`; see `echo-cli lab list`")))?;
    let params = registry.with_overrides(overrides).map_err(err)?;
    let result = (lab.run)(&params).map_err(err)?;
    fs::create_dir_all(out).map_err(err)?;
    for image in &result.images {
        fs::write(out.join(format!("{}.png", image.name)), png::encode(image)).map_err(err)?;
    }
    for s in &result.series {
        let mut text = format!("\"{}\",\"{}\"\n", s.x_label, s.y_label);
        for (x, y) in &s.points {
            writeln!(text, "{x},{y}").map_err(err)?;
        }
        fs::write(out.join(format!("{}.csv", s.name)), text).map_err(err)?;
    }
    for a in &result.audio {
        let path = out.join(format!("{}.wav", a.name));
        let scaled: Vec<f64> = a
            .pressure_pa
            .iter()
            .map(|p| f64::from(*p / a.full_scale_pa))
            .collect();
        echo_acoustics::instruments::tone::write_wav_mono16(&path, a.sample_rate, &scaled)
            .map_err(err)?;
    }
    let changed: Vec<_> = params
        .non_default()
        .into_iter()
        .map(|n| {
            serde_json::json!({
                "id": n.id, "unit": n.unit, "default": n.default, "value": n.value,
                "propagation": n.propagation.as_str(), "derived_from": n.derived_from,
                "read_by_this_lab": lab.params.contains(&n.id.as_str()),
            })
        })
        .collect();
    let report = serde_json::json!({
        "lab": lab.id,
        "title": lab.title,
        "terms": lab.terms,
        "counterfactual": !changed.is_empty(),
        "non_default": changed,
        "divergence_score": params.divergence_score(),
        "not_recomputed": params.warnings(),
        "defaults_hash": params.defaults_hash(),
        "warnings": result.warnings,
        "images": result.images.iter().map(|i| serde_json::json!({
            "file": format!("{}.png", i.name),
            "caption": i.caption,
            "kind": match i.kind { ImageKind::Camera => "camera", ImageKind::Diagnostic => "diagnostic" },
        })).collect::<Vec<_>>(),
        "checks": result.checks.iter().map(|c| serde_json::json!({
            "name": c.name, "terms": c.terms, "evidence": c.evidence.as_str(), "basis": c.basis,
            "value": c.value, "expected": c.expected, "tolerance": c.tolerance,
            "passed": c.passed(),
        })).collect::<Vec<_>>(),
    });
    let text = serde_json::to_string_pretty(&report).map_err(err)?;
    fs::write(out.join("lab.json"), text).map_err(err)?;
    Ok(result)
}
