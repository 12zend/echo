//! Rules every lab has to satisfy (`docs/00_vision.md` §4, items 3 to 6).
//!
//! Terms: PH-30-015, PH-30-016, PH-30-037

use std::collections::BTreeSet;

use echo_params::{Overrides, Registry};

use crate::{Lab, LabOutput};

/// Runs all labs and returns every violated rule, empty when all hold.
///
/// - ids are unique; each lab names terms and at least one parameter;
/// - the default run succeeds, is deterministic, finite, and passes all of its checks;
/// - every term has a check, and the lab shows an image, a curve or a sound;
/// - every listed parameter changes the observable output when it is changed.
pub fn verify_labs(labs: &[Lab], registry: &Registry) -> Vec<String> {
    let mut bad = Vec::new();
    let mut ids = BTreeSet::new();
    for lab in labs {
        if !ids.insert(lab.id) {
            bad.push(format!("{}: duplicate id", lab.id));
        }
        for problem in verify_lab(lab, registry) {
            bad.push(format!("{}: {problem}", lab.id));
        }
    }
    bad
}

fn verify_lab(lab: &Lab, registry: &Registry) -> Vec<String> {
    let mut bad = Vec::new();
    if lab.terms.is_empty() {
        bad.push("no terms".to_string());
    }
    if lab.params.is_empty() {
        bad.push("no counterfactual parameter".to_string());
    }
    let defaults = match registry.with_overrides(&Overrides::new()) {
        Ok(p) => p,
        Err(e) => return vec![format!("defaults: {e}")],
    };
    let base = match (lab.run)(&defaults) {
        Ok(out) => out,
        Err(e) => {
            bad.push(format!("default run failed: {e}"));
            return bad;
        }
    };
    match (lab.run)(&defaults) {
        Ok(again) if same(&base, &again) => {}
        _ => bad.push("not deterministic".to_string()),
    }
    if base.images.is_empty() && base.series.is_empty() && base.audio.is_empty() {
        bad.push("nothing observable: no image, curve or sound".to_string());
    }
    bad.extend(malformed(&base));
    for c in base.checks.iter().filter(|c| !c.passed()) {
        bad.push(format!(
            "check `{}`: {:.6e}, expected {:.6e} ± {:.2e} ({})",
            c.name, c.value, c.expected, c.tolerance, c.basis
        ));
    }
    for term in lab.terms {
        if !base.checks.iter().any(|c| c.terms.contains(term)) {
            bad.push(format!("{term} has no check"));
        }
    }
    for id in lab.params {
        if let Err(e) = live_parameter(lab, registry, &base, id) {
            bad.push(e);
        }
    }
    bad
}

/// Bitwise comparison: `NaN` compares equal to itself, `0.0` and `-0.0` differ.
fn same(a: &LabOutput, b: &LabOutput) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

fn malformed(out: &LabOutput) -> Vec<String> {
    let mut bad = Vec::new();
    for i in &out.images {
        if i.width * i.height != i.pixels.len() || i.pixels.is_empty() {
            bad.push(format!("image `{}` has a wrong size", i.name));
        }
        if i.pixels.iter().flatten().any(|v| !v.is_finite()) {
            bad.push(format!("image `{}` is not finite", i.name));
        }
        if i.pixels.iter().all(|p| *p == i.pixels[0]) {
            bad.push(format!("image `{}` is uniform", i.name));
        }
    }
    for s in &out.series {
        if s.points.len() < 2 {
            bad.push(format!("series `{}` has fewer than two points", s.name));
        }
        if s.points
            .iter()
            .any(|(x, y)| !(x.is_finite() && y.is_finite()))
        {
            bad.push(format!("series `{}` is not finite", s.name));
        }
    }
    for a in &out.audio {
        if a.pressure_pa.iter().any(|v| !v.is_finite()) || a.pressure_pa.iter().all(|v| *v == 0.0) {
            bad.push(format!("audio `{}` is silent or not finite", a.name));
        }
    }
    for c in &out.checks {
        if c.basis.trim().is_empty() || c.tolerance.is_nan() || c.tolerance < 0.0 {
            bad.push(format!(
                "check `{}` has no basis or a bad tolerance",
                c.name
            ));
        }
    }
    bad
}

/// Moves one parameter a tenth of the way to each end of its range; at least one of the two runs
/// must succeed and change what is observed.
fn live_parameter(
    lab: &Lab,
    registry: &Registry,
    base: &LabOutput,
    id: &str,
) -> Result<(), String> {
    let def = registry.def(id).map_err(|e| format!("{id}: {e}"))?;
    let mut errors = Vec::new();
    for end in [def.range.1, def.range.0] {
        let value = def.default + 0.1 * (end - def.default);
        if value == def.default {
            continue;
        }
        let mut o = Overrides::new();
        o.set(id, value);
        let params = registry
            .with_overrides(&o)
            .map_err(|e| format!("{id}: {e}"))?;
        match (lab.run)(&params) {
            Ok(out) if !same_observable(base, &out) => return Ok(()),
            Ok(_) => errors.push(format!("no change at {value}")),
            Err(e) => errors.push(format!("error at {value}: {e}")),
        }
    }
    Err(format!("parameter {id} is dead: {}", errors.join("; ")))
}

fn same_observable(a: &LabOutput, b: &LabOutput) -> bool {
    format!("{:?}{:?}{:?}", a.images, a.series, a.audio)
        == format!("{:?}{:?}{:?}", b.images, b.series, b.audio)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Check, Evidence, LabError, Series};
    use echo_params::ParamSet;

    const TOML: &str = r#"
[test.length]
label = "l"
unit = "1"
default = 2.0
source = "test"
range = [1.0, 4.0]
propagation = ["direct"]
[test.unused]
label = "u"
unit = "1"
default = 1.0
source = "test"
range = [0.5, 2.0]
propagation = ["direct"]
"#;

    fn square(p: &ParamSet) -> Result<LabOutput, LabError> {
        let l = p.get_f64("test.length")?;
        Ok(LabOutput {
            series: vec![Series::new("area", "x", "y", vec![(0.0, 0.0), (l, l * l)])],
            checks: vec![Check::relative(
                "area",
                &["PH-01-001"],
                (Evidence::Analytic, "l^2"),
                l * l,
                l.powi(2),
                1e-12,
            )],
            ..LabOutput::default()
        })
    }

    #[test]
    fn a_good_lab_passes_and_each_rule_can_fail() {
        let reg = Registry::from_toml_strs(&[("t", TOML)]).unwrap();
        let good = Lab {
            id: "test.square",
            title: "t",
            terms: &["PH-01-001"],
            params: &["test.length"],
            run: square,
        };
        assert_eq!(verify_labs(&[good], &reg), Vec::<String>::new());
        let dead = Lab {
            params: &["test.length", "test.unused"],
            ..good
        };
        assert!(verify_labs(&[dead], &reg)[0].contains("dead"));
        let unproved = Lab {
            terms: &["PH-01-001", "PH-01-002"],
            ..good
        };
        assert!(verify_labs(&[unproved], &reg)[0].contains("PH-01-002 has no check"));
        assert!(verify_labs(&[good, good], &reg)[0].contains("duplicate"));
    }
}
