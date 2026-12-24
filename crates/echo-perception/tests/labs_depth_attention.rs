//! Rules of the labs of T-0391 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_params::Registry;
use echo_perception::labs::depth_attention::labs;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-16-028",
    "PH-16-029",
    "PH-16-030",
    "PH-16-035",
    "PH-16-063",
    "PH-16-064",
    "PH-16-058",
    "PH-16-059",
    "PH-16-076",
    "PH-16-077",
];

/// Assigned terms without a lab, each with the reason.
const OPEN: &[(&str, &str)] = &[];

#[test]
fn labs_follow_the_rules() {
    let params = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../params");
    let registry = Registry::load_dir(params).expect("params/ loads");
    let problems = echo_lab::verify::verify_labs(&labs(), &registry);
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn labs_cover_the_assigned_terms() {
    let covered: BTreeSet<&str> = labs()
        .iter()
        .flat_map(|l| l.terms.iter().copied())
        .collect();
    if covered.is_empty() {
        return; // stub: T-0391 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
