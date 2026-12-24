//! Rules of the labs of T-0443 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_acoustics::labs::existing_s17_b::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-17-018",
    "PH-17-024",
    "PH-17-025",
    "PH-17-026",
    "PH-17-027",
    "PH-17-029",
    "PH-17-030",
    "PH-17-031",
    "PH-17-032",
    "PH-17-033",
    "PH-17-035",
    "PH-17-036",
    "PH-17-037",
    "PH-17-038",
    "PH-17-039",
    "PH-17-051",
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
        return; // stub: T-0443 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
