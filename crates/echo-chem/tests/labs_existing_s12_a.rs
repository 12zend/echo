//! Rules of the labs of T-0439 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_chem::labs::existing_s12_a::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-11-007",
    "PH-11-008",
    "PH-11-009",
    "PH-11-012",
    "PH-11-014",
    "PH-11-015",
    "PH-11-028",
    "PH-11-030",
    "PH-11-032",
    "PH-11-033",
    "PH-11-035",
    "PH-11-037",
    "PH-11-038",
    "PH-11-041",
    "PH-11-050",
    "PH-11-051",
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
        return; // stub: T-0439 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
