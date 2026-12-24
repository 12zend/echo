//! Rules of the labs of T-0440 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_chem::labs::existing_s12_b::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-12-002",
    "PH-12-003",
    "PH-12-004",
    "PH-12-005",
    "PH-12-007",
    "PH-12-008",
    "PH-12-009",
    "PH-12-010",
    "PH-12-030",
    "PH-24-001",
    "PH-24-002",
    "PH-24-003",
    "PH-24-008",
    "PH-24-009",
    "PH-24-010",
    "PH-24-011",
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
        return; // stub: T-0440 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
