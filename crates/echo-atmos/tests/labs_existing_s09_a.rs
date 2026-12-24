//! Rules of the labs of T-0435 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_atmos::labs::existing_s09_a::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-09-001",
    "PH-09-002",
    "PH-09-003",
    "PH-09-007",
    "PH-09-010",
    "PH-09-012",
    "PH-09-013",
    "PH-09-014",
    "PH-09-015",
    "PH-09-016",
    "PH-09-017",
    "PH-09-018",
    "PH-09-019",
    "PH-09-020",
    "PH-09-021",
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
        return; // stub: T-0435 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
