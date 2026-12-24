//! Rules of the labs of T-0426 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_params::Registry;
use echo_thermo::labs::existing_s06_a::labs;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-06-001",
    "PH-06-002",
    "PH-06-003",
    "PH-06-004",
    "PH-06-005",
    "PH-06-008",
    "PH-06-009",
    "PH-06-015",
    "PH-06-016",
    "PH-06-017",
    "PH-06-018",
    "PH-06-019",
    "PH-06-020",
    "PH-06-023",
    "PH-06-024",
    "PH-06-025",
    "PH-06-026",
    "PH-06-033",
    "PH-06-034",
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
        return; // stub: T-0426 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
