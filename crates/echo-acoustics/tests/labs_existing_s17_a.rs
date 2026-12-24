//! Rules of the labs of T-0442 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_acoustics::labs::existing_s17_a::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-17-001",
    "PH-17-002",
    "PH-17-003",
    "PH-17-004",
    "PH-17-005",
    "PH-17-006",
    "PH-17-007",
    "PH-17-008",
    "PH-17-009",
    "PH-17-010",
    "PH-17-011",
    "PH-17-012",
    "PH-17-013",
    "PH-17-014",
    "PH-17-015",
    "PH-17-016",
    "PH-17-017",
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
        return; // stub: T-0442 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
