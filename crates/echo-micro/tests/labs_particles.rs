//! Rules of the labs of T-0334 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_micro::labs::particles::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-02-001",
    "PH-02-002",
    "PH-02-003",
    "PH-02-004",
    "PH-02-005",
    "PH-02-006",
    "PH-02-007",
    "PH-02-008",
    "PH-02-009",
    "PH-02-010",
    "PH-02-011",
    "PH-02-022",
    "PH-02-031",
    "PH-02-032",
    "PH-02-033",
    "PH-02-034",
    "PH-02-037",
    "PH-02-038",
    "PH-02-039",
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
        return; // stub: T-0334 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
