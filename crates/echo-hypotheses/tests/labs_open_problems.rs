//! Rules of the labs of T-0413 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_hypotheses::labs::open_problems::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-29-001",
    "PH-29-002",
    "PH-29-003",
    "PH-29-004",
    "PH-29-005",
    "PH-29-006",
    "PH-29-007",
    "PH-29-008",
    "PH-29-009",
    "PH-29-010",
    "PH-29-011",
    "PH-29-012",
    "PH-29-013",
    "PH-29-014",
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
        return; // stub: T-0413 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
