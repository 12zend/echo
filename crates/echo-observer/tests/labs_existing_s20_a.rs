//! Rules of the labs of T-0448 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_observer::labs::existing_s20_a::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-20-002",
    "PH-20-003",
    "PH-20-004",
    "PH-20-006",
    "PH-20-007",
    "PH-20-008",
    "PH-20-011",
    "PH-20-012",
    "PH-20-013",
    "PH-20-014",
    "PH-20-015",
    "PH-20-016",
    "PH-20-021",
    "PH-28-001",
    "PH-28-004",
    "PH-28-007",
    "PH-28-008",
    "PH-28-009",
    "PH-28-010",
    "PH-28-013",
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
        return; // stub: T-0448 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
