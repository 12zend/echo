//! Rules of the labs of T-0417 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_params::Registry;
use echo_validate::labs::model_distinctions::labs;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-31-001",
    "PH-31-002",
    "PH-31-003",
    "PH-31-004",
    "PH-31-005",
    "PH-31-006",
    "PH-31-007",
    "PH-31-008",
    "PH-31-009",
    "PH-31-010",
    "PH-31-011",
    "PH-31-012",
    "PH-31-013",
    "PH-31-014",
    "PH-31-015",
    "PH-31-016",
    "PH-31-017",
    "PH-31-018",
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
        return; // stub: T-0417 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
