//! Rules of the labs of T-0446 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_complex::labs::existing_s19_a::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-19-001",
    "PH-19-002",
    "PH-19-003",
    "PH-19-006",
    "PH-19-007",
    "PH-19-008",
    "PH-19-009",
    "PH-19-010",
    "PH-19-011",
    "PH-19-013",
    "PH-19-014",
    "PH-19-015",
    "PH-19-016",
    "PH-19-017",
    "PH-19-018",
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
        return; // stub: T-0446 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
