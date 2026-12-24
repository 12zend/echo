//! Rules of the labs of T-0418 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_mech::labs::existing_s03_a::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-03-002",
    "PH-03-005",
    "PH-03-006",
    "PH-03-008",
    "PH-03-009",
    "PH-03-010",
    "PH-03-015",
    "PH-03-016",
    "PH-03-017",
    "PH-03-018",
    "PH-03-019",
    "PH-03-020",
    "PH-03-021",
    "PH-03-022",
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
        return; // stub: T-0418 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
