//! Rules of the labs of T-0431 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_optmat::labs::existing_s08_a::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-08-001",
    "PH-08-002",
    "PH-08-005",
    "PH-08-006",
    "PH-08-007",
    "PH-08-008",
    "PH-08-009",
    "PH-08-010",
    "PH-08-011",
    "PH-08-013",
    "PH-08-014",
    "PH-08-021",
    "PH-08-022",
    "PH-08-024",
    "PH-08-026",
    "PH-08-027",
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
        return; // stub: T-0431 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
