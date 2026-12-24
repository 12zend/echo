//! Rules of the labs of T-0430 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_em::labs::existing_s07_c::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-07-065",
    "PH-07-066",
    "PH-07-067",
    "PH-07-069",
    "PH-07-071",
    "PH-21-001",
    "PH-21-002",
    "PH-21-003",
    "PH-21-004",
    "PH-21-005",
    "PH-21-006",
    "PH-21-008",
    "PH-21-013",
    "PH-21-015",
    "PH-21-016",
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
        return; // stub: T-0430 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
