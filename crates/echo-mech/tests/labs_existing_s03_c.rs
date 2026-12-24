//! Rules of the labs of T-0420 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_mech::labs::existing_s03_c::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-03-047",
    "PH-03-048",
    "PH-03-049",
    "PH-03-050",
    "PH-03-052",
    "PH-03-055",
    "PH-03-057",
    "PH-25-001",
    "PH-25-002",
    "PH-25-003",
    "PH-25-004",
    "PH-25-009",
    "PH-25-011",
    "PH-25-012",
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
        return; // stub: T-0420 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
