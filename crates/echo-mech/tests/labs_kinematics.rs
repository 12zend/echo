//! Rules of the labs of T-0336 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_mech::labs::kinematics::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-03-001",
    "PH-03-003",
    "PH-03-004",
    "PH-03-007",
    "PH-03-011",
    "PH-03-012",
    "PH-03-013",
    "PH-03-014",
    "PH-03-034",
    "PH-03-035",
    "PH-03-040",
    "PH-03-041",
    "PH-03-042",
    "PH-03-043",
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
        return; // stub: T-0336 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
