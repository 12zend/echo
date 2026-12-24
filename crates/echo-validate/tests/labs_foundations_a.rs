//! Rules of the labs of T-0330 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_params::Registry;
use echo_validate::labs::foundations_a::labs;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-01-004",
    "PH-01-005",
    "PH-01-008",
    "PH-01-009",
    "PH-01-010",
    "PH-01-016",
    "PH-01-017",
    "PH-01-018",
    "PH-01-022",
    "PH-01-023",
    "PH-01-024",
    "PH-01-025",
    "PH-01-026",
    "PH-01-027",
    "PH-01-028",
    "PH-01-029",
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
        return; // stub: T-0330 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
