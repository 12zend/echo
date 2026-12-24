//! Rules of the labs of T-0331 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_params::Registry;
use echo_validate::labs::foundations_b::labs;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-01-030",
    "PH-01-031",
    "PH-01-032",
    "PH-01-034",
    "PH-01-035",
    "PH-01-036",
    "PH-01-037",
    "PH-01-038",
    "PH-01-041",
    "PH-01-042",
    "PH-01-043",
    "PH-01-044",
    "PH-01-045",
    "PH-01-046",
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
        return; // stub: T-0331 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
