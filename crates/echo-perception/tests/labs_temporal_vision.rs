//! Rules of the labs of T-0390 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_params::Registry;
use echo_perception::labs::temporal_vision::labs;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-16-006",
    "PH-16-007",
    "PH-16-008",
    "PH-16-022",
    "PH-16-023",
    "PH-16-024",
    "PH-16-060",
    "PH-16-061",
    "PH-16-062",
    "PH-16-065",
    "PH-16-074",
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
        return; // stub: T-0390 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
