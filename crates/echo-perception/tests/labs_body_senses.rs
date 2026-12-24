//! Rules of the labs of T-0393 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_params::Registry;
use echo_perception::labs::body_senses::labs;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-16-039",
    "PH-16-040",
    "PH-16-041",
    "PH-16-042",
    "PH-16-043",
    "PH-16-044",
    "PH-16-045",
    "PH-16-054",
    "PH-16-055",
    "PH-16-056",
    "PH-16-057",
    "PH-16-075",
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
        return; // stub: T-0393 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
