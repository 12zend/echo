//! Rules of the labs of T-0333 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_micro::labs::radiation::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-02-023",
    "PH-02-024",
    "PH-02-025",
    "PH-02-026",
    "PH-02-030",
    "PH-02-040",
    "PH-02-041",
    "PH-02-047",
    "PH-02-048",
    "PH-02-049",
    "PH-02-050",
    "PH-02-051",
    "PH-02-052",
    "PH-02-053",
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
        return; // stub: T-0333 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
