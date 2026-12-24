//! Rules of the labs of T-0427 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_params::Registry;
use echo_thermo::labs::existing_s06_b::labs;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-06-035",
    "PH-06-036",
    "PH-06-037",
    "PH-06-038",
    "PH-06-039",
    "PH-06-040",
    "PH-06-041",
    "PH-06-042",
    "PH-06-043",
    "PH-06-044",
    "PH-06-045",
    "PH-06-048",
    "PH-06-049",
    "PH-06-051",
    "PH-06-052",
    "PH-06-054",
    "PH-06-056",
    "PH-06-061",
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
        return; // stub: T-0427 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
