//! Rules of the labs of T-0419 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_mech::labs::existing_s03_b::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-03-025",
    "PH-03-026",
    "PH-03-028",
    "PH-03-029",
    "PH-03-030",
    "PH-03-031",
    "PH-03-032",
    "PH-03-033",
    "PH-03-037",
    "PH-03-038",
    "PH-03-039",
    "PH-03-044",
    "PH-03-045",
    "PH-03-046",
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
        return; // stub: T-0419 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
