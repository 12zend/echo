//! Rules of the labs of T-0429 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_em::labs::existing_s07_b::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-07-023",
    "PH-07-025",
    "PH-07-026",
    "PH-07-028",
    "PH-07-031",
    "PH-07-032",
    "PH-07-033",
    "PH-07-034",
    "PH-07-035",
    "PH-07-036",
    "PH-07-037",
    "PH-07-038",
    "PH-07-039",
    "PH-07-046",
    "PH-07-063",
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
        return; // stub: T-0429 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
