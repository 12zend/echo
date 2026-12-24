//! Rules of the labs of T-0433 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_optmat::labs::existing_s08_c::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-08-054",
    "PH-08-055",
    "PH-08-058",
    "PH-08-059",
    "PH-08-077",
    "PH-08-078",
    "PH-08-079",
    "PH-08-080",
    "PH-08-083",
    "PH-08-084",
    "PH-08-085",
    "PH-08-086",
    "PH-08-087",
    "PH-08-089",
    "PH-08-090",
    "PH-08-091",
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
        return; // stub: T-0433 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
