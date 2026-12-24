//! Rules of the labs of T-0434 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_optmat::labs::existing_s08_d::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-08-092",
    "PH-08-093",
    "PH-08-094",
    "PH-08-103",
    "PH-08-104",
    "PH-08-105",
    "PH-08-106",
    "PH-08-107",
    "PH-08-108",
    "PH-08-110",
    "PH-08-112",
    "PH-08-113",
    "PH-08-114",
    "PH-08-115",
    "PH-08-119",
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
        return; // stub: T-0434 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
