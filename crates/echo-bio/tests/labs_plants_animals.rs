//! Rules of the labs of T-0381 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_bio::labs::plants_animals::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-14-037",
    "PH-14-038",
    "PH-14-059",
    "PH-14-060",
    "PH-14-061",
    "PH-14-063",
    "PH-14-064",
    "PH-14-065",
    "PH-14-066",
    "PH-14-067",
    "PH-14-068",
    "PH-14-070",
    "PH-14-071",
    "PH-14-072",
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
        return; // stub: T-0381 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
