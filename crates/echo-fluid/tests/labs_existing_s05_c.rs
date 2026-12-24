//! Rules of the labs of T-0425 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_fluid::labs::existing_s05_c::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-05-063",
    "PH-05-067",
    "PH-05-068",
    "PH-05-072",
    "PH-05-073",
    "PH-05-074",
    "PH-05-075",
    "PH-05-076",
    "PH-05-077",
    "PH-05-078",
    "PH-05-082",
    "PH-05-083",
    "PH-05-085",
    "PH-05-086",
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
        return; // stub: T-0425 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
