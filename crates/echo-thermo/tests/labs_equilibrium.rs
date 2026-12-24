//! Rules of the labs of T-0347 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_params::Registry;
use echo_thermo::labs::equilibrium::labs;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-06-006",
    "PH-06-007",
    "PH-06-010",
    "PH-06-011",
    "PH-06-012",
    "PH-06-013",
    "PH-06-014",
    "PH-06-021",
    "PH-06-022",
    "PH-06-055",
    "PH-06-057",
    "PH-06-058",
    "PH-06-059",
    "PH-06-060",
    "PH-06-062",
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
        return; // stub: T-0347 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
