//! Rules of the labs of T-0428 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_em::labs::existing_s07_a::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-07-004",
    "PH-07-006",
    "PH-07-007",
    "PH-07-008",
    "PH-07-012",
    "PH-07-013",
    "PH-07-014",
    "PH-07-015",
    "PH-07-016",
    "PH-07-017",
    "PH-07-018",
    "PH-07-019",
    "PH-07-020",
    "PH-07-021",
    "PH-07-022",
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
        return; // stub: T-0428 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
