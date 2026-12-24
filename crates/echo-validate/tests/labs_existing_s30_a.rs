//! Rules of the labs of T-0451 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_params::Registry;
use echo_validate::labs::existing_s30_a::labs;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-01-001",
    "PH-01-002",
    "PH-01-003",
    "PH-01-006",
    "PH-01-007",
    "PH-01-011",
    "PH-01-012",
    "PH-01-013",
    "PH-01-014",
    "PH-01-015",
    "PH-01-019",
    "PH-01-020",
    "PH-01-021",
    "PH-01-033",
    "PH-01-039",
    "PH-01-040",
    "PH-01-047",
    "PH-30-015",
    "PH-30-016",
    "PH-30-036",
    "PH-30-037",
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
        return; // stub: T-0451 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
