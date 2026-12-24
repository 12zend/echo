//! Rules of the labs of T-0379 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_bio::labs::cells::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-14-023",
    "PH-14-024",
    "PH-14-025",
    "PH-14-026",
    "PH-14-027",
    "PH-14-028",
    "PH-14-029",
    "PH-14-041",
    "PH-14-042",
    "PH-14-046",
    "PH-14-047",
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
        return; // stub: T-0379 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
