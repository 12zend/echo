//! Rules of the labs of T-0447 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_complex::labs::existing_s19_b::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-19-019",
    "PH-19-020",
    "PH-19-021",
    "PH-19-022",
    "PH-19-023",
    "PH-19-024",
    "PH-19-025",
    "PH-19-026",
    "PH-19-027",
    "PH-19-028",
    "PH-19-029",
    "PH-19-030",
    "PH-19-031",
    "PH-19-032",
    "PH-19-033",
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
        return; // stub: T-0447 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
