//! Rules of the labs of T-0422 (ADR-0008).

use std::collections::BTreeSet;
use std::path::PathBuf;

use echo_continuum::labs::existing_s04_b::labs;
use echo_params::Registry;

/// Terms assigned to this module.
const TERMS: &[&str] = &[
    "PH-04-021",
    "PH-04-022",
    "PH-04-023",
    "PH-04-025",
    "PH-04-028",
    "PH-04-029",
    "PH-04-030",
    "PH-04-042",
    "PH-04-043",
    "PH-04-044",
    "PH-04-057",
    "PH-04-058",
    "PH-04-060",
    "PH-04-062",
    "PH-04-063",
    "PH-04-064",
];

/// Assigned terms without a lab, each with the reason.
const OPEN: &[(&str, &str)] = &[(
    "PH-04-029",
    "covered by the bending lab of existing_s04_a (residual stress after unloading)",
)];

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
        return; // stub: T-0422 has not started
    }
    let missing: Vec<&&str> = TERMS
        .iter()
        .filter(|t| !covered.contains(**t) && !OPEN.iter().any(|(o, _)| o == *t))
        .collect();
    assert!(missing.is_empty(), "terms without a lab: {missing:?}");
}
