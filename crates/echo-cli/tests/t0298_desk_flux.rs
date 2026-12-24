//! Desk caustic flux of the rounded outer base edge (T-0298), run once by hand.
//!
//! Builds the L6-frame scene (sun altitude 25 deg, water fill 0.06 m) with the sharp edge
//! (`base_round_m = 0`) and with a 2 mm rounded edge, and reports the total caustic flux that
//! the light tracer deposits on the desk. The echo grid itself is not readable from outside
//! `echo-light` (the cell lookup is crate-private), so only this total is compared with the
//! independent trace.
//!
//! The test is `#[ignore]`: it runs the light tracer for both scenes.
//!
//! Terms: PH-08-051, PH-08-038

use std::path::PathBuf;

use echo_cli::load_registry;
use echo_cli::setup::build;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn flux_of(text: &str) -> f64 {
    let registry = load_registry(&repo_root().join("params")).expect("load params");
    let setup = build(text, &repo_root().join("scenes"), &registry).expect("build the scene");
    setup
        .caustic_map
        .as_ref()
        .expect("the scene has a caustic map")
        .total_flux()
}

#[test]
#[ignore = "runs the light tracer on the L6 frame; run by hand"]
fn rounded_edge_desk_flux_against_sharp() {
    let path = repo_root().join("target/t0298/rounded.echo.toml");
    let rounded = std::fs::read_to_string(&path).expect("read the rounded scene");
    assert!(
        rounded.contains("base_round_m = 0.002"),
        "scene has the 2 mm edge"
    );
    let sharp = rounded.replace("base_round_m = 0.002", "base_round_m = 0.0");
    let f_sharp = flux_of(&sharp);
    let f_round = flux_of(&rounded);
    eprintln!("desk caustic flux: sharp {f_sharp:.6e} W, rounded 2 mm {f_round:.6e} W");
    eprintln!("ratio rounded / sharp = {:.5}", f_round / f_sharp);
    assert!(f_sharp > 0.0 && f_round > 0.0);
}
