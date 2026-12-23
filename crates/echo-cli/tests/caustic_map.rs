//! Caustic irradiance map settings of the CLI (T-0101): the `[render] caustic_map` section.
//!
//! The scene is parsed, not built, so the test does not compute the sky table. Building the map
//! itself is covered by the light-path tests of `echo-light` (`tests/caustic_map*.rs`).
//!
//! Terms: PH-08-051

use std::path::Path;

use echo_cli::config::SceneFile;

fn d1_text() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes/d1_window_glass.echo.toml");
    std::fs::read_to_string(path).expect("read the D1 scene")
}

/// The D1 scene without its `caustic_map` line, with `line` inserted after `caustics`.
fn d1_with(line: &str) -> String {
    let base = d1_text().replace("caustic_map = { cell_mm = 0.2 }\n", "");
    let anchor = "caustics = \"light_tracer\"\n";
    assert!(
        base.contains(anchor),
        "the D1 scene must enable the light tracer"
    );
    base.replacen(anchor, &format!("{anchor}{line}\n"), 1)
}

#[test]
fn caustic_map_section_parses() {
    let file: SceneFile =
        toml::from_str(&d1_with("caustic_map = { cell_mm = 0.2 }")).expect("the section parses");
    let map = file.render.caustic_map.expect("the map section is present");
    assert_eq!(map.cell_mm, 0.2);
}

#[test]
fn d1_uses_the_caustic_map_by_default() {
    let file: SceneFile = toml::from_str(&d1_text()).expect("the D1 scene parses");
    let map = file.render.caustic_map.expect("D1 enables the caustic map");
    assert_eq!(map.cell_mm, 0.2);
}

#[test]
fn caustic_map_is_off_when_absent() {
    let base = d1_text().replace("caustic_map = { cell_mm = 0.2 }\n", "");
    let file: SceneFile = toml::from_str(&base).expect("the scene without the map parses");
    assert!(file.render.caustic_map.is_none());
}

#[test]
fn caustic_map_rejects_unknown_keys() {
    // A wrong unit name must not be silently ignored (the section denies unknown fields).
    let result: Result<SceneFile, _> =
        toml::from_str(&d1_with("caustic_map = { cell_um = 200.0 }"));
    assert!(result.is_err(), "an unknown key must be rejected");
}
