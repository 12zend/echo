//! Tests of the sky dome writer and of the scene conflicts of `[place_time]` (T-0078).
//!
//! The dome test uses 200 paths and a 16×16 image, so that it runs quickly. The accuracy of the
//! sky is tested in `tests/sky_table.rs`.

use std::path::PathBuf;

use echo_cli::config::SceneFile;
use echo_cli::dome::{DomeFile, render_dome};
use echo_cli::{default_params, load_registry, setup};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn d1_text() -> String {
    std::fs::read_to_string(repo().join("scenes/d1_window_glass.echo.toml")).expect("read D1")
}

/// D1 as a TOML table, with the physical sky's paths reduced.
fn d1_table() -> toml::Value {
    let mut table: toml::Value = toml::from_str(&d1_text()).expect("parse D1");
    table["atmosphere"]["paths"] = toml::Value::Integer(200);
    table
}

fn build(table: &toml::Value) -> Result<echo_cli::setup::RenderSetup, echo_cli::CliError> {
    let file: SceneFile = toml::from_str(&toml::to_string(table).unwrap()).expect("scene");
    let registry = load_registry(&repo().join("params")).expect("params");
    setup::build_from_file(&file, &repo().join("scenes"), &registry)
}

#[test]
fn place_time_refuses_a_sun_given_by_angles_and_the_provisional_sky() {
    // Zenith and azimuth together with [place_time].
    let mut t = d1_table();
    t["sun"]
        .as_table_mut()
        .unwrap()
        .insert("zenith_deg".into(), toml::Value::Float(60.0));
    let err = build(&t)
        .err()
        .expect("zenith with place_time must be refused");
    assert!(err.to_string().contains("zenith_deg"), "{err}");

    // [sky] with [place_time].
    let mut t = d1_table();
    let mut sky = toml::map::Map::new();
    sky.insert("temperature_k".into(), toml::Value::Float(5772.0));
    sky.insert("horizontal_ratio".into(), toml::Value::Float(0.15));
    t.as_table_mut()
        .unwrap()
        .insert("sky".into(), toml::Value::Table(sky));
    let err = build(&t)
        .err()
        .expect("[sky] with place_time must be refused");
    assert!(err.to_string().contains("[sky]"), "{err}");

    // [place_time] without [atmosphere].
    let mut t = d1_table();
    t.as_table_mut().unwrap().remove("atmosphere");
    let err = build(&t).err().expect("place_time needs atmosphere");
    assert!(err.to_string().contains("[atmosphere]"), "{err}");

    // A malformed time.
    let mut t = d1_table();
    t["place_time"]["utc"] = toml::Value::String("2026-01-20 12:12".into());
    let err = build(&t).err().expect("malformed time must be refused");
    assert!(err.to_string().contains("YYYY-MM-DDTHH:MM:SSZ"), "{err}");
}

#[test]
fn the_sun_without_place_time_needs_zenith_and_azimuth_as_before() {
    let mut t = d1_table();
    let root = t.as_table_mut().unwrap();
    root.remove("place_time");
    root.remove("atmosphere");
    let sun = root.get_mut("sun").unwrap().as_table_mut().unwrap();
    sun.insert("zenith_deg".into(), toml::Value::Float(60.0));
    sun.insert("azimuth_deg".into(), toml::Value::Float(0.0));
    let setup = build(&t).expect("the old sun section builds");
    assert!(setup.atmos.is_none());
    let d = setup.sun_direction;
    // Zenith 60°: the vertical component is cos 60° = 0.5.
    assert!((d.y - 0.5).abs() < 1e-9, "y {}", d.y);
}

#[test]
fn sky_dome_writes_the_three_images_and_the_metadata() {
    let text = std::fs::read_to_string(repo().join("scenes/sky_dome.echo.toml")).expect("read");
    let mut file: DomeFile = toml::from_str(&text).expect("parse dome scene");
    file.atmosphere.paths = 200;
    file.dome.width = 16;
    file.dome.height = 16;
    let registry = load_registry(&repo().join("params")).expect("params");
    let params = default_params(&registry).expect("defaults");
    let dir = std::env::temp_dir().join(format!("echo_sky_dome_test_{}", std::process::id()));
    let report = render_dome(&params, &file, Some("2026-04-20T11:15:00Z"), &dir).expect("dome");
    assert!(
        (report.sun_altitude_deg - 60.0).abs() < 2.0,
        "sun altitude {}",
        report.sun_altitude_deg
    );
    assert!(report.zenith_luminance_cd_m2 > 0.0);
    assert!(report.max_dolp <= 1.0 && report.max_dolp > 0.0);
    for name in [
        "dome_preview.ppm",
        "dolp.pgm",
        "q_over_i.pgm",
        "metadata.json",
    ] {
        let bytes = std::fs::read(dir.join(name)).expect(name);
        assert!(!bytes.is_empty(), "{name} is empty");
    }
    let ppm = std::fs::read(dir.join("dome_preview.ppm")).unwrap();
    assert!(ppm.starts_with(b"P6\n16 16\n255\n"));
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("metadata.json")).unwrap()).unwrap();
    assert_eq!(meta["atmosphere"]["model"], "us1976");
    // The zenith of an aerosol-free sky is bluer than any blackbody, so it has no correlated
    // temperature and the metadata must not state one.
    assert!(meta["atmosphere"]["photometry"]["zenith_cct_k"].is_null());
    let _ = std::fs::remove_dir_all(&dir);
}
