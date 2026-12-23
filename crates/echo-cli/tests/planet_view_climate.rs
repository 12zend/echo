//! Tests of the climate land surface of the planet view (T-0237).
//!
//! - The spectral mixes equal the table values combined with the fractions in
//!   `planet_view::surface_spectra` (checked against `SurfaceTable` directly).
//! - The scene file accepts `surface = "uniform"` (default) and `surface = "climate"`.
//! - The full climate render (zonal model with its spin-up) is `#[ignore]`d: it takes minutes in
//!   debug builds. Run it with `cargo test --release -p echo-cli --test planet_view_climate -- --ignored`.
//!
//! Terms: PH-08-007, PH-09-035

use echo_cli::planet_view::{
    PlanetFile, SurfaceKind, surface_spectra, year_fraction_from_perihelion,
};
use echo_core::units::Length;
use echo_optmat::natural::SurfaceTable;

fn nodes() -> Vec<f64> {
    (0..=16).map(|k| 400.0 + 20.0 * k as f64).collect()
}

#[test]
fn tundra_and_desert_are_the_stated_mixes_of_the_table() {
    let spectra = surface_spectra(&nodes()).expect("spectra");
    let table = SurfaceTable::load().expect("table");
    for (k, nm) in nodes().iter().enumerate() {
        let r = |id: &str| {
            table
                .reflectance(id, Length::new(nm * 1e-9))
                .expect("value")
        };
        let grass = r("grass_lawn_green");
        let soil = r("soil_playa_mud_2001");
        let sand = r("sand_del2_dry");
        let forest = r("canopy_spruce_forest");
        assert_eq!(spectra.forest[k], forest, "forest at {nm} nm");
        assert_eq!(spectra.grass[k], grass);
        assert!((spectra.tundra[k] - 0.5 * (grass + soil)).abs() < 1e-15);
        assert!((spectra.desert[k] - 0.5 * (sand + soil)).abs() < 1e-15);
        assert!((0.0..=1.0).contains(&spectra.tundra[k]));
    }
}

#[test]
fn the_forest_is_the_canopy_not_a_single_leaf() {
    // The forest uses the canopy spectrum (PH-08-007 with the group of leaves). The table's
    // leaf spectra are not used for the forest.
    let spectra = surface_spectra(&nodes()).expect("spectra");
    let table = SurfaceTable::load().expect("table");
    // Index 7 of `nodes()` is 540 nm.
    let leaf = table
        .reflectance("leaf_oak_fresh", Length::new(540e-9))
        .expect("leaf");
    let canopy = table
        .reflectance("canopy_spruce_forest", Length::new(540e-9))
        .expect("canopy");
    assert!((spectra.forest[7] - canopy).abs() < 1e-15);
    assert!(
        (canopy - leaf).abs() > 1e-3,
        "the canopy and the leaf must differ for this test to mean anything"
    );
}

#[test]
fn ice_and_snow_use_the_snow_spectrum() {
    let spectra = surface_spectra(&nodes()).expect("spectra");
    assert_eq!(spectra.ice, spectra.snow);
    for v in &spectra.snow {
        assert!((0.0..=1.0).contains(v));
    }
}

fn scene(surface: &str) -> String {
    format!(
        r#"
[view]
utc = "2026-03-20T15:20:00Z"
delta_t_s = 69.2
subpoint_latitude_deg = 0.0
subpoint_longitude_deg = 0.0
altitude_m = 35786000.0
width = 16
height = 16
field_factor = 1.08
white_luminance_cd_m2 = 15000.0

[atmosphere]
model = "us1976"
paths = 2
seed = 1

[terrain]
seed = 20260
lmax = 20
mask_nlat = 36
mask_nlon = 72

[ground]
wind_speed_m_s = 7.0
wind_upwind_azimuth_deg = 0.0
land_albedo = 0.2
surface = "{surface}"
"#
    )
}

#[test]
fn surface_option_parses_with_uniform_as_default() {
    let uniform: PlanetFile = toml::from_str(&scene("uniform")).expect("parses");
    assert_eq!(uniform.ground.surface, SurfaceKind::Uniform);
    let climate: PlanetFile = toml::from_str(&scene("climate")).expect("parses");
    assert_eq!(climate.ground.surface, SurfaceKind::Climate);
    let without = scene("uniform").replace("surface = \"uniform\"\n", "");
    let default: PlanetFile = toml::from_str(&without).expect("parses without the key");
    assert_eq!(default.ground.surface, SurfaceKind::Uniform);
    assert!(toml::from_str::<PlanetFile>(&scene("desert")).is_err());
}

/// The full climate render on a small image. Slow (the zonal model spins up for 40 years).
#[test]
#[ignore = "minutes in debug builds; run in release with --ignored"]
fn climate_render_writes_the_class_areas_and_the_zonal_summary() {
    use echo_cli::planet_view::render_planet_view;
    let file: PlanetFile = toml::from_str(&scene("climate")).expect("parses");
    let registry = echo_cli::load_registry(std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../params"
    )))
    .expect("registry");
    let params = echo_cli::default_params(&registry).expect("defaults");
    let dir = std::env::temp_dir().join("echo-t0237-climate-test");
    let report = render_planet_view(&params, &file, None, &dir).expect("renders");
    assert_eq!(report.pixels.len(), 16 * 16);
    let metadata: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("metadata.json")).expect("metadata"),
    )
    .expect("json");
    let areas = &metadata["ground"]["climate"]["class_area_fractions_of_land"];
    let sum: f64 = ["ice", "tundra", "forest", "grassland", "desert"]
        .iter()
        .map(|k| areas[*k].as_f64().expect("number"))
        .sum();
    assert!(
        (sum - 1.0).abs() < 1e-9,
        "land class fractions sum to {sum}"
    );
    let global = metadata["ground"]["climate"]["global_mean_annual_c"]
        .as_f64()
        .expect("global mean");
    println!("global mean annual temperature {global:.2} °C (zonal model, metadata)");
}

/// Perihelion was on 2000-01-03 and will be on 2026-01-03 (within two days of the mean value).
#[test]
fn the_year_starts_at_perihelion() {
    // J2000 is 2000-01-01 12:00; 2026-01-03 17:00 is 9499.2 days later.
    for days in [1.7, 9499.2] {
        let f = year_fraction_from_perihelion(days * 86_400.0);
        let from_perihelion = (f - f.round()) * 365.26;
        assert!(from_perihelion.abs() < 2.5, "{from_perihelion} days");
    }
}
