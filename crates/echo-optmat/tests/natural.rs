//! Tests for the natural-surface reflectance table (`echo_optmat::natural`).
//!
//! Terms: PH-08-007, PH-08-089

use echo_core::units::Length;
use echo_optmat::natural::{SurfaceTable, chromaticity_equal_energy};

fn table() -> SurfaceTable {
    SurfaceTable::load().expect("embedded table must parse")
}

fn nm(value: f64) -> Length {
    Length::new(value * 1.0e-9)
}

/// Reflectance at a table node, panicking if the node is empty.
fn at_node(t: &SurfaceTable, id: &str, node_nm: f64) -> f64 {
    let index = t
        .wavelengths_nm()
        .iter()
        .position(|&w| (w - node_nm).abs() < 1e-9)
        .expect("node exists");
    t.node_values(id).expect("sample exists")[index].expect("node has data")
}

#[test]
fn table_has_the_twelve_selected_samples_on_a_10_nm_grid() {
    let t = table();
    assert_eq!(t.ids().len(), 12);
    let grid = t.wavelengths_nm();
    assert_eq!(grid.len(), 216);
    assert_eq!(grid[0], 350.0);
    assert_eq!(grid[grid.len() - 1], 2500.0);
    for pair in grid.windows(2) {
        assert!((pair[1] - pair[0] - 10.0).abs() < 1e-9);
    }
}

#[test]
fn every_value_is_a_reflectance_between_zero_and_one() {
    let t = table();
    let mut checked = 0;
    for id in t.ids() {
        for v in t.node_values(id).unwrap().iter().flatten() {
            assert!((0.0..=1.0).contains(v), "{id}: {v} is not a reflectance");
            checked += 1;
        }
    }
    assert!(checked > 2000, "too few valid nodes: {checked}");
}

#[test]
fn interpolation_is_linear_between_nodes() {
    // Independent check: the midpoint of two nodes is their average.
    let t = table();
    let a = at_node(&t, "leaf_oak_fresh", 700.0);
    let b = at_node(&t, "leaf_oak_fresh", 710.0);
    let mid = t.reflectance("leaf_oak_fresh", nm(705.0)).unwrap();
    assert!((mid - 0.5 * (a + b)).abs() < 1e-12);
    // And at a node it returns the node value exactly.
    let at = t.reflectance("leaf_oak_fresh", nm(710.0)).unwrap();
    assert!((at - b).abs() < 1e-12);
}

#[test]
fn query_outside_the_table_or_next_to_an_empty_node_is_an_error() {
    let t = table();
    assert!(t.reflectance("leaf_oak_fresh", nm(300.0)).is_err());
    assert!(t.reflectance("leaf_oak_fresh", nm(2600.0)).is_err());
    // The canopy spectrum has no valid data at 380 nm.
    assert!(t.reflectance("canopy_spruce_forest", nm(385.0)).is_err());
    assert!(t.reflectance("no_such_sample", nm(550.0)).is_err());
}

#[test]
fn vegetation_is_much_brighter_in_the_near_infrared_than_in_the_red() {
    let t = table();
    // Leaves: the red-edge jump is large (chlorophyll absorbs in the red).
    for id in ["leaf_oak_fresh", "leaf_maple", "grass_lawn_green"] {
        let red = at_node(&t, id, 680.0);
        let nir = at_node(&t, id, 800.0);
        assert!(nir > 3.0 * red, "{id}: NIR {nir} vs red {red}");
    }
    // Forest canopy: the contrast is smaller because of shadows and branches, but still clear.
    let red = at_node(&t, "canopy_spruce_forest", 680.0);
    let nir = at_node(&t, "canopy_spruce_forest", 800.0);
    assert!(nir > 4.0 * red, "canopy: NIR {nir} vs red {red}");
}

#[test]
fn fresh_snow_is_at_least_0_8_across_the_visible() {
    let t = table();
    let mut min = f64::INFINITY;
    for nm_node in (400..=700).step_by(10) {
        min = min.min(at_node(&t, "snow_melting_mSnw01a", f64::from(nm_node)));
    }
    assert!(min >= 0.8, "snow minimum in 400-700 nm is {min}");
}

#[test]
fn wet_sand_is_darker_than_the_same_dry_sand_at_every_visible_node() {
    // Same sample (DWO-3-DEL2), dry (ar1) and wet (ar2). The ratio is reported in the README.
    let t = table();
    for node in (380..=780).step_by(10) {
        let node = f64::from(node);
        let dry = at_node(&t, "sand_del2_dry", node);
        let wet = at_node(&t, "sand_del2_wet", node);
        assert!(
            wet < dry,
            "at {node} nm wet {wet} is not darker than dry {dry}"
        );
    }
    let ratio_550 = at_node(&t, "sand_del2_wet", 550.0) / at_node(&t, "sand_del2_dry", 550.0);
    assert!(
        (0.45..0.6).contains(&ratio_550),
        "wet/dry at 550 nm is {ratio_550}"
    );
}

#[test]
fn flat_reflectance_has_the_equal_energy_white_point() {
    // A flat spectrum under illuminant E has chromaticity (1/3, 1/3), whatever the CMF tables.
    // The luminance equals the flat value. Expected values are independent of the table code.
    let c = chromaticity_equal_energy(380.0, 780.0, |_| Ok::<f64, std::convert::Infallible>(0.5))
        .unwrap();
    assert!((c.x - 1.0 / 3.0).abs() < 2e-4, "x = {}", c.x);
    assert!((c.y - 1.0 / 3.0).abs() < 2e-4, "y = {}", c.y);
    assert!((c.relative_luminance - 0.5).abs() < 1e-12);
}

#[test]
fn chromaticity_of_a_table_sample_is_within_the_unit_square() {
    let t = table();
    for id in t.ids() {
        if let Ok(c) = t.chromaticity_in_range(id, 400.0, 700.0) {
            assert!(
                (0.0..=1.0).contains(&c.x) && (0.0..=1.0).contains(&c.y),
                "{id}"
            );
            assert!((0.0..=1.0).contains(&c.relative_luminance), "{id}");
        }
    }
}

/// Checks the table against the raw USGS text files, at nodes where the native grid is dense.
/// Needs the extracted `ASCIIdata_splib07a` directory (see `data/optics/surfaces/fetch.sh`):
/// `ECHO_SPLIB07A_DIR=/path/to/ASCIIdata_splib07a cargo test -p echo-optmat --test natural -- --ignored`.
#[test]
#[ignore = "needs the raw USGS splib07a files; set ECHO_SPLIB07A_DIR"]
fn table_matches_the_native_measurements() {
    let dir = std::env::var("ECHO_SPLIB07A_DIR").expect("ECHO_SPLIB07A_DIR");
    let t = table();
    // (table id, chapter, file name, native wavelength file)
    let cases = [
        (
            "sand_del2_wet",
            "ChapterS_SoilsAndMixtures",
            "splib07a_Sand_DWO-3-DEL2ar2_wet_noOil_ASDFRa_AREF.txt",
        ),
        (
            "leaf_oak_fresh",
            "ChapterV_Vegetation",
            "splib07a_Oak_Oak-Leaf-1_fresh_ASDFRa_AREF.txt",
        ),
        (
            "snow_melting_mSnw01a",
            "ChapterL_Liquids",
            "splib07a_Melting_snow_mSnw01a_ASDFRa_AREF.txt",
        ),
    ];
    let grid_path = format!("{dir}/splib07a_Wavelengths_ASD_0.35-2.5_microns_2151_ch.txt");
    let grid: Vec<f64> = std::fs::read_to_string(grid_path)
        .unwrap()
        .lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse::<f64>().unwrap() * 1000.0)
        .collect();
    for (id, chapter, file) in cases {
        let values: Vec<f64> = std::fs::read_to_string(format!("{dir}/{chapter}/{file}"))
            .unwrap()
            .lines()
            .skip(1)
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().parse::<f64>().unwrap())
            .collect();
        assert_eq!(values.len(), grid.len());
        for node in (400..=700).step_by(10) {
            let node = f64::from(node);
            // Native points within 5 nm, the same window the converter uses.
            let native: Vec<f64> = grid
                .iter()
                .zip(&values)
                .filter(|(w, v)| (**w - node).abs() <= 5.0 && **v >= 0.0)
                .map(|(_, v)| *v)
                .collect();
            let mean = native.iter().sum::<f64>() / native.len() as f64;
            let table_value = at_node(&t, id, node);
            assert!(
                (table_value - mean).abs() < 1e-4,
                "{id} at {node} nm: {table_value} vs {mean}"
            );
        }
    }
}

/// Prints the chromaticity and relative luminance of each sample for the report.
/// Run with `cargo test -p echo-optmat --test natural -- --ignored --nocapture print_chromaticity_report`.
#[test]
#[ignore = "report only"]
fn print_chromaticity_report() {
    let t = table();
    for id in t.ids() {
        match t.chromaticity(id) {
            Ok(c) => println!(
                "{id}: x={:.4} y={:.4} Y={:.4}",
                c.x, c.y, c.relative_luminance
            ),
            Err(_) => match t.chromaticity_in_range(id, 400.0, 780.0) {
                Ok(c) => println!(
                    "{id}: 380-780 incomplete; 400-780 x={:.4} y={:.4} Y={:.4}",
                    c.x, c.y, c.relative_luminance
                ),
                Err(e) => println!("{id}: no chromaticity ({e})"),
            },
        }
    }
}
