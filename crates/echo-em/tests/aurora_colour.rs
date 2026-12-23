//! Colours of the three aurora lines, with the CIE 1931 colour-matching table of `echo_core`
//! (PH-21-015, PH-18-028).

use echo_em::aurora::colour::{chromaticity, tristimulus};

/// The colour-matching table at reference wavelengths: the official CIE values (table in echo_core):
/// y-bar(555) = 1.0, x-bar(450) = 0.3362, y-bar(450) = 0.0380, z-bar(450) = 1.7721.
///
/// Terms: PH-21-015
#[test]
fn colour_matching_table_has_the_cie_values() {
    use echo_em::aurora::colour::cmf;
    assert!(
        (cmf(555.0)[1] - 1.0).abs() < 1e-3,
        "y(555) = {}",
        cmf(555.0)[1]
    );
    assert!(
        (cmf(450.0)[0] - 0.3362).abs() < 1e-3,
        "x(450) = {}",
        cmf(450.0)[0]
    );
    assert!(
        (cmf(450.0)[1] - 0.0380).abs() < 1e-3,
        "y(450) = {}",
        cmf(450.0)[1]
    );
    assert!(
        (cmf(450.0)[2] - 1.7721).abs() < 1e-3,
        "z(450) = {}",
        cmf(450.0)[2]
    );
}

/// The three aurora lines have their own hue: 427.8 nm blue-violet, 557.7 nm green, 630.0 nm red.
///
/// Terms: PH-21-015
#[test]
fn pure_line_hues_are_blue_violet_green_and_red() {
    let (x_bv, y_bv) = chromaticity(tristimulus(&[(427.8, 1.0)]));
    let (x_g, y_g) = chromaticity(tristimulus(&[(557.7, 1.0)]));
    let (x_r, _) = chromaticity(tristimulus(&[(630.0, 1.0)]));
    assert!(y_bv < 0.1 && x_bv < 0.25, "blue-violet ({x_bv}, {y_bv})");
    assert!(y_g > 0.6 && x_g < 0.4, "green ({x_g}, {y_g})");
    assert!(x_r > 0.6, "red x {x_r}");
}
