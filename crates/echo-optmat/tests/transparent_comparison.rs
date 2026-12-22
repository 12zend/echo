//! Independent comparison of the tabulated water absorption with Pope & Fry (1997).
//!
//! Pope & Fry values are used only as an external reference and are not imported as
//! data (no licence statement was found on the source page).
//!
//! Terms: PH-08-010

use echo_core::units::{Density, Length, Temperature};
use echo_optmat::transparent::WaterOptics;

fn um(x: f64) -> Length<f64> {
    Length::new(x * 1.0e-6)
}

/// Pope & Fry (1997) absorption coefficients in 1/cm at selected wavelengths (nm),
/// from the OMLC data page `omlc.org/spectra/water/data/pope97.txt`.
const POPE_FRY_1_PER_CM: [(f64, f64); 7] = [
    (420.0, 0.0000454),
    (450.0, 0.0000922),
    (500.0, 0.000204),
    (550.0, 0.000565),
    (600.0, 0.002224),
    (650.0, 0.0034),
    (700.0, 0.00624),
];

#[test]
fn water_alpha_against_pope_fry_1997() {
    // Segelstein's k is at 298 K; the Pope & Fry temperature was not read from the source. Red and green agree
    // within 10 %. The blue differs by a larger factor; that is reported, not fitted.
    let water = WaterOptics::load().expect("load water");
    for (nm, a_pf_per_cm) in POPE_FRY_1_PER_CM {
        let o = water
            .optical_constants_at(um(nm * 1e-3), Temperature::new(298.0), Density::new(997.0))
            .unwrap();
        let a_seg = o.absorption.value();
        let a_pf = a_pf_per_cm * 100.0;
        let ratio = a_seg / a_pf;
        eprintln!(
            "{nm} nm: alpha Segelstein {a_seg:.5} 1/m, Pope-Fry {a_pf:.5} 1/m, ratio {ratio:.3}"
        );
        if (550.0..=700.0).contains(&nm) {
            assert!((ratio - 1.0).abs() < 0.10, "{nm} nm: ratio {ratio}");
        }
    }
}
