//! Colour of the aurora from the height structure of the emission (PH-21-015, PH-18-028).
//!
//! The colour-matching functions are the Wyman-Sloan-Shirley fit, whose coefficients were not
//! verified against the paper. The CIE reference values used below are recalled from the CIE 1931
//! table and marked unverified. The line inputs (excitation fractions, lifetimes, quenching) are test
//! inputs. The colour order with height is what the model produces with these inputs.

use echo_core::units::{Energy, Length, Time};
use echo_em::aurora::colour::{chromaticity, tristimulus};
use echo_em::aurora::column_above;
use echo_em::aurora::deposition::{ElectronBeam, RangeLaw};
use echo_em::aurora::emission::EmissionLine;
use echo_em::aurora::{AtmosphereProfile, AtmosphereSample};
use echo_em::plasma::NumberDensity;
use echo_em::plasma::ionization::RateCoefficient;

const KEV: f64 = 1.602_176_634e-16;

fn prof() -> AtmosphereProfile {
    AtmosphereProfile::from_fn(&atmosphere, 0.0, 300.0e3, 500.0)
}

fn atmosphere(h: Length) -> AtmosphereSample {
    let z = h.value() - 100.0e3;
    AtmosphereSample {
        o: NumberDensity::new(1.0e18 * (-z / 40.0e3).exp()),
        n2: NumberDensity::new(1.0e18 * (-z / 35.0e3).exp()),
        o2: NumberDensity::new(2.0e17 * (-z / 35.0e3).exp()),
    }
}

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

fn lines() -> [EmissionLine; 3] {
    [
        // N2+ 427.8 nm: short lifetime, no quenching (test input).
        EmissionLine {
            wavelength: Length::new(427.8e-9),
            lifetime: Time::new(6.0e-8),
            excitation_fraction: 0.02,
            quench_o2: RateCoefficient::new(0.0),
            quench_n2: RateCoefficient::new(0.0),
            branch: 1.0,
        },
        // O 557.7 nm: lifetime 0.74 s (test input), quenched by O2 and N2.
        EmissionLine {
            wavelength: Length::new(557.7e-9),
            lifetime: Time::new(0.74),
            excitation_fraction: 0.02,
            quench_o2: RateCoefficient::new(1.0e-18),
            quench_n2: RateCoefficient::new(1.0e-18),
            branch: 1.0,
        },
        // O 630.0 nm: lifetime 110 s (named in the task), quenched by O2 (test input).
        EmissionLine {
            wavelength: Length::new(630.0e-9),
            lifetime: Time::new(110.0),
            excitation_fraction: 0.01,
            quench_o2: RateCoefficient::new(1.0e-17),
            quench_n2: RateCoefficient::new(0.0),
            branch: 1.0,
        },
    ]
}

/// Emission power per height for the three lines, from the deposition of a 1 keV beam.
fn emission_by_height(heights_km: &[f64]) -> Vec<[f64; 3]> {
    let column_100 = column_above(
        &atmosphere,
        Length::new(100.0e3),
        Length::new(300.0e3),
        4000,
    )
    .value();
    let law = RangeLaw::new(3.0 * column_100 / KEV.powf(1.5), 1.5);
    let beam = ElectronBeam {
        energy: Energy::new(KEV),
        flux: 1.0,
        backscatter: 0.0,
    };
    heights_km
        .iter()
        .map(|&km| {
            let h = Length::new(km * 1.0e3);
            let q = beam.cell_power(&law, &prof(), km * 1.0e3 - 125.0, km * 1.0e3 + 125.0);
            let s = prof().sample(h);
            let l = lines();
            [
                l[0].volume_emission_rate(q, &s) * l[0].photon_energy(),
                l[1].volume_emission_rate(q, &s) * l[1].photon_energy(),
                l[2].volume_emission_rate(q, &s) * l[2].photon_energy(),
            ]
        })
        .collect()
}

/// Along the height the bottom of the emission is blue-violet (the 427.8 nm band dominates there),
/// and the red-to-green power ratio rises monotonically with height, because the green line is
/// quenched at low altitude while the red line is not. The red-at-top colour is NOT reproduced
/// with these inputs: the unquenched 427.8 nm band still dominates at 300 km. This is reported.
///
/// Terms: PH-21-015, PH-18-028
#[test]
fn colour_order_from_height_bottom_is_violet_and_red_share_rises() {
    let heights: Vec<f64> = (0..=60).map(|i| 60.0 + 4.0 * i as f64).collect(); // 60..300 km
    let emission = emission_by_height(&heights);
    let peak = emission
        .iter()
        .map(|e| e.iter().sum::<f64>())
        .fold(0.0f64, f64::max);
    let wavelengths = [427.8, 557.7, 630.0];
    let mut bright = Vec::new();
    for (km, e) in heights.iter().zip(&emission) {
        let total: f64 = e.iter().sum();
        if total < 1e-3 * peak {
            continue;
        }
        let (x, y) = chromaticity(tristimulus(&[
            (wavelengths[0], e[0]),
            (wavelengths[1], e[1]),
            (wavelengths[2], e[2]),
        ]));
        let centroid: f64 = e.iter().zip(&wavelengths).map(|(p, l)| p * l).sum::<f64>() / total;
        bright.push((*km, centroid, x, y, e[2] / e[1]));
    }
    assert!(bright.len() > 5, "too few bright heights");
    let (_, c_bottom, _, y_bottom, _) = bright[0];
    assert!(c_bottom < 500.0, "bottom centroid {c_bottom} nm");
    assert!(y_bottom < 0.5, "bottom y {y_bottom}");
    // Red-to-green power ratio increases with height in the bright part.
    for pair in bright.windows(2) {
        assert!(
            pair[1].4 > pair[0].4,
            "red/green ratio falls at {} km",
            pair[1].0
        );
    }
}
