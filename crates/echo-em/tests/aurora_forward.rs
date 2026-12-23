//! Forward model of the aurora with the US 1976 upper atmosphere (PH-18-028, PH-21-015), compared
//! with measured brightness per energy flux.
//!
//! Measurements: D. P. Steele and D. J. McEwen, J. Geophys. Res. 95, 10321 (1990), read from the
//! abstract and from papers that quote it: 557.7 nm gives 1.73 +- 0.51 kR per erg cm^-2 s^-1 at a
//! characteristic energy of 1.8 keV and 1.23 +- 0.44 kR at 3.1 keV; the ratio 557.7 / 427.8 falls from
//! 5.4 to 3.3 between 1 and 5 keV. The profile starts at 86 km; electrons that go deeper are not
//! followed.

use echo_core::units::{Energy, Length};
use echo_em::aurora::AtmosphereProfile;
use echo_em::aurora::atmosphere::UpperAtmosphere;
use echo_em::aurora::deposition::{
    ENERGY_PER_ION_PAIR_EV, ElectronBeam, KEV_IN_J, MaxwellianBeam, RangeLaw, peak_height,
};
use echo_em::aurora::forward::{AuroraModel, Spectrum};
use echo_em::aurora::lines::{O1D_ENERGY_FRACTION, O1S_ENERGY_FRACTION};

const BOTTOM: f64 = 86.0e3;
const TOP: f64 = 400.0e3;

fn model(kev: f64) -> AuroraModel {
    let m = UpperAtmosphere::standard_1976();
    AuroraModel {
        law: RangeLaw::barrett_hays(),
        profile: AtmosphereProfile::from_fn(&|h: Length| m.sample(h), BOTTOM, 500.0e3, 500.0),
        // 1 erg cm^-2 s^-1 = 1e-3 W m^-2, all of it deposited.
        spectrum: Spectrum::Maxwellian(MaxwellianBeam::from_energy_flux(
            Energy::new(kev * KEV_IN_J),
            1.0e-3,
            0.0,
        )),
        energy_per_pair_ev: ENERGY_PER_ION_PAIR_EV,
        f_o1d: O1D_ENERGY_FRACTION,
        f_o1s: O1S_ENERGY_FRACTION,
    }
}

/// 557.7 nm: the value at 1.8 keV sets the O(1S) efficiency, the value at 3.1 keV is a prediction.
///
/// Terms: PH-18-028
#[test]
fn green_line_follows_the_measured_brightness_per_energy_flux() {
    let green = |kev| model(kev).zenith_brightness_r(BOTTOM, TOP, 628).1 / 1.0e3;
    let (soft, hard) = (green(1.8), green(3.1));
    assert!((soft / 1.73 - 1.0).abs() < 0.03, "1.8 keV: {soft} kR");
    assert!((hard - 1.23).abs() < 0.44, "3.1 keV: {hard} kR");
}

/// 427.8 nm: no adjusted input. Expected 1.73 / 4.9 and 1.23 / 4.2 kR from the measured green line
/// and the ratio interpolated between 5.4 (1 keV) and 3.3 (5 keV); the spread of the measurement is
/// about 35 %.
///
/// Terms: PH-18-028
#[test]
fn blue_band_matches_the_measured_ratio_without_adjustment() {
    for (kev, expected) in [(1.8, 1730.0 / 4.98), (3.1, 1230.0 / 4.30)] {
        let blue = model(kev).zenith_brightness_r(BOTTOM, TOP, 628).2;
        assert!(
            (blue / expected - 1.0).abs() < 0.35,
            "{kev} keV: {blue} vs {expected} R"
        );
    }
}

/// The ratio 557.7 / 427.8 falls with the characteristic energy, because O2 quenches O(1S) lower down.
/// The measured ratio is 5.4 at 1 keV and 3.3 at 5 keV; the model is higher by up to one half.
///
/// Terms: PH-18-028
#[test]
fn green_to_blue_ratio_falls_with_energy() {
    let ratio = |kev| {
        let (_, g, b) = model(kev).zenith_brightness_r(BOTTOM, TOP, 628);
        g / b
    };
    let (soft, hard) = (ratio(1.0), ratio(5.0));
    assert!(soft > ratio(3.1) && ratio(3.1) > hard);
    assert!(
        (soft / 5.4 - 1.0).abs() < 0.55 && (hard / 3.3 - 1.0).abs() < 0.3,
        "{soft}, {hard}"
    );
}

/// Colour order with height: the red line gains on the green line upwards and the blue band gains
/// downwards (quenching of the slow O states by the denser air). Whether red exceeds green at the
/// top depends on the O(1D) efficiency, which has no source yet: with the present value the photon
/// ratio at 300 km is 0.87, so that is not asserted.
///
/// Terms: PH-18-028, PH-21-015
#[test]
fn red_gains_upwards_and_blue_gains_downwards() {
    let m = model(5.0);
    let e = |km: f64| m.emission(Length::new(km * 1.0e3));
    let (low, mid, high) = (e(92.0), e(115.0), e(300.0));
    assert!(
        low.blue_428 / low.green_557 > 2.0 * mid.blue_428 / mid.green_557,
        "{low:?} {mid:?}"
    );
    assert!(mid.green_557 > mid.blue_428 && mid.green_557 > 100.0 * mid.red_630);
    let red_to_green = |x: &echo_em::aurora::forward::Emission| x.red_630 / x.green_557;
    assert!(red_to_green(&high) > 100.0 * red_to_green(&mid), "{high:?}");
}

/// Prints the brightness and peak heights for the report.
///
/// Terms: PH-18-028
#[test]
#[ignore]
fn print_brightness_table() {
    for kev in [1.0, 1.8, 3.1, 5.0, 10.0] {
        let m = model(kev);
        let (r, g, b) = m.zenith_brightness_r(BOTTOM, TOP, 628);
        let profile = m.emission_profile(BOTTOM, TOP, 628);
        let peak = |f: &dyn Fn(usize) -> f64| {
            (0..profile.len())
                .max_by(|&a, &b| f(a).total_cmp(&f(b)))
                .map(|i| profile[i].0 / 1e3)
        };
        println!(
            "E_c {kev} keV: 630 {r:.0} R @ {:?}, 557.7 {g:.0} R @ {:?}, 427.8 {b:.0} R @ {:?}, G/B {:.2}",
            peak(&|i| profile[i].1.red_630),
            peak(&|i| profile[i].1.green_557),
            peak(&|i| profile[i].1.blue_428),
            g / b
        );
    }
    for kev in [1.0, 3.0, 10.0] {
        let beam = ElectronBeam {
            energy: Energy::new(kev * KEV_IN_J),
            flux: 1.0,
            backscatter: 0.0,
        };
        let m = model(1.0);
        println!(
            "mono {kev} keV peak {:.1} km",
            peak_height(&m.law, &beam, &m.profile, BOTTOM, TOP, 628).value() / 1e3
        );
    }
}
