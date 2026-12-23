//! Tests for lightning-channel thermal emission and flash sequences.
//!
//! Terms: PH-09-026

use echo_atmos::thunderstorm::ThunderstormError;
use echo_atmos::thunderstorm::emission::{
    ChannelSegment, EmissionRegime, RadiationConstants, channel_power_per_length,
    channel_spectral_radiance, flash_sequence, planck_spectral_radiance, stefan_boltzmann_exitance,
    visible_fraction, wien_wavelength,
};
use echo_core::units::{ElectricCurrent, Length, Temperature, Time};

fn constants() -> RadiationConstants {
    RadiationConstants::si_2019()
}

/// Independent composite Simpson integration of the visible blackbody fraction.
fn independent_visible_fraction(t: f64, lo: f64, hi: f64, n: usize) -> f64 {
    let h = 6.626_070_15e-34_f64;
    let c = 299_792_458.0_f64;
    let kb = 1.380_649e-23_f64;
    let sigma = 2.0 * std::f64::consts::PI.powi(5) * kb.powi(4) / (15.0 * h.powi(3) * c * c);
    let f = |lam: f64| {
        let x = h * c / (lam * kb * t);
        let b = if x > 700.0 {
            0.0
        } else {
            (2.0 * h * c * c / lam.powi(5)) / x.exp_m1()
        };
        std::f64::consts::PI * b
    };
    let step = (hi - lo) / n as f64;
    let mut sum = f(lo) + f(hi);
    for i in 1..n {
        let x = lo + i as f64 * step;
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * f(x);
    }
    let integral = sum * step / 3.0;
    integral / (sigma * t.powi(4))
}

#[test]
fn wien_peak_matches_closed_form() {
    let c = constants();
    let lam = wien_wavelength(Temperature::new(30_000.0), &c).unwrap();
    // 2.897771955e-3 m K / 30000 K = 96.5924 nm.
    assert!((lam.value() - 96.592_398_506e-9).abs() / 96.592_4e-9 < 1e-6);
    // Peak is in the ultraviolet, outside the visible band.
    assert!(lam.value() < 380e-9);
}

#[test]
fn stefan_boltzmann_scales_as_t_fourth() {
    let c = constants();
    let m1 = stefan_boltzmann_exitance(Temperature::new(6000.0), &c)
        .unwrap()
        .value();
    let m2 = stefan_boltzmann_exitance(Temperature::new(12_000.0), &c)
        .unwrap()
        .value();
    assert!((m2 / m1 - 16.0).abs() / 16.0 < 1e-12);
    // SI value at 6000 K: sigma * 6000^4 ~ 7.348e7 W/m^2.
    let sigma = 5.670_374_419e-8;
    let expected = sigma * 6000.0_f64.powi(4);
    assert!((m1 - expected).abs() / expected < 2e-9);
}

#[test]
fn visible_fraction_matches_independent_integration_and_card_values() {
    let c = constants();
    let lo = Length::new(380e-9);
    let hi = Length::new(780e-9);
    for (t, card) in [(6000.0, 0.476), (30_000.0, 0.054)] {
        let got = visible_fraction(Temperature::new(t), lo, hi, &c).unwrap();
        let indep = independent_visible_fraction(t, 380e-9, 780e-9, 40_000);
        let rel = (got - indep).abs() / indep;
        assert!(
            rel < 1e-5,
            "T = {t} K: adaptive = {got}, Simpson = {indep}, rel = {rel:e}"
        );
        // The card quotes approximate values; the exact 380-780 nm integral is
        // 0.47472 at 6000 K and 0.05301 at 30000 K (0.27% and 1.8% below the
        // rounded card values). Check the rounded card numbers loosely and
        // report the exact comparison.
        assert!(
            (got - card).abs() < 2e-3,
            "T = {t} K: got {got}, card quote {card}"
        );
    }
    println!(
        "visible fractions: 6000 K = {:.6} (card 0.476), 30000 K = {:.6} (card 0.054)",
        visible_fraction(Temperature::new(6000.0), lo, hi, &c).unwrap(),
        visible_fraction(Temperature::new(30_000.0), lo, hi, &c).unwrap()
    );
    let f6000 = visible_fraction(Temperature::new(6000.0), lo, hi, &c).unwrap();
    let f30000 = visible_fraction(Temperature::new(30_000.0), lo, hi, &c).unwrap();
    assert!(f6000 > f30000);
    // Visible spectrum is not white: the 450/650 nm radiance ratio increases
    // strongly with temperature and is not 1 at either temperature.
    let ratio = |t: f64| {
        let b450 = planck_spectral_radiance(Length::new(450e-9), Temperature::new(t), &c)
            .unwrap()
            .value();
        let b650 = planck_spectral_radiance(Length::new(650e-9), Temperature::new(t), &c)
            .unwrap()
            .value();
        b450 / b650
    };
    let r6000 = ratio(6000.0);
    let r30000 = ratio(30_000.0);
    assert!((r6000 - 1.0).abs() > 0.1, "6000 K ratio = {r6000}");
    assert!(r30000 > 2.0 * r6000);
}

#[test]
fn optically_thick_and_thin_channels_differ_as_specified() {
    let c = constants();
    let thick = ChannelSegment::new(
        Temperature::new(30_000.0),
        Length::new(0.02),
        Length::new(1000.0),
        EmissionRegime::OpticallyThickBlackbody,
    )
    .unwrap();
    let tau = 0.05;
    let thin = ChannelSegment::new(
        Temperature::new(30_000.0),
        Length::new(0.02),
        Length::new(1000.0),
        EmissionRegime::OpticallyThin { optical_depth: tau },
    )
    .unwrap();
    let lam = Length::new(500e-9);
    let b_thick = channel_spectral_radiance(lam, &thick, &c).unwrap().value();
    let b_thin = channel_spectral_radiance(lam, &thin, &c).unwrap().value();
    assert!((b_thin / b_thick - tau).abs() < 1e-12);
    let p_thick = channel_power_per_length(&thick, &c).unwrap().value();
    let p_thin = channel_power_per_length(&thin, &c).unwrap().value();
    assert!((p_thin / p_thick - tau).abs() < 1e-12);
    // Same spectral shape as a blackbody times tau.
    let planck = planck_spectral_radiance(lam, Temperature::new(30_000.0), &c)
        .unwrap()
        .value();
    assert!((b_thick - planck).abs() / planck < 1e-12);
    // Optically thin outside tau <= 0.1 must fail rather than silently clamp.
    assert!(matches!(
        ChannelSegment::new(
            Temperature::new(30_000.0),
            Length::new(0.02),
            Length::new(1000.0),
            EmissionRegime::OpticallyThin { optical_depth: 0.2 },
        ),
        Err(ThunderstormError::OutOfRange { .. })
    ));
}

#[test]
fn flash_sequence_is_validated_and_ordered() {
    let times = [Time::new(0.0), Time::new(40e-3), Time::new(90e-3)];
    let durations = [Time::new(10e-3), Time::new(20e-3), Time::new(5e-3)];
    let currents = [
        ElectricCurrent::new(30_000.0),
        ElectricCurrent::new(18_000.0),
        ElectricCurrent::new(8_000.0),
    ];
    let flashes = flash_sequence(&times, &durations, &currents).unwrap();
    assert_eq!(flashes.len(), 3);
    assert_eq!(flashes[2].time.value(), 90e-3);
    assert_eq!(flashes[1].peak_current.value(), 18_000.0);
    assert!(matches!(
        flash_sequence(&times, &durations[..2], &currents),
        Err(ThunderstormError::Degenerate(_))
    ));
    let bad_times = [Time::new(0.0), Time::new(-1.0), Time::new(2.0)];
    assert!(matches!(
        flash_sequence(&bad_times, &durations, &currents),
        Err(ThunderstormError::InvalidInput(_))
    ));
    let unsorted = [Time::new(1.0), Time::new(0.5), Time::new(2.0)];
    assert!(matches!(
        flash_sequence(&unsorted, &durations, &currents),
        Err(ThunderstormError::InvalidInput(_))
    ));
}

#[test]
fn emission_rejects_invalid_wavelengths_and_temperatures() {
    let c = constants();
    assert!(matches!(
        planck_spectral_radiance(Length::new(0.0), Temperature::new(6000.0), &c),
        Err(ThunderstormError::InvalidInput(_))
    ));
    assert!(matches!(
        planck_spectral_radiance(Length::new(500e-9), Temperature::new(0.0), &c),
        Err(ThunderstormError::InvalidInput(_))
    ));
    assert!(matches!(
        wien_wavelength(Temperature::new(-1.0), &c),
        Err(ThunderstormError::InvalidInput(_))
    ));
    assert!(matches!(
        visible_fraction(
            Temperature::new(6000.0),
            Length::new(800e-9),
            Length::new(400e-9),
            &c
        ),
        Err(ThunderstormError::InvalidInput(_))
    ));
}
