//! Energy deposition of precipitating electrons (PH-21-015, PH-18-028), checked against the table of
//! Barrett and Hays (1976), energy conservation and closed forms.

use echo_core::units::{Energy, Length};
use echo_em::aurora::deposition::{
    ElectronBeam, KEV_IN_J, MaxwellianBeam, RangeLaw, beam_absorbed_fraction,
    deposited_energy_per_electron, ion_pair_rate, peak_height,
};
use echo_em::aurora::{AtmosphereProfile, AtmosphereSample, ColumnMass};
use echo_em::plasma::NumberDensity;

/// Exponential test atmosphere (test values) that is thick enough to stop every electron.
fn profile() -> AtmosphereProfile {
    let sample = |h: Length| {
        let z = h.value() - 100.0e3;
        AtmosphereSample {
            o: NumberDensity::new(1.0e18 * (-z / 40.0e3).exp()),
            n2: NumberDensity::new(1.0e19 * (-z / 8.0e3).exp()),
            o2: NumberDensity::new(2.0e18 * (-z / 8.0e3).exp()),
        }
    };
    AtmosphereProfile::from_fn(&sample, 20.0e3, 400.0e3, 250.0)
}

/// The range against the measured column of Table I (g cm^-2). The fit and the measurements differ
/// by up to 5.4 % (4 keV) in the paper itself.
///
/// Terms: PH-21-015
#[test]
fn range_matches_the_measurements_of_barrett_and_hays() {
    let law = RangeLaw::barrett_hays();
    for (kev, measured) in [
        (0.3, 1.06e-6),
        (0.5, 2.16e-6),
        (1.0, 5.72e-6),
        (2.0, 1.77e-5),
        (3.0, 3.43e-5),
        (4.0, 5.23e-5),
        (5.0, 8.30e-5),
    ] {
        let r = law.range(Energy::new(kev * KEV_IN_J)).value() / 10.0;
        assert!(
            (r / measured - 1.0).abs() < 0.06,
            "{kev} keV: {r} vs {measured} g/cm^2"
        );
    }
}

/// Gruen's independent range (`4.57e-6 E^1.75`, 5 to 54 keV) bounds the extrapolation above 5 keV.
///
/// Terms: PH-21-015
#[test]
fn extrapolated_range_stays_near_the_range_of_gruen() {
    let law = RangeLaw::barrett_hays();
    for kev in [10.0f64, 20.0, 30.0] {
        let r = law.range(Energy::new(kev * KEV_IN_J)).value() / 10.0;
        let gruen = 4.57e-6 * kev.powf(1.75);
        assert!((r / gruen - 1.0).abs() < 0.12, "{kev} keV: {r} vs {gruen}");
    }
}

/// The mean vertical depth of an isotropic downward flux is `<mu> = 2/3` of the mean depth of the
/// beam: `int (1 - F) dz = int 2 mu * mu dmu * int (1 - Lambda) dz`.
///
/// Terms: PH-21-015
#[test]
fn isotropic_mean_depth_is_two_thirds_of_the_beam() {
    let law = RangeLaw::new(1.0, 1.0);
    let n = 5000;
    let mean = |f: &dyn Fn(f64) -> f64| {
        (0..n)
            .map(|i| 1.0 - f((i as f64 + 0.5) / n as f64))
            .sum::<f64>()
            / n as f64
    };
    let beam = mean(&beam_absorbed_fraction);
    let isotropic = mean(&|z| law.absorbed_fraction(Energy::new(1.0), ColumnMass::new(z)));
    assert!(
        (isotropic / beam - 2.0 / 3.0).abs() < 1e-3,
        "{isotropic} vs {beam}"
    );
}

/// The deposited energy is `(1 - eta) E0` for any cell size.
///
/// Terms: PH-21-015
#[test]
fn deposited_energy_equals_incident_minus_backscatter() {
    let law = RangeLaw::barrett_hays();
    let beam = ElectronBeam {
        energy: Energy::new(KEV_IN_J),
        flux: 1.0,
        backscatter: 0.2,
    };
    for n in [100usize, 1000] {
        let d = deposited_energy_per_electron(&law, &beam, &profile(), 20.0e3, 400.0e3, n);
        assert!((d / (0.8 * KEV_IN_J) - 1.0).abs() < 1e-3, "n = {n}: {d}");
    }
}

/// Higher energy penetrates deeper.
///
/// Terms: PH-21-015
#[test]
fn peak_deposition_moves_down_as_energy_increases() {
    let law = RangeLaw::barrett_hays();
    let mut previous = f64::INFINITY;
    for kev in [0.5, 1.0, 3.0, 10.0] {
        let beam = ElectronBeam {
            energy: Energy::new(kev * KEV_IN_J),
            flux: 1.0,
            backscatter: 0.0,
        };
        let h = peak_height(&law, &beam, &profile(), 20.0e3, 400.0e3, 760).value();
        assert!(h < previous, "{kev} keV: peak {h} not below {previous}");
        previous = h;
    }
}

/// The energy given to the atmosphere is the energy flux of the Maxwellian, `2 Phi E_c (1 - eta)`.
/// The input is the energy flux, so an error in the normalization of the spectrum shows here.
///
/// Terms: PH-21-015
#[test]
fn maxwellian_deposition_conserves_the_energy_flux() {
    let law = RangeLaw::barrett_hays();
    let beam = MaxwellianBeam::from_energy_flux(Energy::new(3.0 * KEV_IN_J), 1.0e-3, 0.2);
    let dh = 500.0;
    let total: f64 = (0..760)
        .map(|i| {
            let lo = 20.0e3 + i as f64 * dh;
            beam.cell_power(&law, &profile(), lo, lo + dh, 400) * dh
        })
        .sum();
    assert!((total / 0.8e-3 - 1.0).abs() < 2e-3, "{total}");
    assert!((beam.flux * 2.0 * beam.characteristic.value() / 1.0e-3 - 1.0).abs() < 1e-12);
}

/// 1 erg cm^-2 s^-1 = 6.24e11 eV cm^-2 s^-1 makes 1.78e10 ion pairs cm^-2 s^-1 at 35 eV per pair.
///
/// Terms: PH-21-015
#[test]
fn ion_pair_rate_uses_electron_volts() {
    let per_m2 = ion_pair_rate(1.0e-3, 35.0);
    assert!((per_m2 / 1.783e14 - 1.0).abs() < 1e-3, "{per_m2}");
}
