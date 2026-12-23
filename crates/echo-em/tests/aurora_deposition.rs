//! Energy deposition of precipitating electrons (PH-21-015, PH-18-028).
//!
//! Range coefficients, backscatter fraction and the atmosphere are test inputs. They are not
//! data; the tests check the energy bookkeeping and the height structure, not a measured
//! deposition profile.

use echo_core::units::{Energy, Length};
use echo_em::aurora::column_above;
use echo_em::aurora::deposition::{
    ElectronBeam, MaxwellianBeam, RangeLaw, deposited_energy_per_electron, deposition_profile,
    peak_height,
};
use echo_em::aurora::{AtmosphereProfile, AtmosphereSample};
use echo_em::plasma::NumberDensity;

const KEV: f64 = 1.602_176_634e-16;

/// Exponential test atmosphere: O, N2, O2 with different scale heights (test values).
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

/// Range law with `R(1 keV)` equal to three times the column above 100 km (a test choice that
/// makes the electrons stop well below 100 km).
fn law_for() -> RangeLaw {
    let column_100 = column_above(
        &atmosphere,
        Length::new(100.0e3),
        Length::new(300.0e3),
        4000,
    )
    .value();
    let p = 1.5;
    let c = 3.0 * column_100 / KEV.powf(p);
    RangeLaw::new(c, p)
}

/// Energy closure: the deposited energy per electron equals `(1 - eta) E0` (eta = backscatter).
/// The height quadrature converges slowly, as `h^{2/3}`, because the loss rate has an integrable
/// singularity at the end of the range (`dE/dX ~ (R0 - X)^{-1/3}` for `p = 3/2`). At 2400 cells the
/// error is below 1 %; the exact closure is checked in the column variable.
///
/// Terms: PH-21-015
#[test]
fn deposited_energy_equals_incident_minus_backscatter() {
    let law = law_for();
    let eta = 0.2;
    let e0 = KEV;
    let beam = ElectronBeam {
        energy: Energy::new(e0),
        flux: 1.0,
        backscatter: eta,
    };
    let dep = deposited_energy_per_electron(
        &law,
        &beam,
        &prof(),
        Length::new(0.0),
        Length::new(300.0e3),
        2400,
    );
    let expect = (1.0 - eta) * e0;
    assert!(
        (dep - expect).abs() / expect < 1e-2,
        "deposited {dep} vs {expect}"
    );
}

/// Analytic loss per column integrates to `E0`: `int_0^{R0} dE/dX dX = E0` (no backscatter).
///
/// Terms: PH-21-015
#[test]
fn energy_loss_per_column_integrates_to_the_initial_energy() {
    let law = RangeLaw::new(1.0e-4 / KEV.powf(1.6), 1.6);
    let e0 = 2.0 * KEV;
    let r0 = law.penetration_column(Energy::new(e0)).value();
    let n = 200_000usize;
    let dx = r0 / n as f64;
    let sum: f64 = (0..n)
        .map(|i| {
            law.loss_per_column(
                Energy::new(e0),
                echo_em::aurora::ColumnMass::new((i as f64 + 0.5) * dx),
            ) * dx
        })
        .sum();
    // The integrable singularity at the range end is handled by the midpoint rule to ~1e-4 here.
    assert!((sum - e0).abs() / e0 < 2e-4, "integral {sum} vs E0 {e0}");
}

/// Higher initial energy deposits deeper, so the peak of the deposition moves to lower altitude.
///
/// Terms: PH-21-015
#[test]
fn peak_deposition_moves_down_as_energy_increases() {
    let law = law_for();
    let mut prev = f64::INFINITY;
    for kev in [0.5f64, 1.0, 1.5] {
        // Keep the same law but raise the energy; the range grows as E^p.
        let beam = ElectronBeam {
            energy: Energy::new(kev * KEV),
            flux: 1.0,
            backscatter: 0.0,
        };
        let h = peak_height(
            &law,
            &beam,
            &prof(),
            Length::new(0.0),
            Length::new(300.0e3),
            3000,
        )
        .value();
        assert!(h < prev, "{kev} keV: peak {h} not below {prev}");
        prev = h;
    }
}

/// Height grid convergence: the error of the height quadrature falls as `h^{2/3}` (order measured
/// 0.6 over `n = 300..2400`), set by the integrable singularity at the range end.
///
/// Terms: PH-21-015
#[test]
fn deposition_quadrature_converges_with_the_range_end_singularity() {
    let law = law_for();
    let beam = ElectronBeam {
        energy: Energy::new(KEV),
        flux: 1.0,
        backscatter: 0.0,
    };
    let mut errs = Vec::new();
    for n in [300usize, 600, 1200, 2400] {
        let d = deposited_energy_per_electron(
            &law,
            &beam,
            &prof(),
            Length::new(0.0),
            Length::new(300.0e3),
            n,
        );
        errs.push((d - KEV).abs() / KEV);
    }
    let order = (errs[0] / errs[3]).ln() / 8.0f64.ln();
    assert!(
        (0.5..0.8).contains(&order),
        "observed order {order} for {errs:?}"
    );
}

/// The profile has a single maximum and vanishes below the range.
///
/// Terms: PH-21-015
#[test]
fn deposition_profile_has_one_peak_and_stops_at_the_range() {
    let law = law_for();
    let beam = ElectronBeam {
        energy: Energy::new(KEV),
        flux: 1.0,
        backscatter: 0.0,
    };
    let prof = deposition_profile(
        &law,
        &beam,
        &prof(),
        Length::new(40.0e3),
        Length::new(300.0e3),
        500,
    );
    let qs: Vec<f64> = prof.iter().map(|p| p.1).collect();
    let imax = qs
        .iter()
        .enumerate()
        .fold(0, |best, (i, &q)| if q > qs[best] { i } else { best });
    for i in 1..imax {
        assert!(
            qs[i] >= qs[i - 1] * 0.999_999,
            "not rising before the peak at index {i}"
        );
    }
    for i in imax + 1..qs.len() - 1 {
        assert!(
            qs[i] <= qs[i - 1] * 1.000_001,
            "not falling after the peak at index {i}"
        );
    }
    // Below the range (the bottom of the grid, where X exceeds R0) the deposition is zero.
    assert_eq!(qs[0], 0.0);
}

/// Offset range form `R = a + b E^p` in g cm^-2 with E in keV (task form; coefficients recalled by the
/// lead, unverified). The conversion to kg m^-2 multiplies by 10.
///
/// Terms: PH-21-015
#[test]
fn offset_range_in_g_per_cm2_converts_to_si() {
    let law = RangeLaw::from_g_cm2_kev(4.3e-7, 5.36e-6, 1.67);
    let r1 = law.range(Energy::new(KEV)).value();
    let expect = 10.0 * (4.3e-7 + 5.36e-6);
    assert!(
        (r1 - expect).abs() / expect < 1e-12,
        "R(1 keV) = {r1} vs {expect}"
    );
    let r10 = law.range(Energy::new(10.0 * KEV)).value();
    let expect10 = 10.0 * (4.3e-7 + 5.36e-6 * 10f64.powf(1.67));
    assert!((r10 - expect10).abs() / expect10 < 1e-12);
}

/// With an offset, the loss per column still integrates to `E0` over `[0, R0 - a]`.
/// The integral is taken in the remaining range `r = R0 - a - X` with a midpoint rule.
///
/// Terms: PH-21-015
#[test]
fn energy_loss_with_offset_integrates_to_the_initial_energy() {
    let law = RangeLaw::from_g_cm2_kev(4.3e-7, 5.36e-6, 1.67);
    let e0 = 3.0 * KEV;
    let x_max = law.penetration_column(Energy::new(e0)).value();
    // Midpoint in s = r / x_max with r = x_max s (dX = x_max ds): the (1/p - 1) singularity at s = 0
    // is integrable, so the midpoint rule converges slowly; the tolerance reflects that.
    let n = 200_000usize;
    let ds = 1.0 / n as f64;
    let sum: f64 = (0..n)
        .map(|i| {
            let s = (i as f64 + 0.5) * ds;
            let x = x_max * (1.0 - s);
            law.loss_per_column(Energy::new(e0), echo_em::aurora::ColumnMass::new(x)) * x_max * ds
        })
        .sum();
    assert!((sum - e0).abs() / e0 < 1e-3, "integral {sum} vs E0 {e0}");
}

/// Maxwellian spectrum: the number flux integrates to `Phi` and the mean energy to `E_c`.
/// Checked on the same logarithmic energy grid as the deposition integral.
///
/// Terms: PH-21-015
#[test]
fn maxwellian_spectrum_has_the_stated_flux_and_mean_energy() {
    let ec = 3.0 * KEV;
    let n = 4000usize;
    let (lo, hi) = ((1.0e-4 * ec).ln(), (60.0 * ec).ln());
    let dy = (hi - lo) / n as f64;
    let (mut phi, mut mean_num) = (0.0, 0.0);
    for i in 0..n {
        let e = (lo + (i as f64 + 0.5) * dy).exp();
        let f = (1.0 / ec) * (-e / ec).exp(); // Phi = 1
        phi += f * e * dy;
        mean_num += e * f * e * dy;
    }
    assert!((phi - 1.0).abs() < 1e-4, "flux integral {phi}");
    let mean = mean_num / phi;
    assert!(
        (mean - ec).abs() / ec < 1e-4,
        "mean energy {mean} vs E_c {ec}"
    );
}

/// Maxwellian beam: the energy deposited in the atmosphere is `(1 - eta) Phi E_c`, the energy flux
/// times `(1 - eta)`. Height quadrature with the slow end-of-range convergence (about 1 % here).
///
/// Terms: PH-21-015
#[test]
fn maxwellian_deposition_conserves_the_energy_flux() {
    let law = law_for();
    let ec = 3.0 * KEV;
    let flux_e = 1.0e-3; // W m^-2 (test value, 0.1 erg cm^-2 s^-1)
    let eta = 0.2;
    let beam = MaxwellianBeam::from_energy_flux(Energy::new(ec), flux_e, eta);
    let profile = AtmosphereProfile::from_fn(&atmosphere, -150.0e3, 300.0e3, 500.0);
    let (bottom, top, n) = (-150.0e3f64, 300.0e3f64, 4500usize);
    let dh = (top - bottom) / n as f64;
    let total: f64 = (0..n)
        .map(|i| {
            let h = bottom + (i as f64 + 0.5) * dh;
            beam.deposition_power(&law, &profile, Length::new(h), Length::new(top), 400) * dh
        })
        .sum();
    let expect = (1.0 - eta) * flux_e;
    assert!(
        (total - expect).abs() / expect < 2e-2,
        "deposited {total} vs {expect}"
    );
}
