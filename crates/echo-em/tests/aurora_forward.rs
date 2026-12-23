//! Forward model of the aurora with the US 1976 upper atmosphere (PH-18-028, PH-21-015).
//!
//! The range law, excitation fractions and branching are the values recorded in the source files
//! (lead's memory where stated; see `src/aurora/lines.rs` and `src/aurora/deposition.rs`).
//! The profile is built from 86 km, the base of the diffusive-equilibrium model, so electrons
//! that penetrate below 86 km are not counted (stated limitation).

use echo_core::units::{Energy, Length};
use echo_em::aurora::AtmosphereProfile;
use echo_em::aurora::atmosphere::UpperAtmosphere;
use echo_em::aurora::deposition::{ElectronBeam, RangeLaw};
use echo_em::aurora::forward::{AuroraModel, Spectrum};

const KEV: f64 = 1.602_176_634e-16;

fn profile() -> AtmosphereProfile {
    let m = UpperAtmosphere::standard_1976();
    AtmosphereProfile::from_fn(&|h: Length| m.sample(h), 86.0e3, 500.0e3, 250.0)
}

fn mono_model(kev: f64, flux: f64, eta: f64) -> AuroraModel {
    AuroraModel {
        law: RangeLaw::from_g_cm2_kev(4.3e-7, 5.36e-6, 1.67),
        profile: profile(),
        spectrum: Spectrum::Mono(ElectronBeam {
            energy: Energy::new(kev * KEV),
            flux,
            backscatter: eta,
        }),
        energy_per_pair_ev: 35.0,
        f_o1d: 0.01,
        f_o1s: 0.02,
        f_n2p_b: 0.5,
    }
}

/// The energy deposited by a 1 keV beam over the profile (86 to 500 km) is `(1 - eta) E0` per electron.
/// The cell-integrated loss telescopes, so the sum is exact for the profile grid (the electrons stop
/// above 86 km for 1 keV, so no energy is lost below the base).
///
/// Terms: PH-21-015
#[test]
fn deposited_energy_closes_for_a_monoenergetic_kev_beam() {
    let eta = 0.2;
    let model = mono_model(1.0, 1.0, eta);
    let dh = model.profile.spacing();
    let beam = match model.spectrum {
        Spectrum::Mono(b) => b,
        Spectrum::Maxwellian(_) => unreachable!(),
    };
    let n = ((500.0e3 - 86.0e3) / dh).round() as usize;
    let total: f64 = (0..n)
        .map(|i| {
            let lo = 86.0e3 + i as f64 * dh;
            beam.cell_power(&model.law, &model.profile, lo, lo + dh) * dh
        })
        .sum();
    let expect = (1.0 - eta) * KEV;
    assert!(
        (total - expect).abs() / expect < 1e-6,
        "deposited {total} vs {expect}"
    );
}

/// The N2+ 427.8 nm share falls with height: the N2 fraction of the ionization (and so the blue
/// emission per unit deposition) drops as O takes over.
///
/// Terms: PH-18-028
#[test]
fn blue_emission_per_deposition_falls_with_height() {
    let model = mono_model(1.0, 1.0, 0.0);
    let mut prev = f64::INFINITY;
    for km in [100.0f64, 150.0, 200.0, 250.0] {
        let h = Length::new(km * 1e3);
        let q = model.deposition(h);
        if q <= 0.0 {
            continue;
        }
        let r = model.emission(h).blue_428 / q;
        assert!(r < prev, "blue/deposition rises at {km} km");
        prev = r;
    }
}

/// The red-to-green emission ratio increases with height: O(1S) is quenched at low altitude, the
/// red O(1D) line is not.
///
/// Terms: PH-18-028
#[test]
fn red_to_green_ratio_rises_with_height() {
    let model = mono_model(1.0, 1.0, 0.0);
    let mut prev = 0.0;
    for km in [150.0f64, 200.0, 250.0, 300.0] {
        let e = model.emission(Length::new(km * 1e3));
        let r = e.red_630 / e.green_557;
        assert!(r > prev, "red/green falls at {km} km");
        prev = r;
    }
}

/// The brightness is proportional to the excitation fractions (the sensitivity scan of the report).
///
/// Terms: PH-18-028
#[test]
fn brightness_is_linear_in_the_excitation_fractions() {
    let mut a = mono_model(1.0, 1.0, 0.0);
    let (r0, g0, _) = a.zenith_brightness_r(86.0e3, 500.0e3, 400);
    a.f_o1d *= 2.0;
    a.f_o1s *= 2.0;
    let (r1, g1, _) = a.zenith_brightness_r(86.0e3, 500.0e3, 400);
    assert!((r1 / r0 - 2.0).abs() < 1e-10, "red ratio {}", r1 / r0);
    assert!((g1 / g0 - 2.0).abs() < 1e-10, "green ratio {}", g1 / g0);
}
