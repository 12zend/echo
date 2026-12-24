//! Tests for plane-wave layers and the mass law (`waves::transfer`).
//!
//! Reference values are closed forms that do not use the transfer matrix:
//! the single-interface formulas, the quarter- and half-wave matching
//! conditions, the Airy multiple-reflection sum, the energy balance, and the
//! limp-panel transmission derived from `Z_s = jωm`.
//!
//! Terms: PH-17-006, PH-17-007, PH-17-008, PH-17-011, PH-17-016

use core::f64::consts::PI;

use echo_acoustics::waves::Medium;
use echo_acoustics::waves::transfer::{
    Complex, Layer, limp_panel_transmission_loss_db, mass_law_asymptote_db, normal_incidence,
    oblique_interface_reflection,
};
use echo_core::units::{Density, Dimensionless, Frequency, Length, Velocity};

fn air() -> Medium {
    Medium::new(Density::new(1.204), Velocity::new(343.0))
}

fn water() -> Medium {
    Medium::new(Density::new(998.0), Velocity::new(1482.0))
}

/// Medium with a given impedance Z = ρc and sound speed `c`.
fn medium_with_impedance(z: f64, c: f64) -> Medium {
    Medium::new(Density::new(z / c), Velocity::new(c))
}

#[test]
fn single_interface_matches_the_closed_form() {
    let (a, w) = (air(), water());
    let f = Frequency::new(1000.0);
    let resp = normal_incidence(a, &[], w, f);
    let (z1, z2) = (a.impedance().value(), w.impedance().value());
    let r_exact = (z2 - z1) / (z2 + z1);
    let t_exact = 2.0 * z2 / (z2 + z1);
    assert!((resp.reflection.re - r_exact).abs() < 1e-12);
    assert!(resp.reflection.im.abs() < 1e-12);
    assert!((resp.transmission.re - t_exact).abs() < 1e-12);
}

#[test]
fn half_wave_layer_is_transparent() {
    // A layer of thickness λ/2 leaves the interface unchanged at normal incidence.
    let (a, w) = (air(), water());
    let f = Frequency::new(500.0);
    let lambda = w.c.value() / f.value();
    let layer = Layer {
        medium: w,
        thickness: Length::new(0.5 * lambda),
    };
    let with_layer = normal_incidence(a, &[layer], air(), f);
    let bare = normal_incidence(a, &[], air(), f);
    assert!(with_layer.reflection.abs() < 1e-10);
    // The λ/2 layer has transfer matrix −I, so the transmitted pressure picks up a
    // phase of π. Only the modulus is unchanged.
    assert!((with_layer.transmission.abs() - bare.transmission.abs()).abs() < 1e-10);
    assert!((with_layer.transmission.re + bare.transmission.re).abs() < 1e-10);
}

#[test]
fn quarter_wave_matching_layer_removes_reflection() {
    // Z_L = sqrt(Z_1 Z_T) and a thickness λ/4 remove the reflection (Brekhovskikh).
    let f = Frequency::new(800.0);
    let (z1, zt) = (air().impedance().value(), water().impedance().value());
    let c_l = 600.0;
    let z_l = (z1 * zt).sqrt();
    let layer_medium = medium_with_impedance(z_l, c_l);
    let layer = Layer {
        medium: layer_medium,
        thickness: Length::new(c_l / f.value() / 4.0),
    };
    let resp = normal_incidence(air(), &[layer], water(), f);
    assert!(
        resp.reflection.abs() < 1e-10,
        "quarter-wave reflection {}",
        resp.reflection.abs()
    );
}

#[test]
fn single_layer_agrees_with_the_airy_multiple_reflection_sum() {
    // Independent of the matrix: r12 + r23 e^{2ikd} over 1 + r12 r23 e^{2ikd},
    // summed over multiple reflections. Only |R| is compared, so the time
    // convention does not matter.
    let (z1, z2, z3) = (413.0, 2.2e4, 1.5e6);
    let c2 = 700.0;
    let inc = medium_with_impedance(z1, 343.0);
    let term = medium_with_impedance(z3, 1500.0);
    for (f, d) in [(300.0, 0.4), (950.0, 0.07), (2100.0, 0.23)] {
        let layer = Layer {
            medium: medium_with_impedance(z2, c2),
            thickness: Length::new(d),
        };
        let resp = normal_incidence(inc, &[layer], term, Frequency::new(f));
        let k = 2.0 * PI * f / c2;
        let r12 = (z2 - z1) / (z2 + z1);
        let r23 = (z3 - z2) / (z3 + z2);
        let e = Complex::new((2.0 * k * d).cos(), (2.0 * k * d).sin());
        let r12c = Complex::new(r12, 0.0);
        let r23c = Complex::new(r23, 0.0);
        let num = r12c + r23c * e;
        let den = Complex::new(1.0, 0.0) + r12c * r23c * e;
        let airy = (num / den).abs();
        assert!(
            (resp.reflection.abs() - airy).abs() < 1e-10,
            "f={f} d={d}: |R|={} airy={airy}",
            resp.reflection.abs()
        );
    }
}

#[test]
fn energy_balance_holds_for_a_lossless_stack() {
    // |R|² + (Z_1/Z_T)|T|² = 1 for a lossless stack between different media.
    let layers = [
        Layer {
            medium: water(),
            thickness: Length::new(0.031),
        },
        Layer {
            medium: medium_with_impedance(2.0e4, 400.0),
            thickness: Length::new(0.12),
        },
    ];
    let f = Frequency::new(1234.0);
    let (z1, zt) = (
        air().impedance().value(),
        medium_with_impedance(9.0e5, 1100.0).impedance().value(),
    );
    let resp = normal_incidence(air(), &layers, medium_with_impedance(9.0e5, 1100.0), f);
    let balance = resp.reflection.abs2() + (z1 / zt) * resp.transmission.abs2();
    assert!((balance - 1.0).abs() < 1e-10, "energy balance {balance}");
}

#[test]
fn oblique_formula_reduces_to_normal_and_gives_total_reflection() {
    let (a, w) = (air(), water());
    let r0 = oblique_interface_reflection(a, w, Dimensionless::new(0.0));
    let (z1, z2) = (a.impedance().value(), w.impedance().value());
    assert!((r0.re - (z2 - z1) / (z2 + z1)).abs() < 1e-12);
    // Air to water (the transmitted wave is faster) beyond sin θ_c = c1/c2 = 343/1482
    // gives total reflection, |R| = 1.
    let inv = oblique_interface_reflection(a, w, Dimensionless::new(0.5));
    assert!(
        (inv.abs() - 1.0).abs() < 1e-12,
        "|R| beyond critical {}",
        inv.abs()
    );
    // Grazing incidence on any interface gives R → −1.
    let g = oblique_interface_reflection(a, w, Dimensionless::new(1.0 - 1e-12));
    assert!((g.re + 1.0).abs() < 1e-5, "grazing R {}", g.re);
}

#[test]
fn limp_panel_matches_the_series_impedance_derivation() {
    // Series impedance Z_s = jωm between two half-spaces of impedance Z_0:
    // T = 2Z_0/(2Z_0 + jωm), so TL = −10 log₁₀|T|². Computed here by hand.
    let m = 10.0; // kg/m²
    let medium = air();
    let z0 = medium.impedance().value();
    for f in [100.0, 1000.0, 3150.0] {
        let w = 2.0 * PI * f;
        let t = Complex::new(2.0 * z0, 0.0) / Complex::new(2.0 * z0, w * m);
        let tl_direct = -10.0 * t.abs2().log10();
        let tl = limp_panel_transmission_loss_db(
            echo_acoustics::waves::SurfaceDensity::new(m),
            medium,
            Frequency::new(f),
        );
        assert!((tl - tl_direct).abs() < 1e-9, "f={f}: {tl} vs {tl_direct}");
    }
}

#[test]
fn mass_law_textbook_value_and_slope() {
    let medium = air();
    let m = echo_acoustics::waves::SurfaceDensity::new(10.0);
    // 10 kg/m² at 1 kHz with ρc = 413: π f m/(ρc) = 76.1, TL ≈ 37.6 dB.
    let tl = limp_panel_transmission_loss_db(
        m,
        Medium::new(Density::new(1.2), Velocity::new(344.0)),
        Frequency::new(1000.0),
    );
    assert!((tl - 37.6).abs() < 0.1, "TL at 1 kHz {tl}");
    // Above the high-mass limit the law gains 6 dB per octave.
    let m_big = echo_acoustics::waves::SurfaceDensity::new(100.0);
    let a = limp_panel_transmission_loss_db(m_big, medium, Frequency::new(1000.0));
    let b = limp_panel_transmission_loss_db(m_big, medium, Frequency::new(2000.0));
    assert!((b - a - 6.02).abs() < 0.05, "octave slope {}", b - a);
    // The asymptote agrees with the exact law to within a small error at high mass.
    let exact = limp_panel_transmission_loss_db(m_big, medium, Frequency::new(4000.0));
    let asym = mass_law_asymptote_db(m_big, medium, Frequency::new(4000.0));
    assert!(
        (exact - asym).abs() < 1e-3,
        "asymptote gap {}",
        exact - asym
    );
}
