//! Model tests for `echo_perception::photoreception` (T-0388).

use echo_core::units::Length;
use echo_perception::photoreception as pr;

fn nm(x: f64) -> Length {
    Length::new(x * 1e-9)
}

#[test]
fn naka_rushton_matches_card_examples() {
    let r = |i: f64| pr::naka_rushton(i, 1.0, 1.0).unwrap();
    assert_eq!(r(0.0), 0.0);
    assert!((r(1.0) - 0.5).abs() < 1e-12);
    assert!((r(0.1) - 1.0 / 11.0).abs() < 1e-12);
    assert!((r(10.0) - 10.0 / 11.0).abs() < 1e-12);
    assert!(pr::naka_rushton(-1.0, 1.0, 1.0).is_err());
    assert!(pr::naka_rushton(1.0, 0.0, 1.0).is_err());
}

#[test]
fn rod_and_cone_bands_peak_at_card_wavelengths() {
    assert!(pr::rod_pigment_absorption(nm(498.0)).unwrap() > 0.999);
    assert!(pr::rod_pigment_absorption(nm(450.0)).unwrap() < 0.5);
    assert!(pr::cone_sensitivity(pr::Cone::L, nm(565.0)).unwrap() > 0.999);
    assert!(pr::cone_sensitivity(pr::Cone::M, nm(535.0)).unwrap() > 0.999);
    assert!(pr::cone_sensitivity(pr::Cone::S, nm(440.0)).unwrap() > 0.999);
    let e = pr::photon_energy(nm(498.0)).unwrap();
    assert!((e - 3.989e-19).abs() / 3.989e-19 < 2e-3);
}

#[test]
fn cone_response_is_linear_in_the_spectrum() {
    let s1 = |w: f64| (-0.5 * ((w - 540.0) / 30.0).powi(2)).exp();
    let s2 = |w: f64| (-0.5 * ((w - 600.0) / 40.0).powi(2)).exp();
    let r1 = pr::cone_response(pr::Cone::L, s1).unwrap();
    let r2 = pr::cone_response(pr::Cone::L, s2).unwrap();
    let r12 = pr::cone_response(pr::Cone::L, |w| 2.0 * s1(w) + 3.0 * s2(w)).unwrap();
    assert!((r12 - (2.0 * r1 + 3.0 * r2)).abs() / (2.0 * r1 + 3.0 * r2) < 1e-12);
}

#[test]
fn opponent_colour_matches_card_examples() {
    let n = pr::opponent(pr::Lms {
        l: 1.0,
        m: 1.0,
        s: 1.0,
    })
    .unwrap();
    assert!((n.l_chroma - 0.5).abs() < 1e-12);
    assert!((n.s_chroma - 0.5).abs() < 1e-12);
    assert!(n.red_green.abs() < 1e-12 && n.blue_yellow.abs() < 1e-12);
    let r = pr::opponent(pr::Lms {
        l: 2.0,
        m: 1.0,
        s: 1.0,
    })
    .unwrap();
    assert!((r.red_green - 1.0).abs() < 1e-12);
    assert!((r.blue_yellow + 0.5).abs() < 1e-12);
    assert!(pr::opponent(pr::Lms::default()).is_err());
}

#[test]
fn von_kries_card_example_matches() {
    let r = [0.6, 0.4, 0.2];
    let w1 = [2.0, 1.6, 1.2];
    let w2 = [1.2, 1.6, 2.0];
    let c1 = [r[0] * w1[0], r[1] * w1[1], r[2] * w1[2]];
    let c2 = [r[0] * w2[0], r[1] * w2[1], r[2] * w2[2]];
    let a1 = pr::von_kries(c1, w1, 1.0).unwrap();
    let a2 = pr::von_kries(c2, w2, 1.0).unwrap();
    for i in 0..3 {
        assert!((a1[i] - r[i]).abs() < 1e-12);
        assert!((a2[i] - r[i]).abs() < 1e-12);
    }
    let raw = pr::von_kries(c1, w1, 0.0).unwrap();
    assert!((raw[0] - c1[0]).abs() < 1e-12);
    assert!(pr::von_kries(c1, w1, 1.5).is_err());
    assert!(pr::von_kries(c1, [0.0, 1.0, 1.0], 1.0).is_err());
}

#[test]
fn bleaching_balances_and_evolves_monotonically() {
    let kr = 0.003;
    let kb = 0.001;
    let i = 50.0;
    let f_inf = pr::bleach_equilibrium(i, kr, kb).unwrap();
    assert!((f_inf - kr / (kr + kb * i)).abs() < 1e-15);
    let f = pr::bleach_evolve(0.8, i, kr, kb, 1000.0).unwrap();
    assert!((f - f_inf).abs() < 1e-9);
    let f_small = pr::bleach_evolve(0.0, 0.0, kr, kb, 100.0).unwrap();
    let f_large = pr::bleach_evolve(0.0, 0.0, kr, kb, 200.0).unwrap();
    assert!(f_small < f_large);
    assert!((pr::sensitivity_from_bleach(0.3).unwrap() - 0.7).abs() < 1e-12);
    assert!(pr::bleach_evolve(1.5, 0.0, kr, kb, 1.0).is_err());
}

#[test]
fn mesopic_mix_and_purkinje_limits() {
    assert_eq!(pr::mesopic_mix(0.001, 0.005, 5.0).unwrap(), 0.0);
    assert_eq!(pr::mesopic_mix(10.0, 0.005, 5.0).unwrap(), 1.0);
    let mid = pr::mesopic_mix((0.005_f64 * 5.0_f64).sqrt(), 0.005, 5.0).unwrap();
    assert!((mid - 0.5).abs() < 1e-12);
    assert!((pr::mesopic_luminance(2.0, 0.5, 0.25).unwrap() - 0.875).abs() < 1e-12);
    assert!(pr::mesopic_mix(1.0, 5.0, 0.005).is_err());
    // Scotopic peak near 507 nm, photopic V near 555 nm.
    let peak_scan = |f: &dyn Fn(f64) -> f64| {
        let mut best = (0.0, 0.0);
        for step in 0..=150 {
            let wl = 450.0 + step as f64;
            let v = f(wl);
            if v > best.1 {
                best = (wl, v);
            }
        }
        best.0
    };
    let scot = peak_scan(&|wl| pr::scotopic_luminosity(nm(wl), nm(507.0)).unwrap());
    let phot = peak_scan(&|wl| pr::photopic_luminosity(nm(wl)).unwrap());
    assert!((scot - 507.0).abs() <= 2.0, "scotopic peak {scot}");
    assert!((phot - 555.0).abs() <= 3.0, "photopic peak {phot}");
}

#[test]
fn blackbody_and_photo_energies_are_finite() {
    let x = pr::blackbody_xyz(6504.0).unwrap();
    assert!(x.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!((x[1] - 1.0).abs() < 1e-12);
    assert!(pr::blackbody_radiance(0.0, nm(550.0)).is_err());
    let lp = pr::photopic_luminance(|w| if (w - 555.0).abs() <= 0.5 { 1.0 } else { 0.0 }).unwrap();
    assert!(lp > 600.0 && lp < 750.0, "L_p = {lp}");
}
