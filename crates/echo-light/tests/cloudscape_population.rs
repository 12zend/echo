//! Size-averaged droplet optics (T-0223).
//!
//! - The extinction per unit water content of the gamma population equals the monodisperse Mie
//!   value `3 Q_ext(r_eff) / (4 ρ_w r_eff)` to within 2 %. The population is weighted by area
//!   (extinction) and by mass (water content), and the two weightings are checked by this.
//! - The asymmetry factor of the averaged phase function is about 0.86 for `r_eff = 10 µm`,
//!   `v_eff = 0.1` at 550 nm (the value the cloud needs). It is ignored in debug builds because the
//!   Mie series for 40 sizes and 1500 angles is slow there.
//!
//! Terms: PH-08-014, PH-08-022, PH-09-036

use echo_core::units::Length;
use echo_light::cloudscape::droplet::droplet_optics;
use echo_light::cloudscape::population::gamma_population;
use echo_optmat::fresnel::ComplexIor;

const R_EFF: f64 = 10.0e-6;
const V_EFF: f64 = 0.1;

#[test]
fn extinction_per_water_matches_the_monodisperse_mie_value() {
    let optics = gamma_population(
        Length::new(R_EFF),
        V_EFF,
        Length::new(550.0e-9),
        ComplexIor::new(1.33, 0.0),
        40,
        3,
    )
    .expect("population optics");
    let mono = droplet_optics(
        Length::new(R_EFF),
        Length::new(550.0e-9),
        ComplexIor::new(1.33, 0.0),
        3,
    )
    .expect("monodisperse optics");
    let mono_per_lwc = 3.0 * mono.q_ext / (4.0 * 1000.0 * R_EFF);
    let rel = (optics.extinction_per_lwc - mono_per_lwc) / mono_per_lwc;
    // The geometric limit (Q_ext = 2) is 3.5 % lower: the Mie Q_ext of a 10 µm drop is 2.07.
    eprintln!(
        "σ/LWC population {:.4}, monodisperse {:.4} (rel {rel:.4}); albedo {:.6}",
        optics.extinction_per_lwc, mono_per_lwc, optics.albedo
    );
    assert!(rel.abs() < 0.02, "relative deviation {rel}");
    // Non-absorbing water at 550 nm: the albedo is 1 to within the Mie absorption (tiny).
    assert!(optics.albedo > 0.999, "albedo {}", optics.albedo);
}

#[test]
#[ignore = "slow in debug builds; run in release"]
fn averaged_asymmetry_is_about_0_86() {
    let optics = gamma_population(
        Length::new(R_EFF),
        V_EFF,
        Length::new(550.0e-9),
        ComplexIor::new(1.33, 0.0),
        40,
        1500,
    )
    .expect("population optics");
    eprintln!("asymmetry {:.4}", optics.asymmetry);
    assert!(
        (optics.asymmetry - 0.86).abs() < 0.01,
        "asymmetry {}",
        optics.asymmetry
    );
}
