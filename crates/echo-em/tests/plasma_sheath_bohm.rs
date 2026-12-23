//! Bohm-entry collisionless sheath with a floating wall (PH-21-013).
//!
//! Boltzmann electrons, Bohm-entry ions (`a = 1`), Poisson's equation integrated numerically.
//! The floating drop is the flux balance of the two species (analytic), and the wall distance
//! is checked against the closed first integral and against the grid refinement.

use echo_em::plasma::constants::{ELECTRON_MASS, ELEMENTARY_CHARGE, PROTON_MASS};
use echo_em::plasma::sheath::{
    bohm_sheath_thickness_quadrature, bohm_sheath_wall_distance, floating_psi,
    sheath_first_integral,
};

/// The floating drop for hydrogen is `(1/2) ln(m_p / (2 pi m_e)) = 2.8386` in units of `k_B T_e / e`.
///
/// Terms: PH-21-013
#[test]
fn floating_drop_for_hydrogen_is_the_flux_balance_value() {
    let psi = floating_psi(PROTON_MASS);
    let expect = 0.5 * (PROTON_MASS / (2.0 * std::f64::consts::PI * ELECTRON_MASS)).ln();
    assert!((psi - expect).abs() < 1e-14);
    assert!((psi - 2.8386).abs() < 1e-3, "psi_f {psi}");
}

/// Flux balance at the floating point: electron flux `n e^{-Psi} sqrt(kT/(2 pi m_e))` equals
/// the Bohm ion flux `n u_B`. Checked with `T_e = 2 eV` and the speeds computed directly.
///
/// Terms: PH-21-013
#[test]
fn electron_and_ion_fluxes_balance_at_the_floating_potential() {
    let te_j = 2.0 * ELEMENTARY_CHARGE;
    let n0 = 1.0e16;
    let u_bohm = (te_j / PROTON_MASS).sqrt();
    let electron_mean_flux_factor = (te_j / (2.0 * std::f64::consts::PI * ELECTRON_MASS)).sqrt();
    let psi = floating_psi(PROTON_MASS);
    let electron_flux = n0 * (-psi).exp() * electron_mean_flux_factor;
    let ion_flux = n0 * u_bohm;
    assert!(
        (electron_flux - ion_flux).abs() / ion_flux < 1e-12,
        "fluxes {electron_flux} vs {ion_flux}"
    );
}

/// The Poisson sheath integrated by RK4 reaches the floating potential at the wall distance
/// given by the closed first integral. The error falls as the fourth power of the step.
///
/// Terms: PH-21-013
#[test]
fn bohm_sheath_wall_distance_converges_to_the_first_integral() {
    let eps = 1.0e-3;
    let psi_f = floating_psi(PROTON_MASS);
    let exact = bohm_sheath_thickness_quadrature(eps, psi_f, 400_000);
    let mut errs = Vec::new();
    for dxi in [0.16f64, 0.08, 0.04] {
        let x = bohm_sheath_wall_distance(eps, psi_f, dxi);
        errs.push((x - exact).abs() / exact);
    }
    eprintln!("bohm sheath wall distance {exact:.6} lambda_D; errors {errs:?}");
    // Below ~1e-10 the reference quadrature and rounding dominate; the RK4 order shows above that.
    assert!(errs[2] < 1e-9, "errors {errs:?}");
    for pair in errs.windows(2) {
        let r = pair[0] / pair[1];
        assert!((12.0..20.0).contains(&r), "order ratio {r} for {errs:?}");
    }
}

/// The first integral has the edge limit `F(Psi) ~ Psi^3 / 3` (for `a = 1`), so the wall
/// distance scales as `eps^{-1/2}` when the edge is moved to smaller `eps`.
///
/// Terms: PH-21-013
#[test]
fn bohm_sheath_thickness_scales_as_edge_potential_to_the_minus_half() {
    let psi_f = floating_psi(PROTON_MASS);
    let x1 = bohm_sheath_thickness_quadrature(1e-4, psi_f, 400_000);
    let x2 = bohm_sheath_thickness_quadrature(2.5e-5, psi_f, 400_000);
    // Limit ratio 2 for the eps^{-1/2} law (the wall part is finite and small).
    let ratio = x2 / x1;
    assert!((ratio - 2.0).abs() < 0.05, "ratio {ratio}");
    // Edge limit of the first integral itself.
    let eps = 1e-4;
    let f = sheath_first_integral(eps, 1.0);
    assert!(
        (f / (eps.powi(3) / 3.0) - 1.0).abs() < 1e-3,
        "F/Psi^3 = {}",
        f / (eps.powi(3) / 3.0)
    );
}
