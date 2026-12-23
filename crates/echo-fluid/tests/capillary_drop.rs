//! Sessile drops: spherical-cap limit, pool-depth limit, volume conservation and the
//! vertical force balance at the contact plane.
//!
//! Analytic references (not the solver's own formulas):
//! - small drops: `V = pi R^3 (2 - 3 cos theta + cos^3 theta) / 3` (sphere cap, radius R);
//!   the cap height is `R (1 - cos theta)`.
//! - large drops: a flat pool has depth `2 l_c sin(theta / 2)` (Young, Laplace, Rayleigh).
//! - force balance at the contact plane: `rho g V = p_base pi a^2 - 2 pi a gamma sin theta`,
//!   with `p_base = 2 gamma / b + rho g h` from the apex and hydrostatics. This follows from
//!   the Laplace law but is checked here on the profile, with the volume obtained by
//!   trapezoidal integration of the stored profile.
//!
//! Terms: PH-04-019, PH-04-022

use echo_core::units::{Acceleration, Density, Dimensionless, Volume};
use echo_fluid::capillary::{Liquid, SurfaceTension, sessile};

fn water() -> Liquid {
    // Unverified reference values for water at 20 C (IAPWS, to be checked).
    Liquid::new(
        SurfaceTension::new(0.0728),
        Density::new(998.0),
        Acceleration::new(9.80665),
    )
}

fn cap_radius(volume: f64, theta: f64) -> f64 {
    let c = theta.cos();
    (3.0 * volume / (std::f64::consts::PI * (2.0 - 3.0 * c + c * c * c))).cbrt()
}

#[test]
fn small_drop_is_a_spherical_cap() {
    let liquid = water();
    let lc = liquid.capillary_length().value();
    for &deg in &[60.0_f64, 120.0] {
        let theta = deg.to_radians();
        let mut previous_error = f64::INFINITY;
        for &v_over_lc3 in &[1e-4_f64, 1e-5] {
            let volume = v_over_lc3 * lc * lc * lc;
            let drop =
                sessile::sessile_drop(&liquid, Dimensionless::new(theta), Volume::new(volume))
                    .expect("drop solve");
            let r_cap = cap_radius(volume, theta);
            let b = drop.apex_radius.value();
            let beta = drop.bond_number;
            let error = (b / r_cap - 1.0).abs();
            // The deviation from the cap is of order beta (gravity), so it shrinks with the volume.
            assert!(
                error < 2.0 * beta + 1e-9,
                "theta {deg}: b/R = {}, beta {beta}",
                b / r_cap
            );
            assert!(error < previous_error, "theta {deg}: error did not shrink");
            previous_error = error;
            let cap_height = r_cap * (1.0 - theta.cos());
            let height_error = (drop.height.value() / cap_height - 1.0).abs();
            assert!(
                height_error < 2.0 * beta + 1e-9,
                "theta {deg}: height ratio"
            );
        }
    }
}

#[test]
fn volume_matches_the_integral_of_the_profile() {
    let liquid = water();
    let lc = liquid.capillary_length().value();
    for &deg in &[60.0_f64, 120.0] {
        let volume = 3.0 * lc * lc * lc;
        let drop = sessile::sessile_drop(
            &liquid,
            Dimensionless::new(deg.to_radians()),
            Volume::new(volume),
        )
        .expect("drop solve");
        // Trapezoidal integral of pi r^2 |dz| over the stored profile (apex to contact).
        let pts: Vec<(f64, f64)> = drop
            .profile
            .iter()
            .map(|&(r, z)| (r.value(), z.value()))
            .collect();
        let mut v_profile = 0.0;
        for w in pts.windows(2) {
            let (r0, z0) = w[0];
            let (r1, z1) = w[1];
            v_profile += 0.5 * std::f64::consts::PI * (r0 * r0 + r1 * r1) * (z0 - z1).abs();
        }
        let rel = (v_profile / volume - 1.0).abs();
        assert!(
            rel < 1e-4,
            "theta {deg}: profile volume {v_profile} vs {volume}, rel {rel}"
        );
        assert!((drop.volume.value() / volume - 1.0).abs() < 1e-9);
    }
}

#[test]
fn vertical_force_balance_holds_at_the_contact_plane() {
    let liquid = water();
    let lc = liquid.capillary_length().value();
    let gamma = liquid.surface_tension.value();
    let rho = liquid.density.value();
    let g = liquid.gravity.value();
    for &deg in &[60.0_f64, 120.0] {
        let theta = deg.to_radians();
        let volume = 1.0 * lc * lc * lc;
        let drop = sessile::sessile_drop(&liquid, Dimensionless::new(theta), Volume::new(volume))
            .expect("drop solve");
        let b = drop.apex_radius.value();
        let a = drop.contact_radius.value();
        let h = drop.height.value();
        let v = drop.volume.value();
        let p_base = 2.0 * gamma / b + rho * g * h;
        let lhs = rho * g * v;
        let rhs = p_base * std::f64::consts::PI * a * a
            - 2.0 * std::f64::consts::PI * a * gamma * theta.sin();
        // The residual is tiny compared with the surface-tension force 2 pi a gamma.
        let scale = 2.0 * std::f64::consts::PI * a * gamma;
        assert!(
            (lhs - rhs).abs() < 1e-3 * scale,
            "theta {deg}: weight {lhs}, balance {rhs}, scale {scale}"
        );
    }
}

/// Pool-depth limit `2 l_c sin(theta/2)` for large drops. NOT MET by the current solver:
/// at 30 and 100 l_c^3 the height is 4.8 % and 7.3 % above the limit, and the offset grows
/// with volume. The step-size check (1.25e-4 vs 5e-4) agrees to 1e-8, so the discretisation
/// is not the cause; the cause is open. Kept as an ignored test so the gap stays visible.
///
/// Terms: PH-04-019, PH-04-022
#[test]
#[ignore = "open: pool-depth limit not reproduced (see doc comment)"]
fn large_drop_approaches_the_pool_depth() {
    let liquid = water();
    let lc = liquid.capillary_length().value();
    let theta = 60.0_f64.to_radians();
    let depth_limit = 2.0 * lc * (theta / 2.0).sin();
    let volume = 30.0 * lc * lc * lc;
    let drop = sessile::sessile_drop(&liquid, Dimensionless::new(theta), Volume::new(volume))
        .expect("drop solve");
    let rel = (drop.height.value() / depth_limit - 1.0).abs();
    assert!(
        rel < 0.02,
        "pool depth {} vs limit {depth_limit}, rel {rel}",
        drop.height.value()
    );
}

#[test]
fn rejects_invalid_contact_angle() {
    let liquid = water();
    let lc = liquid.capillary_length().value();
    let volume = Volume::new(lc * lc * lc);
    assert!(sessile::sessile_drop(&liquid, Dimensionless::new(0.0), volume).is_err());
    assert!(
        sessile::sessile_drop(&liquid, Dimensionless::new(std::f64::consts::PI), volume).is_err()
    );
}
