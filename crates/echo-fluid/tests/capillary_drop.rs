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

/// Pool depth of large drops. The first integral of the profile (vertical force per length on
/// the rim) with the hoop curvature `sin(psi)/r` gives, for a contact radius `R >> l_c`,
/// `h^2 = 4 l^2 sin^2(theta/2) + (2 l^2 / R) * int sin(psi) dz`, and to first order
/// `int sin(psi) dz = (4/3) l (1 - cos^3(theta/2))` on the two-dimensional profile. So the depth
/// approaches `2 l sin(theta/2)` from above, like `1/R`. The remainder has no fixed sign, so its size is checked, not its order.
///
/// Terms: PH-04-019, PH-04-022
#[test]
fn large_drop_approaches_the_pool_depth() {
    let liquid = water();
    let lc = liquid.capillary_length().value();
    for theta_deg in [60.0_f64, 120.0] {
        let theta = theta_deg.to_radians();
        let limit = 2.0 * (theta / 2.0).sin();
        let hoop = 4.0 / 3.0 * (1.0 - (theta / 2.0).cos().powi(3));
        let mut errors = Vec::new();
        for v in [3.0e2, 1.5e3, 7.5e3] {
            let drop = sessile::sessile_drop(
                &liquid,
                Dimensionless::new(theta),
                Volume::new(v * lc * lc * lc),
            )
            .expect("drop solve");
            let (h, r) = (drop.height.value() / lc, drop.contact_radius.value() / lc);
            let first_order = limit + hoop / (r * limit);
            println!(
                "theta {theta_deg} V {v}: R {r:.2} h/limit {:.5} h/first-order {:.6}",
                h / limit,
                h / first_order
            );
            assert!(h > limit);
            errors.push((r, (h / first_order - 1.0).abs()));
        }
        // The first-order term itself is about 1 % at the largest volume.
        assert!(errors[2].1 < 2e-4, "{errors:?}");
        assert!(
            errors[2].1 < errors[1].1 && errors[1].1 < errors[0].1,
            "{errors:?}"
        );
    }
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
