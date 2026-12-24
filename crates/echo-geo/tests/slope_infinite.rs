//! Tests of the infinite-slope factor of safety (T-0285).
//!
//! Reference values are independent of the model's formula:
//! - the dry slope with `c' = 0` and `u = 0` must give `FS = tan φ / tan β` exactly, at every depth;
//! - the saturated slope with `u = γ_w z cos²β` gives `FS = (γ − γ_w)/γ · tan φ / tan β`, which is
//!   derived here from the force balance on the slip plane (not from the model's expression);
//! - the factor of safety must fall when the pore pressure rises and rise with cohesion;
//! - a sign of the pore term, if broken, must make the saturated test fail.
//!
//! Terms: PH-13-016

use echo_core::units::{Length, Pressure};
use echo_geo::slope::UnitWeight;
use echo_geo::slope::infinite::InfiniteSlope;

const GAMMA_W: f64 = 1000.0 * 9.80665; // N m⁻³, water density 1000 kg m⁻³ times standard gravity

fn slope(cohesion_pa: f64, phi_deg: f64, gamma: f64) -> InfiniteSlope {
    InfiniteSlope::new(
        Pressure::new(cohesion_pa),
        phi_deg.to_radians(),
        UnitWeight::new(gamma),
    )
    .expect("valid slope")
}

#[test]
fn dry_slope_without_cohesion_gives_tan_phi_over_tan_beta_at_every_depth() {
    for &(phi, beta) in &[(30.0_f64, 20.0_f64), (35.0, 25.0), (25.0, 12.0)] {
        for &depth in &[0.5, 1.0, 3.0, 8.0] {
            let fs = slope(0.0, phi, 19_000.0)
                .factor_of_safety(beta.to_radians(), Length::new(depth), Pressure::new(0.0))
                .expect("valid input")
                .value();
            let exact = phi.to_radians().tan() / beta.to_radians().tan();
            assert!(
                (fs - exact).abs() <= 1e-12 * exact,
                "phi {phi} beta {beta} depth {depth}: fs {fs} vs {exact}"
            );
        }
    }
}

#[test]
fn saturated_slope_matches_the_force_balance_on_the_slip_plane() {
    // Force balance on the slip plane per unit area: the weight of the column of depth z and
    // unit weight γ resolved along and across the plane, the pore pressure u acting on the plane,
    // then FS = (c' + (σ_n − u) tanφ') / τ.
    let (phi, beta, gamma, c, z) = (
        30.0_f64.to_radians(),
        30.0_f64.to_radians(),
        20_000.0,
        0.0,
        2.0,
    );
    let u = GAMMA_W * z * beta.cos().powi(2);
    let sigma_n = gamma * z * beta.cos().powi(2);
    let tau = gamma * z * beta.sin() * beta.cos();
    let fs_balance = (c + (sigma_n - u) * phi.tan()) / tau;
    let fs = slope(c, 30.0, gamma)
        .factor_of_safety(beta, Length::new(z), Pressure::new(u))
        .expect("valid input")
        .value();
    assert!(
        (fs - fs_balance).abs() <= 1e-12 * fs_balance,
        "fs {fs} vs {fs_balance}"
    );
    // The worked example of the card: γ = 20 kN m⁻³, β = φ' = 30°, saturated, FS ≈ 0.51.
    assert!(
        (fs - 0.5097).abs() < 1e-3,
        "fs {fs} is not the card value 0.51"
    );
}

#[test]
fn raising_the_pore_pressure_lowers_fs_and_cohesion_raises_it() {
    let s = slope(5_000.0, 30.0, 19_000.0);
    let beta = 25.0_f64.to_radians();
    let z = Length::new(2.0);
    let fs_dry = s
        .factor_of_safety(beta, z, Pressure::new(0.0))
        .unwrap()
        .value();
    let fs_wet = s
        .factor_of_safety(beta, z, Pressure::new(8_000.0))
        .unwrap()
        .value();
    assert!(
        fs_wet < fs_dry,
        "pore pressure must lower fs: {fs_wet} vs {fs_dry}"
    );
    let weak = slope(0.0, 30.0, 19_000.0)
        .factor_of_safety(beta, z, Pressure::new(0.0))
        .unwrap()
        .value();
    assert!(fs_dry > weak, "cohesion must raise fs: {fs_dry} vs {weak}");
}

#[test]
fn fs_is_one_at_the_limit_angle_and_falls_as_the_slope_steepens() {
    let s = slope(0.0, 30.0, 19_000.0);
    let z = Length::new(1.0);
    let at_limit = s
        .factor_of_safety(30.0_f64.to_radians(), z, Pressure::new(0.0))
        .unwrap();
    assert!((at_limit.value() - 1.0).abs() < 1e-12);
    let gentle = s
        .factor_of_safety(15.0_f64.to_radians(), z, Pressure::new(0.0))
        .unwrap()
        .value();
    let steep = s
        .factor_of_safety(40.0_f64.to_radians(), z, Pressure::new(0.0))
        .unwrap()
        .value();
    assert!(gentle > 1.0 && steep < 1.0 && gentle > steep);
}

#[test]
fn invalid_inputs_are_rejected() {
    let s = slope(0.0, 30.0, 19_000.0);
    assert!(
        s.factor_of_safety(0.0, Length::new(1.0), Pressure::new(0.0))
            .is_err()
    );
    assert!(
        s.factor_of_safety(0.5, Length::new(0.0), Pressure::new(0.0))
            .is_err()
    );
    assert!(
        s.factor_of_safety(0.5, Length::new(1.0), Pressure::new(-1.0))
            .is_err()
    );
    assert!(InfiniteSlope::new(Pressure::new(0.0), 0.5, UnitWeight::new(0.0)).is_err());
}
