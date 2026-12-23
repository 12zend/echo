//! Burke–Schumann diffusion flame of a circular jet: the stoichiometric mixture fraction,
//! the Hankel solution against its closed axis form, the quadrature order, the flame height
//! against a root of the quadrature, the diffusion equation, mixture-fraction conservation
//! (the mass integral and the element combination), and the composition.
//!
//! Test values (not from a source): a = 5 mm, U = 3.63 mm/s, D = 2.0e-5 m²/s, which gives a
//! flame height of about 2 cm for the candle-sized image. Stream temperatures 300 K, and the
//! adiabatic flame temperature 2226 K (unverified; a typical CH₄/air value, to be checked).
//!
//! Terms: PH-12-004

use echo_chem::combustion::diffusion::Diffusivity;
use echo_chem::combustion::diffusion::mixture::{
    FuelJet, METHANE, Streams, centreline_mixture_fraction, composition, flame_height,
    mixture_fraction, mixture_fraction_with_step, similarity_mixture_fraction,
};
use echo_core::units::{Dimensionless, Length, Temperature, Velocity};

fn candle_jet() -> FuelJet {
    FuelJet::new(
        Length::new(0.005),
        Velocity::new(3.63e-3),
        Diffusivity::new(2.0e-5),
    )
    .expect("valid jet")
}

fn streams() -> Streams {
    Streams {
        fuel_temperature: Temperature::new(300.0),
        oxidiser_temperature: Temperature::new(300.0),
        adiabatic_flame_temperature: Temperature::new(2226.0),
    }
}

/// Stoichiometric mixture fraction from the molar masses, checked against the card value
/// 0.0552 (CH₄ in air, the card's `Z_st = 1/(1 + 17.12)`), and the air–fuel ratio 17.12.
#[test]
fn stoichiometric_mixture_fraction_of_methane_matches_the_card() {
    let zst = METHANE.stoichiometric_mixture_fraction().value();
    let afr = METHANE.stoichiometric_air_fuel_ratio();
    assert!((zst - 0.0552).abs() / 0.0552 < 0.005, "Z_st = {zst}");
    assert!((afr - 17.12).abs() / 17.12 < 0.001, "A/F = {afr}");
}

/// The Hankel integral on the axis equals the closed form `1 − exp(−1/(4τ))`, an identity
/// that the quadrature must reproduce (it is not the code under test).
#[test]
fn axis_quadrature_matches_the_closed_form() {
    for &tau in &[0.3_f64, 1.0, 4.4] {
        let numeric = similarity_mixture_fraction(0.0, tau, 0.05).expect("valid");
        let closed = 1.0 - (-1.0 / (4.0 * tau)).exp();
        assert!(
            (numeric - closed).abs() < 1e-6,
            "tau = {tau}: numeric {numeric}, closed {closed}"
        );
    }
}

/// Simpson's rule: the error falls as step⁴ (ratio near 16 when the step is halved).
#[test]
fn hankel_quadrature_converges_at_order_four() {
    let tau = 1.0_f64;
    let exact = 1.0 - (-1.0 / (4.0 * tau)).exp();
    let e = |dq: f64| (similarity_mixture_fraction(0.0, tau, dq).expect("valid") - exact).abs();
    let (e1, e2, e3) = (e(0.2), e(0.1), e(0.05));
    assert!(e3 < 1e-6, "finest error {e3}");
    let ratio_a = e1 / e2;
    let ratio_b = e2 / e3;
    assert!(ratio_a > 8.0 && ratio_a < 32.0, "ratio {ratio_a}");
    assert!(ratio_b > 8.0 && ratio_b < 32.0, "ratio {ratio_b}");
}

/// The flame tip from the closed form matches the root of the quadrature `Z(0, τ) = Z_st`.
#[test]
fn flame_height_matches_the_root_of_the_quadrature() {
    let jet = candle_jet();
    let zst = METHANE.stoichiometric_mixture_fraction();
    let closed = flame_height(&jet, zst).expect("valid").value();

    // Z(0, τ) decreases with τ; bisect on τ for Z = Z_st, then convert τ to z.
    let f = |tau: f64| similarity_mixture_fraction(0.0, tau, 0.02).expect("valid") - zst.value();
    let (mut lo, mut hi) = (0.5_f64, 20.0_f64);
    assert!(f(lo) > 0.0 && f(hi) < 0.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let tau = 0.5 * (lo + hi);
    let a = 0.005;
    let numeric = tau * 3.63e-3 * a * a / 2.0e-5;
    assert!(
        (closed - numeric).abs() / numeric < 1e-6,
        "closed {closed} m, root {numeric} m"
    );
    // About 2 cm for the candle-sized test jet.
    assert!((closed - 0.02).abs() < 0.001, "height {closed} m");
}

/// The mixture fraction satisfies the axisymmetric diffusion equation
/// `∂Z/∂τ = ∂²Z/∂ξ² + (1/ξ) ∂Z/∂ξ` (finite differences of the quadrature).
#[test]
fn mixture_fraction_satisfies_the_diffusion_equation() {
    let (xi, tau) = (0.8, 0.7);
    let (ht, hx) = (1e-3, 1e-2);
    let z = |xi: f64, tau: f64| similarity_mixture_fraction(xi, tau, 0.02).expect("valid");
    let dz_dtau = (z(xi, tau + ht) - z(xi, tau - ht)) / (2.0 * ht);
    let dz_dxi = (z(xi + hx, tau) - z(xi - hx, tau)) / (2.0 * hx);
    let d2z_dxi2 = (z(xi + hx, tau) - 2.0 * z(xi, tau) + z(xi - hx, tau)) / (hx * hx);
    let residual = dz_dtau - (d2z_dxi2 + dz_dxi / xi);
    assert!(
        residual.abs() < 1e-3,
        "residual {residual}, dZ/dτ {dz_dtau}"
    );
}

/// Conservation of fuel: `∫₀^∞ 2π ξ Z dξ = π` (the fuel area of the jet, in units of `a²`),
/// independent of height. Checked at two heights.
#[test]
fn fuel_flux_is_conserved_with_height() {
    for &tau in &[0.3_f64, 1.0] {
        let xi_max = (80.0 * tau).sqrt() + 1.0;
        let n = (xi_max / 0.05).ceil() as usize;
        let h = xi_max / n as f64;
        let mut sum = 0.0;
        for i in 0..=n {
            let xi = i as f64 * h;
            let w = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += w * xi * similarity_mixture_fraction(xi, tau, 0.02).expect("valid");
        }
        let integral = sum * h / 3.0;
        let flux = 2.0 * std::f64::consts::PI * integral;
        assert!(
            (flux - std::f64::consts::PI).abs() < 1e-4,
            "tau = {tau}: flux {flux} vs pi"
        );
    }
}

/// The element combination `β = Y_F − Y_O/s` is linear in the mixture; the mixture fraction is
/// recovered exactly from the composition, and the mass fractions add to one.
#[test]
fn composition_conserves_the_element_combination() {
    let s = METHANE.oxygen_per_fuel_mass();
    let y_ox = METHANE.air_oxygen_mass_fraction();
    let zst = METHANE.stoichiometric_mixture_fraction().value();
    for i in 0..=20 {
        let z = i as f64 / 20.0;
        let st = composition(&METHANE, &streams(), Dimensionless::new(z)).expect("valid");
        let beta = st.y_fuel.value() - st.y_oxidiser.value() / s;
        let expected = z - (1.0 - z) * y_ox / s;
        assert!((beta - expected).abs() < 1e-12, "Z = {z}: beta {beta}");
        let recovered = (beta + y_ox / s) / (1.0 + y_ox / s);
        assert!(
            (recovered - z).abs() < 1e-12,
            "Z = {z}: recovered {recovered}"
        );
        let total =
            st.y_fuel.value() + st.y_oxidiser.value() + st.y_products.value() + st.y_inert.value();
        assert!((total - 1.0).abs() < 1e-12, "Z = {z}: total {total}");
        assert!(
            st.y_products.value() >= -1e-12,
            "Z = {z}: products negative"
        );
    }
    // At Z_st the fuel and the oxygen are both zero, and the temperature peaks there.
    let at_st = composition(&METHANE, &streams(), Dimensionless::new(zst)).expect("valid");
    assert!(at_st.y_fuel.value() == 0.0 && at_st.y_oxidiser.value() == 0.0);
    assert!((at_st.temperature.value() - 2226.0).abs() < 1e-9);
    let near = composition(&METHANE, &streams(), Dimensionless::new(zst - 1e-3)).expect("valid");
    let far = composition(&METHANE, &streams(), Dimensionless::new(zst + 1e-3)).expect("valid");
    assert!(near.temperature.value() < 2226.0 && far.temperature.value() < 2226.0);
    // The end members are the pure streams.
    let end0 = composition(&METHANE, &streams(), Dimensionless::new(0.0)).expect("valid");
    let end1 = composition(&METHANE, &streams(), Dimensionless::new(1.0)).expect("valid");
    assert!((end0.temperature.value() - 300.0).abs() < 1e-9);
    assert!((end1.y_fuel.value() - 1.0).abs() < 1e-12);
}

/// The 3-D point mixture fraction and the axis closed form agree on the axis, and the
/// mixture fraction depends only on the radius (radial symmetry at equal `ξ`).
#[test]
fn point_mixture_fraction_is_axisymmetric_and_matches_the_axis() {
    let jet = candle_jet();
    let z = Length::new(0.01);
    let axis = centreline_mixture_fraction(&jet, z).expect("valid").value();
    let point = mixture_fraction(&jet, Length::new(0.0), z)
        .expect("valid")
        .value();
    assert!((axis - point).abs() < 1e-6, "axis {axis}, point {point}");
    let fine = mixture_fraction_with_step(&jet, Length::new(0.003), z, 0.02)
        .expect("valid")
        .value();
    let coarse = mixture_fraction_with_step(&jet, Length::new(0.003), z, 0.05)
        .expect("valid")
        .value();
    assert!(
        (fine - coarse).abs() < 1e-5,
        "step dependence {fine} vs {coarse}"
    );
    let negative = mixture_fraction(&jet, Length::new(-0.003), z)
        .expect("valid")
        .value();
    assert!(
        (negative - coarse).abs() < 1e-5,
        "radius sign changed the value"
    );
}
