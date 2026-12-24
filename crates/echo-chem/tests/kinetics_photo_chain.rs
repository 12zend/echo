//! Tests for photochemical rate constants, the photostationary state, and the radical chain.
//!
//! Expected values: the exact integral of a polynomial spectrum under Simpson's rule, the
//! analytic two-state relaxation `A(t) = A_ss + (A₀ − A_ss) e^{−(k_AB+k_BA)t}`, the photostationary
//! ratio `k_AB/k_BA`, and the Bodenstein steady state `[R·]_ss = sqrt(k_d[I]/k_t)`.
//!
//! Terms: PH-11-037, PH-11-038, PH-11-008

use echo_chem::electrochemistry::units::Concentration;
use echo_chem::kinetics::chain::{bodenstein_radical, radical_chain};
use echo_chem::kinetics::mechanism::{Mechanism, RateLaw, Reaction, Species};
use echo_chem::kinetics::ode::StepOptions;
use echo_chem::kinetics::photo::{photon_rate_constant, photostationary_ratio};
use echo_core::units::{Frequency, Length, Temperature, Time};

#[test]
fn constant_spectrum_gives_the_product_of_yield_cross_section_flux_and_width() {
    // σ = 2e-22 m², F = 1e18 photons m⁻² s⁻¹ m⁻¹ over 400–500 nm, φ = 0.4:
    // k = φ σ F Δλ = 0.4 · 2e-22 · 1e18 · 1e-7 = 8e-12 s⁻¹ (exact for Simpson).
    let k = photon_rate_constant(
        0.4,
        Length::new(400.0e-9),
        Length::new(500.0e-9),
        4,
        |_| 2.0e-22,
        |_| 1.0e18,
    )
    .expect("積分が計算できる");
    assert!(
        (k.value() - 8.0e-12).abs() / 8.0e-12 < 1.0e-12,
        "k = {}",
        k.value()
    );
}

#[test]
fn simpson_quadrature_converges_at_fourth_order_on_a_smooth_spectrum() {
    // ∫_a^b λ⁴ dλ = (b⁵ − a⁵)/5; Simpson is exact only to cubics, so the error falls like h⁴.
    let (a, b) = (1.0_f64, 2.0_f64);
    let exact = (b.powi(5) - a.powi(5)) / 5.0;
    // Integrand λ⁴ with φ = 1 and F = 1 (dimensionless test units).
    let err = |n: usize| {
        let k = photon_rate_constant(
            1.0,
            Length::new(a),
            Length::new(b),
            n,
            |l| l.value().powi(4),
            |_| 1.0,
        )
        .expect("積分");
        (k.value() - exact).abs()
    };
    let (e1, e2) = (err(4), err(8));
    let order = (e1 / e2).log2();
    assert!(
        order > 3.5 && e2 < e1,
        "order {order}, errors {e1:e} {e2:e}"
    );
}

#[test]
fn photostationary_state_matches_the_ratio_of_total_rate_constants() {
    // Two-state isomerisation with photochemical + thermal paths: A → B at k_AB, B → A at k_BA.
    let photo_ab = photon_rate_constant(
        0.5,
        Length::new(300.0e-9),
        Length::new(400.0e-9),
        100,
        |_| 1.0e-21,
        |_| 2.0e16,
    )
    .expect("積分");
    let photo_ba = photon_rate_constant(
        0.2,
        Length::new(300.0e-9),
        Length::new(400.0e-9),
        100,
        |_| 3.0e-21,
        |_| 2.0e16,
    )
    .expect("積分");
    let k_ab_total = Frequency::new(photo_ab.value() + 1.0e-3);
    let k_ba_total = Frequency::new(photo_ba.value() + 5.0e-4);
    let ratio_analytic = photostationary_ratio(k_ab_total, k_ba_total).expect("正の速度定数");

    let mechanism = Mechanism::new(
        &["N"],
        vec![Species::new("A", &[1]), Species::new("B", &[1])],
        vec![
            Reaction::new(&[(0, 1)], &[(1, 1)], RateLaw::Constant(k_ab_total.value())),
            Reaction::new(&[(1, 1)], &[(0, 1)], RateLaw::Constant(k_ba_total.value())),
        ],
    )
    .expect("機構が正しい");
    let total = 1.0;
    let times: Vec<Time> = [0.0, 0.7, 1.0e6].iter().map(|&t| Time::new(t)).collect();
    let initial = [Concentration::new(total), Concentration::new(0.0)];
    let states = mechanism
        .solve(
            Temperature::new(298.15),
            &initial,
            &times,
            &StepOptions::default(),
        )
        .expect("積分が収束する");

    // Long time: [B]/[A] equals k_AB/k_BA.
    let long = &states[2];
    let ratio_numeric = long[1].value() / long[0].value();
    assert!(
        (ratio_numeric - ratio_analytic).abs() / ratio_analytic < 1.0e-8,
        "[B]/[A] = {ratio_numeric} vs {ratio_analytic}"
    );
    // Intermediate time: A(t) = A_ss + (A₀ − A_ss) e^{−(k_AB+k_BA)t}.
    let k_sum = k_ab_total.value() + k_ba_total.value();
    let a_ss = total * k_ba_total.value() / k_sum;
    let t = 0.7;
    let a_exact = a_ss + (total - a_ss) * (-k_sum * t).exp();
    assert!(
        (states[1][0].value() - a_exact).abs() < 1.0e-7,
        "A(0.7) = {}",
        states[1][0].value()
    );
}

#[test]
fn radical_concentration_approaches_bodenstein_when_initiation_is_slow() {
    // Compare the full mechanism with the quasi-steady radical [R] = sqrt(k_d[I]/k_t).
    // The measured ratio of the two approaches 1 as the initiation becomes slow.
    let k_t = 1.0e4;
    let i0 = 1.0;
    let m0 = 1.0e3;
    let mut departures = Vec::new();
    for &k_d in &[1.0e-1, 1.0e-2, 1.0e-3] {
        let mechanism = radical_chain(k_d, 1.0e2, k_t).expect("機構が正しい");
        // Probe while the initiator is still about e⁻² of its start (I decays on the 1/k_d scale).
        let t_probe = 2.0 / k_d;
        let times = [Time::new(0.0), Time::new(t_probe)];
        let initial = [
            Concentration::new(i0),
            Concentration::new(0.0),
            Concentration::new(m0),
            Concentration::new(0.0),
            Concentration::new(0.0),
        ];
        let states = mechanism
            .solve(
                Temperature::new(300.0),
                &initial,
                &times,
                &StepOptions::default(),
            )
            .expect("積分が収束する");
        let i_t = states[1][0].value();
        let r_num = states[1][1].value();
        let r_ss = bodenstein_radical(k_d, i_t, k_t);
        let rel = (r_num - r_ss).abs() / r_ss;
        departures.push(rel);
    }
    // The departure from Bodenstein shrinks as the initiation gets slower.
    assert!(
        departures[2] < departures[1] && departures[1] < departures[0],
        "{departures:?}"
    );
    assert!(
        departures[2] < 0.02,
        "slowest initiation departs by {:e}",
        departures[2]
    );
}

#[test]
fn chain_mechanism_conserves_the_element_totals() {
    let mechanism = radical_chain(1.0e-3, 1.0e2, 1.0e4).expect("機構が正しい");
    let initial = [
        Concentration::new(1.0),
        Concentration::new(0.0),
        Concentration::new(1.0e3),
        Concentration::new(0.0),
        Concentration::new(0.0),
    ];
    let times = [Time::new(0.0), Time::new(100.0)];
    let states = mechanism
        .solve(
            Temperature::new(300.0),
            &initial,
            &times,
            &StepOptions::default(),
        )
        .expect("積分が収束する");
    let s = &states[1];
    // X: 2 I + R + 2 D; Y: M + P.
    let x0 = 2.0;
    let x1 = 2.0 * s[0].value() + s[1].value() + 2.0 * s[4].value();
    let y0 = 1.0e3;
    let y1 = s[2].value() + s[3].value();
    assert!((x1 - x0).abs() / x0 < 1.0e-10, "X drift {}", x1 - x0);
    assert!((y1 - y0).abs() / y0 < 1.0e-10, "Y drift {}", y1 - y0);
}
