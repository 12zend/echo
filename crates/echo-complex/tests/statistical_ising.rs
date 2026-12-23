//! Acceptance tests for 2D Ising (Wolff) against the Onsager–Yang solution.
//!
//! The exact magnetization and internal energy are evaluated from the
//! Onsager–Yang formulas, which are independent of the Monte Carlo code:
//! `m = [1 − sinh(2βJ)^{−4}]^{1/8}` and
//! `u = −J coth(2βJ)[1 + (2/π)(2 tanh²(2βJ) − 1) K(k)]`.

use echo_complex::statistical::critical::{
    BOLTZMANN_CONSTANT, critical_temperature_reduced, onsager_energy_per_site,
    onsager_yang_magnetization, wolff_ising_2d,
};
use echo_core::units::{Energy, Temperature};

fn coupling_per_kelvin() -> Energy {
    Energy::new(BOLTZMANN_CONSTANT)
}

#[test]
fn onsager_energy_matches_known_limits() {
    let j = coupling_per_kelvin();
    // T → 0: every bond is satisfied, u = −2J.
    let e_low = onsager_energy_per_site(j, Temperature::new(0.5))
        .unwrap()
        .value();
    assert!((e_low + 2.0 * j.value()).abs() < 1e-9, "T=0.5: u={e_low}");
    // Critical point: u_c = −√2 J (Onsager 1944).
    let tc = critical_temperature_reduced().into_scalar();
    let e_c = onsager_energy_per_site(j, Temperature::new(tc))
        .unwrap()
        .value();
    assert!(
        (e_c + std::f64::consts::SQRT_2 * j.value()).abs() < 1e-9,
        "T_c: u={e_c}"
    );
    // High temperature: u ≈ −2J²/(k_B T) = −2J/T (J=k_B here).
    let t_high = 100.0;
    let e_high = onsager_energy_per_site(j, Temperature::new(t_high))
        .unwrap()
        .value();
    let expected = -2.0 * j.value() / t_high;
    let rel = (e_high - expected).abs() / expected.abs();
    assert!(rel < 0.02, "high-T expansion: {e_high} vs {expected}");
}

#[test]
fn wolff_magnetization_and_energy_match_onsager_yang_at_three_temperatures() {
    let j = coupling_per_kelvin();
    let l = 48_usize;
    let warmup = 1200_usize;
    let sweeps = 4000_usize;
    let temperatures = [1.8_f64, 2.0, 2.2];
    for (index, &t) in temperatures.iter().enumerate() {
        let temp = Temperature::new(t);
        let exact_m = onsager_yang_magnetization(j, temp).unwrap().value();
        let exact_u = onsager_energy_per_site(j, temp).unwrap().value();
        let obs = wolff_ising_2d(l, j, temp, warmup, sweeps, 100 + index as u64).unwrap();
        let m_sim = obs.abs_magnetization.into_scalar();
        let m_err = obs.abs_magnetization_stderr.into_scalar();
        let u_sim = obs.energy_per_site.value() / j.value();
        let u_err = obs.energy_stderr.value() / j.value();
        let exact_u = exact_u / j.value();
        println!(
            "T={t:.2}: m_sim={m_sim:.4}±{m_err:.4} exact={exact_m:.4}; u/J sim={u_sim:.4}±{u_err:.4} exact={exact_u:.4}"
        );
        assert!(
            (m_sim - exact_m).abs() <= (0.01 * exact_m).max(4.0 * m_err),
            "T={t}: m_sim={m_sim} exact={exact_m} err={m_err}"
        );
        assert!(
            (u_sim - exact_u).abs() <= (0.01 * exact_u.abs()).max(4.0 * u_err),
            "T={t}: u/J sim={u_sim} exact={exact_u} err={u_err}"
        );
    }
    // Above T_c the spontaneous magnetization vanishes.
    let above = onsager_yang_magnetization(j, Temperature::new(2.5)).unwrap();
    assert_eq!(above.into_scalar(), 0.0);
}
