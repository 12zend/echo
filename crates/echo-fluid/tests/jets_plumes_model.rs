//! Model tests for T-0344 (jets, plumes, entrainment, Coanda, mixing, two-phase,
//! rarefied gas, aeroacoustics, forced convection).

use std::f64::consts::PI;

use echo_fluid::jets_plumes as jp;

fn rel(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol * expected.abs().max(1e-300)
}

#[test]
fn vortex_ring_card_values_and_limits() {
    let u = jp::vortex_ring_speed(0.01, 0.05, 0.005).unwrap();
    assert!(rel(u, 0.0658, 2e-3), "u={u}");
    let i = jp::vortex_ring_impulse(1.2, 0.01, 0.05).unwrap();
    assert!(rel(i, 9.4e-5, 5e-3), "I={i}");
    // Thin core limit grows logarithmically.
    let u1 = jp::vortex_ring_speed(0.01, 0.05, 0.005).unwrap();
    let u2 = jp::vortex_ring_speed(0.01, 0.05, 0.0005).unwrap();
    assert!(u2 > u1);
    // Growth obeys a^2 = a0^2 + 4 nu t.
    let a = jp::vortex_ring_core_radius(0.005, 1.5e-5, 2.0).unwrap();
    assert!(rel(a * a, 0.005_f64.powi(2) + 4.0 * 1.5e-5 * 2.0, 1e-14));
    // Non-thin ring with ln(8R/a) <= 1/4 is rejected.
    assert!(jp::vortex_ring_speed(0.01, 0.005, 0.05).is_err());
}

#[test]
fn jet_and_plume_conservation_and_similarity() {
    let rho = 1.204;
    let d = 0.02;
    let u0 = 10.0;
    let b0 = d / 2.0;
    let j = rho * PI * b0 * b0 * u0 * u0;
    let alpha = 0.083;
    let path = jp::integrate_jet(j, rho, alpha, 0.1, b0, 1.0, 100).unwrap();
    let last = path.last().copied().unwrap();
    let b_expected = b0 + 2.0 * alpha * 0.9;
    assert!(rel(last.half_width, b_expected, 1e-12));
    let drift = path
        .iter()
        .map(|p| (p.momentum_flux - j).abs() / j)
        .fold(0.0_f64, f64::max);
    assert!(drift < 1e-12, "drift={drift}");

    let beta = 6.0 / 5.0 * alpha;
    let c = (3.0 * 0.001 / (2.0 * PI * beta * beta)).cbrt();
    let plume = jp::integrate_plume(0.001, alpha, 0.2, 2.0, 400).unwrap();
    let pl = plume.last().copied().unwrap();
    assert!(rel(pl.half_width, beta * 2.0, 1e-5));
    assert!(rel(pl.speed, c * 2.0_f64.powf(-1.0 / 3.0), 1e-5));
    let bdrift = plume
        .iter()
        .map(|p| (p.buoyancy_flux - 0.001).abs() / 0.001)
        .fold(0.0_f64, f64::max);
    assert!(bdrift < 1e-7, "bdrift={bdrift}");
}

#[test]
fn coanda_pressure_and_invariant() {
    let rho = 998.0;
    let gamma = 0.1;
    let p_num = jp::free_vortex_pressure_integral(rho, gamma, 0.05, 0.10, 200).unwrap();
    let p_ana = jp::free_vortex_pressure_difference(rho, gamma, 0.05, 0.10).unwrap();
    assert!(rel(p_num, p_ana, 1e-9), "p_num={p_num} p_ana={p_ana}");
    assert!(p_ana > 0.0, "outer pressure must exceed inner pressure");
    let path = jp::coanda_trajectory(10.0, 0.008, 0.004, 0.08, 0.08, 1000).unwrap();
    assert!(path.last().unwrap().y < 0.004);
    let c = 0.5 * 0.08 * 0.08 * 10.0 * 10.0 * 0.008;
    let inv0 = -c / 0.004;
    let drift = path
        .iter()
        .filter(|p| p.y > 0.0004)
        .map(|p| (0.5 * p.normal_velocity.powi(2) - c / p.y - inv0).abs() / inv0.abs())
        .fold(0.0_f64, f64::max);
    assert!(drift < 1e-4, "drift={drift}");
}

#[test]
fn mixing_conserves_mass_and_grows_variance() {
    let n = 128;
    let l = 1.28e-3;
    let dx = l / n as f64;
    let x: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) * dx).collect();
    let sigma0 = 4.0e-5;
    let x0 = 0.5 * l;
    let c0: Vec<f64> = x
        .iter()
        .map(|&xi| (-0.5 * ((xi - x0) / sigma0).powi(2)).exp())
        .collect();
    let dt = 5e-4;
    let steps = 2000;
    let d = 1.0e-9;
    let u = 1.0e-4;
    let c1 = jp::advect_diffuse_periodic(&c0, dx, dt, d, u, steps).unwrap();
    let sum = |c: &[f64]| c.iter().sum::<f64>() * dx;
    assert!(rel(sum(&c1), sum(&c0), 1e-12));
    let mean =
        |c: &[f64]| c.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>() / c.iter().sum::<f64>();
    let var = |c: &[f64]| {
        let m = mean(c);
        c.iter()
            .zip(&x)
            .map(|(a, b)| a * (b - m).powi(2))
            .sum::<f64>()
            / c.iter().sum::<f64>()
    };
    assert!(rel(mean(&c1) - mean(&c0), u * dt * steps as f64, 2e-2));
    assert!(rel(
        var(&c1),
        sigma0 * sigma0 + 2.0 * d * dt * steps as f64,
        2e-2
    ));
    assert!(jp::advect_diffuse_periodic(&c0, dx, 1.0, d, u, 1).is_err());
}

#[test]
fn two_phase_and_forced_convection_card_examples() {
    let alpha = jp::drift_flux_void_fraction(0.1, 1.0, 1.2, 0.25).unwrap();
    assert!(rel(alpha, 0.06897, 1e-4), "alpha={alpha}");
    let rho = jp::mixture_density(alpha, 998.2, 1.2).unwrap();
    assert!(rel(rho, 929.4, 1e-4), "rho={rho}");
    assert!(rel(
        jp::homogeneous_void_fraction(0.1, 0.5).unwrap(),
        0.2,
        1e-14
    ));
    assert!(jp::drift_flux_void_fraction(2.0, 1.0, 1.0, 0.0).is_err());
    assert!(jp::mixture_density(0.0, 998.2, 1.2).unwrap() == 998.2);
    assert!(jp::mixture_density(1.0, 998.2, 1.2).unwrap() == 1.2);

    let nu = jp::dittus_boelter_nusselt(1.0e5, 0.7, true).unwrap();
    assert!(rel(nu, 199.4, 2e-3), "Nu={nu}");
    let nucb = jp::churchill_bernstein_nusselt(1.0e4, 0.7).unwrap();
    assert!(rel(nucb, 53.32, 1e-3), "Nu_cb={nucb}");
    assert!(jp::dittus_boelter_nusselt(5e3, 0.7, true).is_err());
    let h = jp::heat_transfer_coefficient(100.0, 0.0262, 0.05, 2.0).unwrap();
    assert!(rel(h, 2.0 * 100.0 * 0.0262 / 0.05, 1e-14));
    let q = jp::newton_cooling_flux(h, 40.0, 20.0).unwrap();
    assert!(rel(q / h, 20.0, 1e-14));
}

#[test]
fn rarefied_gas_card_values_and_regimes() {
    const KB: f64 = 1.380_649e-23;
    let lambda = jp::mean_free_path(KB, 293.15, 101_325.0, 3.7e-10).unwrap();
    assert!(rel(lambda, 6.57e-8, 1e-3), "lambda={lambda}");
    let cbar = jp::mean_thermal_speed(KB, 293.15, 4.81e-26).unwrap();
    assert!(rel(cbar, 462.9, 1e-3), "cbar={cbar}");
    let knp = jp::particle_knudsen(lambda, 1.0e-6).unwrap();
    let c = jp::cunningham_correction(knp).unwrap();
    assert!(rel(c, 1.08, 3e-3), "C={c}");
    assert_eq!(jp::rarefaction_regime(0.001).unwrap().code(), 0.0);
    assert_eq!(jp::rarefaction_regime(0.05).unwrap().code(), 1.0);
    assert_eq!(jp::rarefaction_regime(1.0).unwrap().code(), 2.0);
    assert_eq!(jp::rarefaction_regime(20.0).unwrap().code(), 3.0);
    assert!(rel(
        jp::maxwell_slip(lambda, 100.0, 1.0, 1.0).unwrap(),
        lambda * 100.0,
        1e-14
    ));
    assert!(jp::maxwell_slip(lambda, 100.0, 0.0, 1.0).is_err());
}

#[test]
fn aeroacoustic_scalings_and_frequency() {
    let f = jp::strouhal_frequency(0.2, 10.0, 0.01).unwrap();
    assert!(rel(f, 200.0, 1e-14));
    let u = 10.0;
    let w1 = jp::lighthill_power_per_k(1.204, u, 0.01, 343.0).unwrap();
    let w2 = jp::lighthill_power_per_k(1.204, 2.0 * u, 0.01, 343.0).unwrap();
    assert!(rel(w2 / w1, 256.0, 1e-12));
    let d1 = jp::curle_power_per_k(1.204, u, 0.01, 343.0).unwrap();
    let d2 = jp::curle_power_per_k(1.204, 2.0 * u, 0.01, 343.0).unwrap();
    assert!(rel(d2 / d1, 64.0, 1e-12));
    assert!(rel(d1 / w1, 343.0_f64 * 343.0 / 100.0, 1e-12));
    assert!(rel(
        jp::dipole_to_quadrupole_ratio(343.0, u).unwrap(),
        343.0_f64 * 343.0 / 100.0,
        1e-12
    ));
}
