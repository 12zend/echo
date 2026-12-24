//! Solidifying crust: erfc conduction, Neumann's √t front, and the enthalpy budget.
//!
//! Reference values:
//! - erf at 0.5, 1, 2, 3 are the tabulated values (Abramowitz & Stegun, table 7.1).
//! - Neumann's front `s = 2λ√(κt)` with `√π λ e^{λ²} erf(λ) = St`, solved independently here by
//!   a different bracket and a Newton step, and compared with the solver's `λ = s / (2√(κt))`.
//! - With `L = 0` the column is pure conduction, and the exact solution is the erfc profile.
//!
//! Terms: PH-13-011

use echo_core::units::{Density, Length, Temperature, Time};
use echo_geo::volcanic::crust::{CrustColumn, CrustMaterial, erf, neumann_lambda, stefan_number};
use echo_geo::volcanic::{SpecificEnergy, SpecificHeat, ThermalConductivity};

/// Unit material: k = ρ = c_p = 1, so κ = 1 m² s⁻¹. `latent` sets the latent heat, `t_melt` the melt.
fn unit_material(latent: f64, t_melt: f64) -> CrustMaterial {
    CrustMaterial {
        conductivity: ThermalConductivity::new(1.0),
        density: Density::new(1.0),
        specific_heat: SpecificHeat::new(1.0),
        latent_heat: SpecificEnergy::new(latent),
        melt_temperature: Temperature::new(t_melt),
    }
}

#[test]
fn erf_matches_tabulated_values() {
    let table = [
        (0.5, 0.520_499_877_813_046_5),
        (1.0, 0.842_700_792_949_714_9),
        (2.0, 0.995_322_265_018_952_7),
        (3.0, 0.999_977_909_503_001_4),
    ];
    for (x, want) in table {
        assert!(
            (erf(x) - want).abs() < 1e-9,
            "erf({x}) = {} want {want}",
            erf(x)
        );
        assert!((erf(-x) + want).abs() < 1e-9);
    }
}

#[test]
fn neumann_lambda_agrees_with_an_independent_newton_solve() {
    // Independent check: Newton from λ = 0.5 on f(λ) = √π λ e^{λ²} erf(λ) − St (bisection in the crate).
    let st = 0.5;
    let lambda = neumann_lambda(st).unwrap();
    let f = |l: f64| std::f64::consts::PI.sqrt() * l * (l * l).exp() * erf(l) - st;
    let df = |l: f64| {
        let s = std::f64::consts::PI.sqrt();
        s * (l * l).exp() * erf(l) * (1.0 + 2.0 * l * l)
            + s * l * (l * l).exp() * 2.0 / std::f64::consts::PI.sqrt() * (-l * l).exp()
    };
    let mut x = 0.5_f64;
    for _ in 0..50 {
        x -= f(x) / df(x);
    }
    assert!((lambda - x).abs() < 1e-9, "bisection {lambda} newton {x}");
    assert!(f(lambda).abs() < 1e-9);
}

/// Runs the Neumann problem to the given times and returns `(t, λ_num, λ_exact)` for each.
fn neumann_run(cells: usize, depth: f64, times: &[f64]) -> Vec<(f64, f64, f64)> {
    let st = 0.5;
    let t_melt = 1.0;
    let t_surface = 0.0;
    // St = c_p (T_m − T_s) / L = 0.5 with c_p = 1 and ΔT = 1, so L = 2.
    let latent = 1.0 / st;
    let mat = unit_material(latent, t_melt);
    let stefan = stefan_number(&mat, Temperature::new(t_surface)).unwrap();
    assert!((stefan - st).abs() < 1e-14);
    let mut col = CrustColumn::new(
        mat,
        Length::new(depth),
        cells,
        Temperature::new(t_melt),
        Temperature::new(t_surface),
    )
    .unwrap();
    // Step 0.8 of the stability limit; the targets are whole numbers of steps.
    let dt = 0.8 * col.max_stable_step().value();
    let lambda_exact = neumann_lambda(st).unwrap();
    let mut out = Vec::new();
    for &target in times {
        // Step up to the absolute time `target`, not for an extra `target` units.
        let steps = ((target - col.time().value()) / dt).round() as usize;
        for _ in 0..steps {
            col.step(Time::new(dt)).unwrap();
        }
        let s = col.front_depth().value();
        let t = col.time().value();
        out.push((t, s / (2.0 * t.sqrt()), lambda_exact));
    }
    out
}

#[test]
fn neumann_front_follows_root_t_law_and_converges_at_first_order() {
    // Front error of the enthalpy method is first order in Δx (measured: 2.1 %, 1.4 %, 0.7 % for
    // Δx = 0.1, 0.05, 0.025 at t = 25). Here Δx = 0.1 and 0.05.
    let coarse = neumann_run(600, 60.0, &[25.0, 100.0]);
    let fine = neumann_run(1200, 60.0, &[25.0, 100.0]);
    for ((t, lam_c, lam_exact), (_, lam_f, _)) in coarse.iter().zip(fine.iter()) {
        let err_c = (lam_c - lam_exact).abs() / lam_exact;
        let err_f = (lam_f - lam_exact).abs() / lam_exact;
        println!("t {t:.1}: coarse rel error {err_c:.4e}, fine rel error {err_f:.4e}");
        assert!(
            err_f < err_c,
            "t {t}: refinement did not reduce the error ({err_c} -> {err_f})"
        );
        assert!(
            err_c / err_f > 1.3,
            "t {t}: order too low, ratio {}",
            err_c / err_f
        );
        assert!(err_f < 2.0e-2, "t {t}: fine rel error {err_f}");
    }
    // The √t law itself, independent of λ: s(100) / s(25) = √(100/25) = 2.
    let ratio = coarse[1].1 * 2.0 * 100f64.sqrt() / (coarse[0].1 * 2.0 * 25f64.sqrt());
    println!("s(100)/s(25) on the coarse grid: {ratio:.5} (exact 2)");
    assert!((ratio / 2.0 - 1.0).abs() < 1.0e-2 * 2.0);
}

#[test]
fn enthalpy_budget_closes_during_solidification() {
    let mat = unit_material(2.0, 1.0);
    let mut col = CrustColumn::new(
        mat,
        Length::new(60.0),
        600,
        Temperature::new(1.0),
        Temperature::new(0.0),
    )
    .unwrap();
    let dt = Time::new(col.max_stable_step().value() * 0.8);
    let e0 = col.stored_energy_per_area().value();
    for _ in 0..5000 {
        col.step(dt).unwrap();
    }
    let de = col.stored_energy_per_area().value() - e0;
    let net = col.net_boundary_energy_per_area().value();
    println!(
        "enthalpy budget: stored change {de:.12e}, net boundary {net:.12e}, rel {:.3e}",
        (de - net).abs() / net.abs()
    );
    // The surface is colder than the melt, so the net boundary energy is negative (heat leaves).
    assert!(net < 0.0, "heat must leave through the surface, net {net}");
    assert!(
        (de - net).abs() < 1e-9 * net.abs(),
        "stored change {de} vs boundary {net}"
    );
}

#[test]
fn pure_conduction_matches_erfc_profile() {
    // L = 0, so T = T_s + (T_0 − T_s) erf(x / (2√(κt))) for a semi-infinite column with κ = 1.
    let (t_surface, t0) = (0.0, 1.0);
    let mat = unit_material(0.0, 0.0);
    let depth = 20.0;
    let errs: Vec<f64> = [1000usize, 2000]
        .iter()
        .map(|&cells| {
            let mut col = CrustColumn::new(
                mat,
                Length::new(depth),
                cells,
                Temperature::new(t0),
                Temperature::new(t_surface),
            )
            .unwrap();
            let dt = col.max_stable_step().value() * 0.8;
            let t_end = 1.0;
            let steps = (t_end / dt).ceil() as usize;
            let dt_run = t_end / steps as f64;
            for _ in 0..steps {
                col.step(Time::new(dt_run)).unwrap();
            }
            let t = col.time().value();
            let dx = depth / cells as f64;
            let temps = col.temperatures();
            let mut worst = 0.0_f64;
            for &x in &[0.5, 1.0, 2.0] {
                let i = (x / dx - 0.5).round() as usize;
                let xc = (i as f64 + 0.5) * dx;
                let exact = t_surface + (t0 - t_surface) * erf(xc / (2.0 * t.sqrt()));
                worst = worst.max((temps[i].value() - exact).abs());
            }
            worst
        })
        .collect();
    println!(
        "erfc conduction max abs error (in K): dx=0.02 {:.3e}, dx=0.01 {:.3e}",
        errs[0], errs[1]
    );
    assert!(errs[0] < 2e-3, "coarse error {}", errs[0]);
    assert!(
        errs[1] < errs[0] / 2.0,
        "no convergence: {} -> {}",
        errs[0],
        errs[1]
    );
}

#[test]
fn unstable_step_is_rejected() {
    let mut col = CrustColumn::new(
        unit_material(0.0, 0.0),
        Length::new(1.0),
        10,
        Temperature::new(1.0),
        Temperature::new(0.0),
    )
    .unwrap();
    let too_big = Time::new(2.0 * col.max_stable_step().value());
    assert!(col.step(too_big).is_err());
}
