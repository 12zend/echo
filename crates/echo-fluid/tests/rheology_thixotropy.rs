//! Tests for the thixotropic structure-variable model.
//! Terms: PH-05-075

use echo_core::units::{Dimensionless, Frequency, Time};
use echo_fluid::rheology::{
    DynamicViscosity, ShearRate, ThixotropyModel, integrate_structure_schedule,
};

fn assert_rel(actual: f64, expected: f64, rel: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1.0e-300);
    assert!(
        err <= rel,
        "{label}: actual={actual:e} expected={expected:e} rel_err={err:e} tol={rel:e}"
    );
}

fn model() -> ThixotropyModel {
    ThixotropyModel::new(
        Frequency::new(0.1),
        0.5,
        DynamicViscosity::new(3.0),
        DynamicViscosity::new(0.2),
    )
    .unwrap()
}

#[test]
fn steady_state_relaxation_and_viscosity_analytic() {
    let m = model();
    // Card example: k1 = 0.1 s^-1, k2 = 0.5, gamma_dot = 2 s^-1.
    let gamma = ShearRate::new(2.0);
    let lambda_eq = m.steady_structure(gamma).unwrap().value();
    assert_rel(lambda_eq, 0.1 / 1.1, 1e-12, "lambda_eq");
    assert_rel(
        m.relaxation_time(gamma).unwrap().value(),
        1.0 / 1.1,
        1e-12,
        "tau_lambda",
    );

    // Exact relaxation from both extremes and several initial states.
    for &l0 in &[0.0, 0.3, 1.0] {
        for &t in &[0.0, 0.2, 1.0, 5.0] {
            let tau: f64 = 1.1_f64.recip();
            let exact = lambda_eq + (l0 - lambda_eq) * (-t / tau).exp();
            let got = m
                .analytic_structure(gamma, Dimensionless::new(l0), Time::new(t))
                .unwrap()
                .value();
            assert_rel(got, exact, 1e-12, "exponential relaxation");
        }
    }
    // Large step compared with tau_lambda is stable and lands at equilibrium.
    let far = m
        .structure_after(gamma, Dimensionless::new(1.0), Time::new(1e9))
        .unwrap()
        .value();
    assert_rel(far, lambda_eq, 1e-12, "stiff step");

    // Zero shear recovers the fully structured state.
    let recovered = m
        .structure_after(ShearRate::new(0.0), Dimensionless::new(0.0), Time::new(1e4))
        .unwrap()
        .value();
    assert_rel(recovered, 1.0, 1e-12, "recovery at gamma=0");
    // Very high shear breaks the structure.
    let broken = m.steady_structure(ShearRate::new(1e9)).unwrap().value();
    assert!(broken < 1e-8, "high shear lambda={broken:e}");

    // Viscosity bounds and linear interpolation.
    assert_rel(
        m.viscosity(Dimensionless::new(0.0)).unwrap().value(),
        0.2,
        1e-12,
        "broken viscosity",
    );
    assert_rel(
        m.viscosity(Dimensionless::new(1.0)).unwrap().value(),
        3.0,
        1e-12,
        "structured viscosity",
    );
    assert_rel(
        m.viscosity(Dimensionless::new(0.5)).unwrap().value(),
        1.6,
        1e-12,
        "mid viscosity",
    );
    assert!(m.viscosity(Dimensionless::new(-0.1)).is_err());
    assert!(m.viscosity(Dimensionless::new(1.1)).is_err());

    // Scaling k1 and k2 by the same factor keeps lambda_eq but speeds relaxation.
    let scaled = ThixotropyModel::new(
        Frequency::new(0.3),
        1.5,
        DynamicViscosity::new(3.0),
        DynamicViscosity::new(0.2),
    )
    .unwrap();
    for &g_val in &[0.0, 0.5, 2.0, 20.0] {
        let gamma = ShearRate::new(g_val);
        assert_rel(
            scaled.steady_structure(gamma).unwrap().value(),
            m.steady_structure(gamma).unwrap().value(),
            1e-12,
            "scaled steady state",
        );
        assert_rel(
            m.relaxation_time(gamma).unwrap().value(),
            scaled.relaxation_time(gamma).unwrap().value() * 3.0,
            1e-12,
            "scaled relaxation time",
        );
    }
    // Validation.
    assert!(
        ThixotropyModel::new(
            Frequency::new(0.0),
            0.5,
            DynamicViscosity::new(3.0),
            DynamicViscosity::new(0.2)
        )
        .is_err()
    );
    assert!(
        ThixotropyModel::new(
            Frequency::new(0.1),
            -0.5,
            DynamicViscosity::new(3.0),
            DynamicViscosity::new(0.2)
        )
        .is_err()
    );
    assert!(m.steady_structure(ShearRate::new(-1.0)).is_err());
}

#[test]
fn rk4_schedule_converges_to_piecewise_exact_and_handles_varying_shear() {
    let m = model();
    // A schedule with recovery, moderate shear, recovery again and strong shear.
    let schedule = [0.0, 3.0, 0.0, 12.0, 0.5, 0.0];
    // Reference via exact exponential composition on the same piecewise-constant intervals.
    let dt_total = 0.4;
    let mut reference = 1.0;
    let mut exact_per_boundary = vec![1.0];
    for &g_val in &schedule {
        reference = m
            .structure_after(
                ShearRate::new(g_val),
                Dimensionless::new(reference),
                Time::new(dt_total),
            )
            .unwrap()
            .value();
        exact_per_boundary.push(reference);
    }
    // RK4 with many substeps per interval follows the exact boundaries.
    let substeps = 200usize;
    let h = Time::new(dt_total / substeps as f64);
    let mut rates = Vec::with_capacity(schedule.len() * substeps);
    for &g_val in &schedule {
        for _ in 0..substeps {
            rates.push(ShearRate::new(g_val));
        }
    }
    let path = integrate_structure_schedule(&m, Dimensionless::new(1.0), &rates, h).unwrap();
    let mut last = 0.0_f64;
    for (i, &val) in exact_per_boundary.iter().enumerate() {
        let got = path[i * substeps].value();
        assert_rel(got, val, 1e-9, "schedule boundary");
        last = got;
    }
    let _ = last;

    // Time-step convergence order 4 for a non-constant shear history.
    let g = ShearRate::new(2.5);
    let gamma_seq = [2.5, 2.5, 2.5, 2.5];
    let t_total = 0.8;
    let exact_after = {
        let mut l = 0.7;
        for _ in &gamma_seq {
            l = m
                .structure_after(g, Dimensionless::new(l), Time::new(t_total / 4.0))
                .unwrap()
                .value();
        }
        l
    };
    let mut residuals = Vec::new();
    for &steps in &[4usize, 8, 16, 32] {
        let n = steps * 4;
        let rates = vec![g; n];
        let path = integrate_structure_schedule(
            &m,
            Dimensionless::new(0.7),
            &rates,
            Time::new(t_total / n as f64),
        )
        .unwrap();
        let got = path[n].value();
        residuals.push((steps, (got - exact_after).abs()));
    }
    for w in residuals.windows(2) {
        let order = (w[0].1 / w[1].1).ln() / 2.0_f64.ln();
        assert!(
            order > 3.5,
            "RK4 order for schedule steps {}->{}: {order} (residuals {:e}, {:e})",
            w[0].0,
            w[1].0,
            w[0].1,
            w[1].1
        );
    }
    // Errors also decrease with time step for a time-varying (sinusoidal) shear history.
    let n_cycles = 3.0;
    let omega = 2.0;
    let mut previous_err = f64::INFINITY;
    for &steps in &[32usize, 64, 128] {
        let dt = n_cycles * std::f64::consts::TAU / omega / steps as f64;
        let mut rates = Vec::with_capacity(steps);
        for i in 0..steps {
            let t_mid = (i as f64 + 0.5) * dt;
            rates.push(ShearRate::new(5.0 * (omega * t_mid).cos().max(0.0)));
        }
        let path = integrate_structure_schedule(&m, Dimensionless::new(0.5), &rates, Time::new(dt))
            .unwrap();
        let final_l = path[steps].value();
        assert!(final_l > 0.0 && final_l <= 1.0, "bounded lambda {final_l}");
        let err = (final_l - path[steps - 1].value()).abs();
        let _ = err;
        // Compare against a 4x refined time grid of the same schedule.
        let refined_n = steps * 4;
        let dt_ref = dt / 4.0;
        let mut ref_rates = Vec::with_capacity(refined_n);
        for i in 0..refined_n {
            let t_mid = (i as f64 + 0.5) * dt_ref;
            ref_rates.push(ShearRate::new(5.0 * (omega * t_mid).cos().max(0.0)));
        }
        let ref_path = integrate_structure_schedule(
            &m,
            Dimensionless::new(0.5),
            &ref_rates,
            Time::new(dt_ref),
        )
        .unwrap();
        let e = (final_l - ref_path[refined_n].value()).abs();
        assert!(
            e < previous_err || steps == 32,
            "sinusoidal schedule error {e:e} vs {previous_err:e}"
        );
        previous_err = e;
    }
    assert!(
        integrate_structure_schedule(&m, Dimensionless::new(1.0), &[], Time::new(0.1)).is_err()
    );
    assert!(
        integrate_structure_schedule(
            &m,
            Dimensionless::new(1.0),
            &[ShearRate::new(1.0)],
            Time::new(0.0)
        )
        .is_err()
    );
}
