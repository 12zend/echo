//! Beam and buckling tests: Timoshenko finite elements against closed-form
//! deflections, the slender Euler–Bernoulli limit, shear correction, Euler
//! critical loads and an independent finite element buckling eigenvalue.
//!
//! Terms: PH-04-001, PH-04-012, PH-04-013

use core::f64::consts::PI;

use echo_continuum::elastic::{
    BeamSection, EndCondition, RECTANGULAR_SHEAR_CORRECTION, cantilever_euler_bernoulli_deflection,
    cantilever_timoshenko_deflection, euler_buckling_load, simply_supported_buckling_load,
    simply_supported_euler_bernoulli_deflection, simply_supported_timoshenko_deflection,
    solve_cantilever_beam, solve_simply_supported_beam,
};
use echo_core::units::{Force, Length, Pressure};

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

fn assert_rel(a: f64, b: f64, tol: f64, what: &str) {
    let e = rel_err(a, b);
    assert!(
        e <= tol,
        "{what}: actual {a:e}, expected {b:e}, rel err {e:e} > {tol:e}"
    );
}

fn section(e: f64, nu: f64, b: f64, h: f64) -> BeamSection {
    BeamSection::rectangular(Pressure::new(e), nu, Length::new(b), Length::new(h)).unwrap()
}

#[test]
fn timoshenko_cantilever_matches_closed_form_and_energy_balance() {
    let e = 200.0e9;
    let nu = 0.3;
    let b = 0.05;
    let h = 0.1;
    let l = 2.0;
    let f = 500.0;
    let sec = section(e, nu, b, h);
    let analytic = cantilever_timoshenko_deflection(&sec, Length::new(l), Force::new(f))
        .unwrap()
        .value();
    for elements in [1usize, 4, 8] {
        let sol = solve_cantilever_beam(&sec, Length::new(l), elements, Force::new(f)).unwrap();
        let tip = sol.deflection[elements].value();
        assert_rel(tip, analytic, 1e-12, "cantilever tip deflection");
        // Energy = ½ F δ and equals external work.
        assert_rel(
            sol.energy.value(),
            0.5 * f * analytic,
            1e-12,
            "cantilever energy",
        );
        assert_rel(
            sol.external_work.value(),
            0.5 * f * analytic,
            1e-12,
            "cantilever external work",
        );
        assert_rel(
            sol.energy.value(),
            sol.external_work.value(),
            1e-12,
            "energy/work",
        );
        // Deflection grows monotonically along the beam toward the tip.
        for i in 0..elements {
            assert!(sol.deflection[i + 1].value() > sol.deflection[i].value());
        }
    }
}

#[test]
fn timoshenko_simply_supported_midspan_matches_closed_form() {
    let e = 70.0e9;
    let nu = 0.33;
    let b = 0.08;
    let h = 0.12;
    let l = 3.0;
    let f = 800.0;
    let sec = section(e, nu, b, h);
    let analytic = simply_supported_timoshenko_deflection(&sec, Length::new(l), Force::new(f))
        .unwrap()
        .value();
    for elements in [2usize, 8, 16] {
        let sol =
            solve_simply_supported_beam(&sec, Length::new(l), elements, Force::new(f)).unwrap();
        let mid = elements / 2;
        let d_mid = sol.deflection[mid].value();
        assert_rel(d_mid, analytic, 1e-12, "simply supported midspan");
        assert_rel(sol.energy.value(), 0.5 * f * analytic, 1e-12, "energy");
        assert_rel(sol.external_work.value(), 0.5 * f * analytic, 1e-12, "work");
        // Ends have zero deflection, centre has maximum deflection.
        assert!(sol.deflection[0].value().abs() < 1e-14);
        assert!(sol.deflection[elements].value().abs() < 1e-14);
        #[allow(clippy::needless_range_loop)]
        for i in 1..elements {
            assert!(sol.deflection[i].value() <= d_mid + 1e-15);
        }
    }
}

#[test]
fn slender_limit_and_shear_correction() {
    let e = 200.0e9;
    let nu = 0.3;
    let f = 100.0;
    let b = 0.05;
    let h = 0.1;

    // Cantilever: δ_T / δ_EB = 1 + (1+ν) h² / (2 κ L²).
    let sec = section(e, nu, b, h);
    let kappa = RECTANGULAR_SHEAR_CORRECTION;
    let mut previous_ratio = f64::INFINITY;
    for ratio_lh in [2.0f64, 5.0, 10.0, 50.0, 100.0] {
        let l = ratio_lh * h;
        let eb = cantilever_euler_bernoulli_deflection(&sec, Length::new(l), Force::new(f))
            .unwrap()
            .value();
        let t = cantilever_timoshenko_deflection(&sec, Length::new(l), Force::new(f))
            .unwrap()
            .value();
        let expected_ratio = 1.0 + (1.0 + nu) * h * h / (2.0 * kappa * l * l);
        assert_rel(t / eb, expected_ratio, 1e-12, "cantilever shear ratio");
        assert!(t > eb);
        let frac = (t - eb) / t;
        assert!(frac < previous_ratio);
        previous_ratio = frac;
        if ratio_lh >= 100.0 {
            assert!(
                (t / eb - 1.0) < 1.0e-4,
                "cantilever should approach Euler-Bernoulli at L/h=100: ratio {}",
                t / eb
            );
        }
    }
    // At L/h = 2 shear contributes about 20% to a rectangular cantilever.
    let l_short = 2.0 * h;
    let eb = cantilever_euler_bernoulli_deflection(&sec, Length::new(l_short), Force::new(f))
        .unwrap()
        .value();
    let t = cantilever_timoshenko_deflection(&sec, Length::new(l_short), Force::new(f))
        .unwrap()
        .value();
    assert!(
        (t - eb) / t > 0.15,
        "short beam should show shear flexibility"
    );
    // Changing κ from 5/6 to 1 removes 1/5 of the shear term:
    // δ(5/6) − δ(1) = 0.2 F L / (G A).
    let sec_k1 = BeamSection::new(sec.young, sec.shear, sec.area, sec.second_moment, 1.0).unwrap();
    let t_k1 = cantilever_timoshenko_deflection(&sec_k1, Length::new(l_short), Force::new(f))
        .unwrap()
        .value();
    let g = e / (2.0 * (1.0 + nu));
    let expected_diff = 0.2 * f * l_short / (g * b * h);
    assert_rel(
        t - t_k1,
        expected_diff,
        1e-12,
        "shear correction difference",
    );
    let fe_k1 = solve_cantilever_beam(&sec_k1, Length::new(l_short), 4, Force::new(f)).unwrap();
    assert_rel(
        fe_k1.deflection[4].value(),
        t_k1,
        1e-12,
        "beam FE with kappa=1",
    );

    // Simply supported: δ_T / δ_EB = 1 + (1+ν) * 2 h² / (κ L²)? Derived:
    // shear contribution 2(1+ν) h² / (κ L²).
    for ratio_lh in [2.0f64, 10.0, 100.0] {
        let l = ratio_lh * h;
        let eb_s = simply_supported_euler_bernoulli_deflection(&sec, Length::new(l), Force::new(f))
            .unwrap()
            .value();
        let t_s = simply_supported_timoshenko_deflection(&sec, Length::new(l), Force::new(f))
            .unwrap()
            .value();
        let expected_ratio = 1.0 + 2.0 * (1.0 + nu) * h * h / (kappa * l * l);
        assert_rel(
            t_s / eb_s,
            expected_ratio,
            1e-12,
            "simply supported shear ratio",
        );
        if ratio_lh >= 100.0 {
            assert!(
                (t_s / eb_s - 1.0) < 5.0e-4,
                "simply supported slender limit"
            );
        }
    }
}

#[test]
fn euler_buckling_loads_and_effective_length_factors() {
    let sec = section(200.0e9, 0.3, 0.05, 0.1);
    let l = 2.0;
    let ei = sec.flexural_rigidity().value();
    let p_cr = PI * PI * ei / (l * l);
    let p_pinned = euler_buckling_load(&sec, Length::new(l), EndCondition::PinnedPinned)
        .unwrap()
        .value();
    assert_rel(p_pinned, p_cr, 1e-12, "pinned-pinned");
    let p_fixed_free = euler_buckling_load(&sec, Length::new(l), EndCondition::FixedFree)
        .unwrap()
        .value();
    assert_rel(p_fixed_free, p_cr / 4.0, 1e-12, "fixed-free");
    let p_fixed_fixed = euler_buckling_load(&sec, Length::new(l), EndCondition::FixedFixed)
        .unwrap()
        .value();
    assert_rel(p_fixed_fixed, 4.0 * p_cr, 1e-12, "fixed-fixed");
    let k_fp = EndCondition::FixedPinned.effective_length_factor();
    // The fixed-pinned factor is the root tan(K L) relation: tan(pi/K) = pi/K.
    let x = core::f64::consts::PI / k_fp;
    assert!((x.tan() - x).abs() < 1e-6, "fixed-pinned root tan(x)=x");
    assert!((k_fp - 0.699_155_78).abs() < 1e-6);
    let p_fixed_pinned = euler_buckling_load(&sec, Length::new(l), EndCondition::FixedPinned)
        .unwrap()
        .value();
    assert_rel(p_fixed_pinned, p_cr / (k_fp * k_fp), 1e-12, "fixed-pinned");
}

#[test]
fn discrete_buckling_eigenvalue_converges_to_euler_load() {
    let sec = section(200.0e9, 0.3, 0.05, 0.1);
    let l = 2.0;
    let analytic = euler_buckling_load(&sec, Length::new(l), EndCondition::PinnedPinned)
        .unwrap()
        .value();
    let mut errors = Vec::new();
    for n in [4usize, 8, 16] {
        let fe = simply_supported_buckling_load(&sec, Length::new(l), n)
            .unwrap()
            .value();
        let err = (fe - analytic) / analytic;
        errors.push(err);
        assert!(
            err > 0.0,
            "conforming FE eigenvalue should be an upper bound"
        );
        assert!(err < 0.05, "n={n}: buckling error {err}");
    }
    assert!(
        errors[1] < errors[0] / 4.0 && errors[2] < errors[1] / 4.0,
        "buckling eigenvalue should converge rapidly: {errors:?}"
    );
    assert!(errors[2] < 5.0e-4, "n=16 error {:e}", errors[2]);
}
