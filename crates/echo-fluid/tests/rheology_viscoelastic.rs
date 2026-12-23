//! Tests for Oldroyd-B viscoelastic responses, objectivity and die swell.
//! Terms: PH-05-077, PH-05-078

use echo_core::units::{Acceleration, Density, Dimensionless, Frequency, Length, Time, Velocity};
use echo_fluid::rheology::die_swell::{
    NEWTONIAN_CREEPING_SWELL_RATIO, NEWTONIAN_HIGH_REYNOLDS_SWELL_RATIO, die_swell_ratio,
    jet_velocity_for_ratio,
};
use echo_fluid::rheology::viscoelastic::{
    newtonian_free_surface_depression, weissenberg_climb_height,
};
use echo_fluid::rheology::{
    DynamicViscosity, OldroydB, ShearRate, ShearStress, SymmetricStress, VelocityGradient,
};

fn assert_rel(actual: f64, expected: f64, rel: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1.0e-300);
    assert!(
        err <= rel,
        "{label}: actual={actual:e} expected={expected:e} rel_err={err:e} tol={rel:e}"
    );
}

fn fluid(eta_s: f64, eta_p: f64, lambda: f64) -> OldroydB {
    OldroydB::new(
        DynamicViscosity::new(eta_s),
        DynamicViscosity::new(eta_p),
        Time::new(lambda),
    )
    .unwrap()
}

#[test]
fn steady_simple_shear_normal_stress_and_scaling() {
    // Card PH-05-077 L1: eta_p = 1, lambda = 0.5, gamma_dot = 10 -> N1 = 100 Pa.
    let f = fluid(0.4, 1.0, 0.5);
    let s = f.steady_simple_shear(ShearRate::new(10.0)).unwrap();
    assert_rel(
        s.first_normal_stress_difference.value(),
        100.0,
        1e-12,
        "N1 card",
    );
    assert_rel(s.polymer_shear.value(), 10.0, 1e-12, "polymer shear");
    assert_rel(
        s.total_shear.value(),
        14.0,
        1e-12,
        "total shear includes solvent",
    );
    assert_eq!(s.second_normal_stress_difference.value(), 0.0);

    // N1 proportional to gamma_dot^2 (check gamma_dot and 2*gamma_dot, and negative).
    let s2 = f.steady_simple_shear(ShearRate::new(20.0)).unwrap();
    assert_rel(
        s2.first_normal_stress_difference.value() / s.first_normal_stress_difference.value(),
        4.0,
        1e-12,
        "N1 ~ gamma_dot^2",
    );
    let sneg = f.steady_simple_shear(ShearRate::new(-10.0)).unwrap();
    assert_rel(
        sneg.first_normal_stress_difference.value(),
        s.first_normal_stress_difference.value(),
        1e-12,
        "N1 even in gamma_dot",
    );
    assert_rel(
        sneg.total_shear.value(),
        -s.total_shear.value(),
        1e-12,
        "shear odd",
    );

    // N1 proportional to lambda and eta_p, and zero in the Newtonian limit.
    for &(lam, eta_p, eta_s) in &[(0.2, 1.0, 0.0), (1.3, 2.0, 0.5), (0.0, 3.0, 0.8)] {
        let fl = fluid(eta_s, eta_p, lam);
        let st = fl.steady_simple_shear(ShearRate::new(3.0)).unwrap();
        assert_rel(
            st.first_normal_stress_difference.value(),
            2.0 * eta_p * lam * 9.0,
            1e-12,
            "N1 formula",
        );
        assert_rel(
            st.total_shear.value(),
            (eta_s + eta_p) * 3.0,
            1e-12,
            "Newtonian shear limit",
        );
    }
}

#[test]
fn startup_simple_shear_matches_rk4_and_converges() {
    let f = fluid(0.3, 1.2, 0.7);
    let gamma = 4.0;
    let grad = VelocityGradient::simple_shear(ShearRate::new(gamma));
    let t_end = 2.5;

    // Analytic card/derived values at several times.
    let s = f
        .startup_simple_shear(ShearRate::new(gamma), Time::new(t_end))
        .unwrap();
    let s0 = t_end / 0.7;
    let expected_shear = 1.2 * gamma * (1.0 - (-s0).exp());
    let expected_n1 = 2.0 * 1.2 * 0.7 * gamma * gamma * (1.0 - (1.0 + s0) * (-s0).exp());
    assert_rel(
        s.polymer_shear.value(),
        expected_shear,
        1e-12,
        "startup shear",
    );
    assert_rel(
        s.first_normal_stress_difference.value(),
        expected_n1,
        1e-12,
        "startup N1",
    );
    assert_rel(
        s.total_shear.value(),
        0.3 * gamma + expected_shear,
        1e-12,
        "startup total shear",
    );

    // RK4 integration of the constitutive equation converges to the analytic solution.
    let mut residuals = Vec::new();
    for &steps in &[20usize, 40, 80, 160] {
        let dt = Time::new(t_end / steps as f64);
        let mut stress = SymmetricStress::zero();
        for _ in 0..steps {
            stress = f.integrate_step(stress, &grad, dt).unwrap();
        }
        let exact = f
            .startup_simple_shear(ShearRate::new(gamma), Time::new(t_end))
            .unwrap();
        let err_shear = (stress.xy.value() - exact.polymer_shear.value()).abs();
        let err_n1 = ((stress.xx.value() - stress.yy.value())
            - exact.first_normal_stress_difference.value())
        .abs();
        assert!(
            err_shear / exact.polymer_shear.value() < 3e-5,
            "steps {steps}: shear rel {:e}",
            err_shear / exact.polymer_shear.value()
        );
        assert!(
            err_n1 / exact.first_normal_stress_difference.value() < 1e-4,
            "steps {steps}: N1 rel {:e}",
            err_n1 / exact.first_normal_stress_difference.value()
        );
        residuals.push((steps, err_n1));
    }
    for w in residuals.windows(2) {
        let order = (w[0].1 / w[1].1).ln() / 2.0_f64.ln();
        assert!(
            order > 3.7,
            "startup RK4 order {}->{}: {order} ({:e} -> {:e})",
            w[0].0,
            w[1].0,
            w[0].1,
            w[1].1
        );
    }

    // Varying relaxation times: slow and fast relaxation both converge.
    for &lam in &[0.15, 0.7, 2.5] {
        let fl = fluid(0.2, 0.9, lam);
        let dt = Time::new(0.02 * lam.min(1.0));
        let steps = ((2.0 * lam) / dt.value()).ceil() as usize;
        let mut stress = SymmetricStress::zero();
        for _ in 0..steps {
            stress = fl
                .integrate_step(stress, &grad, Time::new(2.0 * lam / steps as f64))
                .unwrap();
        }
        let exact = fl
            .startup_simple_shear(ShearRate::new(gamma), Time::new(2.0 * lam))
            .unwrap();
        assert_rel(
            stress.xy.value(),
            exact.polymer_shear.value(),
            5e-5,
            "startup varying lambda shear",
        );
        assert_rel(
            stress.xx.value() - stress.yy.value(),
            exact.first_normal_stress_difference.value(),
            5e-5,
            "startup varying lambda N1",
        );
    }

    // lambda = 0 gives the Newtonian limit instantaneously.
    let newton = fluid(0.5, 1.0, 0.0);
    let jump = newton
        .integrate_step(
            SymmetricStress::zero(),
            &VelocityGradient::simple_shear(ShearRate::new(5.0)),
            Time::new(0.1),
        )
        .unwrap();
    assert_rel(jump.xy.value(), 1.0 * 5.0, 1e-12, "lambda=0 polymer shear");
    assert_eq!(jump.xx.value(), 0.0);
    let total = newton.total_stress(jump, &VelocityGradient::simple_shear(ShearRate::new(5.0)));
    assert_rel(total.xy.value(), 1.5 * 5.0, 1e-12, "lambda=0 total shear");
    let stat_newton = newton
        .startup_simple_shear(ShearRate::new(5.0), Time::new(0.0))
        .unwrap();
    assert_rel(
        stat_newton.total_shear.value(),
        7.5,
        1e-12,
        "lambda=0 startup",
    );
    assert_eq!(stat_newton.first_normal_stress_difference.value(), 0.0);

    // Invalid inputs.
    assert!(
        f.startup_simple_shear(grad_component(grad), Time::new(-1.0))
            .is_err()
    );
    assert!(
        f.integrate_step(SymmetricStress::zero(), &grad, Time::new(0.0))
            .is_err()
    );
}

fn grad_component(g: VelocityGradient) -> ShearRate {
    ShearRate::new(g.per_second()[0][1])
}

#[test]
fn time_varying_shear_oscillatory_response() {
    // Small-amplitude oscillatory shear: gamma_dot(t) = g0 omega cos(omega t).
    // The exact polymer shear stress in steady periodic response is
    // tau_xy(t) = Re[ eta_p G0 / (1 + i lambda omega) e^{i omega t} ].
    let eta_s = 0.25;
    let eta_p = 1.5;
    let lambda = 0.4;
    let omega = 3.0;
    let g0 = 0.05;
    let f = fluid(eta_s, eta_p, lambda);
    let gamma_dot = |t: f64| g0 * omega * (omega * t).cos();
    let exact_periodic = |t: f64| {
        // Solve the linear ODE using the analytic periodic response in terms of gamma_dot:
        // T = eta_p * G / (1 + i lambda omega), G = g0 omega e^{i omega t};
        // tau = Re[T e^{i omega t}] = eta_p g0 omega / (1 + (lambda omega)^2) *
        //       (cos(omega t) + lambda omega sin(omega t)).
        let lw = lambda * omega;
        eta_p * g0 * omega / (1.0 + lw * lw) * ((omega * t).cos() + lw * (omega * t).sin())
    };

    // Start from the exact periodic value of tau_xy and zero other components.
    let mut stress = SymmetricStress::new(
        ShearStress::new(0.0),
        ShearStress::new(0.0),
        ShearStress::new(0.0),
        ShearStress::new(exact_periodic(0.0)),
        ShearStress::new(0.0),
        ShearStress::new(0.0),
    );
    let t_total = 4.0 * std::f64::consts::TAU / omega;
    let steps = 4000usize;
    let dt = t_total / steps as f64;
    let mut max_err = 0.0_f64;
    for i in 0..steps {
        let t_mid = (i as f64 + 0.5) * dt;
        // Sample the shear rate at the midpoint consistent with the analytic gamma_dot.
        let gd = gamma_dot(t_mid);
        let grad = VelocityGradient::simple_shear(ShearRate::new(gd));
        stress = f.integrate_step(stress, &grad, Time::new(dt)).unwrap();
        let t = (i + 1) as f64 * dt;
        let err = (stress.xy.value() - exact_periodic(t)).abs();
        max_err = max_err.max(err);
    }
    assert!(
        max_err < 2e-3,
        "oscillatory shear max stress error {max_err:e} (amplitude ~{})",
        eta_p * g0 * omega / (1.0 + (lambda * omega).powi(2))
    );

    // Time-step convergence on the same periodic response with a finer step.
    let mut previous = f64::INFINITY;
    for &n in &[500usize, 1000, 2000] {
        let dt = t_total / n as f64;
        let mut st = SymmetricStress::new(
            ShearStress::new(0.0),
            ShearStress::new(0.0),
            ShearStress::new(0.0),
            ShearStress::new(exact_periodic(0.0)),
            ShearStress::new(0.0),
            ShearStress::new(0.0),
        );
        let mut final_err: f64 = 0.0;
        for i in 0..n {
            let t_mid = (i as f64 + 0.5) * dt;
            let grad = VelocityGradient::simple_shear(ShearRate::new(gamma_dot(t_mid)));
            st = f.integrate_step(st, &grad, Time::new(dt)).unwrap();
            let t = (i + 1) as f64 * dt;
            final_err = final_err.max((st.xy.value() - exact_periodic(t)).abs());
        }
        if n > 500 {
            assert!(
                final_err < previous,
                "oscillatory dt convergence: {final_err:e} vs {previous:e}"
            );
        }
        previous = final_err;
    }
}

fn rotation_z(alpha: f64) -> [[f64; 3]; 3] {
    let c = alpha.cos();
    let s = alpha.sin();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

fn matmul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut sum = 0.0;
            for k in 0..3 {
                sum += a[i][k] * b[k][j];
            }
            out[i][j] = sum;
        }
    }
    out
}

fn transpose(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[j][i];
        }
    }
    out
}

#[test]
fn objectivity_under_rigid_rotation_with_time_varying_flow() {
    // Rotate both the velocity gradient and the stress by a fixed rotation Q.
    let f = fluid(0.2, 1.1, 0.6);
    let q = rotation_z(0.73);
    let qt = transpose(q);
    let transform_stress = |mat: [[f64; 3]; 3]| -> SymmetricStress {
        let rot = matmul(matmul(q, mat), qt);
        SymmetricStress::new(
            ShearStress::new(rot[0][0]),
            ShearStress::new(rot[1][1]),
            ShearStress::new(rot[2][2]),
            ShearStress::new(rot[0][1]),
            ShearStress::new(rot[0][2]),
            ShearStress::new(rot[1][2]),
        )
    };
    let stress_mat = |s: SymmetricStress| -> [[f64; 3]; 3] {
        [
            [s.xx.value(), s.xy.value(), s.xz.value()],
            [s.xy.value(), s.yy.value(), s.yz.value()],
            [s.xz.value(), s.yz.value(), s.zz.value()],
        ]
    };

    // Time-dependent planar flow: shear plus rotation (non-trivial L(t)).
    let base_matrix = |t: f64| -> [[f64; 3]; 3] {
        let g = 2.0 * (1.3 * t).cos() + 0.7;
        let w = 0.8 * (0.9 * t).sin() + 0.3;
        [[0.1, g - w, 0.0], [g + w, -0.1, 0.0], [0.0, 0.0, 0.0]]
    };
    let initial_mat = [[0.4, -0.2, 0.1], [-0.2, 0.7, 0.05], [0.1, 0.05, -0.3]];
    let initial_lab = SymmetricStress::new(
        ShearStress::new(initial_mat[0][0]),
        ShearStress::new(initial_mat[1][1]),
        ShearStress::new(initial_mat[2][2]),
        ShearStress::new(initial_mat[0][1]),
        ShearStress::new(initial_mat[0][2]),
        ShearStress::new(initial_mat[1][2]),
    );
    let initial_rot = transform_stress(initial_mat);
    let mut lab = initial_lab;
    let mut rot = initial_rot;
    let steps = 1000usize;
    let t_end = 2.0;
    let dt = t_end / steps as f64;
    for i in 0..steps {
        let t_mid = (i as f64 + 0.5) * dt;
        let l = base_matrix(t_mid);
        let l_rot = matmul(matmul(q, l), qt);
        let grad_lab = VelocityGradient::from_per_second(l).unwrap();
        let grad_rot = VelocityGradient::from_per_second(l_rot).unwrap();
        lab = f.integrate_step(lab, &grad_lab, Time::new(dt)).unwrap();
        rot = f.integrate_step(rot, &grad_rot, Time::new(dt)).unwrap();
    }
    let expected = transform_stress(stress_mat(lab));
    let scale = 1.0;
    for (name, a, b) in [
        ("xx", rot.xx.value(), expected.xx.value()),
        ("yy", rot.yy.value(), expected.yy.value()),
        ("zz", rot.zz.value(), expected.zz.value()),
        ("xy", rot.xy.value(), expected.xy.value()),
        ("xz", rot.xz.value(), expected.xz.value()),
        ("yz", rot.yz.value(), expected.yz.value()),
    ] {
        assert!(
            (a - b).abs() <= 1e-8 * scale,
            "objectivity {name}: rotated {a:e} vs Q tau Q^T {b:e}"
        );
    }
}

#[test]
fn uniaxial_extension_limit_and_trouton_ratio() {
    let eta_s = 0.3;
    let eta_p = 1.2;
    let lambda = 0.5;
    let f = fluid(eta_s, eta_p, lambda);

    // Trouton ratio 3 at zero rate, independent of lambda.
    let zero = f.steady_uniaxial_extension(ShearRate::new(0.0)).unwrap();
    assert_rel(
        zero.extensional_viscosity.value(),
        3.0 * (eta_s + eta_p),
        1e-12,
        "Trouton 3",
    );
    assert_eq!(zero.polymer_normal_difference.value(), 0.0);

    // General rate and exact formula.
    for &rate in &[-0.8_f64, -0.2, 0.1, 0.4, 0.9] {
        let st = f.steady_uniaxial_extension(ShearRate::new(rate)).unwrap();
        let denom = (1.0 - 2.0 * lambda * rate) * (1.0 + lambda * rate);
        let expected_poly = 3.0 * eta_p * rate / denom;
        assert_rel(
            st.polymer_normal_difference.value(),
            expected_poly,
            1e-12,
            "extensional polymer N1",
        );
        assert_rel(
            st.total_normal_difference.value(),
            3.0 * eta_s * rate + expected_poly,
            1e-12,
            "extensional total N1",
        );
        assert_rel(
            st.extensional_viscosity.value(),
            3.0 * eta_s + 3.0 * eta_p / denom,
            1e-12,
            "extensional viscosity",
        );
    }

    // Divergence at lambda * rate_dot = 1/2, and at the compression singular -1.
    for &rate in &[0.5 / lambda, 0.5001 / lambda, 1.0 / lambda, -1.0 / lambda] {
        assert!(
            f.steady_uniaxial_extension(ShearRate::new(rate)).is_err(),
            "rate {rate} must be rejected outside |lambda rate| range"
        );
    }
    // Approaching the limit from below makes the stress grow without bound.
    let near1 = f
        .steady_uniaxial_extension(ShearRate::new(0.49 / lambda))
        .unwrap()
        .polymer_normal_difference
        .value();
    let near2 = f
        .steady_uniaxial_extension(ShearRate::new(0.499 / lambda))
        .unwrap()
        .polymer_normal_difference
        .value();
    assert!(
        near2 > 5.0 * near1,
        "stress must diverge: {near1:e}, {near2:e}"
    );

    // Newtonian lambda = 0 limit: extensional viscosity 3*(eta_s+eta_p) at every rate.
    let newton = fluid(0.3, 1.2, 0.0);
    for &rate in &[-5.0, 0.1, 7.0] {
        let st = newton
            .steady_uniaxial_extension(ShearRate::new(rate))
            .unwrap();
        assert_rel(
            st.extensional_viscosity.value(),
            3.0 * (eta_s + eta_p),
            1e-12,
            "Newtonian extensional viscosity",
        );
    }
}

#[test]
fn climb_height_scale_depression_and_die_swell_kinematics() {
    // Order estimate h ~ N1/(rho g), dimensional scaling and sign.
    let h = weissenberg_climb_height(
        ShearStress::new(100.0),
        Density::new(1000.0),
        Acceleration::new(10.0),
    )
    .unwrap();
    assert_rel(h.value(), 0.01, 1e-12, "h = N1/(rho g)");
    let h2 = weissenberg_climb_height(
        ShearStress::new(200.0),
        Density::new(1000.0),
        Acceleration::new(10.0),
    )
    .unwrap();
    assert_rel(h2.value() / h.value(), 2.0, 1e-12, "linear in N1");
    let hneg = weissenberg_climb_height(
        ShearStress::new(-100.0),
        Density::new(1000.0),
        Acceleration::new(10.0),
    )
    .unwrap();
    assert_rel(hneg.value(), -0.01, 1e-12, "negative N1 depression");
    assert!(
        weissenberg_climb_height(
            ShearStress::new(100.0),
            Density::new(0.0),
            Acceleration::new(10.0)
        )
        .is_err()
    );

    let dip = newtonian_free_surface_depression(
        ShearRate::new(2.0),
        Length::new(0.05),
        Acceleration::new(9.81),
    )
    .unwrap();
    assert_rel(
        dip.value(),
        4.0 * 0.0025 / (2.0 * 9.81),
        1e-12,
        "rotating surface dip",
    );
    assert_eq!(
        newtonian_free_surface_depression(
            ShearRate::new(0.0),
            Length::new(0.05),
            Acceleration::new(9.81)
        )
        .unwrap()
        .value(),
        0.0
    );

    // Die swell card L1: v_die = 0.1, v_jet = 0.1/1.44 -> B = 1.2.
    let v_die = Velocity::new(0.1);
    let v_jet = Velocity::new(0.1 / 1.44);
    let ratio = die_swell_ratio(v_die, v_jet).unwrap();
    assert_rel(ratio.value(), 1.2, 1e-12, "B = sqrt(v_die/v_jet)");
    let back = jet_velocity_for_ratio(v_die, ratio).unwrap();
    assert_rel(
        back.value(),
        v_jet.value(),
        1e-12,
        "jet velocity round trip",
    );
    // B = 1 identity and volume conservation in the radius.
    let identity = die_swell_ratio(v_die, v_die).unwrap();
    assert_rel(identity.value(), 1.0, 1e-12, "B=1");
    let q_die = 0.01_f64.powi(2) * v_die.value();
    let q_jet = (1.2 * 0.01_f64).powi(2) * v_jet.value();
    assert_rel(q_jet / q_die, 1.0, 1e-12, "volume conservation");
    assert!(die_swell_ratio(Velocity::new(0.0), v_jet).is_err());
    assert!(die_swell_ratio(v_die, Velocity::new(-1.0)).is_err());
    assert!(jet_velocity_for_ratio(v_die, Dimensionless::new(0.0)).is_err());
    let _ = (
        NEWTONIAN_CREEPING_SWELL_RATIO,
        NEWTONIAN_HIGH_REYNOLDS_SWELL_RATIO,
        Frequency::new(0.0),
    );
}
