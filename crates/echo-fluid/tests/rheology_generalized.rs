//! Tests for generalized Newtonian laws and tube/plane/inclined flows.
//! Terms: PH-05-072, PH-05-073, PH-05-074, PH-05-076

use echo_core::units::{Acceleration, Density, Dimensionless, Length};
use echo_fluid::rheology::generalized_newtonian::{FlowLaw, FlowRate, FlowRatePerWidth};
use echo_fluid::rheology::{
    Bingham, Carreau, Consistency, DynamicViscosity, HerschelBulkley, PowerLaw, PressureGradient,
    ShearRate, ShearStress, inclined_film_power_law, pipe_flow_bingham, pipe_flow_herschel_bulkley,
    pipe_flow_numeric, pipe_flow_power_law, pipe_flow_regularized_bingham, plane_flow_bingham,
    plane_flow_power_law, plug_radius, wall_shear_stress,
};

fn assert_rel(actual: f64, expected: f64, rel: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1.0e-300);
    assert!(
        err <= rel,
        "{label}: actual={actual:e} expected={expected:e} rel_err={err:e} tol={rel:e}"
    );
}

fn power_law(k: f64, n: f64) -> PowerLaw {
    PowerLaw::new(Consistency::new(k), n).expect("valid power law")
}

#[test]
fn power_law_and_carreau_scaling_and_limits() {
    // Card PH-05-072 L1 examples, independent arithmetic.
    let n05 = power_law(1.0, 0.5);
    assert_rel(
        n05.apparent_viscosity(ShearRate::new(1.0)).unwrap().value(),
        1.0,
        1e-12,
        "eta(1)",
    );
    assert_rel(
        n05.apparent_viscosity(ShearRate::new(100.0))
            .unwrap()
            .value(),
        0.1,
        1e-12,
        "100^(-1/2)",
    );
    let n15 = power_law(1.0, 1.5);
    assert_rel(
        n15.apparent_viscosity(ShearRate::new(100.0))
            .unwrap()
            .value(),
        10.0,
        1e-12,
        "100^(1/2)",
    );
    // Several exponents on both sides of n = 1: sign of the exponent must be right.
    for &n in &[0.4, 0.7, 1.0, 1.3, 1.6] {
        let law = power_law(2.5, n);
        for &gd in &[0.01, 0.5, 7.0, 250.0] {
            let eta = law.apparent_viscosity(ShearRate::new(gd)).unwrap().value();
            assert_rel(eta, 2.5 * gd.powf(n - 1.0), 1e-12, "apparent viscosity");
            let tau = law.shear_stress(ShearRate::new(gd)).unwrap().value();
            assert_rel(tau, eta * gd, 1e-12, "tau = eta gamma_dot");
            if n < 1.0 && gd > 1.0 {
                assert!(eta < 2.5, "n={n}: shear thinning must lower eta at high gd");
            } else if n < 1.0 && gd < 1.0 {
                assert!(eta > 2.5, "n={n}: shear thinning raises eta at low gd");
            } else if n > 1.0 && gd > 1.0 {
                assert!(
                    eta > 2.5,
                    "n={n}: shear thickening must raise eta at high gd"
                );
            } else if n > 1.0 && gd < 1.0 {
                assert!(eta < 2.5, "n={n}: shear thickening lowers eta at low gd");
            }
        }
    }
    // Zero-shear branch: finite for n >= 1, singular error for n < 1.
    assert!(
        power_law(1.0, 0.5)
            .apparent_viscosity(ShearRate::new(0.0))
            .is_err()
    );
    assert_eq!(
        power_law(1.0, 1.5)
            .apparent_viscosity(ShearRate::new(0.0))
            .unwrap()
            .value(),
        0.0
    );
    assert_eq!(
        power_law(1.7, 1.0)
            .apparent_viscosity(ShearRate::new(0.0))
            .unwrap()
            .value(),
        1.7
    );

    // Carreau limits and slope at a few n and lambda.
    for &n in &[0.3, 0.6, 1.0] {
        let eta0 = DynamicViscosity::new(4.0);
        let etainf = DynamicViscosity::new(0.25);
        let law = Carreau::new(eta0, etainf, echo_core::units::Time::new(0.5), n).unwrap();
        assert_rel(
            law.viscosity(ShearRate::new(0.0)).unwrap().value(),
            4.0,
            1e-12,
            "eta(0)",
        );
        let high = law.viscosity(ShearRate::new(1e40)).unwrap().value();
        if n == 1.0 {
            assert_rel(high, 4.0, 1e-12, "n=1 high shear");
        } else {
            assert_rel(high, 0.25, 1e-9, "eta(inf)");
        }
        if n == 1.0 {
            for &gd in &[0.0, 0.1, 10.0, 1e6] {
                assert_rel(
                    law.viscosity(ShearRate::new(gd)).unwrap().value(),
                    4.0,
                    1e-12,
                    "n=1 Carreau is constant",
                );
            }
        }
        // Power-law slope in the high-shear branch: d ln(eta)/d ln(gd) -> n - 1.
        // Use eta_inf = 0 so the asymptotic power-law term is not masked by the
        // constant infinite-shear viscosity plateau.
        if n != 1.0 {
            let asymptotic = Carreau::new(
                eta0,
                DynamicViscosity::new(0.0),
                echo_core::units::Time::new(0.5),
                n,
            )
            .unwrap();
            let g1 = 1e5;
            let g2 = 1e6;
            let e1 = asymptotic.viscosity(ShearRate::new(g1)).unwrap().value();
            let e2 = asymptotic.viscosity(ShearRate::new(g2)).unwrap().value();
            let slope = (e2 / e1).ln() / (g2 / g1).ln();
            // At lambda*gamma ~ 1e5 the asymptote is approached within O(1e-10).
            assert!(
                (slope - (n - 1.0)).abs() < 1e-6,
                "n={n}: Carreau slope {slope} vs {}",
                n - 1.0
            );
        }
        // Stress inversion round trip over several shear rates.
        for &gd in &[0.01, 0.5, 3.0, 50.0] {
            let tau = law.shear_stress(ShearRate::new(gd)).unwrap();
            let back = law.shear_rate_for_stress(tau).unwrap().value();
            assert_rel(back, gd, 1e-6, "Carreau inversion");
        }
    }

    // Herschel-Bulkley flow curve and exact rigid branch.
    let hb = HerschelBulkley::new(ShearStress::new(5.0), Consistency::new(2.0), 0.6).unwrap();
    assert_eq!(hb.shear_stress(ShearRate::new(0.0)).unwrap().value(), 5.0);
    assert_eq!(
        hb.shear_rate_for_stress(ShearStress::new(4.99))
            .unwrap()
            .value(),
        0.0
    );
    assert_eq!(
        hb.shear_rate_for_stress(ShearStress::new(5.0))
            .unwrap()
            .value(),
        0.0
    );
    let gd = hb
        .shear_rate_for_stress(ShearStress::new(5.0 + 2.0 * 3.0_f64.powf(0.6)))
        .unwrap()
        .value();
    assert_rel(gd, 3.0, 1e-12, "HB inverse");
    // Regularization approaches exact stress as the regularization time grows.
    let exact = hb.shear_stress(ShearRate::new(4.0)).unwrap().value();
    let mut prev = f64::INFINITY;
    for &m in &[0.01, 0.1, 1.0, 10.0, 100.0] {
        let reg = hb
            .regularized_stress(ShearRate::new(4.0), echo_core::units::Time::new(m))
            .unwrap()
            .value();
        let err = (reg - exact).abs();
        assert!(err <= prev, "m={m}: error {err:e} > previous {prev:e}");
        prev = err;
    }
    assert!(prev < 1e-3, "regularized error {prev:e}");

    // Carreau with eta_0 = eta_inf is Newtonian; the numerical pipe solver must
    // recover Hagen-Poiseuille for that limit.
    let carreau_newton = Carreau::new(
        DynamicViscosity::new(0.8),
        DynamicViscosity::new(0.8),
        echo_core::units::Time::new(0.5),
        0.6,
    )
    .unwrap();
    let gradient = PressureGradient::new(1200.0);
    let radius = Length::new(0.02);
    let q_num = pipe_flow_numeric(&FlowLaw::Carreau(carreau_newton), gradient, radius, 2048)
        .unwrap()
        .value();
    let q_hp = std::f64::consts::PI * 1200.0 * 0.02_f64.powi(4) / (8.0 * 0.8);
    assert_rel(q_num, q_hp, 5e-5, "Carreau Newtonian limit pipe flow");
}

#[test]
fn pipe_power_law_analytic_matches_numerical_solution_with_refinement() {
    let radius = Length::new(0.02);
    let gradient = PressureGradient::new(1200.0); // Pa/m
    for &n in &[0.4, 0.7, 1.0, 1.3, 1.6] {
        let law = power_law(0.8, n);
        let analytic = pipe_flow_power_law(&law, gradient, radius).unwrap().value();
        let flow_law = FlowLaw::PowerLaw(law);
        let mut errors = Vec::new();
        let mut prev_cells = 0usize;
        for &cells in &[32usize, 64, 128, 256] {
            let num = pipe_flow_numeric(&flow_law, gradient, radius, cells)
                .unwrap()
                .value();
            let err = (num - analytic).abs() / analytic.abs();
            errors.push((cells, err));
            if prev_cells > 0 {
                assert!(
                    err < errors[errors.len() - 2].1,
                    "error must fall with cells"
                );
            }
            prev_cells = cells;
        }
        let (c1, e1) = errors[0];
        let (c2, e2) = errors[2];
        let order = (e1 / e2).ln() / (c2 as f64 / c1 as f64).ln();
        assert!(
            order > 1.5,
            "n={n}: radial quadrature order {order} (errors {e1:e} -> {e2:e})"
        );
        assert!(
            errors.last().unwrap().1 < 2e-5,
            "n={n}: finest relative error {:e}",
            errors.last().unwrap().1
        );
    }
    // Scaling properties of the analytic power-law flow.
    let law = power_law(1.2, 0.6);
    let q = pipe_flow_power_law(&law, gradient, radius).unwrap().value();
    let q_r2 = pipe_flow_power_law(&law, gradient, Length::new(0.04))
        .unwrap()
        .value();
    let exponent = (3.0 * 0.6 + 1.0) / 0.6;
    assert_rel(q_r2 / q, 2.0_f64.powf(exponent), 1e-12, "Q ~ R^((3n+1)/n)");
    let q_g2 = pipe_flow_power_law(&law, PressureGradient::new(2400.0), radius)
        .unwrap()
        .value();
    assert_rel(q_g2 / q, 2.0_f64.powf(1.0 / 0.6), 1e-12, "Q ~ G^(1/n)");
    assert_eq!(
        pipe_flow_power_law(&law, PressureGradient::new(0.0), radius)
            .unwrap()
            .value(),
        0.0
    );
    // Invalid inputs are errors, not silent values.
    assert!(PowerLaw::new(Consistency::new(0.0), 0.5).is_err());
    assert!(PowerLaw::new(Consistency::new(1.0), 0.0).is_err());
    assert!(pipe_flow_power_law(&law, PressureGradient::new(-1.0), radius).is_err());
    assert!(pipe_flow_power_law(&law, gradient, Length::new(-0.01)).is_err());
    assert!(pipe_flow_numeric(&FlowLaw::PowerLaw(law), gradient, radius, 1).is_err());
}

#[test]
fn buckingham_reiner_and_yield_surface_position_and_threshold() {
    let radius = Length::new(0.05);
    let eta_p = DynamicViscosity::new(0.4);
    let gradient = PressureGradient::new(200.0);
    let tau_w = wall_shear_stress(gradient, radius).unwrap().value();
    assert_rel(tau_w, 200.0 * 0.05 / 2.0, 1e-12, "tau_w = G R / 2");

    // Card PH-05-076 L1: at tau_y / tau_w = 0.5 the bracket is 17/48.
    let bingham_half = Bingham::new(ShearStress::new(0.5 * tau_w), eta_p).unwrap();
    let q_half = pipe_flow_bingham(&bingham_half, gradient, radius).unwrap();
    let hp = 200.0 * radius.value().powi(4) / (8.0 * eta_p.value());
    assert_rel(
        q_half.value(),
        std::f64::consts::PI * hp * 17.0 / 48.0,
        1e-12,
        "Buckingham-Reiner bracket 17/48",
    );
    let rp = plug_radius(bingham_half.yield_stress, gradient, radius).unwrap();
    assert_rel(rp.value() / radius.value(), 0.5, 1e-12, "plug radius ratio");
    assert_rel(
        0.5 * gradient.value() * radius.value() / 2.0,
        0.5 * tau_w,
        1e-12,
        "identity",
    );

    // Vary tau_y / tau_w through the flowing range and at/above yield.
    let analytic_template = |ratio: f64| {
        let bracket = 1.0 - 4.0 / 3.0 * ratio + ratio.powi(4) / 3.0;
        std::f64::consts::PI * 200.0 * 0.05_f64.powi(4) / (8.0 * 0.4) * bracket
    };
    let mut previous = f64::INFINITY;
    for &ratio in &[0.1, 0.25, 0.5, 0.75, 0.95] {
        let bingham = Bingham::new(ShearStress::new(ratio * tau_w), eta_p).unwrap();
        let q = pipe_flow_bingham(&bingham, gradient, radius)
            .unwrap()
            .value();
        assert_rel(q, analytic_template(ratio), 1e-12, "B-R");
        assert!(q < previous, "flow decreases with yield stress");
        previous = q;
        let rp = plug_radius(bingham.yield_stress, gradient, radius)
            .unwrap()
            .value();
        assert_rel(rp / radius.value(), ratio, 1e-12, "r_p/R = tau_y/tau_w");
        // Numerical exact radial solver matches the analytic Bingham rate.
        let num =
            pipe_flow_herschel_bulkley(&bingham.as_herschel_bulkley(), gradient, radius, 2048)
                .unwrap();
        assert_rel(num.value(), q, 1e-4, "Bingham numeric vs B-R");
    }
    // Below/at the yield stress: zero flow, plug fills the pipe.
    for &g_val in &[0.0, 50.0, 2.0 * 4.0 / 0.05] {
        let bingham = Bingham::new(ShearStress::new(4.0), eta_p).unwrap();
        let q = pipe_flow_bingham(&bingham, PressureGradient::new(g_val), radius)
            .unwrap()
            .value();
        if 0.5 * g_val * radius.value() <= 4.0 {
            assert_eq!(q, 0.0, "G={g_val}: no flow below yield");
            let rp = plug_radius(bingham.yield_stress, PressureGradient::new(g_val), radius)
                .unwrap()
                .value();
            assert_eq!(rp, radius.value(), "G={g_val}: full plug");
        }
    }
    // tau_y -> 0 gives Hagen-Poiseuille.
    let newtonian = Bingham::new(ShearStress::new(0.0), eta_p).unwrap();
    let q_hp = pipe_flow_bingham(&newtonian, gradient, radius)
        .unwrap()
        .value();
    let q_pl = pipe_flow_power_law(&power_law(eta_p.value(), 1.0), gradient, radius)
        .unwrap()
        .value();
    assert_rel(q_hp, q_pl, 1e-12, "Bingham -> Poiseuille");

    // Regularization: error to exact falls as m increases.
    let bingham = Bingham::new(ShearStress::new(1.5), eta_p).unwrap();
    let exact = pipe_flow_bingham(&bingham, gradient, radius)
        .unwrap()
        .value();
    let mut errors = Vec::new();
    for &m in &[1.0, 10.0, 100.0, 1000.0] {
        let reg = pipe_flow_regularized_bingham(
            &bingham,
            echo_core::units::Time::new(m),
            gradient,
            radius,
            400,
        )
        .unwrap()
        .value();
        errors.push((m, (reg - exact).abs() / exact));
    }
    for pair in errors.windows(2) {
        assert!(
            pair[1].1 < pair[0].1,
            "regularization m={} -> {}: errors {:e} -> {:e}",
            pair[0].0,
            pair[1].0,
            pair[0].1,
            pair[1].1
        );
    }
    assert!(
        errors.last().unwrap().1 < 5e-3,
        "m=1000 relative error {:e}",
        errors.last().unwrap().1
    );
    // Error handling.
    assert!(Bingham::new(ShearStress::new(-1.0), eta_p).is_err());
    assert!(Bingham::new(ShearStress::new(1.0), DynamicViscosity::new(0.0)).is_err());
    assert!(
        pipe_flow_regularized_bingham(
            &bingham,
            echo_core::units::Time::new(-1.0),
            gradient,
            radius,
            100
        )
        .is_err()
    );
}

#[test]
fn plane_and_inclined_flows_match_independent_quadrature_and_scaling() {
    let gap = Length::new(0.01);
    let gradient = PressureGradient::new(500.0);
    for &n in &[0.45, 0.8, 1.0, 1.4] {
        let law = power_law(1.5, n);
        let q = plane_flow_power_law(&law, gradient, gap).unwrap().value();
        // Independent quadrature of u(y) = integral_y^h (G s / K)^(1/n) ds over half gap,
        // then q = 2 integral_0^h u(y) dy with Simpson.
        let h = 0.5 * gap.value();
        let gk = (gradient.value() / law.consistency.value()).powf(1.0 / n);
        let u = |y: f64| {
            let nf = n;
            nf / (nf + 1.0) * gk * (h.powf((nf + 1.0) / nf) - y.powf((nf + 1.0) / nf))
        };
        let m = 4000usize;
        let dy = h / m as f64;
        let mut sum = 0.0;
        for i in 0..=m {
            let y = i as f64 * dy;
            let w = if i == 0 || i == m {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += w * u(y);
        }
        let q_ref = 2.0 * sum * dy / 3.0;
        assert_rel(q, q_ref, 1e-6, "plane power-law vs quadrature");
    }
    // Newtonian limit n=1 recovers G H^3 / (12 mu) with mu = K.
    let law = power_law(0.9, 1.0);
    let q_n = plane_flow_power_law(&law, gradient, gap).unwrap().value();
    assert_rel(
        q_n,
        500.0 * gap.value().powi(3) / (12.0 * 0.9),
        1e-12,
        "plane Poiseuille",
    );

    // Plane Bingham analytic vs independent Simpson quadrature of its profile.
    for &ratio in &[0.2, 0.5, 0.8] {
        let bingham = Bingham::new(
            ShearStress::new(ratio * gradient.value() * 0.5 * gap.value()),
            DynamicViscosity::new(0.35),
        )
        .unwrap();
        let q = plane_flow_bingham(&bingham, gradient, gap).unwrap().value();
        let h = 0.5 * gap.value();
        let g = gradient.value();
        let eta = 0.35;
        let tau_y = ratio * g * h;
        let y_p = tau_y / g;
        let u_p = g * (h * h - y_p * y_p) / (2.0 * eta) - tau_y * (h - y_p) / eta;
        let m = 4000usize;
        let dy = h / m as f64;
        let mut sum = 0.0;
        for i in 0..=m {
            let y = i as f64 * dy;
            let w = if i == 0 || i == m {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let u = if y <= y_p {
                u_p
            } else {
                g * (h * h - y * y) / (2.0 * eta) - tau_y * (h - y) / eta
            };
            sum += w * u;
        }
        let q_ref = 2.0 * sum * dy / 3.0;
        assert_rel(q, q_ref, 1e-5, "plane Bingham vs quadrature");
    }
    // Below yield: no flow.
    let bingham = Bingham::new(ShearStress::new(10.0), DynamicViscosity::new(0.35)).unwrap();
    assert_eq!(
        plane_flow_bingham(&bingham, PressureGradient::new(500.0), gap)
            .unwrap()
            .value(),
        0.0
    );

    // Inclined plane power law: slope and Newtonian limit.
    let rho = Density::new(1000.0);
    let g = Acceleration::new(9.81);
    let theta = Dimensionless::new(30.0_f64.to_radians());
    let h = Length::new(2e-4);
    let law = power_law(1.1, 0.7);
    let q = inclined_film_power_law(&law, rho, g, theta, h)
        .unwrap()
        .value();
    let expected = 0.7 / (2.0 * 0.7 + 1.0)
        * (1000.0 * 9.81 * 30.0_f64.to_radians().sin() / 1.1).powf(1.0 / 0.7)
        * (2e-4_f64).powf((2.0 * 0.7 + 1.0) / 0.7);
    assert_rel(q, expected, 1e-12, "inclined film power law");
    let newton = inclined_film_power_law(&power_law(1.1, 1.0), rho, g, theta, h)
        .unwrap()
        .value();
    assert_rel(
        newton,
        1000.0 * 9.81 * 30.0_f64.to_radians().sin() * (2e-4_f64).powi(3) / (3.0 * 1.1),
        1e-12,
        "inclined Nusselt",
    );
    assert_eq!(
        inclined_film_power_law(&law, rho, g, Dimensionless::new(0.0), h)
            .unwrap()
            .value(),
        0.0
    );
    // A doubling of thickness scales as h^((2n+1)/n).
    let q2 = inclined_film_power_law(&law, rho, g, theta, Length::new(4e-4))
        .unwrap()
        .value();
    assert_rel(
        q2 / q,
        2.0_f64.powf((2.0 * 0.7 + 1.0) / 0.7),
        1e-12,
        "h scaling",
    );
    assert!(inclined_film_power_law(&law, rho, g, theta, Length::new(0.0)).is_err());
    assert!(inclined_film_power_law(&law, Density::new(0.0), g, theta, h).is_err());
    let _ = (FlowRate::new(0.0), FlowRatePerWidth::new(0.0));
}
