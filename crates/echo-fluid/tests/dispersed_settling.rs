//! T-0216: bubble rise, particle settling and dimensionless numbers.
//! Terms: PH-05-082, PH-05-083

use std::f64::consts::PI;

use echo_core::units::{Acceleration, Density, Dimensionless, Length, Velocity};
use echo_fluid::dispersed::DynamicViscosity;
use echo_fluid::dispersed::terminal_velocity::{
    BubbleInterface, bond_number, bubble_terminal_velocity, eotvos_number,
    hadamard_rybczynski_velocity, morton_number, reynolds_number, rigid_sphere_rise_velocity,
    schiller_naumann_drag_coefficient, schiller_naumann_terminal_velocity,
    stokes_settling_velocity, weber_number,
};

fn assert_rel(actual: f64, expected: f64, rel: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1.0e-300);
    assert!(
        err <= rel,
        "{label}: actual={actual:e} expected={expected:e} rel_err={err:e} tol={rel:e}"
    );
}

#[test]
fn hadamard_rybczynski_limits_match_stokes_and_clean_bubble() {
    let r = Length::new(20.0e-6);
    let drho = Density::new(997.0);
    let g = Acceleration::new(9.81);
    let mu_l = DynamicViscosity::new(1.0e-3);
    let rho_l = 998.0;

    // Clean limit mu_g -> 0: v = (1/3) drho g r^2 / mu_l.
    let v_clean = hadamard_rybczynski_velocity(r, drho, g, mu_l, DynamicViscosity::new(0.0))
        .expect("clean bubble");
    let expected_clean = 997.0 * 9.81 * (20.0e-6_f64).powi(2) / (3.0 * 1.0e-3);
    assert_rel(v_clean.value(), expected_clean, 1.0e-12, "clean limit");
    assert_rel(v_clean.value(), 1.304e-3, 1.0e-3, "card value 1.304e-3");

    // Rigid limit mu_g -> infinity: Stokes rigid-sphere value (2/9).
    let v_rigid = rigid_sphere_rise_velocity(r, drho, g, mu_l).expect("rigid sphere");
    assert_rel(
        v_rigid.value(),
        (2.0 / 9.0) * 997.0 * 9.81 * (20.0e-6_f64).powi(2) / 1.0e-3,
        1.0e-12,
        "rigid limit",
    );
    let v_high_mu_g = hadamard_rybczynski_velocity(r, drho, g, mu_l, DynamicViscosity::new(1.0e9))
        .expect("high gas viscosity");
    assert_rel(
        v_high_mu_g.value(),
        v_rigid.value(),
        1.0e-12,
        "mu_g -> infinity limit",
    );
    eprintln!(
        "HR high-mu_g vs Stokes relative difference: {:.3e}",
        (v_high_mu_g.value() - v_rigid.value()).abs() / v_rigid.value()
    );

    // Clean / rigid = 1.5.
    assert_rel(
        v_clean.value() / v_rigid.value(),
        1.5,
        1.0e-12,
        "1.5 factor",
    );

    // Interface selection.
    let v_contaminated = bubble_terminal_velocity(
        r,
        Density::new(998.2),
        Density::new(1.2),
        g,
        mu_l,
        DynamicViscosity::new(0.0),
        BubbleInterface::Contaminated,
    )
    .expect("contaminated");
    // Schiller–Naumann lowers the rigid-sphere speed by 0.15 Re^0.687, 1.5 % at this Re.
    let re = 998.2 * v_contaminated.value() * 2.0 * r.value() / mu_l.value();
    assert_rel(
        v_contaminated.value(),
        v_rigid.value() / (1.0 + 0.15 * re.powf(0.687)),
        1.0e-3,
        "contaminated interface",
    );
    let v_clean_selected = bubble_terminal_velocity(
        r,
        Density::new(998.2),
        Density::new(1.2),
        g,
        mu_l,
        DynamicViscosity::new(1.8e-5),
        BubbleInterface::Clean,
    )
    .expect("clean interface");
    let ratio = (1.0e-3 + 1.8e-5) / (2.0e-3 + 3.0 * 1.8e-5);
    let expected_hr = (2.0 / 3.0) * 997.0 * 9.81 * (20.0e-6_f64).powi(2) / 1.0e-3 * ratio;
    assert_rel(
        v_clean_selected.value(),
        expected_hr,
        1.0e-12,
        "clean interface with air viscosity",
    );

    // Non-degenerate viscosity ratios: HR lies between the rigid and clean limits.
    for mu_g in [1.0e-6, 1.0e-4, 1.0e-2, 1.0e2] {
        let v = hadamard_rybczynski_velocity(r, drho, g, mu_l, DynamicViscosity::new(mu_g))
            .expect("intermediate viscosity");
        assert!(v.value() > v_rigid.value());
        assert!(v.value() < v_clean.value());
    }

    // Re scales as r^3 in the clean Stokes regime (card verification arrangement).
    let r1 = Length::new(10.0e-6);
    let r2 = Length::new(20.0e-6);
    let r3 = Length::new(30.0e-6);
    let v1 = hadamard_rybczynski_velocity(r1, drho, g, mu_l, DynamicViscosity::new(0.0))
        .expect("r1")
        .value();
    let v2 = hadamard_rybczynski_velocity(r2, drho, g, mu_l, DynamicViscosity::new(0.0))
        .expect("r2")
        .value();
    let v3 = hadamard_rybczynski_velocity(r3, drho, g, mu_l, DynamicViscosity::new(0.0))
        .expect("r3")
        .value();
    let re = |r: f64, v: f64| rho_l * v * (2.0 * r) / 1.0e-3;
    let re1 = re(10.0e-6, v1);
    let re2 = re(20.0e-6, v2);
    let re3 = re(30.0e-6, v3);
    assert_rel(re2 / re1, 8.0, 1.0e-12, "Re ratio 20/10 um");
    assert_rel(re3 / re1, 27.0, 1.0e-12, "Re ratio 30/10 um");
    assert_rel(re2, 0.052, 1.0e-2, "card Re 0.052");

    // Invalid inputs are rejected.
    assert!(
        hadamard_rybczynski_velocity(Length::new(0.0), drho, g, mu_l, DynamicViscosity::new(0.0))
            .is_err()
    );
    assert!(hadamard_rybczynski_velocity(r, drho, g, mu_l, DynamicViscosity::new(-1.0)).is_err());
    assert!(rigid_sphere_rise_velocity(r, drho, Acceleration::new(0.0), mu_l).is_err());
}

#[test]
fn particle_stokes_examples_water_and_air() {
    let g = Acceleration::new(9.81);
    let d = Length::new(10.0e-6);
    let quartz = Density::new(2650.0);

    // Quartz in water at 20 C.
    let v_water = stokes_settling_velocity(
        quartz,
        Density::new(998.0),
        g,
        d,
        DynamicViscosity::new(1.0e-3),
    )
    .expect("water settling");
    let expected_water = (2650.0 - 998.0) * 9.81 * (10.0e-6_f64).powi(2) / (18.0 * 1.0e-3);
    assert_rel(
        v_water.value(),
        expected_water,
        1.0e-12,
        "water Stokes formula",
    );
    assert_rel(v_water.value(), 9.00e-5, 1.0e-3, "card water value");
    let re_water = reynolds_number(
        Density::new(998.0),
        v_water,
        d,
        DynamicViscosity::new(1.0e-3),
    )
    .expect("water Re");
    assert_rel(re_water.value(), 9.0e-4, 5.0e-3, "card water Re rounding");

    // Quartz in air at 20 C.
    let v_air = stokes_settling_velocity(
        quartz,
        Density::new(1.2),
        g,
        d,
        DynamicViscosity::new(1.8e-5),
    )
    .expect("air settling");
    let expected_air = (2650.0 - 1.2) * 9.81 * (10.0e-6_f64).powi(2) / (18.0 * 1.8e-5);
    assert_rel(v_air.value(), expected_air, 1.0e-12, "air Stokes formula");
    assert_rel(v_air.value(), 8.0e-3, 1.0e-2, "card air value");
    let re_air = reynolds_number(Density::new(1.2), v_air, d, DynamicViscosity::new(1.8e-5))
        .expect("air Re");
    assert_rel(re_air.value(), 5.3e-3, 1.0e-2, "card air Re");

    // Equal densities give zero speed; lighter particles rise (negative signed speed).
    let zero = stokes_settling_velocity(
        Density::new(998.0),
        Density::new(998.0),
        g,
        d,
        DynamicViscosity::new(1.0e-3),
    )
    .expect("equal density");
    assert!(zero.value().abs() <= 1.0e-30);
    let rising = stokes_settling_velocity(
        Density::new(1.2),
        Density::new(998.0),
        g,
        d,
        DynamicViscosity::new(1.0e-3),
    )
    .expect("rising particle");
    let falling_swapped = stokes_settling_velocity(
        Density::new(998.0),
        Density::new(1.2),
        g,
        d,
        DynamicViscosity::new(1.0e-3),
    )
    .expect("falling particle");
    assert_rel(
        rising.value(),
        -falling_swapped.value(),
        1.0e-12,
        "antisymmetry",
    );

    assert!(
        stokes_settling_velocity(
            quartz,
            Density::new(998.0),
            g,
            Length::new(-1.0e-6),
            DynamicViscosity::new(1.0e-3)
        )
        .is_err()
    );
}

#[test]
fn schiller_naumann_converges_to_stokes_at_low_reynolds() {
    let quartz = Density::new(2650.0);
    let water = Density::new(998.0);
    let g = Acceleration::new(9.81);
    let mu = DynamicViscosity::new(1.0e-3);

    // At 10 nm the particle Reynolds number is ~1e-15; the correction Re^0.687 is < 1e-10.
    let d = Length::new(1.0e-8);
    let v_stokes = stokes_settling_velocity(quartz, water, g, d, mu)
        .expect("stokes")
        .value();
    let v_sn = schiller_naumann_terminal_velocity(quartz, water, g, d, mu)
        .expect("Schiller-Naumann")
        .value();
    assert_rel(v_sn, v_stokes, 1.0e-9, "low-Re limit");

    // At 10 um Re is ~9e-4 and the correction is about 0.12 %.
    let d10 = Length::new(10.0e-6);
    let v_stokes_10 = stokes_settling_velocity(quartz, water, g, d10, mu)
        .expect("stokes 10 um")
        .value();
    let v_sn_10 = schiller_naumann_terminal_velocity(quartz, water, g, d10, mu)
        .expect("SN 10 um")
        .value();
    let reduction = 1.0 - v_sn_10 / v_stokes_10;
    assert!(
        reduction > 5.0e-4 && reduction < 3.0e-3,
        "correction at 10 um: {reduction:e}"
    );

    // Equal density gives zero for every diameter; negative delta_rho gives the opposite sign.
    let zero = schiller_naumann_terminal_velocity(water, water, g, d10, mu).expect("zero delta");
    assert!(zero.value() == 0.0);
    let light = schiller_naumann_terminal_velocity(Density::new(0.2), water, g, d10, mu)
        .expect("light particle");
    let heavy = schiller_naumann_terminal_velocity(Density::new(1995.8), water, g, d10, mu)
        .expect("heavy particle");
    assert_rel(light.value(), -heavy.value(), 1.0e-12, "sign symmetry");
}

#[test]
fn schiller_naumann_satisfies_drag_balance_over_reynolds_range() {
    let quartz = Density::new(2650.0);
    let water = Density::new(998.0);
    let g = Acceleration::new(9.81);
    let mu = DynamicViscosity::new(1.0e-3);

    let mut previous = 0.0_f64;
    let mut worst_balance = 0.0_f64;
    for diameter_um in [10.0, 30.0, 50.0, 75.0, 100.0] {
        let d = diameter_um * 1.0e-6;
        let v = schiller_naumann_terminal_velocity(quartz, water, g, Length::new(d), mu)
            .expect("SN terminal velocity")
            .value();
        assert!(v > previous, "speed must increase with diameter");
        previous = v;

        let re = reynolds_number(water, Velocity::new(v), Length::new(d), mu).expect("Re");
        assert!(re.value() > 0.0 && re.value() <= 1000.0);
        let cd = schiller_naumann_drag_coefficient(re).expect("C_D");

        // Independent force balance: weight-buoyancy = drag.
        let weight = PI / 6.0 * d.powi(3) * (2650.0 - 998.0) * 9.81;
        let drag = PI / 8.0 * d * d * cd.value() * 998.0 * v * v;
        assert_rel(drag, weight, 1.0e-9, "drag balance residual");
        worst_balance = worst_balance.max((drag - weight).abs() / weight);
        assert!(
            cd.value() > 24.0 / re.value(),
            "drag exceeds Stokes at finite Re"
        );
    }

    eprintln!("Schiller-Naumann drag balance: worst relative residual = {worst_balance:.3e}");

    // The correlation rejects Re outside (0, 1000].
    assert!(schiller_naumann_drag_coefficient(Dimensionless::new(0.0)).is_err());
    assert!(schiller_naumann_drag_coefficient(Dimensionless::new(1001.0)).is_err());
    // A 5 mm quartz grain in water requires Re > 1000 and must error rather than extrapolate.
    let too_big = schiller_naumann_terminal_velocity(quartz, water, g, Length::new(5.0e-3), mu);
    assert!(too_big.is_err());
}

#[test]
fn dimensionless_numbers_match_card_examples() {
    let g = Acceleration::new(9.81);

    // PH-05-086 L1: D = 2 mm, delta_rho = 998.8, sigma = 0.072 -> Bo = 0.544.
    let bo = bond_number(
        Density::new(998.8),
        g,
        Length::new(2.0e-3),
        echo_fluid::dispersed::SurfaceTension::new(0.072),
    )
    .expect("Bo");
    let expected_bo = 998.8 * 9.81 * (2.0e-3_f64).powi(2) / 0.072;
    assert_rel(bo.value(), expected_bo, 1.0e-12, "Bo formula");
    assert_rel(bo.value(), 0.544, 1.0e-3, "card Bo 0.544");
    let eo = eotvos_number(
        Density::new(998.8),
        g,
        Length::new(2.0e-3),
        echo_fluid::dispersed::SurfaceTension::new(0.072),
    )
    .expect("Eo");
    assert_rel(eo.value(), bo.value(), 1.0e-15, "Eo == Bo");

    // PH-05-086 L1: rho_a = 1.2, U = 6.5, D = 2 mm -> We = 1.41.
    let we = weber_number(
        Density::new(1.2),
        Velocity::new(6.5),
        Length::new(2.0e-3),
        echo_fluid::dispersed::SurfaceTension::new(0.072),
    )
    .expect("We");
    let expected_we = 1.2 * 6.5_f64.powi(2) * 2.0e-3 / 0.072;
    assert_rel(we.value(), expected_we, 1.0e-12, "We formula");
    assert_rel(we.value(), 1.41, 2.0e-3, "card We 1.41");
    assert!(we.value() < 12.0, "2 mm drop below provisional We_c = 12");

    // Morton number: Mo = g mu^4 delta_rho / (rho^2 sigma^3).
    let rho = Density::new(998.0);
    let mu = DynamicViscosity::new(1.0e-3);
    let drho = Density::new(997.0);
    let sigma = echo_fluid::dispersed::SurfaceTension::new(0.0728);
    let mo = morton_number(g, rho, mu, drho, sigma).expect("Mo");
    let expected_mo = 9.81 * 1.0e-3_f64.powi(4) * 997.0 / (998.0_f64.powi(2) * 0.0728_f64.powi(3));
    assert_rel(mo.value(), expected_mo, 1.0e-12, "Mo formula");
    // Scaling with viscosity and surface tension (non-degenerate inputs).
    let mo_higher_mu =
        morton_number(g, rho, DynamicViscosity::new(2.0e-3), drho, sigma).expect("Mo 2x mu");
    assert_rel(
        mo_higher_mu.value() / mo.value(),
        16.0,
        1.0e-12,
        "Mo ~ mu^4",
    );
    let mo_half_sigma = morton_number(
        g,
        rho,
        mu,
        drho,
        echo_fluid::dispersed::SurfaceTension::new(0.0364),
    )
    .expect("Mo sigma/2");
    assert_rel(
        mo_half_sigma.value() / mo.value(),
        8.0,
        1.0e-12,
        "Mo ~ sigma^-3",
    );

    // Reynolds number direct check: r = 20 um clean bubble, v = 1.304e-3 m/s.
    let re = reynolds_number(
        Density::new(998.0),
        Velocity::new(1.304e-3),
        Length::new(40.0e-6),
        DynamicViscosity::new(1.0e-3),
    )
    .expect("Re");
    assert_rel(re.value(), 0.052, 1.0e-2, "card bubble Re");

    // Invalid inputs.
    assert!(bond_number(Density::new(998.8), g, Length::new(0.0), sigma).is_err());
    assert!(
        weber_number(
            Density::new(1.2),
            Velocity::new(-1.0),
            Length::new(2.0e-3),
            sigma
        )
        .is_err()
    );
    assert!(
        reynolds_number(
            Density::new(998.0),
            Velocity::new(1.0),
            Length::new(1.0e-3),
            DynamicViscosity::new(0.0)
        )
        .is_err()
    );
}

/// Outside the creeping regime the clean-bubble formula must refuse (it would give about 3 m/s for
/// a 1 mm bubble), and the contaminated bubble must fall below the Stokes speed and balance the
/// Schiller–Naumann drag against buoyancy.
#[test]
fn bubble_speed_respects_the_reynolds_range() {
    let (rho_l, rho_g, g, mu) = (998.2, 1.2, 9.81, 1.0e-3);
    let rise = |radius: f64, interface| {
        bubble_terminal_velocity(
            Length::new(radius),
            Density::new(rho_l),
            Density::new(rho_g),
            Acceleration::new(g),
            DynamicViscosity::new(mu),
            DynamicViscosity::new(1.8e-5),
            interface,
        )
    };
    assert!(rise(1.0e-3, BubbleInterface::Clean).is_err());
    let radius: f64 = 2.0e-4;
    let v = rise(radius, BubbleInterface::Contaminated)
        .expect("contaminated")
        .value();
    let stokes = 2.0 / 9.0 * (rho_l - rho_g) * g * radius * radius / mu;
    assert!(v > 0.0 && v < 0.6 * stokes, "v {v}, Stokes {stokes}");
    let re = rho_l * v * 2.0 * radius / mu;
    let cd = 24.0 / re * (1.0 + 0.15 * re.powf(0.687));
    let area = std::f64::consts::PI * radius * radius;
    let drag = 0.5 * rho_l * v * v * area * cd;
    let buoyancy = (rho_l - rho_g) * g * 4.0 / 3.0 * area * radius;
    assert_rel(drag, buoyancy, 1.0e-10, "force balance");
}
