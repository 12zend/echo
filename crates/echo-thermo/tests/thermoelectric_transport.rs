//! 熱電輸送・Kelvin 関係・ゼーベック起電力の検査（PH-06-033・034・035）。
//!
//! 期待値は解析解、微分の有限差分、独立な積分、可逆サイクルのエントロピー収支。
//!
//! Terms: PH-06-033, PH-06-034, PH-06-035

use echo_core::units::Temperature;
use echo_thermo::thermoelectric::transport::{
    Properties, figure_of_merit, peltier_coefficient, seebeck_voltage, thermocouple_emf_integral,
    thermocouple_voltage, thomson_coefficient, transport_fluxes,
};
use echo_thermo::thermoelectric::{
    ElectricField, ElectricalConductivity, HeatFlux, SeebeckCoefficient, SeebeckDerivative,
    TemperatureGradient, ThermalConductivity, ThermoelectricError, Voltage,
};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn properties() -> Properties {
    Properties {
        seebeck: SeebeckCoefficient::new(2.0e-4),
        electrical_conductivity: ElectricalConductivity::new(1.0e5),
        thermal_conductivity: ThermalConductivity::new(1.5),
    }
}

#[test]
fn onsager_fluxes_satisfy_constitutive_relations_and_limits() {
    let props = properties();
    let t = Temperature::new(320.0);
    let grad = TemperatureGradient::new(2000.0);
    let field = ElectricField::new(0.5);
    let f = transport_fluxes(&props, t, grad, field).expect("valid");
    let s = 2.0e-4;
    let sigma = 1.0e5;
    let kappa = 1.5;
    let expected_j = sigma * (field.value() - s * grad.value());
    let expected_q = s * t.value() * expected_j - kappa * grad.value();
    assert!(rel(f.current_density.value(), expected_j) < 1e-14);
    assert!(rel(f.heat_flux.value(), expected_q) < 1e-14);
    assert!(rel(f.peltier.value(), s * t.value()) < 1e-14);

    // Open circuit: E = S grad T gives J = 0 and pure conduction heat flux.
    let open =
        transport_fluxes(&props, t, grad, ElectricField::new(s * grad.value())).expect("valid");
    assert!(open.current_density.value().abs() < 1e-12);
    assert!(rel(open.heat_flux.value(), -kappa * grad.value()) < 1e-12);

    // Zero temperature gradient: heat flux is purely Peltier heat.
    let isothermal =
        transport_fluxes(&props, t, TemperatureGradient::new(0.0), field).expect("valid");
    assert!(
        rel(
            isothermal.heat_flux.value(),
            s * t.value() * isothermal.current_density.value()
        ) < 1e-12
    );

    // Linearity: doubling (E, grad T) doubles both fluxes.
    let doubled = transport_fluxes(
        &props,
        t,
        TemperatureGradient::new(2.0 * grad.value()),
        ElectricField::new(2.0 * field.value()),
    )
    .expect("valid");
    assert!(
        rel(
            doubled.current_density.value(),
            2.0 * f.current_density.value()
        ) < 1e-14
    );
    assert!(rel(doubled.heat_flux.value(), 2.0 * f.heat_flux.value()) < 1e-14);

    assert!(transport_fluxes(&props, Temperature::new(0.0), grad, field).is_err());
    let mut bad = props;
    bad.electrical_conductivity = ElectricalConductivity::new(0.0);
    assert!(matches!(
        transport_fluxes(&bad, t, grad, field),
        Err(ThermoelectricError::OutOfRange { .. })
    ));
    assert!(
        rel(
            figure_of_merit(&props).expect("valid"),
            s * s * sigma / kappa
        ) < 1e-14
    );
}

#[test]
fn kelvin_relations_and_reversible_cycle_entropy() {
    let s0 = 1.2e-4;
    let b = 8.0e-7;
    let c = -1.5e-9;
    let s_of = |t: f64| s0 + b * t + c * t * t;
    let ds_dt = |t: f64| b + 2.0 * c * t;

    for &t_k in &[280.0, 330.0, 410.0] {
        let s = SeebeckCoefficient::new(s_of(t_k));
        let peltier = peltier_coefficient(s, Temperature::new(t_k)).expect("valid");
        assert!(rel(peltier.value(), s_of(t_k) * t_k) < 1e-14, "Pi = S T");
        let thomson =
            thomson_coefficient(Temperature::new(t_k), SeebeckDerivative::new(ds_dt(t_k)))
                .expect("valid");
        assert!(rel(thomson.value(), t_k * ds_dt(t_k)) < 1e-14);
        // Second Kelvin relation in derivative form: dPi/dT - S = tau.
        let h = 1.0e-3;
        let d_pi_dt = (s_of(t_k + h) * (t_k + h) - s_of(t_k - h) * (t_k - h)) / (2.0 * h);
        assert!(rel(d_pi_dt - s_of(t_k), thomson.value()) < 1e-7);
    }

    // Reversible cycle between T1 and T2: entropy of the reservoirs plus
    // Thomson heat over T is zero.
    let t1 = 300.0_f64;
    let t2 = 420.0_f64;
    let n = 2000usize;
    let h = (t2 - t1) / n as f64;
    let mut integral = 0.0;
    for i in 0..=n {
        let t = t1 + i as f64 * h;
        let f = t * ds_dt(t) / t; // thomson(T) / T = dS/dT
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        integral += w * f;
    }
    integral *= h / 3.0;
    let entropy = s_of(t1) + integral - s_of(t2);
    assert!(
        entropy.abs() < 1e-10,
        "reversible cycle entropy residual = {entropy:e}"
    );
    // The equality fails if Pi = S T is replaced by a different power.
    let broken = s_of(t1) + integral - 1.5 * s_of(t2);
    assert!(broken.abs() > 1e-5);
}

#[test]
fn seebeck_voltage_and_integral_match_analytic_solutions() {
    let s_a = SeebeckCoefficient::new(2.0e-4);
    let s_b = SeebeckCoefficient::new(-5.0e-5);
    let single = seebeck_voltage(s_a, Temperature::new(50.0)).expect("valid");
    assert!(rel(single.value(), 2.0e-4 * 50.0) < 1e-14);
    let couple = thermocouple_voltage(s_a, s_b, Temperature::new(80.0)).expect("valid");
    assert!(rel(couple.value(), (2.0e-4 + 5.0e-5) * 80.0) < 1e-14);
    let reversed = thermocouple_voltage(s_a, s_b, Temperature::new(-80.0)).expect("valid");
    assert!(rel(reversed.value(), -couple.value()) < 1e-14);

    // Temperature-dependent coefficients with analytic integral.
    let sa = |t: f64| 1.0e-4 + 3.0e-7 * t - 2.0e-10 * t * t;
    let sb = |t: f64| -4.0e-5 + 1.0e-7 * t + 5.0e-11 * t * t;
    let t1: f64 = 280.0;
    let t2: f64 = 500.0;
    let analytic = {
        let da = 1.0e-4 - (-4.0e-5);
        let db = (3.0e-7 - 1.0e-7) / 2.0;
        let dc = (-2.0e-10 - 5.0e-11) / 3.0;
        da * (t2 - t1) + db * (t2 * t2 - t1 * t1) + dc * (t2.powi(3) - t1.powi(3))
    };
    let emf = thermocouple_emf_integral(sa, sb, Temperature::new(t1), Temperature::new(t2), 64)
        .expect("valid");
    assert!(
        rel(emf.value(), analytic) < 1e-12,
        "emf={} analytic={analytic}",
        emf.value()
    );

    // Composite Simpson converges at fourth order for a smooth non-polynomial
    // difference; check against a much finer reference.
    let fa = |t: f64| 1.0e-4 + 1.0e-7 * (t / 100.0).sin() + 2.0e-10 * t * t;
    let fb = |t: f64| -2.0e-5 + 5.0e-8 * (t / 150.0).cos();
    let reference =
        thermocouple_emf_integral(fa, fb, Temperature::new(t1), Temperature::new(t2), 2048)
            .expect("valid")
            .value();
    let coarse = thermocouple_emf_integral(fa, fb, Temperature::new(t1), Temperature::new(t2), 8)
        .expect("valid")
        .value();
    let medium = thermocouple_emf_integral(fa, fb, Temperature::new(t1), Temperature::new(t2), 16)
        .expect("valid")
        .value();
    let order = ((coarse - reference).abs() / (medium - reference).abs()).log2();
    eprintln!(
        "Simpson: coarse err {:e}, medium err {:e}, order {order}, ref {reference:e}",
        (coarse - reference).abs(),
        (medium - reference).abs()
    );
    assert!(
        (3.5..4.6).contains(&order),
        "Simpson order estimate {order}"
    );
    assert!((medium - reference).abs() / reference.abs() < 1e-8);

    assert!(
        thermocouple_emf_integral(sa, sb, Temperature::new(t1), Temperature::new(t2), 5).is_err()
    );
    assert!(
        thermocouple_emf_integral(sa, sb, Temperature::new(0.0), Temperature::new(t2), 8).is_err()
    );
    let _ = (HeatFlux::new(0.0), Voltage::new(0.0));
}
