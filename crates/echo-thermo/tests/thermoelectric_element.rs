//! 1 次元熱電素子の温度分布・エネルギー収支・最大温度差の検査（PH-06-033・035）。
//!
//! 期待値は解析解、独立な積分、最適化の式、極限。
//!
//! Terms: PH-06-033, PH-06-035

use echo_core::units::{Area, ElectricCurrent, Length, Temperature};
use echo_thermo::thermoelectric::element::{ElementGeometry, ThermoelectricElement};
use echo_thermo::thermoelectric::{
    ElectricalConductivity, SeebeckCoefficient, ThermalConductivity, transport::Properties,
};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn element() -> ThermoelectricElement {
    ThermoelectricElement {
        properties: Properties {
            seebeck: SeebeckCoefficient::new(2.0e-4),
            electrical_conductivity: ElectricalConductivity::new(1.0e5),
            thermal_conductivity: ThermalConductivity::new(1.5),
        },
        geometry: ElementGeometry {
            length: Length::new(0.01),
            area: Area::new(1.0e-4),
        },
    }
}

#[test]
fn fixed_end_temperature_profile_matches_analytic_solution_and_energy_balance() {
    let el = element();
    let current = ElectricCurrent::new(2.0);
    let t_hot = Temperature::new(400.0);
    let t_cold = Temperature::new(300.0);
    let samples = 201;
    let prof = el
        .fixed_temperature_profile(current, t_hot, t_cold, samples)
        .expect("valid");
    assert_eq!(prof.positions.len(), samples);
    assert!(rel(prof.temperatures[0].value(), 400.0) < 1e-12);
    assert!(rel(prof.temperatures[samples - 1].value(), 300.0) < 1e-12);

    let l: f64 = 0.01;
    let area: f64 = 1.0e-4;
    let s: f64 = 2.0e-4;
    let sigma: f64 = 1.0e5;
    let kappa: f64 = 1.5;
    let j = 2.0 / area;
    let curvature = j * j / (kappa * sigma);
    // Maximum interior temperature is above the linear interpolation (Joule heat).
    let mid = prof.temperatures[samples / 2].value();
    let expected_mid = 0.5 * (400.0 + 300.0) + 0.5 * curvature * (0.5_f64 * l).powi(2);
    assert!(rel(mid, expected_mid) < 1e-10);
    for (i, p) in prof.positions.iter().enumerate() {
        let x = p.value();
        let expected_t = 400.0 + (300.0 - 400.0) * x / l + 0.5 * curvature * x * (l - x);
        assert!(
            rel(prof.temperatures[i].value(), expected_t) < 1e-10,
            "x={x}: T={} expected={expected_t}",
            prof.temperatures[i].value()
        );
        let dt_dx = (300.0 - 400.0) / l + 0.5 * curvature * (l - 2.0 * x);
        let expected_q = s * expected_t * j - kappa * dt_dx;
        assert!(rel(prof.heat_flux[i].value(), expected_q) < 1e-10);
        let expected_e = j / sigma + s * dt_dx;
        assert!(rel(prof.electric_field[i].value(), expected_e) < 1e-10);
    }

    // Energy balance: A * integral J E dx = A * (q(L) - q(0)).
    // Simpson is exact here (E is linear in x).
    let h = l / (samples - 1) as f64;
    let mut integral = 0.0;
    for (i, e) in prof.electric_field.iter().enumerate() {
        let w = if i == 0 || i + 1 == samples {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        integral += w * j * e.value();
    }
    integral *= h / 3.0;
    let lhs = integral * area;
    let rhs = area * (prof.heat_flux[samples - 1].value() - prof.heat_flux[0].value());
    let scale = lhs.abs().max(rhs.abs()).max(1.0);
    assert!(
        (lhs - rhs).abs() / scale < 1e-10,
        "energy balance lhs={lhs} rhs={rhs}"
    );
    // Joule power integrated from the local J·E equals I² R − I S (T_h − T_c)
    // (for current flowing in the +x direction from hot to cold).
    let r = l / (sigma * area);
    let expected_power = 2.0 * 2.0 * r - current.value() * s * (400.0 - 300.0);
    assert!(rel(rhs, expected_power) < 1e-10);
}

#[test]
fn zero_current_gives_pure_conduction_and_heat_flux_limits() {
    let el = element();
    let t_hot = Temperature::new(380.0);
    let t_cold = Temperature::new(310.0);
    let prof = el
        .fixed_temperature_profile(ElectricCurrent::new(0.0), t_hot, t_cold, 21)
        .expect("valid");
    let kappa = 1.5;
    let expected_q = kappa * (380.0 - 310.0) / 0.01;
    for (i, p) in prof.positions.iter().enumerate() {
        let expected_t = 380.0 + (310.0 - 380.0) * p.value() / 0.01;
        assert!(rel(prof.temperatures[i].value(), expected_t) < 1e-12);
        assert!(rel(prof.heat_flux[i].value(), expected_q) < 1e-12);
        // With J = 0 the electric field is the open-circuit Seebeck field S dT/dx.
        let dt_dx = (310.0 - 380.0) / 0.01;
        assert!(rel(prof.electric_field[i].value(), 2.0e-4 * dt_dx) < 1e-12);
    }

    // Zero heat flux at the cold end with zero current: uniform temperature.
    let adiabatic = el
        .adiabatic_cold_profile(ElectricCurrent::new(0.0), t_hot, 11)
        .expect("valid");
    for (i, t) in adiabatic.temperatures.iter().enumerate() {
        assert!(rel(t.value(), 380.0) < 1e-12);
        assert!(adiabatic.heat_flux[i].value().abs() < 1e-12);
    }

    assert!(
        el.fixed_temperature_profile(ElectricCurrent::new(1.0), t_hot, t_cold, 1)
            .is_err()
    );
    assert!(
        el.fixed_temperature_profile(ElectricCurrent::new(1.0), Temperature::new(0.0), t_cold, 5)
            .is_err()
    );
    assert!(
        el.adiabatic_cold_profile(ElectricCurrent::new(1.0), t_hot, 1)
            .is_err()
    );
}

#[test]
fn cooler_performance_satisfies_energy_balance_and_paths() {
    let el = element();
    let t_hot = Temperature::new(310.0);
    let t_cold = Temperature::new(300.0);
    let s = 2.0e-4;
    let r = el.electrical_resistance().expect("valid");
    let k = el.thermal_conductance().expect("valid");
    for &current in &[0.5, 2.0, 5.0] {
        let perf = el
            .cooler_performance(ElectricCurrent::new(current), t_hot, t_cold)
            .expect("valid");
        let q_c = perf.cold_heat_rate.value();
        let q_h = perf.hot_heat_rate.value();
        let p = perf.electrical_power.value();
        let expected_qc = s * current * 300.0 - 0.5 * current * current * r - k * 10.0;
        assert!(rel(q_c, expected_qc) < 1e-12);
        // Energy balance Q_h - Q_c = P to 1e-10 relative.
        let scale = p.abs().max(q_h.abs()).max(q_c.abs()).max(1.0);
        assert!((q_h - q_c - p).abs() / scale < 1e-12);
        let expected_p = current * current * r + current * s * 10.0;
        assert!(rel(p, expected_p) < 1e-12);
        assert!(rel(perf.cop, q_c / p) < 1e-12);
        if current > 1.0 {
            assert!(perf.cop < 50.0);
        }
        if q_c > 0.0 && p > 0.0 {
            assert!(perf.cop > 0.0 && perf.cop < 50.0);
        }
    }

    // Current reversal flips the Peltier term while Joule heat and conduction stay.
    let fwd = el
        .cooler_performance(ElectricCurrent::new(2.0), t_hot, t_cold)
        .expect("valid");
    let rev = el
        .cooler_performance(ElectricCurrent::new(-2.0), t_hot, t_cold)
        .expect("valid");
    let peltier_part = s * 2.0 * 300.0;
    assert!(
        rel(
            (fwd.cold_heat_rate.value() - rev.cold_heat_rate.value()) / 2.0,
            peltier_part
        ) < 1e-12
    );
    assert!(
        rel(
            (fwd.cold_heat_rate.value() + rev.cold_heat_rate.value()) / 2.0,
            -0.5 * 2.0 * 2.0 * r - k * 10.0
        ) < 1e-12
    );
    // Swapping the end temperatures reverses the conduction direction.
    let swapped = el
        .cooler_performance(ElectricCurrent::new(0.0), t_cold, t_hot)
        .expect("valid");
    assert!(rel(swapped.cold_heat_rate.value(), k * 10.0) < 1e-12);
    let zero = el
        .cooler_performance(ElectricCurrent::new(0.0), t_hot, t_cold)
        .expect("valid");
    assert!(rel(zero.cold_heat_rate.value(), -k * 10.0) < 1e-12);
    assert!(zero.electrical_power.value().abs() < 1e-12);
    assert_eq!(zero.cop, 0.0);
}

#[test]
fn maximum_temperature_difference_and_optimal_current_are_consistent() {
    let el = element();
    let s = 2.0e-4;
    let sigma = 1.0e5;
    let kappa = 1.5;
    let z = s * s * sigma / kappa;
    assert!(rel(z, 2.0 / 750.0) < 1e-12);

    for &tc in &[250.0, 300.0, 340.0] {
        let dt = el
            .max_temperature_difference(Temperature::new(tc))
            .expect("valid");
        assert!(rel(dt.value(), 0.5 * z * tc * tc) < 1e-12);
    }

    for &th in &[280.0, 300.0, 350.0] {
        let dt = el
            .max_temperature_difference_fixed_hot(Temperature::new(th))
            .expect("valid")
            .value();
        eprintln!("Z={z:.6} 1/K, Th={th:.0} K -> dT_max={dt:.4} K");
        // The defining equation ΔT = ½ Z (T_h − ΔT)².
        let residual = dt - 0.5 * z * (th - dt).powi(2);
        assert!(residual.abs() < 1e-10, "Th={th}: residual={residual}");
        let tc = th - dt;
        assert!(rel(dt, 0.5 * z * tc * tc) < 1e-10);

        // At the optimal current the adiabatic cold-end profile reaches T_c.
        let i_opt = el.optimal_current(Temperature::new(th)).expect("valid");
        let prof = el
            .adiabatic_cold_profile(i_opt, Temperature::new(th), 51)
            .expect("valid");
        let t_opt_cold = prof.temperatures[0].value();
        assert!(
            rel(t_opt_cold, tc) < 1e-9,
            "Th={th}: Tc={tc} profile={t_opt_cold}"
        );
        assert!(
            prof.heat_flux[0].value().abs()
                < 1e-6
                    * prof
                        .heat_flux
                        .iter()
                        .map(|q| q.value().abs())
                        .fold(0.0_f64, f64::max)
        );
        // Temperature at the hot end equals the boundary.
        assert!(rel(prof.temperatures[prof.temperatures.len() - 1].value(), th) < 1e-12);
    }

    // Adiabatic profile at an arbitrary current satisfies q(0)=0 and energy balance.
    let current = ElectricCurrent::new(10.0);
    let prof = el
        .adiabatic_cold_profile(current, Temperature::new(300.0), 101)
        .expect("valid");
    assert!(prof.heat_flux[0].value().abs() < 1e-6);
    let j = current.value() / 1.0e-4;
    let l = 0.01;
    let h = l / 100.0;
    let mut integral = 0.0;
    for (i, e) in prof.electric_field.iter().enumerate() {
        let w = if i == 0 || i == 100 {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        integral += w * j * e.value();
    }
    integral *= h / 3.0;
    let lhs = integral * 1.0e-4;
    let rhs = 1.0e-4 * (prof.heat_flux[100].value() - prof.heat_flux[0].value());
    let scale = lhs.abs().max(rhs.abs()).max(1.0);
    assert!((lhs - rhs).abs() / scale < 1e-9, "lhs={lhs} rhs={rhs}");
    assert!(prof.temperatures[0].value() < 300.0);

    // Outside the physical regime (1 + S J L / kappa <= 0) the profile errors.
    assert!(
        el.adiabatic_cold_profile(ElectricCurrent::new(-100.0), Temperature::new(300.0), 11)
            .is_err()
    );
}
