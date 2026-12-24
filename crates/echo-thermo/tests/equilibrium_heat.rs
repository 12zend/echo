//! Heat exchange, entropy, reversible adiabats and ideal-gas free energy
//! (PH-06-010, 011, 012, 013, 014).

use echo_core::units::{AmountOfSubstance, Pressure, Temperature, Time, Volume};
use echo_thermo::equilibrium::heat::{
    MolarMass, PLANCK, adiabatic_end_state, carnot_efficiency, entropy_change_to_equilibrium,
    equilibrium_temperature, ideal_gas_adiabatic_path, ideal_monatomic_entropy,
    ideal_monatomic_free_energy, ideal_monatomic_internal_energy, simulate_exchange,
    temperature_difference,
};
use echo_thermo::equilibrium::{HeatCapacity, ThermalConductance};
use echo_thermo::kinetic::{AVOGADRO, BOLTZMANN, GAS_CONSTANT};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn two_body_exchange_matches_analytic_relaxation_and_entropy_production() {
    let ta = Temperature::new(350.0);
    let tb = Temperature::new(300.0);
    let ca = HeatCapacity::new(100.0);
    let cb = HeatCapacity::new(200.0);
    let k = ThermalConductance::new(5.0);
    let t_end = Time::new(120.0);
    let dt = 120.0 / 2000.0;
    let path = simulate_exchange(ta, tb, ca, cb, k, Time::new(dt), 2000).expect("path");
    let last = path.last().expect("sample");
    let expected_diff = temperature_difference(ta, tb, ca, cb, k, t_end).expect("analytic");
    assert!(
        rel(
            last.temperature_a.value() - last.temperature_b.value(),
            expected_diff
        ) < 1e-8
    );
    let teq = equilibrium_temperature(ta, tb, ca, cb)
        .expect("teq")
        .value();
    assert!(rel(last.temperature_a.value(), teq) < 1e-3);
    let energy0 = ca.value() * ta.value() + cb.value() * tb.value();
    let energy1 = ca.value() * last.temperature_a.value() + cb.value() * last.temperature_b.value();
    assert!(rel(energy1, energy0) < 1e-12);
    assert!(rel(last.entropy_production.value(), last.entropy_change.value()) < 1e-8);
    let eq_s = entropy_change_to_equilibrium(ta, tb, ca, cb)
        .expect("entropy")
        .value();
    assert!(eq_s > 0.0);
    assert!(rel(last.entropy_change.value(), eq_s) < 1e-3);
    // Entropy production is monotone.
    for pair in path.windows(2) {
        assert!(pair[1].entropy_production.value() >= pair[0].entropy_production.value());
    }
}

#[test]
fn reversible_adiabat_and_carnot_relations() {
    let gamma = 5.0 / 3.0;
    let p1 = Pressure::new(1.0e5);
    let v1 = Volume::new(0.024);
    let v2 = Volume::new(0.012);
    let path = ideal_gas_adiabatic_path(p1, v1, v2, gamma, 400).expect("path");
    let last = path.points.last().expect("point");
    let (p2, t2) = adiabatic_end_state(p1, v1, v2, gamma).expect("end");
    assert!(rel(last.pressure.value(), p2.value()) < 1e-10);
    assert!(rel(last.temperature.value(), t2.value()) < 1e-10);
    // p V^gamma is constant along the integrated path.
    for point in &path.points {
        let pv = point.pressure.value() * point.volume.value().powf(gamma);
        assert!(rel(pv, p1.value() * v1.value().powf(gamma)) < 1e-9);
    }
    let t1 = p1.value() * v1.value() / GAS_CONSTANT;
    let cv = GAS_CONSTANT / (gamma - 1.0);
    let expected_work = cv * (t1 - t2.value());
    assert!(rel(path.work_per_mole.value(), expected_work) < 1e-8);
    let delta_s = cv * (last.temperature.value() / t1).ln()
        + GAS_CONSTANT * (last.volume.value() / v1.value()).ln();
    assert!(delta_s.abs() < 1e-9);

    let eta = carnot_efficiency(Temperature::new(600.0), Temperature::new(300.0)).expect("eta");
    assert!(rel(eta, 0.5) < 1e-12);
    assert!(carnot_efficiency(Temperature::new(300.0), Temperature::new(300.0)).is_err());
}

#[test]
fn ideal_monatomic_free_energy_matches_thermodynamic_identities() {
    let t = Temperature::new(300.0);
    let v = Volume::new(1.0e-3);
    let n = AmountOfSubstance::new(1.0);
    let m = MolarMass::new(39.948e-3);
    let f = ideal_monatomic_free_energy(t, v, n, m).expect("F").value();
    let u = ideal_monatomic_internal_energy(t, n).expect("U").value();
    let s = ideal_monatomic_entropy(t, v, n, m).expect("S").value();
    assert!(rel(f, u - 300.0 * s) < 1e-12);
    // Independent Sackur-Tetrode expression.
    let mass = m.value() / AVOGADRO;
    let lambda = PLANCK / (2.0 * std::f64::consts::PI * mass * BOLTZMANN * 300.0).sqrt();
    let particles = n.value() * AVOGADRO;
    let s_ref = particles * BOLTZMANN * ((v.value() / (particles * lambda.powi(3))).ln() + 2.5);
    assert!(rel(s, s_ref) < 1e-12);
    let h = 0.01;
    let fp = ideal_monatomic_free_energy(Temperature::new(300.0 + h), v, n, m)
        .expect("F")
        .value();
    let fm = ideal_monatomic_free_energy(Temperature::new(300.0 - h), v, n, m)
        .expect("F")
        .value();
    assert!(rel(-(fp - fm) / (2.0 * h), s_ref) < 1e-7);
    let hv = 1e-9;
    let fvp = ideal_monatomic_free_energy(t, Volume::new(v.value() + hv), n, m)
        .expect("F")
        .value();
    let fvm = ideal_monatomic_free_energy(t, Volume::new(v.value() - hv), n, m)
        .expect("F")
        .value();
    let pressure_ref = particles * BOLTZMANN * 300.0 / v.value();
    assert!(rel(-(fvp - fvm) / (2.0 * hv), pressure_ref) < 1e-7);
}

#[test]
fn exchange_rejects_bad_states_and_heat_alias_exists() {
    let ca = HeatCapacity::new(10.0);
    let cb = HeatCapacity::new(20.0);
    assert!(
        equilibrium_temperature(Temperature::new(300.0), Temperature::new(-1.0), ca, cb,).is_err()
    );
    assert!(
        simulate_exchange(
            Temperature::new(300.0),
            Temperature::new(200.0),
            ca,
            cb,
            ThermalConductance::new(1.0),
            Time::new(0.1),
            2,
        )
        .is_ok()
    );
}
