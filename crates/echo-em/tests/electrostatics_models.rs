//! Model tests for T-0349 (electrostatics).
//!
//! These check independent mathematical routes and the counterfactual/error boundaries of the
//! public API; the lab rules are checked in `labs_electrostatics.rs`.
//!
//! Terms: PH-07-001, PH-07-002, PH-07-003, PH-07-005, PH-07-011, PH-07-043, PH-07-044,
//! PH-07-045, PH-07-047, PH-07-068

use echo_core::units::{Area, ElectricCharge, Frequency, Length, Pressure, Time};
use echo_em::electrostatics::crosstalk::{
    CoupledLine, CrosstalkSettings, far_end_modal_difference, near_end_coefficient,
    simulate_crosstalk,
};
use echo_em::electrostatics::dielectric::{parallel_plate_capacitance, polarization, slab_fields};
use echo_em::electrostatics::discharge::{
    breakdown_threshold, discharges, paschen_voltage, rc_discharge,
};
use echo_em::electrostatics::field::{
    PointCharge, Position, charged_sphere_field, coulomb_force, leakage_time_constant,
    leakage_trajectory, point_field, quantized_charge, sphere_surface_charge,
};
use echo_em::electrostatics::transducer::{
    coupling_coefficient_sq, electrostriction_ac_trajectory, electrostriction_strain,
    piezo_charge_direct, piezo_state, pyroelectric_trajectory,
};
use echo_em::electrostatics::tribo::{pair_charge, separation_voltage};
use echo_em::electrostatics::{
    Capacitance, CapacitancePerLength, Conductivity, ElasticCompliance, ElectricField,
    ElectrostrictionCoefficient, InductancePerLength, Permittivity, PiezoelectricCoefficient,
    PyroelectricCoefficient, Resistance, SurfaceChargeDensity, TemperatureRate, Voltage,
};
use echo_em::plasma::constants::EPSILON_0;

fn pos(x: f64, y: f64, z: f64) -> Position {
    [Length::new(x), Length::new(y), Length::new(z)]
}

#[test]
fn inverse_square_exponent_changes_the_far_field_as_expected() {
    let q = ElectricCharge::new(1e-9);
    let f2 = coulomb_force(q, q, Length::new(2.0), 1.0, 2.0)
        .unwrap()
        .value();
    let f21 = coulomb_force(q, q, Length::new(2.0), 1.0, 2.1)
        .unwrap()
        .value();
    let expected = 2.0_f64.powf(-0.1);
    assert!((f21 / f2 / expected - 1.0).abs() < 1e-12);
    assert!(coulomb_force(q, q, Length::new(0.0), 1.0, 2.0).is_err());
}

#[test]
fn sphere_outside_field_equals_centre_point_charge() {
    let q = ElectricCharge::new(2e-9);
    let r_sphere = Length::new(0.2);
    let r = Length::new(0.7);
    let at = pos(0.7, 0.0, 0.0);
    let e_sphere = charged_sphere_field(q, r_sphere, r, 1.0, 2.0)
        .unwrap()
        .value();
    let e_point = point_field(q, pos(0.0, 0.0, 0.0), at, 1.0, 2.0).unwrap()[0].value();
    assert!((e_sphere / e_point - 1.0).abs() < 1e-12);
    let sigma = sphere_surface_charge(q, r_sphere).unwrap().value();
    let expected_sigma = q.value() / (4.0 * core::f64::consts::PI * 0.04);
    assert!((sigma / expected_sigma - 1.0).abs() < 1e-12);
}

#[test]
fn superposed_field_is_linear_and_leakage_time_constant_is_consistent() {
    let q = ElectricCharge::new(1e-9);
    let target = pos(0.3, 0.4, 0.5);
    let charges = vec![
        PointCharge {
            charge: q,
            position: pos(0.0, 0.0, 0.0),
        },
        PointCharge {
            charge: ElectricCharge::new(-0.5e-9),
            position: pos(1.0, 0.0, 0.0),
        },
    ];
    let doubled: Vec<PointCharge> = charges
        .iter()
        .map(|c| PointCharge {
            charge: ElectricCharge::new(2.0 * c.charge.value()),
            position: c.position,
        })
        .collect();
    let e1 = echo_em::electrostatics::field::superpose_field(&charges, target, 1.0, 2.0).unwrap();
    let e2 = echo_em::electrostatics::field::superpose_field(&doubled, target, 1.0, 2.0).unwrap();
    for (a, b) in e1.iter().zip(e2) {
        assert!((b.value() / a.value() - 2.0).abs() < 1e-12);
    }
    let sigma = Conductivity::new(1e-14);
    let tau = leakage_time_constant(sigma, 1.0).unwrap().value();
    let expected_tau = EPSILON_0 / 1e-14;
    assert!((tau / expected_tau - 1.0).abs() < 1e-12);
    let traj = leakage_trajectory(
        ElectricCharge::new(1e-6),
        sigma,
        1.0,
        Time::new(expected_tau),
        1000,
    )
    .unwrap();
    let last = traj.last().unwrap().charge.value();
    assert!((last / (1e-6 * (-1.0_f64).exp()) - 1.0).abs() < 1e-9);
}

#[test]
fn charge_quantization_rejects_negative_counts_and_keeps_sign() {
    assert!(quantized_charge(-1, 0).is_err());
    assert!(quantized_charge(5, 3).unwrap().value() > 0.0);
    assert_eq!(
        quantized_charge(5, 5).unwrap().value(),
        0.0,
        "equal counts are neutral"
    );
}

#[test]
fn dielectric_capacitance_and_polarization_scale_with_permittivity() {
    let area = Area::new(1e-4);
    let d = Length::new(1e-3);
    let c1 = parallel_plate_capacitance(area, d, 1.0).unwrap().value();
    let c4 = parallel_plate_capacitance(area, d, 4.0).unwrap().value();
    assert!((c4 / c1 - 4.0).abs() < 1e-12);
    let p1 = polarization(ElectricField::new(1e6), 1.0).unwrap().value();
    let p4 = polarization(ElectricField::new(1e6), 4.0).unwrap().value();
    assert_eq!(p1, 0.0);
    assert!((p4 / (EPSILON_0 * 3.0 * 1e6) - 1.0).abs() < 1e-12);
    assert!(slab_fields(ElectricField::new(1.0), 0.99).is_err());
}

#[test]
fn discharge_is_symmetric_and_paschen_rejects_low_pd() {
    let gap = Length::new(1e-3);
    let eb = ElectricField::new(3e6);
    assert!(discharges(Voltage::new(-3500.0), gap, eb).unwrap());
    assert_eq!(
        breakdown_threshold(gap, eb).unwrap().value(),
        3000.0,
        "threshold is E_b d"
    );
    assert!(
        paschen_voltage(
            Pressure::new(101325.0),
            Length::new(1e-9),
            11.25,
            273.7,
            0.01
        )
        .is_err()
    );
    let traj = rc_discharge(
        Voltage::new(-1000.0),
        Resistance::new(1e5),
        Capacitance::new(1e-9),
        Time::new(1e-4),
        200,
    )
    .unwrap();
    let last = traj.last().unwrap().voltage.value();
    assert!((last / (-1000.0 * (-1.0_f64).exp()) - 1.0).abs() < 1e-9);
}

#[test]
fn triboelectric_pair_charge_reverses_and_voltage_scales_linearly() {
    let sigma = SurfaceChargeDensity::new(1e-5);
    let area = Area::new(1e-4);
    let (qa, qb) = pair_charge(sigma, area).unwrap();
    let (qa2, qb2) = pair_charge(SurfaceChargeDensity::new(-1e-5), area).unwrap();
    assert_eq!(qa.value(), -qa2.value());
    assert_eq!(qb.value(), -qb2.value());
    assert_eq!(qa.value() + qb.value(), 0.0);
    let v1 = separation_voltage(sigma, Length::new(1e-3), 1.0)
        .unwrap()
        .value();
    let v2 = separation_voltage(sigma, Length::new(2e-3), 1.0)
        .unwrap()
        .value();
    assert!((v2 / v1 - 2.0).abs() < 1e-12);
}

#[test]
fn piezo_pyro_electrostriction_boundaries_and_limits() {
    let d = PiezoelectricCoefficient::new(300e-12);
    let s = ElasticCompliance::new(20e-12);
    let eps = Permittivity::new(1500.0 * EPSILON_0);
    assert!((coupling_coefficient_sq(d, s, eps).unwrap() - 0.339).abs() < 0.005);
    let too_large = PiezoelectricCoefficient::new(3e-9);
    assert!(coupling_coefficient_sq(too_large, s, eps).is_err());
    let q = piezo_charge_direct(d, Pressure::new(1e6), Area::new(1e-4)).unwrap();
    assert!((q.value() - 30e-9).abs() < 1e-20);
    let st = piezo_state(Pressure::new(1e6), ElectricField::new(0.0), d, s, eps).unwrap();
    assert!((st.flux_density.value() - 3e-4).abs() < 1e-15);
    // Long RC limit: Q(t) approaches A p r t.
    let traj = pyroelectric_trajectory(
        Area::new(1e-4),
        PyroelectricCoefficient::new(2e-4),
        TemperatureRate::new(0.1),
        Time::new(1e6),
        Time::new(1.0),
        100,
    )
    .unwrap();
    let q_end = traj.last().unwrap().charge.value();
    let expected = 1e-4 * 2e-4 * 0.1 * 1.0;
    assert!((q_end / expected - 1.0).abs() < 1e-3);
    let m = ElectrostrictionCoefficient::new(1e-16);
    assert_eq!(
        electrostriction_strain(m, ElectricField::new(1e6))
            .unwrap()
            .value(),
        electrostriction_strain(m, ElectricField::new(-1e6))
            .unwrap()
            .value()
    );
    let ac =
        electrostriction_ac_trajectory(m, ElectricField::new(1e6), Frequency::new(50.0), 2, 64)
            .unwrap();
    assert_eq!(ac.len(), 128);
}

#[test]
fn crosstalk_coefficients_match_the_modal_difference_and_validation() {
    let line = CoupledLine {
        length: Length::new(1.0),
        self_inductance: InductancePerLength::new(250e-9),
        self_capacitance: CapacitancePerLength::new(100e-12),
        mutual_inductance: InductancePerLength::new(0.05 * 250e-9),
        mutual_capacitance: CapacitancePerLength::new(0.10 * 100e-12),
    };
    assert!((near_end_coefficient(&line).unwrap() - 0.0375).abs() < 1e-15);
    assert!((far_end_modal_difference(&line).unwrap() - 0.05).abs() < 1e-15);
    let equal = CoupledLine {
        mutual_inductance: InductancePerLength::new(0.10 * 250e-9),
        ..line
    };
    assert_eq!(far_end_modal_difference(&equal).unwrap(), 0.0);
    let bad = CoupledLine {
        mutual_inductance: InductancePerLength::new(250e-9),
        ..line
    };
    let settings = CrosstalkSettings {
        source_voltage: Voltage::new(1.0),
        rise_time: Time::new(2.5e-10),
        duration: Time::new(2e-8),
        cells: 20,
        cfl: 0.5,
    };
    assert!(simulate_crosstalk(&bad, &settings).is_err());
}
