//! Lumped cell: sign convention in discharge and charge, the round-trip energy balance
//! (loss = overpotential and resistive dissipation), the heat equals the dissipation,
//! the rate dependence of the delivered capacity, and the analytic capacity without losses.
//!
//! 試験用 values throughout (not from a source): OCV(SOC) = 3.0 + 0.8·SOC V, Q_max = 7200 C,
//! R_int = 0.02 Ω, RC pair 0.01 Ω / 1000 F, electrode area 0.05 m², i₀ = 5 and 3 A m⁻².
//!
//! Terms: PH-24-001, PH-24-002

use echo_chem::electrochemistry::cell::{CellParameters, CellState, ElectrodeKinetics};
use echo_chem::electrochemistry::kinetics::ButlerVolmer;
use echo_chem::electrochemistry::units::{
    Capacitance, CurrentDensity, HeatCapacity, Resistance, Voltage,
};
use echo_core::units::{Area, Dimensionless, ElectricCharge, ElectricCurrent, Temperature, Time};

const Q_MAX: f64 = 7200.0; // 試験用
const R_INT: f64 = 0.02; // 試験用
const R1: f64 = 0.01; // 試験用
const C1: f64 = 1000.0; // 試験用
const C_TH: f64 = 50.0; // 試験用, J/K
const AREA: f64 = 0.05; // 試験用, m²

fn ocv(soc: Dimensionless) -> Voltage {
    Voltage::new(3.0 + 0.8 * soc.value()) // 試験用
}

fn params() -> CellParameters {
    CellParameters::new(
        ElectricCharge::new(Q_MAX),
        Resistance::new(R_INT),
        Resistance::new(R1),
        Capacitance::new(C1),
        HeatCapacity::new(C_TH),
    )
    .expect("valid")
}

fn kinetics() -> ElectrodeKinetics {
    let t = Temperature::new(298.15);
    ElectrodeKinetics {
        negative: ButlerVolmer::new(CurrentDensity::new(5.0), 0.3, 0.7, 1, t).expect("valid"),
        positive: ButlerVolmer::new(CurrentDensity::new(3.0), 0.6, 0.4, 1, t).expect("valid"),
        area: Area::new(AREA),
    }
}

fn start() -> CellState {
    CellState {
        charge: ElectricCharge::new(0.5 * Q_MAX),
        polarization_voltage: Voltage::new(0.0),
        temperature: Temperature::new(298.15),
    }
}

/// Discharge (I > 0) drops below OCV and charge (I < 0) rises above it, with the
/// same sign for the overpotential term in both directions.
#[test]
fn terminal_voltage_sign_in_discharge_and_charge() {
    let p = params();
    let k = kinetics();
    let state = start();
    let o = ocv(p.soc(&state));
    let dis = p
        .terminal_voltage(&state, ElectricCurrent::new(2.0), o, Some(&k))
        .expect("valid")
        .value();
    let ch = p
        .terminal_voltage(&state, ElectricCurrent::new(-2.0), o, Some(&k))
        .expect("valid")
        .value();
    assert!(dis < o.value(), "discharge must be below OCV");
    assert!(ch > o.value(), "charge must be above OCV");
    // Symmetry of the ohmic term: the sum of the two voltages is 2·OCV for a symmetric
    // overpotential, but here the kinetics are asymmetric, so check the exact expression:
    // V = OCV + η₊ − η₋ − I R_int with η₊ − η₋ = k.polarization(I).
    let eta = k
        .polarization(ElectricCurrent::new(2.0))
        .expect("valid")
        .value();
    let expected = o.value() + eta - 2.0 * R_INT;
    assert!((dis - expected).abs() < 1.0e-12);
    // Polarization at discharge is negative (η₊ < 0 and η₋ > 0), so it lowers V.
    assert!(eta < 0.0);
}

/// Heat generated is non-negative in both directions: Q̇ = I (OCV − V) ≥ 0.
#[test]
fn heat_is_non_negative_in_discharge_and_charge() {
    let p = params();
    let k = kinetics();
    for &i in &[1.0_f64, -1.0, 4.0, -4.0] {
        let mut state = start();
        let heat = p
            .step(
                &mut state,
                ElectricCurrent::new(i),
                Time::new(1.0),
                &ocv,
                Some(&k),
            )
            .expect("valid")
            .value();
        assert!(heat >= 0.0, "heat at I = {i} is {heat}");
    }
}

/// Round trip at a fixed current: returns (heat, loss, dissipation, OCV bias, charge error).
///
/// `loss = −∫ V I dt` over the cycle; `dissipation = ∫ [−I η + I² R + I V₁] dt`.
/// `OCV bias = I dt (OCV(q₀) − OCV(q_N))`, the left-Riemann residue of ∮ OCV dq, which is
/// O(dt) and vanishes in the continuum limit.
fn round_trip(dt: f64) -> (f64, f64, f64, f64, f64) {
    let p = params();
    let k = kinetics();
    let i = 2.0;
    let steps = (600.0 / dt).round() as usize; // 600 s each way
    let mut state = start();
    let q0 = state.charge.value();
    let ocv0 = ocv(p.soc(&state)).value();
    let mut energy_out = 0.0; // ∫ V I dt over the cycle, discharge positive
    let mut heat_total = 0.0;
    let mut dissipation = 0.0;
    for phase in 0..2 {
        let current = if phase == 0 { i } else { -i };
        for _ in 0..steps {
            let o = ocv(p.soc(&state));
            let v = p
                .terminal_voltage(&state, ElectricCurrent::new(current), o, Some(&k))
                .expect("valid");
            energy_out += v.value() * current * dt;
            let eta = k
                .polarization(ElectricCurrent::new(current))
                .expect("valid")
                .value();
            dissipation += (-current * eta
                + current * current * R_INT
                + current * state.polarization_voltage.value())
                * dt;
            let heat = p
                .step(
                    &mut state,
                    ElectricCurrent::new(current),
                    Time::new(dt),
                    &ocv,
                    Some(&k),
                )
                .expect("valid")
                .value();
            heat_total += heat * dt;
        }
    }
    let charge_error = state.charge.value() - q0;
    let bias = i * dt * (ocv0 - ocv_at_turn(&p, q0, i, steps, dt));
    (heat_total, -energy_out, dissipation, bias, charge_error)
}

/// OCV at the turnaround point (discharge over `steps` steps of `dt`).
fn ocv_at_turn(p: &CellParameters, q0: f64, i: f64, steps: usize, dt: f64) -> f64 {
    let qn = q0 - i * steps as f64 * dt;
    ocv(p.soc(&CellState {
        charge: ElectricCharge::new(qn),
        polarization_voltage: Voltage::new(0.0),
        temperature: Temperature::new(298.15),
    }))
    .value()
}

/// Round trip: discharge then charge at the same current and time returns the charge.
/// The loss equals the overpotential and resistive dissipation, and the heat matches it.
#[test]
fn round_trip_energy_loss_equals_overpotential_and_resistive_dissipation() {
    let dt = 0.5;
    let (heat, loss, dissipation, bias, charge_error) = round_trip(dt);
    assert!(
        charge_error.abs() < 1.0e-6,
        "charge returned with error {charge_error}"
    );
    assert!(loss > 0.0, "round trip must lose energy, got {loss}");
    // Per step, heat = I(OCV − V) and dissipation = −Iη + I²R + IV₁ are the same quantity
    // (V = OCV + η − IR − V₁), so they agree to round-off.
    assert!(
        (heat - dissipation).abs() / dissipation < 1.0e-10,
        "heat {heat} dissipation {dissipation}"
    );
    // Heat − loss = Σ I·OCV dt, which is the discrete OCV residue `bias` (see round_trip).
    assert!(
        ((heat - loss) - bias).abs() / loss < 1.0e-6,
        "heat − loss {} vs bias {bias}",
        heat - loss
    );
}

/// The left-Riemann OCV residue is O(dt): halving the step halves the mismatch between heat
/// and loss, so the energy balance converges to the continuum identity.
#[test]
fn round_trip_energy_mismatch_is_first_order_in_time_step() {
    let (h1, l1, _, _, _) = round_trip(0.5);
    let (h2, l2, _, _, _) = round_trip(0.25);
    let m1 = (h1 - l1).abs();
    let m2 = (h2 - l2).abs();
    let ratio = m1 / m2;
    assert!(
        ratio > 1.8 && ratio < 2.2,
        "mismatch ratio {ratio} (m1 {m1}, m2 {m2})"
    );
}

/// Rate dependence: the capacity delivered down to a cut-off voltage decreases as the
/// current increases, because the overpotential and the ohmic drop grow with current.
#[test]
fn capacity_decreases_with_rate() {
    let p = params();
    let k = kinetics();
    let v_cut = Voltage::new(2.8);
    let dt = Time::new(1.0);
    let mut last = f64::INFINITY;
    for &i in &[1.0_f64, 2.0, 3.0] {
        let cap = p
            .discharge_capacity(start(), ElectricCurrent::new(i), v_cut, dt, &ocv, Some(&k))
            .expect("valid")
            .value();
        assert!(
            cap > 0.0 && cap < last,
            "capacity at {i} A is {cap}, not in (0, {last})"
        );
        assert!(
            cap <= 0.5 * Q_MAX + 1.0e-9,
            "capacity {cap} exceeds the stored charge"
        );
        last = cap;
    }
}

/// Without losses (no overpotential, no ohmic drop, negligible RC), the delivered charge
/// is the analytic value: the cut-off voltage fixes the SOC, Q = Q_max (SOC_start − SOC_cut).
#[test]
fn capacity_without_losses_is_analytic() {
    let p = CellParameters::new(
        ElectricCharge::new(Q_MAX),
        Resistance::new(0.0),
        Resistance::new(1.0e-9),
        Capacitance::new(C1),
        HeatCapacity::new(C_TH),
    )
    .expect("valid");
    // OCV = 3.0 + 0.8 SOC. Cut-off at 3.2 V gives SOC_cut = 0.25 from SOC_start = 0.5.
    let v_cut2 = Voltage::new(3.2);
    let cap2 = p
        .discharge_capacity(
            start(),
            ElectricCurrent::new(1.0),
            v_cut2,
            Time::new(0.1),
            &ocv,
            None,
        )
        .expect("valid")
        .value();
    let expected2 = Q_MAX * 0.25;
    assert!(
        (cap2 - expected2).abs() / expected2 < 1.0e-3,
        "capacity {cap2} expected {expected2}"
    );
}
