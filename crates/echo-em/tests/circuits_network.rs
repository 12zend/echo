//! Coupled inductors (transformer), energy balance in the time domain, the
//! steady state of an RL circuit, and the mean of a half-wave rectifier.
//!
//! Each expected value comes from a closed form (phasor algebra, the
//! steady-state RL response, the ideal-diode average `V_m/π`) or from
//! Tellegen's theorem, not from the solver itself.
//!
//! Terms: PH-07-013, PH-07-014, PH-07-015, PH-07-006

use core::f64::consts::PI;

use echo_core::units::{ElectricCurrent, Time};
use echo_em::circuits::complex::Complex;
use echo_em::circuits::network::{Circuit, Phasor, Transient, Waveform, solve_ac};
use echo_em::circuits::{Inductance, Resistance, Voltage};

fn phasor(re: f64) -> Phasor {
    Phasor {
        re: Voltage::new(re),
        im: Voltage::new(0.0),
    }
}

/// Transformer: primary inductor (node 1 to ground), secondary inductor (node 2 to
/// ground) with load resistance `r_load` across the secondary. The source drives node 1.
fn transformer(l1: f64, l2: f64, m: f64, r_load: f64) -> Circuit {
    let mut c = Circuit::new(2);
    c.add_voltage_source(1, 0, None, phasor(1.0)).unwrap();
    c.add_inductor(1, 0, Inductance::new(l1)).unwrap();
    c.add_inductor(2, 0, Inductance::new(l2)).unwrap();
    c.couple(0, 1, Inductance::new(m)).unwrap();
    c.add_resistor(2, 0, Resistance::new(r_load)).unwrap();
    c
}

#[test]
fn loaded_transformer_matches_the_closed_form_for_any_coupling() {
    // Closed form: with I₁ primary and I₂ secondary currents (a → b),
    // Z = jωL₁ + ω²M²/(R + jωL₂), V₁ = Z I₁, V₂ = R jωM I₁ /(R + jωL₂).
    let (l1, l2, k): (f64, f64, f64) = (0.01, 0.04, 0.9);
    let m_val = k * (l1 * l2).sqrt();
    for &(r_load, omega) in &[(10.0, 314.159), (1000.0, 2.0 * PI * 50.0), (3.0, 5000.0)] {
        let jw = Complex::new(0.0, omega);
        let r = Complex::real(r_load);
        let denom = r + jw.scale(l2);
        // Reflected impedance: −(jωM)² = +ω²M², so Z = jωL₁ + ω²M²/(R + jωL₂).
        let z = jw.scale(l1) - (jw.scale(m_val) * jw.scale(m_val)) / denom;
        let i1 = Complex::real(1.0) / z;
        let v2 = r * jw.scale(m_val) * i1 / denom;

        let sol = solve_ac(&transformer(l1, l2, m_val, r_load), omega).unwrap();
        let (re, im) = sol.node_voltage(2);
        let got = Complex::new(re.value(), im.value());
        let err = (got - v2).abs() / v2.abs();
        assert!(
            err < 1e-9,
            "R = {r_load}, ω = {omega}: relative error {err:.3e}"
        );
        assert!((sol.source_current_abs(0).value() - i1.abs()).abs() <= 1e-9 * i1.abs());
    }
}

#[test]
fn open_secondary_gives_the_turns_ratio_for_unit_coupling() {
    // k = 1 and an open secondary (R → 10¹² Ω): |V₂/V₁| = M/L₁ = √(L₂/L₁) = N₂/N₁ = 2.
    let (l1, l2): (f64, f64) = (0.01, 0.04);
    let m = (l1 * l2).sqrt();
    let omega = 2.0 * PI * 50.0;
    let sol = solve_ac(&transformer(l1, l2, m, 1e12), omega).unwrap();
    let v2 = sol.node_voltage_abs(2).value();
    assert!((v2 - 2.0).abs() < 1e-9, "|V₂/V₁| = {v2}");
}

/// Sinusoidal source through a series R-L to ground: source (node 1), R (1 to 2), L (2 to 0).
fn sine_rl(r: f64, l: f64, vm: f64, f: f64) -> Circuit {
    let omega = 2.0 * PI * f;
    let wave: Waveform = Box::new(move |t: Time<f64>| Voltage::new(vm * (omega * t.value()).sin()));
    let mut c = Circuit::new(2);
    c.add_voltage_source(1, 0, Some(wave), phasor(0.0)).unwrap();
    c.add_resistor(1, 2, Resistance::new(r)).unwrap();
    c.add_inductor(2, 0, Inductance::new(l)).unwrap();
    c
}

/// Discrete energy balance on the trapezoidal grid. Each element's power is
/// averaged over the step, and the sum of the averaged powers vanishes at every step
/// because KCL and KVL hold at both ends. The inductor's stored energy change is
/// (L/2)(i₁² − i₀²), which the average reproduces exactly.
#[test]
fn energy_delivered_equals_dissipated_plus_stored() {
    let (r, l, vm, f) = (2.0, 0.01, 5.0, 50.0);
    let circuit = sine_rl(r, l, vm, f);
    let dt = 1e-5;
    let mut sim = Transient::new(
        &circuit,
        Time::new(dt),
        &[Voltage::new(0.0), Voltage::new(0.0)],
        &[ElectricCurrent::new(0.0)],
        &[],
    )
    .unwrap();
    let steps = (0.1 / dt).round() as usize;
    let (mut e_src, mut e_r) = (0.0, 0.0);
    for _ in 0..steps {
        let v_src0 = sim.source_voltage(0).value();
        let i_src0 = sim.source_delivered_current(0).value();
        let vr0 = sim.node_voltage(1).value() - sim.node_voltage(2).value();
        sim.step().unwrap();
        let v_src1 = sim.source_voltage(0).value();
        let i_src1 = sim.source_delivered_current(0).value();
        let vr1 = sim.node_voltage(1).value() - sim.node_voltage(2).value();
        // Midpoint averages of v and i, then the product.
        e_src += dt * 0.25 * (v_src0 + v_src1) * (i_src0 + i_src1);
        let vr_mid = 0.5 * (vr0 + vr1);
        e_r += dt * vr_mid * vr_mid / r;
    }
    let i_end = sim.inductor_current(0).value();
    let stored = 0.5 * l * i_end * i_end;
    let balance = e_src - e_r - stored;
    assert!(
        balance.abs() <= 1e-9 * e_src.abs(),
        "delivered {e_src:.6e} J, dissipated {e_r:.6e} J, stored {stored:.6e} J, residual {balance:.3e}"
    );
}

#[test]
fn rl_transient_settles_to_the_steady_state_amplitude() {
    // Steady state: |I| = V_m / √(R² + ω²L²). Here τ = L/R = 5 ms, and the run is 0.1 s (= 20 τ).
    let (r, l, vm, f) = (2.0, 0.01, 5.0, 50.0);
    let omega = 2.0 * PI * f;
    let circuit = sine_rl(r, l, vm, f);
    let dt = 1e-5;
    let mut sim = Transient::new(
        &circuit,
        Time::new(dt),
        &[Voltage::new(0.0), Voltage::new(0.0)],
        &[ElectricCurrent::new(0.0)],
        &[],
    )
    .unwrap();
    let period_steps = (1.0 / f / dt).round() as usize;
    let total = 0.1 / dt;
    let mut peak = 0.0f64;
    for k in 0..total.round() as usize {
        sim.step().unwrap();
        if k + period_steps >= total.round() as usize {
            peak = peak.max(sim.inductor_current(0).value().abs());
        }
    }
    let exact = vm / (r * r + (omega * l).powi(2)).sqrt();
    assert!(
        ((peak - exact) / exact).abs() < 1e-4,
        "peak {peak:.6} A, steady state {exact:.6} A"
    );
}

/// Half-wave rectifier: source (node 1), ideal diode (1 to 2), load R (2 to ground).
fn half_wave(vm: f64, f: f64, r_load: f64, r_on: f64) -> Circuit {
    let omega = 2.0 * PI * f;
    let wave: Waveform = Box::new(move |t: Time<f64>| Voltage::new(vm * (omega * t.value()).sin()));
    let mut c = Circuit::new(2);
    c.add_voltage_source(1, 0, Some(wave), phasor(0.0)).unwrap();
    c.add_diode(1, 2, Resistance::new(r_on), Resistance::new(1e9))
        .unwrap();
    c.add_resistor(2, 0, Resistance::new(r_load)).unwrap();
    c
}

#[test]
fn half_wave_mean_is_v_m_over_pi() {
    // Ideal diode: the mean output over whole periods is V_m/π (exact). The
    // on-resistance 1 µΩ against the 100 Ω load shifts it by about 10⁻⁸ relatively.
    let (vm, f) = (10.0, 50.0);
    let period = 1.0 / f;
    let steps_per_period = 20_000usize;
    let dt = period / steps_per_period as f64;
    let circuit = half_wave(vm, f, 100.0, 1e-6);
    let mut sim = Transient::new(
        &circuit,
        Time::new(dt),
        &[Voltage::new(0.0), Voltage::new(0.0)],
        &[],
        &[],
    )
    .unwrap();
    let mut sum = 0.0;
    let mut count = 0usize;
    for k in 0..2 * steps_per_period {
        sim.step().unwrap();
        // Average over the second period only (the first is already periodic here).
        if k >= steps_per_period {
            sum += sim.node_voltage(2).value();
            count += 1;
        }
    }
    let mean = sum / count as f64;
    let expected = vm / PI;
    let err = ((mean - expected) / expected).abs();
    assert!(
        err < 1e-4,
        "mean {mean:.6} V, V_m/π = {expected:.6} V (relative {err:.3e})"
    );
    // Without the diode the mean of the sine would be zero; the rectified mean is positive.
    assert!(mean > 0.0);
}
