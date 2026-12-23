//! IF97 領域 2（水蒸気）の検査。
//!
//! 比較対象は IF97 Table 15（3 状態、v・h・u・s・cp の全桁）と、熱力学の整合（数値微分）。

use echo_core::units::{Pressure, Temperature};
use echo_thermo::water::vapor::{self, VaporProperties};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn props(t: f64, p: f64) -> VaporProperties {
    vapor::properties(Temperature::new(t), Pressure::new(p)).expect("state in region 2")
}

/// IF97 Table 15 as printed: `(T K, p Pa, v m^3/kg, h kJ/kg, u kJ/kg, s kJ/(kg K), cp kJ/(kg K))`.
const TABLE15: [(f64, f64, f64, f64, f64, f64, f64); 3] = [
    (
        300.0,
        0.0035e6,
        0.394_913_866e2,
        0.254_991_145e4,
        0.241_169_160e4,
        0.852_238_967e1,
        0.191_300_162e1,
    ),
    (
        700.0,
        0.0035e6,
        0.923_015_898e2,
        0.333_568_375e4,
        0.301_262_819e4,
        0.101_749_996e2,
        0.208_141_274e1,
    ),
    (
        700.0,
        30.0e6,
        0.542_946_619e-2,
        0.263_149_474e4,
        0.246_861_076e4,
        0.517_540_298e1,
        0.103_505_092e2,
    ),
];

#[test]
fn table15_check_values_match_printed_digits() {
    let mut worst: f64 = 0.0;
    for &(t, p, v, h, u, s, cp) in TABLE15.iter() {
        let st = props(t, p);
        let checks = [
            ("v", 1.0 / st.density.value(), v),
            ("h", st.enthalpy.value(), h * 1e3),
            ("u", st.internal_energy.value(), u * 1e3),
            ("s", st.entropy.value(), s * 1e3),
            ("cp", st.isobaric_heat_capacity.value(), cp * 1e3),
        ];
        for (name, got, want) in checks {
            let e = rel(got, want);
            worst = worst.max(e);
            assert!(
                e < 1e-8,
                "{name} at T={t} p={p}: got {got:e}, want {want:e}, rel {e:e}"
            );
        }
    }
    eprintln!("IF97 Table 15: worst relative error = {worst:e}");
}

/// c_p = (dh/dT)_p, checked with a central difference (relative 1e-6).
#[test]
fn cp_is_enthalpy_derivative() {
    for &(t, p) in &[(300.0, 0.0035e6), (500.0, 1.0e6), (700.0, 30.0e6)] {
        let h = 1e-3;
        let dh = (props(t + h, p).enthalpy.value() - props(t - h, p).enthalpy.value()) / (2.0 * h);
        let cp = props(t, p).isobaric_heat_capacity.value();
        assert!(rel(dh, cp) < 1e-6, "T={t} p={p}: dh/dT={dh} cp={cp}");
    }
}

/// v = (dg/dp)_T, checked numerically (relative 1e-6).
#[test]
fn specific_volume_is_gibbs_pressure_derivative() {
    for &(t, p) in &[(300.0, 0.0035e6), (700.0, 30.0e6)] {
        // Step relative to p: a fixed step of 100 Pa is too coarse at 3.5 kPa (the ideal-gas
        // term is 1/pi), and gives a 2.7e-4 truncation error there.
        let hp = 1.0e-4 * p;
        let dg_dp = (props(t, p + hp).gibbs_energy.value() - props(t, p - hp).gibbs_energy.value())
            / (2.0 * hp);
        let v = 1.0 / props(t, p).density.value();
        assert!(rel(dg_dp, v) < 1e-6, "T={t} p={p}: dg/dp={dg_dp} v={v}");
    }
}

#[test]
fn out_of_range_states_are_errors() {
    assert!(vapor::properties(Temperature::new(272.0), Pressure::new(1.0e3)).is_err());
    assert!(vapor::properties(Temperature::new(300.0), Pressure::new(101.0e6)).is_err());
}
