//! IAPWS-IF97 region 1（液体の水）の検査。
//!
//! 比較対象は R7-97(2012) の Table 5（印刷された全桁）と、熱力学の整合（数値微分）。

use echo_core::units::{Pressure, Temperature};
use echo_thermo::water::WaterError;
use echo_thermo::water::liquid::{self, LiquidProperties};

fn props(t: f64, p: f64) -> LiquidProperties {
    liquid::properties(Temperature::new(t), Pressure::new(p)).expect("state in region 1")
}

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// R7-97(2012) Table 5: (T K, p Pa, v m^3/kg, h J/kg, u J/kg, s J/(kg K), cp J/(kg K)).
const TABLE5: [(f64, f64, f64, f64, f64, f64, f64); 3] = [
    (
        300.0,
        3.0e6,
        0.100_215_168e-2,
        0.115_331_273e6,
        0.112_324_818e6,
        0.392_294_792e3,
        0.417_301_218e4,
    ),
    (
        300.0,
        80.0e6,
        0.971_180_894e-3,
        0.184_142_828e6,
        0.106_448_356e6,
        0.368_563_852e3,
        0.401_008_987e4,
    ),
    (
        500.0,
        3.0e6,
        0.120_241_800e-2,
        0.975_542_239e6,
        0.971_934_985e6,
        0.258_041_912e4,
        0.465_580_682e4,
    ),
];

/// Table 5 check values reproduce to the printed digits (relative 1e-8 covers the 9-digit print).
#[test]
fn table5_check_values_match_printed_digits() {
    let mut worst: f64 = 0.0;
    for &(t, p, v, h, u, s, cp) in TABLE5.iter() {
        let st = props(t, p);
        let errs = [
            rel(1.0 / st.density.value(), v),
            rel(st.enthalpy.value(), h),
            rel(st.internal_energy.value(), u),
            rel(st.entropy.value(), s),
            rel(st.isobaric_heat_capacity.value(), cp),
        ];
        for e in errs {
            worst = worst.max(e);
            assert!(e < 1e-8, "T={t} p={p}: relative error {e:e}");
        }
    }
    eprintln!("IF97 Table 5: worst relative error = {worst:e}");
}

/// Triple point: the saturated liquid has u = s = 0 by convention, h = 0.611 783 J/kg (IF97 Eq. 10).
/// The residual of s and u comes from the 15-digit coefficients (the document adjusts n3, n4 for
/// this condition); it is reported, not hidden.
#[test]
fn triple_point_reference_state() {
    let st = props(273.16, 611.657);
    assert!(
        (st.enthalpy.value() - 0.611_783).abs() < 1e-5,
        "h = {}",
        st.enthalpy.value()
    );
    eprintln!(
        "IF97 triple point residuals: u = {:e} J/kg, s = {:e} J/(kg K)",
        st.internal_energy.value(),
        st.entropy.value()
    );
    assert!(
        st.internal_energy.value().abs() < 1e-3,
        "u = {}",
        st.internal_energy.value()
    );
    assert!(
        st.entropy.value().abs() < 1e-4,
        "s = {}",
        st.entropy.value()
    );
}

/// c_p = (dh/dT)_p, checked with a central difference (relative 1e-6).
#[test]
fn cp_is_enthalpy_derivative() {
    for &(t, p) in &[
        (280.0, 0.1e6),
        (300.0, 3.0e6),
        (350.0, 50.0e6),
        (450.0, 10.0e6),
    ] {
        let h = 1e-3;
        let dh = (props(t + h, p).enthalpy.value() - props(t - h, p).enthalpy.value()) / (2.0 * h);
        let cp = props(t, p).isobaric_heat_capacity.value();
        assert!(rel(dh, cp) < 1e-6, "T={t} p={p}: dh/dT={dh} cp={cp}");
    }
}

/// Maxwell relation (ds/dp)_T = -(dv/dT)_p, checked numerically (relative 1e-6).
#[test]
fn maxwell_relation_holds() {
    for &(t, p) in &[(280.0, 0.1e6), (300.0, 3.0e6), (350.0, 50.0e6)] {
        let hp = 1.0e3; // Pa (large enough that the entropy difference is not round-off)
        let ht = 1e-3; // K
        let ds_dp =
            (props(t, p + hp).entropy.value() - props(t, p - hp).entropy.value()) / (2.0 * hp);
        let dv_dt = (1.0 / props(t + ht, p).density.value()
            - 1.0 / props(t - ht, p).density.value())
            / (2.0 * ht);
        assert!(
            rel(ds_dp, -dv_dt) < 1e-6,
            "T={t} p={p}: ds/dp={ds_dp} -dv/dT={}",
            -dv_dt
        );
    }
}

/// v = (dg/dp)_T, checked numerically (relative 1e-6).
#[test]
fn specific_volume_is_gibbs_pressure_derivative() {
    for &(t, p) in &[(300.0, 3.0e6), (320.0, 20.0e6)] {
        let hp = 1.0;
        let dg_dp = (props(t, p + hp).gibbs_energy.value() - props(t, p - hp).gibbs_energy.value())
            / (2.0 * hp);
        let v = 1.0 / props(t, p).density.value();
        assert!(rel(dg_dp, v) < 1e-6, "T={t} p={p}: dg/dp={dg_dp} v={v}");
    }
}

/// Out-of-range states are errors, not extrapolations.
#[test]
fn out_of_range_states_are_errors() {
    let cases = [
        (272.0, 0.1e6),
        (624.0, 1.0e6),
        (300.0, 0.0),
        (300.0, 100.1e6),
    ];
    for (t, p) in cases {
        let r = liquid::properties(Temperature::new(t), Pressure::new(p));
        assert!(
            matches!(r, Err(WaterError::OutOfRange { .. })),
            "T={t} p={p}: {r:?}"
        );
    }
}
