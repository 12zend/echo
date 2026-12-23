//! 氷 Ih（IAPWS R10-06(2009)）の検査。
//!
//! 比較対象は R10-06 の Table 6（印刷された全桁）と、熱力学の整合（数値微分）。
//! 基準状態は IAPWS-95 の s0 を使うので、Table 6 の値と同じ基準で比べる。

use echo_core::units::{Pressure, Temperature};
use echo_thermo::water::WaterError;
use echo_thermo::water::ice::{self, IceProperties};

fn props(t: f64, p: f64) -> IceProperties {
    ice::properties(Temperature::new(t), Pressure::new(p)).expect("state in ice Ih range")
}

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// One row of R10-06(2009) Table 6: `(T K, p Pa)` and the printed values.
struct CheckRow {
    t: f64,
    p: f64,
    g: f64,
    dg_dp: f64,
    dg_dt: f64,
    h: f64,
    u: f64,
    cp: f64,
    rho: f64,
}

/// Table 6 columns: triple point, normal-pressure melting point, and (100 K, 100 MPa).
const TABLE6: [CheckRow; 3] = [
    CheckRow {
        t: 273.16,
        p: 611.657,
        g: 0.611_784_135,
        dg_dp: 0.109_085_812_737e-2,
        dg_dt: 0.122_069_433_940e4,
        h: -0.333_444_253_966e6,
        u: -0.333_444_921_197e6,
        cp: 0.209_678_431_622e4,
        rho: 0.916_709_492_200e3,
    },
    CheckRow {
        t: 273.152_519,
        p: 101_325.0,
        g: 0.101_342_740_69e3,
        dg_dp: 0.109_084_388_214e-2,
        dg_dt: 0.122_076_932_550e4,
        h: -0.333_354_873_637e6,
        u: -0.333_465_403_393e6,
        cp: 0.209_671_391_024e4,
        rho: 0.916_721_463_419e3,
    },
    CheckRow {
        t: 100.0,
        p: 100.0e6,
        g: -0.222_296_513_088e6,
        dg_dp: 0.106_193_389_260e-2,
        dg_dt: 0.261_195_122_589e4,
        h: -0.483_491_635_676e6,
        u: -0.589_685_024_936e6,
        cp: 0.866_333_195_517e3,
        rho: 0.941_678_203_297e3,
    },
];

/// Table 6 check values, compared at the printed digits. The tolerance is set per quantity
/// by the number of printed significant digits (about 1e-9 relative for g and h).
#[test]
fn table6_check_values_match_printed_digits() {
    let mut worst: f64 = 0.0;
    for row in TABLE6.iter() {
        let st = props(row.t, row.p);
        let s_printed = -row.dg_dt;
        let checks = [
            ("g", st.gibbs_energy.value(), row.g, 1e-9),
            ("s", st.entropy.value(), s_printed, 1e-9),
            ("h", st.enthalpy.value(), row.h, 1e-9),
            ("u", st.internal_energy.value(), row.u, 1e-9),
            ("cp", st.isobaric_heat_capacity.value(), row.cp, 1e-9),
            ("rho", st.density.value(), row.rho, 1e-9),
        ];
        for (name, got, want, tol) in checks {
            let e = rel(got, want);
            worst = worst.max(e);
            assert!(
                e < tol,
                "{name} at T={} p={}: got {got:e}, want {want:e}, rel {e:e}",
                row.t,
                row.p
            );
        }
        // (dg/dp)_T is the specific volume.
        let v = 1.0 / st.density.value();
        assert!(rel(v, row.dg_dp) < 1e-9, "v at T={} p={}", row.t, row.p);
    }
    eprintln!("R10-06 Table 6: worst relative error = {worst:e}");
}

/// c_p = (dh/dT)_p, checked with a central difference (relative 1e-6).
#[test]
fn cp_is_enthalpy_derivative() {
    for &(t, p) in &[(250.0, 0.1e6), (260.0, 50.0e6), (270.0, 1.0e6)] {
        let h = 1e-3;
        let dh = (props(t + h, p).enthalpy.value() - props(t - h, p).enthalpy.value()) / (2.0 * h);
        let cp = props(t, p).isobaric_heat_capacity.value();
        assert!(rel(dh, cp) < 1e-6, "T={t} p={p}: dh/dT={dh} cp={cp}");
    }
}

/// v = (dg/dp)_T, checked numerically (relative 1e-6).
#[test]
fn specific_volume_is_gibbs_pressure_derivative() {
    for &(t, p) in &[(250.0, 0.1e6), (260.0, 50.0e6)] {
        let hp = 1.0e3;
        let dg_dp = (props(t, p + hp).gibbs_energy.value() - props(t, p - hp).gibbs_energy.value())
            / (2.0 * hp);
        let v = 1.0 / props(t, p).density.value();
        assert!(rel(dg_dp, v) < 1e-6, "T={t} p={p}: dg/dp={dg_dp} v={v}");
    }
}

/// Out-of-range states are errors.
#[test]
fn out_of_range_states_are_errors() {
    let cases = [(273.5, 0.1e6), (250.0, 211.0e6), (250.0, -1.0)];
    for (t, p) in cases {
        let r = ice::properties(Temperature::new(t), Pressure::new(p));
        assert!(
            matches!(r, Err(WaterError::OutOfRange { .. })),
            "T={t} p={p}"
        );
    }
}
