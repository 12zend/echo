//! Vertical ice temperature (Robin solution) and Arrhenius flow coefficient (PH-10-015).

use echo_core::units::{Length, Temperature, Velocity};
use echo_hydro::glacier::temperature::{
    ThermalDiffusivity, arrhenius_flow_coefficient, robin_temperature, solve_vertical_temperature,
};

const T_S: f64 = 250.0;
const T_B: f64 = 270.0;
const H: f64 = 1000.0;
const KAPPA: f64 = 1.1e-6;
const W: f64 = 3.1709791983764586e-9; // 0.1 m yr^-1 downward advection

#[test]
fn robin_temperature_limits_and_analytic_points() {
    let kappa = ThermalDiffusivity::new(KAPPA);
    let h = Length::new(H);
    // Zero advection is the linear profile.
    for z in [0.0, 123.0, 500.0, 1000.0] {
        let t = robin_temperature(
            Temperature::new(T_S),
            Temperature::new(T_B),
            h,
            Velocity::new(0.0),
            kappa,
            Length::new(z),
        )
        .unwrap()
        .value();
        let expected = T_S + (T_B - T_S) * z / H;
        assert!((t - expected).abs() < 1e-12, "z={z}: {t} vs {expected}");
    }
    // Non-zero advection: compare with the closed form independently.
    let w = Velocity::new(W);
    let pe = W * H / KAPPA;
    for z in [100.0, 350.0, 700.0] {
        let t = robin_temperature(
            Temperature::new(T_S),
            Temperature::new(T_B),
            h,
            w,
            kappa,
            Length::new(z),
        )
        .unwrap()
        .value();
        let expected = T_S + (T_B - T_S) * ((pe * z / H).exp() - 1.0) / (pe.exp() - 1.0);
        assert!((t - expected).abs() < 1e-9, "z={z}: {t} vs {expected}");
    }
    // Downward advection (Pe > 0) keeps the interior colder than the linear profile.
    let mid = robin_temperature(
        Temperature::new(T_S),
        Temperature::new(T_B),
        h,
        w,
        kappa,
        Length::new(H / 2.0),
    )
    .unwrap()
    .value();
    assert!(mid < 0.5 * (T_S + T_B), "mid={mid}");
    // Reversing advection warms the interior relative to linear (symmetry).
    let mid_up = robin_temperature(
        Temperature::new(T_S),
        Temperature::new(T_B),
        h,
        Velocity::new(-W),
        kappa,
        Length::new(H / 2.0),
    )
    .unwrap()
    .value();
    assert!((mid + mid_up - (T_S + T_B)).abs() < 1e-9, "{mid} {mid_up}");
    // Invalid depth.
    assert!(
        robin_temperature(
            Temperature::new(T_S),
            Temperature::new(T_B),
            h,
            w,
            kappa,
            Length::new(H + 1.0),
        )
        .is_err()
    );
}

#[test]
fn vertical_finite_difference_converges_second_order_to_robin() {
    let kappa = ThermalDiffusivity::new(KAPPA);
    let w = Velocity::new(W);
    let h = Length::new(H);
    let max_error = |intervals: usize| -> f64 {
        let profile = solve_vertical_temperature(
            Temperature::new(T_S),
            Temperature::new(T_B),
            h,
            w,
            kappa,
            intervals,
        )
        .unwrap();
        assert_eq!(profile.len(), intervals + 1);
        let mut err = 0.0_f64;
        for (i, value) in profile.iter().enumerate() {
            let z = Length::new(H * i as f64 / intervals as f64);
            let exact =
                robin_temperature(Temperature::new(T_S), Temperature::new(T_B), h, w, kappa, z)
                    .unwrap()
                    .value();
            err = err.max((value.value() - exact).abs());
        }
        err / (T_B - T_S)
    };
    let e1 = max_error(20);
    let e2 = max_error(40);
    let e3 = max_error(80);
    let r1 = (e1 / e2).log2();
    let r2 = (e2 / e3).log2();
    eprintln!("Robin FD errors: {e1:e} {e2:e} {e3:e}, orders {r1} {r2}");
    assert!(e1 < 1e-3 && e3 < e1 / 10.0);
    assert!(r1 > 1.9 && r1 < 2.1, "order1={r1}");
    assert!(r2 > 1.9 && r2 < 2.1, "order2={r2}");
}

#[test]
fn arrhenius_ratio_matches_activation_energy() {
    let a0 = 1.0e-24;
    let q = 6.0e4;
    let r_gas = 8.314;
    let t1 = 253.15; // -20 C
    let t2 = 263.15; // -10 C
    let a1 = arrhenius_flow_coefficient(a0, q, Temperature::new(t1), r_gas).unwrap();
    let a2 = arrhenius_flow_coefficient(a0, q, Temperature::new(t2), r_gas).unwrap();
    let expected_ratio = (-q / r_gas * (1.0 / t2 - 1.0 / t1)).exp();
    let ratio = a2 / a1;
    assert!((ratio - expected_ratio).abs() / expected_ratio < 1e-12);
    assert!(ratio > 1.0);
    assert!(arrhenius_flow_coefficient(a0, q, Temperature::new(0.0), r_gas).is_err());
    assert!(arrhenius_flow_coefficient(0.0, q, Temperature::new(260.0), r_gas).is_err());
}
