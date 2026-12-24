//! Model tests for gauge invariance and the one-dimensional light cone (T-0331).
//!
//! Terms: PH-01-035, PH-01-038

use echo_core::units::{Length, Velocity};
use echo_validate::foundations_b::fields::{
    UniformEm, gauge_chi, gauge_chi_dt, gauge_chi_dx, gauge_chi_dy, gauge_transformed_fields,
    uniform_fields, wave_cone,
};

#[test]
fn potential_fields_are_uniform_and_gauge_invariant() {
    let base = UniformEm {
        e0: 1000.0,
        b0: 5.0e-5,
    };
    let (x, y, t, eps) = (0.4, 0.3, 0.37, 0.05);
    let f0 = uniform_fields(&base, x, y, t, eps);
    assert!((f0.e[0] - base.e0).abs() / base.e0 < 1e-12);
    assert!(f0.e[1].abs() < 1e-9);
    assert!(f0.e[2].abs() < 1e-9);
    assert!((f0.b[2] - base.b0).abs() / base.b0 < 1e-12);

    let f1 = gauge_transformed_fields(&base, x, y, t, eps);
    for i in 0..3 {
        assert!(
            (f1.e[i] - f0.e[i]).abs() / base.e0 < 1e-12,
            "E[{i}] changed: {} -> {}",
            f0.e[i],
            f1.e[i]
        );
        assert!(
            (f1.b[i] - f0.b[i]).abs() / base.b0 < 1e-12,
            "B[{i}] changed: {} -> {}",
            f0.b[i],
            f1.b[i]
        );
    }

    // The analytic derivatives must agree with central differences of chi.
    let h = 1e-5;
    let dt_num = (gauge_chi(x, y, t + h) - gauge_chi(x, y, t - h)) / (2.0 * h);
    let dx_num = (gauge_chi(x + h, y, t) - gauge_chi(x - h, y, t)) / (2.0 * h);
    let dy_num = (gauge_chi(x, y + h, t) - gauge_chi(x, y - h, t)) / (2.0 * h);
    assert!((dt_num - gauge_chi_dt(x, y, t)).abs() < 1e-14);
    assert!((dx_num - gauge_chi_dx(x, y, t)).abs() < 1e-13);
    assert!((dy_num - gauge_chi_dy(x, y, t)).abs() < 1e-13);
}

#[test]
fn leapfrog_wave_has_compact_light_cone_and_exact_delay() {
    let c = Velocity::new(2.0);
    let dx = Length::new(0.5);
    let steps = 20usize;
    let sensor_cells = 4usize;
    let cone = wave_cone(c, dx, steps, sensor_cells).unwrap();

    // Outside |x| > c t the field is exactly zero (discrete domain of dependence).
    for (n, row) in cone.fields.iter().enumerate() {
        let t = cone.times[n];
        for (&x, &u) in cone.xs.iter().zip(row) {
            if x.abs() > 2.0 * t + 0.25 {
                assert_eq!(u, 0.0, "nonzero field outside cone at n={n}, x={x}: {u}");
            }
        }
    }
    // Sensor at 2 m: arrival at 1 s = 4 cells * (dx/c).
    assert_eq!(cone.sensor_values[sensor_cells - 1], 0.0);
    assert!(cone.sensor_values[sensor_cells] != 0.0);
    let first = cone
        .sensor_values
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, v)| v.abs() > 0.0)
        .map(|(i, _)| i)
        .unwrap();
    assert_eq!(first, sensor_cells);
    let expected_delay = 2.0 / 2.0;
    assert!((cone.times[first] - expected_delay).abs() / expected_delay < 1e-12);

    // SI speed: first arrival at 1 m equals 1 / 299792458 s.
    let c_si = Velocity::new(299_792_458.0);
    let dx_si = Length::new(0.05);
    let cone_si = wave_cone(c_si, dx_si, 30, 20).unwrap();
    let expected = 1.0 / 299_792_458.0;
    assert!((cone_si.times[20] - expected).abs() / expected < 1e-12);
    assert!(cone_si.sensor_values[19] == 0.0);
    assert!(cone_si.sensor_values[20] != 0.0);

    assert!(wave_cone(Velocity::new(0.0), dx, steps, sensor_cells).is_err());
    assert!(wave_cone(c, Length::new(0.0), steps, sensor_cells).is_err());
    assert!(wave_cone(c, dx, 0, sensor_cells).is_err());
}
