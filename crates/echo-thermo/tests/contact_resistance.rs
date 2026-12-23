//! 接触熱抵抗（CMY 式、真実接触点、複合壁の定常解と過渡の収束）の検査（PH-06-038）。
//!
//! 期待値は独立に計算した相関式・解析解、格子と時間刻みを変えた収束次数。
//!
//! Terms: PH-06-038

use echo_core::units::{Area, Density, Length, Pressure, Temperature, Time};
use echo_thermo::contact::resistance::{
    ContactModel, contact_conductance, contact_spot_radius, harmonic_mean_conductivity,
    true_contact_area, true_contact_area_fraction,
};
use echo_thermo::contact::transient::{
    ContactTransientProblem, Slab, simulate_contact_transient, steady_contact_slabs,
};
use echo_thermo::contact::{Conductivity, HeatTransferCoefficient, SpecificHeat};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn model() -> ContactModel {
    ContactModel {
        rms_roughness: Length::new(1.0e-6),
        slope: 0.1,
        hardness: Pressure::new(1.0e9),
        coefficient: 1.25,
        pressure_exponent: 0.95,
    }
}

fn copper() -> Slab {
    Slab {
        thickness: Length::new(0.02),
        conductivity: Conductivity::new(400.0),
        density: Density::new(8960.0),
        specific_heat: SpecificHeat::new(385.0),
    }
}

fn steel() -> Slab {
    Slab {
        thickness: Length::new(0.01),
        conductivity: Conductivity::new(50.0),
        density: Density::new(7800.0),
        specific_heat: SpecificHeat::new(490.0),
    }
}

#[test]
fn cmy_conductance_matches_scaling_and_limits() {
    let m = model();
    let p = Pressure::new(1.0e6);
    let k1 = Conductivity::new(200.0);
    let k2 = Conductivity::new(50.0);
    let ks = harmonic_mean_conductivity(k1, k2).expect("valid");
    assert!(rel(ks.value(), 2.0 * 200.0 * 50.0 / 250.0) < 1e-12);
    let equal = harmonic_mean_conductivity(Conductivity::new(50.0), Conductivity::new(50.0))
        .expect("valid")
        .value();
    assert!(rel(equal, 50.0) < 1e-14);

    let h = contact_conductance(ks, p, &m).expect("valid").value();
    let expected = 1.25 * ks.value() * (0.1 / 1.0e-6) * (1.0e6 / 1.0e9_f64).powf(0.95);
    assert!(rel(h, expected) < 1e-12);

    // Doubling pressure multiplies h by 2^0.95.
    let h2 = contact_conductance(ks, Pressure::new(2.0e6), &m)
        .expect("valid")
        .value();
    assert!(rel(h2 / h, 2.0_f64.powf(0.95)) < 1e-12);
    // Doubling roughness halves h; tripling slope triples h.
    let mut rough = m;
    rough.rms_roughness = Length::new(2.0e-6);
    let h_rough = contact_conductance(ks, p, &rough).expect("valid").value();
    assert!(rel(h_rough / h, 0.5) < 1e-12);
    let mut steep = m;
    steep.slope = 0.3;
    let h_steep = contact_conductance(ks, p, &steep).expect("valid").value();
    assert!(rel(h_steep / h, 3.0) < 1e-12);
    // Linear in mean conductivity.
    let h_k = contact_conductance(Conductivity::new(2.0 * ks.value()), p, &m)
        .expect("valid")
        .value();
    assert!(rel(h_k, 2.0 * h) < 1e-12);
    // Zero pressure gives zero conductance; pressure above hardness is rejected.
    assert!(
        contact_conductance(ks, Pressure::new(0.0), &m)
            .expect("valid")
            .value()
            == 0.0
    );
    assert!(contact_conductance(ks, Pressure::new(1.1e9), &m).is_err());
    assert!(contact_conductance(ks, Pressure::new(-1.0), &m).is_err());
    let mut bad = m;
    bad.rms_roughness = Length::new(0.0);
    assert!(contact_conductance(ks, p, &bad).is_err());
    assert!(harmonic_mean_conductivity(Conductivity::new(0.0), k2).is_err());
}

#[test]
fn true_contact_area_and_spot_radius_scale_correctly() {
    let hardness = Pressure::new(1.0e9);
    let pressure = Pressure::new(2.0e6);
    let frac = true_contact_area_fraction(pressure, hardness).expect("valid");
    assert!(rel(frac, 0.002) < 1e-14);
    let apparent = Area::new(1.0e-4);
    let real = true_contact_area(pressure, hardness, apparent).expect("valid");
    assert!(rel(real.value(), 0.002 * 1.0e-4) < 1e-14);
    let r100 = contact_spot_radius(real, 100).expect("valid").value();
    let r400 = contact_spot_radius(real, 400).expect("valid").value();
    assert!(rel(r100, (0.002e-4 / (std::f64::consts::PI * 100.0)).sqrt()) < 1e-14);
    // Four times as many equal spots gives half the radius.
    assert!(rel(r400 / r100, 0.5) < 1e-14);
    assert!(true_contact_area_fraction(Pressure::new(1.1e9), hardness).is_err());
    assert!(true_contact_area_fraction(pressure, Pressure::new(0.0)).is_err());
    assert!(contact_spot_radius(real, 0).is_err());
    assert!(true_contact_area(pressure, hardness, Area::new(0.0)).is_err());
}

#[test]
fn steady_composite_slabs_match_analytic_solution() {
    let left = copper();
    let right = steel();
    let h = HeatTransferCoefficient::new(5000.0);
    let t_left = Temperature::new(400.0);
    let t_right = Temperature::new(300.0);
    let s = steady_contact_slabs(&left, &right, h, t_left, t_right).expect("valid");
    let expected_q = 100.0
        / (left.thickness.value() / left.conductivity.value()
            + 1.0 / h.value()
            + right.thickness.value() / right.conductivity.value());
    assert!(rel(s.heat_flux.value(), expected_q) < 1e-14);
    eprintln!(
        "steady contact: q={:.6e} W/m2, T_left_face={:.6} K, T_right_face={:.6} K, jump={:.6} K",
        s.heat_flux.value(),
        s.left_interface_temperature.value(),
        s.right_interface_temperature.value(),
        s.temperature_jump.value()
    );
    let expected_left_face =
        400.0 - expected_q * left.thickness.value() / left.conductivity.value();
    let expected_right_face =
        300.0 + expected_q * right.thickness.value() / right.conductivity.value();
    assert!(rel(s.left_interface_temperature.value(), expected_left_face) < 1e-12);
    assert!(rel(s.right_interface_temperature.value(), expected_right_face) < 1e-12);
    assert!(rel(s.temperature_jump.value(), expected_q / h.value()) < 1e-12);
    assert!(s.temperature_jump.value() > 0.0);

    // Reversing the boundary temperatures reverses flux and jump.
    let rev = steady_contact_slabs(&left, &right, h, t_right, t_left).expect("valid");
    assert!(rel(rev.heat_flux.value(), -expected_q) < 1e-14);
    assert!(rel(rev.temperature_jump.value(), -s.temperature_jump.value()) < 1e-12);

    // Large conductance approaches a continuous interface.
    let huge = steady_contact_slabs(
        &left,
        &right,
        HeatTransferCoefficient::new(1.0e15),
        t_left,
        t_right,
    )
    .expect("valid");
    assert!(huge.temperature_jump.value().abs() < 1e-8);

    // Different property ordering changes the interface temperature even though
    // the total series resistance (and hence the heat flux) is unchanged.
    let swapped = steady_contact_slabs(&right, &left, h, t_left, t_right).expect("valid");
    assert!(rel(swapped.heat_flux.value(), expected_q) < 1e-14);
    assert!(
        (swapped.left_interface_temperature.value() - s.left_interface_temperature.value()).abs()
            > 10.0
    );

    let mut bad = left;
    bad.thickness = Length::new(0.0);
    assert!(steady_contact_slabs(&bad, &right, h, t_left, t_right).is_err());
    assert!(
        steady_contact_slabs(
            &left,
            &right,
            HeatTransferCoefficient::new(0.0),
            t_left,
            t_right
        )
        .is_err()
    );
}

fn transient_problem(
    cells_left: usize,
    cells_right: usize,
    dt: f64,
    steps: usize,
) -> ContactTransientProblem {
    ContactTransientProblem {
        left: copper(),
        right: steel(),
        conductance: HeatTransferCoefficient::new(5000.0),
        left_boundary_temperature: Temperature::new(400.0),
        right_boundary_temperature: Temperature::new(300.0),
        initial_left_temperature: Temperature::new(400.0),
        initial_right_temperature: Temperature::new(300.0),
        left_cells: cells_left,
        right_cells: cells_right,
        time_step: Time::new(dt),
        steps,
    }
}

#[test]
fn transient_converges_to_steady_analytic_solution() {
    let problem = transient_problem(16, 16, 0.02, 1000);
    let result = simulate_contact_transient(&problem).expect("valid");
    let steady = steady_contact_slabs(
        &copper(),
        &steel(),
        problem.conductance,
        problem.left_boundary_temperature,
        problem.right_boundary_temperature,
    )
    .expect("valid");
    assert!(
        rel(result.interface_flux.value(), steady.heat_flux.value()) < 1e-3,
        "flux={} steady={}",
        result.interface_flux.value(),
        steady.heat_flux.value()
    );
    assert!(
        (result.left_interface_temperature.value() - steady.left_interface_temperature.value())
            .abs()
            < 0.05,
        "T_left_face={} steady={}",
        result.left_interface_temperature.value(),
        steady.left_interface_temperature.value()
    );
    assert!(
        (result.right_interface_temperature.value() - steady.right_interface_temperature.value())
            .abs()
            < 0.05
    );
    assert!(
        rel(
            result.interface_jump.value(),
            steady.temperature_jump.value()
        ) < 1e-3,
        "jump={} steady={}",
        result.interface_jump.value(),
        steady.temperature_jump.value()
    );
    assert!((result.time.value() - 20.0).abs() < 1e-12);
    assert_eq!(result.left_temperatures.len(), 16);
    assert_eq!(result.right_temperatures.len(), 16);
}

#[test]
fn transient_converges_in_space_and_time() {
    // Spatial convergence: compare each grid to a fine-grid transient reference
    // at the same time and time step.
    let dt_space = 0.0005;
    let steps_space = 100; // final time 0.05 s
    let reference_problem = transient_problem(256, 256, dt_space, steps_space);
    let reference = simulate_contact_transient(&reference_problem).expect("valid");

    let eval_error = |cells: usize| -> f64 {
        let p = transient_problem(cells, cells, dt_space, steps_space);
        let res = simulate_contact_transient(&p).expect("valid");
        let dx1 = copper().thickness.value() / cells as f64;
        let dx2 = steel().thickness.value() / cells as f64;
        let mut worst = 0.0_f64;
        for (i, t) in res.left_temperatures.iter().enumerate() {
            let x = (i as f64 + 0.5) * dx1;
            let ref_val = interp_left(&reference, x);
            worst = worst.max((t.value() - ref_val).abs());
        }
        for (j, t) in res.right_temperatures.iter().enumerate() {
            let x = copper().thickness.value() + (j as f64 + 0.5) * dx2;
            let ref_val = interp_right(&reference, x);
            worst = worst.max((t.value() - ref_val).abs());
        }
        worst
    };
    let e8 = eval_error(8);
    let e16 = eval_error(16);
    let e32 = eval_error(32);
    let order_space = (e8 / e16).log2();
    let order_space2 = (e16 / e32).log2();
    eprintln!("spatial errors: {e8:e}, {e16:e}, {e32:e}; orders {order_space}, {order_space2}");
    assert!(
        (1.6..2.5).contains(&order_space) && (1.6..2.5).contains(&order_space2),
        "spatial order {order_space}, {order_space2}"
    );
    assert!(e32 < e8 / 8.0);

    // Temporal convergence (Crank-Nicolson, order 2) at fixed grid.
    let total_time = 0.4;
    let run = |steps: usize| -> Vec<f64> {
        let dt = total_time / steps as f64;
        let p = transient_problem(16, 16, dt, steps);
        let r = simulate_contact_transient(&p).expect("valid");
        r.left_temperatures
            .iter()
            .chain(r.right_temperatures.iter())
            .map(|t| t.value())
            .collect()
    };
    let reference_t = run(320);
    let err = |v: &[f64]| -> f64 {
        v.iter()
            .zip(reference_t.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
    };
    let e20 = err(&run(20));
    let e40 = err(&run(40));
    let e80 = err(&run(80));
    let order_t1 = (e20 / e40).log2();
    let order_t2 = (e40 / e80).log2();
    eprintln!("temporal errors: {e20:e}, {e40:e}, {e80:e}; orders {order_t1}, {order_t2}");
    assert!(
        (1.6..2.5).contains(&order_t1) && (1.6..2.5).contains(&order_t2),
        "temporal order {order_t1}, {order_t2}"
    );
    assert!(e80 < e20 / 4.0);

    // Properties differing strongly between the sides are accepted.
    let mut swapped = transient_problem(10, 20, 0.01, 5);
    swapped.left = steel();
    swapped.right = copper();
    let r = simulate_contact_transient(&swapped).expect("valid");
    assert_eq!(r.left_temperatures.len(), 10);
    assert_eq!(r.right_temperatures.len(), 20);
    assert!((r.time.value() - 0.05).abs() < 1e-12);
}

fn interp_left(res: &echo_thermo::contact::transient::ContactTransientResult, x: f64) -> f64 {
    let xs: Vec<f64> = res.left_positions.iter().map(|p| p.value()).collect();
    interpolate(&xs, &res.left_temperatures, x)
}

fn interp_right(res: &echo_thermo::contact::transient::ContactTransientResult, x: f64) -> f64 {
    let xs: Vec<f64> = res.right_positions.iter().map(|p| p.value()).collect();
    interpolate(&xs, &res.right_temperatures, x)
}

fn interpolate(xs: &[f64], ts: &[echo_core::units::Temperature], x: f64) -> f64 {
    // The reference grid has 128 cells per slab; a coarse-grid cell centre
    // generally lies between two reference cell centres. Linear interpolation
    // of the reference solution is adequate (the temporal/spatial error we
    // measure is much larger than the interpolation error).
    if x <= xs[0] {
        return ts[0].value();
    }
    if x >= xs[xs.len() - 1] {
        return ts[ts.len() - 1].value();
    }
    let idx = xs
        .partition_point(|&v| v <= x)
        .saturating_sub(1)
        .min(xs.len() - 2);
    let w = (x - xs[idx]) / (xs[idx + 1] - xs[idx]);
    ts[idx].value() * (1.0 - w) + ts[idx + 1].value() * w
}

#[test]
fn transient_rejects_invalid_inputs() {
    let base = transient_problem(8, 8, 0.01, 10);
    let mut p = base;
    p.left_cells = 0;
    assert!(simulate_contact_transient(&p).is_err());
    let mut p = base;
    p.right_cells = 0;
    assert!(simulate_contact_transient(&p).is_err());
    let mut p = base;
    p.steps = 0;
    assert!(simulate_contact_transient(&p).is_err());
    let mut p = base;
    p.time_step = Time::new(0.0);
    assert!(simulate_contact_transient(&p).is_err());
    let mut p = base;
    p.conductance = HeatTransferCoefficient::new(0.0);
    assert!(simulate_contact_transient(&p).is_err());
    let mut p = base;
    p.left.conductivity = Conductivity::new(0.0);
    assert!(simulate_contact_transient(&p).is_err());
}
