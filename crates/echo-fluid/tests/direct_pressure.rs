//! The direct pressure solve gives the same flow as the iterative one.
//!
//! Terms: PH-05-013

use echo_core::units::{Acceleration, Density, Length, Temperature, Time};
use echo_fluid::convection::Energy;
use echo_fluid::incompressible::{Grid, KinematicViscosity, PeriodicFlow, Solver};

#[test]
fn direct_and_iterative_pressure_agree() {
    let grid = Grid::new([12, 16, 10], [Length::new(0.1); 3], [true; 3]).unwrap();
    let run = |direct: bool| {
        let nu = KinematicViscosity::new(1e-2);
        let mut s = Solver::new(grid.clone(), Density::new(1.0), nu);
        s.set_pressure_tolerance(1e-12);
        if direct {
            assert!(s.use_direct_pressure());
        }
        s.set_body_field(1, |x| {
            let r2: f64 = x.iter().map(|v| (v.value() - 0.5).powi(2)).sum();
            Acceleration::new((-r2 / 0.04).exp())
        });
        for _ in 0..20 {
            let r = s.step(Time::new(0.02)).unwrap();
            assert!(r.max_divergence.value() < 1e-8);
        }
        s
    };
    let (a, b) = (run(true), run(false));
    let top = a
        .component_values(1)
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(top > 0.05);
    for c in 0..3 {
        for (x, y) in a.component_values(c).iter().zip(b.component_values(c)) {
            assert!((x - y).abs() < 1e-8 * top.max(1.0), "{x} {y}");
        }
    }
}

/// The fast periodic flow follows the reference solver and scalar transport.
#[test]
fn periodic_flow_matches_the_reference() {
    let grid = Grid::new([12, 15, 10], [Length::new(0.1); 3], [true; 3]).unwrap();
    let nu = KinematicViscosity::new(3e-3);
    let blob = |x: [Length; 3]| {
        let r2: f64 = x.iter().map(|v| (v.value() - 0.5).powi(2)).sum();
        (-r2 / 0.03).exp()
    };
    let mut slow = Solver::new(grid.clone(), Density::new(1.0), nu);
    slow.set_pressure_tolerance(1e-13);
    let mut heat = Energy::new(grid.clone(), nu);
    heat.set_field(|x| Temperature::new(blob(x)));
    let mut fast = PeriodicFlow::new(&grid, nu, nu).unwrap();
    fast.scalar = heat.values().to_vec();
    let dt = 0.02;
    for _ in 0..25 {
        let lift: Vec<f64> = (0..grid.cell_count())
            .map(|i| {
                let (x, y, z) = (i % 12, i / 12 % 15, i / 180);
                let below = x + 12 * ((y + 14) % 15 + 15 * z);
                heat.values()[i] + heat.values()[below]
            })
            .collect();
        slow.set_body_values(1, lift.clone());
        slow.step(Time::new(dt)).unwrap();
        heat.step(dt, &|c, p| slow.face_velocity(c, p).value());
        let none = vec![0.0; lift.len()];
        fast.step(dt, &[none.clone(), lift, none]);
    }
    let top = fast.velocity[1].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(top > 0.1, "{top}");
    for c in 0..3 {
        for (x, y) in slow.component_values(c).iter().zip(&fast.velocity[c]) {
            assert!((x - y).abs() < 1e-9, "{c}: {x} {y}");
        }
    }
    for (x, y) in heat.values().iter().zip(&fast.scalar) {
        assert!((x - y).abs() < 1e-9, "{x} {y}");
    }
}
