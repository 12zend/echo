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
    let mut fast = PeriodicFlow::new(&grid, nu, nu, 1).unwrap();
    fast.scalars[0] = heat.values().to_vec();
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
    #[allow(clippy::needless_range_loop)]
    for c in 0..3 {
        for (x, y) in slow.component_values(c).iter().zip(&fast.velocity[c]) {
            assert!((x - y).abs() < 1e-9, "{c}: {x} {y}");
        }
    }
    for (x, y) in heat.values().iter().zip(&fast.scalars[0]) {
        assert!((x - y).abs() < 1e-9, "{x} {y}");
    }
}

/// With a floor and a lid the flow stays inside, without sources, and keeps its heat.
#[test]
fn a_closed_height_holds_the_gas() {
    let n = [12, 16, 10];
    let grid = Grid::new(n, [Length::new(0.1); 3], [true, false, true]).unwrap();
    let nu = KinematicViscosity::new(1e-3);
    let mut flow = PeriodicFlow::new(&grid, nu, nu, 1).unwrap();
    let cells = n.iter().product::<usize>();
    flow.scalars[0] = (0..cells)
        .map(|i| {
            if i / 12 % 16 < 4 && i % 12 < 5 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let heat = |f: &PeriodicFlow| f.scalars[0].iter().sum::<f64>();
    let (before, dt) = (heat(&flow), 0.02);
    let height = |f: &PeriodicFlow| {
        let s = f.scalars[0].iter().enumerate();
        s.map(|(i, s)| s * (i / 12 % 16) as f64).sum::<f64>() / before
    };
    let start = height(&flow);
    for _ in 0..100 {
        flow.update_eddy(0.17, |_, _, _| 0.0);
        let s = &flow.scalars[0];
        let lift = (0..cells)
            .map(|i| {
                if i / 12 % 16 == 0 {
                    0.0
                } else {
                    0.5 * (s[i] + s[i - 12])
                }
            })
            .collect();
        flow.step(dt, &[vec![0.0; cells], lift, vec![0.0; cells]]);
    }
    let [u, v, w] = &flow.velocity;
    let mut worst = 0.0_f64;
    for i in 0..cells {
        let (x, y, z) = (i % 12, i / 12 % 16, i / 192);
        let at = |x: usize, y: usize, z: usize| x % 12 + 12 * (y + 16 * (z % 10));
        let above = if y == 15 { 0.0 } else { v[at(x, y + 1, z)] };
        if y == 0 {
            assert!(v[i].abs() < 1e-13);
        }
        worst =
            worst.max((u[at(x + 1, y, z)] - u[i] + above - v[i] + w[at(x, y, z + 1)] - w[i]).abs());
    }
    assert!(worst < 1e-11, "{worst}");
    assert!((heat(&flow) / before - 1.0).abs() < 1e-12);
    assert!(height(&flow) > start + 2.0, "{} {start}", height(&flow));
}
