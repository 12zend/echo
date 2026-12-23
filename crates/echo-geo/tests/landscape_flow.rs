//! Flow routing and grid tests of the landscape model (T-0281).
//!
//! Expected values are derived by hand from the grid topology, not from the implementation.
//!
//! Terms: PH-13-013, PH-13-014

use echo_core::units::Length;
use echo_geo::landscape::flow::route;
use echo_geo::landscape::{Dem, LandscapeError, value_noise_dem};

fn strip(z: &[f64]) -> Dem {
    Dem::from_fn(z.len(), 1, Length::new(10.0), |i, _| Length::new(z[i])).unwrap()
}

/// On the strip `z = [0, 2, 1, 2, 3]` with the outlet at `x = 0`, node 2 is a pit. Priority-Flood
/// raises it to the spill level, so nodes 4, 3, 2, 1 drain to node 0 in one chain. The drainage
/// areas are 5, 4, 3, 2, 1 cells of 10 m × 10 m.
///
/// Terms: PH-13-013
#[test]
fn pit_drains_through_its_spill_point() {
    let mut dem = strip(&[0.0, 2.0, 1.0, 2.0, 3.0]);
    dem.set_outlet(0, 0);
    let net = route(dem.heights(), dem.nx(), dem.ny(), 10.0, dem.outlets());
    assert_eq!(net.receiver, vec![0, 0, 1, 2, 3]);
    let expect_area = [500.0, 400.0, 300.0, 200.0, 100.0];
    for (k, e) in expect_area.iter().enumerate() {
        assert!(
            (net.area[k] - e).abs() < 1e-9,
            "area of node {k}: {} vs {e}",
            net.area[k]
        );
    }
}

/// On `z = [3, 1, 2]` with the outlet at `x = 2`, node 1 drains to the outlet and node 0 drains
/// to node 1. Without any outlet, every node is a sink.
///
/// Terms: PH-13-014
#[test]
fn outlet_and_closed_basin_receivers() {
    let mut dem = strip(&[3.0, 1.0, 2.0]);
    dem.set_outlet(2, 0);
    let net = route(dem.heights(), 3, 1, 10.0, dem.outlets());
    assert_eq!(net.receiver, vec![1, 2, 2]);

    let closed = strip(&[3.0, 1.0, 2.0]);
    let sinks = route(closed.heights(), 3, 1, 10.0, closed.outlets());
    assert_eq!(sinks.receiver, vec![0, 1, 2]);
    // Each sink holds only its own cell (10 m × 10 m).
    assert!(sinks.area.iter().all(|&a| (a - 100.0).abs() < 1e-9));
}

/// The transposed grid holds the elevation of `(j, i)` at `(i, j)`; four quarter turns are the
/// identity; one counter-clockwise quarter turn moves the corner `(0, 0)` to `(0, ny − 1)`.
///
/// Terms: PH-13-013
#[test]
fn transpose_and_rotation_relabel_nodes_exactly() {
    let dem = Dem::from_fn(3, 2, Length::new(1.0), |i, j| {
        Length::new((10 * j + i) as f64)
    })
    .unwrap();
    let t = dem.transposed();
    assert_eq!((t.nx(), t.ny()), (2, 3));
    for i in 0..2 {
        for j in 0..3 {
            assert_eq!(t.elevation(i, j).value(), dem.elevation(j, i).value());
        }
    }
    let back = dem.rotated_90().rotated_90().rotated_90().rotated_90();
    assert_eq!(back, dem);
    let r = dem.rotated_90();
    assert_eq!((r.nx(), r.ny()), (2, 3));
    assert_eq!(r.elevation(0, 2).value(), dem.elevation(0, 0).value());
    assert_eq!(r.elevation(0, 0).value(), dem.elevation(2, 0).value());
}

/// The noise terrain is a pure function of the seed, and it lies in `[0, relief]`.
///
/// Terms: PH-13-013
#[test]
fn procedural_terrain_is_deterministic_and_bounded() {
    let make = |seed| {
        value_noise_dem(
            40,
            40,
            Length::new(50.0),
            seed,
            Length::new(300.0),
            Length::new(1000.0),
            4,
        )
        .unwrap()
    };
    let a = make(11);
    assert_eq!(a, make(11));
    assert_ne!(a, make(12));
    for j in 0..40 {
        for i in 0..40 {
            let z = a.elevation(i, j).value();
            assert!(
                (0.0..=300.0).contains(&z),
                "elevation {z} outside [0, relief]"
            );
        }
    }
}

/// Invalid inputs are reported as errors.
///
/// Terms: PH-13-013
#[test]
fn invalid_grid_and_noise_parameters_are_errors() {
    assert!(matches!(
        Dem::from_fn(0, 3, Length::new(1.0), |_, _| Length::new(0.0)),
        Err(LandscapeError::InvalidGrid(_))
    ));
    assert!(matches!(
        Dem::from_fn(3, 3, Length::new(-1.0), |_, _| Length::new(0.0)),
        Err(LandscapeError::InvalidGrid(_))
    ));
    assert!(matches!(
        value_noise_dem(
            8,
            8,
            Length::new(1.0),
            1,
            Length::new(0.0),
            Length::new(4.0),
            2
        ),
        Err(LandscapeError::InvalidParameter(_))
    ));
}
