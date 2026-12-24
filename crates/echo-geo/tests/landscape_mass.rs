//! Mass balance of the landscape model (T-0281, PH-13-013..015).
//!
//! The balance is `storage = uplift − outflow`: the volume above the datum changes by `U t` per
//! non-outlet node (times the cell area), minus the sediment that left through the outlets. The
//! outflow is measured by routing the sediment through the flow network (it is not derived from
//! the elevations), so the balance tests the routing and the deposition bookkeeping together.
//! Diffusion is off here (`κ = 0`): with outlets it exchanges volume with the base level.
//!
//! Terms: PH-13-013, PH-13-014, PH-13-015

use echo_core::units::{Length, Time, Velocity};
use echo_geo::landscape::{Diffusivity, Landscape, LandscapeParams, value_noise_dem};

const UPLIFT: f64 = 1.0e-8; // m s⁻¹
const ERODIBILITY: f64 = 1.0e-9; // s⁻¹ (m = 1/2)
const CELL: f64 = 100.0; // m
const STEP: f64 = 1.0e5; // s
const STEPS: usize = 40;

/// Builds the landscape: a noise terrain with the bottom row as base level.
fn landscape(transport_length: f64, seed: u64) -> Landscape {
    let mut dem = value_noise_dem(
        24,
        24,
        Length::new(CELL),
        seed,
        Length::new(400.0),
        Length::new(1600.0),
        3,
    )
    .unwrap();
    for i in 0..24 {
        dem.set_outlet(i, 0);
    }
    let params = LandscapeParams {
        uplift: Velocity::new(UPLIFT),
        erodibility: ERODIBILITY,
        area_exponent_m: 0.5,
        slope_exponent_n: 1.0,
        hillslope_diffusivity: Diffusivity::new(0.0),
        transport_length: Length::new(transport_length),
    };
    Landscape::new(dem, params).unwrap()
}

/// Runs the landscape and returns `(volume change, uplift volume, outflow)` in m³.
fn balance(transport_length: f64, seed: u64) -> (f64, f64, f64) {
    let mut l = landscape(transport_length, seed);
    let v0 = l.volume().value();
    let uplifted = l.uplifted_nodes();
    let mut outflow = 0.0;
    for _ in 0..STEPS {
        outflow += l.step(Time::new(STEP)).unwrap().value();
    }
    let v1 = l.volume().value();
    let uplift_volume = UPLIFT * STEP * STEPS as f64 * uplifted as f64 * CELL * CELL;
    assert!((l.total_outflow().value() - outflow).abs() <= 1e-12 * outflow.abs().max(1.0));
    (v1 - v0, uplift_volume, outflow)
}

/// For erosion without deposition (`L_s = ∞`), the storage equals uplift minus outflow to rounding.
///
/// Terms: PH-13-013, PH-13-014
#[test]
fn balance_closes_without_deposition() {
    let (dv, up, out) = balance(f64::INFINITY, 7);
    let residual = dv - (up - out);
    let scale = up.abs().max(out.abs());
    eprintln!(
        "L_s = inf: dV {dv:.6e} m³, uplift {up:.6e}, outflow {out:.6e}, residual {residual:.3e}"
    );
    assert!(out > 0.0, "the outflow must be positive, got {out}");
    assert!(
        residual.abs() <= 1e-10 * scale,
        "residual {residual} vs scale {scale}"
    );
}

/// With deposition (`L_s` finite) the storage is still `uplift − outflow`. Deposition is
/// visible: the outflow with a short transport length is smaller than without deposition.
///
/// Terms: PH-13-015
#[test]
fn balance_closes_with_deposition_and_deposition_reduces_outflow() {
    let (dv_inf, up_inf, out_inf) = balance(f64::INFINITY, 7);
    let (dv, up, out) = balance(300.0, 7);
    let residual = dv - (up - out);
    eprintln!(
        "L_s = 300 m: dV {dv:.6e} m³, uplift {up:.6e}, outflow {out:.6e}, residual {residual:.3e}; \
         outflow without deposition {out_inf:.6e}"
    );
    assert!(
        residual.abs() <= 1e-10 * up.abs().max(out.abs()),
        "residual {residual}"
    );
    assert!(
        out < out_inf,
        "deposition must reduce the outflow: {out} vs {out_inf}"
    );
    assert!(
        dv > dv_inf - 1e-9 * up_inf,
        "deposition stores more volume than no deposition"
    );
}

/// A zero transport length deposits every eroded volume where it is eroded or on the node it
/// reaches: nothing leaves at the outlets except what the outlets themselves receive from
/// uplift-free nodes, so the outflow is zero.
///
/// Terms: PH-13-015
#[test]
fn zero_transport_length_deposits_locally() {
    let (dv, up, out) = balance(1.0e-9, 7);
    let residual = dv - (up - out);
    eprintln!("L_s → 0: dV {dv:.6e}, uplift {up:.6e}, outflow {out:.6e}, residual {residual:.3e}");
    assert!(out.abs() <= 1e-12 * up.abs(), "outflow {out} should vanish");
    assert!(residual.abs() <= 1e-10 * up.abs(), "residual {residual}");
}

/// The run is a pure function of the inputs: a repeated run gives bit-identical outflow.
///
/// Terms: PH-13-013
#[test]
fn run_is_deterministic() {
    let (dv_a, _, out_a) = balance(300.0, 7);
    let (dv_b, _, out_b) = balance(300.0, 7);
    assert_eq!(dv_a.to_bits(), dv_b.to_bits());
    assert_eq!(out_a.to_bits(), out_b.to_bits());
}

/// Diffusion with no outlet conserves the total volume exactly, and uplift adds `U t` per node.
///
/// Terms: PH-13-013
#[test]
fn closed_basin_with_uplift_stores_uplift_volume() {
    let dem = value_noise_dem(
        12,
        12,
        Length::new(CELL),
        5,
        Length::new(200.0),
        Length::new(800.0),
        2,
    )
    .unwrap();
    let params = LandscapeParams {
        uplift: Velocity::new(UPLIFT),
        erodibility: 0.0,
        area_exponent_m: 0.5,
        slope_exponent_n: 1.0,
        hillslope_diffusivity: Diffusivity::new(1.0e-2),
        transport_length: Length::new(f64::INFINITY),
    };
    let mut l = Landscape::new(dem, params).unwrap();
    let v0 = l.volume().value();
    let steps = 30;
    for _ in 0..steps {
        l.step(Time::new(2.0e5)).unwrap();
    }
    let dv = l.volume().value() - v0;
    let expected = UPLIFT * 2.0e5 * steps as f64 * 144.0 * CELL * CELL;
    assert!(
        (dv - expected).abs() <= 1e-10 * expected,
        "dV {dv} vs {expected}"
    );
}

/// Diffusion into the outlets is counted in the outflow: with diffusion on and an outlet on the
/// boundary, storage = uplift − outflow still closes (the volume that diffusion moves into the
/// fixed base-level nodes is part of the outflow).
///
/// Terms: PH-13-013
#[test]
fn diffusion_into_outlets_is_counted_in_the_outflow() {
    let mut dem = value_noise_dem(
        20,
        20,
        Length::new(CELL),
        9,
        Length::new(300.0),
        Length::new(1200.0),
        3,
    )
    .unwrap();
    for i in 0..20 {
        dem.set_outlet(i, 0);
    }
    let params = LandscapeParams {
        uplift: Velocity::new(UPLIFT),
        erodibility: 0.0,
        area_exponent_m: 0.5,
        slope_exponent_n: 1.0,
        hillslope_diffusivity: Diffusivity::new(1.0e-2),
        transport_length: Length::new(f64::INFINITY),
    };
    let mut l = Landscape::new(dem, params).unwrap();
    let v0 = l.volume().value();
    let uplifted = l.uplifted_nodes();
    let mut outflow = 0.0;
    for _ in 0..30 {
        outflow += l.step(Time::new(2.0e5)).unwrap().value();
    }
    let dv = l.volume().value() - v0;
    let up = UPLIFT * 2.0e5 * 30.0 * uplifted as f64 * CELL * CELL;
    let residual = dv - (up - outflow);
    eprintln!("diffusion into outlets: outflow {outflow:.6e} m³, residual {residual:.3e} m³");
    assert!(
        outflow > 0.0,
        "diffusion must carry volume into the outlets"
    );
    assert!(
        residual.abs() <= 1e-10 * up,
        "residual {residual} vs uplift {up}"
    );
}
