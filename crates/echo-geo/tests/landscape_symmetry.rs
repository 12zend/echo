//! Symmetry of the landscape model under transposition and quarter turns (T-0281).
//!
//! A radially symmetric cone on a square grid with the whole boundary as base level is
//! invariant under `x ↔ y` and under 90° rotation. The diffusion stencil is invariant, so the
//! diffusion-only run must be invariant to rounding. The D8 flow routing breaks the symmetry
//! through its fixed neighbour order (ties and the diagonal distance), so the erosion run is
//! checked against a measured bound, reported in the test output.
//!
//! Terms: PH-13-013

use echo_core::units::{Length, Time, Velocity};
use echo_geo::landscape::{Dem, Diffusivity, Landscape, LandscapeParams};

const N: usize = 33;
const CELL: f64 = 100.0;
const RADIUS_CELLS: f64 = 15.0;
const PEAK: f64 = 1000.0;

/// Cone of height `PEAK` and radius `RADIUS_CELLS`, centred on the grid; base level outside
/// and on the whole boundary.
fn cone() -> Dem {
    let c = (N - 1) as f64 / 2.0;
    let mut dem = Dem::from_fn(N, N, Length::new(CELL), |i, j| {
        let r = ((i as f64 - c).powi(2) + (j as f64 - c).powi(2)).sqrt();
        Length::new(if r < RADIUS_CELLS {
            PEAK * (RADIUS_CELLS - r) / RADIUS_CELLS
        } else {
            0.0
        })
    })
    .unwrap();
    for i in 0..N {
        for j in 0..N {
            if i == 0 || j == 0 || i == N - 1 || j == N - 1 {
                dem.set_outlet(i, j);
            }
        }
    }
    dem
}

fn run(dem: Dem, erodibility: f64, kappa: f64) -> Dem {
    let params = LandscapeParams {
        uplift: Velocity::new(1.0e-8),
        erodibility,
        area_exponent_m: 0.5,
        slope_exponent_n: 1.0,
        hillslope_diffusivity: Diffusivity::new(kappa),
        transport_length: Length::new(f64::INFINITY),
    };
    let mut l = Landscape::new(dem, params).unwrap();
    for _ in 0..20 {
        l.step(Time::new(1.0e5)).unwrap();
    }
    l.dem().clone()
}

/// Largest absolute difference between two grids of the same shape, relative to the peak.
fn max_rel_diff(a: &Dem, b: &Dem) -> f64 {
    let mut worst = 0.0_f64;
    for j in 0..a.ny() {
        for i in 0..a.nx() {
            worst = worst.max((a.elevation(i, j).value() - b.elevation(i, j).value()).abs());
        }
    }
    worst / PEAK
}

/// Diffusion alone is symmetric to rounding under transposition and quarter turns.
///
/// Terms: PH-13-013
#[test]
fn diffusion_is_symmetric_under_transposition_and_rotation() {
    let base = run(cone(), 0.0, 1.0e-2);
    let transposed = run(cone().transposed(), 0.0, 1.0e-2);
    let rotated = run(cone().rotated_90(), 0.0, 1.0e-2);
    let dt_err = max_rel_diff(&transposed.transposed(), &base);
    let dr_err = max_rel_diff(&rotated.rotated_90().rotated_90().rotated_90(), &base);
    eprintln!(
        "diffusion: transpose error {dt_err:.3e}, rotation error {dr_err:.3e} (relative to peak)"
    );
    assert!(dt_err < 1e-12, "transpose error {dt_err}");
    assert!(dr_err < 1e-12, "rotation error {dr_err}");
}

/// Stream-power erosion with diffusion: the D8 routing breaks the symmetry through its neighbour
/// order and the diagonal distance. Measured after 20 steps: 2.6e-7 (transpose) and 7.9e-6
/// (rotation) relative to the peak. The bound is 1e-4, about ten times the measured value.
///
/// Terms: PH-13-013
#[test]
fn erosion_symmetry_error_is_bounded() {
    let base = run(cone(), 1.0e-9, 1.0e-2);
    let transposed = run(cone().transposed(), 1.0e-9, 1.0e-2);
    let rotated = run(cone().rotated_90(), 1.0e-9, 1.0e-2);
    let dt_err = max_rel_diff(&transposed.transposed(), &base);
    let dr_err = max_rel_diff(&rotated.rotated_90().rotated_90().rotated_90(), &base);
    eprintln!(
        "erosion: transpose error {dt_err:.3e}, rotation error {dr_err:.3e} (relative to peak)"
    );
    assert!(dt_err < 1e-4, "transpose error {dt_err}");
    assert!(dr_err < 1e-4, "rotation error {dr_err}");
}

/// The run is deterministic: the same input gives the same bits.
///
/// Terms: PH-13-013
#[test]
fn symmetric_run_is_deterministic() {
    let a = run(cone(), 1.0e-9, 1.0e-2);
    let b = run(cone(), 1.0e-9, 1.0e-2);
    assert_eq!(a, b);
}
