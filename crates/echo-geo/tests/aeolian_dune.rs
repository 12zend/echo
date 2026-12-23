//! Tests of two-dimensional dune-field evolution, angle-of-repose avalanching,
//! sand conservation and the threshold (T-0283).
//!
//! Expected values are independent of the implementation:
//! - sand mass is summed directly from the returned heights in the test;
//! - slopes are recomputed directly from neighbouring cells;
//! - the repose slope is tan(30°) = 0.5773502691896257 (card range 30–35°);
//! - below the Bagnold threshold (0.23266897 m s⁻¹), zero flux must leave the
//!   bed unchanged;
//! - growth of a seeded smooth perturbation demonstrates the 2D development
//!   selected by the linear instability (the wavelength/growth rate itself is
//!   tested in `aeolian_ripple.rs`).
//!
//! Terms: PH-13-031, PH-13-032

use std::f64::consts::TAU;

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Dimensionless, Length, Time, Velocity};
use echo_geo::aeolian::{AeolianModel, BagnoldParams, DuneField, threshold_friction_velocity};

const REPOSE_TAN_30: f64 = 0.577_350_269_189_625_7;

fn model_with_wind(u0: f64) -> AeolianModel {
    let ut = threshold_friction_velocity(
        Length::new(2.5e-4),
        Density::new(2650.0),
        Density::new(1.2),
        Acceleration::new(9.81),
        Dimensionless::new(0.1),
    )
    .expect("threshold")
    .value();
    AeolianModel {
        bagnold: BagnoldParams {
            coefficient: Dimensionless::new(1.8),
            air_density: Density::new(1.2),
            gravity: Acceleration::new(9.81),
            reference_diameter: Length::new(2.5e-4),
            grain_diameter: Length::new(2.5e-4),
            threshold_u_star: Velocity::new(ut),
        },
        wind_u_star: Velocity::new(u0),
        relief_response: Dimensionless::new(0.5),
        slope_response: Dimensionless::new(0.2),
        saturation_length: Length::new(0.1),
        bed_density: Density::new(1590.0),
    }
}

fn mass_from_heights(f: &DuneField, rho_b: f64) -> f64 {
    let sum: f64 = f.heights().iter().map(|h| h.value()).sum();
    rho_b * f.dx().value() * f.dz().value() * sum
}

fn max_slope_excess(f: &DuneField, tan_repose: f64) -> f64 {
    let nx = f.nx();
    let nz = f.nz();
    let dx = f.dx().value();
    let dz = f.dz().value();
    let h = f.heights();
    let mut excess = 0.0_f64;
    for iz in 0..nz {
        for ix in 0..nx {
            let a = h[iz * nx + ix].value();
            if nx > 1 {
                let b = h[iz * nx + (ix + 1) % nx].value();
                excess = excess.max((a - b).abs() - tan_repose * dx);
            }
            if nz > 1 {
                let b = h[((iz + 1) % nz) * nx + ix].value();
                excess = excess.max((a - b).abs() - tan_repose * dz);
            }
        }
    }
    excess
}

fn rms_height(f: &DuneField) -> f64 {
    let vals: Vec<f64> = f.heights().iter().map(|h| h.value()).collect();
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    (vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64).sqrt()
}

/// Deterministic smooth 2D perturbation (modes 1..=8 along x, random phase per
/// row via the counter-based RNG), no grid-scale noise that would just damp.
fn seeded_field(nx: usize, nz: usize, dx: f64, dz: f64, amp: f64) -> DuneField {
    let lx = nx as f64 * dx;
    let rng = Rng::new(0x0d0e_2026_u64, 7);
    let mut heights = vec![0.0_f64; nx * nz];
    for iz in 0..nz {
        let mut coeffs = Vec::new();
        for mode in 1..=8usize {
            let pixel = (iz * 16 + mode) as u32;
            let a = 2.0 * rng.uniform_f64(pixel, 0, 0) - 1.0;
            let b = 2.0 * rng.uniform_f64(pixel, 0, 1) - 1.0;
            coeffs.push((mode, a, b));
        }
        for ix in 0..nx {
            let x = (ix as f64 + 0.5) * dx;
            let mut val = 0.0;
            for &(mode, a, b) in &coeffs {
                let k = TAU * mode as f64 / lx;
                val += a * (k * x).cos() + b * (k * x).sin();
            }
            heights[iz * nx + ix] = 0.5 + amp * val / (8.0_f64).sqrt();
        }
    }
    DuneField::new(
        nx,
        nz,
        Length::new(dx),
        Length::new(dz),
        heights.into_iter().map(Length::new).collect(),
    )
    .expect("valid field")
}

#[test]
fn two_dimensional_dune_field_grows_conserves_mass_and_respects_repose() {
    let model = model_with_wind(0.5);
    let (nx, nz, dx, dz) = (64usize, 8usize, 0.125_f64, 0.25_f64);
    let mut field = seeded_field(nx, nz, dx, dz, 2e-4);
    let mass0 = mass_from_heights(&field, 1590.0);
    let typed_mass0 = field.total_mass(Density::new(1590.0)).unwrap().value();
    assert!((typed_mass0 - mass0).abs() / mass0.abs() < 1e-14);
    let rms0 = rms_height(&field);
    assert!(rms0 > 1e-5);

    let dt = 100.0;
    let steps = 800usize;
    let repose = Dimensionless::new(REPOSE_TAN_30);
    let tol = Length::new(1e-12);
    for _ in 0..steps {
        field.step(Time::new(dt), &model).unwrap();
        field.avalanche(repose, tol, 1000).unwrap();
        assert!(
            max_slope_excess(&field, REPOSE_TAN_30) <= 1e-9,
            "slope exceeded repose during evolution"
        );
    }
    let mass1 = mass_from_heights(&field, 1590.0);
    assert!(
        (mass1 - mass0).abs() / mass0.abs() < 1e-12,
        "mass drift {} relative",
        (mass1 - mass0).abs() / mass0.abs()
    );
    let rms1 = rms_height(&field);
    assert!(
        rms1 > 2.0 * rms0,
        "expected growth: rms {rms0:.4e} -> {rms1:.4e}"
    );
    // The field is truly two-dimensional: rows at different z differ.
    let mut max_row_diff = 0.0_f64;
    for iz in 1..nz {
        for ix in 0..nx {
            let h0 = field.heights()[ix].value();
            let hz = field.heights()[iz * nx + ix].value();
            max_row_diff = max_row_diff.max((hz - h0).abs());
        }
    }
    assert!(
        max_row_diff > 1e-5,
        "cross-wind rows collapsed to a 1D profile (diff {max_row_diff:.3e})"
    );
    assert!(max_slope_excess(&field, REPOSE_TAN_30) <= 1e-9);
}

#[test]
fn below_threshold_the_bed_does_not_move() {
    // u*_0 = 0.20 < u*_t = 0.2327; even the largest linear speed-up on the
    // seeded perturbation stays far below the threshold.
    let model = model_with_wind(0.20);
    let (nx, nz, dx, dz) = (32usize, 4usize, 0.25_f64, 0.25_f64);
    let mut field = seeded_field(nx, nz, dx, dz, 1e-4);
    let before: Vec<f64> = field.heights().iter().map(|h| h.value()).collect();
    for _ in 0..100 {
        field.step(Time::new(100.0), &model).unwrap();
    }
    for (h, &h0) in field.heights().iter().zip(before.iter()) {
        assert!(
            (h.value() - h0).abs() <= 1e-16,
            "height changed below threshold: {h0} -> {}",
            h.value()
        );
    }
}

#[test]
fn avalanche_limits_slopes_to_repose_and_conserves_mass() {
    let (nx, nz, dx, dz) = (16usize, 16usize, 0.1_f64, 0.1_f64);
    let mut heights = vec![0.0_f64; nx * nz];
    let center = 8 * nx + 8;
    heights[center] = 0.3;
    let mut field = DuneField::new(
        nx,
        nz,
        Length::new(dx),
        Length::new(dz),
        heights.into_iter().map(Length::new).collect(),
    )
    .unwrap();
    let mass0 = mass_from_heights(&field, 1590.0);
    let tol = 1e-9;
    let sweeps = field
        .avalanche(Dimensionless::new(REPOSE_TAN_30), Length::new(tol), 200_000)
        .expect("avalanche converges");
    assert!(sweeps > 0);
    let excess = max_slope_excess(&field, REPOSE_TAN_30);
    assert!(
        excess <= tol * (1.0 + 1e-9),
        "unresolved slope excess {excess:.3e} > tol {tol:.3e}"
    );
    let mass1 = mass_from_heights(&field, 1590.0);
    assert!(
        (mass1 - mass0).abs() / mass0.abs() < 1e-13,
        "avalanche mass conservation rel {}",
        (mass1 - mass0).abs() / mass0.abs()
    );
    let center_h = field.heights()[center].value();
    assert!(center_h < 0.2, "pile should spread: centre {center_h}");
    let positive_cells = field.heights().iter().filter(|h| h.value() > 1e-10).count();
    assert!(
        positive_cells > 5 && positive_cells < nx * nz,
        "number of occupied cells {positive_cells}"
    );
    assert!(field.heights().iter().all(|h| h.value() >= -1e-15));
}

#[test]
fn sub_repose_field_is_untouched_by_avalanche() {
    let (nx, nz, dx, dz) = (16usize, 4usize, 0.1_f64, 0.1_f64);
    let lx = nx as f64 * dx;
    let lz = nz as f64 * dz;
    let mut heights = Vec::with_capacity(nx * nz);
    for iz in 0..nz {
        let z = (iz as f64 + 0.5) * dz;
        for ix in 0..nx {
            let x = (ix as f64 + 0.5) * dx;
            // Largest possible adjacent slope is below 0.46 < tan(30°) = 0.577.
            let h = 0.08 * (TAU * x / lx).sin() + 0.01 * (TAU * z / lz).cos();
            heights.push(Length::new(h));
        }
    }
    let mut field = DuneField::new(nx, nz, Length::new(dx), Length::new(dz), heights).unwrap();
    let before = field.heights().to_vec();
    let sweeps = field
        .avalanche(Dimensionless::new(REPOSE_TAN_30), Length::new(1e-12), 10)
        .unwrap();
    assert_eq!(sweeps, 0);
    assert_eq!(field.heights(), before.as_slice());
}
