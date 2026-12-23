//! Procedural initial terrain: fractal value noise from the counter-based RNG (T-0281).
//!
//! Each octave `o` places random values on a lattice of spacing `base_wavelength / 2^o` cells,
//! interpolates them with a smoothstep bilinear filter, and weights the octave by `2^-o`.
//! The random values come only from [`echo_core::rng::Rng`], so the terrain is a pure function
//! of the seed, the grid and the parameters (rule 8 of the wave-15 card).
//!
//! Terms: PH-13-013

use echo_core::rng::Rng;
use echo_core::units::Length;

use crate::landscape::grid::{Dem, LandscapeError};

/// RNG stream id of the landscape initial terrain.
const LANDSCAPE_STREAM: u32 = 0x1301;
/// Lattice pixel stride; lattices of up to 4096 nodes per row are addressable.
const LATTICE_STRIDE: u32 = 4096;

/// Builds an `nx × ny` terrain with elevations in `[0, relief]` from fractal value noise.
///
/// `base_wavelength` is the largest feature size; `octaves` ≥ 1 is the number of noise
/// octaves. The result is a plain elevation field: outlets are set by the caller.
///
/// # Errors
/// Returns [`LandscapeError`] for an empty grid, a non-positive cell size, or a non-positive
/// wavelength or relief.
///
/// Terms: PH-13-013
pub fn value_noise_dem(
    nx: usize,
    ny: usize,
    cell: Length,
    seed: u64,
    relief: Length,
    base_wavelength: Length,
    octaves: u32,
) -> Result<Dem, LandscapeError> {
    let relief = relief.value();
    let wavelength = base_wavelength.value();
    if !(relief.is_finite() && relief > 0.0) {
        return Err(LandscapeError::InvalidParameter("relief must be positive"));
    }
    if !(wavelength.is_finite() && wavelength > 0.0) {
        return Err(LandscapeError::InvalidParameter(
            "wavelength must be positive",
        ));
    }
    if octaves == 0 {
        return Err(LandscapeError::InvalidParameter("at least one octave"));
    }
    let cell_m = cell.value();
    if !(cell_m.is_finite() && cell_m > 0.0) {
        return Err(LandscapeError::InvalidGrid("cell size must be positive"));
    }
    let rng = Rng::new(seed, LANDSCAPE_STREAM);
    let wavelength_cells = wavelength / cell_m;
    let weight_sum: f64 = (0..octaves).map(|o| 0.5_f64.powi(o as i32)).sum();
    Dem::from_fn(nx, ny, cell, |i, j| {
        let mut v = 0.0;
        for o in 0..octaves {
            let spacing = (wavelength_cells / 2.0_f64.powi(o as i32)).max(1.0);
            let gx = i as f64 / spacing;
            let gy = j as f64 / spacing;
            let (ix, iy) = (gx.floor() as u32, gy.floor() as u32);
            let (tx, ty) = (smoothstep(gx - gx.floor()), smoothstep(gy - gy.floor()));
            let corner = |dx: u32, dy: u32| {
                let pixel = (iy + dy) * LATTICE_STRIDE + (ix + dx);
                2.0 * rng.uniform_f64(pixel, o, 0) - 1.0
            };
            let top = corner(0, 0) * (1.0 - tx) + corner(1, 0) * tx;
            let bottom = corner(0, 1) * (1.0 - tx) + corner(1, 1) * tx;
            v += 0.5_f64.powi(o as i32) * (top * (1.0 - ty) + bottom * ty);
        }
        // v / weight_sum lies in [-1, 1]; map to [0, relief].
        Length::new(relief * 0.5 * (1.0 + v / weight_sum))
    })
}

fn smoothstep(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}
