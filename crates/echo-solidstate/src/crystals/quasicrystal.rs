//! Quasicrystal geometry: cut-and-project point set and diffraction (PH-22-016).
//!
//! Terms: PH-22-016

use core::f64::consts::{PI, TAU};

use super::{CrystalResult, require_positive};

/// Golden ratio `τ = (1 + sqrt(5)) / 2`.
///
/// Terms: PH-22-016
pub const GOLDEN_RATIO: f64 = 1.618_033_988_749_895;

/// Generates a 2D Penrose-like point set by the cut-and-project method.
///
/// Integer vectors `m ∈ Z⁴` are projected to the physical plane with
/// `x = Σ m_k ζ^k` and to the internal plane with `x' = Σ m_k ζ^{2k}`
/// (`ζ = exp(2πi/5)`); points with `|x'| ≤ window_radius` and `|x| ≤ max_radius`
/// are kept. The result is sorted for determinism.
///
/// Terms: PH-22-016
pub fn cut_and_project(
    window_radius: f64,
    extent: i32,
    max_radius: f64,
) -> CrystalResult<Vec<[f64; 2]>> {
    let w = require_positive(window_radius, "window radius")?;
    let rmax = require_positive(max_radius, "max radius")?;
    if extent < 0 {
        return Err(super::CrystalError("extent must be >= 0".into()));
    }
    let zeta: Vec<(f64, f64)> = (0..5)
        .map(|k| {
            let a = TAU * k as f64 / 5.0;
            (a.cos(), a.sin())
        })
        .collect();
    let zeta2: Vec<(f64, f64)> = (0..5)
        .map(|k| {
            let a = 2.0 * TAU * k as f64 / 5.0;
            (a.cos(), a.sin())
        })
        .collect();
    let mut points = Vec::new();
    let e = extent;
    for a in -e..=e {
        for b in -e..=e {
            for c in -e..=e {
                for d in -e..=e {
                    let m = [a as f64, b as f64, c as f64, d as f64];
                    let mut px = 0.0;
                    let mut py = 0.0;
                    let mut ix = 0.0;
                    let mut iy = 0.0;
                    for k in 0..4 {
                        px += m[k] * zeta[k].0;
                        py += m[k] * zeta[k].1;
                        ix += m[k] * zeta2[k].0;
                        iy += m[k] * zeta2[k].1;
                    }
                    if ix * ix + iy * iy <= w * w && px * px + py * py <= rmax * rmax {
                        points.push([px, py]);
                    }
                }
            }
        }
    }
    points.sort_by(|p, q| p[0].total_cmp(&q[0]).then(p[1].total_cmp(&q[1])));
    Ok(points)
}

/// Normalised diffraction intensity `|Σ_j exp(i q·x_j)|² / N²` of a point set.
///
/// `q` is in m⁻¹ and `points` in metres.
///
/// Terms: PH-22-016
pub fn diffraction_intensity(q: [f64; 2], points: &[[f64; 2]]) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    let mut re = 0.0;
    let mut im = 0.0;
    for p in points {
        let phase = q[0] * p[0] + q[1] * p[1];
        re += phase.cos();
        im += phase.sin();
    }
    (re * re + im * im) / (points.len() as f64 * points.len() as f64)
}

/// Area of a rhombus with side `a` and acute angle `angle_rad`.
///
/// Terms: PH-22-016
pub fn rhombus_area(side: f64, angle_rad: f64) -> f64 {
    side * side * angle_rad.sin()
}

/// Ratio of the areas of the thick (72°) and thin (36°) Penrose rhombi.
///
/// Terms: PH-22-016
pub fn penrose_rhombus_area_ratio() -> f64 {
    rhombus_area(1.0, 72.0 * PI / 180.0) / rhombus_area(1.0, 36.0 * PI / 180.0)
}
