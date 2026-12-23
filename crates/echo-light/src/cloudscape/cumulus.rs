//! Procedural cumulus-like density field: fractal value noise, thresholded and enveloped in
//! height. The field is a sampled [`Density`] (a lattice), dimensionless, with `ρ = 1` at the
//! reference liquid water content of the caller.
//!
//! The shape is not a physical computation. It is a visual stand-in until the fluid simulations
//! (T-0204 and T-0104) supply the water content field. The noise uses the counter-based RNG, so
//! the same seed gives the same field on every thread count.
//!
//! Terms: PH-09-036

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::Length;

use crate::volume::heterogeneous::{Aabb, Density, HeterogeneousError, Lattice};

/// Shape parameters of the procedural cloud.
///
/// These are visual controls of a stand-in shape, not physical parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct CumulusShape {
    /// Seed of the counter-based noise.
    pub seed: u64,
    /// Base lattice cell size of the noise, in metres (largest scale of the fractal).
    pub base_cell: Length,
    /// Number of octaves (each halves the cell size and the amplitude).
    pub octaves: u32,
    /// Noise value below which the density is zero, in `[0, 1)`.
    pub threshold: f64,
    /// Width of the ramp from zero to full density above the threshold, in noise units (> 0).
    /// The density saturates at 1 (the reference water content).
    pub softness: f64,
    /// Centre of the body (an ellipsoid) in metres.
    pub body_center: Vec3<f64>,
    /// Semi-axes of the body in metres. The density is zero outside the ellipsoid, so the cloud is
    /// isolated: it vanishes on the sides and the top of the domain when the body lies inside it.
    pub body_radii: Vec3<f64>,
    /// Width of the rim of the body, in units of the squared normalised radius `q` in `(0, 1]`.
    /// The envelope is `clamp((1 − q)/rim, 0, 1)`, flat in the core and soft at the rim.
    pub rim: f64,
    /// Depth of the billows: the noise moves the surface of the body inwards by up to this amount in
    /// units of `q`, in `[0, 1)`. Zero keeps the smooth ellipsoid.
    pub billow: f64,
    /// Height of the flat base in metres (the condensation level): no cloud below it.
    pub base_height: f64,
}

/// Value noise in `[0, 1]` on the lattice of cells of size `cell` (metres), from the counter RNG.
fn value_noise(rng: &Rng, p: Vec3<f64>, cell: f64, octave: u32) -> f64 {
    let g = [p.x / cell, p.y / cell, p.z / cell];
    let base = g.map(f64::floor);
    let f = [0, 1, 2].map(|a| {
        let t = g[a] - base[a];
        t * t * (3.0 - 2.0 * t)
    });
    let mut sum = 0.0;
    for dk in 0..2i64 {
        for dj in 0..2i64 {
            for di in 0..2i64 {
                let ix = (base[0] as i64 + di) as u32;
                let iy = (base[1] as i64 + dj) as u32;
                let iz = (base[2] as i64 + dk) as u32;
                let v = rng.uniform_f64(ix, iy, iz.wrapping_add(octave.wrapping_mul(7919)));
                let wx = if di == 1 { f[0] } else { 1.0 - f[0] };
                let wy = if dj == 1 { f[1] } else { 1.0 - f[1] };
                let wz = if dk == 1 { f[2] } else { 1.0 - f[2] };
                sum += v * wx * wy * wz;
            }
        }
    }
    sum
}

/// Fractal noise in `[0, 1]`: a weighted sum of octaves, normalised by the total weight.
fn fractal(rng: &Rng, p: Vec3<f64>, base_cell: f64, octaves: u32) -> f64 {
    let mut total = 0.0;
    let mut weight = 0.0;
    let mut cell = base_cell;
    let mut amp = 1.0;
    for o in 0..octaves {
        total += amp * value_noise(rng, p, cell, o);
        weight += amp;
        cell *= 0.5;
        amp *= 0.5;
    }
    if weight > 0.0 { total / weight } else { 0.0 }
}

/// Samples the cumulus density on a lattice of spacing `spacing` covering `domain`.
///
/// The density is `ρ = clamp((f − θ)/w, 0, 1)` for the fractal value `f`, the threshold `θ` and
/// the softness `w`, multiplied by the body envelope `clamp((1 − q − b (1 − f))/rim, 0, 1)` with the
/// squared normalised radius `q = |(x − c)/a|²` of the body and the billow depth `b`, and cut at the
/// flat base. These are visual choices of a stand-in
/// shape (see the module doc), not physical parameters.
///
/// Terms: PH-09-036
pub fn cumulus_density(
    domain: &Aabb,
    spacing: Length,
    shape: &CumulusShape,
) -> Result<Density, HeterogeneousError> {
    let h = spacing.value();
    if !(h.is_finite() && h > 0.0) {
        return Err(HeterogeneousError::InvalidParameter {
            name: "lattice spacing",
            value: h,
        });
    }
    let base = shape.base_cell.value();
    if !(base.is_finite() && base > 0.0) {
        return Err(HeterogeneousError::InvalidParameter {
            name: "base cell",
            value: base,
        });
    }
    if !(shape.softness.is_finite() && shape.softness > 0.0) {
        return Err(HeterogeneousError::InvalidParameter {
            name: "softness",
            value: shape.softness,
        });
    }
    if !(shape.rim.is_finite() && shape.rim > 0.0 && shape.rim <= 1.0) {
        return Err(HeterogeneousError::InvalidParameter {
            name: "rim",
            value: shape.rim,
        });
    }
    let radii = shape.body_radii;
    if !(radii.x > 0.0 && radii.y > 0.0 && radii.z > 0.0) {
        return Err(HeterogeneousError::InvalidParameter {
            name: "body radius",
            value: radii.x.min(radii.y).min(radii.z),
        });
    }
    if !(shape.billow.is_finite() && (0.0..1.0).contains(&shape.billow)) {
        return Err(HeterogeneousError::InvalidParameter {
            name: "billow",
            value: shape.billow,
        });
    }
    if !shape.base_height.is_finite() {
        return Err(HeterogeneousError::InvalidParameter {
            name: "base height",
            value: shape.base_height,
        });
    }
    if !(shape.threshold.is_finite() && (0.0..1.0).contains(&shape.threshold)) {
        return Err(HeterogeneousError::InvalidParameter {
            name: "threshold",
            value: shape.threshold,
        });
    }
    let ext = [
        domain.max.x - domain.min.x,
        domain.max.y - domain.min.y,
        domain.max.z - domain.min.z,
    ];
    let dims = ext.map(|e| (e / h).ceil() as usize + 1);
    let rng = Rng::new(shape.seed, 0);
    let mut values = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
    for k in 0..dims[2] {
        for j in 0..dims[1] {
            for i in 0..dims[0] {
                let p = Vec3::new(
                    domain.min.x + i as f64 * h,
                    domain.min.y + j as f64 * h,
                    domain.min.z + k as f64 * h,
                );
                let f = fractal(&rng, p, base, shape.octaves);
                let above = ((f - shape.threshold) / shape.softness).clamp(0.0, 1.0);
                let c = shape.body_center;
                let q = ((p.x - c.x) / radii.x).powi(2)
                    + ((p.y - c.y) / radii.y).powi(2)
                    + ((p.z - c.z) / radii.z).powi(2);
                let inside = 1.0 - q - shape.billow * (1.0 - f);
                let envelope = (inside / shape.rim).clamp(0.0, 1.0);
                let base = if p.z < shape.base_height { 0.0 } else { 1.0 };
                values.push(above * envelope * base);
            }
        }
    }
    let lattice = Lattice::new(domain.min, spacing, dims, values)?;
    Ok(Density::Lattice(lattice))
}
