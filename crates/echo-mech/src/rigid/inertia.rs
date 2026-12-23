//! Mass properties of rigid bodies: analytic inertia of simple shapes and the volume
//! integral of a closed triangle mesh.
//!
//! Analytic formulas (uniform density, principal axes along the body axes, origin at the
//! centre of mass; `a, b, c` are the half-extents):
//!
//! - sphere of radius `r`: `I = (2/5) m r²` about every axis;
//! - box: `I_x = m (b² + c²) / 3` and cyclic;
//! - solid cylinder of radius `r` and half-height `h`: `I_axis = m r² / 2`,
//!   `I_transverse = m (3 r² + 4 h²) / 12`.
//!
//! Mesh: the mass properties of a closed, consistently oriented triangle mesh are the sums of
//! signed tetrahedra `(0, a, b, c)`. For a tetrahedron of volume `V` with vertices
//! `p_0 = 0, p_1 = a, p_2 = b, p_3 = c`, the second moments of uniform density are
//! `∫ x_i x_j dV = V/20 (Σ_k p_{k,i} p_{k,j} + (Σ_k p_{k,i})(Σ_k p_{k,j}))` (Terms: PH-03-038).
//! Shifting to the centre of mass uses the parallel-axis form `Σ_cm = S − M c cᵀ`, and the
//! inertia tensor is `I = tr(Σ_cm) 1 − Σ_cm`.
//!
//! Terms: PH-03-038, PH-03-002

use echo_core::units::{Density, Length, Mass};

use super::MomentOfInertia;
use super::vec3::{V3, cross, dot, scale};

/// Errors from mesh mass-property integration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshError {
    /// The mesh has no triangles.
    Empty,
    /// The signed volume of the mesh is zero (not a closed surface).
    ZeroVolume,
}

/// Mass, centre of mass and inertia tensor of a triangle mesh.
///
/// The inertia tensor is expressed in the coordinates of the mesh, about the centre of mass.
///
/// Terms: PH-03-038
#[derive(Debug, Clone, PartialEq)]
pub struct MeshProperties {
    /// Total mass `ρ |V|`.
    pub mass: Mass,
    /// Centre of mass.
    pub center: [Length; 3],
    /// Inertia tensor about the centre of mass (row-major, symmetric).
    pub inertia: [[MomentOfInertia; 3]; 3],
}

/// Principal moments of inertia of a solid sphere: `2/5 m r²` on each axis.
///
/// Source: standard rigid-body result (uniform sphere); see Goldstein, *Classical Mechanics*,
/// the rigid-body chapter (bibliographic detail to be confirmed).
///
/// Terms: PH-03-038
pub fn sphere_inertia(mass: Mass, radius: Length) -> [MomentOfInertia; 3] {
    let m = mass.value();
    let r = radius.value();
    let i = 0.4 * m * r * r;
    [MomentOfInertia::new(i); 3]
}

/// Principal moments of inertia of a uniform box with half-extents `[a, b, c]` (axes x, y, z).
///
/// Terms: PH-03-038
pub fn box_inertia(mass: Mass, half_extents: [Length; 3]) -> [MomentOfInertia; 3] {
    let m = mass.value();
    let [a, b, c] = half_extents.map(|h| h.value());
    [
        MomentOfInertia::new(m * (b * b + c * c) / 3.0),
        MomentOfInertia::new(m * (a * a + c * c) / 3.0),
        MomentOfInertia::new(m * (a * a + b * b) / 3.0),
    ]
}

/// Principal moments of inertia of a solid cylinder along z, with radius `r` and half-height `h`.
///
/// Terms: PH-03-038
pub fn cylinder_inertia(mass: Mass, radius: Length, half_height: Length) -> [MomentOfInertia; 3] {
    let m = mass.value();
    let r = radius.value();
    let h = half_height.value();
    let transverse = m * (3.0 * r * r + 4.0 * h * h) / 12.0;
    [
        MomentOfInertia::new(transverse),
        MomentOfInertia::new(transverse),
        MomentOfInertia::new(0.5 * m * r * r),
    ]
}

/// Mass, centre of mass and inertia tensor of a closed triangle mesh at uniform `density`.
///
/// The orientation of the triangles is normalized by the sign of the total signed volume,
/// so a mesh whose faces point inward gives the same result as one with outward faces.
///
/// Terms: PH-03-038
///
/// # Errors
///
/// Returns [`MeshError::Empty`] for an empty mesh and [`MeshError::ZeroVolume`] when the
/// signed volume is zero.
pub fn mesh_mass_properties(
    triangles: &[[[Length; 3]; 3]],
    density: Density,
) -> Result<MeshProperties, MeshError> {
    if triangles.is_empty() {
        return Err(MeshError::Empty);
    }
    let rho = density.value();
    let tris: Vec<[V3; 3]> = triangles
        .iter()
        .map(|t| t.map(|p| p.map(|x| x.value())))
        .collect();

    // Signed volumes of the tetrahedra (0, a, b, c): V = a · (b × c) / 6.
    let vols: Vec<f64> = tris
        .iter()
        .map(|[a, b, c]| dot(*a, cross(*b, *c)) / 6.0)
        .collect();
    let total: f64 = vols.iter().sum();
    if total == 0.0 {
        return Err(MeshError::ZeroVolume);
    }
    let sign = total.signum();
    let volume = total.abs();

    let mut first = [0.0_f64; 3];
    let mut second = [[0.0_f64; 3]; 3];
    for ([a, b, c], v) in tris.iter().zip(vols.iter()) {
        let vs = v * sign;
        let s = [a, b, c].map(|p| *p);
        let centroid_sum = [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]];
        // ∫ x dV over the tetrahedron is V (a+b+c)/4.
        for (slot, c) in first.iter_mut().zip(centroid_sum.iter()) {
            *slot += vs * c / 4.0;
        }
        for (i, row) in second.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                let sum_pp = s[0][i] * s[0][j] + s[1][i] * s[1][j] + s[2][i] * s[2][j];
                *slot += vs * (sum_pp + centroid_sum[i] * centroid_sum[j]) / 20.0;
            }
        }
    }

    // Everything above is per unit density times volume: multiply by ρ.
    let mass = rho * volume;
    let com = scale(first, rho / mass);
    let second_origin = second.map(|row| row.map(|x| x * rho));
    // Central second moments: ∫ρ x x ᵀ − M c cᵀ.
    let mut sigma = [[0.0_f64; 3]; 3];
    for (i, row) in sigma.iter_mut().enumerate() {
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = second_origin[i][j] - mass * com[i] * com[j];
        }
    }
    let trace = sigma[0][0] + sigma[1][1] + sigma[2][2];
    let mut inertia = [[MomentOfInertia::new(0.0); 3]; 3];
    for (i, row) in inertia.iter_mut().enumerate() {
        for (j, slot) in row.iter_mut().enumerate() {
            let delta = if i == j { trace } else { 0.0 };
            *slot = MomentOfInertia::new(delta - sigma[i][j]);
        }
    }
    Ok(MeshProperties {
        mass: Mass::new(mass),
        center: com.map(Length::new),
        inertia,
    })
}
