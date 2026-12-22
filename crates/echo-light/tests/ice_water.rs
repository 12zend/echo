//! Convex ice and the floating height (T-0071, items 2 and 4).
//!
//! Reference values do not use the code under test:
//! - a box `[0, a] x [0, b] x [0, c]` has volume `a b c` and, for a plane at height `h`,
//!   the volume below it `a b h` (closed forms);
//! - an irregular cube is measured by quadrature over the footprint, where the vertical extent of
//!   the solid at each `(x, y)` is the distance between the first hit from above and the first
//!   hit from below, both found on the triangle mesh (a method independent of the half-space
//!   formulas);
//! - Archimedes: a body of density `ρ_body` floats with the fraction `ρ_body / ρ_water` of its
//!   volume below the surface. The densities are the values of the constants below.
//!
//! Terms: PH-08-002, PH-03-030

use echo_core::math::Vec3;
use echo_light::geometry::{ConvexSolid, HalfSpace, Mesh, Ray, irregular_cube};

/// Density of ice Ih at 0 °C and 0.1 MPa, in kg m⁻³ (Feistel & Wagner 2006, to be verified
/// against the table; the value used here is the commonly quoted 917).
const RHO_ICE: f64 = 917.0;
/// Density of liquid water at 1 °C and 0.1 MPa, in kg m⁻³ (IAPWS R6-95 / Kell 1975, about
/// 999.90). The temperature of the D1 water.
const RHO_WATER: f64 = 999.90;

fn box_solid(a: f64, b: f64, c: f64) -> ConvexSolid {
    ConvexSolid::from_half_spaces(&[
        HalfSpace::new(Vec3::new(-1.0, 0.0, 0.0), 0.0),
        HalfSpace::new(Vec3::new(1.0, 0.0, 0.0), a),
        HalfSpace::new(Vec3::new(0.0, -1.0, 0.0), 0.0),
        HalfSpace::new(Vec3::new(0.0, 1.0, 0.0), b),
        HalfSpace::new(Vec3::new(0.0, 0.0, -1.0), 0.0),
        HalfSpace::new(Vec3::new(0.0, 0.0, 1.0), c),
    ])
    .expect("box")
}

#[test]
fn box_volume_and_volume_below_are_exact() {
    let (a, b, c) = (0.3, 0.2, 0.5);
    let s = box_solid(a, b, c);
    assert!(
        (s.volume() - a * b * c).abs() < 1e-15,
        "volume {}",
        s.volume()
    );
    assert!(s.mesh().is_closed());
    for h in [0.0, 0.1, 0.25, 0.5] {
        let v = s.volume_below(h).expect("below");
        assert!((v - a * b * h).abs() < 1e-15, "h {h}: {v}");
    }
    // A plane above the top leaves the whole box, below the bottom nothing.
    assert!((s.volume_below(10.0).expect("above") - s.volume()).abs() < 1e-15);
    assert_eq!(s.volume_below(-1.0).expect("below bottom"), 0.0);
}

#[test]
fn box_floats_at_the_archimedes_height() {
    // Density ratio 0.5 for a box of height 0.5: the surface is at half the height.
    let s = box_solid(0.3, 0.2, 0.5);
    let h = s.height_for_submerged_fraction(0.5).expect("height");
    assert!((h - 0.25).abs() < 1e-12, "h = {h}");
}

#[test]
fn irregular_cube_is_closed_and_convex_by_construction() {
    for seed in 0..20 {
        let s = irregular_cube(0.1, seed, 0.1, 0.2).expect("cube");
        assert!(s.mesh().is_closed(), "seed {seed}");
        assert!(s.volume() > 0.0);
        // The mesh volume (divergence theorem on triangles) agrees with the facet formula.
        let mesh_volume = s.mesh().signed_volume();
        assert!(
            (mesh_volume - s.volume()).abs() <= 1e-12 * s.volume(),
            "seed {seed}: mesh {mesh_volume} facet {}",
            s.volume()
        );
    }
}

/// Volume by quadrature of the vertical extent measured on the triangle mesh, over an `n x n`
/// grid of the footprint.
fn volume_by_mesh_rays(s: &ConvexSolid, n: usize) -> f64 {
    let mesh = Mesh::new(s.mesh());
    let (mut lo, mut hi) = (
        Vec3::new(f64::MAX, f64::MAX, f64::MAX),
        Vec3::new(f64::MIN, f64::MIN, f64::MIN),
    );
    for p in s.vertices() {
        lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
        hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
    }
    let (dx, dy) = ((hi.x - lo.x) / n as f64, (hi.y - lo.y) / n as f64);
    let mut total = 0.0;
    for i in 0..n {
        for j in 0..n {
            let x = lo.x + (i as f64 + 0.5) * dx;
            let y = lo.y + (j as f64 + 0.5) * dy;
            let from_above = mesh.intersect(&Ray::new(
                Vec3::new(x, y, hi.z + 1.0),
                Vec3::new(0.0, 0.0, -1.0),
            ));
            let from_below = mesh.intersect(&Ray::new(
                Vec3::new(x, y, lo.z - 1.0),
                Vec3::new(0.0, 0.0, 1.0),
            ));
            if let (Some(top), Some(bottom)) = (from_above, from_below) {
                let z_top = top.hit.point.z;
                let z_bottom = bottom.hit.point.z;
                total += (z_top - z_bottom).max(0.0) * dx * dy;
            }
        }
    }
    total
}

#[test]
fn irregular_cube_volume_agrees_with_mesh_ray_quadrature() {
    let s = irregular_cube(0.1, 7, 0.1, 0.2).expect("cube");
    let exact = s.volume();
    // Midpoint quadrature over the footprint: the error falls with the grid size.
    let coarse = volume_by_mesh_rays(&s, 200);
    let fine = volume_by_mesh_rays(&s, 800);
    eprintln!("exact {exact:.9e}, 200² {coarse:.9e}, 800² {fine:.9e}");
    let rel = |x: f64| (x - exact).abs() / exact;
    assert!(rel(fine) < 1e-4, "relative error {}", rel(fine));
    assert!(rel(fine) < rel(coarse), "the error must fall with the grid");
}

#[test]
fn submerged_fraction_of_a_floating_ice_cube_is_the_density_ratio() {
    let fraction = RHO_ICE / RHO_WATER;
    for seed in [1_u64, 2, 3] {
        let s = irregular_cube(0.04, seed, 0.1, 0.2).expect("cube");
        let h = s.height_for_submerged_fraction(fraction).expect("height");
        let below = s.volume_below(h).expect("below");
        let got = below / s.volume();
        assert!(
            (got - fraction).abs() < 1e-9,
            "seed {seed}: fraction {got} vs {fraction}"
        );
    }
}
