//! Rounded outer bottom edge of the drinking glass (T-0298).
//!
//! The arc is a meridian arc of a torus. Checks use values that do not come from the code under
//! test: the circle equation of the arc, a finite-difference gradient of the implicit function
//! `hypot(r - c_r, z - c_z) - rb`, the parity of ray crossings of a closed surface, and the
//! lossless water in the cup (every path carries radiance 1).
//!
//! Terms: PH-08-051, PH-08-038

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::SampledWavelengths;
use echo_core::units::SpectralRadiance;
use echo_light::geometry::{CupRegion, CupSpec, Ray, Shape, Torus};
use echo_light::integrator::{Material, PathConfig, Primitive, Scene, SpectralSurface, trace_path};
use echo_optmat::dispersion::Glass;
use std::path::Path;

const RO: f64 = 0.036;
const RI: f64 = 0.033;
const H: f64 = 0.10;
const T: f64 = 0.008;
const RHO: f64 = 0.0012;
const FILL: f64 = 0.07;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

/// Test dimensions, not a measured glass.
fn cup() -> CupSpec {
    CupSpec {
        outer_radius: RO,
        inner_radius: RI,
        height: H,
        bottom_thickness: T,
        rim_radius: RHO,
        segments: 64,
    }
}

/// The torus of the outer bottom edge: the one whose major radius is `RO - rb`.
fn fillet(rb: f64) -> Torus {
    let faces = cup().surfaces_rounded(None, rb).expect("rounded cup").faces;
    faces
        .iter()
        .find_map(|f| match f.shape {
            Shape::Torus(t) if t.major_radius == RO - rb => Some(t),
            _ => None,
        })
        .expect("the outer bottom edge is a torus")
}

/// `rb = 0` gives exactly the faces of the sharp cup, with and without water.
#[test]
fn zero_round_is_the_sharp_cup_bit_for_bit() {
    for fill in [None, Some(FILL)] {
        let sharp = cup().surfaces(fill).expect("sharp");
        let zero = cup().surfaces_rounded(fill, 0.0).expect("zero round");
        assert_eq!(sharp, zero, "fill {fill:?}");
    }
}

/// Invalid rounding is refused: negative, NaN, and larger than the base or the wall allow.
#[test]
fn rounding_outside_the_base_and_the_wall_is_refused() {
    let wall = RO - RI;
    for rb in [-1e-6, f64::NAN, T + 1e-6, wall + 1e-6] {
        assert!(cup().surfaces_rounded(None, rb).is_err(), "rb = {rb}");
    }
    assert!(cup().surfaces_rounded(None, T.min(wall)).is_ok());
}

/// The arc lies on its circle and its normal points away from the centre. For several arc
/// positions and two radii, a ray that meets the arc at a chosen point must return that point
/// (circle equation, residual below 1e-12 m) and the normal must match the finite-difference
/// gradient of `hypot(r - c_r, z - c_z) - rb`.
#[test]
fn arc_hits_its_circle_and_its_normal_is_the_gradient() {
    for rb in [0.001, 0.002] {
        let t = fillet(rb);
        let (cr, cz) = (RO - rb, rb);
        for deg in [-80.0_f64, -45.0, -10.0] {
            let phi = deg.to_radians();
            let n = (phi.cos(), phi.sin());
            let p = (cr + rb * n.0, cz + rb * n.1);
            // A ray from outside along the inward normal meets the arc at `p` first.
            let l = 0.02;
            let origin = v(p.0 + l * n.0, 0.0, p.1 + l * n.1);
            let dir = v(-n.0, 0.0, -n.1);
            let hit = t.intersect(&Ray::new(origin, dir)).expect("arc is hit");

            let (r_hit, z_hit) = (hit.point.x, hit.point.z);
            let residual = ((r_hit - cr).hypot(z_hit - cz) - rb).abs();
            assert!(
                residual < 1e-12,
                "circle residual {residual} at {deg} deg, rb {rb}"
            );
            assert!((r_hit - p.0).abs() < 1e-12 && (z_hit - p.1).abs() < 1e-12);

            // Finite-difference gradient of the implicit function at the hit point.
            let h = 1e-7;
            let f = |r: f64, z: f64| (r - cr).hypot(z - cz) - rb;
            let gr = (f(r_hit + h, z_hit) - f(r_hit - h, z_hit)) / (2.0 * h);
            let gz = (f(r_hit, z_hit + h) - f(r_hit, z_hit - h)) / (2.0 * h);
            let g = (gr * gr + gz * gz).sqrt();
            let (nx, ny, nz) = (hit.normal.x, hit.normal.y, hit.normal.z);
            assert!(
                (nx * nx + ny * ny + nz * nz - 1.0).abs() < 1e-12,
                "unit normal"
            );
            assert!(
                ny.abs() < 1e-12,
                "normal has no azimuthal part in this plane"
            );
            assert!(
                (nx - gr / g).abs() < 1e-6,
                "normal r {nx} vs gradient {}",
                gr / g
            );
            assert!(
                (nz - gz / g).abs() < 1e-6,
                "normal z {nz} vs gradient {}",
                gz / g
            );
            // Outward from the glass: away from the centre of the arc.
            assert!(
                nx * n.0 + nz * n.1 > 0.999_999,
                "normal points out of the glass"
            );
        }
    }
}

/// Crossings of a ray with the faces. Each crossing is found as the nearest hit after the
/// previous one, so every crossing is counted once.
fn crossings(faces: &[Shape], origin: Vec3<f64>, dir: Vec3<f64>) -> usize {
    let mut count = 0;
    let mut t0 = 0.0;
    loop {
        let mut best: Option<f64> = None;
        for f in faces {
            let mut ray = Ray::new(origin, dir);
            ray.t_min = t0;
            if let Some(hit) = f.intersect(&ray) {
                best = Some(best.map_or(hit.t, |b: f64| b.min(hit.t)));
            }
        }
        match best {
            None => return count,
            Some(t) => {
                count += 1;
                t0 = t + 1e-9;
            }
        }
    }
}

/// The faces that bound a region: those with the region on either side.
///
/// The glass and the water are two closed volumes. The glass is bounded by every face that
/// touches glass, and the water by every face that touches water, the water surface included.
/// A line that enters a closed surface leaves it, so each of the two sets is crossed an even
/// number of times. The water surface itself belongs to the water only.
fn bounding(faces: &[echo_light::geometry::CupFace], region: CupRegion) -> Vec<Shape> {
    faces
        .iter()
        .filter(|f| f.inside == region || f.outside == region)
        .map(|f| f.shape)
        .collect()
}

/// Every line through the rounded cup crosses the glass boundary and the water boundary an even
/// number of times, at every radius, with and without water.
#[test]
fn closed_rounded_glass_is_crossed_an_even_number_of_times() {
    let rng = Rng::new(0x0298, 0);
    for rb in [0.0, 0.001, 0.002] {
        for fill in [None, Some(FILL)] {
            let all = cup().surfaces_rounded(fill, rb).expect("cup").faces;
            let sets = [
                ("glass", bounding(&all, CupRegion::Glass)),
                ("water", bounding(&all, CupRegion::Water)),
            ];
            let (mut through, n) = (0_u32, 20_000_u32);
            for k in 0..n {
                let u = |d: u32| rng.uniform_f64(0, k, d);
                // Origin on a sphere of radius 0.5 m; target anywhere in the cup's box.
                let cos: f64 = 2.0 * u(0) - 1.0;
                let sin = (1.0 - cos * cos).sqrt();
                let (sp, cp) = (std::f64::consts::TAU * u(1)).sin_cos();
                let origin = v(sin * cp, sin * sp, cos) * 0.5;
                let (s, c) = (std::f64::consts::TAU * u(2)).sin_cos();
                let rr = RO * u(3).sqrt();
                let target = v(rr * c, rr * s, H * u(4));
                let dir = (target - origin).normalized();
                for (name, faces) in &sets {
                    if faces.is_empty() {
                        continue;
                    }
                    let count = crossings(faces, origin, dir);
                    assert_eq!(
                        count % 2,
                        0,
                        "rb {rb}, fill {fill:?}, {name}, line {k}: {count} crossings"
                    );
                    if *name == "glass" && count >= 2 {
                        through += 1;
                    }
                }
            }
            // The test is not vacuous: most lines go through the glass.
            assert!(through > n / 2, "only {through} lines cross the glass");
        }
    }
}

fn glass() -> Glass {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/glass/N-BK7.toml");
    Glass::load(&path).expect("N-BK7")
}

/// Water-like test medium (Sellmeier form), not the IAPWS index.
fn water() -> Glass {
    Glass::from_toml_str(
        "name = \"water-like\"\n[sellmeier]\nB = [0.6, 0.15, 0.0]\nC_um2 = [0.005, 0.02, 0.0]\nvalid_range_um = [0.3, 2.0]\n",
    )
    .expect("water-like")
}

fn rounded_cup_scene(rb: f64) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    let index = |region: CupRegion| match region {
        CupRegion::Air => None,
        CupRegion::Glass => Some(glass()),
        CupRegion::Water => Some(water()),
    };
    for face in cup().surfaces_rounded(Some(FILL), rb).expect("cup").faces {
        let inside = index(face.inside).expect("no face has air inside");
        let surface =
            SpectralSurface::dielectric_between(inside, index(face.outside), 0.0).expect("range");
        scene.push(Primitive::new(face.shape, Material::surface(surface)));
    }
    scene
}

/// A lossless glass of water with a rounded outer base is invisible under a uniform
/// environment: each path must return radiance 1. Targets are spread over the volume and over
/// the rounded edge itself, where the arc meets the wall and the base.
#[test]
fn rounded_glass_of_water_is_invisible() {
    let rb = 0.002;
    let scene = rounded_cup_scene(rb);
    let config = PathConfig {
        max_depth: 4096,
        rr_start_depth: u32::MAX,
        ..PathConfig::default()
    };
    let rng = Rng::new(0x0298, 1);
    let count = 40_000_u32;
    let (mut wrong, mut trapped) = (0, 0);
    for k in 0..count {
        let u = |d: u32| rng.uniform_f64(1, k, d);
        let cos: f64 = 2.0 * u(0) - 1.0;
        let sin = (1.0 - cos * cos).sqrt();
        let (sp, cp) = (std::f64::consts::TAU * u(1)).sin_cos();
        let from = v(sin * cp, sin * sp, cos) * 0.5 + v(0.0, 0.0, 0.05);
        let target = if k % 2 == 0 {
            // Random point of the cup's box.
            let (s, c) = (std::f64::consts::TAU * u(2)).sin_cos();
            let rr = RO * u(3).sqrt();
            v(rr * c, rr * s, H * u(4))
        } else {
            // A point of the rounded edge: radius in `[RO - rb, RO]`, height in `[0, rb]`.
            let (s, c) = (std::f64::consts::TAU * u(2)).sin_cos();
            let rr = (RO - rb) + rb * u(3);
            v(rr * c, rr * s, rb * u(4))
        };
        let ray = Ray::new(from, (target - from).normalized());
        let waves = SampledWavelengths::<1>::sample_hero(u(5));
        let l = trace_path(&scene, ray, &waves, &rng, 0, k, &config)[0].value();
        if l == 0.0 {
            trapped += 1;
        } else if (l - 1.0).abs() > 1e-9 {
            wrong += 1;
        }
    }
    eprintln!("rounded cup, rb {rb}: {count} paths, {wrong} leaked, {trapped} never left");
    assert_eq!((wrong, trapped), (0, 0));
}
