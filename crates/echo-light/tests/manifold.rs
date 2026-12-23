//! Tests of the specular manifold search (T-0092, PH-08-051, ADR-0004 correction).
//!
//! Reference values are independent of the implementation:
//!
//! - Analytic Snell's law and the lateral shift of a parallel plate, written from the geometry.
//! - Solid-angle ratio of a flat interface, `dω_b / dω_a = cos θ_a / (n_b² cos θ_b)` for air
//!   to the other side (from `sin θ_a = n sin θ_b`), and its mirror for the inward case.
//! - Central finite differences of the solver output for the curved case.
//! - A forward tracer that launches rays from an aperture, with Fresnel weights computed from
//!   the Born–Wolf formulas, written here without the solver. The brute-force solution count
//!   scans a dense grid of initial guesses.
//!
//! Refractive indices are test inputs, not constants of the physics code: air 1.0, water 1.333,
//! glass 1.5. The water value is from memory (Hale & Querry 1973, 589 nm), not checked against
//! the paper, so it is marked 要確認 here. The glass value is a round number for a test.
//!
//! The comparisons use 40000 backward points (the sabotage test 2000). The solution
//! sets near the axis are close to a ring, so the backward estimate has a heavy tail there.
//! A point exactly on the axis has a continuum of solutions and is not tested; the disk
//! average of the on-axis case only uses points off the axis.

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_light::geometry::{Ray, Sphere};
use echo_light::integrator::manifold::{
    Interaction, Manifold, SmoothShape, Solution, SpecularElement, unpolarized_reflectance,
};

type V = Vec3<f64>;

fn v(x: f64, y: f64, z: f64) -> V {
    V::new(x, y, z)
}

fn up() -> V {
    v(0.0, 0.0, 1.0)
}

fn assert_close(actual: f64, expected: f64, rel: f64, what: &str) {
    let scale = expected.abs().max(1e-300);
    assert!(
        (actual - expected).abs() <= rel * scale,
        "{what}: got {actual}, expected {expected} (relative tolerance {rel})"
    );
}

/// Tangent frame of a unit vector, for the finite-difference check.
fn frame(n: V) -> [V; 2] {
    let r = if n.x.abs() < 0.9 {
        v(1.0, 0.0, 0.0)
    } else {
        v(0.0, 1.0, 0.0)
    };
    let e1 = n.cross(r).normalized();
    [e1, n.cross(e1)]
}

/// Refracted direction of unit `d` through an interface whose unit normal `n` faces the
/// incident ray (`d · n < 0`), from index `eta = n_i / n_t`. `None` for total reflection.
fn refract_dir(d: V, n: V, eta: f64) -> Option<V> {
    let cos_i = -d.dot(n);
    let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
    (k >= 0.0).then(|| d * eta + n * (eta * cos_i - k.sqrt()))
}

fn refracting_sphere(center: V, radius: f64) -> SpecularElement {
    SpecularElement {
        shape: SmoothShape::Sphere { center, radius },
        interaction: Interaction::Refract {
            outside: 1.0,
            inside: GLASS,
        },
    }
}

const GLASS: f64 = 1.5;
const WATER: f64 = 1.333;

/// Chain of two refractions through a glass sphere of radius `R = 1 m` at the origin.
fn glass_ball() -> [SpecularElement; 2] {
    [
        refracting_sphere(V::zero(), 1.0),
        refracting_sphere(V::zero(), 1.0),
    ]
}

#[test]
fn parallel_plate_offset_and_jacobian_match_the_analytic_values() {
    let t = 0.4;
    let elements = [
        SpecularElement {
            shape: SmoothShape::Plane {
                point: v(0.0, 0.0, t),
                normal: up(),
            },
            interaction: Interaction::Refract {
                outside: 1.0,
                inside: GLASS,
            },
        },
        SpecularElement {
            shape: SmoothShape::Plane {
                point: V::zero(),
                normal: -up(),
            },
            interaction: Interaction::Refract {
                outside: 1.0,
                inside: GLASS,
            },
        },
    ];
    let depth = 0.7;
    for &a in &[0.0_f64, 0.3, 0.6, 1.0] {
        let omega = v(a.sin(), 0.0, a.cos());
        let target = v(0.0, 0.0, -depth);
        let m = Manifold::new(&elements, target, omega, 3.0);
        let s = m
            .solve_from(&[v(0.0, 0.0, t), V::zero()])
            .expect("the plate has a solution");

        // Snell's law in the plate, and the exit point below the target's ray.
        let theta_w = (a.sin() / GLASS).asin();
        let x2 = v(depth * a.tan(), 0.0, 0.0);
        let x1 = v(x2.x + t * theta_w.tan(), 0.0, t);
        assert!((s.vertices[0] - x1).norm() < 1e-9, "entry point");
        assert!((s.vertices[1] - x2).norm() < 1e-9, "exit point");

        // Lateral shift of the ray relative to the straight air extension of the entry ray.
        let shift_analytic = t * (a - theta_w).sin() / theta_w.cos();
        let air_extension_x = s.vertices[0].x - t * a.tan();
        let shift_numeric = (s.vertices[1].x - air_extension_x) * a.cos();
        assert!(
            (shift_numeric - shift_analytic).abs() < 1e-9,
            "lateral shift {shift_numeric} vs {shift_analytic}"
        );

        // Two parallel interfaces: the solid-angle ratio is one.
        assert!((s.jacobian - 1.0).abs() < 1e-9, "jacobian {}", s.jacobian);
        eprintln!(
            "plate a={a}: entry/exit err {:.1e}, shift {shift_numeric:.12} vs {shift_analytic:.12}, J−1 {:.1e}",
            (s.vertices[0] - x1).norm().max((s.vertices[1] - x2).norm()),
            s.jacobian - 1.0
        );
    }
}

#[test]
fn flat_water_solid_angle_ratio_is_cos_ratio_over_n_squared() {
    let elements = [SpecularElement {
        shape: SmoothShape::Plane {
            point: V::zero(),
            normal: up(),
        },
        interaction: Interaction::Refract {
            outside: 1.0,
            inside: WATER,
        },
    }];
    let target = v(5.0, 0.0, -2.0);
    for &a in &[0.2_f64, 0.7, 1.1, 1.4] {
        let omega = v(a.sin(), 0.0, a.cos());
        let m = Manifold::new(&elements, target, omega, 10.0);
        let guess = [v(target.x + 2.0 * a.tan(), 0.0, 0.0)];
        let s = m.solve_from(&guess).expect("flat water has a solution");
        let theta_w = (a.sin() / WATER).asin();
        let expected = a.cos() / (WATER * WATER * theta_w.cos());
        assert_close(s.jacobian, expected, 1e-9, &format!("water J at {a} rad"));
        eprintln!(
            "water a={a}: J {:.12} analytic {:.12} rel {:.1e}",
            s.jacobian,
            expected,
            (s.jacobian - expected).abs() / expected
        );
    }
}

#[test]
fn total_internal_reflection_has_no_chain_and_refraction_has_one() {
    let elements = [SpecularElement {
        shape: SmoothShape::Plane {
            point: V::zero(),
            normal: up(),
        },
        interaction: Interaction::Refract {
            outside: 1.0,
            inside: GLASS,
        },
    }];
    // The light comes from below (inside the glass); the target is in the air above.
    let target = v(0.0, 0.0, 1.0);
    let rng = Rng::new(11, 3);
    for &a in &[0.2_f64, 0.5] {
        let omega = v(a.sin(), 0.0, -a.cos());
        let m = Manifold::new(&elements, target, omega, 5.0);
        let s = m
            .solve_from(&[v(0.2, 0.0, 0.0)])
            .expect("below the critical angle the chain exists");
        let theta_out = (GLASS * a.sin()).asin();
        // Inside to outside: dω_out/dω_in = n² cos θ_in / cos θ_out.
        let expected = GLASS * GLASS * a.cos() / theta_out.cos();
        assert_close(s.jacobian, expected, 1e-9, "TIR-side J below critical");
    }

    let a = 0.9_f64; // beyond the critical angle asin(1/1.5) = 0.730 rad
    let omega = v(a.sin(), 0.0, -a.cos());
    let m = Manifold::new(&elements, target, omega, 5.0);
    for k in 0..50 {
        let guess = m.random_guess(&rng, 0, k);
        assert!(m.solve_from(&guess).is_none(), "TIR must give no chain");
    }
    assert_eq!(
        m.estimate_sum(|_| 1.0, &rng, 0, 200),
        0.0,
        "estimator: no chain"
    );
}

#[test]
fn glass_ball_jacobian_matches_central_finite_differences() {
    let elements = glass_ball();
    let target = v(0.2, 0.05, -1.4);
    let omega0 = v(0.05, 0.0, 1.0).normalized();
    let m0 = Manifold::new(&elements, target, omega0, 3.0);
    let rng = Rng::new(5, 1);
    let base = (0..2000)
        .find_map(|k| m0.solve_from(&m0.random_guess(&rng, 0, k)))
        .expect("the ball chain has a solution");

    // ω_D = −(direction of the last segment), as a function of the Sun direction ω.
    let omega_d = |omega: V| -> V {
        let m = Manifold::new(&elements, target, omega, 3.0);
        let s = m.solve_from(&base.vertices).expect("branch is followed");
        (target - s.vertices[1]).normalized() * -1.0
    };
    let d0 = omega_d(omega0);
    let f = frame(d0);
    let [e1, e2] = frame(omega0);
    let eps = 1e-6;
    let mut col = [[0.0; 2]; 2];
    for (j, e) in [e1, e2].into_iter().enumerate() {
        let plus = omega_d((omega0 + e * eps).normalized());
        let minus = omega_d((omega0 - e * eps).normalized());
        let diff = (plus - minus) * (0.5 / eps);
        col[0][j] = diff.dot(f[0]);
        col[1][j] = diff.dot(f[1]);
    }
    let det = (col[0][0] * col[1][1] - col[0][1] * col[1][0]).abs();
    assert_close(
        base.jacobian,
        det,
        1e-5,
        "ball J against finite differences",
    );
    eprintln!(
        "ball FD: J analytic {:.10}, finite difference {det:.10}, rel {:.1e}",
        base.jacobian,
        (base.jacobian - det).abs() / det
    );
}

/// Forward tracer: parallel rays from an aperture of radius `1 m` at distance `4 m` along `ω`,
/// refracted by the glass ball (Fresnel transmission at both faces, the reflected branch
/// dropped), landing on the plane `z = z_r`. Returns the disk-averaged irradiance per unit
/// aperture irradiance (unit normal to the beam), and its standard error.
fn forward_disk_irradiance(
    omega: V,
    z_r: f64,
    centre: (f64, f64),
    delta: f64,
    rays: u32,
    seed: u64,
) -> (f64, f64) {
    let rng = Rng::new(seed, 21);
    let ball = Sphere::new(V::zero(), 1.0);
    let e1 = v(0.0, 1.0, 0.0);
    let e2 = omega.cross(e1);
    let aperture_centre = omega * 4.0;
    let aperture_area = std::f64::consts::PI;
    let disk_area = std::f64::consts::PI * delta * delta;
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    for i in 0..rays {
        let r = rng.uniform_f64(i, 0, 0).sqrt();
        let phi = std::f64::consts::TAU * rng.uniform_f64(i, 0, 1);
        let origin = aperture_centre + e1 * (r * phi.cos()) + e2 * (r * phi.sin());
        let x = forward_one(&ball, origin, -omega, z_r, centre, delta) * aperture_area / disk_area;
        sum += x;
        sum_sq += x * x;
    }
    let n = f64::from(rays);
    let mean = sum / n;
    let var = (sum_sq / n - mean * mean).max(0.0);
    (mean, (var / n).sqrt())
}

/// Transmitted weight of one forward ray that lands inside the receiver disk, else 0.
fn forward_one(ball: &Sphere, origin: V, dir: V, z_r: f64, centre: (f64, f64), delta: f64) -> f64 {
    let Some(h1) = ball.intersect(&Ray::new(origin, dir)) else {
        return 0.0;
    };
    let cos1 = (-dir).dot(h1.normal).abs();
    let t1 = 1.0 - unpolarized_reflectance(1.0, GLASS, cos1);
    let Some(d1) = refract_dir(dir, h1.normal, 1.0 / GLASS) else {
        return 0.0;
    };
    let inner = Ray {
        origin: h1.point,
        dir: d1.normalized(),
        t_min: 1e-9,
        t_max: f64::INFINITY,
    };
    let Some(h2) = ball.intersect(&inner) else {
        return 0.0;
    };
    // Inside the glass the ray meets the back face from within: the outward normal faces away.
    let cos2 = inner.dir.dot(h2.normal).abs();
    let Some(d2) = refract_dir(inner.dir, -h2.normal, GLASS) else {
        return 0.0; // total internal reflection: the reflected branch is dropped
    };
    let t2 = 1.0 - unpolarized_reflectance(GLASS, 1.0, cos2);
    let s = (z_r - h2.point.z) / d2.z;
    if s <= 0.0 {
        return 0.0;
    }
    let land = h2.point + d2 * s;
    let inside = (land.x - centre.0).powi(2) + (land.y - centre.1).powi(2) < delta * delta;
    if inside { t1 * t2 } else { 0.0 }
}

/// Backward estimate of the disk-averaged irradiance: the mean over `points` uniform points of
/// the disk of the unbiased solution sum `Σ_s J_s T_s cos θ_D`. With `use_jacobian = false`
/// the Jacobian is replaced by one (the sabotaged estimator). Returns (mean, standard error).
fn backward_disk_irradiance(
    omega: V,
    z_r: f64,
    centre: (f64, f64),
    delta: f64,
    points: u32,
    use_jacobian: bool,
) -> (f64, f64) {
    let elements = glass_ball();
    let point_rng = Rng::new(99, 5);
    let est_rng = Rng::new(7, 9);
    let mut values = Vec::with_capacity(points as usize);
    for j in 0..points {
        let r = delta * point_rng.uniform_f64(j, 0, 0).sqrt();
        let phi = std::f64::consts::TAU * point_rng.uniform_f64(j, 0, 1);
        let y = v(centre.0 + r * phi.cos(), centre.1 + r * phi.sin(), z_r);
        let m = Manifold::new(&elements, y, omega, 3.0);
        let value = m.estimate_sum(
            |s: &Solution| {
                let last = s.vertices[1];
                let cos_d = ((y - last).normalized().z).abs();
                let j_factor = if use_jacobian { s.jacobian } else { 1.0 };
                j_factor * m.fresnel_weight(s) * cos_d
            },
            &est_rng,
            j,
            40000,
        );
        values.push(value);
    }
    let n = f64::from(points);
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

#[test]
fn glass_ball_back_irradiance_matches_forward_tracing_at_5_sigma() {
    let omega = v(0.0, 0.0, 1.0);
    // (label, receiver plane z, disk centre, disk radius). The second disk lies in the region
    // where three chains reach a point (see `solution_count_matches_brute_force...`).
    let cases = [
        ("axial", -1.5_f64, (0.0_f64, 0.0_f64), 0.05_f64),
        (
            "off-axis, two chains",
            -1.5_f64,
            (0.12_f64, 0.0_f64),
            0.05_f64,
        ),
        (
            "three-chain region",
            -1.1_f64,
            (0.07_f64, 0.0_f64),
            0.03_f64,
        ),
    ];
    for (label, z_r, centre, delta) in cases {
        let (f_mean, f_se) = forward_disk_irradiance(omega, z_r, centre, delta, 2_000_000, 1);
        let (b_mean, b_se) = backward_disk_irradiance(omega, z_r, centre, delta, 40000, true);
        let sigma = (f_se * f_se + b_se * b_se).sqrt();
        eprintln!(
            "{label}: forward {f_mean:.5} ± {f_se:.5}, backward {b_mean:.5} ± {b_se:.5}, \
             diff/σ = {:.2}, ratio = {:.4}",
            (f_mean - b_mean) / sigma,
            b_mean / f_mean
        );
        assert!(
            (f_mean - b_mean).abs() < 5.0 * sigma,
            "{label}: forward {f_mean} vs backward {b_mean} (σ {sigma})"
        );
    }
}

#[test]
fn sabotaged_jacobian_fails_the_comparison() {
    let omega = v(0.0, 0.0, 1.0);
    let z_r = -1.1;
    let delta = 0.03;
    let centre = (0.07, 0.0);
    let (f_mean, f_se) = forward_disk_irradiance(omega, z_r, centre, delta, 2_000_000, 1);
    let (b_mean, b_se) = backward_disk_irradiance(omega, z_r, centre, delta, 2000, false);
    let sigma = (f_se * f_se + b_se * b_se).sqrt();
    assert!(
        (f_mean - b_mean).abs() > 5.0 * sigma,
        "with J = 1 the comparison must fail: forward {f_mean}, backward {b_mean} (σ {sigma})"
    );
}

/// Brute force: Newton from a dense grid of initial front vertices on the Sun side of the ball,
/// with the back vertex on the chord through the refracted ray. Returns the distinct solutions.
fn brute_force_solutions(omega: V, target: V) -> Vec<Solution> {
    let elements = glass_ball();
    let m = Manifold::new(&elements, target, omega, 3.0);
    let [e1, e2] = frame(omega);
    let mut found: Vec<Solution> = Vec::new();
    let (nu, nv) = (120usize, 240usize);
    for iu in 0..nu {
        let theta = std::f64::consts::FRAC_PI_2 * (iu as f64 + 0.5) / nu as f64;
        for iv in 0..nv {
            let phi = std::f64::consts::TAU * (iv as f64 + 0.5) / nv as f64;
            let front = (omega * theta.cos()
                + e1 * (theta.sin() * phi.cos())
                + e2 * (theta.sin() * phi.sin()))
            .normalized();
            // The back vertex guess: where the refracted ray from the front point exits.
            let p1 = front;
            let Some(d1) = refract_dir(-omega, p1, 1.0 / GLASS) else {
                continue;
            };
            let Some(p2) = Sphere::new(V::zero(), 1.0)
                .intersect(&Ray {
                    origin: p1,
                    dir: d1.normalized(),
                    t_min: 1e-9,
                    t_max: f64::INFINITY,
                })
                .map(|h| h.point)
            else {
                continue;
            };
            if let Some(s) = m.solve_from(&[p1, p2])
                && !found.iter().any(|f| {
                    echo_light::integrator::manifold::same_solution(&f.vertices, &s.vertices)
                })
            {
                found.push(s);
            }
        }
    }
    found
}

#[test]
fn solution_count_matches_brute_force_and_the_unbiased_estimator() {
    let omega = v(0.0, 0.0, 1.0);
    let elements = glass_ball();
    let rng = Rng::new(3, 17);
    let mut seen_three = false;
    let targets = [
        v(0.02, 0.0, -1.1),
        v(0.07, 0.0, -1.1),
        v(0.12, 0.0, -1.1),
        v(0.3, 0.0, -1.1),
        v(0.3, 0.0, -1.5),
    ];
    for target in targets {
        let brute = brute_force_solutions(omega, target);
        let m = Manifold::new(&elements, target, omega, 3.0);
        if brute.len() == 3 {
            seen_three = true;
        }
        // The unbiased count: mean of the estimator over independent keys, with its standard
        // error (the recapture count is geometric, so its spread is wide).
        let keys = 2000u32;
        let samples: Vec<f64> = (0..keys)
            .map(|k| m.estimate_sum(|_| 1.0, &rng, k, 4000))
            .collect();
        let n = f64::from(keys);
        let mean = samples.iter().sum::<f64>() / n;
        let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        let se = (var / n).sqrt();
        eprintln!(
            "target {target:?}: brute-force solutions {}, unbiased count {mean:.4} ± {se:.4}",
            brute.len()
        );
        assert!(
            (mean - brute.len() as f64).abs() < 5.0 * se,
            "unbiased count {mean} ± {se} vs brute force {}",
            brute.len()
        );
    }
    assert!(
        seen_three,
        "the scanned targets must include a region with three chains"
    );
}
