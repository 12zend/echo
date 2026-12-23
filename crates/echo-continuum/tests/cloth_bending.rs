//! Bending tests: discrete-shell curvature convergence on oblique structured
//! and irregular meshes, rigid-motion invariance, and the heavy-elastica
//! cantilever.
//!
//! Terms: PH-04-062, PH-04-063

use echo_continuum::cloth::{
    ArealDensity, ClothSystem, LineTension, MinimizeOptions, SheetMaterial, TriangularMesh,
};
use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Dimensionless, Energy, Length, Pressure};

fn isotropic_material(d: f64) -> SheetMaterial {
    SheetMaterial::isotropic(
        Pressure::new(1.0e9),
        Dimensionless::new(0.3),
        Length::new(1.0e-4),
        ArealDensity::new(0.15),
        Energy::new(d),
    )
    .expect("valid material")
}

fn grid_mesh(width: f64, height: f64, nx: usize, ny: usize) -> TriangularMesh {
    TriangularMesh::rectangular_grid(Length::new(width), Length::new(height), nx, ny)
        .expect("valid grid")
}

fn irregular_mesh(
    width: f64,
    height: f64,
    nx: usize,
    ny: usize,
    jitter: f64,
    seed: u64,
) -> TriangularMesh {
    let rng = Rng::new(seed, 11);
    let mut rest = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            let mut x = width * i as f64 / nx as f64;
            let mut y = height * j as f64 / ny as f64;
            if i > 0 && i < nx && j > 0 && j < ny {
                let cell = (width / nx as f64).min(height / ny as f64);
                let pi = (j * (nx + 1) + i) as u32;
                x += 2.0 * jitter * cell * (rng.uniform_f64(pi, 0, 0) - 0.5);
                y += 2.0 * jitter * cell * (rng.uniform_f64(pi, 0, 1) - 0.5);
            }
            rest.push([x, y]);
        }
    }
    let mut triangles = Vec::with_capacity(2 * nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let a = j * (nx + 1) + i;
            let b = a + 1;
            let c = a + nx + 1;
            let d = c + 1;
            if (i + j) % 2 == 0 {
                triangles.push([a, b, d]);
                triangles.push([a, d, c]);
            } else {
                triangles.push([a, b, c]);
                triangles.push([b, d, c]);
            }
        }
    }
    TriangularMesh::from_triangles(&rest, &triangles).expect("valid irregular mesh")
}

/// Isometric cylinder of curvature `kappa` whose bend direction makes angle
/// `beta` with the rest mesh x axis.
fn cylinder_positions(mesh: &TriangularMesh, kappa: f64, beta: f64) -> Vec<Vec3<f64>> {
    let radius = 1.0 / kappa;
    let cb = beta.cos();
    let sb = beta.sin();
    let e1 = Vec3::new(1.0, 0.0, 0.0);
    let e2 = Vec3::new(0.0, 1.0, 0.0);
    let e3 = Vec3::new(0.0, 0.0, 1.0);
    mesh.rest_positions()
        .iter()
        .map(|p| {
            let s = p[0] * cb + p[1] * sb;
            let t = -p[0] * sb + p[1] * cb;
            let angle = kappa * s;
            e1 * (radius * angle.sin()) + e2 * t + e3 * (radius * (1.0 - angle.cos()))
        })
        .collect()
}

#[test]
fn bending_energy_converges_on_oblique_structured_and_irregular_meshes() {
    let d = 0.02;
    let kappa = 1.5;
    let width = 0.08;
    let height = 0.05;
    let area = width * height;
    let analytic = 0.5 * d * kappa * kappa * area;
    let betas = [0.0_f64, 0.37, core::f64::consts::FRAC_PI_4, 1.13];
    let resolutions = [(8usize, 6usize), (16, 12), (32, 24)];
    for &irregular in &[false, true] {
        for &beta in &betas {
            let mut errors = Vec::new();
            for (res_i, &(nx, ny)) in resolutions.iter().enumerate() {
                let mesh = if irregular {
                    irregular_mesh(width, height, nx, ny, 0.22, 500 + res_i as u64)
                } else {
                    grid_mesh(width, height, nx, ny)
                };
                let mut sys =
                    ClothSystem::new(mesh.clone(), isotropic_material(d)).expect("system");
                let positions = cylinder_positions(&mesh, kappa, beta);
                sys.set_positions(&positions).expect("positions");
                let e = sys.bending_energy().value();
                let rel = (e - analytic).abs() / analytic;
                errors.push(rel);
            }
            println!("bending irregular={irregular} beta={beta:.3} errors={errors:?}");
            assert!(
                errors[2] < 3.0e-3,
                "finest bending error too large: {errors:?} (irregular={irregular}, beta={beta})"
            );
            assert!(
                errors[1] > errors[2] * 2.0,
                "bending error did not decrease with refinement: {errors:?} (irregular={irregular}, beta={beta})"
            );
        }
    }
}

#[test]
fn bending_is_independent_of_bend_direction_on_the_same_mesh() {
    let d = 0.02;
    let kappa = 1.5;
    let mesh = irregular_mesh(0.08, 0.05, 16, 12, 0.25, 777);
    let mut energies = Vec::new();
    for &beta in &[0.0_f64, 0.4, 1.0, 1.57] {
        let mut sys = ClothSystem::new(mesh.clone(), isotropic_material(d)).expect("system");
        sys.set_positions(&cylinder_positions(&mesh, kappa, beta))
            .expect("positions");
        energies.push(sys.bending_energy().value());
    }
    let mean = energies.iter().sum::<f64>() / energies.len() as f64;
    let spread = (energies.iter().fold(f64::MIN, |a, b| a.max(*b))
        - energies.iter().fold(f64::MAX, |a, b| a.min(*b)))
        / mean;
    println!("bending direction spread={spread:e}");
    assert!(
        spread < 5.0e-3,
        "bending energy depends on direction: {energies:?} (spread {spread:e})"
    );
}

#[test]
fn rigid_motion_does_not_change_elastic_energy() {
    let d = 0.02;
    let mesh = irregular_mesh(0.08, 0.05, 10, 8, 0.2, 321);
    let mut sys = ClothSystem::new(mesh.clone(), isotropic_material(d)).expect("system");
    let positions: Vec<Vec3<f64>> = mesh
        .rest_positions()
        .iter()
        .map(|p| {
            Vec3::new(
                p[0] * 1.03 + 0.004 * (p[1] * 40.0).sin(),
                p[1] * 0.97 + 0.003 * (p[0] * 50.0).cos(),
                0.01 * (p[0] * 30.0).sin() * (p[1] * 25.0).cos(),
            )
        })
        .collect();
    sys.set_positions(&positions).expect("positions");
    let e0 = sys.elastic_energy_only().value();
    let axis = Vec3::new(0.3, -0.5, 0.81).normalized();
    let angle = 1.17_f64;
    let v = |p: Vec3<f64>| {
        let c = angle.cos();
        let s = angle.sin();
        p * c + axis.cross(p) * s + axis * (axis.dot(p) * (1.0 - c))
    };
    let shift = Vec3::new(0.7, -0.4, 0.25);
    let rotated: Vec<Vec3<f64>> = positions.iter().map(|p| v(*p) + shift).collect();
    sys.set_positions(&rotated).expect("rotated positions");
    let e1 = sys.elastic_energy_only().value();
    let rel = (e1 - e0).abs() / e0.abs().max(1.0e-30);
    println!("rigid motion elastic energy rel={rel:e}");
    assert!(
        rel < 1.0e-11,
        "rigid motion changed elastic energy: {e0:e} -> {e1:e} (rel {rel:e})"
    );
}

/// Independent heavy-elastica reference for a clamped cantilever under its
/// own weight, non-dimensionalized by `L`:
/// `theta'' = -beta (1-u) cos(theta)`, `theta(0)=0`, `theta'(1)=0`,
/// `beta = rho_A g L^3 / D`. Returns samples `(u, x/L, z_down/L, theta)`
/// on a uniform grid of `n + 1` points.
fn heavy_elastica_curve(beta: f64, n: usize) -> Vec<(f64, f64, f64, f64)> {
    let h = 1.0 / n as f64;
    let deriv =
        |u: f64, theta: f64, omega: f64| -> (f64, f64) { (omega, -beta * (1.0 - u) * theta.cos()) };
    let eval = |kappa0: f64| -> (f64, Vec<(f64, f64, f64, f64)>) {
        let mut theta = 0.0_f64;
        let mut omega = kappa0;
        let mut x = 0.0_f64;
        let mut z = 0.0_f64;
        let mut samples = Vec::with_capacity(n + 1);
        samples.push((0.0, 0.0, 0.0, 0.0));
        for step in 0..n {
            let u = step as f64 * h;
            let k1 = deriv(u, theta, omega);
            let k2 = deriv(u + 0.5 * h, theta + 0.5 * h * k1.0, omega + 0.5 * h * k1.1);
            let k3 = deriv(u + 0.5 * h, theta + 0.5 * h * k2.0, omega + 0.5 * h * k2.1);
            let k4 = deriv(u + h, theta + h * k3.0, omega + h * k3.1);
            let dtheta = (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0) * h / 6.0;
            let domega = (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1) * h / 6.0;
            let th_mid = theta + 0.5 * dtheta;
            x += th_mid.cos() * h;
            z += th_mid.sin() * h;
            theta += dtheta;
            omega += domega;
            samples.push(((step + 1) as f64 * h, x, z, theta));
        }
        (omega, samples)
    };
    let mut lo = 0.0_f64;
    let (om_lo, _) = eval(lo);
    let mut hi = 0.5 * beta.max(1.0);
    for _ in 0..80 {
        let (om_hi, _) = eval(hi);
        if om_hi > 0.0 {
            break;
        }
        hi *= 1.6;
    }
    assert!(om_lo < 0.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let (om, _) = eval(mid);
        if om > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    eval(0.5 * (lo + hi)).1
}

fn heavy_elastica_tip(beta: f64) -> (f64, f64) {
    let curves = heavy_elastica_curve(beta, 600);
    let last = curves.last().expect("curve has samples");
    (last.1, last.2)
}

fn elastica_initial_positions(
    mesh: &TriangularMesh,
    length: f64,
    curves: &[(f64, f64, f64, f64)],
) -> Vec<Vec3<f64>> {
    let n = curves.len() - 1;
    let dn = 1.0 / n as f64;
    mesh.rest_positions()
        .iter()
        .map(|p| {
            let u = (p[0] / length).clamp(0.0, 1.0);
            let fi = u / dn;
            let i0 = (fi.floor() as usize).min(n - 1);
            let frac = fi - i0 as f64;
            let a = curves[i0];
            let b = curves[i0 + 1];
            let x = (a.1 + frac * (b.1 - a.1)) * length;
            let z_down = (a.2 + frac * (b.2 - a.2)) * length;
            Vec3::new(x, p[1], -z_down)
        })
        .collect()
}

#[test]
fn cantilever_matches_heavy_elastica_for_three_load_ratios() {
    let rho_a: f64 = 0.15;
    let g: f64 = 9.81;
    let thickness: f64 = 1.0e-4;
    let young: f64 = 1.0e9;
    let nu: f64 = 0.3;
    let d = young * thickness.powi(3) / (12.0 * (1.0 - nu * nu));
    let bending_length = (d / (rho_a * g)).cbrt();
    let width = 0.02;
    // (beta, nx, initial guess angle is not used: warm start from reference)
    let cases = [(2.0_f64, 24usize, 2usize), (8.0, 48, 2), (20.0, 80, 2)];
    for &(beta, nx, ny) in &cases {
        let length = bending_length * beta.cbrt();
        let dx = length / nx as f64;
        let mesh = grid_mesh(length, width, nx, ny);
        let mat = SheetMaterial::isotropic_from_section(
            Pressure::new(young),
            Dimensionless::new(nu),
            Length::new(thickness),
            ArealDensity::new(rho_a),
        )
        .expect("material");
        let mut sys = ClothSystem::new(mesh.clone(), mat).expect("system");
        // Clamp the edge x = 0 and enforce zero rotation with a one-sided
        // second-order constraint on the first two interior columns.
        let k_s = 1.0e4 * d * width / (length * (ny + 1) as f64);
        let k_pen = k_s / (4.0 * dx * dx);
        for j in 0..=ny {
            let i0 = j * (nx + 1);
            sys.fix_vertex(i0, true).expect("fix");
            sys.add_linear_penalty(&[(i0 + 1, 4.0), (i0 + 2, -1.0)], LineTension::new(k_pen))
                .expect("penalty");
        }
        // Independent warm start from the heavy-elastica reference shape;
        // the minimiser still has to find the discrete equilibrium.
        let curves = heavy_elastica_curve(beta, 600);
        let initial = elastica_initial_positions(&mesh, length, &curves);
        sys.set_positions(&initial).expect("positions");
        sys.set_gravity(Acceleration::new(g));
        let opts = MinimizeOptions {
            max_iterations: 80,
            max_cg_iterations: 4000,
            force_tolerance: 1.0e-7,
            cg_relative_tolerance: 1.0e-7,
            ..MinimizeOptions::default()
        };
        let stats = sys.minimize_energy(&opts).expect("static solve");
        let positions = sys.positions();
        let mut z_tip = 0.0;
        let mut x_tip = 0.0;
        for j in 0..=ny {
            let idx = j * (nx + 1) + nx;
            z_tip += -positions[idx].z;
            x_tip += positions[idx].x;
        }
        z_tip /= (ny + 1) as f64;
        x_tip /= (ny + 1) as f64;
        let (ref_x, ref_z) = heavy_elastica_tip(beta);
        let rel_z = (z_tip / length - ref_z).abs() / ref_z.abs();
        let rel_x = (x_tip / length - ref_x).abs() / ref_x.abs();
        println!(
            "cantilever beta={beta} nx={nx} iters={} rel_z={rel_z:e} rel_x={rel_x:e}",
            stats.iterations
        );
        assert!(
            stats.converged,
            "beta={beta}: static solve did not converge: {stats:?}"
        );
        assert!(
            rel_z < 5.0e-3,
            "beta={beta}: tip deflection rel error {rel_z:e} (cloth {} vs ref {})",
            z_tip / length,
            ref_z
        );
        assert!(
            rel_x < 5.0e-3,
            "beta={beta}: tip horizontal rel error {rel_x:e} (cloth {} vs ref {})",
            x_tip / length,
            ref_x
        );
    }
}
