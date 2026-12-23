//! Quadratic tetrahedron beam tests: cantilever convergence, smooth
//! theoretical-order convergence, and natural modes (bending, longitudinal,
//! torsion) compared with independent beam references.
//!
//! Terms: PH-04-001, PH-04-012, PH-04-013

use echo_continuum::elastic::beam::{BeamSection, cantilever_timoshenko_deflection};
use echo_continuum::elastic::{
    EigenOptions, MassKind, QuadMesh, SolveOptions, Stiffness, TetMesh, solve_linear_elasticity,
    solve_quadratic_eigenmodes, solve_quadratic_elasticity, surface_traction_loads,
};
use echo_core::math::Vec3;
use echo_core::units::{Density, Force, Length, Pressure};

fn cantilever_quad(l: f64, nx: usize, ny: usize, nz: usize) -> (f64, f64, usize, usize) {
    let w = 1.0;
    let h = 1.0;
    let young = 1.0e9;
    let nu = 0.3;
    let force = 1000.0;
    let linear = TetMesh::box_grid(nx, ny, nz, Vec3::new(l, w, h)).unwrap();
    let mesh = QuadMesh::from_linear(&linear).unwrap();
    let material = Stiffness::isotropic(Pressure::new(young), nu).unwrap();
    let mut prescribed = vec![[None; 3]; mesh.node_count()];
    for (i, &p) in mesh.nodes().iter().enumerate() {
        if p.x <= 1e-9 {
            prescribed[i] = [Some(0.0), Some(0.0), Some(0.0)];
        }
    }
    let faces: Vec<_> = mesh
        .boundary_faces()
        .into_iter()
        .filter(|face| face.nodes.iter().all(|&i| mesh.nodes()[i].x >= l - 1e-9))
        .collect();
    let traction = force / (w * h);
    let loads = surface_traction_loads(
        &mesh,
        &faces,
        [
            Pressure::new(0.0),
            Pressure::new(0.0),
            Pressure::new(traction),
        ],
    )
    .unwrap();
    let sol = solve_quadratic_elasticity(
        &mesh,
        &material,
        &prescribed,
        &loads,
        &SolveOptions {
            tolerance: 1e-11,
            max_iterations: 50_000,
        },
    )
    .unwrap();
    let mut area_total = 0.0;
    let mut integral = 0.0;
    for face in &faces {
        let pa = mesh.nodes()[face.nodes[0]];
        let pb = mesh.nodes()[face.nodes[1]];
        let pc = mesh.nodes()[face.nodes[2]];
        let area = 0.5 * (pb - pa).cross(pc - pa).norm();
        let mid_avg = (sol.displacement()[face.nodes[3]].z
            + sol.displacement()[face.nodes[4]].z
            + sol.displacement()[face.nodes[5]].z)
            / 3.0;
        area_total += area;
        integral += area * mid_avg;
    }
    let avg = integral / area_total;
    let section =
        BeamSection::rectangular(Pressure::new(young), nu, Length::new(w), Length::new(h)).unwrap();
    let reference = cantilever_timoshenko_deflection(&section, Length::new(l), Force::new(force))
        .unwrap()
        .value();
    (avg, reference, mesh.node_count(), sol.iterations())
}

fn cantilever_linear(l: f64, nx: usize, ny: usize, nz: usize) -> (f64, f64, usize) {
    let w = 1.0;
    let h = 1.0;
    let young = 1.0e9;
    let nu = 0.3;
    let force = 1000.0;
    let mesh = TetMesh::box_grid(nx, ny, nz, Vec3::new(l, w, h)).unwrap();
    let material = Stiffness::isotropic(Pressure::new(young), nu).unwrap();
    let mut prescribed = vec![[None; 3]; mesh.node_count()];
    let mut tip_nodes = Vec::new();
    for (i, p) in mesh.nodes().iter().enumerate() {
        if p.x <= 1e-12 {
            prescribed[i] = [Some(0.0), Some(0.0), Some(0.0)];
        }
        if (p.x - l).abs() <= 1e-12 {
            tip_nodes.push(i);
        }
    }
    let mut loads = vec![Vec3::zero(); mesh.node_count()];
    for &i in &tip_nodes {
        loads[i] = Vec3::new(0.0, 0.0, force / tip_nodes.len() as f64);
    }
    let sol = solve_linear_elasticity(
        &mesh,
        &material,
        &prescribed,
        &loads,
        &SolveOptions {
            tolerance: 1e-11,
            max_iterations: 50_000,
        },
    )
    .unwrap();
    let defl = tip_nodes
        .iter()
        .map(|&i| sol.displacement()[i].z)
        .sum::<f64>()
        / tip_nodes.len() as f64;
    let section =
        BeamSection::rectangular(Pressure::new(young), nu, Length::new(w), Length::new(h)).unwrap();
    let reference = cantilever_timoshenko_deflection(&section, Length::new(l), Force::new(force))
        .unwrap()
        .value();
    (defl, reference, mesh.node_count())
}

#[test]
fn cantilever_deflection_converges_and_beats_linear_at_equal_dofs() {
    let l = 10.0;
    let mut errors = Vec::new();
    let mut last_nodes = 0usize;
    for (nx, ny, nz) in [(2usize, 1usize, 1usize), (4, 1, 1), (8, 1, 1)] {
        let (d, reference, nodes, iters) = cantilever_quad(l, nx, ny, nz);
        let error = (d - reference).abs() / reference;
        println!(
            "quad {nx}x{ny}x{nz}: nodes={nodes} deflection={d:e} timoshenko={reference:e} rel={error:e} iters={iters}"
        );
        errors.push(error);
        last_nodes = nodes;
    }
    assert!(
        errors[0] > errors[1] && errors[1] > errors[2],
        "cantilever error should decrease with refinement: {errors:?}"
    );
    assert!(
        errors[2] < 0.035,
        "finest quadratic error too large: {errors:?}"
    );

    // Compare a quadratic mesh with a linear mesh of the same number of nodes
    // and degrees of freedom.
    let (dq, reference, q_nodes, _) = cantilever_quad(l, 4, 1, 1);
    let (dl, reference_l, l_nodes) = cantilever_linear(l, 8, 2, 2);
    assert_eq!(
        q_nodes, l_nodes,
        "equal-DOF comparison requires equal nodes"
    );
    assert_eq!(reference, reference_l);
    let eq = (dq - reference).abs() / reference;
    let el = (dl - reference).abs() / reference;
    println!(
        "equal DOF: {q_nodes} nodes, quadratic rel={eq:e}, linear rel={el:e}, ratio={:.2}",
        el / eq
    );
    assert!(
        eq < 0.2 * el,
        "quadratic element should be much more accurate at equal DOF: {eq:e} vs {el:e}"
    );
    let _ = last_nodes;
}

fn exact_cubic(p: Vec3<f64>) -> Vec3<f64> {
    let (x, y) = (p.x, p.y);
    Vec3::new(
        x * x * x - 3.0 * x * y * y,
        y * y * y - 3.0 * y * x * x,
        0.0,
    )
}

#[test]
fn smooth_cubic_solution_converges_at_third_order_in_displacement() {
    let material = Stiffness::isotropic(Pressure::new(1.0e9), 0.3).unwrap();
    let mut rms_errors = Vec::new();
    let mut hs = Vec::new();
    for n in [2usize, 3, 4] {
        let linear = TetMesh::box_grid(n, n, 2, Vec3::new(1.0, 1.0, 1.0)).unwrap();
        let mesh = QuadMesh::from_linear(&linear).unwrap();
        let mut prescribed = vec![[None; 3]; mesh.node_count()];
        for (i, &p) in mesh.nodes().iter().enumerate() {
            let tol = 1e-12;
            let on_boundary = p.x <= tol
                || p.x >= 1.0 - tol
                || p.y <= tol
                || p.y >= 1.0 - tol
                || p.z <= tol
                || p.z >= 1.0 - tol;
            if on_boundary {
                let u = exact_cubic(p);
                prescribed[i] = [Some(u.x), Some(u.y), Some(u.z)];
            }
        }
        let loads = vec![Vec3::zero(); mesh.node_count()];
        let sol = solve_quadratic_elasticity(
            &mesh,
            &material,
            &prescribed,
            &loads,
            &SolveOptions {
                tolerance: 1e-11,
                max_iterations: 50_000,
            },
        )
        .unwrap();
        let samples = [
            [0.25, 0.25, 0.25, 0.25],
            [0.4, 0.1, 0.2, 0.3],
            [0.15, 0.35, 0.1, 0.4],
            [0.55, 0.15, 0.2, 0.1],
        ];
        let mut sum2 = 0.0;
        let mut count = 0usize;
        for tet in mesh.tets() {
            for l in samples {
                let mut n_shape = [0.0f64; 10];
                for a in 0..4 {
                    n_shape[a] = l[a] * (2.0 * l[a] - 1.0);
                }
                let pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
                for (k, &(a, b)) in pairs.iter().enumerate() {
                    n_shape[4 + k] = 4.0 * l[a] * l[b];
                }
                let mut p = Vec3::zero();
                let mut uh = Vec3::zero();
                for a in 0..10 {
                    p = p + mesh.nodes()[tet[a]] * n_shape[a];
                    uh = uh + sol.displacement()[tet[a]] * n_shape[a];
                }
                let err = uh - exact_cubic(p);
                sum2 += err.norm_sq();
                count += 1;
            }
        }
        let rms = (sum2 / count as f64).sqrt();
        println!("cubic n={n}: rms displacement error={rms:e}");
        rms_errors.push(rms);
        hs.push(1.0 / n as f64);
    }
    for k in 0..2 {
        let order = (rms_errors[k] / rms_errors[k + 1]).ln() / (hs[k] / hs[k + 1]).ln();
        println!("cubic convergence order={order:.3}");
        assert!(
            (2.8..3.2).contains(&order),
            "expected third-order L2 convergence, got {order}"
        );
    }
}

fn timoshenko_cantilever_frequencies(
    e: f64,
    rho: f64,
    nu: f64,
    b: f64,
    h: f64,
    l: f64,
    count: usize,
) -> Vec<f64> {
    let area = b * h;
    let inertia = b * h * h * h / 12.0;
    let g = e / (2.0 * (1.0 + nu));
    let kappa = 5.0 / 6.0;
    let ks = kappa * g * area;
    let ei = e * inertia;
    let det = |omega: f64| -> f64 {
        let deriv = |y: [f64; 4]| -> [f64; 4] {
            [
                y[1] + y[2],
                y[3] / ei,
                -(rho * area * omega * omega / ks) * y[0],
                -ks * y[2] - rho * inertia * omega * omega * y[1],
            ]
        };
        let integrate = |y0: [f64; 4]| -> [f64; 4] {
            let steps = 200usize;
            let dx = l / steps as f64;
            let mut y = y0;
            for _ in 0..steps {
                let k1 = deriv(y);
                let mut y2 = y;
                for i in 0..4 {
                    y2[i] += 0.5 * dx * k1[i];
                }
                let k2 = deriv(y2);
                let mut y3 = y;
                for i in 0..4 {
                    y3[i] += 0.5 * dx * k2[i];
                }
                let k3 = deriv(y3);
                let mut y4 = y;
                for i in 0..4 {
                    y4[i] += dx * k3[i];
                }
                let k4 = deriv(y4);
                for i in 0..4 {
                    y[i] += dx * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
                }
            }
            y
        };
        let ya = integrate([0.0, 0.0, 1.0, 0.0]);
        let yb = integrate([0.0, 0.0, 0.0, 1.0]);
        ya[2] * yb[3] - yb[2] * ya[3]
    };
    let mut roots = Vec::new();
    let mut prev_w = 0.0f64;
    let mut prev_d = det(prev_w);
    let step = 0.1;
    let mut k = 1usize;
    while roots.len() < count && k < 4000 {
        let w = k as f64 * step;
        let d = det(w);
        if prev_d * d <= 0.0 && d.abs() > 1e-14 {
            let mut lo = prev_w;
            let mut hi = w;
            let mut flo = prev_d;
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                let fm = det(mid);
                if flo * fm <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                    flo = fm;
                }
            }
            let root = 0.5 * (lo + hi);
            if roots.last().is_none_or(|&r: &f64| (root - r).abs() > 1e-3) {
                roots.push(root);
            }
        }
        prev_w = w;
        prev_d = d;
        k += 1;
    }
    roots
        .into_iter()
        .map(|omega| omega / (2.0 * core::f64::consts::PI))
        .collect()
}

fn square_torsion_constant(side: f64) -> f64 {
    let mut sum = 0.0;
    for k in 0..200 {
        let n = (2 * k + 1) as f64;
        sum += (0.5 * std::f64::consts::PI * n).tanh() / n.powi(5);
    }
    side.powi(4) / 3.0 * (1.0 - 192.0 / std::f64::consts::PI.powi(5) * sum)
}

#[test]
fn beam_natural_frequencies_match_timoshenko_torsion_and_longitudinal() {
    let l = 10.0;
    let b = 1.0;
    let h = 1.0;
    let e = 1.0e9;
    let rho = 1000.0;
    let nu = 0.3;
    let reference_bending = timoshenko_cantilever_frequencies(e, rho, nu, b, h, l, 3);
    println!("Timoshenko bending references: {reference_bending:?}");
    assert!((reference_bending[0] - 1.6027).abs() < 2e-3);
    assert!((reference_bending[1] - 9.6055).abs() < 5e-3);
    assert!((reference_bending[2] - 25.2639).abs() < 1e-2);

    let g = e / (2.0 * (1.0 + nu));
    let j_t = square_torsion_constant(b);
    let i_p = (b * h * h * h + h * b * b * b) / 12.0;
    let c_t = (g * j_t / (rho * i_p)).sqrt();
    let torsion_reference = c_t / (4.0 * l);
    let longitudinal_reference = (e / rho).sqrt() / (4.0 * l);
    println!(
        "torsion ref={torsion_reference:.4} Hz, longitudinal ref={longitudinal_reference:.4} Hz"
    );

    let mut mean_errors = Vec::new();
    for nx in [6usize, 8] {
        let linear = TetMesh::box_grid(nx, 1, 1, Vec3::new(l, b, h)).unwrap();
        let mesh = QuadMesh::from_linear(&linear).unwrap();
        let material = Stiffness::isotropic(Pressure::new(e), nu).unwrap();
        let prescribed: Vec<[Option<f64>; 3]> = mesh
            .nodes()
            .iter()
            .map(|&p| {
                if p.x <= 1e-9 {
                    [Some(0.0), Some(0.0), Some(0.0)]
                } else {
                    [None, None, None]
                }
            })
            .collect();
        let options = EigenOptions {
            mode_count: 8,
            mass_kind: MassKind::Consistent,
            tolerance: 1e-4,
            max_iterations: 80,
            pcg_tolerance: 1e-8,
            pcg_max_iterations: 20_000,
            seed: 0x0E_C0_40_01,
        };
        let modes =
            solve_quadratic_eigenmodes(&mesh, &material, Density::new(rho), &prescribed, &options)
                .unwrap();
        let freqs: Vec<f64> = modes.iter().map(|m| m.frequency.value()).collect();
        println!("beam {nx}x1x1 frequencies: {freqs:?}");
        // Ordering for a square section: bending y/z pairs (0,1), (2,3),
        // torsional (4), longitudinal (5), third bending pair (6,7).
        for (pair_idx, ref_f) in [
            ((0usize, 1usize), reference_bending[0]),
            ((2, 3), reference_bending[1]),
            ((6, 7), reference_bending[2]),
        ] {
            let mean = 0.5 * (freqs[pair_idx.0] + freqs[pair_idx.1]);
            let split = (freqs[pair_idx.0] - freqs[pair_idx.1]).abs() / mean;
            let err = (mean - ref_f).abs() / ref_f;
            assert!(split < 0.03, "bending pair split too large: {split}");
            let tol = if nx == 8 { 0.05 } else { 0.08 };
            assert!(
                err < tol,
                "bending {pair_idx:?} error {err} at nx={nx}: mean {mean} vs {ref_f}"
            );
            mean_errors.push(err);
        }
        let long_err = (freqs[5] - longitudinal_reference).abs() / longitudinal_reference;
        assert!(long_err < 0.02, "longitudinal error {long_err}");
    }
    // Bending errors decrease for all three pairs from nx=6 to nx=8.
    for pair in 0..3 {
        assert!(
            mean_errors[3 + pair] < mean_errors[pair],
            "bending refinement did not reduce error: {mean_errors:?}"
        );
    }

    // Torsion on a refined cross-section: 3x2x2 mesh, fifth mode.
    let linear = TetMesh::box_grid(3, 2, 2, Vec3::new(l, b, h)).unwrap();
    let mesh = QuadMesh::from_linear(&linear).unwrap();
    let material = Stiffness::isotropic(Pressure::new(e), nu).unwrap();
    let prescribed: Vec<[Option<f64>; 3]> = mesh
        .nodes()
        .iter()
        .map(|&p| {
            if p.x <= 1e-9 {
                [Some(0.0), Some(0.0), Some(0.0)]
            } else {
                [None, None, None]
            }
        })
        .collect();
    let options = EigenOptions {
        mode_count: 5,
        mass_kind: MassKind::Consistent,
        tolerance: 1e-4,
        max_iterations: 80,
        pcg_tolerance: 1e-8,
        pcg_max_iterations: 20_000,
        seed: 0x0E_C0_40_01,
    };
    let modes =
        solve_quadratic_eigenmodes(&mesh, &material, Density::new(rho), &prescribed, &options)
            .unwrap();
    let torsion_fem = modes[4].frequency.value();
    let torsion_err = (torsion_fem - torsion_reference).abs() / torsion_reference;
    println!("torsion FEM={torsion_fem:.4} Hz, ref={torsion_reference:.4} Hz, rel={torsion_err:e}");
    assert!(torsion_err < 0.05, "torsion frequency error {torsion_err}");
}
