//! Quadratic tetrahedron stress concentration around a circular hole and
//! Lamé thick spherical shell tests.
//!
//! Terms: PH-04-001, PH-04-028

use echo_continuum::elastic::{
    QuadMesh, SolveOptions, Stiffness, TetMesh, quarter_plate_with_hole_mesh,
    solve_quadratic_elasticity, surface_pressure_loads, surface_traction_loads,
};
use echo_core::math::Vec3;
use echo_core::units::{Length, Pressure};

fn quarter_hole_stress_kt(
    r: f64,
    thickness: f64,
    n_angular: usize,
    n_radial: usize,
) -> (f64, f64, usize) {
    let w = 6.0;
    let h = 2.0;
    let sigma = 1.0e6;
    let linear = quarter_plate_with_hole_mesh(
        Length::new(w),
        Length::new(h),
        Length::new(thickness),
        Length::new(r),
        n_angular,
        n_radial,
        1,
    )
    .unwrap();
    let mesh = QuadMesh::from_linear(&linear).unwrap();
    let material = Stiffness::isotropic(Pressure::new(1.0e9), 0.3).unwrap();
    let tol = 1e-8;
    let mut prescribed = vec![[None; 3]; mesh.node_count()];
    for (i, &p) in mesh.nodes().iter().enumerate() {
        if p.x <= tol {
            prescribed[i][0] = Some(0.0);
        }
        if p.y <= tol {
            prescribed[i][1] = Some(0.0);
        }
        if p.z <= tol {
            prescribed[i][2] = Some(0.0);
        }
    }
    let faces: Vec<_> = mesh
        .boundary_faces()
        .into_iter()
        .filter(|face| {
            face.nodes
                .iter()
                .all(|&i| (mesh.nodes()[i].x - 0.5 * w).abs() <= 1e-8)
        })
        .collect();
    let loads = surface_traction_loads(
        &mesh,
        &faces,
        [Pressure::new(sigma), Pressure::new(0.0), Pressure::new(0.0)],
    )
    .unwrap();
    let sol = solve_quadratic_elasticity(
        &mesh,
        &material,
        &prescribed,
        &loads,
        &SolveOptions {
            tolerance: 1e-10,
            max_iterations: 50_000,
        },
    )
    .unwrap();
    let mut best = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, &p) in mesh.nodes().iter().enumerate() {
        let d = (p - Vec3::new(0.0, r, 0.0)).norm();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    assert!(best_d < 1e-9, "hole-top node not found, d={best_d}");
    let stress = sol.nodal_stress(best).unwrap();
    let net_factor = h / (h - 2.0 * r);
    let kt = stress.xx.value() / (sigma * net_factor);
    let peak_gross = stress.xx.value() / sigma;
    (kt, peak_gross, sol.iterations())
}

/// Heywood/Peterson finite-width central-hole stress concentration factor
/// based on the net section: `K_t = 3 - 3.13(d/W) + 3.66(d/W)^2 - 1.53(d/W)^3`.
/// The formula is used as a published reference, but the original text was not
/// opened for this task: **unverified**.
fn heywood_kt_net(d_over_w: f64) -> f64 {
    3.0 - 3.13 * d_over_w + 3.66 * d_over_w * d_over_w - 1.53 * d_over_w.powi(3)
}

#[test]
fn hole_stress_concentration_converges_to_finite_width_and_infinite_plate_limits() {
    let thickness = 0.05;
    let d_over_w = 0.4 / 2.0;
    let formula = heywood_kt_net(d_over_w);
    let (coarse_kt, _, _) = quarter_hole_stress_kt(0.2, thickness, 8, 4);
    let (fine_kt, fine_peak, _) = quarter_hole_stress_kt(0.2, thickness, 12, 8);
    let coarse_err = (coarse_kt - formula).abs() / formula;
    let fine_err = (fine_kt - formula).abs() / formula;
    println!(
        "finite-width d/W={d_over_w}: reference Kt={formula:.5}, coarse={coarse_kt:.5} (err {coarse_err:e}), fine={fine_kt:.5} (err {fine_err:e})"
    );
    assert!(
        fine_err < coarse_err,
        "hole stress concentration should approach finite-width reference: coarse {coarse_err:e}, fine {fine_err:e}"
    );
    assert!(coarse_err < 0.05, "coarse hole error {coarse_err:e}");
    assert!(fine_err < 0.03, "fine hole error {fine_err:e}");

    // Small-hole limit: peak stress / remote gross stress approaches the
    // infinite-plate Kirsch value 3 as d/W -> 0.
    let (_, small_peak, _) = quarter_hole_stress_kt(0.05, thickness, 12, 12);
    println!("small hole d/W=0.05: peak/gross={small_peak:.5}, infinite limit=3");
    assert!(
        (small_peak - 3.0).abs() / 3.0 < 0.04,
        "small-hole peak should approach 3: {small_peak}"
    );
    assert!(
        (small_peak - 3.0).abs() < (fine_peak - 3.0).abs(),
        "peak should approach 3 as the hole shrinks: d/W=0.2 peak={fine_peak}, d/W=0.05 peak={small_peak}"
    );
}

fn sphere_shell_octant_mesh(n: usize, k: usize, a: f64, b: f64) -> TetMesh {
    let mut used = std::collections::BTreeMap::new();
    let mut raw_nodes: Vec<(usize, usize, usize)> = Vec::new();
    let hex_tets = [
        [0, 1, 3, 7],
        [0, 2, 3, 7],
        [0, 1, 5, 7],
        [0, 2, 6, 7],
        [0, 4, 5, 7],
        [0, 4, 6, 7],
    ];
    let mut raw_tets: Vec<[usize; 4]> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            for l in 0..n {
                if i < k && j < k && l < k {
                    continue;
                }
                let mut hex = [0usize; 8];
                let coords = [
                    (0usize, 0usize, 0usize),
                    (1, 0, 0),
                    (0, 1, 0),
                    (1, 1, 0),
                    (0, 0, 1),
                    (1, 0, 1),
                    (0, 1, 1),
                    (1, 1, 1),
                ];
                for (v, &(di, dj, dl)) in coords.iter().enumerate() {
                    let key = (i + di, j + dj, l + dl);
                    let idx = *used.entry(key).or_insert_with(|| {
                        raw_nodes.push(key);
                        raw_nodes.len() - 1
                    });
                    hex[v] = idx;
                }
                for pat in &hex_tets {
                    raw_tets.push([hex[pat[0]], hex[pat[1]], hex[pat[2]], hex[pat[3]]]);
                }
            }
        }
    }
    let c = k as f64 / n as f64;
    let mut nodes = Vec::with_capacity(raw_nodes.len());
    for &(i, j, l) in &raw_nodes {
        let x = i as f64 / n as f64;
        let y = j as f64 / n as f64;
        let z = l as f64 / n as f64;
        let s = x.max(y).max(z);
        let r = a + (b - a) * (s - c) / (1.0 - c);
        let dir = Vec3::new(x, y, z).normalized();
        nodes.push(dir * r);
    }
    TetMesh::new(nodes, raw_tets).unwrap()
}

/// Lamé solution for a thick spherical shell, derived from radial equilibrium
/// and isotropic Hooke's law (textbook formula, original not re-opened:
/// **unverified**). Returns `(u_r, σ_rr, σ_θθ)`.
fn lame_sphere_solution(
    r: f64,
    a: f64,
    b: f64,
    p_i: f64,
    p_o: f64,
    e: f64,
    nu: f64,
) -> (f64, f64, f64) {
    let bcoef = (p_i - p_o) * a.powi(3) * b.powi(3) / (b.powi(3) - a.powi(3));
    let acoef = (p_i * a.powi(3) - p_o * b.powi(3)) / (b.powi(3) - a.powi(3));
    let sr = acoef - bcoef / r.powi(3);
    let st = acoef + bcoef / (2.0 * r.powi(3));
    let c1 = acoef * (1.0 - 2.0 * nu) / e;
    let c2 = bcoef * (1.0 + nu) / (2.0 * e);
    let u = c1 * r + c2 / (r * r);
    (u, sr, st)
}

struct SphereErrors {
    max_u_rel: f64,
    rms_rel: f64,
    max_stress_rel: f64,
}

fn sphere_shell_errors(n: usize, k: usize) -> (SphereErrors, usize) {
    let a = 1.0;
    let b = 2.0;
    let e = 1.0e9;
    let nu = 0.3;
    let p_i = 1.0e6;
    let p_o = 0.3e6;
    let linear = sphere_shell_octant_mesh(n, k, a, b);
    let mesh = QuadMesh::from_linear(&linear).unwrap();
    let material = Stiffness::isotropic(Pressure::new(e), nu).unwrap();
    let mut prescribed = vec![[None; 3]; mesh.node_count()];
    for (i, &p) in mesh.nodes().iter().enumerate() {
        if p.x.abs() < 1e-9 {
            prescribed[i][0] = Some(0.0);
        }
        if p.y.abs() < 1e-9 {
            prescribed[i][1] = Some(0.0);
        }
        if p.z.abs() < 1e-9 {
            prescribed[i][2] = Some(0.0);
        }
    }
    let faces = mesh.boundary_faces();
    let inner_faces: Vec<_> = faces
        .iter()
        .copied()
        .filter(|face| {
            face.nodes[..3]
                .iter()
                .all(|&i| (mesh.nodes()[i].norm() - a).abs() < 1e-8)
        })
        .collect();
    let outer_faces: Vec<_> = faces
        .iter()
        .copied()
        .filter(|face| {
            face.nodes[..3]
                .iter()
                .all(|&i| (mesh.nodes()[i].norm() - b).abs() < 1e-8)
        })
        .collect();
    let mut loads = surface_pressure_loads(&mesh, &inner_faces, Pressure::new(p_i)).unwrap();
    let outer_loads = surface_pressure_loads(&mesh, &outer_faces, Pressure::new(p_o)).unwrap();
    for (l, o) in loads.iter_mut().zip(outer_loads.iter()) {
        *l = *l + *o;
    }
    let sol = solve_quadratic_elasticity(
        &mesh,
        &material,
        &prescribed,
        &loads,
        &SolveOptions {
            tolerance: 1e-10,
            max_iterations: 50_000,
        },
    )
    .unwrap();
    let mut max_u = 0.0f64;
    let mut max_err = 0.0f64;
    let mut sum2 = 0.0f64;
    for (i, &p) in mesh.nodes().iter().enumerate() {
        let r = p.norm();
        let (ue, _, _) = lame_sphere_solution(r, a, b, p_i, p_o, e, nu);
        let dir = p * (1.0 / r);
        let ur = sol.displacement()[i].dot(dir);
        max_u = max_u.max(ue.abs());
        max_err = max_err.max((ur - ue).abs());
        sum2 += (ur - ue).powi(2);
    }
    let rms = (sum2 / mesh.node_count() as f64).sqrt();
    let mut max_s_err = 0.0f64;
    for el in 0..mesh.element_count() {
        let bary = [0.25, 0.25, 0.25, 0.25];
        let t = mesh.tets()[el];
        let pc =
            (mesh.nodes()[t[0]] + mesh.nodes()[t[1]] + mesh.nodes()[t[2]] + mesh.nodes()[t[3]])
                * 0.25;
        let rc = pc.norm();
        let st = sol.element_stress(el, bary).unwrap();
        let dir = pc * (1.0 / rc);
        let sr = dir.x * dir.x * st.xx.value()
            + dir.y * dir.y * st.yy.value()
            + dir.z * dir.z * st.zz.value()
            + 2.0
                * (dir.x * dir.y * st.xy.value()
                    + dir.x * dir.z * st.zx.value()
                    + dir.y * dir.z * st.yz.value());
        let trace = st.xx.value() + st.yy.value() + st.zz.value();
        let stt = 0.5 * (trace - sr);
        let (_, sr_e, st_e) = lame_sphere_solution(rc, a, b, p_i, p_o, e, nu);
        max_s_err = max_s_err
            .max((sr - sr_e).abs() / p_i)
            .max((stt - st_e).abs() / p_i);
    }
    (
        SphereErrors {
            max_u_rel: max_err / max_u,
            rms_rel: rms / max_u,
            max_stress_rel: max_s_err,
        },
        sol.iterations(),
    )
}

#[test]
fn thick_spherical_shell_matches_lame_solution_and_converges() {
    let (coarse, coarse_iters) = sphere_shell_errors(5, 3);
    let (fine, fine_iters) = sphere_shell_errors(6, 3);
    println!(
        "sphere n=5,k=3: max_u_rel={:.3e} rms_rel={:.3e} stress_rel={:.3e} iters={coarse_iters}",
        coarse.max_u_rel, coarse.rms_rel, coarse.max_stress_rel
    );
    println!(
        "sphere n=6,k=3: max_u_rel={:.3e} rms_rel={:.3e} stress_rel={:.3e} iters={fine_iters}",
        fine.max_u_rel, fine.rms_rel, fine.max_stress_rel
    );
    assert!(
        fine.rms_rel < coarse.rms_rel && fine.max_stress_rel < coarse.max_stress_rel,
        "shell errors should decrease with refinement"
    );
    assert!(
        coarse.max_u_rel < 0.08,
        "coarse displacement error too large"
    );
    assert!(
        coarse.rms_rel < 0.035,
        "coarse rms displacement error too large"
    );
    assert!(
        coarse.max_stress_rel < 0.055,
        "coarse stress error too large"
    );
    assert!(fine.max_u_rel < 0.065, "fine displacement error too large");
    assert!(fine.rms_rel < 0.03, "fine rms displacement error too large");
    assert!(fine.max_stress_rel < 0.04, "fine stress error too large");
}
