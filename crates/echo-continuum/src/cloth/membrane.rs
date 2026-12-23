//! Orthotropic St. Venant–Kirchhoff membrane triangle finite element.
//!
//! The deformation gradient is `F = D_s D_m^{-1}` (3x2). The Green–Lagrange
//! strain in rest coordinates is `E = (F^T F - I) / 2`; the second
//! Piola–Kirchhoff stress is `S = Q : E`, with `Q` rotated from the material
//! warp/weft axes to the rest-mesh axes. Energy per triangle is
//! `(A_rest t / 2) E : S`.
//!
//! Terms: PH-04-062, PH-04-063
#![allow(clippy::needless_range_loop)]

use crate::cloth::material::SheetMaterial;
use crate::cloth::mesh::TriangularMesh;

/// Local triangle evaluation result. Local DOF order is
/// `[node0 x,y,z, node1 x,y,z, node2 x,y,z]`.
pub(crate) struct TriangleTerms {
    pub(crate) energy: f64,
    pub(crate) grad: [f64; 9],
    pub(crate) hess: Option<[[f64; 9]; 9]>,
}

type Sym2 = (f64, f64, f64); // (11, 22, 12)

pub(crate) fn triangle_terms(
    mesh: &TriangularMesh,
    material: &SheetMaterial,
    tri_index: usize,
    x: &[f64],
    need_hess: bool,
) -> TriangleTerms {
    let tri = mesh.triangles[tri_index];
    let p_local = [
        [x[3 * tri[0]], x[3 * tri[0] + 1], x[3 * tri[0] + 2]],
        [x[3 * tri[1]], x[3 * tri[1] + 1], x[3 * tri[1] + 2]],
        [x[3 * tri[2]], x[3 * tri[2] + 1], x[3 * tri[2] + 2]],
    ];
    let inv = mesh.rest_inv_dm[tri_index];
    let mut f = [[0.0; 2]; 3];
    for c in 0..3 {
        let d1 = p_local[1][c] - p_local[0][c];
        let d2 = p_local[2][c] - p_local[0][c];
        for b in 0..2 {
            f[c][b] = d1 * inv[0][b] + d2 * inv[1][b];
        }
    }
    let mut c00 = 0.0;
    let mut c11 = 0.0;
    let mut c01 = 0.0;
    for row in &f {
        c00 += row[0] * row[0];
        c11 += row[1] * row[1];
        c01 += row[0] * row[1];
    }
    let e = (0.5 * (c00 - 1.0), 0.5 * (c11 - 1.0), 0.5 * c01);
    let s = apply_q(material, e);
    let coeff = mesh.rest_triangle_area[tri_index] * material.thickness;
    let energy = 0.5 * coeff * (s.0 * e.0 + s.1 * e.1 + 2.0 * s.2 * e.2);

    // dN/d(rest x,y) for local nodes 0,1,2.
    let dn1 = [inv[0][0], inv[0][1]];
    let dn2 = [inv[1][0], inv[1][1]];
    let dn0 = [-(dn1[0] + dn2[0]), -(dn1[1] + dn2[1])];
    let dn = [dn0, dn1, dn2];

    // F * S (3x2).
    let mut fs = [[0.0; 2]; 3];
    for (row_idx, row) in f.iter().enumerate() {
        fs[row_idx][0] = row[0] * s.0 + row[1] * s.2;
        fs[row_idx][1] = row[0] * s.2 + row[1] * s.1;
    }
    let mut grad = [0.0; 9];
    for k in 0..3 {
        for c in 0..3 {
            grad[3 * k + c] = coeff * (fs[c][0] * dn[k][0] + fs[c][1] * dn[k][1]);
        }
    }

    let hess = if need_hess {
        let mut df = [[[0.0; 2]; 3]; 9];
        for k in 0..3 {
            for c in 0..3 {
                let a = 3 * k + c;
                df[a][c][0] = dn[k][0];
                df[a][c][1] = dn[k][1];
            }
        }
        let mut de = [(0.0, 0.0, 0.0); 9];
        let mut ds = [(0.0, 0.0, 0.0); 9];
        for a in 0..9 {
            // de = sym(F^T df_a)
            let mut g00 = 0.0;
            let mut g11 = 0.0;
            let mut g01 = 0.0;
            for c in 0..3 {
                g00 += f[c][0] * df[a][c][0];
                g11 += f[c][1] * df[a][c][1];
                g01 += f[c][0] * df[a][c][1];
            }
            // E_ab = 0.5 (F^T dF + dF^T F), components:
            let e11 = g00;
            let e22 = g11;
            let e12 = 0.5
                * (g01 + {
                    let mut g10 = 0.0;
                    for c in 0..3 {
                        g10 += f[c][1] * df[a][c][0];
                    }
                    g10
                });
            de[a] = (e11, e22, e12);
            ds[a] = apply_q(material, de[a]);
        }
        let mut h = [[0.0; 9]; 9];
        for a in 0..9 {
            // F * dS_a (3x2)
            let mut fds = [[0.0; 2]; 3];
            for row_idx in 0..3 {
                fds[row_idx][0] = f[row_idx][0] * ds[a].0 + f[row_idx][1] * ds[a].2;
                fds[row_idx][1] = f[row_idx][0] * ds[a].2 + f[row_idx][1] * ds[a].1;
            }
            for b in 0..9 {
                // (dF_b S + F dS_b) : dF_a? Use symmetric form
                // H_ab = coeff * [ (dF_a S) : dF_b + (F dS_a) : dF_b ].
                // Compute (dF_a S) row matrix:
                let mut dfs = [[0.0; 2]; 3];
                for row_idx in 0..3 {
                    dfs[row_idx][0] = df[a][row_idx][0] * s.0 + df[a][row_idx][1] * s.2;
                    dfs[row_idx][1] = df[a][row_idx][0] * s.2 + df[a][row_idx][1] * s.1;
                }
                let mut val = 0.0;
                for row_idx in 0..3 {
                    val += dfs[row_idx][0] * df[b][row_idx][0]
                        + dfs[row_idx][1] * df[b][row_idx][1]
                        + fds[row_idx][0] * df[b][row_idx][0]
                        + fds[row_idx][1] * df[b][row_idx][1];
                }
                h[a][b] = coeff * val;
            }
        }
        // Symmetrise against floating-point roundoff.
        for a in 0..9 {
            for b in (a + 1)..9 {
                let avg = 0.5 * (h[a][b] + h[b][a]);
                h[a][b] = avg;
                h[b][a] = avg;
            }
        }
        Some(h)
    } else {
        None
    };

    TriangleTerms { energy, grad, hess }
}

fn apply_q(material: &SheetMaterial, e: Sym2) -> Sym2 {
    material.apply_q_mesh(e.0, e.1, e.2)
}
