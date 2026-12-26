//! Rayleigh scattering Mueller matrix of randomly oriented anisotropic molecules.
//!
//! Terms: PH-08-013, PH-08-106, PH-08-024
//!
//! Conventions follow ADR-0005 (time factor `exp(−iωt)`, `S3 = 2 Im(E1 E2*)`, S3 > 0 is the
//! right-handed state seen by the receiver):
//! - Incident frame: `e1 = x̂`, `e2 = ŷ`, propagation `ẑ` (`ẑ × x̂ = ŷ`).
//! - Scattered frame at polar angle θ in the x–z plane: `n̂ = (sin θ, 0, cos θ)`,
//!   `e1' = θ̂ = (cos θ, 0, −sin θ)` (the scattering-plane reference, S1 axis) and
//!   `e2' = φ̂ = ŷ = n̂ × θ̂`.
//! - The dipole field of a molecule with polarizability `α` is `E_s ∝ (n̂ × α E) × n̂`.
//!   Its components along `θ̂`, `φ̂` give the Jones matrix `J_ab = u_a · α · e_b`.
//!
//! Orientation average. The molecule's polarizability `α` is a real symmetric tensor. Averaging
//! over random orientations gives the isotropic form
//! `⟨α_pq α_rs⟩ = a δ_pq δ_rs + b (δ_pr δ_qs + δ_ps δ_qr)`, with the invariants
//! `a = (2 I₁ − I₂)/15`, `b = (3 I₂ − I₁)/30`, `I₁ = (tr α)²`, `I₂ = tr(α²)`.
//! The King factor is `F = 3 I₂ / I₁` (Bodhaine et al. 1999), so with `I₁ = 1`:
//! `a = (6 − F)/45`, `b = (F − 1)/30`, and `a + 4b = F/9`.
//!
//! Consequences (checked in `tests/molecular.rs`):
//! - `∫ dΩ M11 = 4π · (2/3)(a + 4b)`, so the total cross section is `F` times the isotropic value.
//! - 90° natural-light depolarization `ρ = 2b/(a+3b)` equals `6(F−1)/(3+7F)`, the Bodhaine
//!   depolarization ratio. The degree of linear polarization at 90° is `(1−ρ)/(1+ρ)`.
//!
//! Mueller matrices are in the Stokes convention `S = (S0, S1, S2, S3)` with
//! `S0 = |E1|²+|E2|²`, `S1 = |E1|²−|E2|²`, `S2 = 2 Re(E1 E2*)`, `S3 = 2 Im(E1 E2*)`.
//! For a real Jones matrix `J`, the entries are `M_ij = ½ Tr(J σ_j Jᵀ σ_i)` (i, j ≤ 2),
//! `M_33 = det J`, and all other entries vanish.

/// 4×4 real matrix acting on `[S0, S1, S2, S3]`, row-major.
pub type Matrix4 = [[f64; 4]; 4];

/// Orientation-averaged Mueller matrix for `tr α = 1` (so `ᾱ² = 1/9`), before normalization.
///
/// `king` is the King factor `F ≥ 1` (`F = 1` is an isotropic molecule).
///
/// Terms: PH-08-013, PH-08-106
#[inline]
pub fn averaged_mueller(cos_theta: f64, king: f64) -> Matrix4 {
    assert!(king >= 1.0, "King factor must be >= 1, got {king}");
    assert!(
        (-1.0..=1.0).contains(&cos_theta),
        "cos θ must be in [-1, 1]"
    );
    let a = (6.0 - king) / 45.0;
    let b = (king - 1.0) / 30.0;
    let c2 = cos_theta * cos_theta;
    let ab = a + b;
    let m00 = 0.5 * ((a + 5.0 * b) + ab * c2);
    let m01 = 0.5 * ab * (c2 - 1.0);
    let m11 = 0.5 * ab * (c2 + 1.0);
    let m22 = ab * cos_theta;
    let m33 = (a - b) * cos_theta;
    [
        [m00, m01, 0.0, 0.0],
        [m01, m11, 0.0, 0.0],
        [0.0, 0.0, m22, 0.0],
        [0.0, 0.0, 0.0, m33],
    ]
}

/// Normalized phase matrix `P(θ)` with `∫ P11 dΩ / (4π) = 1` for a molecule with King factor `F`.
///
/// `P` is the `Matrix4` of `averaged_mueller` divided by the sphere average of `M11`, which is
/// `(2/3)(a + 4b) = 2F/27`.
///
/// Terms: PH-08-013, PH-08-106
#[inline]
pub fn phase_matrix(cos_theta: f64, king: f64) -> Matrix4 {
    let scale = 27.0 / (2.0 * king);
    let m = averaged_mueller(cos_theta, king);
    let mut out = [[0.0; 4]; 4];
    for (row_o, row_m) in out.iter_mut().zip(m.iter()) {
        for (o, v) in row_o.iter_mut().zip(row_m.iter()) {
            *o = scale * v;
        }
    }
    out
}

/// Cumulative probability of the scattering cosine: `C(μ) = P(cos θ' ≤ μ)` for unpolarized light.
///
/// The density is `p(μ) = P11(μ)/2` with `P11 = (27/(4F)) [(a + 5b) + μ²(a + b)]`, and `C(1) = 1`.
///
/// Terms: PH-08-106
#[inline]
pub fn scattering_cdf(mu: f64, king: f64) -> f64 {
    let a = (6.0 - king) / 45.0;
    let b = (king - 1.0) / 30.0;
    let pref = 27.0 / (8.0 * king);
    pref * ((a + 5.0 * b) * (mu + 1.0) + (a + b) * (mu.powi(3) + 1.0) / 3.0)
}

/// Samples `cos θ` by inverting [`scattering_cdf`] for a uniform number `u ∈ [0, 1]`.
///
/// Closed-form Cardano solution of the depressed cubic followed by one Newton polish step.
/// The result is deterministic in `u`; random numbers come from the caller (`echo_core::rng`).
///
/// Terms: PH-08-106
#[inline]
pub fn sample_cos_theta(u: f64, king: f64) -> f64 {
    assert!((0.0..=1.0).contains(&u), "u must be in [0, 1]");
    if u == 0.0 {
        return -1.0;
    }
    if u == 1.0 {
        return 1.0;
    }
    let a = (6.0 - king) / 45.0;
    let b = (king - 1.0) / 30.0;
    let c1 = a + 5.0 * b;
    let c3 = (a + b) / 3.0;
    let pref = 27.0 / (8.0 * king);
    let p = c1 / c3;
    let q = (u - 0.5) / (pref * c3);
    let p3 = p / 3.0;
    let h = 0.5 * q;
    let s = (h * h + p3 * p3 * p3).sqrt();
    let w = if h >= 0.0 {
        (h + s).cbrt()
    } else {
        (h - s).cbrt()
    };
    let mut mu = if w != 0.0 { w - p3 / w } else { 0.0 };
    let f = scattering_cdf(mu, king) - u;
    let df = pref * (c1 + 3.0 * c3 * mu * mu);
    mu = (mu - f / df).clamp(-1.0, 1.0);
    mu
}

#[cfg(test)]
mod tests {
    use super::*;

    type Mat2 = [[f64; 2]; 2];
    type Mat3 = [[f64; 3]; 3];

    const SIGMA: [Mat2; 3] = [
        [[1.0, 0.0], [0.0, 1.0]],
        [[1.0, 0.0], [0.0, -1.0]],
        [[0.0, 1.0], [1.0, 0.0]],
    ];

    fn mat2_mul(a: &Mat2, b: &Mat2) -> Mat2 {
        let mut out = [[0.0; 2]; 2];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = a[i][0] * b[0][j] + a[i][1] * b[1][j];
            }
        }
        out
    }

    fn mat2_transpose(a: &Mat2) -> Mat2 {
        [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
    }

    fn trace2(a: &Mat2) -> f64 {
        a[0][0] + a[1][1]
    }

    fn jones(x: &Mat3, mu: f64) -> Mat2 {
        let s = (1.0 - mu * mu).max(0.0).sqrt();
        [
            [mu * x[0][0] - s * x[2][0], mu * x[0][1] - s * x[2][1]],
            [x[1][0], x[1][1]],
        ]
    }

    fn bilinear(ja: &Mat2, jb: &Mat2) -> Matrix4 {
        let mut q = [[0.0; 4]; 4];
        let jbt = mat2_transpose(jb);
        for (i, si) in SIGMA.iter().enumerate() {
            for (j, sj) in SIGMA.iter().enumerate() {
                let t = mat2_mul(&mat2_mul(&mat2_mul(ja, sj), &jbt), si);
                q[i][j] = 0.5 * trace2(&t);
            }
        }
        q[3][3] = 0.5
            * (ja[0][0] * jb[1][1] + ja[1][1] * jb[0][0] - ja[0][1] * jb[1][0] - ja[1][0] * jb[0][1]);
        q
    }

    fn add_scaled(acc: &mut Matrix4, m: &Matrix4, s: f64) {
        for (row_a, row_m) in acc.iter_mut().zip(m.iter()) {
            for (a, v) in row_a.iter_mut().zip(row_m.iter()) {
                *a += s * v;
            }
        }
    }

    fn unit(p: usize, q: usize) -> Mat3 {
        let mut e = [[0.0; 3]; 3];
        e[p][q] = 1.0;
        e
    }

    fn reference_averaged_mueller(cos_theta: f64, king: f64) -> Matrix4 {
        let a = (6.0 - king) / 45.0;
        let b = (king - 1.0) / 30.0;
        let mut x_part = [[0.0; 4]; 4];
        let diag: Vec<Mat2> = (0..3).map(|p| jones(&unit(p, p), cos_theta)).collect();
        for ja in &diag {
            for jb in &diag {
                add_scaled(&mut x_part, &bilinear(ja, jb), 1.0);
            }
        }
        let mut y_part = [[0.0; 4]; 4];
        for p in 0..3 {
            for q in 0..3 {
                let jpq = jones(&unit(p, q), cos_theta);
                let jqp = jones(&unit(q, p), cos_theta);
                add_scaled(&mut y_part, &bilinear(&jpq, &jpq), 1.0);
                add_scaled(&mut y_part, &bilinear(&jpq, &jqp), 1.0);
            }
        }
        let mut out = [[0.0; 4]; 4];
        add_scaled(&mut out, &x_part, a);
        add_scaled(&mut out, &y_part, b);
        out
    }

    #[test]
    fn closed_form_matches_tensor_average() {
        for king in [1.0, 1.05, 1.5, 3.0] {
            for cos_theta in [-1.0, -0.7, -0.3, 0.0, 0.25, 0.8, 1.0] {
                let got = averaged_mueller(cos_theta, king);
                let exp = reference_averaged_mueller(cos_theta, king);
                for i in 0..4 {
                    for j in 0..4 {
                        assert!(
                            (got[i][j] - exp[i][j]).abs() < 1e-15,
                            "king={king} cos_theta={cos_theta} [{i}][{j}]: got {} exp {}",
                            got[i][j],
                            exp[i][j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cardano_sample_inverts_cdf() {
        for king in [1.0, 1.05, 1.5, 3.0] {
            for k in 0..=100 {
                let u = k as f64 / 100.0;
                let mu = sample_cos_theta(u, king);
                let err = (scattering_cdf(mu, king) - u).abs();
                assert!(
                    err < 1e-14,
                    "king={king} u={u}: mu={mu} err={err:e}"
                );
            }
        }
    }
}
