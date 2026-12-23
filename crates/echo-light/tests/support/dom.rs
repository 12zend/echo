//! Independent reference for a plane-parallel slab: a one-dimensional discrete-ordinate solver
//! (azimuth-averaged, `m = 0` Fourier mode) with Gauss–Legendre nodes in `μ`, the phase function
//! averaged over the azimuth by quadrature, and adding-doubling of the layer matrices.
//!
//! The total reflectance and transmittance of a beam do not depend on its azimuth, so the `m = 0`
//! mode is enough. Nothing here comes from the Monte Carlo tracer: the kernel, the nodes and the
//! doubling are written in this file.
//!
//! Conventions. `μ > 0` is upward. `τ` is the optical depth measured downward from the top. The
//! beam enters at the top with normal irradiance `F₀ = 1` and direction `μ_b = −μ₀`. The ground
//! is black. Outputs: `R = 2π Σ W_i μ_i I_up,i(0) / μ₀` and `T = 2π Σ W_j |μ_j| I_down,j(τ) / μ₀`.
//!
//! Layer equations (`κ = 2πω`):
//! `μ dI/dτ = I − κ Σ_l W_l p₀(μ, μ_l) I_l − ω p₀(μ, μ_b) e^{−τ/μ₀}`.
//!
//! The thin-layer start is first order in `h = τ / 2^K`, and the doubling is exact in the layer
//! matrices, so the error is that of the quadrature.
//!
//! Terms: PH-08-022, PH-08-090

use std::f64::consts::PI;

/// Gauss–Legendre nodes and weights on `[0, 1]` for the positive half (`n` nodes each), obtained
/// from the full `[−1, 1]` rule with `2n` points.
pub fn gauss_half(n: usize) -> (Vec<f64>, Vec<f64>) {
    let m = 2 * n;
    let mut x = Vec::with_capacity(m);
    let mut w = Vec::with_capacity(m);
    for i in 0..m {
        // Newton iteration on P_m, starting from the Chebyshev-like guess.
        let mut z = (PI * (i as f64 + 0.75) / (m as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, z);
            for k in 2..=m {
                let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            // p1 = P_m(z), p0 = P_{m−1}(z)
            dp = m as f64 * (z * p1 - p0) / (z * z - 1.0);
            let dz = p1 / dp;
            z -= dz;
            if dz.abs() < 1e-15 {
                break;
            }
        }
        x.push(z);
        w.push(2.0 / ((1.0 - z * z) * dp * dp));
    }
    // Keep the positive nodes, sorted ascending.
    let mut pairs: Vec<(f64, f64)> = x.into_iter().zip(w).filter(|(z, _)| *z > 0.0).collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite nodes"));
    assert_eq!(pairs.len(), n);
    pairs.into_iter().unzip()
}

/// Henyey–Greenstein phase function per steradian.
fn hg(g: f64, cos_theta: f64) -> f64 {
    (1.0 - g * g) / (4.0 * PI * (1.0 + g * g - 2.0 * g * cos_theta).powf(1.5))
}

/// Azimuth-averaged phase function `p₀(μ, μ') = (1/2π) ∫ p(cos Θ) dφ` on signed cosines, by the
/// trapezoid rule over `n_phi` points (spectrally exact for the periodic integrand).
fn p0(g: f64, mu: f64, mu2: f64, n_phi: usize) -> f64 {
    let s = ((1.0 - mu * mu) * (1.0 - mu2 * mu2)).sqrt();
    let mut sum = 0.0;
    for k in 0..n_phi {
        let phi = 2.0 * PI * (k as f64 + 0.5) / n_phi as f64;
        sum += hg(g, mu * mu2 + s * phi.cos());
    }
    sum / n_phi as f64
}

type Mat = Vec<Vec<f64>>;

fn zeros(n: usize) -> Mat {
    vec![vec![0.0; n]; n]
}

fn identity(n: usize) -> Mat {
    let mut m = zeros(n);
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

fn mul(a: &Mat, b: &Mat) -> Mat {
    let n = a.len();
    let mut c = zeros(n);
    for i in 0..n {
        for k in 0..n {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

fn add(a: &Mat, b: &Mat) -> Mat {
    a.iter()
        .zip(b)
        .map(|(ra, rb)| ra.iter().zip(rb).map(|(x, y)| x + y).collect())
        .collect()
}

fn mat_vec(a: &Mat, v: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(v).map(|(x, y)| x * y).sum())
        .collect()
}

fn vec_add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Inverse by Gauss–Jordan elimination with partial pivoting.
fn inverse(a: &Mat) -> Mat {
    let n = a.len();
    let mut m: Mat = a
        .iter()
        .zip(identity(n))
        .map(|(r, e)| r.iter().chain(e.iter()).copied().collect())
        .collect();
    for col in 0..n {
        let piv = (col..n)
            .max_by(|&i, &j| {
                m[i][col]
                    .abs()
                    .partial_cmp(&m[j][col].abs())
                    .expect("finite")
            })
            .expect("non-empty");
        m.swap(col, piv);
        let d = m[col][col];
        for v in m[col].iter_mut() {
            *v /= d;
        }
        for row in 0..n {
            if row != col {
                let f = m[row][col];
                if f != 0.0 {
                    let pivot_row = m[col].clone();
                    for (x, p) in m[row].iter_mut().zip(pivot_row) {
                        *x -= f * p;
                    }
                }
            }
        }
    }
    m.into_iter().map(|r| r[n..].to_vec()).collect()
}

/// Layer operators for the four blocks and the beam vectors.
#[derive(Clone)]
struct Layer {
    /// Downward input → upward output at the top.
    rd: Mat,
    /// Upward input → downward output at the bottom.
    ru: Mat,
    /// Downward input → downward output (transmission).
    td: Mat,
    /// Upward input → upward output (transmission).
    tu: Mat,
    /// Beam at the top → upward output (per unit beam).
    rb: Vec<f64>,
    /// Beam at the top → downward output at the bottom, diffuse (per unit beam).
    tb: Vec<f64>,
    /// Direct beam transmission.
    s: f64,
}

/// Adding of two identical layers (`A` above `B`), derived from the interface fields.
fn double(l: &Layer) -> Layer {
    let n = l.rd.len();
    let x = inverse(&add(&identity(n), &scale(&mul(&l.ru, &l.rd), -1.0)));
    let y = inverse(&add(&identity(n), &scale(&mul(&l.rd, &l.ru), -1.0)));
    // D = (I − Ru Rd)^{-1} (Td a + s Ru rb) for the beam part.
    let ru_rb: Vec<f64> = mat_vec(&l.ru, &l.rb).iter().map(|v| l.s * v).collect();
    let d_vec = mat_vec(&x, &vec_add(&l.tb, &ru_rb));
    // U = Rd D + s rb (upward field at the interface).
    let rd_d = mat_vec(&l.rd, &d_vec);
    let u_vec = vec_add(&rd_d, &l.rb.iter().map(|v| l.s * v).collect::<Vec<_>>());
    let rb2 = vec_add(&l.rb, &mat_vec(&l.tu, &u_vec));
    let tb2 = vec_add(
        &mat_vec(&l.td, &d_vec),
        &l.tb.iter().map(|v| l.s * v).collect::<Vec<_>>(),
    );
    // Matrix blocks.
    let rd2 = add(&l.rd, &mul(&l.tu, &mul(&l.rd, &mul(&x, &l.td))));
    let ru2 = add(&l.ru, &mul(&l.td, &mul(&l.ru, &mul(&y, &l.tu))));
    let td2 = mul(&l.td, &mul(&x, &l.td));
    let tu2 = mul(&l.tu, &mul(&y, &l.tu));
    Layer {
        rd: rd2,
        ru: ru2,
        td: td2,
        tu: tu2,
        rb: rb2,
        tb: tb2,
        s: l.s * l.s,
    }
}

fn scale(a: &Mat, k: f64) -> Mat {
    a.iter()
        .map(|r| r.iter().map(|x| x * k).collect())
        .collect()
}

/// Reflectance and transmittance of a slab of optical thickness `tau`, single-scattering albedo
/// `omega`, Henyey–Greenstein asymmetry `g`, beam cosine `mu0`, with `n` positive Gauss nodes per
/// hemisphere and `2^k` thin layers in the doubling.
///
/// Returns `(R, T)` for normal irradiance `F₀ = 1` (so `R` and `T` are fractions of the
/// horizontal irradiance `μ₀`).
pub fn slab_rt(
    tau: f64,
    omega: f64,
    g: f64,
    mu0: f64,
    n: usize,
    n_phi: usize,
    k: u32,
) -> (f64, f64) {
    let (x, w) = gauss_half(n);
    let kappa = 2.0 * PI * omega;
    let mu_b = -mu0;
    // p₀ between the signed nodes: up_i = x_i, down_i = −x_i.
    let up: Vec<f64> = x.clone();
    let down: Vec<f64> = x.iter().map(|v| -v).collect();
    let h = tau / 2f64.powi(k as i32);

    let mut rd = zeros(n);
    let mut ru = zeros(n);
    let mut td = zeros(n);
    let mut tu = zeros(n);
    for i in 0..n {
        for j in 0..n {
            // Downward input j → upward output i.
            rd[i][j] = h * kappa * w[j] * p0(g, up[i], down[j], n_phi) / up[i];
            // Upward input j → downward output i (mirror of the same kernel).
            ru[i][j] = h * kappa * w[j] * p0(g, down[i], up[j], n_phi) / x[i];
            // Downward → downward.
            td[i][j] = h * kappa * w[j] * p0(g, down[i], down[j], n_phi) / x[i];
            // Upward → upward.
            tu[i][j] = h * kappa * w[j] * p0(g, up[i], up[j], n_phi) / up[i];
        }
        td[i][i] += 1.0 - h / x[i];
        tu[i][i] += 1.0 - h / up[i];
    }
    let rb: Vec<f64> = up
        .iter()
        .map(|&m| h * omega * p0(g, m, mu_b, n_phi) / m)
        .collect();
    let tb: Vec<f64> = down
        .iter()
        .map(|&m| h * omega * p0(g, m, mu_b, n_phi) / m.abs())
        .collect();
    let mut layer = Layer {
        rd,
        ru,
        td,
        tu,
        rb,
        tb,
        s: (-h / mu0).exp(),
    };
    for _ in 0..k {
        layer = double(&layer);
    }
    // Fluxes: upward at the top (rb) and downward at the bottom (tb). The unscattered beam that
    // reaches the bottom adds `s` to the transmittance (its flux is μ₀ e^{−τ/μ₀} on the horizontal).
    let r: f64 = (0..n)
        .map(|i| 2.0 * PI * w[i] * up[i] * layer.rb[i])
        .sum::<f64>()
        / mu0;
    let t: f64 = (0..n)
        .map(|j| 2.0 * PI * w[j] * x[j] * layer.tb[j])
        .sum::<f64>()
        / mu0
        + layer.s;
    (r, t)
}

/// Radiance factor `π I(0, μ) / (F₀ μ₀)` of the upward radiance leaving the top of the slab, at the
/// positive quadrature cosines `μ` (returned in ascending order). Same method as [`slab_rt`], with
/// the same parameters. The beam is `F₀ = 1`, so the factor of a Lambertian white surface under
/// the sun is 1.
///
/// Terms: PH-08-090
pub fn slab_radiance_factor(
    tau: f64,
    omega: f64,
    g: f64,
    mu0: f64,
    n: usize,
    n_phi: usize,
    k: u32,
) -> Vec<(f64, f64)> {
    let (x, _) = gauss_half(n);
    let kappa = 2.0 * PI * omega;
    let mu_b = -mu0;
    let up: Vec<f64> = x.clone();
    let down: Vec<f64> = x.iter().map(|v| -v).collect();
    let (_, w) = gauss_half(n);
    let h = tau / 2f64.powi(k as i32);
    let mut rd = zeros(n);
    let mut ru = zeros(n);
    let mut td = zeros(n);
    let mut tu = zeros(n);
    for i in 0..n {
        for j in 0..n {
            rd[i][j] = h * kappa * w[j] * p0(g, up[i], down[j], n_phi) / up[i];
            ru[i][j] = h * kappa * w[j] * p0(g, down[i], up[j], n_phi) / x[i];
            td[i][j] = h * kappa * w[j] * p0(g, down[i], down[j], n_phi) / x[i];
            tu[i][j] = h * kappa * w[j] * p0(g, up[i], up[j], n_phi) / up[i];
        }
        td[i][i] += 1.0 - h / x[i];
        tu[i][i] += 1.0 - h / up[i];
    }
    let rb: Vec<f64> = up
        .iter()
        .map(|&m| h * omega * p0(g, m, mu_b, n_phi) / m)
        .collect();
    let tb: Vec<f64> = down
        .iter()
        .map(|&m| h * omega * p0(g, m, mu_b, n_phi) / m.abs())
        .collect();
    let mut layer = Layer {
        rd,
        ru,
        td,
        tu,
        rb,
        tb,
        s: (-h / mu0).exp(),
    };
    for _ in 0..k {
        layer = double(&layer);
    }
    up.iter()
        .zip(layer.rb.iter())
        .map(|(&m, &i)| (m, PI * i / mu0))
        .collect()
}
