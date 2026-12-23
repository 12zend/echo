#![allow(clippy::excessive_precision)] // reference digits are the 60-digit mpmath values, rounded to f64 by rustc
#![allow(clippy::needless_range_loop)] // the Gram matrix is indexed by two basis indices

//! Tests of the minimal procedural terrain (T-0091).
//!
//! Reference values are independent of the implementation: the degree-200
//! Legendre values come from mpmath (60 digits, `legenp` with the Condon–Shortley
//! sign removed to match this crate's convention), and the orthonormality and
//! addition theorem are checked by quadrature and by a separate Bonnet recurrence.
//!
//! Terms: (planet terrain, card pending)

use std::f64::consts::PI;

use echo_core::units::Length;
use echo_geo::Field;
use echo_geo::legendre::{
    degree_offset, degree_size, harmonic_norm, order_of, pbar_table, table_len, tri,
};
use echo_geo::quadrature::gauss_legendre;
use echo_geo::terrain::{CdfGrid, TerrainModel, TerrainParams};

/// Real orthonormal basis functions of degrees `1..=lmax` at `dir`, in the
/// same packed order as `Field::coefficients`.
fn basis_at(dir: [f64; 3], lmax: usize) -> Vec<f64> {
    let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let (x, y, z) = (dir[0] / norm, dir[1] / norm, dir[2] / norm);
    let s = (x * x + y * y).sqrt();
    let phi = y.atan2(x);
    let mut p = vec![0.0; table_len(lmax)];
    pbar_table(z, s, lmax, &mut p);
    let mut out = vec![0.0; (lmax + 1) * (lmax + 1) - 1];
    for l in 1..=lmax {
        for k in 0..degree_size(l) {
            let (m, is_cos) = order_of(k);
            let ang = if is_cos {
                (m as f64 * phi).cos()
            } else {
                (m as f64 * phi).sin()
            };
            out[degree_offset(l) + k] = harmonic_norm(m) * p[tri(l, m)] * ang;
        }
    }
    out
}

fn unit(theta: f64, phi: f64) -> [f64; 3] {
    [
        theta.sin() * phi.cos(),
        theta.sin() * phi.sin(),
        theta.cos(),
    ]
}

/// Sphere quadrature: Gauss–Legendre in `cos θ` times uniform `φ`. Exact for
/// band-limited trigonometric-polynomial integrands of degree below `n_phi`.
fn sphere_nodes(n_theta: usize, n_phi: usize) -> Vec<([f64; 3], f64)> {
    let (xs, ws) = gauss_legendre(n_theta);
    let dphi = 2.0 * PI / n_phi as f64;
    let mut out = Vec::with_capacity(n_theta * n_phi);
    for (&x, &w) in xs.iter().zip(ws.iter()) {
        let s = (1.0 - x * x).sqrt();
        for j in 0..n_phi {
            let phi = (j as f64 + 0.5) * dphi;
            out.push(([s * phi.cos(), s * phi.sin(), x], w * dphi));
        }
    }
    out
}

fn earth_registry() -> echo_params::Registry {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params");
    echo_params::Registry::load_dir(root).expect("params/ must load")
}

// ---------------------------------------------------------------------------
// Legendre functions
// ---------------------------------------------------------------------------

/// `P̄_200,m(cos 0.7)` from mpmath (60 digits, sign convention of this crate).
#[test]
fn legendre_degree_200_matches_mpmath() {
    let lmax = 200;
    let theta: f64 = 0.7;
    let mut p = vec![0.0; table_len(lmax)];
    pbar_table(theta.cos(), theta.sin(), lmax, &mut p);
    // (m, reference). Reference = (-1)^m × mpmath legenp(200, m, cos 0.7, type=2) × sqrt((2l+1)(l-m)!/(l+m)!).
    let reference: [(usize, f64); 7] = [
        (0, 0.33009022683875880),
        (1, 1.3675339801793287),
        (2, -0.31390253823375966),
        (50, 1.2767257653291909),
        (100, -1.7432614746975886),
        (199, 6.0812038449901115e-37),
        (200, 2.5610636689312316e-38),
    ];
    for (m, want) in reference {
        let got = p[tri(200, m)];
        let rel = ((got - want) / want).abs();
        println!("P̄_200,{m}: got {got:.17e}, mpmath {want:.17e}, rel {rel:.3e}");
        assert!(rel < 1e-12, "m = {m}: rel error {rel:e}");
    }
}

/// Orthonormality of the real basis by quadrature (integrals over the sphere).
#[test]
fn real_basis_is_orthonormal() {
    let lmax = 12;
    let nodes = sphere_nodes(lmax + 4, 2 * lmax + 6);
    let n_basis = (lmax + 1) * (lmax + 1) - 1;
    let mut gram = vec![vec![0.0; n_basis]; n_basis];
    for (dir, w) in &nodes {
        let b = basis_at(*dir, lmax);
        for i in 0..n_basis {
            for j in 0..=i {
                gram[i][j] += w * b[i] * b[j];
            }
        }
    }
    let mut worst: f64 = 0.0;
    for i in 0..n_basis {
        for j in 0..=i {
            let want = if i == j { 1.0 } else { 0.0 };
            worst = worst.max((gram[i][j] - want).abs());
        }
    }
    println!("orthonormality: max |G - I| = {worst:.3e} over {n_basis} functions");
    assert!(worst < 1e-12, "max |G - I| = {worst:e}");
}

/// Addition theorem: `Σ_k Y_ℓk(x) Y_ℓk(y) = (2ℓ+1)/(4π) P_ℓ(x·y)`, with `P_ℓ` by Bonnet's recurrence.
#[test]
fn addition_theorem_holds() {
    let lmax = 30;
    let dirs = [
        (unit(0.4, 0.3), unit(1.9, 2.2)),
        (unit(1e-3, 0.0), unit(PI / 2.0, 1.0)),
        (unit(PI / 2.0, 0.1), unit(PI - 1e-3, 4.0)),
        (unit(0.9, 5.0), unit(0.9, 5.0)),
    ];
    let mut worst: f64 = 0.0;
    for (x, y) in dirs {
        let bx = basis_at(x, lmax);
        let by = basis_at(y, lmax);
        let cosg = x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
        // Bonnet recurrence for P_l(cos γ), independent of the crate.
        let mut pl = vec![1.0, cosg];
        for l in 1..lmax {
            let lf = l as f64;
            let next = ((2.0 * lf + 1.0) * cosg * pl[l] - lf * pl[l - 1]) / (lf + 1.0);
            pl.push(next);
        }
        for l in 1..=lmax {
            let off = degree_offset(l);
            let lhs: f64 = (0..degree_size(l)).map(|k| bx[off + k] * by[off + k]).sum();
            let rhs = (2 * l + 1) as f64 / (4.0 * PI) * pl[l];
            let rel = ((lhs - rhs) / rhs.abs().max(1e-300)).abs();
            worst = worst.max(rel.min((lhs - rhs).abs()));
        }
    }
    println!("addition theorem: worst error {worst:.3e}");
    assert!(worst < 1e-12, "addition theorem error {worst:e}");
}

// ---------------------------------------------------------------------------
// Random field
// ---------------------------------------------------------------------------

/// The degree variance recovered by analysis (projection) of the field matches
/// the input `C_ℓ = ℓ^-β` within the chi-square spread of `2ℓ+1` degrees of freedom.
#[test]
fn degree_variance_recovered_within_chi_square() {
    let lmax = 12;
    let beta = 2.16;
    let nodes = sphere_nodes(lmax + 4, 2 * lmax + 6);
    let mut worst_z: f64 = 0.0;
    for seed in [1_u64, 2, 3, 4, 5, 6] {
        let field = Field::power_law(seed, lmax, beta);
        let mut analysed = vec![0.0; (lmax + 1) * (lmax + 1) - 1];
        for (dir, w) in &nodes {
            let f = field.sample(*dir).value;
            let b = basis_at(*dir, lmax);
            for (a, bk) in analysed.iter_mut().zip(b.iter()) {
                *a += w * f * bk;
            }
        }
        for l in 1..=lmax {
            let off = degree_offset(l);
            let est: f64 = analysed[off..off + degree_size(l)]
                .iter()
                .map(|c| c * c)
                .sum();
            let input = (l as f64).powf(-beta);
            let dof = degree_size(l) as f64;
            let z = (est / input - 1.0) / (2.0 / dof).sqrt();
            worst_z = worst_z.max(z.abs());
            // The analysis must return the generated coefficients themselves.
            let direct: f64 = field.degree_variance(l);
            assert!(
                (direct - est).abs() < 1e-10 * input,
                "seed {seed}, l {l}: analysis mismatch"
            );
        }
    }
    println!("degree variance: max |z| over 6 seeds x 12 degrees = {worst_z:.3}");
    assert!(worst_z < 5.0, "max |z| = {worst_z}");
}

/// Ensemble mean of `f(x)²` at a point equals `Σ_ℓ C_ℓ / (4π)` everywhere
/// (isotropy), checked at the pole, the equator and a generic direction.
#[test]
fn ensemble_variance_is_isotropic() {
    let lmax = 12;
    let beta = 2.16;
    let expected: f64 = (1..=lmax).map(|l| (l as f64).powf(-beta)).sum::<f64>() / (4.0 * PI);
    let dirs = [unit(0.0, 0.0), unit(PI / 2.0, 0.0), unit(0.8, 2.0)];
    let n_seeds = 4000_u64;
    let mut sums = [0.0_f64; 3];
    for seed in 0..n_seeds {
        let field = Field::power_law(1000 + seed, lmax, beta);
        for (i, d) in dirs.iter().enumerate() {
            let f = field.sample(*d).value;
            sums[i] += f * f;
        }
    }
    for (i, s) in sums.iter().enumerate() {
        let mean = s / n_seeds as f64;
        // f(x) is exactly Gaussian with variance `expected`, so Var(f²) = 2 expected².
        let sd = expected * (2.0 / n_seeds as f64).sqrt();
        let z = (mean - expected) / sd;
        println!("direction {i}: mean f^2 = {mean:.6e}, expected {expected:.6e}, z = {z:.2}");
        assert!(z.abs() < 5.0, "direction {i}: z = {z}");
    }
}

// ---------------------------------------------------------------------------
// Terrain: hypsometry, determinism, gradient
// ---------------------------------------------------------------------------

/// Sea fraction, mean ocean depth and mean land elevation of the generated
/// surface match the input statistics, measured on a different quadrature grid
/// from the one that built the CDF.
#[test]
fn hypsometric_statistics_match_inputs() {
    let params = TerrainParams::earth();
    let lmax = 32;
    let p_in = params.ocean_fraction;
    let depth_in = params.mean_ocean_depth.value();
    let land_in = params.mean_land_elevation.value();
    for seed in [11_u64, 12, 13] {
        let terrain = TerrainModel::with_grid(
            seed,
            lmax,
            &params,
            CdfGrid {
                n_theta: 200,
                n_phi: 400,
            },
        );
        let nodes = sphere_nodes(300, 600);
        let (mut w_ocean, mut w_land, mut depth_sum, mut land_sum, mut total) =
            (0.0, 0.0, 0.0, 0.0, 0.0);
        for (dir, w) in &nodes {
            let h = terrain.elevation(*dir).value();
            total += w;
            if h < 0.0 {
                w_ocean += w;
                depth_sum += w * (-h);
            } else {
                w_land += w;
                land_sum += w * h;
            }
        }
        let frac = w_ocean / total;
        let depth = depth_sum / w_ocean;
        let land = land_sum / w_land;
        println!(
            "seed {seed}: ocean fraction {frac:.5} (in {p_in}, rel {:.2e}), mean depth {depth:.2} m (in {depth_in}, rel {:.2e}), mean land {land:.2} m (in {land_in}, rel {:.2e})",
            (frac - p_in).abs() / p_in,
            (depth - depth_in).abs() / depth_in,
            (land - land_in).abs() / land_in,
        );
        assert!((frac - p_in).abs() < 5e-3, "ocean fraction {frac}");
        assert!(
            ((depth - depth_in) / depth_in).abs() < 1e-2,
            "mean depth {depth}"
        );
        assert!(
            ((land - land_in) / land_in).abs() < 1e-2,
            "mean land {land}"
        );
    }
}

/// Same seed gives bit-identical terrain; evaluation order does not matter;
/// a different seed gives a different terrain.
#[test]
fn terrain_is_deterministic_and_order_independent() {
    let params = TerrainParams::earth();
    let a = TerrainModel::new(42, 24, &params);
    let b = TerrainModel::new(42, 24, &params);
    assert_eq!(a, b, "same seed must give identical state");
    let c = TerrainModel::new(43, 24, &params);
    let dirs: Vec<[f64; 3]> = (0..200)
        .map(|i| unit(0.02 + 0.03 * i as f64, 0.1 * i as f64))
        .collect();
    let forward: Vec<u64> = dirs
        .iter()
        .map(|d| a.elevation(*d).value().to_bits())
        .collect();
    let reverse: Vec<u64> = dirs
        .iter()
        .rev()
        .map(|d| b.elevation(*d).value().to_bits())
        .collect();
    let reverse: Vec<u64> = reverse.into_iter().rev().collect();
    assert_eq!(forward, reverse, "evaluation order must not change bits");
    let differs = dirs
        .iter()
        .any(|d| a.elevation(*d).value().to_bits() != c.elevation(*d).value().to_bits());
    assert!(differs, "a different seed must give a different terrain");
}

/// Analytic tangent gradient against central differences, including points near
/// both poles. The second component is `(1/sin θ) ∂h/∂φ`.
#[test]
fn gradient_matches_numerical_derivative() {
    let params = TerrainParams::earth();
    let terrain = TerrainModel::new(7, 32, &params);
    // Central differences with an arc-length step `delta` in both directions:
    // the φ step is `delta / sin θ`, so the round-off of the reference stays
    // about ε h / delta near the poles as well. The elevation is piecewise
    // smooth (the CDF table has knots, see terrain.rs), so `delta` must be far
    // smaller than the knot spacing; 1e-8 rad is safe here.
    let delta = 1e-8;
    let cases = [
        (0.3, 0.2),
        (1.0, 4.0),
        (2.0, 1.1),
        (1e-2, 0.5),
        (1e-3, 2.0),
        (PI - 1e-3, 3.0),
        (PI - 1e-2, 5.5),
    ];
    let mut worst: f64 = 0.0;
    for (theta, phi) in cases {
        let g = terrain.gradient(unit(theta, phi));
        let num_theta = (terrain.elevation(unit(theta + delta, phi)).value()
            - terrain.elevation(unit(theta - delta, phi)).value())
            / (2.0 * delta);
        let step_phi = delta / theta.sin();
        let num_phi = (terrain.elevation(unit(theta, phi + step_phi)).value()
            - terrain.elevation(unit(theta, phi - step_phi)).value())
            / (2.0 * delta);
        let scale = num_theta.abs().max(num_phi.abs()).max(1.0);
        let e_theta = (g[0].value() - num_theta).abs() / scale;
        let e_phi = (g[1].value() - num_phi).abs() / scale;
        println!(
            "theta {theta:.4}, phi {phi:.2}: dh/dtheta {:.4e} (num {num_theta:.4e}), dh/dphi/sin {:.4e} (num {num_phi:.4e}), rel err {e_theta:.2e} {e_phi:.2e}",
            g[0].value(),
            g[1].value()
        );
        worst = worst.max(e_theta).max(e_phi);
    }
    assert!(worst < 1e-6, "worst relative gradient error {worst:e}");
}

/// The pole is a valid input: the elevation and the gradient are finite there.
#[test]
fn pole_values_are_finite() {
    let terrain = TerrainModel::new(9, 32, &TerrainParams::earth());
    for dir in [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]] {
        let h = terrain.elevation(dir).value();
        let g = terrain.gradient(dir);
        assert!(h.is_finite());
        assert!(g[0].value().is_finite() && g[1].value().is_finite());
    }
}

/// `TerrainParams::earth()` must equal the defaults recorded in `params/env/terrain.toml`.
#[test]
fn earth_params_match_registry() {
    let reg = earth_registry();
    let e = TerrainParams::earth();
    let lengths = [
        ("env.terrain.mean_ocean_depth", e.mean_ocean_depth.value()),
        ("env.terrain.max_ocean_depth", e.max_ocean_depth.value()),
        (
            "env.terrain.mean_land_elevation",
            e.mean_land_elevation.value(),
        ),
        (
            "env.terrain.max_land_elevation",
            e.max_land_elevation.value(),
        ),
    ];
    for (id, value) in lengths {
        let reg_value = reg.get::<Length>(id).expect("parameter must exist").value();
        assert_eq!(reg_value.to_bits(), value.to_bits(), "{id}");
    }
    let dimensionless = [
        ("env.terrain.ocean_area_fraction", e.ocean_fraction),
        (
            "env.terrain.degree_variance_exponent",
            e.degree_variance_exponent,
        ),
    ];
    for (id, value) in dimensionless {
        let reg_value = reg.get_f64(id).expect("parameter must exist");
        assert_eq!(reg_value.to_bits(), value.to_bits(), "{id}");
    }
}
