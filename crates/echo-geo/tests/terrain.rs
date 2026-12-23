//! Tests of the procedural terrain (T-0091, revised with the ETOPO1 hypsometry).
//!
//! Reference values are independent of the implementation:
//! - degree-200 Legendre values: mpmath (60 digits, `legenp`, sign convention of this crate);
//! - chi-square CDF: mpmath `gammainc`;
//! - PCHIP values and histogram bins: scipy (`PchipInterpolator`) and the NOAA histogram.
//!
//! Terms: (planet terrain, card pending)

#![allow(clippy::excessive_precision)] // reference digits are the 60-digit mpmath values, rounded to f64 by rustc
#![allow(clippy::needless_range_loop)] // the Gram matrix and the coefficient tables are indexed by two indices

use std::f64::consts::PI;

use echo_core::units::Length;
use echo_geo::Field;
use echo_geo::hypsometry::{EARTH_NODES_CSV, Hypsometry, parse_nodes};
use echo_geo::legendre::{
    degree_offset, degree_size, harmonic_norm, order_of, pbar_table, table_len, tri,
};
use echo_geo::pchip::Pchip;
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

/// Sphere quadrature: Gauss–Legendre in `cos θ` times uniform `φ`.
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

/// Regularized lower incomplete gamma `P(a, x)` (series or continued fraction),
/// with `ln Γ` from the Lanczos approximation (g = 7, 9 terms).
fn gamma_p(a: f64, x: f64) -> f64 {
    fn ln_gamma(z: f64) -> f64 {
        const C: [f64; 9] = [
            0.999_999_999_999_809_9,
            676.520_368_121_885_1,
            -1_259.139_216_722_402_8,
            771.323_428_777_653_1,
            -176.615_029_162_140_6,
            12.507_343_278_686_905,
            -0.138_571_095_265_720_12,
            9.984_369_578_019_572e-6,
            1.505_632_735_149_311_6e-7,
        ];
        let z = z - 1.0;
        let mut s = C[0];
        for (i, c) in C.iter().enumerate().skip(1) {
            s += c / (z + i as f64);
        }
        let t = z + 7.5;
        0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + s.ln()
    }
    if x <= 0.0 {
        return 0.0;
    }
    let prefactor = (-x + a * x.ln() - ln_gamma(a)).exp();
    if x < a + 1.0 {
        let mut sum = 1.0 / a;
        let mut term = sum;
        for n in 1..1000 {
            term *= x / (a + n as f64);
            sum += term;
            if term.abs() < sum.abs() * 1e-17 {
                break;
            }
        }
        sum * prefactor
    } else {
        // Lentz continued fraction for Q(a, x).
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..1000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        1.0 - prefactor * h
    }
}

/// Chi-square CDF with `k` degrees of freedom.
fn chi2_cdf(k: f64, x: f64) -> f64 {
    gamma_p(0.5 * k, 0.5 * x)
}

// ---------------------------------------------------------------------------
// Legendre functions and the basis
// ---------------------------------------------------------------------------

/// `P̄_200,m(cos 0.7)` from mpmath (60 digits, sign convention of this crate).
#[test]
fn legendre_degree_200_matches_mpmath() {
    let lmax = 200;
    let theta: f64 = 0.7;
    let mut p = vec![0.0; table_len(lmax)];
    pbar_table(theta.cos(), theta.sin(), lmax, &mut p);
    // Reference = (-1)^m × mpmath legenp(200, m, cos 0.7, type=2) × sqrt((2l+1)(l-m)!/(l+m)!).
    let reference: [(usize, f64); 7] = [
        (0, 0.3300902268387587978727156),
        (1, 1.367533980179328737119712),
        (2, -0.3139025382337596596933909),
        (50, 1.276725765329190888763726),
        (100, -1.743261474697588634875218),
        (199, 6.081203844990111275540355e-37),
        (200, 2.561063668931286231393666e-38),
    ];
    for (m, want) in reference {
        let got = p[tri(200, m)];
        let rel = ((got - want) / want).abs();
        println!("P̄_200,{m}: rel error {rel:.3e}");
        assert!(rel < 1e-12, "m = {m}: rel error {rel:e}");
    }
}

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
            worst = worst.max((lhs - rhs).abs());
        }
    }
    println!("addition theorem: worst absolute error {worst:.3e}");
    assert!(worst < 1e-13, "addition theorem error {worst:e}");
}

/// Chi-square CDF against mpmath `gammainc` (regularized).
#[test]
fn chi_square_cdf_matches_mpmath() {
    let reference = [
        (3.0, 3.0, 0.608_374_823_728_911_04),
        (1.0, 1.0, 0.682_689_492_137_085_9),
        (5.0, 2.0, 0.150_854_963_915_390_36),
        (25.0, 20.0, 0.253_174_693_983_463_05),
        (49.0, 70.0, 0.973_945_229_586_676_1),
        (7.0, 0.5, 0.000_553_518_609_575_034_5),
    ];
    for (k, x, want) in reference {
        let got = chi2_cdf(k, x);
        let rel = ((got - want) / want).abs();
        assert!(rel < 1e-9, "chi2 CDF k={k} x={x}: got {got}, want {want}");
    }
}

// ---------------------------------------------------------------------------
// Random field
// ---------------------------------------------------------------------------

/// The degree variance recovered by analysis matches `C_ℓ = ℓ^-β` within the
/// chi-square spread of `2ℓ+1` degrees of freedom. Two-sided p-values, with a
/// Bonferroni threshold over the 6 × 12 = 72 tests.
#[test]
fn degree_variance_recovered_within_chi_square() {
    let lmax = 12;
    let beta = 2.16;
    let nodes = sphere_nodes(lmax + 4, 2 * lmax + 6);
    let seeds = [1_u64, 2, 3, 4, 5, 6];
    let threshold = 0.05 / (seeds.len() * lmax) as f64;
    let mut smallest_p: f64 = 1.0;
    for seed in seeds {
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
            // (2ℓ+1) Σ c² / C_ℓ ~ χ²_{2ℓ+1} for independent N(0, C_ℓ/(2ℓ+1)) coefficients.
            let stat = dof * est / input;
            let cdf = chi2_cdf(dof, stat);
            let p = 2.0 * cdf.min(1.0 - cdf);
            smallest_p = smallest_p.min(p);
            let direct = field.degree_variance(l);
            assert!(
                (direct - est).abs() < 1e-10 * input,
                "seed {seed}, l {l}: analysis mismatch"
            );
        }
    }
    println!(
        "degree variance: smallest two-sided p = {smallest_p:.3e}, Bonferroni threshold {threshold:.3e}"
    );
    assert!(smallest_p > threshold, "smallest p = {smallest_p:e}");
}

/// Ensemble mean of `f(x)²` equals `Σ_ℓ C_ℓ / (4π)` at every point.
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
        println!("direction {i}: z = {z:.2}");
        assert!(z.abs() < 5.0, "direction {i}: z = {z}");
    }
}

// ---------------------------------------------------------------------------
// Hypsometry (ETOPO1 node table)
// ---------------------------------------------------------------------------

/// The monotone cubic matches scipy's `PchipInterpolator` on the node table.
#[test]
fn pchip_matches_scipy_on_the_node_table() {
    let nodes = parse_nodes(EARTH_NODES_CSV);
    let u: Vec<f64> = nodes.iter().map(|n| n.0).collect();
    let z: Vec<f64> = nodes.iter().map(|n| n.1).collect();
    let pc = Pchip::new(u, z);
    // (u, value, derivative) from scipy 1.18.1.
    let reference = [
        (0.001, -6903.304319145732, 909574.0625126418),
        (0.2, -4768.590267672288, 4638.791386332587),
        (0.6, -1856.6580779484414, 27269.38330887424),
        (0.7094952980546056, 0.0, 1522.4803011771364),
        (0.75, 92.4648057164675, 2440.17958045289),
        (0.9, 706.2447087958183, 9671.993145857276),
        (0.999, 5111.9101869544465, 301304.1645712001),
    ];
    for (x, value, deriv) in reference {
        let (v, d) = pc.eval(x);
        let ev = ((v - value) / value.abs().max(1.0)).abs();
        let ed = ((d - deriv) / deriv.abs()).abs();
        assert!(
            ev < 1e-9 && ed < 1e-9,
            "u = {x}: value rel {ev:e}, derivative rel {ed:e}"
        );
    }
}

/// Default parameters reproduce the table's means (the table's own integral),
/// the sea level is at zero, and the elevation is monotone in `u`.
#[test]
fn default_hypsometry_is_the_table() {
    let e = TerrainParams::earth();
    let h = Hypsometry::earth(
        e.ocean_fraction,
        e.mean_ocean_depth.value(),
        e.mean_land_elevation.value(),
    );
    // Table means from the PCHIP integral vs the histogram means (NOAA, z<=0 and z>0).
    let ocean_table = h.table_mean_ocean();
    let land_table = h.table_mean_land();
    println!(
        "table mean ocean {ocean_table:.4} m (histogram -3683.8938), table mean land {land_table:.4} m (histogram 796.5618)"
    );
    assert!(((ocean_table + 3_683.893_803_92) / 3_683.89).abs() < 1e-3);
    assert!(((land_table - 796.561_760_404_99) / 796.56).abs() < 1e-3);
    // Sea level is the zero of the elevation.
    assert!(h.elevation(e.ocean_fraction).abs() < 1e-9);
    // Monotone and both extremes inside the table range.
    let mut prev = f64::NEG_INFINITY;
    for i in 1..10_000 {
        let u = i as f64 / 10_000.0;
        let z = h.elevation(u);
        assert!(z >= prev, "not monotone at u = {u}");
        prev = z;
    }
    assert!(h.elevation(0.0) < -10_000.0 && h.elevation(1.0) > 8_000.0);
}

/// Derivative of the elevation is continuous across sea level (the PCHIP is C¹).
#[test]
fn hypsometry_derivative_is_continuous_at_sea_level() {
    let e = TerrainParams::earth();
    let h = Hypsometry::earth(
        e.ocean_fraction,
        e.mean_ocean_depth.value(),
        e.mean_land_elevation.value(),
    );
    let p = e.ocean_fraction;
    let below = h.d_elevation(p - 1e-9);
    let above = h.d_elevation(p + 1e-9);
    println!("dQ/du at sea level: below {below:.6}, above {above:.6}");
    // The two scale factors (table means vs histogram means) differ by about 5e-4 in the default,
    // so the default has a small slope jump at sea level (reported in the T-0091 revision).
    assert!(((below - above) / above).abs() < 1e-3);
}

/// Counterfactual scaling keeps the form: doubling the mean ocean depth doubles
/// the ocean side, and the sea level stays at the sea area fraction.
#[test]
fn counterfactual_scaling_keeps_the_form() {
    let e = TerrainParams::earth();
    let base = Hypsometry::earth(
        e.ocean_fraction,
        e.mean_ocean_depth.value(),
        e.mean_land_elevation.value(),
    );
    let deep = Hypsometry::earth(
        e.ocean_fraction,
        2.0 * e.mean_ocean_depth.value(),
        e.mean_land_elevation.value(),
    );
    for u in [0.05, 0.3, 0.6] {
        let ratio = deep.elevation(u) / base.elevation(u);
        assert!((ratio - 2.0).abs() < 1e-3, "u = {u}: ratio {ratio}");
    }
    let shifted = Hypsometry::earth(
        0.6,
        e.mean_ocean_depth.value(),
        e.mean_land_elevation.value(),
    );
    assert!(
        shifted.elevation(0.6).abs() < 1e-9,
        "sea level must follow the sea area fraction"
    );
}

/// Generated surface: sea fraction and means match the inputs, measured on a
/// quadrature grid different from the one that built the CDF.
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
            "seed {seed}: ocean fraction {frac:.5} (rel {:.2e}), mean depth {depth:.2} m (rel {:.2e}), mean land {land:.2} m (rel {:.2e})",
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

/// 500 m histogram of the generated surface against the NOAA histogram
/// (percent of the area in each bin, lower edge in m). Two peaks: the continental
/// peak at 0–500 m and the deep-ocean plain at -5000 to -4000 m, with a trough at -1000 to -500 m.
#[test]
fn histogram_matches_noaa_and_has_two_peaks() {
    // Reference: NOAA NGDC ETOPO1 histogram (Eakins & Sharman 2012, Table 1), 500 m bins, percent.
    let reference: [(i32, f64); 38] = [
        (-11000, 0.0001),
        (-10500, 0.0003),
        (-10000, 0.0014),
        (-9500, 0.0046),
        (-9000, 0.0079),
        (-8500, 0.0133),
        (-8000, 0.0208),
        (-7500, 0.0413),
        (-7000, 0.0715),
        (-6500, 0.5904),
        (-6000, 4.3373),
        (-5500, 9.7995),
        (-5000, 11.1197),
        (-4500, 11.4323),
        (-4000, 9.3670),
        (-3500, 6.5004),
        (-3000, 3.7934),
        (-2500, 2.3493),
        (-2000, 1.7316),
        (-1500, 1.4196),
        (-1000, 1.4205),
        (-500, 6.8829),
        (0, 16.2366),
        (500, 5.3472),
        (1000, 2.9678),
        (1500, 1.3851),
        (2000, 0.9341),
        (2500, 0.7580),
        (3000, 0.5819),
        (3500, 0.3692),
        (4000, 0.1678),
        (4500, 0.2054),
        (5000, 0.1179),
        (5500, 0.0218),
        (6000, 0.0019),
        (6500, 0.0001),
        (7000, 0.0000),
        (7500, 0.0000),
    ];
    let params = TerrainParams::earth();
    let terrain = TerrainModel::new(11, 32, &params);
    let nodes = sphere_nodes(300, 600);
    let mut bins = std::collections::BTreeMap::<i32, f64>::new();
    let mut total = 0.0;
    for (dir, w) in &nodes {
        let h = terrain.elevation(*dir).value();
        let lower = (h / 500.0).floor() as i32 * 500;
        *bins.entry(lower).or_insert(0.0) += w;
        total += w;
    }
    let mut worst: f64 = 0.0;
    for (lower, percent) in reference {
        let got = 100.0 * bins.get(&lower).copied().unwrap_or(0.0) / total;
        worst = worst.max((got - percent).abs());
    }
    println!("histogram: max |bin - NOAA| = {worst:.4} percentage points");
    assert!(worst < 0.1, "max bin difference {worst} percentage points");
    let at = |lower: i32| 100.0 * bins.get(&lower).copied().unwrap_or(0.0) / total;
    let deep_plain = at(-4500);
    let continental = at(0);
    let trough = at(-1000);
    println!("deep plain {deep_plain:.2} %, continental {continental:.2} %, trough {trough:.2} %");
    assert!(
        deep_plain > at(-5000) && deep_plain > at(-4000),
        "deep-ocean plain is not a local maximum"
    );
    assert!(
        continental > at(500) && continental > at(-500),
        "continental peak is not a local maximum"
    );
    assert!(
        trough < deep_plain && trough < continental,
        "no trough between the two peaks"
    );
}

// ---------------------------------------------------------------------------
// Spectrum after the rank mapping
// ---------------------------------------------------------------------------

/// Least-squares slope of `log10 C_ℓ` on `log10 ℓ` over `ℓ ∈ [lo, hi]`, returned as `-slope`.
fn fitted_beta(degree_variance: &dyn Fn(usize) -> f64, lo: usize, hi: usize) -> f64 {
    let xs: Vec<f64> = (lo..=hi).map(|l| (l as f64).log10()).collect();
    let ys: Vec<f64> = (lo..=hi).map(|l| degree_variance(l).log10()).collect();
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let sxy: f64 = xs
        .iter()
        .zip(ys.iter())
        .map(|(x, y)| (x - mx) * (y - my))
        .sum();
    let sxx: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    -sxy / sxx
}

/// The spectrum exponent of the field is recovered; the exponent of the generated
/// surface after the rank mapping is measured and reported (degrees 5 to 60).
#[test]
fn spectrum_exponent_before_and_after_mapping() {
    let lmax = 60;
    let beta = 2.16;
    let params = TerrainParams::earth();
    let seeds = [1_u64, 2, 3];
    let terrains: Vec<TerrainModel> = seeds
        .iter()
        .map(|&s| TerrainModel::new(s, lmax, &params))
        .collect();
    let nodes = sphere_nodes(160, 320);
    let n_basis = (lmax + 1) * (lmax + 1) - 1;
    let mut coef_f = vec![vec![0.0; n_basis]; seeds.len()];
    let mut coef_h = vec![vec![0.0; n_basis]; seeds.len()];
    for (dir, w) in &nodes {
        let b = basis_at(*dir, lmax);
        for (i, terrain) in terrains.iter().enumerate() {
            let f = terrain.field().sample(*dir).value;
            let h = terrain.elevation(*dir).value();
            for k in 0..n_basis {
                coef_f[i][k] += w * f * b[k];
                coef_h[i][k] += w * h * b[k];
            }
        }
    }
    let mut sum_f = 0.0;
    let mut sum_h = 0.0;
    for (i, seed) in seeds.iter().enumerate() {
        let cf = &coef_f[i];
        let ch = &coef_h[i];
        let var_f = |l: usize| -> f64 {
            cf[degree_offset(l)..degree_offset(l) + degree_size(l)]
                .iter()
                .map(|c| c * c)
                .sum()
        };
        let var_h = |l: usize| -> f64 {
            ch[degree_offset(l)..degree_offset(l) + degree_size(l)]
                .iter()
                .map(|c| c * c)
                .sum()
        };
        let bf = fitted_beta(&var_f, 5, lmax);
        let bh = fitted_beta(&var_h, 5, lmax);
        println!(
            "seed {seed}: fitted beta field {bf:.3} (input {beta}), generated surface {bh:.3}"
        );
        assert!(bh.is_finite());
        sum_f += bf;
        sum_h += bh;
    }
    let mean_f = sum_f / seeds.len() as f64;
    let mean_h = sum_h / seeds.len() as f64;
    println!("mean over seeds: field {mean_f:.3} (input {beta}), generated surface {mean_h:.3}");
    assert!(
        (mean_f - beta).abs() < 0.1,
        "field exponent {mean_f} vs input {beta}"
    );
}

// ---------------------------------------------------------------------------
// Gradient and determinism
// ---------------------------------------------------------------------------

/// Analytic tangent gradient against central differences, including points near
/// both poles. The second component is `(1/sin θ) ∂h/∂φ`. The elevation is C¹, so
/// a step of 1e-9 rad is used. The residual of the central difference comes from the
/// second-derivative jumps at the PCHIP knots of the CDF (the interpolant is C¹ only), and is
/// tested at 1e-5.
#[test]
fn gradient_matches_numerical_derivative() {
    let params = TerrainParams::earth();
    let terrain = TerrainModel::new(7, 32, &params);
    let delta = 1e-9;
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
        println!("theta {theta:.4}, phi {phi:.2}: rel err {e_theta:.2e} {e_phi:.2e}");
        worst = worst.max(e_theta).max(e_phi);
    }
    assert!(worst < 1e-5, "worst relative gradient error {worst:e}");
}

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

/// `TerrainParams::earth()` must equal the defaults of `params/env/terrain.toml`.
#[test]
fn earth_params_match_registry() {
    let reg = earth_registry();
    let e = TerrainParams::earth();
    let lengths = [
        ("env.terrain.mean_ocean_depth", e.mean_ocean_depth.value()),
        (
            "env.terrain.mean_land_elevation",
            e.mean_land_elevation.value(),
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
