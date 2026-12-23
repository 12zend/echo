//! Heterogeneous participating medium: delta tracking, ratio tracking, block majorants, and the
//! tabulated phase function (T-0203).
//!
//! Reference values do not come from the tracking code:
//! - transmittance along a ray: closed-form optical depths (exponential, linear) or a Simpson
//!   quadrature (Gaussian), compared with the Monte Carlo mean within 5 standard errors;
//! - homogeneous limit: the existing `HomogeneousMedium` Beer–Lambert law and the escape
//!   probability `exp(−σ_t L)` of the absorbing-only medium;
//! - white furnace: albedo 1 with no absorption returns unit radiance on every path;
//! - a thick slab: a one-dimensional discrete-ordinates (S_N) solution with its own source
//!   iteration, written in this file, for the diffuse reflectance and transmittance;
//! - the Henyey–Greenstein cumulative distribution, from its closed form;
//! - the trilinear lattice, from a linear field that trilinear interpolation reproduces exactly.
//!
//! Seeds are fixed, so the tests are deterministic. Terms: PH-08-026, PH-08-027, PH-08-090

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{InverseLength, Length};
use echo_light::volume::heterogeneous::{
    Aabb, DeltaEvent, Density, HeterogeneousMedium, Lattice, PhaseSampler, TabulatedPhase,
    scatter_direction,
};
use echo_light::volume::{HenyeyGreenstein, HomogeneousMedium};

const SEED: u64 = 0x5EED_0203;
const SIGMA_TOL_SE: f64 = 5.0;

/// Uniform stream for one sample: each call uses a new dimension of the counter-based RNG.
fn uniforms(rng: &Rng, sample: u32) -> impl FnMut() -> f64 + '_ {
    let mut dim = 0u32;
    move || {
        dim += 1;
        rng.uniform_f64(sample, 0, dim)
    }
}

fn mean_and_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn assert_within_se(name: &str, mean: f64, se: f64, reference: f64) {
    let dev = (mean - reference).abs();
    assert!(
        dev <= SIGMA_TOL_SE * se,
        "{name}: mean {mean} vs reference {reference}, |dev| {dev} > 5 se ({se})"
    );
}

/// Four-wavelength reference medium (the same coefficients as the homogeneous tests).
fn reference_medium() -> HomogeneousMedium<4> {
    HomogeneousMedium::new(
        [0.3, 0.1, 0.8, 0.0].map(InverseLength::new),
        [0.7, 0.9, 0.2, 1.5].map(InverseLength::new),
    )
    .expect("valid medium")
}

/// Slab domain `[0, 4] × [0, 1] × [0, 1]` m, traversed along x from the face at x = 0.
fn slab_domain() -> Aabb {
    Aabb::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(4.0, 1.0, 1.0)).expect("domain")
}

/// Ratio-tracking transmittance along x through the domain, per wavelength: (mean, se) lists.
fn ratio_means(medium: &HeterogeneousMedium<4>, n: u32, seed: u64) -> ([f64; 4], [f64; 4]) {
    let rng = Rng::new(seed, 0);
    let origin = Vec3::new(0.0, 0.5, 0.5);
    let dir = Vec3::new(1.0, 0.0, 0.0);
    let mut samples: Vec<Vec<f64>> = (0..4).map(|_| Vec::with_capacity(n as usize)).collect();
    for i in 0..n {
        let mut u = uniforms(&rng, i);
        let t = medium.transmittance_ratio(origin, dir, Length::new(4.0), &mut u);
        for (s, v) in samples.iter_mut().zip(t.values()) {
            s.push(*v);
        }
    }
    let mut means = [0.0; 4];
    let mut ses = [0.0; 4];
    for w in 0..4 {
        (means[w], ses[w]) = mean_and_se(&samples[w]);
    }
    (means, ses)
}

fn sigma_t_ref() -> [f64; 4] {
    reference_medium().sigma_t().map(|s| s.value())
}

#[test]
fn exponential_density_transmittance_is_unbiased() {
    // ρ(x) = exp(−x/H), H = 1.5 m, from x = 0 to L = 4 m:
    // τ = σ_t H (1 − exp(−L/H)).
    let h = 1.5f64;
    let l = 4.0f64;
    let medium = HeterogeneousMedium::new(
        &reference_medium(),
        Density::Exponential {
            rho0: 1.0,
            axis: 0,
            x0: 0.0,
            scale_height: Length::new(h),
        },
        slab_domain(),
        Length::new(0.5),
    )
    .expect("medium");
    let (means, ses) = ratio_means(&medium, 100_000, SEED);
    for (w, &s) in sigma_t_ref().iter().enumerate() {
        let tau = s * h * (1.0 - (-l / h).exp());
        assert_within_se(&format!("exp λ{w}"), means[w], ses[w], (-tau).exp());
    }
}

#[test]
fn linear_density_transmittance_is_unbiased() {
    // ρ(x) = 0.5 + 0.25 x: τ = σ_t (0.5 L + 0.125 L²) = 4 σ_t for L = 4 m.
    let medium = HeterogeneousMedium::new(
        &reference_medium(),
        Density::Linear {
            rho0: 0.5,
            gradient: Vec3::new(0.25, 0.0, 0.0),
        },
        slab_domain(),
        Length::new(0.5),
    )
    .expect("medium");
    let (means, ses) = ratio_means(&medium, 100_000, SEED + 1);
    for (w, &s) in sigma_t_ref().iter().enumerate() {
        let tau = s * (0.5 * 4.0 + 0.125 * 16.0);
        assert_within_se(&format!("linear λ{w}"), means[w], ses[w], (-tau).exp());
    }
}

#[test]
fn gaussian_density_transmittance_is_unbiased() {
    // ρ(x) = exp(−(x − 2)² / (2 · 0.7²)) along the axis through the centre; τ by Simpson's rule
    // on 20 000 panels, independently of the tracking code.
    let s = 0.7f64;
    let panels = 20_000;
    let dx = 4.0 / panels as f64;
    let f = |x: f64| (-(x - 2.0) * (x - 2.0) / (2.0 * s * s)).exp();
    let mut integral = f(0.0) + f(4.0);
    for k in 1..panels {
        let w = if k % 2 == 1 { 4.0 } else { 2.0 };
        integral += w * f(k as f64 * dx);
    }
    integral *= dx / 3.0;
    let medium = HeterogeneousMedium::new(
        &reference_medium(),
        Density::Gaussian {
            rho0: 1.0,
            center: Vec3::new(2.0, 0.5, 0.5),
            sigma: Length::new(s),
        },
        slab_domain(),
        Length::new(0.25),
    )
    .expect("medium");
    let (means, ses) = ratio_means(&medium, 100_000, SEED + 2);
    for (w, &sig) in sigma_t_ref().iter().enumerate() {
        assert_within_se(
            &format!("gauss λ{w}"),
            means[w],
            ses[w],
            (-sig * integral).exp(),
        );
    }
}

#[test]
fn constant_density_matches_homogeneous_beer_lambert() {
    // The homogeneous limit must agree with the existing homogeneous medium.
    let reference = reference_medium();
    let medium = HeterogeneousMedium::new(
        &reference,
        Density::Linear {
            rho0: 1.0,
            gradient: Vec3::new(0.0, 0.0, 0.0),
        },
        slab_domain(),
        Length::new(0.5),
    )
    .expect("medium");
    let (means, ses) = ratio_means(&medium, 100_000, SEED + 3);
    let exact = reference.transmittance(Length::new(4.0));
    for w in 0..4 {
        assert_within_se(&format!("homog λ{w}"), means[w], ses[w], exact.values()[w]);
    }
}

#[test]
fn delta_tracking_escape_matches_beer_lambert_for_absorbing_medium() {
    // Absorbing only: the walk escapes unscattered with probability exp(−σ_a L).
    let absorbing = HomogeneousMedium::new(
        [0.9, 0.0, 0.0, 0.0].map(InverseLength::new),
        [0.0; 4].map(InverseLength::new),
    )
    .expect("medium");
    let medium = HeterogeneousMedium::new(
        &absorbing,
        Density::Linear {
            rho0: 1.0,
            gradient: Vec3::new(0.0, 0.0, 0.0),
        },
        slab_domain(),
        Length::new(0.5),
    )
    .expect("medium");
    let n = 100_000u32;
    let rng = Rng::new(SEED + 4, 0);
    let mut escaped = Vec::with_capacity(n as usize);
    for i in 0..n {
        let mut u = uniforms(&rng, i);
        let e = medium.delta_track(
            Vec3::new(0.0, 0.5, 0.5),
            Vec3::new(1.0, 0.0, 0.0),
            Length::new(10.0),
            0,
            &mut u,
        );
        let hit = matches!(e, DeltaEvent::Escaped { .. });
        escaped.push(if hit { 1.0 } else { 0.0 });
    }
    let (mean, se) = mean_and_se(&escaped);
    assert_within_se("escape", mean, se, (-0.9f64 * 4.0).exp());
}

#[test]
fn majorant_scaled_below_bound_fails_delta_tracking() {
    // Verification of the test itself: with the majorant halved, the walk must give a result
    // that is visibly wrong (the same absorbing-only setup as above).
    let absorbing = HomogeneousMedium::new(
        [0.9, 0.0, 0.0, 0.0].map(InverseLength::new),
        [0.0; 4].map(InverseLength::new),
    )
    .expect("medium");
    let medium = HeterogeneousMedium::new(
        &absorbing,
        Density::Linear {
            rho0: 1.0,
            gradient: Vec3::new(0.0, 0.0, 0.0),
        },
        slab_domain(),
        Length::new(0.5),
    )
    .expect("medium");
    let n = 100_000u32;
    let rng = Rng::new(SEED + 5, 0);
    let mut escaped = Vec::with_capacity(n as usize);
    for i in 0..n {
        let mut u = uniforms(&rng, i);
        let e = medium.delta_track_scaled(
            Vec3::new(0.0, 0.5, 0.5),
            Vec3::new(1.0, 0.0, 0.0),
            Length::new(10.0),
            0,
            0.5,
            &mut u,
        );
        escaped.push(if matches!(e, DeltaEvent::Escaped { .. }) {
            1.0
        } else {
            0.0
        });
    }
    let (mean, se) = mean_and_se(&escaped);
    let reference = (-0.9f64 * 4.0).exp();
    assert!(
        (mean - reference).abs() > SIGMA_TOL_SE * se,
        "a halved majorant must be detected: mean {mean}, reference {reference}, se {se}"
    );
}

#[test]
fn block_majorant_bounds_the_density() {
    // Every sampled density value must lie below the majorant of its block.
    let block = 0.25f64;
    let medium = HeterogeneousMedium::new(
        &reference_medium(),
        Density::Gaussian {
            rho0: 2.0,
            center: Vec3::new(1.1, 0.3, 0.6),
            sigma: Length::new(0.4),
        },
        Aabb::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 1.0, 1.0)).expect("domain"),
        Length::new(block),
    )
    .expect("medium");
    let rng = Rng::new(SEED + 6, 0);
    for i in 0..20_000u32 {
        let mut u = uniforms(&rng, i);
        let p = Vec3::new(2.0 * u(), u(), u());
        let idx = [
            ((p.x / block).floor() as usize).min(7),
            ((p.y / block).floor() as usize).min(3),
            ((p.z / block).floor() as usize).min(3),
        ];
        let rho = medium.density_at(p);
        let bound = medium.block_majorant(idx);
        assert!(
            rho <= bound + 1e-12,
            "density {rho} above block majorant {bound} at {p:?}"
        );
    }
}

#[test]
fn lattice_reproduces_a_linear_field_exactly() {
    // Trilinear interpolation is exact for an affine function.
    let f = |p: Vec3<f64>| 1.0 + 0.5 * p.x + 0.25 * p.y - 0.1 * p.z;
    let spacing = 0.5f64;
    let n = 5usize;
    let mut values = Vec::new();
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let p = Vec3::new(i as f64 * spacing, j as f64 * spacing, k as f64 * spacing);
                values.push(f(p));
            }
        }
    }
    let lattice = Lattice::new(
        Vec3::new(0.0, 0.0, 0.0),
        Length::new(spacing),
        [n, n, n],
        values,
    )
    .expect("lattice");
    let domain = Aabb::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 2.0, 2.0)).expect("domain");
    let medium = HeterogeneousMedium::new(
        &reference_medium(),
        Density::Lattice(lattice),
        domain,
        Length::new(0.5),
    )
    .expect("medium");
    let rng = Rng::new(SEED + 7, 0);
    let mut worst = 0.0f64;
    for i in 0..5_000u32 {
        let mut u = uniforms(&rng, i);
        let p = Vec3::new(2.0 * u(), 2.0 * u(), 2.0 * u());
        worst = worst.max((medium.density_at(p) - f(p)).abs());
    }
    assert!(worst < 1e-12, "trilinear error {worst}");
}

/// Furnace: with albedo 1 (no absorption) every walk ends at the boundary with unit weight, so
/// the radiance of a unit environment is reproduced exactly.
#[test]
fn white_furnace_keeps_unit_radiance() {
    let scattering = HomogeneousMedium::new(
        [0.0; 4].map(InverseLength::new),
        [0.7, 0.9, 0.2, 1.5].map(InverseLength::new),
    )
    .expect("medium");
    let domain = Aabb::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 2.0, 2.0)).expect("domain");
    let medium = HeterogeneousMedium::new(
        &scattering,
        Density::Gaussian {
            rho0: 1.0,
            center: Vec3::new(1.0, 1.0, 1.0),
            sigma: Length::new(0.6),
        },
        domain,
        Length::new(0.25),
    )
    .expect("medium");
    let phase = HenyeyGreenstein::new(0.5).expect("phase");
    let rng = Rng::new(SEED + 8, 0);
    let paths = 2_000u32;
    let mut scatter_total = 0usize;
    for i in 0..paths {
        let mut u = uniforms(&rng, i);
        let mut origin = Vec3::new(1.0, 1.0, 1.0);
        let mut dir = Vec3::new(0.0, 0.0, 1.0);
        let mut events = 0usize;
        // The throughput is 1 at every event (albedo 1), so each path returns unit radiance.
        loop {
            match medium.delta_track(origin, dir, Length::new(1e4), 0, &mut u) {
                DeltaEvent::Escaped { .. } => break,
                DeltaEvent::Absorbed { .. } => panic!("albedo 1 must not absorb"),
                DeltaEvent::Scattered { position, .. } => {
                    events += 1;
                    assert!(events < 100_000, "walk does not escape");
                    let cos = phase.sample_cos_theta(u());
                    dir = scatter_direction(dir, cos, u());
                    assert!((dir.norm() - 1.0).abs() < 1e-12);
                    origin = position;
                }
            }
        }
        scatter_total += events;
    }
    assert!(scatter_total > 0, "furnace walks must scatter");
}

/// Gauss–Legendre nodes and weights on [−1, 1] by Newton iteration on P_n.
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n / 2 {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 0.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0f64, z);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            dp = n as f64 * (z * p1 - p0) / (z * z - 1.0);
            let dz = p1 / dp;
            z -= dz;
            if dz.abs() < 1e-15 {
                break;
            }
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * dp * dp);
        w[n - 1 - i] = w[i];
    }
    (x, w)
}

/// Reference for a plane-parallel slab of optical thickness `tau` with isotropic scattering and
/// albedo `omega`, lit at normal incidence (F0 = π). Returns (R, T) for the diffuse reflectance
/// and total transmittance (the direct beam included).
///
/// Discrete ordinates with 32 Gauss–Legendre angles, step-characteristic cells, and source
/// iteration, all written here and independent of the tracking code.
fn slab_reference_sn(tau: f64, omega: f64) -> (f64, f64) {
    let (mu, w) = gauss_legendre(32);
    let cells = 1000usize;
    let dtau = tau / cells as f64;
    let direct: Vec<f64> = (0..cells)
        .map(|k| omega / 4.0 * (-((k as f64 + 0.5) * dtau)).exp())
        .collect();
    // avg[k][j]: cell-averaged intensity; out_top / out_bottom: boundary outgoing values.
    let mut avg = vec![vec![0.0f64; mu.len()]; cells];
    let mut out_top = vec![0.0f64; mu.len()];
    let mut out_bottom = vec![0.0f64; mu.len()];
    for _ in 0..5_000 {
        let source: Vec<f64> = (0..cells)
            .map(|k| {
                let s: f64 = (0..mu.len()).map(|j| w[j] * avg[k][j]).sum();
                omega / 2.0 * s + direct[k]
            })
            .collect();
        let mut change = 0.0f64;
        for (j, &m) in mu.iter().enumerate() {
            let a = m.abs();
            let e = (-dtau / a).exp();
            let step = a * (1.0 - e) / dtau;
            let order: Vec<usize> = if m > 0.0 {
                (0..cells).collect()
            } else {
                (0..cells).rev().collect()
            };
            let mut i_in = 0.0f64;
            for &k in &order {
                let j_k = source[k];
                let new_avg = j_k + (i_in - j_k) * step;
                let i_out = j_k + (i_in - j_k) * e;
                change = change.max((new_avg - avg[k][j]).abs());
                avg[k][j] = new_avg;
                i_in = i_out;
            }
            if m > 0.0 {
                out_bottom[j] = i_in;
            } else {
                out_top[j] = i_in;
            }
        }
        if change < 1e-13 {
            break;
        }
    }
    let mut r = 0.0;
    let mut t = (-tau).exp();
    for j in 0..mu.len() {
        if mu[j] < 0.0 {
            r += 2.0 * w[j] * mu[j].abs() * out_top[j];
        } else {
            t += 2.0 * w[j] * mu[j] * out_bottom[j];
        }
    }
    (r, t)
}

/// A thick slab (τ = 8, albedo 0.9, isotropic) under normal incidence: Monte Carlo diffuse
/// reflectance and transmittance from delta tracking, against the discrete-ordinates reference.
#[test]
fn thick_slab_matches_discrete_ordinates() {
    let tau = 8.0f64;
    let omega = 0.9f64;
    let sigma_t = tau; // slab thickness 1 m
    let sigma_a = (1.0 - omega) * sigma_t;
    let sigma_s = omega * sigma_t;
    let medium_coeff = HomogeneousMedium::new(
        [sigma_a].map(InverseLength::new),
        [sigma_s].map(InverseLength::new),
    )
    .expect("medium");
    let domain = Aabb::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(200.0, 200.0, 1.0)).expect("domain");
    let medium = HeterogeneousMedium::new(
        &medium_coeff,
        Density::Linear {
            rho0: 1.0,
            gradient: Vec3::new(0.0, 0.0, 0.0),
        },
        domain,
        Length::new(1.0),
    )
    .expect("medium");
    let isotropic = HenyeyGreenstein::new(0.0).expect("phase");
    let n = 100_000u32;
    let rng = Rng::new(SEED + 9, 0);
    let (mut top, mut bottom, mut lateral) = (0u32, 0u32, 0u32);
    for i in 0..n {
        let mut u = uniforms(&rng, i);
        let mut origin = Vec3::new(100.0, 100.0, 1.0);
        let mut dir = Vec3::new(0.0, 0.0, -1.0);
        loop {
            match medium.delta_track(origin, dir, Length::new(1e5), 0, &mut u) {
                DeltaEvent::Escaped { exit } => {
                    if (exit.z - 1.0).abs() < 1e-9 {
                        top += 1;
                    } else if exit.z.abs() < 1e-9 {
                        bottom += 1;
                    } else {
                        lateral += 1;
                    }
                    break;
                }
                DeltaEvent::Absorbed { .. } => break,
                DeltaEvent::Scattered { position, .. } => {
                    let cos = isotropic.sample_cos_theta(u());
                    dir = scatter_direction(dir, cos, u());
                    origin = position;
                }
            }
        }
    }
    let (r_ref, t_ref) = slab_reference_sn(tau, omega);
    let nf = n as f64;
    let r_mc = top as f64 / nf;
    let t_mc = bottom as f64 / nf;
    let se_r = (r_ref * (1.0 - r_ref) / nf).sqrt();
    let se_t = (t_ref * (1.0 - t_ref) / nf).sqrt();
    assert!(
        (r_mc - r_ref).abs() <= SIGMA_TOL_SE * se_r + 1e-3,
        "R: MC {r_mc} vs S_N {r_ref} (se {se_r})"
    );
    assert!(
        (t_mc - t_ref).abs() <= SIGMA_TOL_SE * se_t + 1e-3,
        "T: MC {t_mc} vs S_N {t_ref} (se {se_t})"
    );
    assert!(
        lateral as f64 / nf < 1e-3,
        "lateral leakage {lateral} too large"
    );
}

#[test]
fn ratio_tracking_uses_the_same_expectation_as_delta_tracking() {
    // For the transmittance of a constant slab, ratio tracking with the majorant at half scale
    // is still unbiased (the Poisson rate and the weights share the scale).
    let medium = HeterogeneousMedium::new(
        &reference_medium(),
        Density::Linear {
            rho0: 1.0,
            gradient: Vec3::new(0.0, 0.0, 0.0),
        },
        slab_domain(),
        Length::new(0.5),
    )
    .expect("medium");
    let rng = Rng::new(SEED + 10, 0);
    let n = 100_000u32;
    let mut samples = vec![Vec::new(); 4];
    for i in 0..n {
        let mut u = uniforms(&rng, i);
        let t = medium.transmittance_ratio_scaled(
            Vec3::new(0.0, 0.5, 0.5),
            Vec3::new(1.0, 0.0, 0.0),
            Length::new(4.0),
            0.5,
            &mut u,
        );
        for (s, v) in samples.iter_mut().zip(t.values()) {
            s.push(*v);
        }
    }
    let exact = reference_medium().transmittance(Length::new(4.0));
    for (w, s) in samples.iter().enumerate() {
        let (m, se) = mean_and_se(s);
        assert_within_se(&format!("halved majorant λ{w}"), m, se, exact.values()[w]);
    }
}

#[test]
fn henyey_greenstein_table_matches_the_closed_form() {
    let g = 0.6f64;
    let hg = HenyeyGreenstein::new(g).expect("phase");
    let nodes = 4001usize;
    let mu: Vec<f64> = (0..nodes)
        .map(|i| -1.0 + 2.0 * i as f64 / (nodes - 1) as f64)
        .collect();
    let p: Vec<f64> = mu.iter().map(|&m| hg.value(m)).collect();
    let table = TabulatedPhase::new(&mu, &p).expect("table");

    // The table reproduces the analytic phase function.
    for &m in &[-0.9, -0.3, 0.0, 0.3, 0.77] {
        let rel = (table.value(m) - hg.value(m)).abs() / hg.value(m);
        assert!(rel < 1e-5, "μ = {m}: relative error {rel}");
    }

    // Closed-form CDF of the Henyey–Greenstein distribution: F(μ) = (1 − g²)/(2g) ·
    // [(1 + g² − 2gμ)^{−1/2} − 1/(1 + g)].
    let cdf = |m: f64| {
        (1.0 - g * g) / (2.0 * g) * ((1.0 + g * g - 2.0 * g * m).powf(-0.5) - 1.0 / (1.0 + g))
    };
    assert!((cdf(1.0) - 1.0).abs() < 1e-12 && cdf(-1.0).abs() < 1e-12);

    let rng = Rng::new(SEED + 11, 0);
    let n = 400_000u32;
    let mut below = Vec::with_capacity(n as usize);
    let mut cosines = Vec::with_capacity(n as usize);
    for i in 0..n {
        let mut u = uniforms(&rng, i);
        let c = table.sample_cos_theta(u());
        cosines.push(c);
        below.push(if c <= 0.3 { 1.0 } else { 0.0 });
    }
    let (frac, se) = mean_and_se(&below);
    assert_within_se("tabulated CDF at 0.3", frac, se, cdf(0.3));
    let (mean_cos, se_c) = mean_and_se(&cosines);
    assert_within_se("tabulated mean cosine", mean_cos, se_c, g);
}

/// Delta tracking on a varying density: the escape probability of an absorbing medium is
/// `exp(−τ)`, with τ in closed form. The peak lies in the first half of the ray, so a wrong block
/// majorant near the entry point shows up here (constant densities cannot detect it).
#[test]
fn delta_tracking_escape_is_unbiased_for_a_varying_density() {
    let sigma_a = 0.9f64;
    let absorbing = HomogeneousMedium::new(
        [sigma_a, 0.0, 0.0, 0.0].map(InverseLength::new),
        [0.0; 4].map(InverseLength::new),
    )
    .expect("medium");
    let (h, l) = (0.8f64, 4.0f64);
    let medium = HeterogeneousMedium::new(
        &absorbing,
        Density::Exponential {
            rho0: 2.0,
            axis: 0,
            x0: 0.0,
            scale_height: Length::new(h),
        },
        slab_domain(),
        Length::new(0.25),
    )
    .expect("medium");
    let exact = (-sigma_a * 2.0 * h * (1.0 - (-l / h).exp())).exp();
    let n = 100_000u32;
    // Both directions: the peak is near the entry in one and near the exit in the other.
    for (stream, x0, dx) in [(0u32, 0.0, 1.0), (1, 4.0, -1.0)] {
        let rng = Rng::new(SEED + 20 + u64::from(stream), 0);
        let escaped: Vec<f64> = (0..n)
            .map(|i| {
                let mut u = uniforms(&rng, i);
                let e = medium.delta_track(
                    Vec3::new(x0, 0.5, 0.5),
                    Vec3::new(dx, 0.0, 0.0),
                    Length::new(10.0),
                    0,
                    &mut u,
                );
                f64::from(u8::from(matches!(e, DeltaEvent::Escaped { .. })))
            })
            .collect();
        let (mean, se) = mean_and_se(&escaped);
        println!("escape dx={dx}: {mean} (exact {exact}, se {se})");
        assert_within_se("varying density escape", mean, se, exact);
    }
}
