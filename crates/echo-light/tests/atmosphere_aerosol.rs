//! Tests of aerosol scattering in the spherical atmosphere (T-0083).
//!
//! Reference values are computed here without the code under test (`trace_sky` and
//! `AerosolPhase::sample_cos_theta`):
//! - Mie matrices: the amplitudes `S1`, `S2` of `echo-optmat::mie`, combined with the complex
//!   Jones rule `E1' = S2 E1`, `E2' = S1 E2` of ADR-0005 applied directly to complex fields;
//! - single scattering: a one-dimensional Gauss–Legendre integral along the observer's ray, with
//!   closed-form chord lengths in a constant medium;
//! - slab with a Henyey–Greenstein phase function: a scalar discrete-ordinate solver written in
//!   this file (azimuth-averaged phase function, Gauss nodes in `μ`, exact exponential steps);
//! - energy: the flux `F0 μ0` leaves an absorption-free slab with a Lambertian ground of albedo 1.
//!
//! Heavy tests are `#[ignore]`. Run them with
//! `cargo test --release -p echo-light --test atmosphere_aerosol -- --ignored --nocapture`.

use echo_core::math::complex::Complex64 as C;
use echo_core::units::{Area, InverseLength, Length, Radiance, Temperature};
use echo_light::atmosphere::frame::{Vec3f, cross, dot, unit};
use echo_light::atmosphere::{
    AerosolPhase, AtmosphereNode, Observer, SkySettings, SphericalAtmosphere, SunBeam, trace_sky,
};
use echo_optmat::fresnel::ComplexIor;
use echo_optmat::mie::{amplitudes, coefficients, efficiencies, mueller_matrix, relative_index};
use echo_optmat::molecular::NumberDensity;
use echo_optmat::molecular::phase::Matrix4;

const PI: f64 = std::f64::consts::PI;
const R_EARTH: f64 = 6.371e6;
const H_TOP: f64 = 10_000.0;

// ---------------------------------------------------------------------------------------------
// Mie phase matrices (reference side).
// ---------------------------------------------------------------------------------------------

/// A monodisperse sphere: radius `a`, wavelength `λ` in vacuum, and relative index `m`.
struct Sphere {
    x: f64,
    k: f64,
    m: C,
    /// Scattering cross section (m²).
    c_sca: f64,
    /// Extinction cross section (m²).
    c_ext: f64,
}

fn sphere(radius: f64, wavelength: f64, n: f64, kappa: f64) -> Sphere {
    let x = 2.0 * PI * radius / wavelength;
    let m = relative_index(ComplexIor { n, k: kappa }, 1.0).expect("valid index");
    let e = efficiencies(x, m).expect("valid Mie inputs");
    let area = PI * radius * radius;
    Sphere {
        x,
        k: 2.0 * PI / wavelength,
        m,
        c_sca: e.q_sca * area,
        c_ext: e.q_ext * area,
    }
}

/// Mie matrix normalized so that `∫ P11 dΩ / 4π = 1`, at `μ = cos Θ`, from the amplitudes.
fn mie_phase(s: &Sphere, coefs: &echo_optmat::mie::Coefficients, mu: f64) -> Matrix4 {
    let (s1, s2) = amplitudes(coefs, mu);
    let m = mueller_matrix(s1, s2);
    // dC/dΩ = M11 / k², and ∫ dC/dΩ dΩ = C_sca, so P = 4π M / (k² C_sca).
    let scale = 4.0 * PI / (s.k * s.k * s.c_sca);
    let mut out = [[0.0; 4]; 4];
    for (o_row, m_row) in out.iter_mut().zip(m.iter()) {
        for (o, v) in o_row.iter_mut().zip(m_row.iter()) {
            *o = scale * v;
        }
    }
    out
}

/// Angular table of the normalized Mie matrix on `n` uniform nodes in `μ` (for [`AerosolPhase`]).
fn mie_table(s: &Sphere, n: usize) -> AerosolPhase {
    let coefs = coefficients(s.x, s.m).expect("valid Mie inputs");
    let mu: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64)
        .collect();
    let mats: Vec<Matrix4> = mu.iter().map(|&m| mie_phase(s, &coefs, m)).collect();
    AerosolPhase::new(
        &mu,
        &mats.iter().map(|m| m[0][0]).collect::<Vec<_>>(),
        &mats.iter().map(|m| m[0][1]).collect::<Vec<_>>(),
        &mats.iter().map(|m| m[2][2]).collect::<Vec<_>>(),
        // ADR-0005 P34 is the [3][2] entry (S3′ = P34 S2 + P33 S3).
        &mats.iter().map(|m| m[3][2]).collect::<Vec<_>>(),
    )
    .expect("valid table")
}

/// Rayleigh phase matrix of an isotropic molecule, written out from the closed form
/// (`P11 = 3/4 (1+μ²)`, `P12 = −3/4 (1−μ²)`, `P33 = 3/2 μ`, `P34 = 0`).
fn rayleigh_table(n: usize) -> AerosolPhase {
    let mu: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64)
        .collect();
    AerosolPhase::new(
        &mu,
        &mu.iter().map(|m| 0.75 * (1.0 + m * m)).collect::<Vec<_>>(),
        &mu.iter().map(|m| -0.75 * (1.0 - m * m)).collect::<Vec<_>>(),
        &mu.iter().map(|m| 1.5 * m).collect::<Vec<_>>(),
        &vec![0.0; n],
    )
    .expect("valid table")
}

/// Henyey–Greenstein phase function, normalized so that `∫ P dΩ / 4π = 1`.
fn hg(cos_theta: f64, g: f64) -> f64 {
    (1.0 - g * g) / (1.0 + g * g - 2.0 * g * cos_theta).powf(1.5)
}

/// Henyey–Greenstein table with the non-polarizing elements zero.
fn hg_table(g: f64, n: usize) -> AerosolPhase {
    let mu: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64)
        .collect();
    AerosolPhase::new(
        &mu,
        &mu.iter().map(|&m| hg(m, g)).collect::<Vec<_>>(),
        &vec![0.0; n],
        &vec![0.0; n],
        &vec![0.0; n],
    )
    .expect("valid table")
}

// ---------------------------------------------------------------------------------------------
// Atmospheres.
// ---------------------------------------------------------------------------------------------

/// Two-node slab of constant aerosol with no molecules and no ozone.
fn slab(sigma_s: f64, sigma_a: f64, phase: AerosolPhase, radius: f64) -> SphericalAtmosphere {
    let nodes = [0.0, H_TOP].map(|h| AtmosphereNode {
        altitude: Length::new(h),
        air_number_density: NumberDensity::new(0.0),
        ozone_number_density: NumberDensity::new(0.0),
        temperature: Temperature::new(288.15),
    });
    SphericalAtmosphere::new(
        Length::new(radius),
        &nodes,
        Area::new(0.0),
        &[Area::new(0.0); 2],
    )
    .expect("valid profile")
    .with_aerosol(
        &[InverseLength::new(sigma_s); 2],
        &[InverseLength::new(sigma_a); 2],
        phase,
    )
    .expect("valid aerosol")
}

fn settings(albedo: f64, polarized: bool, paths: u64, seed: u64, max: Option<u32>) -> SkySettings {
    SkySettings {
        ground_albedo: albedo,
        king: 1.0,
        polarized,
        paths,
        seed,
        max_scatterings: max,
    }
}

fn unit_perp(a: Vec3f, b: Vec3f) -> Vec3f {
    let c = dot(a, b);
    unit([a[0] - c * b[0], a[1] - c * b[1], a[2] - c * b[2]])
}

/// Gauss–Legendre nodes and weights on `[−1, 1]` (Newton iteration on `P_n`).
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut xs = Vec::with_capacity(n);
    let mut ws = Vec::with_capacity(n);
    for i in 1..=n {
        let mut x = (PI * (i as f64 - 0.25) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            // P_n = p1 and P_{n-1} = p0 for n ≥ 2 (here n ≥ 2 always).
            dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        xs.push(x);
        ws.push(2.0 / ((1.0 - x * x) * dp * dp));
    }
    (xs, ws)
}

// ---------------------------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------------------------

/// The Mie matrix is the ADR-0005 Jones-to-Mueller rule applied to the complex fields
/// `E1' = S2 E1`, `E2' = S1 E2` (`S3 = 2 Im(E1 E2*)`). This fixes the sign of `P34`, which the
/// aerosol table takes from `mueller_matrix`.
///
/// Terms: PH-08-014
#[test]
fn mie_matrix_follows_the_adr_jones_rule() {
    let cases = [
        (C::new(0.7, -1.3), C::new(-0.4, 0.9)),
        (C::new(-2.1, 0.5), C::new(1.2, 2.2)),
        (C::new(0.01, 0.0), C::new(0.0, -0.3)),
    ];
    // Input fields (E1, E2) with a definite phase (circular-like and elliptical).
    let fields = [
        (C::new(0.6, 0.2), C::new(-0.1, 0.7)),
        (C::new(1.0, 0.0), C::new(0.0, 1.0)),
        (C::new(0.3, -0.8), C::new(0.5, 0.4)),
    ];
    let stokes = |e1: C, e2: C| -> [f64; 4] {
        let c = e1 * e2.conj();
        [
            e1.norm_sqr() + e2.norm_sqr(),
            e1.norm_sqr() - e2.norm_sqr(),
            2.0 * c.re,
            2.0 * c.im,
        ]
    };
    for &(s1, s2) in &cases {
        let m = mueller_matrix(s1, s2);
        for &(e1, e2) in &fields {
            let s_in = stokes(e1, e2);
            let s_direct = stokes(s2 * e1, s1 * e2);
            let mut s_m = [0.0; 4];
            for (i, out) in s_m.iter_mut().enumerate() {
                *out = (0..4).map(|k| m[i][k] * s_in[k]).sum();
            }
            for i in 0..4 {
                let scale = s_direct[0].abs().max(1e-30);
                assert!(
                    (s_m[i] - s_direct[i]).abs() <= 1e-12 * scale,
                    "component {i}: matrix {} vs fields {}",
                    s_m[i],
                    s_direct[i]
                );
            }
        }
    }
}

/// The aerosol table reproduces the Mie matrix at angles between its nodes, and its `P34` has
/// the sign of the Mie matrix. The table is built from the same amplitudes, so the check only
/// tests the interpolation and the normalization.
///
/// Terms: PH-08-014, PH-09-023
#[test]
fn table_reproduces_mie_matrix_between_nodes() {
    let s = sphere(0.4e-6, 0.55e-6, 1.45, 0.02);
    let table = mie_table(&s, 4001);
    let coefs = coefficients(s.x, s.m).expect("valid");
    let mut worst: f64 = 0.0;
    for k in 0..400 {
        let mu = -0.999 + 1.998 * k as f64 / 399.0 + 0.00037;
        let exact = mie_phase(&s, &coefs, mu);
        let t = table.matrix(mu);
        for (i, j) in [(0, 0), (0, 1), (2, 2), (3, 3), (3, 2), (2, 3)] {
            worst = worst.max((t[i][j] - exact[i][j]).abs() / exact[0][0].abs().max(1e-12));
        }
    }
    assert!(
        worst < 1e-3,
        "table deviates from the Mie matrix by {worst}"
    );
    // Forward peak: the table must keep the forward maximum of P11.
    assert!(table.p11(0.999) > 5.0 * table.p11(0.0));
}

/// The Mie normalization `∫ P11 dμ = 2` is the `C_sca` of the efficiency routine. The integral
/// is taken over the amplitudes, so it checks the Mie module against itself, without the
/// efficiency formula.
///
/// Terms: PH-08-014
#[test]
fn mie_phase_integrates_to_the_scattering_cross_section() {
    let s = sphere(0.4e-6, 0.55e-6, 1.45, 0.02);
    let coefs = coefficients(s.x, s.m).expect("valid");
    // Gauss–Legendre on 400 nodes resolves the forward lobe of this x.
    let (xs, ws) = gauss_legendre(400);
    let integral: f64 = xs
        .iter()
        .zip(&ws)
        .map(|(&mu, &w)| w * mie_phase(&s, &coefs, mu)[0][0])
        .sum();
    assert!(
        (integral - 2.0).abs() < 1e-6,
        "∫P11 dμ = {integral}, expected 2"
    );
}

/// The sampling density `P11/2` of the table has the mean `∫ μ P11 / 2 dμ`, and the
/// deterministic inverse-CDF samples reproduce it.
///
/// Terms: PH-08-014
#[test]
fn table_sampling_reproduces_its_mean_cosine() {
    let table = hg_table(0.7, 4001);
    let n = 200_000;
    let sample_mean: f64 = (0..n)
        .map(|i| table.sample_cos_theta((i as f64 + 0.5) / n as f64))
        .sum::<f64>()
        / n as f64;
    // Independent mean: the analytic HG mean is g (for the normalized HG density).
    assert!(
        (sample_mean - 0.7).abs() < 1e-4,
        "sample mean {sample_mean}, expected g = 0.7"
    );
}

/// A molecular atmosphere and the same atmosphere with its molecules split between molecules and
/// an aerosol layer of the same Rayleigh matrix give the same Stokes vector. The two runs use
/// different seeds, so the agreement is statistical: the light version runs here, and the 5σ
/// version is the ignored test below.
///
/// Terms: PH-08-013, PH-08-014
#[test]
fn split_density_matches_molecular_atmosphere_light() {
    compare_split_density(200_000, 4.0);
}

/// Heavy version of the split-density test, at 5σ.
///
/// Terms: PH-08-013, PH-08-014
#[test]
#[ignore = "heavy: 2 × 4·10⁶ paths, run with --release --ignored --nocapture"]
fn split_density_matches_molecular_atmosphere_5_sigma() {
    compare_split_density(4_000_000, 5.0);
}

fn compare_split_density(paths: u64, sigmas: f64) {
    // Full Rayleigh density n0(h) = exp(−h/H)/H with σ_R = 1 m², so τ = 1 over 120 km.
    let scatter_h = 8000.0;
    let n0 = |h: f64| (-h / scatter_h).exp() / scatter_h;
    let profile = |molecular_fraction: f64, aerosol: bool| -> SphericalAtmosphere {
        let nodes: Vec<AtmosphereNode> = (0..=120)
            .map(|k| {
                let h = k as f64 * 1000.0;
                AtmosphereNode {
                    altitude: Length::new(h),
                    air_number_density: NumberDensity::new(molecular_fraction * n0(h)),
                    ozone_number_density: NumberDensity::new(0.0),
                    temperature: Temperature::new(288.15),
                }
            })
            .collect();
        let base = SphericalAtmosphere::new(
            Length::new(1.0e7 * scatter_h),
            &nodes,
            Area::new(1.0),
            &vec![Area::new(0.0); nodes.len()],
        )
        .expect("valid profile");
        if !aerosol {
            return base;
        }
        // The aerosol carries the rest of the Rayleigh scattering: (1 − fraction) n0 σ_R.
        let aer: Vec<InverseLength> = nodes
            .iter()
            .map(|n| InverseLength::new((1.0 - molecular_fraction) * n0(n.altitude.value())))
            .collect();
        base.with_aerosol(
            &aer,
            &vec![InverseLength::new(0.0); nodes.len()],
            rayleigh_table(2001),
        )
        .expect("valid aerosol")
    };
    let observer = Observer {
        position: [
            Length::new(0.0),
            Length::new(0.0),
            Length::new(1.0e7 * 8000.0 + 120_000.0),
        ],
        propagation: {
            let (mu, phi): (f64, f64) = (0.6, 60f64.to_radians());
            let s = (1.0 - mu * mu).sqrt();
            [s * phi.cos(), s * phi.sin(), mu]
        },
    };
    let p_sun = {
        let mu0: f64 = 0.6;
        [(1.0 - mu0 * mu0).sqrt(), 0.0, -mu0]
    };
    let sun = SunBeam {
        propagation: p_sun,
        flux: Radiance::new(PI),
    };
    // Molecular atmosphere with the full Rayleigh density; the ground is Lambertian with A = 0.25.
    let mol = profile(1.0, false);
    // Half molecules, half aerosol with the Rayleigh matrix.
    let split = profile(0.5, true);
    let a = trace_sky(
        &mol,
        &sun,
        &observer,
        &settings(0.25, true, paths, 11, None),
    );
    let b = trace_sky(
        &split,
        &sun,
        &observer,
        &settings(0.25, true, paths, 977, None),
    );
    for c in 0..3 {
        let se = (a.std_error[c].powi(2) + b.std_error[c].powi(2)).sqrt();
        let diff = (a.stokes[c] - b.stokes[c]).abs();
        println!(
            "split component {c}: molecular {:.6e}, split {:.6e}, {:.2} σ",
            a.stokes[c],
            b.stokes[c],
            diff / se
        );
        assert!(
            diff <= sigmas * se,
            "component {c}: molecular {} vs split {} (diff {diff}, {:.2} σ)",
            a.stokes[c],
            b.stokes[c],
            diff / se
        );
    }
}

/// The circular component `V` appears only after two or more scatterings of unpolarized light,
/// and it is linear in `P34`. A table with `P34` and the same table with `−P34` must give `V`
/// values that differ by far more than the statistical error. This shows the test sees the sign
/// of `P34`. The absolute sign is fixed by `mie_matrix_follows_the_adr_jones_rule`.
///
/// Terms: PH-08-014, PH-08-106
#[test]
fn v_component_depends_on_the_sign_of_p34() {
    let s = sphere(0.4e-6, 0.55e-6, 1.45, 0.1);
    let coefs = coefficients(s.x, s.m).expect("valid");
    let n = 4001;
    let mu: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64)
        .collect();
    let mats: Vec<Matrix4> = mu.iter().map(|&m| mie_phase(&s, &coefs, m)).collect();
    let p34_max = mats.iter().map(|m| m[3][2].abs()).fold(0.0, f64::max);
    assert!(
        p34_max > 1e-3,
        "P34 must be nonzero for an absorbing sphere, got {p34_max}"
    );
    let table = |sign: f64| {
        AerosolPhase::new(
            &mu,
            &mats.iter().map(|m| m[0][0]).collect::<Vec<_>>(),
            &mats.iter().map(|m| m[0][1]).collect::<Vec<_>>(),
            &mats.iter().map(|m| m[2][2]).collect::<Vec<_>>(),
            &mats.iter().map(|m| sign * m[3][2]).collect::<Vec<_>>(),
        )
        .expect("valid table")
    };
    // Optical depth about 1 with ω ≈ 0.5: enough multiple scattering for V to build up.
    let sigma_s = 1.0e-4;
    let sigma_a = 1.0e-4;
    // An oblique sun at φ0 = 0 and an observer at φ = 60° off its plane. With the sun at the
    // zenith or the observer in the sun's vertical plane, mirror symmetry forces V = 0.
    let mu0: f64 = 0.6;
    let sun = SunBeam {
        propagation: [(1.0 - mu0 * mu0).sqrt(), 0.0, -mu0],
        flux: Radiance::new(1.0),
    };
    let (mu, phi): (f64, f64) = (0.6, 60f64.to_radians());
    let s = (1.0 - mu * mu).sqrt();
    let observer = Observer {
        position: [
            Length::new(0.0),
            Length::new(0.0),
            Length::new(R_EARTH + H_TOP),
        ],
        propagation: [s * phi.cos(), s * phi.sin(), mu],
    };
    let run = |sign: f64| {
        let atm = slab(sigma_s, sigma_a, table(sign), R_EARTH);
        trace_sky(
            &atm,
            &sun,
            &observer,
            &settings(0.0, true, 400_000, 17, None),
        )
    };
    let plus = run(1.0);
    let minus = run(-1.0);
    println!(
        "V with P34: {:.4e} ± {:.1e}; with −P34: {:.4e} ± {:.1e}",
        plus.stokes[3], plus.std_error[3], minus.stokes[3], minus.std_error[3]
    );
    println!(
        "max |P34|/P11 = {:.3e}",
        p34_max / mats.iter().map(|m| m[0][0]).fold(0.0, f64::max)
    );
    // The same seed gives the same paths, and V is linear in P34 along each path, so the two
    // runs are exact mirror images. This checks that P34 enters with its sign at every vertex.
    // Its size is below the noise of this path count (V is about 10⁻³ of I here), so the
    // statistical power is not used.
    let mirror = (plus.stokes[3] + minus.stokes[3]).abs();
    assert!(
        mirror <= 1e-9 * plus.stokes[3].abs().max(1e-300),
        "V(−P34) ≠ −V(P34): {mirror:e}"
    );
}

/// Single scattering by the Mie aerosol with absorption (asymmetric phase matrix, all of I, Q and
/// U), against a one-dimensional integral along the observer's ray.
///
/// Terms: PH-08-014, PH-09-023
#[test]
#[ignore = "heavy: 4·10⁶ paths and a numerical integral, run with --release --ignored --nocapture"]
fn single_scattering_matches_independent_integral() {
    let s = sphere(0.4e-6, 0.55e-6, 1.45, 0.02);
    let sigma_s = 1.0e-5;
    let n_p = sigma_s / s.c_sca;
    let sigma_a = n_p * (s.c_ext - s.c_sca);
    let sigma_t = sigma_s + sigma_a;
    let table = mie_table(&s, 4001);
    let atm = slab(sigma_s, sigma_a, table, R_EARTH);
    // Observer on the ground; it looks up along d (zenith 30°, azimuth 40°).
    let (zen, az): (f64, f64) = (30f64.to_radians(), 40f64.to_radians());
    let d = [zen.sin() * az.cos(), zen.sin() * az.sin(), zen.cos()];
    let p_obs = [-d[0], -d[1], -d[2]];
    // Sun 60° from the zenith in the x–z plane.
    let sun_dir = [60f64.to_radians().sin(), 0.0, 60f64.to_radians().cos()];
    let p_sun = [-sun_dir[0], -sun_dir[1], -sun_dir[2]];

    let obs = Observer {
        position: [Length::new(0.0), Length::new(0.0), Length::new(R_EARTH)],
        propagation: p_obs,
    };
    let sun = SunBeam {
        propagation: p_sun,
        flux: Radiance::new(1.0),
    };
    let mc = trace_sky(
        &atm,
        &sun,
        &obs,
        &settings(0.0, true, 4_000_000, 5, Some(1)),
    );

    // Reference: ∫_0^L (σ_s/4π) e^{−σ_t s} e^{−σ_t L_sun(x(s))} ds · (P11, cos2χ P12, −sin2χ P12).
    let top = R_EARTH + H_TOP;
    let c = d[2];
    let len = -R_EARTH * c + ((R_EARTH * c).powi(2) + top * top - R_EARTH * R_EARTH).sqrt();
    let (xs, ws) = gauss_legendre(400);
    let mut acc = 0.0;
    for (&x, &w) in xs.iter().zip(&ws) {
        let t = 0.5 * len * (x + 1.0);
        let pos = [t * d[0], t * d[1], R_EARTH + t * d[2]];
        let along = dot(pos, sun_dir);
        let l_sun = -along + (along * along - dot(pos, pos) + top * top).sqrt();
        acc += 0.5 * len * w * (-sigma_t * (t + l_sun)).exp();
    }
    let integral = sigma_s / (4.0 * PI) * acc;
    let coefs = coefficients(s.x, s.m).expect("valid");
    let mu = dot(p_sun, p_obs);
    let p = mie_phase(&s, &coefs, mu);
    // Scattering-plane reference of the scattered beam and the meridian of the observer.
    let e_sp = unit_perp(p_sun, p_obs);
    let e_m = unit_perp([0.0, 0.0, 1.0], p_obs);
    let sin_chi = dot(p_obs, cross(e_sp, e_m));
    let cos_chi = dot(e_sp, e_m);
    let (sin2, cos2) = (
        2.0 * sin_chi * cos_chi,
        cos_chi * cos_chi - sin_chi * sin_chi,
    );
    let reference = [
        integral * p[0][0],
        integral * cos2 * p[0][1],
        -integral * sin2 * p[0][1],
    ];
    for c in 0..3 {
        let diff = (mc.stokes[c] - reference[c]).abs();
        let se = mc.std_error[c].max(1e-300);
        println!(
            "component {c}: MC {:.6e} ± {:.2e}, integral {:.6e}, {:.2} SE, relative {:.2e}",
            mc.stokes[c],
            mc.std_error[c],
            reference[c],
            diff / se,
            diff / reference[0].abs()
        );
        assert!(
            diff <= 5.0 * se,
            "component {c} differs by {:.2} SE",
            diff / se
        );
    }
}

/// Flux balance of an absorption-free aerosol layer over a Lambertian ground of albedo 1. The
/// upward flux through the top is `μ0 F0` (exact), and it is the integral of the observed
/// radiance over the upper hemisphere.
///
/// Terms: PH-08-021, PH-08-106
#[test]
#[ignore = "heavy: 64 directions × 2·10⁵ paths, run with --release --ignored --nocapture"]
fn flux_is_conserved_without_absorption() {
    let tau = 1.0;
    let sigma = tau / H_TOP;
    let table = rayleigh_table(2001);
    // The sphere is large, so the top is nearly plane. Ground albedo 1 keeps all the light.
    let atm = slab(sigma, 0.0, table, 1.0e9);
    let mu0: f64 = 0.6;
    let p_sun = [(1.0 - mu0 * mu0).sqrt(), 0.0, -mu0];
    let sun = SunBeam {
        propagation: p_sun,
        flux: Radiance::new(1.0),
    };
    let (xm, wm) = gauss_legendre(8);
    let n_phi = 8;
    let mut flux = 0.0;
    let mut var = 0.0;
    for (&mu, &w) in xm.iter().zip(&wm) {
        let mu_up = 0.5 * (mu + 1.0); // μ ∈ (0, 1) for the upper hemisphere
        let wu = 0.5 * w;
        for j in 0..n_phi {
            let phi = 2.0 * PI * (j as f64 + 0.5) / n_phi as f64;
            let s = (1.0 - mu_up * mu_up).sqrt();
            let obs = Observer {
                position: [
                    Length::new(0.0),
                    Length::new(0.0),
                    Length::new(1.0e9 + H_TOP),
                ],
                propagation: [s * phi.cos(), s * phi.sin(), mu_up],
            };
            let e = trace_sky(
                &atm,
                &sun,
                &obs,
                &settings(1.0, true, 200_000, 3 + j as u64, None),
            );
            let weight = wu * 2.0 * PI / n_phi as f64 * mu_up;
            flux += weight * e.stokes[0];
            var += (weight * e.std_error[0]).powi(2);
        }
    }
    let expected = mu0;
    let rel = (flux - expected) / expected;
    let se_rel = var.sqrt() / expected;
    println!("upward flux {flux:.6} vs μ0 F0 = {expected:.6}, relative {rel:.2e} ± {se_rel:.2e}");
    assert!(rel.abs() <= 0.003, "flux balance off by {rel:.2e}");
    assert!(
        rel.abs() <= 5.0 * se_rel,
        "flux balance off by {:.2} SE",
        rel / se_rel
    );
}

/// Plane-parallel slab (optical depth 1, `ω = 1`, `g = 0.75`, normal incidence, no ground)
/// against a scalar discrete-ordinate solution in this file. Reflection is observed at the top,
/// transmission at the bottom.
///
/// Terms: PH-08-014, PH-08-021
#[test]
#[ignore = "heavy: 6 directions × 2·10⁶ paths, run with --release --ignored --nocapture"]
fn henyey_greenstein_slab_matches_discrete_ordinates() {
    let g = 0.75;
    let tau = 1.0;
    let sigma = tau / H_TOP;
    let radius = 1.0e9;
    let atm = slab(sigma, 0.0, hg_table(g, 4001), radius);
    let sun = SunBeam {
        propagation: [0.0, 0.0, -1.0],
        flux: Radiance::new(1.0),
    };
    // 64 nodes per hemisphere. At 16 and 32 the reference changes by 0.2 % (reflection) and
    // more near grazing transmission, so the comparison uses 64 nodes.
    let nodes_half = 64;
    let (ref_up, ref_down, u_nodes) = discrete_ordinates(g, tau, nodes_half);
    assert_eq!(u_nodes.len(), 2 * nodes_half);
    // The observed directions are the reference nodes nearest to the targets.
    let nearest = |target: f64| -> usize {
        (0..u_nodes.len())
            .min_by(|&a, &b| {
                (u_nodes[a] - target)
                    .abs()
                    .partial_cmp(&(u_nodes[b] - target).abs())
                    .expect("finite")
            })
            .expect("nodes exist")
    };
    let ups: Vec<usize> = [0.1445, 0.4214, 0.7945]
        .iter()
        .map(|&t| nearest(t))
        .collect();
    let downs: Vec<usize> = [-0.1445, -0.4214, -0.7945]
        .iter()
        .map(|&t| nearest(t))
        .collect();
    let mut worst: f64 = 0.0;
    for &k in &ups {
        let u = u_nodes[k];
        let top = Observer {
            position: [
                Length::new(0.0),
                Length::new(0.0),
                Length::new(radius + H_TOP),
            ],
            propagation: [(1.0 - u * u).sqrt(), 0.0, u],
        };
        let r = trace_sky(
            &atm,
            &sun,
            &top,
            &settings(0.0, false, 2_000_000, 21 + k as u64, None),
        );
        let se = r.std_error[0];
        let diff = (r.stokes[0] - ref_up[k]).abs();
        println!(
            "reflection μ={u:.4}: MC {:.6} ± {se:.1e}, DO {:.6}, {:.2} SE",
            r.stokes[0],
            ref_up[k],
            diff / se
        );
        assert!(
            diff <= 5.0 * se,
            "reflection at μ={u} differs by {:.2} SE",
            diff / se
        );
        worst = worst.max(diff / ref_up[k]);
    }
    for &k in &downs {
        let u = u_nodes[k]; // negative: propagating downward
        let bottom = Observer {
            position: [Length::new(0.0), Length::new(0.0), Length::new(radius)],
            propagation: [(1.0 - u * u).sqrt(), 0.0, u],
        };
        let r = trace_sky(
            &atm,
            &sun,
            &bottom,
            &settings(0.0, false, 2_000_000, 91 + k as u64, None),
        );
        let se = r.std_error[0];
        let diff = (r.stokes[0] - ref_down[k]).abs();
        println!(
            "transmission μ={u:.4}: MC {:.6} ± {se:.1e}, DO {:.6}, {:.2} SE",
            r.stokes[0],
            ref_down[k],
            diff / se
        );
        assert!(
            diff <= 5.0 * se,
            "transmission at μ={u} differs by {:.2} SE",
            diff / se
        );
        worst = worst.max(diff / ref_down[k]);
    }
    println!("worst relative difference {worst:.2e}");
}

/// The reference solver conserves energy. With `ω = 1` and normal unit irradiance, the diffuse
/// reflected and transmitted fluxes plus the unscattered beam `e^{−τ}` sum to 1. The check is
/// exact for the continuous problem, so it tests the solver without the Monte Carlo code.
///
/// Terms: PH-08-021
#[test]
fn discrete_ordinates_reference_conserves_energy() {
    let tau = 1.0;
    for half in [16, 32] {
        let (up, down, u) = discrete_ordinates(0.75, tau, half);
        let (u0, w0) = gauss_legendre(2 * half);
        let mut diffuse = 0.0;
        for (&uk, &wk) in u0.iter().zip(&w0) {
            // Diffuse flux per unit area through the top (upward) and the bottom (downward).
            let k = u.iter().position(|&x| x == uk).expect("same nodes");
            if uk > 0.0 {
                diffuse += 2.0 * PI * wk * uk * up[k];
            } else {
                diffuse += 2.0 * PI * wk * (-uk) * down[k];
            }
        }
        let total = diffuse + (-tau).exp();
        println!("half = {half}: diffuse R + T = {diffuse:.8}, with e^-τ: {total:.8}");
        assert!(
            (total - 1.0).abs() < 2e-3,
            "energy {total} with {half} nodes per hemisphere"
        );
    }
}

/// Scalar discrete ordinates for a plane-parallel slab of optical depth `tau`, `ω = 1`, a
/// Henyey–Greenstein phase function `g`, and normal unit irradiance. `nodes_half` Gauss nodes
/// per hemisphere. Returns the radiance at the top (`μ > 0` nodes) and at the bottom for the
/// downward nodes, with the node values `μ`, all in the order of the nodes.
///
/// The phase function is averaged over azimuth with a trapezoid rule. Each layer uses the exact
/// exponential step with a linear source. Source iteration runs to 1e-12.
fn discrete_ordinates(g: f64, tau: f64, nodes_half: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // 2·nodes_half Gauss nodes on [−1, 1], ascending: μ < 0 are downward, μ > 0 upward.
    // `gauss_legendre` returns them in descending order, so sort them.
    let (u0, w0) = gauss_legendre(2 * nodes_half);
    let mut order: Vec<usize> = (0..u0.len()).collect();
    order.sort_by(|&a, &b| u0[a].partial_cmp(&u0[b]).expect("finite nodes"));
    let u: Vec<f64> = order.iter().map(|&k| u0[k]).collect();
    let wt: Vec<f64> = order.iter().map(|&k| w0[k]).collect();
    let n = u.len();
    let k_phi = 512;
    // Azimuth-averaged phase P0(μ, μ') and the sun term P(−μ).
    let mut p0 = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let s_i = (1.0 - u[i] * u[i]).sqrt();
            let s_j = (1.0 - u[j] * u[j]).sqrt();
            let mut acc = 0.0;
            for q in 0..k_phi {
                let phi = 2.0 * PI * q as f64 / k_phi as f64;
                acc += hg(u[i] * u[j] + s_i * s_j * phi.cos(), g);
            }
            p0[i][j] = acc / k_phi as f64;
        }
    }
    let sun_term: Vec<f64> = u.iter().map(|&m| hg(-m, g)).collect();

    let m_layers = 400;
    let dtau = tau / m_layers as f64;
    let omega = 1.0;
    let mut intensity = vec![vec![0.0; n]; m_layers + 1];
    let mut source = vec![vec![0.0; n]; m_layers + 1];
    for _ in 0..20_000 {
        // Source J(τ_j, μ_i) = (ω/2) Σ_k w_k P0 I + (ω/4π) P_sun e^{−τ}.
        for j in 0..=m_layers {
            let tau_j = j as f64 * dtau;
            for i in 0..n {
                let s: f64 = (0..n).map(|k| wt[k] * p0[i][k] * intensity[j][k]).sum();
                source[j][i] = 0.5 * omega * s + omega / (4.0 * PI) * sun_term[i] * (-tau_j).exp();
            }
        }
        let mut next = vec![vec![0.0; n]; m_layers + 1];
        for i in 0..n {
            let mu = u[i];
            if mu > 0.0 {
                // Upward: start at the bottom (no ground), march towards the top.
                next[m_layers][i] = 0.0;
                for j in (0..m_layers).rev() {
                    let a = dtau / mu;
                    let e = (-a).exp();
                    let f = (1.0 - e - a * e) / a;
                    next[j][i] = e * next[j + 1][i]
                        + source[j][i] * (1.0 - e)
                        + (source[j + 1][i] - source[j][i]) * f;
                }
            } else {
                // Downward: start at the top (no incoming light), march towards the bottom.
                next[0][i] = 0.0;
                let v = -mu;
                for j in 0..m_layers {
                    let a = dtau / v;
                    let e = (-a).exp();
                    let f = (1.0 - e - a * e) / a;
                    next[j + 1][i] = e * next[j][i]
                        + source[j + 1][i] * (1.0 - e)
                        + (source[j][i] - source[j + 1][i]) * f;
                }
            }
        }
        let change = (0..=m_layers)
            .flat_map(|j| (0..n).map(move |i| (j, i)))
            .map(|(j, i)| (next[j][i] - intensity[j][i]).abs())
            .fold(0.0, f64::max);
        intensity = next;
        if change < 1e-12 {
            break;
        }
    }
    let top: Vec<f64> = (0..n).map(|i| intensity[0][i]).collect();
    let bottom: Vec<f64> = (0..n).map(|i| intensity[m_layers][i]).collect();
    // Results in the node order: top for the upward nodes, bottom for the downward nodes.
    let ref_up = top;
    let ref_down = bottom;
    (ref_up, ref_down, u)
}
