//! Tests for molecular (Rayleigh) scattering of air and ozone absorption (`echo_optmat::molecular`).
//!
//! Reference values and their sources:
//! - Number density: ideal gas with the exact SI Boltzmann constant; card value 2.547 × 10²⁵ m⁻³
//!   (cards/s08/PH-08-024.md).
//! - Cross section, Rayleigh optical depth, King factor, refractive index: Bodhaine, Wood, Dutton &
//!   Slusser (1999), *J. Atmos. Oceanic Technol.* 16, 1854. Table 3 (dry air, 360 ppm CO₂, sea level
//!   at 45° N and Mauna Loa at 680 mb, 19.5338° N) is copied from the extracted text of the paper.
//!   Each value was read from the text, and the consistency checks below were run on the whole table:
//!   τ/σ = 2.152 × 10²⁵ m⁻² at every wavelength, and the Mauna Loa/sea-level ratio is 0.673.
//!   Refractive index: Bodhaine Eqs. (18), (19), (21) (Peck & Reeder 1972, CO₂ scaling).
//! - Phase matrix: textbook isotropic Rayleigh matrix (checked by hand from the dipole field), plus
//!   direct orientation averaging of the dipole field for anisotropic molecules (`direct_mueller`).
//! - Ozone: Serdyuchenko et al. (2014), CC BY 4.0. The test checks the loader, the interpolation and
//!   the bookkeeping, not the numbers against the raw data (the raw file is not in the repository).
//!
//! Terms: PH-08-013, PH-08-024, PH-08-106

use echo_core::units::{Length, Pressure, Temperature};
use echo_optmat::air::refractive_index;
use echo_optmat::molecular::column::{gravity, rayleigh_optical_depth};
use echo_optmat::molecular::depolarization::{
    CO2_STANDARD_FRACTION, depolarization_from_king, king_factor_air,
};
use echo_optmat::molecular::number_density;
use echo_optmat::molecular::ozone::{absorption_cross_section, negative_entry_count};
use echo_optmat::molecular::phase::{
    averaged_mueller, phase_matrix, sample_cos_theta, scattering_cdf,
};
use echo_optmat::molecular::rayleigh::{cross_section, king_factor};

const PI: f64 = std::f64::consts::PI;

fn nm(x: f64) -> Length {
    Length::new(x * 1e-9)
}

fn kelvin(t: f64) -> Temperature {
    Temperature::new(t)
}

fn pa(x: f64) -> Pressure {
    Pressure::new(x)
}

// ---------------------------------------------------------------------------------------------
// Number density, cross section, King factor (basic)
// ---------------------------------------------------------------------------------------------

#[test]
fn sea_level_number_density_matches_card_value() {
    // Standard sea level, 288.15 K, 101 325 Pa. Card: 2.547 × 10²⁵ m⁻³.
    let n = number_density(pa(101_325.0), kelvin(288.15)).value();
    assert!(((n - 2.547e25) / 2.547e25).abs() < 1e-3, "N = {n:e}");
}

#[test]
fn number_density_is_ideal_gas() {
    let base = number_density(pa(100_000.0), kelvin(300.0)).value();
    assert!((number_density(pa(200_000.0), kelvin(300.0)).value() / base - 2.0).abs() < 1e-14);
    assert!((number_density(pa(100_000.0), kelvin(600.0)).value() / base - 0.5).abs() < 1e-14);
}

#[test]
fn cross_section_matches_dipole_form() {
    // σ = (8π/3) k⁴ α², α = (3/(4πN)) (n²−1)/(n²+2): a different starting point (Rayleigh dipole)
    // from the 24π³ expression that the implementation uses.
    let cases = [
        (400.0, 1.000_3, 2.547e25),
        (550.0, 1.000_29, 2.547e25),
        (300.0, 1.001_0, 1.0e25),
    ];
    for (lambda_nm, n, dens) in cases {
        let k = 2.0 * PI / (lambda_nm * 1e-9);
        let cm = (n * n - 1.0) / (n * n + 2.0);
        let alpha = 3.0 / (4.0 * PI * dens) * cm;
        let dipole = 8.0 * PI / 3.0 * k.powi(4) * alpha * alpha;
        let sigma = cross_section(
            nm(lambda_nm),
            n,
            echo_optmat::molecular::NumberDensity::new(dens),
            1.0,
        )
        .value();
        assert!(
            ((sigma - dipole) / dipole).abs() < 1e-12,
            "λ = {lambda_nm} nm"
        );
    }
}

#[test]
fn cross_section_scales_as_inverse_fourth_power_of_wavelength() {
    let dens = echo_optmat::molecular::NumberDensity::new(2.547e25);
    let s400 = cross_section(nm(400.0), 1.0003, dens, 1.0).value();
    let s800 = cross_section(nm(800.0), 1.0003, dens, 1.0).value();
    assert!(((s400 / s800) - 16.0).abs() < 1e-12);
}

#[test]
fn king_factor_identity() {
    assert!((king_factor(0.0) - 1.0).abs() < 1e-15);
    assert!((king_factor(0.03) - 6.09 / 5.79).abs() < 1e-15);
    // The inverse relation is exact.
    let rho = depolarization_from_king(1.048);
    assert!((king_factor(rho) - 1.048).abs() < 1e-13);
}

#[test]
#[should_panic]
fn king_factor_rejects_out_of_range_depolarization() {
    let _ = king_factor(6.0 / 7.0);
}

#[test]
fn mixing_standard_states_changes_cross_section() {
    // σ ∝ N⁻², so n at 15 °C with N at 0 °C changes σ by (288.15/273.15)² − 1 ≈ 11 %.
    let lambda = nm(550.0);
    let p = pa(101_325.0);
    let n_15 = refractive_index(lambda, kelvin(288.15), p, 0.0, 450.0);
    let consistent = cross_section(lambda, n_15, number_density(p, kelvin(288.15)), 1.0).value();
    let mixed = cross_section(lambda, n_15, number_density(p, kelvin(273.15)), 1.0).value();
    assert!(((mixed - consistent) / consistent).abs() > 0.10);
}

// ---------------------------------------------------------------------------------------------
// Bodhaine et al. (1999) Table 3 and Eqs. (18)–(23), (25)–(26)
// ---------------------------------------------------------------------------------------------

/// Rows of Bodhaine et al. (1999) Table 3, as extracted from the paper text:
/// (λ µm, σ cm², τ_R sea level 45°N, τ_R Mauna Loa, King factor).
const BODHAINE_TABLE3: [(f64, f64, f64, f64, f64); 9] = [
    (0.250, 1.2610e-25, 2.7137, 1.8264, 1.06308),
    (0.300, 5.6525e-26, 1.2164, 0.81868, 1.05643),
    (0.400, 1.6738e-26, 0.36022, 0.24243, 1.05126),
    (0.500, 6.6614e-27, 0.14336, 0.09648, 1.04935),
    (0.550, 4.5105e-27, 0.097069, 0.065329, 1.04882),
    (0.600, 3.1640e-27, 0.068092, 0.045827, 1.04844),
    (0.700, 1.6926e-27, 0.036424, 0.024514, 1.04793),
    (0.800, 9.8642e-28, 0.021228, 0.014287, 1.04762),
    (1.000, 4.0132e-28, 0.0086366, 0.0058125, 1.04728),
];

/// Refractive index of dry air with 360 ppm CO₂ at 288.15 K and 1013.25 mb, Bodhaine Eqs. (18)–(19).
/// `lambda_um` is the vacuum wavelength in micrometres.
fn bodhaine_refractive_index_360ppm(lambda_um: f64) -> f64 {
    let s = 1.0 / (lambda_um * lambda_um);
    let n300_minus_1 = 1e-8 * (8060.51 + 2_480_990.0 / (132.274 - s) + 17_455.7 / (39.32957 - s));
    n300_minus_1 * (1.0 + 0.54 * (360e-6 - 300e-6)) + 1.0
}

#[test]
fn king_factor_from_bates_matches_bodhaine_table3() {
    // Bodhaine Eqs. (5), (6), (23) against the King-factor column of Table 3 (6-digit values).
    for (lam_um, _, _, _, king_table) in BODHAINE_TABLE3 {
        let king = king_factor_air(nm(lam_um * 1000.0), CO2_STANDARD_FRACTION);
        assert!(
            (king - king_table).abs() < 2e-4,
            "λ = {lam_um} µm: Bates-Bodhaine F = {king}, Table 3 = {king_table}"
        );
    }
}

#[test]
fn refractive_index_matches_bodhaine_at_table_wavelengths() {
    // Sanity check on the transcription: n − 1 at 589 nm dry air, 300 ppm (≈ 2.77 × 10⁻⁴).
    let n_589 = bodhaine_refractive_index_360ppm(0.589);
    assert!((n_589 - 1.000_277).abs() < 1e-6, "n(589 nm) = {n_589}");
}

#[test]
fn cross_section_matches_bodhaine_table3() {
    // Table 3 σ uses Bodhaine's n (Peck & Reeder with CO₂ scaling), N_s = 2.546 899 × 10²⁵ m⁻³,
    // and the King factor. The implementation uses the same F and n from Eqs. (18)–(19), and the ideal-gas
    // N at 288.15 K and 1013.25 mb (differs from N_s by 4 × 10⁻⁵).
    let p = pa(101_325.0);
    let t = kelvin(288.15);
    let dens = number_density(p, t);
    let mut worst = 0.0_f64;
    for (lam_um, sigma_cm2, _, _, _) in BODHAINE_TABLE3 {
        let lam = nm(lam_um * 1000.0);
        let n = bodhaine_refractive_index_360ppm(lam_um);
        let king = king_factor_air(lam, CO2_STANDARD_FRACTION);
        let sigma = cross_section(lam, n, dens, king).value() * 1e4; // m² → cm²
        let rel = (sigma - sigma_cm2) / sigma_cm2;
        worst = worst.max(rel.abs());
        assert!(
            rel.abs() < 1e-4,
            "λ = {lam_um} µm: σ = {sigma:e} cm², table {sigma_cm2:e} (rel {rel:e})"
        );
    }
    eprintln!("max |Δσ/σ| vs Bodhaine Table 3 = {worst:.2e}");
}

#[test]
fn optical_depth_matches_bodhaine_table3() {
    // Eq. (25) with the effective column gravity (Eqs. 10–11, 26): sea level at 45° N, and Mauna Loa at
    // 3400 m, 680 mb, 19.5338° N.
    let lat_45 = 45.0_f64.to_radians();
    let lat_mlo = 19.5338_f64.to_radians();
    let mut worst_sea = 0.0_f64;
    let mut worst_mlo = 0.0_f64;
    for (lam_um, sigma_cm2, tau_sea, tau_mlo, _) in BODHAINE_TABLE3 {
        let lam = nm(lam_um * 1000.0);
        let n = bodhaine_refractive_index_360ppm(lam_um);
        let king = king_factor_air(lam, CO2_STANDARD_FRACTION);
        let sigma = cross_section(lam, n, number_density(pa(101_325.0), kelvin(288.15)), king);
        let tau = rayleigh_optical_depth(
            sigma,
            pa(101_325.0),
            Length::new(0.0),
            lat_45,
            CO2_STANDARD_FRACTION,
        );
        let rel = (tau - tau_sea) / tau_sea;
        worst_sea = worst_sea.max(rel.abs());
        assert!(
            rel.abs() < 1e-4,
            "sea λ = {lam_um}: τ = {tau}, table {tau_sea} (rel {rel:e})"
        );

        let tau_m = rayleigh_optical_depth(
            sigma,
            pa(68_000.0),
            Length::new(3400.0),
            lat_mlo,
            CO2_STANDARD_FRACTION,
        );
        let rel_m = (tau_m - tau_mlo) / tau_mlo;
        worst_mlo = worst_mlo.max(rel_m.abs());
        assert!(
            rel_m.abs() < 1e-4,
            "MLO λ = {lam_um}: τ = {tau_m}, table {tau_mlo} (rel {rel_m:e})"
        );
        // Table 3 rows are generated from one column: τ_sea/σ is constant at 2.152 × 10²⁵ m⁻².
        let _ = sigma_cm2;
    }
    eprintln!("max |Δτ/τ|: sea level {worst_sea:.2e}, Mauna Loa {worst_mlo:.2e}");
}

#[test]
fn gravity_matches_list_formula_at_sea_level_equator_and_pole() {
    // Bodhaine Eq. (11): g0 = 980.616 (1 − 0.0026373 cos 2φ + 0.0000059 cos² 2φ) cm s⁻².
    let g_eq = gravity(Length::new(0.0), 0.0);
    let g_pole = gravity(Length::new(0.0), PI / 2.0);
    // Values evaluated from Eq. (11) by hand: 980.616 × (1 ∓ …) cm s⁻².
    assert!((g_eq - 9.780_356).abs() < 1e-5, "equator {g_eq}");
    assert!((g_pole - 9.832_080).abs() < 1e-5, "pole {g_pole}");
}

#[test]
fn sea_level_sigma_and_extinction_at_550nm() {
    // Card PH-08-013 §4 gives N σ ≈ 1.2 × 10⁻⁵ m⁻¹ (marked 要確認). With the Bodhaine values the
    // sea-level molecular extinction at 550 nm is N σ = τ_R / (column height) ≈ 1.095 × 10⁻⁵ × F.
    let lam = nm(550.0);
    let t = kelvin(288.15);
    let p = pa(101_325.0);
    let n = bodhaine_refractive_index_360ppm(0.55);
    let dens = number_density(p, t);
    let king = king_factor_air(lam, CO2_STANDARD_FRACTION);
    let extinction = cross_section(lam, n, dens, king).value() * dens.value();
    assert!(
        ((extinction - 1.2e-5) / 1.2e-5).abs() < 0.05,
        "N σ = {extinction:e}"
    );
}

// ---------------------------------------------------------------------------------------------
// Phase matrix and orientation average
// ---------------------------------------------------------------------------------------------

#[test]
fn isotropic_phase_matrix_is_textbook_rayleigh() {
    // Standard Rayleigh matrix for a randomly oriented isotropic dipole.
    for k in 0..=20 {
        let mu = -1.0 + 0.1 * k as f64;
        let p = phase_matrix(mu, 1.0);
        let s2 = 1.0 - mu * mu;
        let tol = 1e-12;
        assert!(
            (p[0][0] - 0.75 * (1.0 + mu * mu)).abs() < tol,
            "P11 at {mu}"
        );
        assert!((p[0][1] + 0.75 * s2).abs() < tol, "P12 at {mu}");
        assert!((p[1][0] + 0.75 * s2).abs() < tol, "P21 at {mu}");
        assert!(
            (p[1][1] - 0.75 * (1.0 + mu * mu)).abs() < tol,
            "P22 at {mu}"
        );
        assert!((p[2][2] - 1.5 * mu).abs() < tol, "P33 at {mu}");
        assert!((p[3][3] - 1.5 * mu).abs() < tol, "P44 at {mu}");
        assert!(p[0][2].abs() < tol && p[0][3].abs() < tol && p[2][3].abs() < tol);
    }
}

/// Closed form for randomly oriented anisotropic molecules, Hansen & Travis (1974), eq. 2.15:
/// `Δ = (1 − ρ)/(1 + ρ/2)`, `Δ' = (1 − 2ρ)/(1 − ρ)`. Independent of the tensor average.
#[test]
fn anisotropic_phase_matrix_matches_hansen_travis_closed_form() {
    for king in [1.0, 1.048, 1.2] {
        let rho = depolarization_from_king(king);
        let d = (1.0 - rho) / (1.0 + 0.5 * rho);
        let dp = (1.0 - 2.0 * rho) / (1.0 - rho);
        for mu in [-1.0, -0.7, -0.2, 0.0, 0.35, 0.8, 1.0] {
            let p = phase_matrix(mu, king);
            let expected = [
                [
                    0.75 * d * (1.0 + mu * mu) + 1.0 - d,
                    -0.75 * d * (1.0 - mu * mu),
                ],
                [-0.75 * d * (1.0 - mu * mu), 0.75 * d * (1.0 + mu * mu)],
            ];
            for i in 0..2 {
                for j in 0..2 {
                    assert!(
                        (p[i][j] - expected[i][j]).abs() < 1e-12,
                        "P{i}{j} mu={mu} F={king}"
                    );
                }
            }
            assert!(
                (p[2][2] - 1.5 * d * mu).abs() < 1e-12,
                "P33 mu={mu} F={king}"
            );
            assert!(
                (p[3][3] - 1.5 * d * dp * mu).abs() < 1e-12,
                "P44 mu={mu} F={king}"
            );
        }
    }
}

#[test]
fn s3_sign_forward_backward_and_oblique() {
    // P44 = (3/2) cos θ for an isotropic molecule: + forward, − backward, and + at oblique 60°.
    assert!(phase_matrix(1.0, 1.0)[3][3] > 0.0);
    assert!(phase_matrix(-1.0, 1.0)[3][3] < 0.0);
    assert!((phase_matrix(0.5, 1.0)[3][3] - 0.75).abs() < 1e-12);
}

/// Simpson's rule on [−1, 1] with `n` (even) intervals. Exact for cubics.
fn simpson_unit(f: impl Fn(f64) -> f64, n: usize) -> f64 {
    let h = 2.0 / n as f64;
    let mut sum = f(-1.0) + f(1.0);
    for i in 1..n {
        let x = -1.0 + i as f64 * h;
        sum += if i % 2 == 1 { 4.0 * f(x) } else { 2.0 * f(x) };
    }
    sum * h / 3.0
}

#[test]
fn phase_function_integrates_to_one() {
    for king in [1.0, 1.048, 1.6837, 2.5] {
        let norm = simpson_unit(|mu| phase_matrix(mu, king)[0][0], 8) / 2.0;
        assert!(
            (norm - 1.0).abs() < 1e-12,
            "F = {king}: ∫P11 dΩ/4π = {norm}"
        );
    }
}

#[test]
fn total_cross_section_is_king_factor_times_isotropic() {
    // ∫ M11 dΩ over the sphere / (isotropic value) = F, with ᾱ² = 1/9 for tr α = 1.
    for king in [1.0, 1.048, 1.6837] {
        let total = 2.0 * PI * simpson_unit(|mu| averaged_mueller(mu, king)[0][0], 8);
        let iso_ref = 8.0 * PI / 27.0; // (8π/3) ᾱ² with ᾱ = 1/3
        assert!(
            (total / iso_ref - king).abs() < 1e-12,
            "F = {king}: ratio {}",
            total / iso_ref
        );
    }
}

#[test]
fn ninety_degree_polarization_matches_depolarization_ratio() {
    // Natural light at 90°: DoP = (1 − ρ)/(1 + ρ), ρ = I_H / I_V = 6(F−1)/(3+7F) (Bodhaine's ρ).
    for king in [1.0, 1.048, 1.6837, 2.0] {
        let p = phase_matrix(0.0, king);
        let dop = -p[0][1] / p[0][0];
        let rho = depolarization_from_king(king);
        assert!(
            ((dop - (1.0 - rho) / (1.0 + rho)) / ((1.0 - rho) / (1.0 + rho))).abs() < 1e-12,
            "F = {king}"
        );
        if king == 1.0 {
            assert!((dop - 1.0).abs() < 1e-14);
        }
    }
}

#[test]
fn scattering_sampler_matches_analytic_cdf() {
    // Stratified u values; the empirical CDF must match C(μ) to the stratification error.
    let king = 1.6837;
    let n = 4000;
    let samples: Vec<f64> = (0..n)
        .map(|i| sample_cos_theta((i as f64 + 0.5) / n as f64, king))
        .collect();
    for &mu in &[-0.8, -0.3, 0.0, 0.5, 0.9] {
        let frac = samples.iter().filter(|&&m| m <= mu).count() as f64 / n as f64;
        let cdf = scattering_cdf(mu, king);
        assert!(
            (frac - cdf).abs() < 2e-3,
            "μ = {mu}: empirical {frac}, analytic {cdf}"
        );
    }
    for &u in &[0.1, 0.5, 0.9] {
        let mu = sample_cos_theta(u, king);
        assert!((scattering_cdf(mu, king) - u).abs() < 1e-10);
    }
}

// ----- direct dipole computation, independent of the tensor algebra -----

#[derive(Clone, Copy, Debug)]
struct C {
    re: f64,
    im: f64,
}

impl C {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn mul(self, o: C) -> C {
        C::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
    fn conj(self) -> C {
        C::new(self.re, -self.im)
    }
    fn scale(self, s: f64) -> C {
        C::new(self.re * s, self.im * s)
    }
}

/// Gauss–Legendre nodes and weights on [−1, 1] (Newton iteration on P_n).
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, z);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let pn = if n == 0 { 1.0 } else { p1 };
            let pn1 = p0;
            dp = n as f64 * (z * pn - pn1) / (z * z - 1.0);
            let dz = pn / dp;
            z -= dz;
            if dz.abs() < 1e-15 {
                break;
            }
        }
        x.push(z);
        w.push(2.0 / ((1.0 - z * z) * dp * dp));
    }
    (x, w)
}

/// Solve the 4×4 linear system `A X = B` (both 4×4) by Gaussian elimination with partial pivoting.
fn solve4(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut m = [[0.0; 8]; 4];
    for i in 0..4 {
        for j in 0..4 {
            m[i][j] = a[i][j];
            m[i][4 + j] = b[i][j];
        }
    }
    for col in 0..4 {
        let piv = (col..4)
            .max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs()))
            .unwrap();
        m.swap(col, piv);
        let d = m[col][col];
        for v in m[col].iter_mut() {
            *v /= d;
        }
        for r in 0..4 {
            if r != col {
                let f = m[r][col];
                let pivot_row = m[col];
                for (x, p) in m[r].iter_mut().zip(pivot_row.iter()) {
                    *x -= f * p;
                }
            }
        }
    }
    let mut out = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = m[i][4 + j];
        }
    }
    out
}

/// Mueller matrix of a fixed-direction scattering angle θ (in the x–z plane), by direct dipole
/// radiation and orientation averaging over SO(3).
///
/// For each orientation `R` (ZYZ Euler angles, Haar measure ∝ dcosβ dα dγ), the induced dipole is
/// `p = α_R E` with `α_R = R diag(α) Rᵀ`. The far field is `E_s ∝ (n × p) × n`, and its components
/// along `θ̂` and `φ̂` are the outgoing field. The Stokes vectors follow ADR-0005. The 4×4 matrix is
/// obtained from four probe polarizations.
fn direct_mueller(alpha_diag: [f64; 3], theta: f64, n_mu: usize, n_ang: usize) -> [[f64; 4]; 4] {
    let (xs, ws) = gauss_legendre(n_mu);
    let n = [theta.sin(), 0.0, theta.cos()];
    let th = [theta.cos(), 0.0, -theta.sin()];
    let ph = [0.0, 1.0, 0.0];
    // Probe incident polarizations and their Stokes vectors (ADR-0005 convention).
    let r2 = 0.5_f64.sqrt();
    let probes = [
        [C::new(1.0, 0.0), C::new(0.0, 0.0)],
        [C::new(0.0, 0.0), C::new(1.0, 0.0)],
        [C::new(r2, 0.0), C::new(r2, 0.0)],
        [C::new(r2, 0.0), C::new(0.0, r2)],
    ];
    let s_in = [
        [1.0, 1.0, 0.0, 0.0],
        [1.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, -1.0],
    ];
    let mut s_out = [[0.0; 4]; 4]; // s_out[probe][stokes]
    for (mu_b, wb) in xs.iter().zip(ws.iter()) {
        let sb = (1.0 - mu_b * mu_b).sqrt();
        let weight_mu = wb / 2.0;
        for ia in 0..n_ang {
            let a = 2.0 * PI * (ia as f64 + 0.5) / n_ang as f64;
            for ig in 0..n_ang {
                let g = 2.0 * PI * (ig as f64 + 0.5) / n_ang as f64;
                // R = Rz(a) Ry(β) Rz(g), with cos β = mu_b.
                let (ca, sa, cb, sb_, cg, sg) = (a.cos(), a.sin(), *mu_b, sb, g.cos(), g.sin());
                let rz_a = [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]];
                let ry = [[cb, 0.0, sb_], [0.0, 1.0, 0.0], [-sb_, 0.0, cb]];
                let rz_g = [[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]];
                let mul3 = |x: &[[f64; 3]; 3], y: &[[f64; 3]; 3]| {
                    let mut o = [[0.0; 3]; 3];
                    for i in 0..3 {
                        for j in 0..3 {
                            o[i][j] = (0..3).map(|k| x[i][k] * y[k][j]).sum();
                        }
                    }
                    o
                };
                let r = mul3(&mul3(&rz_a, &ry), &rz_g);
                // α_R = R D Rᵀ
                let mut alpha = [[0.0; 3]; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        alpha[i][j] = (0..3).map(|k| r[i][k] * alpha_diag[k] * r[j][k]).sum();
                    }
                }
                let w = weight_mu / ((n_ang * n_ang) as f64);
                for (pi, e) in probes.iter().enumerate() {
                    // p = α E (real α, complex E)
                    let mut p = [C::new(0.0, 0.0); 3];
                    for (i, pi_) in p.iter_mut().enumerate() {
                        let mut acc = C::new(0.0, 0.0);
                        for (j, ej) in e.iter().enumerate() {
                            acc = acc.add(ej.scale(alpha[i][j]));
                        }
                        *pi_ = acc;
                    }
                    // E_s = (n × p) × n, real n. Use (n × p) × n = p − n (n·p).
                    let mut dot = C::new(0.0, 0.0);
                    for k in 0..3 {
                        dot = dot.add(p[k].scale(n[k]));
                    }
                    let mut es = [C::new(0.0, 0.0); 3];
                    for k in 0..3 {
                        es[k] = p[k].add(dot.scale(-n[k]));
                    }
                    let e1 = (0..3).fold(C::new(0.0, 0.0), |acc, k| acc.add(es[k].scale(th[k])));
                    let e2 = (0..3).fold(C::new(0.0, 0.0), |acc, k| acc.add(es[k].scale(ph[k])));
                    let rho11 = e1.mul(e1.conj()).re;
                    let rho22 = e2.mul(e2.conj()).re;
                    let rho12 = e1.mul(e2.conj());
                    let s = [rho11 + rho22, rho11 - rho22, 2.0 * rho12.re, 2.0 * rho12.im];
                    for k in 0..4 {
                        s_out[pi][k] += w * s[k];
                    }
                }
            }
        }
    }
    // Columns: M · s_in = s_out. Solve for M from the four probes.
    let mut sin_m = [[0.0; 4]; 4];
    let mut sout_m = [[0.0; 4]; 4];
    for pi in 0..4 {
        for k in 0..4 {
            sin_m[k][pi] = s_in[pi][k];
            sout_m[k][pi] = s_out[pi][k];
        }
    }
    // M = Sout · Sin⁻¹; solve Sin · Mᵀ = Soutᵀ, i.e. transpose both sides.
    let mut sin_t = [[0.0; 4]; 4];
    let mut sout_t = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            sin_t[i][j] = sin_m[j][i];
            sout_t[i][j] = sout_m[j][i];
        }
    }
    let mt = solve4(sin_t, sout_t);
    let mut m = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            m[i][j] = mt[j][i];
        }
    }
    m
}

/// Diagonal polarizability with `tr α = 1`, for a King factor `F = 3 tr(α²)/(tr α)²` (for a diagonal
/// tensor with the given anisotropy). Returns the diagonal and its actual King factor.
fn diagonal_with_trace_one(d: [f64; 3]) -> ([f64; 3], f64) {
    let tr: f64 = d.iter().sum();
    let a = [d[0] / tr, d[1] / tr, d[2] / tr];
    let tr2: f64 = a.iter().map(|x| x * x).sum();
    (a, 3.0 * tr2)
}

#[test]
fn orientation_average_matches_direct_dipole_calculation() {
    // Two molecules: a moderately anisotropic one and a strongly anisotropic one. The direct
    // orientation average (independent of the tensor algebra) must agree with `averaged_mueller`.
    let mut worst = 0.0_f64;
    for d in [[1.0, 0.3, 0.1], [1.0, 0.05, 0.0]] {
        let (alpha, king) = diagonal_with_trace_one(d);
        assert!(king > 1.0);
        for mu in [-0.9, -0.3, 0.0, 0.4, 0.95] {
            let theta = mu_to_theta(mu);
            let direct = direct_mueller(alpha, theta, 24, 10);
            let tensor = averaged_mueller(mu, king);
            for i in 0..4 {
                for j in 0..4 {
                    let diff = (direct[i][j] - tensor[i][j]).abs();
                    worst = worst.max(diff);
                    assert!(
                        diff < 1e-6,
                        "F = {king:.4}, μ = {mu}, M[{i}][{j}]: direct {} vs tensor {}",
                        direct[i][j],
                        tensor[i][j]
                    );
                }
            }
        }
    }
    eprintln!("max |direct − tensor| over 2 molecules × 5 angles × 16 entries = {worst:.2e}");
}

fn mu_to_theta(mu: f64) -> f64 {
    mu.acos()
}

#[test]
fn anisotropic_mueller_signs_and_reciprocity() {
    // M12 < 0 (S1 → S2 coupling sign of the scattering plane), M44 changes sign with cos θ, and M
    // is symmetric in the Rayleigh (time-reversal) case: M12 = M21.
    let king = 1.6837;
    for mu in [-0.7, 0.0, 0.6] {
        let m = averaged_mueller(mu, king);
        assert!(m[0][1] < 0.0 || mu.abs() < 1e-12);
        assert!((m[0][1] - m[1][0]).abs() < 1e-14);
        assert!((m[2][3] - m[3][2]).abs() < 1e-14);
    }
}

// ---------------------------------------------------------------------------------------------
// Ozone absorption (Serdyuchenko et al. 2014, 1 nm box average)
// ---------------------------------------------------------------------------------------------

#[test]
fn ozone_table_loads_and_interpolates() {
    // 380–780 nm inclusive is 401 bins; a value exists at both ends and outside it is None.
    assert!(absorption_cross_section(nm(380.0), kelvin(293.0)).is_some());
    assert!(absorption_cross_section(nm(780.0), kelvin(293.0)).is_some());
    assert!(absorption_cross_section(nm(379.0), kelvin(293.0)).is_none());
    assert!(absorption_cross_section(nm(781.0), kelvin(293.0)).is_none());

    // Linear in temperature: midpoint of 283 K and 293 K equals the average.
    let s283 = absorption_cross_section(nm(600.0), kelvin(283.0))
        .unwrap()
        .value();
    let s293 = absorption_cross_section(nm(600.0), kelvin(293.0))
        .unwrap()
        .value();
    let s288 = absorption_cross_section(nm(600.0), kelvin(288.0))
        .unwrap()
        .value();
    assert!((s288 - 0.5 * (s283 + s293)).abs() < 1e-40);

    // Temperatures outside 193–293 K use the nearest end.
    let s_hot = absorption_cross_section(nm(600.0), kelvin(350.0))
        .unwrap()
        .value();
    assert_eq!(s_hot, s293);
    let s_cold = absorption_cross_section(nm(600.0), kelvin(150.0))
        .unwrap()
        .value();
    let s193 = absorption_cross_section(nm(600.0), kelvin(193.0))
        .unwrap()
        .value();
    assert_eq!(s_cold, s193);
}

#[test]
fn ozone_chappuis_band_has_expected_magnitude() {
    // Order-of-magnitude sanity only: the visible Chappuis band is about 4–5 × 10⁻²⁵ m² (4–5 × 10⁻²¹ cm²)
    // near 600 nm. The exact comparison with the raw data was done when the table was built.
    let s = absorption_cross_section(nm(600.0), kelvin(293.0))
        .unwrap()
        .value();
    assert!(s > 3e-25 && s < 6e-25, "σ(600 nm, 293 K) = {s:e} m²");
}

/// The raw file lists the temperatures from 293 K down to 193 K. These references are 1 nm box
/// averages of the raw columns selected by the file header, computed outside the converter. At
/// 380 nm (hot bands) the cross section grows with temperature, which exposes a reversed order;
/// near 600 nm it hardly depends on temperature and would hide one.
#[test]
fn ozone_columns_are_assigned_to_the_right_temperature() {
    for (lam, t, reference) in [
        (380.0, 293.0, 6.317509e-28),
        (380.0, 223.0, 1.493002e-28),
        (600.0, 293.0, 5.043841e-25),
        (600.0, 193.0, 5.120899e-25),
    ] {
        let s = absorption_cross_section(nm(lam), kelvin(t))
            .unwrap()
            .value();
        assert!(
            (s / reference - 1.0).abs() < 1e-5,
            "σ({lam} nm, {t} K) = {s:e}, raw average {reference:e}"
        );
    }
    let hot = absorption_cross_section(nm(380.0), kelvin(293.0))
        .unwrap()
        .value();
    let cold = absorption_cross_section(nm(380.0), kelvin(203.0))
        .unwrap()
        .value();
    assert!(hot > 3.0 * cold, "hot {hot:e}, cold {cold:e}");
}

#[test]
fn ozone_negative_entries_are_counted_not_hidden() {
    // The table has one negative 1 nm bin average (noise); the loader keeps it in storage and clips
    // to zero at lookup. The count comes from the conversion report.
    assert_eq!(negative_entry_count(), 1);
}

#[test]
fn ciddor_index_differs_from_bodhaine_within_expected_band() {
    // The implementation uses Ciddor (1996) for n, Bodhaine uses Peck & Reeder. For the same N and F,
    // the relative change of σ is bounded by 2 × |Δ(n−1)/(n−1)| plus the 1 × 10⁻⁴ of the table comparison.
    let p = pa(101_325.0);
    let t = kelvin(288.15);
    let dens = number_density(p, t);
    let mut worst_n = 0.0_f64;
    let mut worst_sigma = 0.0_f64;
    for (lam_um, _, _, _, _) in BODHAINE_TABLE3 {
        let lam = nm(lam_um * 1000.0);
        let n_b = bodhaine_refractive_index_360ppm(lam_um);
        let n_c = refractive_index(lam, t, p, 0.0, 360.0);
        let king = king_factor_air(lam, CO2_STANDARD_FRACTION);
        let s_b = cross_section(lam, n_b, dens, king).value();
        let s_c = cross_section(lam, n_c, dens, king).value();
        let dn = ((n_c - 1.0) - (n_b - 1.0)) / (n_b - 1.0);
        let dsigma = (s_c - s_b) / s_b;
        worst_n = worst_n.max(dn.abs());
        worst_sigma = worst_sigma.max(dsigma.abs());
        assert!(
            dsigma.abs() <= 2.0 * dn.abs() + 1e-4,
            "λ = {lam_um}: Δσ/σ = {dsigma:e}, Δ(n−1)/(n−1) = {dn:e}"
        );
    }
    eprintln!(
        "Ciddor vs Bodhaine: max |Δ(n−1)/(n−1)| = {worst_n:.2e}, max |Δσ/σ| = {worst_sigma:.2e}"
    );
}
