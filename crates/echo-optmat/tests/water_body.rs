//! Tests for the water-body BRDF and its Monte Carlo (`echo_optmat::ocean::water_body`).
//!
//! Independent references:
//! - Phase shape: `echo_optmat::molecular::phase::phase_matrix` (King factor, Bodhaine-type
//!   Rayleigh matrix) with the King factor whose depolarisation is δ.
//! - Scattering coefficient: numerical integral of β(Θ) over the sphere.
//! - Reciprocity: f(sun, view) = f(view, sun), checked numerically (not assumed).
//! - Single-scattering Monte Carlo (`max_scatter = 1`) against the analytic hemispherical integral.
//! - Power budget: escape + absorption + unresolved + surface reflection = 1 (exact bookkeeping).
//!
//! Terms: (none in coverage yet)

use core::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::units::Length;
use echo_optmat::fresnel::ComplexIor;
use echo_optmat::molecular::depolarization::depolarization_from_king;
use echo_optmat::molecular::phase::phase_matrix;
use echo_optmat::ocean::water_body::{WaterBody, gamma, scattering_coefficient, volume_scattering};
use echo_optmat::ocean::water_scattering::DEPOLARISATION_RATIO;

fn view(theta: f64, phi: f64) -> Vec3<f64> {
    Vec3::new(
        theta.sin() * phi.cos(),
        theta.sin() * phi.sin(),
        theta.cos(),
    )
}

#[test]
fn phase_shape_matches_the_king_phase_matrix_of_the_same_depolarisation() {
    let delta = DEPOLARISATION_RATIO;
    // King factor F with depolarisation δ: F = (6 + 3δ)/(6 − 7δ).
    let king = (6.0 + 3.0 * delta) / (6.0 - 7.0 * delta);
    assert!((depolarization_from_king(king) - delta).abs() < 1e-12);
    let g = gamma(delta);
    // The molecular P11 is normalised to ∫ P11 dΩ/(4π) = 1, so P11 = (1 + γμ²)/(1 + γ/3).
    let mut worst = 0.0f64;
    for k in 0..=20 {
        let mu = -1.0 + 2.0 * k as f64 / 20.0;
        let p11 = phase_matrix(mu, king)[0][0];
        let expect = (1.0 + g * mu * mu) / (1.0 + g / 3.0);
        worst = worst.max(((p11 - expect) / expect).abs());
    }
    println!("PHASE max rel diff vs King P11 = {worst:.3e}");
    assert!(worst < 1e-10, "max rel diff {worst}");
}

#[test]
fn scattering_coefficient_equals_the_sphere_integral_of_beta() {
    let delta = DEPOLARISATION_RATIO;
    let beta90 = 1.0e-4;
    // b = 2π ∫_{-1}^{1} β(μ) dμ by midpoint rule.
    let n = 20_000;
    let mut s = 0.0;
    for k in 0..n {
        let mu = -1.0 + 2.0 * (k as f64 + 0.5) / n as f64;
        s += volume_scattering(beta90, mu, delta) * (2.0 / n as f64);
    }
    let b_num = 2.0 * PI * s;
    let b_formula = scattering_coefficient(beta90, delta);
    assert!(
        (b_num - b_formula).abs() / b_formula < 1e-9,
        "{b_num} vs {b_formula}"
    );
    // The Cabannes/King distinction is reported, not tested here.
    let king = (6.0 + 3.0 * delta) / (6.0 - 7.0 * delta);
    let cabannes = (6.0 + 6.0 * delta) / (6.0 - 7.0 * delta);
    println!(
        "FACTORS King = {king:.6}, Cabannes = {cabannes:.6}, ratio = {:.5}",
        cabannes / king
    );
}

#[test]
fn single_scatter_brdf_is_reciprocal() {
    let body = WaterBody::from_parts(
        1.0e-4,
        0.02,
        ComplexIor::new(1.334, 1e-9),
        DEPOLARISATION_RATIO,
    );
    // Sun at (θ_s, 0), view at (θ_v, φ). Swapped: sun at (θ_v, 0), view at (θ_s, −φ).
    let cases = [
        (0.5, 0.3, 1.0),
        (0.2, 1.1, 2.0),
        (1.1, 0.2, 2.5),
        (0.9, 1.3, 0.4),
    ];
    for &(ts, tv, phi) in &cases {
        let f1 = body
            .single_scatter_brdf(ts, view(tv, phi))
            .expect("f(sun, view)");
        let f2 = body
            .single_scatter_brdf(tv, view(ts, -phi))
            .expect("f(view, sun)");
        let rel = (f1 - f2).abs() / f1;
        println!("RECIP ts={ts} tv={tv} phi={phi}: f={f1:.6e}, swapped={f2:.6e}, rel={rel:.3e}");
        assert!(rel < 1e-10, "rel {rel}");
    }
}

#[test]
fn single_scatter_monte_carlo_matches_the_analytic_hemispherical_integral() {
    let body = WaterBody::pure_water(Length::new(550e-9), 20.0).expect("water at 550 nm");
    let sun = 30f64.to_radians();
    let analytic = body.single_scatter_albedo(sun, 400, 64);
    let mc = body.monte_carlo(sun, 400_000, 17, Some(1), None, 100);
    let rel = (mc.escaped - analytic).abs() / analytic;
    println!(
        "SINGLE_MC analytic = {analytic:.6e}, MC = {:.6e}, rel diff = {rel:.3e}",
        mc.escaped
    );
    assert!(rel < 0.03, "MC {} vs analytic {analytic}", mc.escaped);
}

#[test]
fn power_budget_closes_with_absorption_and_with_a_reflecting_bottom() {
    let delta = DEPOLARISATION_RATIO;
    // Absorbing semi-infinite water at 450 nm.
    let body = WaterBody::pure_water(Length::new(450e-9), 20.0).expect("water at 450 nm");
    let sun = 30f64.to_radians();
    let r_in = echo_optmat::fresnel::energy(ComplexIor::real(1.0), body.index(), sun).reflectance();
    let mc = body.monte_carlo(sun, 100_000, 3, None, None, 2_000);
    let total = mc.escaped + mc.absorbed + mc.unresolved + r_in;
    println!(
        "BUDGET 450 nm: escaped={:.6}, absorbed={:.6}, unresolved={:.3e}, R_in={r_in:.6}, sum={total:.12}",
        mc.escaped, mc.absorbed, mc.unresolved
    );
    assert!((total - 1.0).abs() < 1e-9, "sum {total}");

    // a = 0 with a perfectly reflecting bottom: no absorption, the escape must approach 1 - R_in.
    let lossless = WaterBody::from_parts(body.beta90(), 0.0, body.index(), delta);
    // Optical thickness c·D = 20 (large), bottom perfectly reflecting.
    let depth = 20.0 / lossless.c();
    let mc0 = lossless.monte_carlo(sun, 50_000, 5, None, Some(depth), 400_000);
    let total0 = mc0.escaped + mc0.absorbed + mc0.unresolved + r_in;
    println!(
        "LOSSLESS a=0, c*D=20, bottom mirror: escaped+R_in={:.6}, absorbed={:.3e}, unresolved={:.3e}, sum={total0:.12}",
        mc0.escaped + r_in,
        mc0.absorbed,
        mc0.unresolved
    );
    assert!((total0 - 1.0).abs() < 1e-9, "sum {total0}");
    assert!(mc0.absorbed < 1e-12);
    assert!(mc0.escaped + r_in > 0.98, "escape {}", mc0.escaped + r_in);
}

#[test]
fn multiple_scattering_factor_at_400_to_650_nm_is_reported() {
    let sun = 30f64.to_radians();
    for &nm in &[400.0, 450.0, 500.0, 550.0, 600.0, 650.0] {
        let body = WaterBody::pure_water(Length::new(nm * 1e-9), 20.0).expect("water");
        let analytic = body.single_scatter_albedo(sun, 400, 64);
        let mc = body.monte_carlo(sun, 200_000, 11, None, None, 2_000);
        let ratio = mc.escaped / analytic;
        println!(
            "MULTI {nm} nm: omega={:.4}, single={analytic:.6e}, MC={:.6e}, MC/single={ratio:.4}, unresolved={:.2e}",
            body.albedo(),
            mc.escaped,
            mc.unresolved
        );
        assert!(ratio.is_finite() && ratio > 0.0);
    }
}

/// Reads the NOAA quiet-Sun irradiance (W m^-2 nm^-1) from the repository data file.
fn quiet_sun() -> Vec<(f64, f64)> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/optics/solar/noaa_nnlssi1_v03_quiet_sun_360_830nm_1nm.csv"
    );
    let text = std::fs::read_to_string(path).expect("solar csv");
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("lambda"))
        .filter_map(|l| {
            let f: Vec<f64> = l.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (f.len() == 4).then(|| (f[1], f[3]))
        })
        .collect()
}

#[test]
fn sea_colour_diffuse_vertical_view_sun_30_degrees_cie_xy() {
    // Single-scattering radiance L(λ) = f(λ) E_sun(λ) cosθ_i for a vertical view (diffuse part only).
    use echo_core::spectral::cie1931_2deg;
    let cmf = cie1931_2deg();
    let sun = 30f64.to_radians();
    let solar = quiet_sun();
    let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
    let mut lam = 380.0;
    while lam <= 780.0 {
        let body = WaterBody::pure_water(Length::new(lam * 1e-9), 20.0).expect("water");
        let f = body
            .single_scatter_brdf(sun, Vec3::new(0.0, 0.0, 1.0))
            .expect("brdf");
        // Mean irradiance over the 10 nm bin [lam - 5, lam + 5).
        let bin: Vec<f64> = solar
            .iter()
            .filter(|(l, _)| *l >= lam - 5.0 && *l < lam + 5.0)
            .map(|(_, e)| *e)
            .collect();
        let e = bin.iter().sum::<f64>() / bin.len().max(1) as f64;
        let l = f * e * sun.cos();
        let c = cmf.eval(Length::new(lam * 1e-9));
        x += c[0] * l * 10.0;
        y += c[1] * l * 10.0;
        z += c[2] * l * 10.0;
        lam += 10.0;
    }
    let sum = x + y + z;
    println!(
        "COLOUR CIE xy = ({:.4}, {:.4}), XYZ = ({x:.4e}, {y:.4e}, {z:.4e})",
        x / sum,
        y / sum
    );
    assert!(sum > 0.0);
    assert!(z > y * 0.0 && (x / sum) < 0.30, "not bluish: x {}", x / sum);
}

#[test]
fn scattering_coefficient_values_at_450_and_550_nm() {
    for &nm in &[450.0, 550.0] {
        let body = WaterBody::pure_water(Length::new(nm * 1e-9), 20.0).expect("water");
        println!(
            "B_VALUE {nm} nm: beta90 = {:.6e}, b = {:.6e} m^-1, a = {:.6e}",
            body.beta90(),
            body.b(),
            body.c() - body.b()
        );
        assert!(body.b() > 0.0);
    }
}
