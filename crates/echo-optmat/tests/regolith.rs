//! Tests for the Hapke regolith model (`echo_optmat::regolith`) and the lunar disk.
//!
//! Reference values do not depend on the implementation under test:
//! - the smooth single-scattering limit is the Lommel–Seeliger closed form, written here;
//! - the Lambert-sphere phase integral is the closed form `(2/3)((pi-g) cos g + sin g)`;
//! - the rough-surface BRDF is compared with the ISIS `Hapke.cpp` formula (CC0-1.0,
//!   USGS ISIS3), evaluated by an independent Python transcription (values below);
//! - the ROLO reference is Kieffer & Stone (2005) Table 4 (version 311g), read from
//!   `data/optics/regolith/rolo_311g_table4.toml`;
//! - the Lane & Irvine (1973) photometry is an independent data set (`lane_irvine_1973_phase.toml`);
//! - the closed-form disk integral is Hapke's (2012) full-disk formula as printed in the
//!   thesis of Ciarniello (arXiv:1503.08172 is the source of the printed form, D/tl/thesis.txt).
//!
//! The default Moon parameters are echo's fit to ROLO, so the ROLO comparisons check the
//! fit (not an independent validation). Lane & Irvine is the independent check.
//!
//! Terms: PH-18-053, PH-08-008

use std::f64::consts::PI;
use std::path::PathBuf;

use echo_core::units::Length;
use echo_optmat::regolith::{
    HapkeParams, MoonParamsFile, RoloHapkeTable, RoloLunarModel, brdf, disk_integral,
    magnitude_difference, opposition_term, particle_phase, phase_function,
};

const N_MU: usize = 400;
const N_PHI: usize = 800;
/// ROLO validity range (Kieffer & Stone 2005, Sec. 3.3.1).
const ROLO_GRID_DEG: [f64; 17] = [
    2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 97.0,
];

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/regolith")
}

fn read_toml(name: &str) -> toml::Table {
    let text = std::fs::read_to_string(data_dir().join(name)).expect("data file");
    text.parse::<toml::Table>().expect("valid TOML")
}

fn rolo_table() -> RoloHapkeTable {
    RoloHapkeTable::load().expect("hapke_moon_rolo.toml")
}

fn rolo_model() -> RoloLunarModel {
    RoloLunarModel::load().expect("rolo_311g_table4.toml")
}

/// Default Moon parameters at wavelength `nm` (ROLO fit).
fn moon_at(nm: f64) -> HapkeParams {
    rolo_table()
        .params_at(Length::new(nm * 1.0e-9))
        .expect("in range")
}

/// Band index of the ROLO table closest to `nm`.
fn band_index(nm: f64) -> usize {
    let wl = rolo_model().wavelengths_nm().to_vec();
    (0..wl.len())
        .min_by(|&a, &b| (wl[a] - nm).abs().total_cmp(&(wl[b] - nm).abs()))
        .unwrap()
}

/// Literature set of Helfenstein & Veverka (1987), Table 1 (visual, disk-integrated).
fn hv1987() -> HapkeParams {
    MoonParamsFile::from_toml_str(
        &std::fs::read_to_string(data_dir().join("hapke_moon_hv1987.toml")).unwrap(),
    )
    .unwrap()
    .disk_integrated
    .params()
    .unwrap()
}

fn smooth(p: HapkeParams) -> HapkeParams {
    HapkeParams {
        theta_bar: 0.0,
        ..p
    }
}

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// Smooth limit: `w -> 0` with `S(0) = 0` (no opposition) gives
/// `f_r = w P(g) / (4 pi (mu0 + mu))`, the Lommel–Seeliger single-scattering form.
///
/// Terms: PH-08-008
#[test]
fn smooth_single_scattering_is_lommel_seeliger() {
    let p = HapkeParams {
        w: 1.0e-6,
        h: 0.07,
        s0: 0.0,
        b: 0.29,
        c: 0.39,
        theta_bar: 0.0,
    };
    for &(i, e, g) in &[
        (0.3f64, 0.5f64, 0.8f64),
        (1.0, 0.2, 0.3),
        (0.6, 0.6, 2.0),
        (1.3, 0.1, 2.9),
    ] {
        let closed = p.w * particle_phase(p.b, p.c, g) / (4.0 * PI * (i.cos() + e.cos()));
        let got = brdf(&p, i, e, g);
        assert!(
            rel(got, closed) < 1e-5,
            "i={i} e={e} g={g}: {got} vs {closed}"
        );
    }
}

/// Roughness tends to zero: the rough branch reproduces the smooth formula.
///
/// Terms: PH-18-053
#[test]
fn rough_branch_tends_to_smooth() {
    let p = moon_at(553.8);
    for &(i, e, g) in &[(0.5f64, 0.4f64, 0.6f64), (1.1, 0.3, 1.7)] {
        let s = brdf(&smooth(p), i, e, g);
        for th in [1.0e-5f64, 1.0e-7] {
            let r = brdf(&HapkeParams { theta_bar: th, ..p }, i, e, g);
            assert!(rel(r, s) < 1.0e-9, "theta={th}: {r} vs {s}");
        }
    }
}

/// Reciprocity `f(i, e, g) = f(e, i, g)` with macroscopic roughness, at the table
/// wavelengths and at interpolated wavelengths.
///
/// Terms: PH-08-008, PH-18-053
#[test]
fn reciprocity_holds_with_roughness() {
    let pts = [
        (0.3f64, 0.5f64, 0.8f64),
        (0.2, 1.0, 0.3),
        (0.9, 0.4, 2.2),
        (0.7, 1.3, 1.1),
        (1.2, 0.1, 2.5),
    ];
    let mut worst = 0.0f64;
    for nm in [350.0f64, 420.0, 553.8, 611.0, 700.0, 872.6] {
        let p = moon_at(nm);
        for &(i, e, g) in &pts {
            worst = worst.max(rel(brdf(&p, i, e, g), brdf(&p, e, i, g)));
        }
    }
    println!("reciprocity worst relative difference: {worst:.3e}");
    assert!(worst < 1.0e-10, "worst relative difference {worst:e}");
}

/// The interpolated parameters keep `f_r >= 0` and finite values, and reciprocity holds at
/// wavelengths between the table nodes.
///
/// Terms: PH-18-053
#[test]
fn interpolated_bsdf_is_nonnegative_and_reciprocal() {
    let table = rolo_table();
    let (lo, hi) = table.range_nm();
    let angles = [0.05f64, 0.4, 0.9, 1.3, 1.5];
    let mut worst_rec = 0.0f64;
    let mut count = 0usize;
    let n_lambda = 200;
    for k in 0..=n_lambda {
        let nm = lo + (hi - lo) * k as f64 / n_lambda as f64;
        let p = table.params_at(Length::new(nm * 1.0e-9)).unwrap();
        for &i in &angles {
            for &e in &angles {
                for &g in &[0.0f64, 0.3, 1.0, 2.5] {
                    let f = brdf(&p, i, e, g);
                    assert!(f.is_finite() && f >= 0.0, "nm={nm} i={i} e={e} g={g}: {f}");
                    worst_rec = worst_rec.max(rel(f, brdf(&p, e, i, g)));
                    count += 1;
                }
            }
        }
    }
    println!("interpolated: {count} evaluations, worst reciprocity difference {worst_rec:.3e}");
    assert!(worst_rec < 1.0e-10);
}

/// Values of the ISIS `Hapke.cpp` formula (CC0-1.0), evaluated by an independent Python
/// transcription with the Helfenstein & Veverka (1987) parameters and theta_bar = 20 deg.
/// Angles in radians here (i, e, g), output `f_r` in sr^-1. The g = 0 case with i = e uses
/// `acos` near 1, so the agreement there is about 1e-8. The tolerance is set for that.
///
/// Terms: PH-18-053
#[test]
fn matches_isis_reference_values() {
    let p = hv1987();
    let refs = [
        (0.3f64, 0.5f64, 0.8f64, 1.649995495629e-2f64),
        (1.0, 0.2, 0.3, 2.975844597654e-2),
        (0.9, 0.4, 2.2, 1.056727515234e-2),
        (0.2, 0.1, 0.05, 3.656226996562e-2),
    ];
    for (i, e, g, v) in refs {
        let got = brdf(&p, i, e, g);
        assert!(
            rel(got, v) < 1.0e-7,
            "i={i} e={e} g={g}: {got:.12e} vs ISIS {v:.12e}"
        );
    }
}

/// Outside the lit and visible hemispheres the BRDF is zero, and it stays finite at
/// `e = 0`, `g = 0` and `g = pi`.
///
/// Terms: PH-18-053
#[test]
fn zero_outside_hemispheres_and_finite_at_edges() {
    let p = moon_at(553.8);
    assert_eq!(brdf(&p, 1.6, 0.3, 0.5), 0.0);
    assert_eq!(brdf(&p, 0.3, 1.6, 0.5), 0.0);
    for &(i, e, g) in &[
        (0.5f64, 0.0f64, 0.5f64),
        (0.0, 0.5, 0.5),
        (0.5, 0.5, PI),
        (0.4, 0.4, 0.0),
    ] {
        let v = brdf(&p, i, e, g);
        assert!(v.is_finite() && v >= 0.0, "i={i} e={e} g={g}: {v}");
    }
    assert_eq!(opposition_term(2.0, 0.07, PI), 0.0);
}

/// Hemispherical reflectance `integral f cos e dOmega` over the emission hemisphere is at most 1.
/// Checked for the Moon (553.8 nm, rough) and a smooth `w = 1` case.
///
/// The quadrature runs over the emission cosine and the azimuth, with
/// `cos g = cos i cos e + sin i sin e cos phi`.
///
/// Terms: PH-18-053
#[test]
fn hemispherical_reflectance_is_bounded() {
    let cases = [
        ("Moon 553.8 nm rough", moon_at(553.8)),
        (
            "w = 1 smooth",
            HapkeParams {
                w: 1.0,
                s0: 0.0,
                ..moon_at(553.8)
            },
        ),
    ];
    for (name, p) in cases {
        for deg in [0.0f64, 30.0, 60.0, 80.0] {
            let i = deg.to_radians();
            let (n_e, n_p) = (400usize, 800usize);
            let mut sum = 0.0;
            for k in 0..n_e {
                let mu = (k as f64 + 0.5) / n_e as f64;
                let e = mu.acos();
                let s = (1.0 - mu * mu).sqrt();
                for j in 0..n_p {
                    let phi = (j as f64 + 0.5) * 2.0 * PI / n_p as f64;
                    let cg = (i.cos() * mu + i.sin() * s * phi.cos()).clamp(-1.0, 1.0);
                    sum += brdf(&p, i, e, cg.acos()) * mu;
                }
            }
            let r_h = sum / n_e as f64 * 2.0 * PI / n_p as f64;
            println!("{name}, i = {deg:>4} deg: hemispherical reflectance = {r_h:.6}");
            assert!(r_h <= 1.0 + 1e-6, "{name} i={deg}: {r_h}");
        }
    }
}

/// Lambert-sphere phase integral: the quadrature of `(A/pi) mu0 mu dOmega` equals the closed
/// form `(A/pi) (2/3) ((pi - g) cos g + sin g)`. This checks the quadrature.
///
/// The error is first order in the grid spacing, because the terminator `mu0 = 0` cuts
/// through the cells. At g = 90 deg it is 1.9e-5 (600 x 1200), 6.6e-6 (1200 x 2400) and
/// 2.3e-6 (2400 x 4800). The test uses 1200 x 2400 and a tolerance of 1e-5.
///
/// Terms: PH-18-053
#[test]
fn disk_quadrature_matches_lambert_closed_form() {
    let albedo = 1.0 / PI;
    for &g_deg in &[0.0f64, 30.0, 90.0, 120.0] {
        let g = g_deg.to_radians();
        let q = disk_integral(|_, _, _| albedo, g, 1200, 2400);
        let cf = (2.0 / 3.0) * ((PI - g) * g.cos() + g.sin()) * albedo;
        assert!(
            rel(q, cf) < 1e-5,
            "g={g_deg}: quadrature {q} vs closed {cf}"
        );
    }
}

/// Convergence of the lunar `Phi(0)` in the quadrature resolution.
///
/// Terms: PH-18-053
#[test]
fn disk_quadrature_converges() {
    let p = moon_at(553.8);
    let a = phase_function(&p, 0.0, 200, 400);
    let b = phase_function(&p, 0.0, 400, 800);
    let c = phase_function(&p, 0.0, 800, 1600);
    println!("Phi(0) at 553.8 nm: n=200 {a:.10}, n=400 {b:.10}, n=800 {c:.10}");
    assert!(rel(b, c) < 1e-6);
    assert!(rel(a, c) < 1e-5);
}

/// Full moon: `I/F = pi f_r mu0` at `g = 0` stays nearly flat over the disk (no strong limb
/// darkening). A Lambert disk gives `I/F` proportional to `mu`, so the ratio at `mu = 0.1`
/// would be 0.1.
///
/// Terms: PH-18-053
#[test]
fn full_moon_has_no_strong_limb_darkening() {
    let p = moon_at(553.8);
    let i_f = |mu: f64| {
        let e = mu.acos();
        PI * brdf(&p, e, e, 0.0) * mu
    };
    let ratio = i_f(0.1) / i_f(1.0);
    println!("full moon I/F(mu=0.1)/I/F(mu=1) = {ratio:.4} (Lambert: 0.1)");
    assert!(ratio > 0.9, "ratio {ratio}");
}

/// The ROLO model reproduces the published values of Kieffer & Stone (2005) Table 4 at
/// 553.8 nm. The reference values are computed from the printed coefficients by hand
/// (lead, 2026-12-23), so they check the reading of the table and of Eq. (10).
///
/// Terms: PH-18-053
#[test]
fn rolo_model_matches_reference_values() {
    let m = rolo_model();
    let b = band_index(553.8);
    assert!((m.wavelengths_nm()[b] - 553.8).abs() < 1e-9);
    // The printed values have four decimals, so the tolerance is half a unit in the last place.
    for &(g, v) in &[
        (2.0f64, 0.1289f64),
        (10.0, 0.0885),
        (30.0, 0.0533),
        (60.0, 0.0253),
        (90.0, 0.0102),
    ] {
        let a = m.albedo(b, g);
        assert!((a - v).abs() < 6e-5, "g={g}: {a} vs {v}");
    }
}

/// The fitted Hapke model reproduces the phase dependence of the ROLO disk model in every band on
/// the fit grid (2..97 deg). The absolute level of a band is not compared: the fit replaces it by a
/// smooth curve (`band_scale` in `hapke_moon_rolo.toml`), because Table 4 is before the Apollo
/// adjustment. Both curves are therefore taken relative to 7 deg.
///
/// Terms: PH-18-053
#[test]
fn fitted_model_reproduces_the_rolo_phase_curves() {
    let m = rolo_model();
    let mut last_w = 0.0;
    for (b, &nm) in m.wavelengths_nm().iter().enumerate() {
        let p = moon_at(nm);
        let model = |g: f64| phase_function(&p, g.to_radians(), N_MU, N_PHI);
        let (m7, a7) = (model(7.0), m.albedo(b, 7.0));
        let mut worst = 0.0f64;
        for &g in &ROLO_GRID_DEG {
            worst = worst.max((model(g) / m7 / (m.albedo(b, g) / a7)).ln().abs());
        }
        println!("{nm} nm: max |ln(model/ROLO)| relative to 7 deg = {worst:.4}");
        assert!(worst < 0.06, "{nm} nm: {worst}");
        if (nm - 553.8).abs() < 1e-9 {
            assert!(worst < 0.02, "reference band: {worst}");
        }
        // The regolith reddens smoothly: no band-to-band jumps are left in w.
        assert!(p.w > last_w, "w must increase with wavelength at {nm} nm");
        last_w = p.w;
    }
}

/// Half moon: the ratio `A(90 deg) / A(2 deg)` of the ROLO model is 0.079. The fitted model
/// must reproduce this ratio within 3 %.
///
/// Terms: PH-18-053
#[test]
fn half_moon_ratio_matches_rolo_within_three_percent() {
    let m = rolo_model();
    let b = band_index(553.8);
    let p = moon_at(553.8);
    let rolo_ratio = m.albedo(b, 90.0) / m.albedo(b, 2.0);
    let model_ratio = phase_function(&p, PI / 2.0, N_MU, N_PHI)
        / phase_function(&p, 2.0f64.to_radians(), N_MU, N_PHI);
    println!("A(90)/A(2): ROLO {rolo_ratio:.4}, fitted model {model_ratio:.4}");
    assert!(
        rel(model_ratio, rolo_ratio) < 0.03,
        "{model_ratio} vs {rolo_ratio}"
    );
}

/// Geometric albedo of the fitted Moon at 553.8 nm (`Phi(0)`, with the opposition surge) and
/// the ROLO albedo at 2 deg, compared with the card range 0.12–0.14 (the card's source for this
/// range is not confirmed).
///
/// Terms: PH-18-053
#[test]
fn geometric_albedo_is_reported() {
    let p = moon_at(553.8);
    let phi0 = phase_function(&p, 0.0, N_MU, N_PHI);
    let phi0_no_opp = phase_function(&HapkeParams { s0: 0.0, ..p }, 0.0, N_MU, N_PHI);
    let rolo_a2 = rolo_model().albedo(band_index(553.8), 2.0);
    println!(
        "geometric albedo at 553.8 nm: Phi(0) with opposition {phi0:.5}, without {phi0_no_opp:.5}; ROLO A(2 deg) {rolo_a2:.5}"
    );
    assert!((0.10..=0.16).contains(&phi0), "Phi(0) = {phi0}");
}

/// Lane & Irvine (1973) V-band photometry as an independent check of the ROLO-based model.
/// Their absolute values `p * 10^(-0.4 dm)` (p = 0.113, Table VIII; dm, Table V) are compared
/// with the ROLO albedo at 10–90 deg. The ratio is reported (lead's computation: 0.995–1.126).
///
/// Terms: PH-18-053
#[test]
fn lane_irvine_v_is_compared_with_rolo() {
    let table = read_toml("lane_irvine_1973_phase.toml");
    let bands: Vec<&str> = table["bands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let v = bands.iter().position(|&b| b == "V").unwrap();
    let phase: Vec<f64> = table["phase_deg"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_float().unwrap())
        .collect();
    let rows: Vec<Vec<f64>> = table["delta_mag"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_float().unwrap())
                .collect()
        })
        .collect();
    let p = table["geometric_albedo_p"].as_array().unwrap()[v]
        .as_float()
        .unwrap();
    let m = rolo_model();
    let b = band_index(553.8);
    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
    println!("deg  LI_V_abs  ROLO_A  LI/ROLO");
    for (k, &g) in phase.iter().enumerate() {
        if !(10.0..=90.0).contains(&g) {
            continue;
        }
        let li = p * 10f64.powf(-0.4 * rows[k][v]);
        let r = li / m.albedo(b, g);
        lo = lo.min(r);
        hi = hi.max(r);
        println!("{g:>4.0} {li:>10.5} {:>8.5} {r:>8.4}", m.albedo(b, g));
    }
    println!("LI V / ROLO over 10-90 deg: {lo:.4} to {hi:.4}");
    assert!(lo > 0.9 && hi < 1.2, "{lo}..{hi}");
}

/// Phase curve of the fitted model against Lane & Irvine's V column (Table V), after the LI
/// procedure: a line through 10–40 deg is extrapolated to 0 deg, and the intercept is the
/// surge-free zero. Reported only: the differences are the LI-model mismatch, not a fit error.
///
/// Terms: PH-18-053
#[test]
fn phase_curve_against_lane_irvine_v_is_reported() {
    let table = read_toml("lane_irvine_1973_phase.toml");
    let phase_deg: Vec<f64> = table["phase_deg"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_float().unwrap())
        .collect();
    let bands: Vec<&str> = table["bands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let v_col = bands.iter().position(|&b| b == "V").unwrap();
    let rows: Vec<Vec<f64>> = table["delta_mag"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_float().unwrap())
                .collect()
        })
        .collect();

    let p = moon_at(553.8);
    let phi0 = phase_function(&p, 0.0, N_MU, N_PHI);
    let model: Vec<f64> = phase_deg
        .iter()
        .map(|&d| magnitude_difference(phase_function(&p, d.to_radians(), N_MU, N_PHI), phi0))
        .collect();
    let fit: Vec<usize> = (1..=4).collect();
    let n = fit.len() as f64;
    let sx: f64 = fit.iter().map(|&k| phase_deg[k]).sum();
    let sy: f64 = fit.iter().map(|&k| model[k]).sum();
    let sxx: f64 = fit.iter().map(|&k| phase_deg[k] * phase_deg[k]).sum();
    let sxy: f64 = fit.iter().map(|&k| phase_deg[k] * model[k]).sum();
    let a1 = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    let a0 = (sy - a1 * sx) / n;
    println!("line 10-40 deg: intercept a0 = {a0:.4} mag, slope = {a1:.5} mag/deg");
    println!("deg  LI_V  model(LI-style)  diff");
    let mut worst: f64 = 0.0;
    for (k, &deg) in phase_deg.iter().enumerate().skip(1) {
        let li = rows[k][v_col];
        let b = model[k] - a0;
        worst = worst.max((b - li).abs());
        println!("{deg:>4.0} {li:>5.2} {b:>15.3} {:>+8.3}", b - li);
    }
    println!("worst |model - LI_V| over 10-120 deg = {worst:.3} mag");
    assert!(worst.is_finite());
}

/// The closed form replaces H(mu0) H(mu) by constants before integrating over the disk. At the lunar
/// w the single-scattering part (1 + B) P - 1 is small at large phase, so the total is dominated by
/// the approximated part, and the closed form is 6 % (5 deg) to 16 % (120 deg) above the quadrature.
///
/// Thesis closed form of the full-disk Hapke reflectance (Ciarniello thesis, Eq. 6.1, with
/// `K = 1`, `B_C = 0`, `S = 1`, smooth surface), compared with the quadrature. The printed
/// formula is approximate (H functions replaced by their disk averages), so the ratio is
/// reported, not required to be 1. Its spread over the phase angles shows the approximation.
///
/// The thesis writes the bracket as `[p (1 + B) - 1] omega + 4 r0 (1 - r0)`. This form (and not
/// `[B p] omega`) is the one consistent with its Eq. 3.1.
///
/// Terms: PH-18-053
#[test]
fn thesis_closed_form_is_compared_with_quadrature() {
    let p = smooth(moon_at(553.8));
    let w = p.w;
    let gamma = (1.0 - w).sqrt();
    let r0 = (1.0 - gamma) / (1.0 + gamma);
    let closed = |g: f64| {
        let big_b = opposition_term(p.b0(), p.h, g);
        let pg = particle_phase(p.b, p.c, g);
        // ln cot(g/4); g = 0 is a limit (the product with sin(g/2) tan(g/2) vanishes there).
        let ln_cot = if g < 1e-12 {
            0.0
        } else {
            ((g / 4.0).cos() / (g / 4.0).sin()).ln()
        };
        let brace1 = 1.0 - (g / 2.0).sin() * (g / 2.0).tan() * ln_cot;
        let brace2 = (pg * (1.0 + big_b) - 1.0) * w + 4.0 * r0 * (1.0 - r0);
        // Thesis Eq. 6.1 is this bracket divided by pi; the quadrature Phi is compared without the 1/pi.
        1.0 / 8.0 * brace1 * brace2 + 2.0 / 3.0 * r0 * r0 * (g.sin() + (PI - g) * g.cos())
    };
    println!("deg  quadrature  closed  ratio");
    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
    for &deg in &[5.0f64, 10.0, 30.0, 60.0, 90.0, 120.0] {
        let g = deg.to_radians();
        let q = phase_function(&p, g, N_MU, N_PHI);
        let c = closed(g);
        let ratio = c / q;
        lo = lo.min(ratio);
        hi = hi.max(ratio);
        println!("{deg:>4.0} {q:>10.5} {c:>10.5} {ratio:>7.4}");
    }
    println!("thesis closed form / quadrature: {lo:.4} to {hi:.4}");
    assert!(lo.is_finite() && hi.is_finite());
}

/// Breaking an important factor must change the result (the opposition term): switching it off
/// moves the zero-phase value by a large factor.
///
/// Terms: PH-18-053
#[test]
fn opposition_term_is_essential() {
    let p = moon_at(553.8);
    let with = phase_function(&p, 0.0, N_MU, N_PHI);
    let without = phase_function(&HapkeParams { s0: 0.0, ..p }, 0.0, N_MU, N_PHI);
    println!("Phi(0) with opposition {with:.5}, without {without:.5}");
    assert!(with / without > 1.2);
}

/// Wavelength lookup: linear interpolation between nodes, and an error outside the range
/// (no extrapolation). The range is 350.0–872.6 nm.
///
/// Terms: PH-18-053
#[test]
fn wavelength_lookup_interpolates_and_rejects_outside_range() {
    let t = rolo_table();
    let (lo, hi) = t.range_nm();
    assert!((lo - 350.0).abs() < 1e-9 && (hi - 872.6).abs() < 1e-9);
    assert!(t.params_at(Length::new(lo * 1e-9)).is_ok());
    assert!(t.params_at(Length::new(hi * 1e-9)).is_ok());
    assert!(t.params_at(Length::new(349.9e-9)).is_err());
    assert!(t.params_at(Length::new(872.7e-9)).is_err());
    let a = t.params_at(Length::new(549.1e-9)).unwrap().w;
    let b = t.params_at(Length::new(553.8e-9)).unwrap().w;
    let mid = t.params_at(Length::new(551.45e-9)).unwrap().w;
    assert!((mid - 0.5 * (a + b)).abs() < 1e-12);
}

/// Parameter validation rejects unphysical input.
///
/// Terms: PH-18-053
#[test]
fn validation_rejects_out_of_range() {
    let base = moon_at(553.8);
    assert!(HapkeParams { w: 0.0, ..base }.validated().is_err());
    assert!(HapkeParams { w: 1.2, ..base }.validated().is_err());
    assert!(HapkeParams { h: 0.0, ..base }.validated().is_err());
    assert!(HapkeParams { s0: -0.1, ..base }.validated().is_err());
    assert!(
        HapkeParams {
            theta_bar: PI / 2.0,
            ..base
        }
        .validated()
        .is_err()
    );
    assert!(base.validated().is_ok());
}
