//! Tests for the Hapke regolith model (`echo_optmat::regolith`) and the lunar disk.
//!
//! Reference values do not depend on the implementation under test:
//! - the smooth single-scattering limit is the Lommel–Seeliger closed form, written here;
//! - the Lambert-sphere phase integral is the closed form `(2/3)((pi-g) cos g + sin g)`,
//!   derived from the lit and visible hemisphere integral;
//! - the rough-surface BRDF is compared with the ISIS `Hapke.cpp` formula (CC0-1.0,
//!   USGS ISIS3), evaluated by an independent Python transcription of that code
//!   (values below). Its formulas are the ones written in `regolith/mod.rs`;
//! - the lunar parameters and the Lane & Irvine (1973) photometry are read from the
//!   data files, whose sources are stated there.
//!
//! Terms: PH-18-053, PH-08-008

use std::f64::consts::PI;
use std::path::PathBuf;

use echo_optmat::regolith::{
    HapkeParams, MoonParamsFile, brdf, disk_integral, magnitude_difference, opposition_term,
    particle_phase, phase_function, solve_w_for_phase,
};

const N_MU: usize = 400;
const N_PHI: usize = 800;

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/regolith")
}

fn read_toml(name: &str) -> toml::Table {
    let text = std::fs::read_to_string(data_dir().join(name)).expect("data file");
    text.parse::<toml::Table>().expect("valid TOML")
}

/// Helfenstein & Veverka (1987) Table 1, disk-integrated row, theta_bar = 20 deg.
fn moon() -> HapkeParams {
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
        let mu0 = i.cos();
        let mu = e.cos();
        let closed = p.w * particle_phase(p.b, p.c, g) / (4.0 * PI * (mu0 + mu));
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
    let p = moon();
    for &(i, e, g) in &[(0.5f64, 0.4f64, 0.6f64), (1.1, 0.3, 1.7)] {
        let s = brdf(&smooth(p), i, e, g);
        for th in [1.0e-5f64, 1.0e-7] {
            let r = brdf(&HapkeParams { theta_bar: th, ..p }, i, e, g);
            assert!(rel(r, s) < 1.0e-9, "theta={th}: {r} vs {s}");
        }
    }
}

/// Reciprocity `f(i, e, g) = f(e, i, g)` with macroscopic roughness.
///
/// Terms: PH-08-008, PH-18-053
#[test]
fn reciprocity_holds_with_roughness() {
    let p = moon();
    let pts = [
        (0.3f64, 0.5f64, 0.8f64),
        (0.2, 1.0, 0.3),
        (0.9, 0.4, 2.2),
        (0.7, 1.3, 1.1),
        (1.2, 0.1, 2.5),
    ];
    let mut worst = 0.0f64;
    for &(i, e, g) in &pts {
        let a = brdf(&p, i, e, g);
        let b = brdf(&p, e, i, g);
        worst = worst.max(rel(a, b));
    }
    println!("reciprocity worst relative difference: {worst:.3e}");
    assert!(worst < 1.0e-10, "worst relative difference {worst:e}");
}

/// Values of the ISIS `Hapke.cpp` formula (CC0-1.0), evaluated by an independent
/// Python transcription with the Helfenstein & Veverka (1987) parameters and
/// theta_bar = 20 deg. Angles in radians here (i, e, g), output `f_r` in sr^-1.
///
/// The g = 0 case with i = e uses `acos` near 1, so the ISIS and this implementation agree
/// to about 1e-8 relative there. The tolerance is set for that.
///
/// Terms: PH-18-053
#[test]
fn matches_isis_reference_values() {
    let p = moon();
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
    let p = moon();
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

/// Hemispherical reflectance `integral f cos e dOmega` over the emission hemisphere is
/// at most 1 for the Moon parameters and a smooth `w = 1` case. The quadrature runs over
/// the emission cosine and the azimuth, with `cos g = cos i cos e + sin i sin e cos phi`.
///
/// Terms: PH-18-053
#[test]
fn hemispherical_reflectance_is_bounded() {
    let cases = [
        ("Moon rough 20 deg", moon()),
        (
            "w = 1 smooth",
            HapkeParams {
                w: 1.0,
                s0: 0.0,
                ..moon()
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

/// Lambert-sphere phase integral: the quadrature of `(A/pi) mu0 mu dOmega` equals the
/// closed form `(A/pi) (2/3) ((pi - g) cos g + sin g)`. This checks the quadrature.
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
    let p = moon();
    let a = phase_function(&p, 0.0, 200, 400);
    let b = phase_function(&p, 0.0, 400, 800);
    let c = phase_function(&p, 0.0, 800, 1600);
    println!("Phi(0): n=200 {a:.10}, n=400 {b:.10}, n=800 {c:.10}");
    assert!(rel(b, c) < 1e-6);
    assert!(rel(a, c) < 1e-5);
}

/// Full moon: the radiance factor `I/F = pi f_r mu0` at `g = 0` stays nearly flat over the
/// disk (Hapke, no strong limb darkening), while a Lambert disk gives `I/F` proportional to
/// `mu`, so the ratio at `mu = 0.1` would be 0.1.
///
/// Terms: PH-18-053
#[test]
fn full_moon_has_no_strong_limb_darkening() {
    let p = moon();
    let i_f = |mu: f64| {
        let e = mu.acos();
        PI * brdf(&p, e, e, 0.0) * mu
    };
    let ratio = i_f(0.1) / i_f(1.0);
    println!("full moon I/F(mu=0.1)/I/F(mu=1) = {ratio:.4} (Lambert: 0.1)");
    assert!(ratio > 0.9, "ratio {ratio}");
}

/// Geometric albedo of the Moon fit (zero phase, including the opposition surge), compared
/// with the card's published range 0.12–0.14 and with Lane & Irvine's V value 0.113.
/// Lane & Irvine's `p` excludes the opposition surge, so the value without the surge is
/// printed as well.
///
/// Terms: PH-18-053
#[test]
fn geometric_albedo_is_in_published_range() {
    let p = moon();
    let phi0 = phase_function(&p, 0.0, N_MU, N_PHI);
    let phi0_no_opp = phase_function(&HapkeParams { s0: 0.0, ..p }, 0.0, N_MU, N_PHI);
    println!(
        "geometric albedo: with opposition {phi0:.5}, without {phi0_no_opp:.5}, LI V p = 0.113"
    );
    assert!((0.12..=0.14).contains(&phi0), "Phi(0) = {phi0}");
}

/// Half moon: the disk-integrated brightness at 90 deg relative to full moon is about 1/10
/// in the card. Lane & Irvine V: 2.48 mag, a ratio of 0.10.
///
/// Terms: PH-18-053
#[test]
fn half_moon_is_about_one_tenth_of_full() {
    let p = moon();
    let phi0 = phase_function(&p, 0.0, N_MU, N_PHI);
    let phi90 = phase_function(&p, PI / 2.0, N_MU, N_PHI);
    let ratio = phi90 / phi0;
    println!(
        "Phi(90)/Phi(0) = {ratio:.4} (Lane & Irvine V: {:.4})",
        10f64.powf(-0.4 * 2.48)
    );
    assert!((0.05..=0.2).contains(&ratio), "ratio {ratio}");
}

/// Phase curve of the Moon fit against Lane & Irvine's V column (Table V). The H&V
/// parameters were fitted to phase data of this kind, so this is an implementation and
/// normalization check, not an independent validation. Columns:
/// (a) model magnitude relative to the model's own zero phase `Phi(0)` (with the surge);
/// (b) the same after the LI procedure: a straight line through 10–40 deg, extrapolated to
///     0 deg (the intercept `a0` is the surge-free zero), which is comparable with Table V.
/// `p_extrap = Phi(0) 10^(-0.4 a0)` is the analogue of LI's `p` (Table VIII, 0.113).
/// This procedure is the interpretation of "linear through 40 deg" in the paper (assumed).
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

    let p = moon();
    let phi0 = phase_function(&p, 0.0, N_MU, N_PHI);
    let model: Vec<f64> = phase_deg
        .iter()
        .map(|&d| magnitude_difference(phase_function(&p, d.to_radians(), N_MU, N_PHI), phi0))
        .collect();

    // Least-squares line m = a0 + a1 * deg through the points 10..40 deg.
    let fit: Vec<usize> = (1..=4).collect();
    let n = fit.len() as f64;
    let sx: f64 = fit.iter().map(|&k| phase_deg[k]).sum();
    let sy: f64 = fit.iter().map(|&k| model[k]).sum();
    let sxx: f64 = fit.iter().map(|&k| phase_deg[k] * phase_deg[k]).sum();
    let sxy: f64 = fit.iter().map(|&k| phase_deg[k] * model[k]).sum();
    let a1 = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    let a0 = (sy - a1 * sx) / n;
    let p_extrap = phi0 * 10f64.powf(-0.4 * a0);
    println!(
        "line 10-40 deg: intercept a0 = {a0:.4} mag, slope = {:.5} mag/deg",
        a1
    );
    println!("p (Phi(0) with surge) = {phi0:.5}; p_extrap = {p_extrap:.5} (LI V: 0.113)");

    println!("deg  LI_V  model(a)  model(b)  diff(b-LI)");
    let mut worst: f64 = 0.0;
    for (k, &deg) in phase_deg.iter().enumerate().skip(1) {
        let li = rows[k][v_col];
        let b = model[k] - a0;
        worst = worst.max((b - li).abs());
        println!(
            "{deg:>4.0} {li:>5.2} {:>9.3} {b:>9.3} {:>10.3}",
            model[k],
            b - li
        );
    }
    println!("worst |model(b) - LI_V| over 10-120 deg = {worst:.3} mag");
    assert!(worst.is_finite());
}

/// Breaking an important factor must change the result (the opposition term): switching it
/// off moves the zero-phase value and the 10 deg magnitude by a clearly visible amount.
///
/// Terms: PH-18-053
#[test]
fn opposition_term_is_essential() {
    let p = moon();
    let with = phase_function(&p, 0.0, N_MU, N_PHI);
    let without = phase_function(&HapkeParams { s0: 0.0, ..p }, 0.0, N_MU, N_PHI);
    println!("Phi(0) with opposition {with:.5}, without {without:.5}");
    assert!(with / without > 1.2);
}

/// The wavelength table reproduces the target `Phi(30 deg)` of its band. Targets come from
/// Lane & Irvine Table VIII (`p`) and Table V (30 deg). Reported finding: the fitted w is
/// 0.16383 at 392.6 nm and 0.16334 at 415.5 nm, so w does not rise between these two
/// bands. From 415.5 nm to 729.7 nm it rises monotonically. Only that part is asserted.
///
/// Terms: PH-18-053
#[test]
fn wavelength_fit_reproduces_targets() {
    let fit = read_toml("hapke_moon_wavelength_fit.toml");
    let rows = fit["band"].as_array().unwrap();
    let template = moon();
    let mut last_w = 0.0;
    for (idx, row) in rows.iter().enumerate() {
        let t = row.as_table().unwrap();
        let w = t["w"].as_float().unwrap();
        let target = t["target_phi30"].as_float().unwrap();
        let got = phase_function(&template.with_w(w), 30f64.to_radians(), N_MU, N_PHI);
        assert!(rel(got, target) < 1e-6, "w={w}: {got} vs {target}");
        println!(
            "band {}: w = {w:.6}, Phi(30) rel. error {:.2e}",
            t["name"].as_str().unwrap(),
            rel(got, target)
        );
        if idx >= 2 {
            assert!(w > last_w, "w must rise with wavelength from 415.5 nm on");
        }
        last_w = w;
    }
    // Re-solving from scratch lands on the same w.
    let band = rows[0].as_table().unwrap();
    let target = band["target_phi30"].as_float().unwrap();
    let solved = solve_w_for_phase(template, 30f64.to_radians(), target, |p, g| {
        phase_function(p, g, N_MU, N_PHI)
    })
    .unwrap();
    assert!(rel(solved, band["w"].as_float().unwrap()) < 1e-6);
}

/// Parameter validation rejects unphysical input.
///
/// Terms: PH-18-053
#[test]
fn validation_rejects_out_of_range() {
    let base = moon();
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
