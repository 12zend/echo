//! Tests for the measured solar spectrum (`echo_optmat::emission::measured_sun`).
//!
//! Reference values are independent of the code under test:
//! - the band sums are recomputed here from the CSV text, without the crate's parser;
//! - the disk-average check uses the closed-form definition `L_bar = E (d/R)^2 / pi` and Planck's
//!   law, bin-averaged by Simpson quadrature in this file;
//! - the rebinning check compares against the original table's overlap integral.
//!
//! The T0 comparison and the chromaticity numbers are printed with `--nocapture`. Their limits
//! are described in the doc comments of `measured_sun.rs`.

use std::path::PathBuf;

use echo_core::spectral::cie1931_2deg;
use echo_core::units::Length;
use echo_optmat::emission::measured_sun::{
    MeasuredSunError, NNLSSI1_QUIET_SUN_VISIBLE_CSV, SolarSpectrumTable,
};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use echo_optmat::emission::sun::SunModel;
use echo_params::{Overrides, ParamSet, Registry};

fn registry() -> Registry {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../params");
    Registry::load_dir(&root).expect("params/ must load")
}

fn params_with(overrides: &Overrides) -> ParamSet {
    registry()
        .with_overrides(overrides)
        .expect("overrides are valid")
}

fn default_params() -> ParamSet {
    params_with(&Overrides::new())
}

/// Independent parse: (lo_nm, hi_nm, value W m^-2 nm^-1) from the CSV text.
fn csv_rows_independent() -> Vec<(f64, f64, f64)> {
    NNLSSI1_QUIET_SUN_VISIBLE_CSV
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("lambda_"))
        .map(|l| {
            let c: Vec<f64> = l.split(',').map(|s| s.parse::<f64>().unwrap()).collect();
            (c[0], c[2], c[3])
        })
        .collect()
}

/// Bin-average of Planck's law over `[lo_nm, hi_nm]` (W sr^-1 m^-2 m^-1), Simpson with `n` panels.
fn planck_bin_average_m(
    constants: &PlanckConstants,
    t: echo_core::units::Temperature,
    lo_nm: f64,
    hi_nm: f64,
    n: usize,
) -> f64 {
    assert!(n % 2 == 0);
    let h = (hi_nm - lo_nm) / n as f64;
    let mut s = 0.0;
    for k in 0..=n {
        let nm = lo_nm + h * k as f64;
        let w = if k == 0 || k == n {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        s += w * spectral_radiance(constants, Length::new(nm * 1e-9), t).value();
    }
    s * h / 3.0 / (hi_nm - lo_nm)
}

/// CIE 1931 xy of a spectrum given as (lo, hi, value per m) bins with 1 nm width.
fn xy_of(bins: &[(f64, f64, f64)]) -> (f64, f64) {
    // All bins have 1 nm width, so the width factor cancels in the chromaticity.
    let cmf = cie1931_2deg();
    let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
    for &(lo, hi, v) in bins {
        let c = 0.5 * (lo + hi);
        let [xb, yb, zb] = cmf.eval(Length::new(c * 1e-9));
        x += xb * v;
        y += yb * v;
        z += zb * v;
    }
    let s = x + y + z;
    (x / s, y / s)
}

#[test]
fn table_has_470_contiguous_one_nm_bins_from_360_to_830() {
    let table = SolarSpectrumTable::nnlssi1_quiet_sun_visible().expect("table parses");
    assert_eq!(table.len(), 470);
    let edges = table.edges_nm();
    assert_eq!(edges.len(), 471);
    assert!((edges[0] - 360.0).abs() < 1e-12);
    assert!((edges[470] - 830.0).abs() < 1e-12);
    for w in edges.windows(2) {
        assert!(
            (w[1] - w[0] - 1.0).abs() < 1e-12,
            "bin width {}",
            w[1] - w[0]
        );
    }
}

#[test]
fn band_integral_matches_independent_sum() {
    let table = SolarSpectrumTable::nnlssi1_quiet_sun_visible().unwrap();
    let rows = csv_rows_independent();
    // Full visible band: sum(value) * 1 nm, in W m^-2.
    let full: f64 = rows.iter().map(|r| r.2).sum::<f64>();
    let got = table.band_irradiance(360.0, 830.0).unwrap().value();
    assert!(
        ((got - full) / full).abs() < 1e-12,
        "band {got} vs independent {full}"
    );
    // Sub-band Ca II H and K region, 393 to 397 nm: four bins.
    let sub: f64 = rows
        .iter()
        .filter(|r| r.0 >= 393.0 && r.1 <= 397.0)
        .map(|r| r.2)
        .sum::<f64>();
    let got_sub = table.band_irradiance(393.0, 397.0).unwrap().value();
    assert!(((got_sub - sub) / sub).abs() < 1e-12);
    // Fractional edges: half of bin [393, 394] plus [394, 395] plus half of [395, 396].
    let frac = 0.5 * rows[33].2 + rows[34].2 + 0.5 * rows[35].2;
    let got_frac = table.band_irradiance(393.5, 395.5).unwrap().value();
    assert!(
        ((got_frac - frac) / frac).abs() < 1e-12,
        "{got_frac} vs {frac}"
    );
}

#[test]
fn rebin_conserves_band_energy_to_1e_minus_12() {
    let table = SolarSpectrumTable::nnlssi1_quiet_sun_visible().unwrap();
    let original = table.band_irradiance(360.0, 830.0).unwrap().value();

    // Irregular edges inside the coverage: widths from 0.37 nm to 13.1 nm.
    let mut edges = vec![360.0];
    let mut x: f64 = 360.0;
    let widths: [f64; 7] = [0.37, 1.0, 3.3, 13.1, 0.9, 7.7, 2.2];
    let mut k = 0;
    while x < 830.0 {
        x = (x + widths[k % widths.len()]).min(830.0);
        edges.push(x);
        k += 1;
    }
    let rebinned = table.rebin(&edges).unwrap();
    let total: f64 = rebinned
        .irradiance()
        .iter()
        .zip(rebinned.edges_nm().windows(2))
        .map(|(e, w)| e.value() * (w[1] - w[0]) * 1e-9)
        .sum();
    assert!(
        ((total - original) / original).abs() < 1e-12,
        "{total} vs {original}"
    );

    // Coarse 10 nm grid.
    let coarse: Vec<f64> = (0..=47).map(|i| 360.0 + 10.0 * i as f64).collect();
    let r2 = table.rebin(&coarse).unwrap();
    let total2: f64 = r2
        .irradiance()
        .iter()
        .zip(r2.edges_nm().windows(2))
        .map(|(e, w)| e.value() * (w[1] - w[0]) * 1e-9)
        .sum();
    assert!(((total2 - original) / original).abs() < 1e-12);

    // Partial band: new edges inside the table, compared with the original overlap integral.
    let part = table.rebin(&[400.2, 512.9, 700.7]).unwrap();
    let e_part: f64 = part
        .irradiance()
        .iter()
        .zip(part.edges_nm().windows(2))
        .map(|(e, w)| e.value() * (w[1] - w[0]) * 1e-9)
        .sum();
    let e_ref = table.band_irradiance(400.2, 700.7).unwrap().value();
    assert!(((e_part - e_ref) / e_ref).abs() < 1e-12);
}

#[test]
fn disk_mean_is_planck_bin_average_for_a_planck_table() {
    // Build a table from Planck's law at T_eff, using E = pi * B * (R/d)^2 (inverse of the
    // disk-mean definition), then check that the conversion returns B (bin averages).
    let params = default_params();
    let sun = SunModel::from_params(&params).unwrap();
    let constants = PlanckConstants::from_params(&params).unwrap();
    let r = sun.radius.value();
    let d = params.get::<Length>("astro.au").unwrap().value();
    let factor = std::f64::consts::PI * (r / d).powi(2);

    let mut csv = String::from("lambda_min_nm,lambda_center_nm,lambda_max_nm,irradiance_W_m2_nm\n");
    let mut expected_bins = Vec::new();
    for i in 0..470 {
        let lo = 360.0 + i as f64;
        let hi = lo + 1.0;
        let b = planck_bin_average_m(&constants, sun.t_eff, lo, hi, 200);
        // Table is W m^-2 nm^-1: E_nm = E_m * 1e-9.
        let e_nm = factor * b * 1e-9;
        csv.push_str(&format!("{lo},{},{hi},{e_nm:.17e}\n", lo + 0.5));
        expected_bins.push(b);
    }
    let table = SolarSpectrumTable::from_csv(&csv).unwrap();
    let mean = table.disk_mean(&params).unwrap();
    for (i, (got, want)) in mean.radiance().iter().zip(expected_bins.iter()).enumerate() {
        let rel = (got.value() - want).abs() / want;
        assert!(rel < 1e-9, "bin {i}: relative error {rel:e}");
    }
}

#[test]
fn counterfactual_sun_is_refused_not_warned() {
    let table = SolarSpectrumTable::nnlssi1_quiet_sun_visible().unwrap();
    let cases = [
        ("astro.sun.effective_temperature", 6000.0),
        ("astro.sun.radius", 7.0e8),
        ("astro.au", 1.2e11),
    ];
    for (id, value) in cases {
        let mut o = Overrides::new();
        o.set(id, value);
        let p = params_with(&o);
        match table.disk_mean(&p) {
            Err(MeasuredSunError::CounterfactualOverride { ids }) => {
                assert!(ids.iter().any(|x| x == id), "{ids:?} lacks {id}");
            }
            other => panic!("override of {id} should be refused, got {other:?}"),
        }
    }
    // Setting the default value is not an override.
    let mut o = Overrides::new();
    o.set("astro.sun.effective_temperature", 5772.0);
    assert!(table.disk_mean(&params_with(&o)).is_ok());
}

#[test]
fn out_of_coverage_is_an_error() {
    let table = SolarSpectrumTable::nnlssi1_quiet_sun_visible().unwrap();
    let params = default_params();
    assert!(matches!(
        table.band_irradiance(300.0, 400.0),
        Err(MeasuredSunError::OutOfRange { .. })
    ));
    assert!(matches!(
        table.band_irradiance(500.0, 830.5),
        Err(MeasuredSunError::OutOfRange { .. })
    ));
    for nm in [359.9, 830.0, 900.0] {
        let r = table.disk_spectral_radiance(&params, Length::new(nm * 1e-9), 1.0);
        assert!(
            matches!(r, Err(MeasuredSunError::OutOfRange { .. })),
            "{nm} nm"
        );
    }
}

#[test]
fn disk_spectral_radiance_applies_t0_limb_law() {
    let table = SolarSpectrumTable::nnlssi1_quiet_sun_visible().unwrap();
    let params = default_params();
    let lam = Length::new(550.0e-9);
    let mean = table.disk_mean(&params).unwrap().at(lam).unwrap().value();
    let g1 = table
        .disk_spectral_radiance(&params, lam, 1.0)
        .unwrap()
        .value();
    let g05 = table
        .disk_spectral_radiance(&params, lam, 0.5)
        .unwrap()
        .value();
    // g(mu) = (2 + 3 mu)/5, normalised by <g> = 4/5: centre = 5/4 of the mean.
    assert!(((g1 / mean) - 1.25).abs() < 1e-12);
    assert!(((g05 / mean) - (2.0 + 1.5) / 5.0 / 0.8).abs() < 1e-12);
}

#[test]
fn report_measured_vs_t0_disk_mean_and_chromaticity() {
    let table = SolarSpectrumTable::nnlssi1_quiet_sun_visible().unwrap();
    let params = default_params();
    let sun = SunModel::from_params(&params).unwrap();
    let constants = PlanckConstants::from_params(&params).unwrap();
    let mean = table.disk_mean(&params).unwrap();

    let mut measured_bins = Vec::new();
    let mut t0_bins = Vec::new();
    let mut worst = (0.0_f64, 0.0_f64);
    let mut sum_sq = 0.0;
    let mut n_band = 0usize;
    for i in 0..470 {
        let lo = 360.0 + i as f64;
        let hi = lo + 1.0;
        let m = mean.radiance()[i].value();
        let t0 = planck_bin_average_m(&constants, sun.t_eff, lo, hi, 200);
        measured_bins.push((lo, hi, m));
        t0_bins.push((lo, hi, t0));
        if (380.0..780.0).contains(&lo) {
            let r = m / t0 - 1.0;
            sum_sq += r * r;
            n_band += 1;
            if r.abs() > worst.1.abs() {
                worst = (lo + 0.5, r);
            }
        }
    }
    let rms = (sum_sq / n_band as f64).sqrt();
    println!(
        "[measured vs T0 5772 K, 380-780 nm, 400 bins] rms relative = {rms:.4}, worst at {:.1} nm = {:+.4}",
        worst.0, worst.1
    );

    let (x_m, y_m) = xy_of(&measured_bins);
    let (x_t, y_t) = xy_of(&t0_bins);
    println!(
        "[chromaticity, 360-830 nm] measured xy = ({x_m:.5}, {y_m:.5}), T0 xy = ({x_t:.5}, {y_t:.5})"
    );
    println!(
        "[chromaticity] delta x = {:+.5}, delta y = {:+.5}",
        x_m - x_t,
        y_m - y_t
    );

    // Nearest-point CCT on the Planckian locus, computed with the same CMF and Planck code.
    let locus = |target: (f64, f64)| -> f64 {
        let mut best = (f64::INFINITY, 0.0);
        let mut t = 3000.0;
        while t <= 10000.0 {
            let temp = echo_core::units::Temperature::new(t);
            let bins: Vec<(f64, f64, f64)> = (0..470)
                .map(|i| {
                    let lo = 360.0 + i as f64;
                    (
                        lo,
                        lo + 1.0,
                        spectral_radiance(&constants, Length::new((lo + 0.5) * 1e-9), temp).value(),
                    )
                })
                .collect();
            let (x, y) = xy_of(&bins);
            let d = (x - target.0).powi(2) + (y - target.1).powi(2);
            if d < best.0 {
                best = (d, t);
            }
            t += 1.0;
        }
        best.1
    };
    let cct_m = locus((x_m, y_m));
    let cct_t = locus((x_t, y_t));
    println!(
        "[CCT nearest Planckian locus, xy] measured = {cct_m:.0} K, T0 = {cct_t:.0} K, difference = {:+.0} K",
        cct_m - cct_t
    );

    assert!(rms.is_finite() && rms < 1.0);
    assert!(x_m.is_finite() && y_m.is_finite());
}
