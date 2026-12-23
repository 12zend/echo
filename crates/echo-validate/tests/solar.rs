//! Validation of the measured solar spectrum table (`data/optics/solar/`).
//!
//! Checks and their references:
//! - Fraunhofer lines (Ca II K, Ca II H, H alpha): line wavelengths are approximate (rounded to
//!   0.01 nm). The air/vacuum difference is 0.1 to 0.2 nm, which is below the 1 nm bin, so the
//!   check tests the bin position only. Source of the line wavelengths: NIST Atomic Spectra
//!   Database (values rounded here; not re-confirmed in the body text).
//! - TSI: the full-range integral from the conversion script, in the meta `.toml`, compared with
//!   Tref = 1361.2549 +/- 0.272 W m^-2 (CDRP-ATBD-0612 Rev 3). The full table is not committed.
//! - IAU 2015 B3 nominal S_sun = 1361 W m^-2, +/- 1 at 2 sigma (cycle-23 mean; body text checked
//!   in arXiv:1510.07674). Different epoch, so this is a consistency check only.
//! - Planck's law: Wien's displacement constant (CODATA), and the CCT of a known Planck spectrum.

use echo_validate::solar::{
    band_energy, check_line, nearest_planckian_cct, parse_bins_csv, planck_bins, sigma_difference,
    xy_of_bins,
};

const TABLE_CSV: &str =
    include_str!("../../../data/optics/solar/noaa_nnlssi1_v03_quiet_sun_360_830nm_1nm.csv");
const META_TOML: &str =
    include_str!("../../../data/optics/solar/noaa_nnlssi1_v03_quiet_sun_360_830nm_1nm.toml");

/// Reads `key = value` from the meta text (the first match; the meta is written by the script).
fn meta_f64(key: &str) -> f64 {
    for line in META_TOML.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix(key) {
            if let Some(v) = rest.trim_start().strip_prefix('=') {
                return v
                    .trim()
                    .parse::<f64>()
                    .unwrap_or_else(|_| panic!("{key}: {v}"));
            }
        }
    }
    panic!("key {key} not found in meta");
}

#[test]
fn table_has_470_bins_and_visible_energy_matches_meta() {
    let bins = parse_bins_csv(TABLE_CSV).expect("CSV parses");
    assert_eq!(bins.len(), 470);
    assert!((bins[0].0 - 360.0).abs() < 1e-12);
    assert!((bins[469].1 - 830.0).abs() < 1e-12);
    let vis = band_energy(&bins, 360.0, 830.0);
    let meta = meta_f64("visible_360_to_830nm");
    assert!(((vis - meta) / meta).abs() < 1e-8, "{vis} vs meta {meta}");
    println!("[visible 360-830 nm] integral = {vis:.6} W m^-2");
}

#[test]
fn fraunhofer_lines_sit_in_their_bins() {
    let bins = parse_bins_csv(TABLE_CSV).unwrap();
    // Approximate line wavelengths (nm), see the module doc.
    let lines = [
        ("Ca II K", 393.37),
        ("Ca II H", 396.85),
        ("H alpha", 656.28),
    ];
    for (name, nm) in lines {
        let c = check_line(&bins, nm).expect("line is inside the table");
        println!(
            "[{name}] line {nm:.2} nm: bin centre {:.1}, window minimum at {:.1}, depth {:.3}, local min {}",
            c.bin_centre_nm, c.argmin_centre_nm, c.depth, c.is_local_min
        );
        assert!(c.passes(0.10), "{name} line check failed: {c:?}");
    }
}

#[test]
fn negative_control_shifted_table_fails_line_check() {
    // Shift every bin by +1 nm (a wavelength-scale error). The line checks must fail.
    let shifted: Vec<(f64, f64, f64)> = parse_bins_csv(TABLE_CSV)
        .unwrap()
        .into_iter()
        .map(|(lo, hi, v)| (lo + 1.0, hi + 1.0, v))
        .collect();
    let k = check_line(&shifted, 393.37).expect("inside");
    let h = check_line(&shifted, 396.85).expect("inside");
    assert!(
        !k.passes(0.10) && !h.passes(0.10),
        "shifted table should fail: K {k:?}, H {h:?}"
    );
}

#[test]
fn tsi_full_integral_agrees_with_tref_within_1_sigma() {
    let total = meta_f64("integral_W_m2");
    let tref = meta_f64("tref_W_m2");
    let sigma = meta_f64("tref_sigma_W_m2");
    let z = sigma_difference(total, tref, sigma);
    println!(
        "[TSI] full integral {total:.6}, Tref {tref:.4} +/- {sigma:.3}, difference {:+.6} W m^-2 ({z:+.5} sigma)",
        total - tref
    );
    assert!(z.abs() <= 1.0, "{z} sigma");
}

#[test]
fn iau_nominal_tsi_is_consistent_at_2_sigma() {
    // IAU 2015 B3: S_N = 1361 W m^-2, +/- 1 (2 sigma), cycle-23 average. Epoch differs from Tref.
    let total = meta_f64("integral_W_m2");
    let nominal = 1361.0;
    let sigma_1 = 0.5;
    let z = sigma_difference(total, nominal, sigma_1);
    println!(
        "[IAU nominal 1361 +/- 1 (2 sigma)] difference {:+.4} W m^-2 ({z:+.3} sigma_1)",
        total - nominal
    );
    assert!(z.abs() <= 2.0, "{z} sigma_1");
}

#[test]
fn planck_peak_follows_wien_displacement() {
    // Wien: lambda_max * T = b = 2.897771955e-3 m K (CODATA). 5772 K -> about 501.98 nm.
    let t = 5772.0;
    let bins = planck_bins(360.0, 470, t, 8);
    let peak = bins
        .iter()
        .max_by(|a, b| a.2.partial_cmp(&b.2).unwrap())
        .unwrap();
    let peak_centre = 0.5 * (peak.0 + peak.1);
    let wien = 2.897_771_955e-3 / t * 1e9;
    println!("[Wien] peak bin centre {peak_centre:.1} nm, Wien {wien:.2} nm");
    assert!(
        (peak_centre - wien).abs() <= 0.5 + 1e-9,
        "{peak_centre} vs {wien}"
    );
}

#[test]
fn nearest_planckian_cct_recovers_known_temperature() {
    let bins = planck_bins(360.0, 470, 5000.0, 8);
    let cct = nearest_planckian_cct(xy_of_bins(&bins), 3000.0, 10000.0, 1.0);
    assert!((cct - 5000.0).abs() <= 1.0, "{cct}");
}

#[test]
fn measured_chromaticity_and_cct_versus_planck_5772k() {
    let bins = parse_bins_csv(TABLE_CSV).unwrap();
    let t0 = planck_bins(360.0, 470, 5772.0, 8);
    let (xm, ym) = xy_of_bins(&bins);
    let (xt, yt) = xy_of_bins(&t0);
    let cct_m = nearest_planckian_cct((xm, ym), 3000.0, 10000.0, 1.0);
    let cct_t = nearest_planckian_cct((xt, yt), 3000.0, 10000.0, 1.0);
    println!("[measured] xy = ({xm:.5}, {ym:.5}), CCT = {cct_m:.0} K");
    println!("[Planck 5772 K] xy = ({xt:.5}, {yt:.5}), CCT = {cct_t:.0} K");
    println!(
        "[difference] dx = {:+.5}, dy = {:+.5}, dCCT = {:+.0} K",
        xm - xt,
        ym - yt,
        cct_m - cct_t
    );
    assert!(xm.is_finite() && ym.is_finite());
}
