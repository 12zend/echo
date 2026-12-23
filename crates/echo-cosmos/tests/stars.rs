//! 銀河の統計モデルによる星空の検証（T-0099）。
//!
//! 比較対象：
//! - 解析解（光度関数の値、円盤の太陽位置での値、スケール高の区分線形、減光の極限）。
//! - Bahcall & Soneira 1980（ApJS 44, 73）の Table 6（V 帯の積分星密度、10〜20 等、10 方向）。
//!   読み取りの元は `data/cosmos/stars/bs80_table6_v.toml`（画像から目視で読んだ値）。
//! - 期待値からのポアソン分布（標本の数の平均と分散）。
//!
//! 注意：Table 6 の 12 等・b = 50°・l = 180° の値（1.16(1)）は前後と合わない誤植と見て除く
//! （根拠は data ファイルの注記）。
//! 注意：比較の許容は 10 %（論文の付録 B の式 (B1) は 15 % の精度）。
//!
//! Terms: PH-18-049

use echo_cosmos::stars::{GalaxyModel, SkyGrid};
use echo_params::{Overrides, ParamSet, Registry};

const TABLE6: &str = include_str!("../../../data/cosmos/stars/bs80_table6_v.toml");

fn registry() -> Registry {
    Registry::load_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params"))
        .expect("registry")
}

fn params_with(overrides: &[(&str, f64)]) -> ParamSet {
    let mut ov = Overrides::new();
    for &(id, v) in overrides {
        ov.set(id, v);
    }
    registry().with_overrides(&ov).expect("params")
}

fn model_with(overrides: &[(&str, f64)]) -> GalaxyModel {
    GalaxyModel::from_params(&params_with(overrides)).expect("galaxy model")
}

#[test]
fn luminosity_function_matches_closed_form_at_the_knee() {
    // 式 (1) で M = M* のとき φ = n* / 2^{1/δ}（1/δ = 3.40）。解析的に既知の値。
    let m = model_with(&[]);
    let expected = 4.03e-3 / 2f64.powf(3.40);
    let got = m.luminosity_function(m.m_star);
    assert!(
        (got / expected - 1.0).abs() < 1e-12,
        "phi(M*) = {got}, expected {expected}"
    );
}

#[test]
fn luminosity_function_is_flat_beyond_15_and_zero_outside_the_range() {
    let m = model_with(&[]);
    let p15 = m.luminosity_function(15.0);
    for mag in [15.5, 17.0, 19.0] {
        assert_eq!(m.luminosity_function(mag), p15, "phi({mag}) is not phi(15)");
    }
    assert_eq!(m.luminosity_function(19.5), 0.0);
    assert_eq!(m.luminosity_function(-6.5), 0.0);
}

#[test]
fn disk_density_at_the_sun_equals_the_luminosity_function() {
    // 式 (2c) で x = r0、z = 0 のとき、密度は φ(M) そのもの。
    let m = model_with(&[]);
    for mag in [-3.0, 0.0, 4.5, 9.0, 14.0] {
        let d = m.disk_density(m.r0_pc, 0.0, mag);
        let phi = m.luminosity_function(mag);
        assert!((d / phi - 1.0).abs() < 1e-14, "M = {mag}: {d} vs {phi}");
    }
}

#[test]
fn spheroid_density_at_the_sun_is_one_eight_hundredth_of_phi() {
    // 局所の球状成分は円盤の 1/800（論文 p.80）。r = r0 で f(r)/f(r0) = 1。
    let m = model_with(&[]);
    let phi = m.luminosity_function(8.0);
    let s = m.spheroid_density(m.r0_pc, 8.0);
    assert!((s / (phi / 800.0) - 1.0).abs() < 1e-12);
}

#[test]
fn scale_height_is_piecewise_linear_with_the_paper_end_values() {
    let m = model_with(&[]);
    assert!((m.scale_height_pc(2.0) - 90.0).abs() < 1e-9);
    assert!((m.scale_height_pc(-1.0) - 90.0).abs() < 1e-9);
    assert!((m.scale_height_pc(5.0) - 325.0).abs() < 1e-9);
    assert!((m.scale_height_pc(12.0) - 325.0).abs() < 1e-9);
    // 折れ点の間の中点（M = 3.5）は両端の平均。
    assert!((m.scale_height_pc(3.5) - 0.5 * (90.0 + 325.0)).abs() < 1e-9);
}

#[test]
fn extinction_has_the_analytic_limits() {
    let m = model_with(&[]);
    // b → 0 の極限：A = A(90°) R / H。H = 100 pc、R = 1000 pc → 1.5 mag。
    let a_small = m.extinction_mag(1e-9, 1000.0);
    assert!((a_small - 1.5).abs() < 1e-6, "limit gave {a_small}");
    // R → ∞ で A∞(b) = A(90°) / sin b。b = 20° の極限は 0.15 / sin 20°。
    let b20 = 20f64.to_radians();
    let a_far = m.extinction_mag(b20, 1.0e9);
    assert!((a_far - 0.15 / b20.sin()).abs() < 1e-9);
    // 極では A(90°) = 0.15。南北で同じ。
    assert!((m.extinction_mag(-90f64.to_radians(), 1.0e5) - 0.15).abs() < 1e-12);
}

/// Table 6 の 10 方向、m = 10..20 の、モデルと論文の比（論文の値の順）。
fn table6_ratios(m: &GalaxyModel) -> Vec<(f64, f64, f64, f64, f64)> {
    let doc: toml::Table = TABLE6.parse().expect("table6 toml");
    let mags: Vec<f64> = doc["mags"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_integer().unwrap() as f64)
        .collect();
    let dirs = doc["directions"].as_array().unwrap();
    let values = doc["values"].as_array().unwrap();
    let mut out = Vec::new();
    for (k, row) in values.iter().enumerate() {
        let row = row.as_array().unwrap();
        for (j, d) in dirs.iter().enumerate() {
            let b = d["b"].as_float().unwrap().to_radians();
            let l = d["l"].as_float().unwrap().to_radians();
            let data = row[j].as_float().unwrap();
            // Table 6 の注記：b = 50°・90° は減光 0 で計算されている。
            let mut here = *m;
            if d["b"].as_float().unwrap() >= 50.0 {
                here.dust_pole_mag = 0.0;
            }
            let model = here.cumulative_per_deg2(l, b, mags[k]);
            out.push((mags[k], b.to_degrees(), l.to_degrees(), model, data));
        }
    }
    out
}

/// 論文の誤植と見なす点（12 等・b = 50°・l = 180°、V の 1.16(1)）。
fn is_suspected_typo(mag: f64, b_deg: f64, l_deg: f64) -> bool {
    (mag - 12.0).abs() < 1e-9 && (b_deg - 50.0).abs() < 1e-9 && (l_deg - 180.0).abs() < 1e-9
}

#[test]
fn integral_counts_match_table6_within_ten_percent() {
    let m = model_with(&[]);
    let mut worst: f64 = 0.0;
    println!("mag  b    l    model/paper (deg^-2 model, paper)");
    for (mag, b, l, model, data) in table6_ratios(&m) {
        let ratio = model / data;
        println!("{mag:4.0} {b:4.0} {l:4.0}  {ratio:6.3}  ({model:.4e}, {data:.4e})");
        if is_suspected_typo(mag, b, l) {
            continue;
        }
        worst = worst.max((ratio - 1.0).abs());
        assert!(
            (ratio - 1.0).abs() < 0.10,
            "m = {mag}, b = {b}, l = {l}: model/paper = {ratio}"
        );
    }
    println!("worst |ratio - 1| (excluding the suspected typo) = {worst:.4}");
}

#[test]
fn breaking_the_scale_height_fails_the_table6_comparison() {
    // 因子を壊す試験：鉛直スケール高を 325 pc ではなく 90 pc の一定値にすると、
    // 暗い星の数が増えて、Table 6 との比が 10 % を超えるはず。
    let broken = model_with(&[("astro.galaxy.scale_height_faint", 2.7771098233422305e18)]);
    let mut failures = 0;
    for (mag, b, l, model, data) in table6_ratios(&broken) {
        if is_suspected_typo(mag, b, l) {
            continue;
        }
        if (model / data - 1.0).abs() >= 0.10 {
            failures += 1;
        }
    }
    assert!(failures > 0, "the broken model was not detected");
    println!("broken scale height: {failures} points beyond 10 %");
}

#[test]
fn whole_sky_count_to_6_5_mag_is_stable_under_grid_refinement() {
    // 全天の 6.5 等までの数。セル中心の求積で、格子の細かさに対する安定性を見る。
    let m = model_with(&[]);
    let coarse = SkyGrid::new(9).unwrap().expected_count(&m, 6.5);
    let fine = SkyGrid::new(18).unwrap().expected_count(&m, 6.5);
    println!("whole-sky N(<=6.5) : 9 bands {coarse:.1}, 18 bands {fine:.1}");
    assert!(
        (fine / coarse - 1.0).abs() < 0.03,
        "grid dependence {}",
        fine / coarse - 1.0
    );
}

#[test]
fn sample_is_deterministic_for_a_seed_and_respects_the_limit() {
    let m = model_with(&[]);
    let grid = SkyGrid::new(4).unwrap();
    let a = grid.sample(&m, 42, 8.0);
    let b = grid.sample(&m, 42, 8.0);
    assert_eq!(a, b, "same seed must give the same sky");
    let c = grid.sample(&m, 43, 8.0);
    assert_ne!(a, c, "different seeds should differ");
    assert!(a.windows(2).all(|w| w[0].v_mag <= w[1].v_mag), "not sorted");
    assert!(a.iter().all(|s| s.v_mag <= 8.0));
    assert!(a.iter().all(|s| s.distance_pc > 0.0));
}

#[test]
fn sample_counts_follow_poisson_statistics_over_seeds() {
    // 全天の標本数は平均 λ のポアソン分布。複数のシードで平均と分散を見る。
    let m = model_with(&[]);
    let grid = SkyGrid::new(4).unwrap();
    let lambda = grid.expected_count(&m, 8.0);
    let seeds = 60u64;
    let counts: Vec<f64> = (0..seeds)
        .map(|s| grid.sample(&m, 1000 + s, 8.0).len() as f64)
        .collect();
    let mean = counts.iter().sum::<f64>() / seeds as f64;
    let var = counts.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / (seeds as f64 - 1.0);
    let se_mean = (lambda / seeds as f64).sqrt();
    println!(
        "lambda = {lambda:.2}, sample mean = {mean:.2}, var/mean = {:.3}",
        var / mean
    );
    assert!(
        (mean - lambda).abs() < 5.0 * se_mean,
        "mean {mean} vs expected {lambda}"
    );
    assert!((var / mean - 1.0).abs() < 0.4, "var/mean = {}", var / mean);
}

#[test]
fn sample_counts_per_magnitude_bin_match_the_integral() {
    // 等級ごと：7〜8 等の星の数の平均が、積分の差と一致する。
    let m = model_with(&[]);
    let grid = SkyGrid::new(4).unwrap();
    let e_lo = grid.expected_count(&m, 7.0);
    let e_hi = grid.expected_count(&m, 8.0);
    let expected = e_hi - e_lo;
    let seeds = 60u64;
    let mean: f64 = (0..seeds)
        .map(|s| {
            let stars = grid.sample(&m, 5000 + s, 8.0);
            stars.iter().filter(|st| st.v_mag > 7.0).count() as f64
        })
        .sum::<f64>()
        / seeds as f64;
    let se = (expected / seeds as f64).sqrt();
    println!("7-8 mag: expected {expected:.2}, sample mean {mean:.2}");
    assert!(
        (mean - expected).abs() < 5.0 * se,
        "mean {mean} vs {expected}"
    );
}

/// 銀河座標の軸の、ICRS での成分。印刷された行列（ESA SP-1200 Vol. 1 式 [1.5.11]、10 桁）との比較。
#[test]
fn galactic_axes_match_the_hipparcos_matrix() {
    use echo_cosmos::stars::galactic_to_icrs;
    use std::f64::consts::FRAC_PI_2;
    // 列 = x_G, y_G, z_G（銀河の中心、l = 90°、北極）。
    let printed = [
        [-0.054_875_560_4, -0.873_437_090_2, -0.483_835_015_5],
        [0.494_109_427_9, -0.444_829_630_0, 0.746_982_244_5],
        [-0.867_666_149_0, -0.198_076_373_4, 0.455_983_776_2],
    ];
    let axes = [
        galactic_to_icrs(0.0, 0.0),
        galactic_to_icrs(FRAC_PI_2, 0.0),
        galactic_to_icrs(0.3, FRAC_PI_2),
    ];
    for (a, p) in axes.iter().zip(&printed) {
        for k in 0..3 {
            assert!((a[k] - p[k]).abs() < 6e-11, "{a:?} vs {p:?}");
        }
    }
}

/// 星の数は銀緯に対して連続（50° で減光を切ると約 10 % の段差ができる）。
#[test]
fn counts_are_continuous_across_latitude_50() {
    let m = model_with(&[]);
    let at = |deg: f64| m.cumulative_per_deg2(1.0, f64::to_radians(deg), 12.0);
    let (below, above) = (at(49.99), at(50.01));
    assert!((above / below - 1.0).abs() < 1e-3, "{below} {above}");
}
