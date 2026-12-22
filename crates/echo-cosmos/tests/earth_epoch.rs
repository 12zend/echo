//! 地球の元期データ（data/cosmos/earth_epoch.toml）と params/astro/earth.toml の一致、
//! および平均運動の独立な見積もり（GM から）との比較。

use std::f64::consts::PI;

const AU: f64 = 149_597_870_700.0;
const DEG: f64 = PI / 180.0;

fn param_default(text: &str, table: &str) -> f64 {
    let value: toml::Value = toml::from_str(text).expect("toml");
    let mut node = &value;
    for key in table.split('.') {
        node = node
            .get(key)
            .unwrap_or_else(|| panic!("missing key {key} in {table}"));
    }
    node.get("default")
        .and_then(|d| d.as_float())
        .unwrap_or_else(|| panic!("no default for {table}"))
}

#[test]
fn epoch_data_agrees_with_params_earth_toml() {
    let params = include_str!("../../../params/astro/earth.toml");
    let data: toml::Value =
        toml::from_str(include_str!("../../../data/cosmos/earth_epoch.toml")).expect("toml");
    let emb = data.get("emb").expect("emb table");
    let f = |k: &str| emb.get(k).and_then(|v| v.as_float()).expect("float");

    // 長半径：params の値（m）と、データの au 値を IAU 2012 の 1 au で換算した値。
    let a_params = param_default(params, "astro.earth.semi_major_axis");
    let a_data = f("a_au") * AU;
    assert!(
        ((a_params - a_data) / a_params).abs() < 1e-12,
        "a: {a_params} vs {a_data}"
    );

    // 離心率。
    let e_params = param_default(params, "astro.earth.eccentricity");
    assert!(
        (e_params - f("e")).abs() < 1e-15,
        "e: {e_params} vs {}",
        f("e")
    );

    // 近日点黄経（ラジアン）。
    let peri_params = param_default(params, "astro.earth.perihelion_longitude");
    let peri_data = f("longitude_perihelion_deg") * DEG;
    assert!(
        (peri_params - peri_data).abs() < 1e-12,
        "peri: {peri_params} vs {peri_data}"
    );

    // 黄道傾斜角（ラジアン）。IAU 2006 の 84381.406″。
    let eps_params = param_default(params, "astro.earth.obliquity");
    let eps_iau = 84_381.406 / 3600.0 * DEG;
    assert!(
        (eps_params - eps_iau).abs() < 1e-12,
        "obliquity: {eps_params} vs {eps_iau}"
    );
}

#[test]
fn mean_motion_from_gm_agrees_with_the_jpl_mean_longitude_rate() {
    // 平均運動の独立な見積もり：n = sqrt((GM_sun + GM_EMB) / a³)。
    // JPL の平均近点角の変化率（L̇ − ϖ̇）と比べる。GM の値は params/astro（DE440 の値）。
    let gm_sun = 1.327_124_4e20;
    let gm_emb = 3.986_004_355_07e14 + 4.902_800_118e12;
    let a = 1.000_002_61 * AU;
    let n_gm = ((gm_sun + gm_emb) / (a * a * a)).sqrt();
    let n_jpl = (35_999.372_449_81 - 0.323_273_64) * DEG / (36_525.0 * 86_400.0);
    let rel = (n_gm - n_jpl) / n_jpl;
    eprintln!("mean motion: GM-based {n_gm:.12e}, JPL rate {n_jpl:.12e}, relative {rel:+.3e}");
    // 差は約 5e-6。純粋なケプラー運動（GM から n を求める）で 26 年進めると、
    // 位相のずれは 2π × 26 × 5e-6 rad ≈ 0.05° になる。よって地球の計算は JPL の変化率を使う。
    // 差の原因（惑星の摂動による平均要素の残差）は本検査では分離しない（未検証）。
    let drift_deg_26y = rel.abs() * 360.0 * 26.0;
    eprintln!("phase drift over 26 years if GM-based n were used: {drift_deg_26y:.4} deg");
    assert!(rel.abs() < 1e-5, "relative difference {rel}");
}
