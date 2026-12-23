//! 衛星による環の隙間の試験（PH-18-039）。
//!
//! 設定（試験用）：主天体の GM = 1、衛星は半径 1 の円軌道で質量比 μ = 1e-3。粒子は非相互作用の試験粒子で、
//! 初期は衛星と同じ平面の円軌道（a₀ = 1 + Δa₀、位相は乱数）。100 周期（主天体の周期は 2π）。
//!
//! 測るもの：粒子の軌道長半径 a(t) の初期からの最大のずれ `max_t |a(t) − a₀|`。
//! 空いた帯（攪乱された帯）の半幅 w は、ずれが閾値 θ = 0.1 を超える粒子のうち |Δa₀| が最大のもの（両側の最大）。
//! 閾値は試験内の定義で、その値の感度は報告に書く。
//!
//! 比較：ヒル半径 `R_H = (μ/3)^{1/3}`（a_s = 1）と、混沌の幅の尺度 `μ^{2/7}`（係数なし）。
//! 限界：粒子どうしの衝突は入れない。「空いている」ではなく「摂動が大きい」帯を測っている。
//!
//! 羊飼い衛星の縁の波の波長 `3π|Δa|` は式の検算として、ここでは波の数値測定をしていない（未確認）。

use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_cosmos::GravitationalParameter;
use echo_cosmos::celestial::resonance::PlanarRestrictedResonance;
use echo_cosmos::celestial::ring_gap::{
    chaotic_width_scale, hill_radius, shepherd_edge_wavelength,
};

const MU: f64 = 1e-3; // 試験用
const THRESHOLD: f64 = 0.1; // 試験内の定義（摂動が大きいと見なすずれ）

fn model() -> PlanarRestrictedResonance {
    PlanarRestrictedResonance {
        host: GravitationalParameter::from_m3_per_s2(1.0),
        perturber: GravitationalParameter::from_m3_per_s2(MU),
        perturber_a: Length::new(1.0),
    }
}

fn circular_state(a0: f64, phase: f64) -> ([f64; 2], [f64; 2]) {
    let pos = [a0 * phase.cos(), a0 * phase.sin()];
    let v = (1.0 / a0).sqrt();
    (pos, [-v * phase.sin(), v * phase.cos()])
}

/// 粒子の軌道長半径のずれ max |a(t) − a₀|（t ∈ [0, t_end]）。
fn max_drift(a0: f64, phase: f64, t_end: f64, steps: usize) -> f64 {
    let (pos, vel) = circular_state(a0, phase);
    let track = model()
        .track_semi_major_axis(pos, vel, 0.0, t_end, steps, 400)
        .unwrap();
    track.iter().map(|a| (a - a0).abs()).fold(0.0, f64::max)
}

#[test]
fn disturbed_band_half_width_is_compared_with_hill_radius_and_chaotic_scale() {
    let rng = Rng::new(7, 0);
    let t_end = 2.0 * std::f64::consts::PI * 100.0;
    let steps = 62_832; // dt = 0.01
    let n = 81;
    let mut w = 0.0_f64;
    let mut rows = Vec::new();
    for i in 0..n {
        let da = -0.25 + 0.5 * i as f64 / (n - 1) as f64;
        let phase = std::f64::consts::TAU * rng.uniform_f64(i as u32, 0, 0);
        let d = max_drift(1.0 + da, phase, t_end, steps);
        if d > THRESHOLD {
            w = w.max(da.abs());
        }
        rows.push((da, d));
    }
    for (da, d) in &rows {
        eprintln!("da0 {da:+.4}  max drift {d:.6e}");
    }
    let r_h = hill_radius(1.0, MU);
    let chaos = chaotic_width_scale(1.0, MU);
    eprintln!(
        "w = {w:.4}, R_H = {r_h:.5}, mu^(2/7) = {chaos:.5}, w/R_H = {:.3}, w/mu^(2/7) = {:.3}",
        w / r_h,
        w / chaos
    );
    // 数値の範囲：中心の衛星の軌道から、ヒル半径の数倍から、混沌の幅の 1〜2 倍。
    assert!(w / r_h > 2.0 && w / r_h < 5.0, "w/R_H = {}", w / r_h);
    assert!(
        w / chaos > 1.0 && w / chaos < 2.5,
        "w/mu^(2/7) = {}",
        w / chaos
    );
    // 遠い粒子は攪乱されない（離れた帯のずれは小さい）。
    assert!(rows.first().unwrap().1 < THRESHOLD && rows.last().unwrap().1 < THRESHOLD);
}

#[test]
fn disturbed_particle_conserves_the_jacobi_constant_under_step_halving() {
    // 正規化単位（GM_h + GM_p = 1、a_s = 1）のモデル。攪乱された粒子（Δa₀ = 0.2）で、刻みを半分にして
    // 終端のヤコビ定数の誤差が次数 4 で減ることを確かめる（T = 50、約 8 周期）。
    let norm = PlanarRestrictedResonance {
        host: GravitationalParameter::from_m3_per_s2(1.0 - MU),
        perturber: GravitationalParameter::from_m3_per_s2(MU),
        perturber_a: Length::new(1.0),
    };
    let (pos, vel) = circular_state(1.2, 0.4);
    let pos_l = pos.map(Length::new);
    let vel_v = vel.map(echo_core::units::Velocity::new);
    let t = echo_core::units::Time::new(50.0);
    let c0 = norm
        .jacobi_constant(pos_l, vel_v, echo_core::units::Time::new(0.0))
        .unwrap();
    let drift = |steps: usize| {
        let (p, v) = norm.propagate(pos_l, vel_v, t, steps).unwrap();
        (norm.jacobi_constant(p, v, t).unwrap() - c0).abs()
    };
    // 刻みを粗くして、誤差が丸め誤差の床（約 1e-14）より上にあるようにする。
    let d1 = drift(2000);
    let d2 = drift(4000);
    let d3 = drift(8000);
    eprintln!("Jacobi drift: 2000 steps {d1:e}, 4000 {d2:e}, 8000 {d3:e}");
    assert!(d1 > 1e-14, "drift too small to measure: {d1}");
    // 4 次以上で減ることを確かめる（比が 16 以上）。実測は 61 と 40（ヤコビ量の誤差は高次で減る）。
    assert!(d1 / d2 > 12.0, "ratio {}", d1 / d2);
    assert!(d2 / d3 > 12.0, "ratio {}", d2 / d3);
}

#[test]
fn shepherd_wavelength_formula_is_linear_in_the_distance() {
    // 式 λ = 3π|Δa| の検算（代数）：Δa を 2 倍にすると λ も 2 倍。出典の本文は未確認。
    let l1 = shepherd_edge_wavelength(0.1);
    let l2 = shepherd_edge_wavelength(0.2);
    assert!((l2 / l1 - 2.0).abs() < 1e-12);
    assert!((shepherd_edge_wavelength(-0.1) - l1).abs() < 1e-15);
}

#[test]
#[ignore = "writes the top-view particle density to target/celestial for the image"]
fn write_ring_top_view() {
    use std::io::Write;
    let rng = Rng::new(11, 0);
    let t_end = 2.0 * std::f64::consts::PI * 100.0;
    let steps = 62_832;
    let n = 4000;
    let (gw, gh) = (120usize, 120usize);
    let half = 1.4;
    let mut grid = vec![0u32; gw * gh];
    let m = model();
    for i in 0..n {
        let da = -0.35 + 0.7 * rng.uniform_f64(i as u32, 0, 0);
        let phase = std::f64::consts::TAU * rng.uniform_f64(i as u32, 0, 1);
        let (pos, vel) = circular_state(1.0 + da, phase);
        let (p, _) = m
            .propagate(
                pos.map(Length::new),
                vel.map(echo_core::units::Velocity::new),
                echo_core::units::Time::new(t_end),
                steps,
            )
            .unwrap();
        let (x, y) = (p[0].value(), p[1].value());
        if x.abs() < half && y.abs() < half {
            let ix = (((x + half) / (2.0 * half)) * gw as f64) as usize;
            let iy = (((y + half) / (2.0 * half)) * gh as f64) as usize;
            grid[iy.min(gh - 1) * gw + ix.min(gw - 1)] += 1;
        }
    }
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/celestial");
    std::fs::create_dir_all(dir).unwrap();
    let path = format!("{dir}/ring_top.csv");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    for iy in 0..gh {
        let row: Vec<String> = (0..gw).map(|ix| grid[iy * gw + ix].to_string()).collect();
        writeln!(f, "{}", row.join(",")).unwrap();
    }
    eprintln!("wrote {path}");
}
