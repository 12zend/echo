//! 流体のロッシュ限界の試験（PH-18-039）。
//!
//! 期待値の出所：
//! - 球の軸積分：`I_i = 2/(3a³)`（解析式。球の内部ポテンシャルの係数から）。
//! - 小さい変形：一様流体の潮汐と同期回転の線形解 `a₁ = 1 + (35/16)K`、`a₂ = 1 − (5/8)K`、
//!   `a₃ = 1 − (25/16)K`（h₂ = 5/2 の帰結。出典の版は要確認）。遠心力は自転軸まわり、潮汐は惑星方向まわりなので、
//!   l = 2 の成分の軸が異なることに注意。
//! - 臨界値：楕円体の枝が消える K（数値）。係数 f = ((4/3)/K_c)^{1/3} を、教科書の約 2.44〜2.46 と比べる（比較のみ）。

use echo_cosmos::celestial::roche_ellipsoid::{
    axis_integrals, critical_k, equilibrium_shape, fluid_roche_coefficient,
};

#[test]
fn sphere_axis_integrals_are_two_thirds_and_converge_in_the_quadrature() {
    let exact = 2.0 / 3.0;
    let err = |n: usize| {
        let ii = axis_integrals([1.0, 1.0, 1.0], n).unwrap();
        ii.iter().map(|x| (x - exact).abs()).fold(0.0, f64::max)
    };
    let e1 = err(500);
    let e2 = err(1000);
    let e3 = err(2000);
    eprintln!("sphere axis error: n=500 {e1:e}, 1000 {e2:e}, 2000 {e3:e}");
    assert!(e3 < 1e-8, "sphere integral error {e3}");
    assert!(e2 > e3 * 2.0, "quadrature must converge: {e2} vs {e3}");
}

#[test]
fn small_deformation_matches_the_linear_tidal_plus_spin_solution() {
    // 線形の解析解（同期回転、一様流体、h₂ = 5/2）。W = (GM r²/d³)[P₂(n_x) − P₂(n_z)/3]、
    // ξ/R = (15/8) K [P₂(n_x) − P₂(n_z)/3] より、
    // a₁ = 1 + (35/16)K、a₂ = 1 − (5/8)K、a₃ = 1 − (25/16)K。解は a₁ = 1 に対する比なので、
    // a₂/a₁ − 1 ≈ −(45/16)K、a₃/a₁ − 1 ≈ −(15/4)K。相対誤差は K に比例する（次数 1）。
    let n = 2000;
    let dev = |k: f64| {
        let s = equilibrium_shape(k, n).unwrap();
        let e2 = ((s[1] - 1.0) / (-45.0 / 16.0 * k) - 1.0).abs();
        let e3 = ((s[2] - 1.0) / (-3.75 * k) - 1.0).abs();
        // 体積保存（一次）：a₁a₂a₃ = 1 から a₁ = (r₂ r₃)^{−1/3} を求め、解析の (35/16)K と比べる。
        let a1_from_volume = (s[1] * s[2]).powf(-1.0 / 3.0);
        let e1 = ((a1_from_volume - 1.0) / (35.0 / 16.0 * k) - 1.0).abs();
        (e2, e3, e1)
    };
    let (a2_e1, a3_e1, v_e1) = dev(2e-3);
    let (a2_e2, a3_e2, v_e2) = dev(1e-3);
    eprintln!(
        "linear check: K=2e-3 rel err r2 {a2_e1:e}, r3 {a3_e1:e}, a1(volume) {v_e1:e}; K=1e-3 r2 {a2_e2:e}, r3 {a3_e2:e}, a1(volume) {v_e2:e}"
    );
    let r2 = a2_e1 / a2_e2;
    let r3 = a3_e1 / a3_e2;
    let rv = v_e1 / v_e2;
    assert!((1.8..2.2).contains(&r2), "a2 order ratio {r2}");
    assert!((1.8..2.2).contains(&r3), "a3 order ratio {r3}");
    assert!((1.8..2.2).contains(&rv), "volume order ratio {rv}");
    assert!(a2_e2 < 0.01 && a3_e2 < 0.01 && v_e2 < 0.01);
}

#[test]
fn critical_k_and_roche_coefficient_are_computed() {
    let n = 4000;
    let (k_c, shape) = critical_k(n).unwrap();
    let f = fluid_roche_coefficient(n).unwrap();
    eprintln!("K_c = {k_c:.8}, shape at fold (a2, a3) = {shape:?}, fluid coefficient f = {f:.6}");
    assert!(k_c > 0.0 && k_c < 0.2);
    assert!(f > 2.0 && f < 3.0, "coefficient {f}");
}

#[test]
fn fluid_coefficient_converges_with_the_quadrature() {
    let f: Vec<f64> = [1000usize, 2000, 4000, 8000]
        .iter()
        .map(|&n| fluid_roche_coefficient(n).unwrap())
        .collect();
    eprintln!("fluid coefficient vs n (1000, 2000, 4000, 8000): {f:?}");
    let d1 = (f[0] - f[3]).abs();
    let d2 = (f[1] - f[3]).abs();
    let d3 = (f[2] - f[3]).abs();
    assert!(d3 < 1e-4, "f(4000) - f(8000) = {d3}");
    assert!(
        d1 >= d2 && d2 >= d3,
        "not converging monotonically: {d1} {d2} {d3}"
    );
}
